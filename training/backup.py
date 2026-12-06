import hashlib, json, pathlib, shutil, os, re
ROOT = pathlib.Path(__file__).resolve().parent
MANIFEST = 'checkpoint_manifest.json'
STEPS = (450,900,1350,1800)

def digest(p):
    with pathlib.Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def info(p):
    p=pathlib.Path(p)
    return {'size':p.stat().st_size,'sha256':digest(p)}

def atomic_json(p,data):
    p=pathlib.Path(p); tmp=p.with_suffix(p.suffix+'.tmp')
    with tmp.open('w',encoding='utf-8') as f:
        json.dump(data,f,indent=2); f.flush(); os.fsync(f.fileno())
    tmp.replace(p)

def validate(directory):
    directory=pathlib.Path(directory)
    m=json.loads((directory/MANIFEST).read_text())
    step=m['step']
    if m['schema']!=1 or step not in (0,*STEPS): raise ValueError('Invalid checkpoint schema or step')
    required={'config.json','data_manifest.json','train.jsonl','dev.jsonl','teacher_revision.json'}
    if step: required|={'latest.pt','launch_config.json'}|{f'candidate_{s}.pt' for s in STEPS if s<=step}
    allowed=required|({'training_complete.json'} if step==1800 else set())
    if not required<=set(m['files'])<=allowed: raise ValueError('Incomplete or unexpected checkpoint files')
    for name,expected in m['files'].items():
        p=directory/name
        if not p.is_file() or info(p)!=expected: raise ValueError('Checkpoint integrity failure: '+name)
    return m

def checkpoint(step):
    if step not in (0,*STEPS): raise ValueError('Invalid step')
    names=['config.json','data_manifest.json','train.jsonl','dev.jsonl','teacher_revision.json']
    if step: names+=['launch_config.json','latest.pt']+[f'candidate_{s}.pt' for s in STEPS if s<=step]
    if step==1800 and (ROOT/'training_complete.json').exists(): names+=['training_complete.json']
    m={'schema':1,'step':step,'files':{n:info(ROOT/n) for n in names}}
    atomic_json(ROOT/MANIFEST,m)
    persist(m)
    print('LOCAL CHECKPOINT VERIFIED:',step,flush=True)
    return m

def restore(source=None):
    if (ROOT/MANIFEST).exists():
        m=validate(ROOT)
        print('Verified existing local checkpoint:',m['step'],flush=True)
        return m['step']
    if (ROOT/'latest.pt').exists(): raise RuntimeError('Unverified local checkpoint; preserve files and restore from a saved output in a clean session.')
    config=json.loads((ROOT/'config.json').read_text())
    if source:
        paths=[pathlib.Path(source)]
    else:
        paths=[]
    compatible=[]
    for p in paths:
        try:
            c=json.loads((p/'config.json').read_text())
            if c!=config:
                if source: raise ValueError('Saved output uses a different training config')
                continue
            m=validate(p); compatible.append((m['step'],p,m))
        except (OSError,ValueError,KeyError,TypeError) as e:
            if source: raise
            print('Ignoring invalid/incompatible imported checkpoint:',p,str(e),flush=True)
    if not compatible:
        if source: raise RuntimeError('No valid checkpoint at RESUME_FROM')
        print('No compatible imported checkpoint; starting a new run from public V1.',flush=True); return None
    highest=max(x[0] for x in compatible); best=[x for x in compatible if x[0]==highest]
    if len(best)>1: raise RuntimeError('Multiple matching saved outputs; set RESUME_FROM to the intended directory.')
    step,p,m=best[0]
    # Refuse to mix conflicting local data and an imported run.
    for name,expected in m['files'].items():
        dest=ROOT/name
        if dest.exists() and info(dest)!=expected:
            # Config JSON formatting can differ, but never overwrite different configuration.
            if name!='config.json' or json.loads(dest.read_text())!=config: raise RuntimeError('Local/saved file conflict: '+name)
    for name,expected in m['files'].items():
        dest=ROOT/name
        if dest.exists() and info(dest)==expected: continue
        tmp=dest.with_suffix(dest.suffix+'.restore'); shutil.copy2(p/name,tmp)
        if info(tmp)!=expected: raise RuntimeError('Restore checksum failure: '+name)
        tmp.replace(dest)
    atomic_json(ROOT/MANIFEST,m); validate(ROOT)
    print('RESTORED VERIFIED IMPORTED CHECKPOINT:',step,flush=True); return step


# Drive snapshots use immutable content-addressed objects; publish manifest only after all verify.
# No assumptions about Google Drive providing POSIX transaction guarantees.
def drive_root():
    value=os.environ.get('SANAD_DRIVE_ROOT')
    if not value: raise RuntimeError('SANAD_DRIVE_ROOT not configured')
    return pathlib.Path(value)

def copy_verified(src,dest,expected):
    src,dest=pathlib.Path(src),pathlib.Path(dest)
    if dest.exists() and info(dest)==expected:return
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_name(dest.name+'.part')
    shutil.copyfile(src,tmp)
    if info(tmp)!=expected:raise RuntimeError('Copy integrity failure: '+str(dest))
    os.replace(tmp,dest)
    if info(dest)!=expected:raise RuntimeError('Destination integrity failure: '+str(dest))

def persist(m):
    store=drive_root(); objects=store/'objects'; snapshots=store/'snapshots'
    objects.mkdir(parents=True,exist_ok=True);snapshots.mkdir(parents=True,exist_ok=True)
    for name,expected in m['files'].items():
        copy_verified(ROOT/name,objects/expected['sha256'],expected)
    label=f"{m['step']:04d}"+('_complete' if 'training_complete.json' in m['files'] else '')
    # Do not overwrite a different published snapshot in the same named run.
    path=snapshots/(label+'.json')
    if path.exists() and json.loads(path.read_text())!=m:
        raise RuntimeError('Conflicting Drive snapshot: use a different RUN_NAME')
    atomic_json(path,m)
    assert json.loads(path.read_text())==m
    print('DRIVE CHECKPOINT VERIFIED:',label,flush=True)

def restore_drive():
    store=drive_root(); snapshots=store/'snapshots'; objects=store/'objects'
    paths=sorted(snapshots.glob('*.json'))
    if not paths:return False
    path=paths[-1]; m=json.loads(path.read_text())
    if m['schema']!=1 or m['step'] not in (0,*STEPS):raise ValueError('Invalid Drive manifest')
    required={'config.json','data_manifest.json','train.jsonl','dev.jsonl','teacher_revision.json'}
    if m['step']:required|={'latest.pt','launch_config.json'}|{f'candidate_{s}.pt' for s in STEPS if s<=m['step']}
    allowed=required|({'training_complete.json'} if m['step']==1800 else set())
    if not required<=set(m['files'])<=allowed:raise ValueError('Invalid snapshot file set')
    for name,expected in m['files'].items():
        if not re.fullmatch(r'[0-9a-f]{64}',expected['sha256']):raise ValueError('Invalid object hash')
        if info(objects/expected['sha256'])!=expected:raise ValueError('Damaged Drive checkpoint: '+name)
    if json.loads((objects/m['files']['config.json']['sha256']).read_text())!=json.loads((ROOT/'config.json').read_text()):raise ValueError('Drive configuration differs; use a new RUN_NAME')
    for name,expected in m['files'].items():copy_verified(objects/expected['sha256'],ROOT/name,expected)
    if 'training_complete.json' not in m['files'] and (ROOT/'training_complete.json').exists(): (ROOT/'training_complete.json').unlink()
    atomic_json(ROOT/MANIFEST,m);validate(ROOT)
    print('RESTORED DRIVE CHECKPOINT:',path.name,flush=True);return True

def persist_export(archive,outputs):
    store=drive_root(); dest=ROOT/outputs['candidate_directory']; expected=outputs['candidate_files']
    # Export to a uniquely named folder so an incomplete copy cannot replace the last verified result.
    import time
    target=store/'exports'/str(time.time_ns()); target.mkdir(parents=True)
    for name,sha in expected.items():
        meta=info(dest/name);assert meta['sha256']==sha
        copy_verified(dest/name,target/'model'/name,meta)
    copy_verified(archive,target/'review.zip',info(archive))
    copy_verified(ROOT/'selection.json',target/'selection.json',info(ROOT/'selection.json'))
    copy_verified(ROOT/'mteb_submission_disclosure.json',target/'mteb_submission_disclosure.json',info(ROOT/'mteb_submission_disclosure.json'))
    atomic_json(target/'export_manifest.json',outputs)
    atomic_json(store/'latest_export.json',{'directory':str(target),'manifest':outputs})
    print('VERIFIED DRIVE EXPORT:',target,flush=True)
    return target
