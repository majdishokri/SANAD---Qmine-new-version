"""Frozen SANAD model loader, immutable index, and external-pool evaluation."""
import hashlib,json,zipfile
from pathlib import Path
import numpy as np
from sanad_hok import Engine,Memory,Preference,unit,ndcg,key,fixed_point,fit_preference
BASE='MajdiA/SANAD-Qmine'
REV='eb9c705837149b65dc4793b8a80e356333996520'
ORIGINAL_ZIP_SHA='7e8df8f4ccd439f9c50946aa31a87fb9f913748ae63bbd51083eeee885003524'
PREFIX='Represent this sentence for searching relevant passages: '
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def manifest(p):return {str(f.relative_to(p)):sha(f) for f in sorted(p.rglob('*')) if f.is_file()}
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2))

def load_frozen(work,original_zip=None,r1_run=None,device=None):
    import torch
    from sentence_transformers import SentenceTransformer
    from huggingface_hub import snapshot_download
    work=Path(work);work.mkdir(parents=True,exist_ok=True)
    if r1_run is not None:
        r=Path(r1_run);protocol=read(r/'protocol.json');summary=read(r/'summary.json');model_dir=r/'private_candidate'
        if not summary['accepted']:raise ValueError('R1 not accepted; use original V10.2')
        if protocol['query_prefix']!=PREFIX or manifest(model_dir)!=read(r/'candidate_hashes.json'):raise ValueError('R1 identity/hash mismatch')
        provenance={'checkpoint':'FULL R1 accepted','hashes':manifest(model_dir)}
    else:
        if original_zip is None:raise ValueError('Specify verified original adapter ZIP or accepted R1 run')
        zpath=Path(original_zip)
        if sha(zpath)!=ORIGINAL_ZIP_SHA:raise ValueError('Original adapter ZIP SHA256 mismatch')
        with zipfile.ZipFile(zpath) as z:
            protocol=json.loads(z.read('protocol.json'));summary=json.loads(z.read('summary.json'))
            if protocol['model_id']!=BASE or protocol['revision']!=REV or protocol['query_prefix']!=PREFIX or not summary['accepted'] or summary['selected_step']!=200:raise ValueError('checkpoint metadata mismatch')
            adapter=work/'original_adapter.pt';adapter.write_bytes(z.read('private_best_adapter.pt'))
        model_dir=work/'merged_original'
        cached=work/'merged_original_hashes.json'
        if model_dir.exists():
            if not cached.exists() or manifest(model_dir)!=read(cached):raise ValueError('existing merge not verified; remove merge folder and retry')
        else:
            base=Path(snapshot_download(repo_id=BASE,revision=REV,allow_patterns=list(protocol['owner_hashes'])))
            for n,h in protocol['owner_hashes'].items():
                if sha(base/n)!=h:raise ValueError('base file hash mismatch: '+n)
            m=SentenceTransformer(str(base),device='cpu',trust_remote_code=False,local_files_only=True,model_kwargs={'torch_dtype':torch.float32,'use_safetensors':True})
            m.eval().requires_grad_(False);m.max_seq_length=512;m.default_prompt_name=None;m.prompts={'query':PREFIX,'document':''}
            state=torch.load(adapter,map_location='cpu',weights_only=True);targets=summary['targets'];rank=protocol['settings']['rank'];scale=protocol['settings']['alpha']/rank
            if set(state)!={f'{t}.{k}' for t in targets for k in ('A','B')} or sum(t.numel() for t in state.values())!=524288:raise ValueError('adapter shape mismatch')
            with torch.no_grad():
                for t in targets:
                    l=m.get_submodule(t);a=state[t+'.A'];b=state[t+'.B']
                    if not isinstance(l,torch.nn.Linear) or a.shape!=(rank,l.in_features) or b.shape!=(l.out_features,rank) or not torch.isfinite(a).all() or not torch.isfinite(b).all():raise ValueError('invalid LoRA: '+t)
                    l.weight.add_((b.float()@a.float())*scale)
            m.save_pretrained(str(model_dir),safe_serialization=True);del m,state;write(cached,manifest(model_dir))
        provenance={'checkpoint':'V10.2 original accepted step 200, reconstructed FP32','adapter_zip_sha256':ORIGINAL_ZIP_SHA,'hashes':manifest(model_dir),'historical_merge_bit_identity_not_established':True}
    cfg=read(model_dir/'config.json');mods=read(model_dir/'modules.json')
    if cfg['model_type']!='bert' or cfg['hidden_size']!=1024 or cfg['num_hidden_layers']!=24 or not any(x['type'].endswith('.Normalize') for x in mods):raise ValueError('unexpected backbone')
    model_id=digest({'files':provenance['hashes'],'prefix':PREFIX,'max_length':512})
    device=device or ('cuda' if torch.cuda.is_available() else 'cpu')
    model=SentenceTransformer(str(model_dir),device=device,trust_remote_code=False,local_files_only=True,model_kwargs={'torch_dtype':torch.float32,'use_safetensors':True})
    model.eval().requires_grad_(False);model.max_seq_length=512;model.default_prompt_name=None;model.prompts={'query':PREFIX,'document':''}
    if model.get_sentence_embedding_dimension()!=1024 or any(p.requires_grad for p in model.parameters()):raise ValueError('frozen model check failed')
    def encode(texts,is_query):
        if not texts:return np.empty((0,1024),np.float32)
        with torch.inference_mode():
            return model.encode(texts,prompt=PREFIX if is_query else '',batch_size=32,normalize_embeddings=True,convert_to_numpy=True,show_progress_bar=len(texts)>1000).astype(np.float32)
    write(work/'model_provenance.json',dict(provenance,model_id=model_id,query_prefix=PREFIX,max_tokens=512,device=device))
    return model,encode,model_id

def load_r1_partitions(run):
    r=Path(run);parts=read(r/'private_partitions.json');protocol=read(r/'protocol.json')
    if digest(parts)!=protocol['partition_sha256']:raise ValueError('partition hash mismatch')
    seen={}
    for split in ('train','selection','audit'):
        keys={key(t) for rows in parts[split].values() for row in rows for t in [row['q'],*row['positive'],*row['negative']]}
        if any(keys&v for v in seen.values()):raise ValueError('text leakage across splits')
        seen[split]=keys
    return parts

def evaluate_pools(rows_by_source,encode,teacher):
    """Candidate-pool proxy only; not MTEB and not corpus-level evaluation."""
    out={}
    for source,rows in rows_by_source.items():
        if not rows:continue
        texts=list(dict.fromkeys(t for r in rows for t in r['positive']+r['negative']));D=unit(encode(texts,False));lookup={t:i for i,t in enumerate(texts)};Q=unit(encode([r['q'] for r in rows],True));base=[];new=[];bounds=[];fails=0;sep=0;zero=0
        for q,r in zip(Q,rows):
            pairs=sorted(zip(r['positive']+r['negative'],r['grades']),key=lambda x:key(x[0]));d=D[[lookup[t] for t,g in pairs]];g=np.array([g for t,g in pairs]);s=d@q
            z,c=fixed_point(q,d,teacher.predict(q,d,'general'));b=ndcg(s,g);a=ndcg(d@z if c['converged'] else s,g)
            if b is None:continue
            base.append(b);new.append(a);bounds.append(c['error_bound']);fails+=not c['converged']
            # Label-aware hull is a diagnostic only, never supplied to inference.
            from sanad_hok import best_proximity
            if np.any(g>0) and np.any(g==0):
                h=best_proximity(d[g>0],d[g==0]);sep+=h['lower']>1e-8;zero+=h['upper']<=1e-8
        if not base:continue
        out[source]={'queries':len(base),'cosine':float(np.mean(base)),'hok':float(np.mean(new)),'delta':float(np.mean(new)-np.mean(base)),'max_numeric_error':max(bounds),'solver_failures':int(fails),'true_binary_hull_positive_certified':int(sep),'true_binary_hull_zero_within_tolerance':int(zero)}
    if not out:raise ValueError('no valid evaluation queries')
    return {'sources':out,'macro_cosine':float(np.mean([x['cosine'] for x in out.values()])),'macro_hok':float(np.mean([x['hok'] for x in out.values()])), 'macro_delta':float(np.mean([x['delta'] for x in out.values()]))}

def build_index(corpus_jsonl,folder,encode,model_id):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);p=Path(corpus_jsonl)
    docs=[json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    if not docs or any(not isinstance(d.get('id'),str) or not d['id'] or not isinstance(d.get('text'),str) or not d['text'].strip() for d in docs) or len({d['id'] for d in docs})!=len(docs):raise ValueError('corpus requires unique string id and nonempty text')
    docs=[{'id':d['id'],'text':d['text']} for d in docs];cid=digest(docs);meta=folder/'manifest.json'
    if meta.exists():
        a=read(meta)
        if a['model_id']!=model_id or a['corpus_id']!=cid or sha(folder/'vectors.npy')!=a['vectors_sha256'] or sha(folder/'documents.json')!=a['documents_sha256']:raise ValueError('index identity mismatch; create a new folder')
    else:
        D=np.lib.format.open_memmap(folder/'vectors.npy',mode='w+',dtype=np.float32,shape=(len(docs),1024))
        for start in range(0,len(docs),256):D[start:start+256]=unit(encode([d['text'] for d in docs[start:start+256]],False)).astype(np.float32)
        D.flush();del D;write(folder/'documents.json',docs);write(meta,{'model_id':model_id,'corpus_id':cid,'vectors_sha256':sha(folder/'vectors.npy'),'documents_sha256':sha(folder/'documents.json')})
    return docs,np.load(folder/'vectors.npy',mmap_mode='r',allow_pickle=False),cid
