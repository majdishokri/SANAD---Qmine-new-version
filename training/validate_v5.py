"""Frozen calibration + proxy selection + separate confirmation gate."""
import os,sys,json,hashlib,pathlib,random,gc
import numpy as np
import torch
from evaluate_dev import base,apply,encode
from calibration_v5 import features,diagnostic,fit_metric,transform
from backup import atomic_json
ROOT=pathlib.Path(__file__).resolve().parent
C=json.loads((ROOT/'config.json').read_text()); CAL=json.loads((ROOT/'calibration_config.json').read_text())
DOM=sorted(C['domain_weights'])

def read(name):
    with (ROOT/name).open(encoding='utf-8') as f:return [json.loads(x) for x in f if x.strip()]
def h(s):return hashlib.sha256(' '.join(s.split()).casefold().encode()).hexdigest()
def rowtexts(r):return {h(r[k]) for k in ('q','p','n')}
def split_dev(rows):
    # Preserve source group identities; select deterministic groups before inspecting any scores.
    select=[]; audit=[]
    for d in DOM:
        part=[r for r in rows if r['domain']==d]; groups=sorted({r['group'] for r in part},key=lambda g:h('v5-audit|'+d+'|'+g))
        if len(groups)<2:raise ValueError(f'{d}: need at least two independent dev groups')
        n=max(1,round(.35*len(groups))); aud=set(groups[:n]); select.extend(r for r in part if r['group'] not in aud); audit.extend(r for r in part if r['group'] in aud)
    # Remove any exact q/p/n text shared with selection; no audit leakage through candidate pool.
    seen=set().union(*(rowtexts(r) for r in select)); audit=[r for r in audit if not rowtexts(r)&seen]
    for d in DOM:
        for name,part in [('selection',select),('audit',audit)]:
            if sum(r['domain']==d for r in part)<CAL['min_holdout_rows']:raise ValueError(f'{d}: insufficient {name} rows after disjoint split; do not weaken gate after inspecting scores')
    assert not ({(r['domain'],r['group']) for r in select}&{(r['domain'],r['group']) for r in audit})
    return select,audit

def fit_rows():
    rows=read('train.jsonl'); rng=random.Random(C['seed']); out=[]
    for d in DOM:
        part=[r for r in rows if r['domain']==d]; rng.shuffle(part); out.extend(part[:CAL['fit_per_domain']])
    return out

def embed_fit(model,rows):
    q=encode(model,[C['query_prefix']+r['q'] for r in rows]); docs=list(dict.fromkeys(r[k] for r in rows for k in ('p','n'))); index={s:i for i,s in enumerate(docs)}; d=encode(model,docs)
    return features(q,d[[index[r['p']] for r in rows]],d[[index[r['n']] for r in rows]])

def embed_eval(model,rows):
    selected=[r for dom in DOM for r in [x for x in rows if x['domain']==dom][:C['dev_cap']]]
    docs=list(dict.fromkeys([r[k] for r in selected for k in ('p','n')]+[r[k] for r in rows for k in ('p','n')]))[:C['dev_pool_cap']]
    index={d:i for i,d in enumerate(docs)}; assert all(r[k] in index for r in selected for k in ('p','n'))
    q=encode(model,[C['query_prefix']+r['q'] for r in selected]); d=encode(model,docs)
    return q,d,selected,index

def metrics(cache,w=None):
    q,d,rows,idx=cache
    if w is not None:q,d=transform(q,w),transform(d,w)
    out={}
    for dom in DOM:
        ids=np.array([i for i,r in enumerate(rows) if r['domain']==dom]); data=[rows[i] for i in ids]; pos=np.array([idx[r['p']] for r in data]); neg=np.array([idx[r['n']] for r in data]); s=q[ids]@d.T; y=s[np.arange(len(ids)),pos]
        # Count the known positive explicitly; all exact-identical documents are deduplicated by string.
        ranks=(s>=y[:,None]).sum(1); ndcg=np.where(ranks<=10,1/np.log2(ranks+1),0)
        out[dom]={'n':len(ids),'candidate_count':len(d),'recall_at_10':float((ranks<=10).mean()),'median_rank':float(np.median(ranks)),'proxy_ndcg_at_10':float(ndcg.mean()),'triplet_accuracy':float((y>s[np.arange(len(ids)),neg]).mean())}
    return out

def prepare():
    select,audit=split_dev(read('dev.jsonl')); fit=fit_rows(); m=base(); X=embed_fit(m,fit)
    np.save(ROOT/'baseline_fit_features.npy',X,allow_pickle=False)
    atomic_json(ROOT/'calibration_split.json',{'fit_counts':{d:sum(r['domain']==d for r in fit) for d in DOM},'selection_counts':{d:sum(r['domain']==d for r in select) for d in DOM},'audit_counts':{d:sum(r['domain']==d for r in audit) for d in DOM},'policy':'group-disjoint selection/audit; exact shared q/p/n excluded from audit; source train only for metric fit','fit_order_sha256':hashlib.sha256(json.dumps(fit,sort_keys=True).encode()).hexdigest()})

def candidate(step):
    fit=fit_rows(); select,_=split_dev(read('dev.jsonl')); ref=np.load(ROOT/'baseline_fit_features.npy',allow_pickle=False); manifest=json.loads((ROOT/'calibration_split.json').read_text()); assert hashlib.sha256(json.dumps(fit,sort_keys=True).encode()).hexdigest()==manifest['fit_order_sha256']; m=base(); apply(m,step)
    X=ref if step==0 else embed_fit(m,fit); domains=np.array([r['domain'] for r in fit]); risk,diag=diagnostic(ref,X,domains,seed=C['seed']); w,solver=fit_metric(X,domains,risk,lo=CAL['lo'],hi=CAL['hi'],ridge=CAL['ridge'],margin=CAL['target_margin'],max_iter=CAL['max_iter'],tol=CAL['tol'])
    cache=embed_eval(m,select); result={'step':step,'raw':metrics(cache),'diagnostics':diag,'solver':solver,'calibrated':None,'weights':None}
    if solver['converged']:
        result['calibrated']=metrics(cache,w); result['weights']=w.tolist()
    atomic_json(ROOT/f'calibration_{step}.json',result); print(step,'solver',solver,'raw',result['raw'],'calibrated',result['calibrated'],flush=True)
    del m,cache;gc.collect();torch.cuda.empty_cache()

def score(m):
    vals=[m[d]['proxy_ndcg_at_10'] for d in DOM];return min(vals),sum(vals)/len(vals)
def passes(m,b):return all(m[d]['proxy_ndcg_at_10']>=b[d]['proxy_ndcg_at_10']-C['retention_tolerance'] for d in DOM) and score(m)[0]>=score(b)[0]+C['min_proxy_gain']

def export():
    from sentence_transformers import SentenceTransformer,models
    from torch import nn
    import shutil
    steps=[0]+C['candidate_steps']; results={}; ws={}; details={}
    for step in steps:
        r=json.loads((ROOT/f'calibration_{step}.json').read_text()); results[str(step)]=r['raw'];details[str(step)]={'diagnostics':r['diagnostics'],'solver':r['solver']}
        if r['calibrated'] is not None: key=f'{step}_cal';results[key]=r['calibrated'];ws[key]=r['weights']
    baseline=results['0']; eligible=[k for k,v in results.items() if k!='0' and passes(v,baseline)]
    def key(k):return (*score(results[k]),-int(k.split('_')[0]),int('_' not in k))
    proposed=max(eligible,key=key) if eligible else '0'
    # Freeze one candidate before any audit scoring; no runner-up or retuning on audit results.
    atomic_json(ROOT/'preaudit_selection.json',{'proposed':proposed,'eligible':eligible,'selection_scores':results})
    _,audit=split_dev(read('dev.jsonl')); m=base(); base_audit=metrics(embed_eval(m,audit)); audit_scores={'0':base_audit}
    if proposed!='0':
        apply(m,int(proposed.split('_')[0])); audit_scores[proposed]=metrics(embed_eval(m,audit),ws.get(proposed)); del m;gc.collect();torch.cuda.empty_cache()
    else:del m;gc.collect();torch.cuda.empty_cache()
    chosen=proposed if proposed=='0' or passes(audit_scores[proposed],base_audit) else '0'; step=int(chosen.split('_')[0]); w=ws.get(chosen)
    model=base();apply(model,step);model.float();model.eval();model.prompts={'query':C['query_prefix'],'document':''};model.default_prompt_name=None
    probes=[C['query_prefix']+'What is a calibration reference?','A fixed reference can detect changes.','Evidence retrieval uses document relevance.']; original=encode(model,probes)
    if w is not None:
        # Standard ST modules, no custom model code; shared positive diagonal transform then L2 norm.
        dim=len(w); dense=models.Dense(dim,dim,bias=False,activation_function=nn.Identity());
        with torch.no_grad():dense.linear.weight.copy_(torch.diag(torch.sqrt(torch.tensor(w,dtype=torch.float32))))
        model.add_module(str(len(model)),dense.to(model.device));model.add_module(str(len(model)),models.Normalize().to(model.device));model.eval()
    expected=original if w is None else transform(original,w)
    dest=ROOT/'SANAD-Qmine-V5-candidate'; tmp=ROOT/'SANAD-Qmine-V5-export-tmp'
    if tmp.exists():shutil.rmtree(tmp)
    model.save_pretrained(str(tmp),safe_serialization=True); del model;gc.collect();torch.cuda.empty_cache()
    loaded=SentenceTransformer(str(tmp),device='cuda:0',model_kwargs={'torch_dtype':torch.float32},local_files_only=True);loaded.max_seq_length=C['eval_max_tokens'];loaded.eval(); actual=encode(loaded,probes)
    assert actual.shape==expected.shape and np.allclose(actual,expected,atol=2e-5,rtol=2e-4),'Export transform mismatch';err=float(np.max(np.abs(actual-expected)));del loaded
    if dest.exists():shutil.rmtree(dest)
    tmp.rename(dest)
    out={'selected_step':step,'selected_variant':chosen,'status':'candidate_selected' if chosen!='0' else 'retain_v1','proposed_variant':proposed,'per_domain':results,'audit_per_domain':audit_scores,'audit_passed':bool(chosen==proposed),'eligible':eligible,'diagnostics':details,'worst_proxy_by_step':{k:score(v)[0] for k,v in results.items()},'macro_proxy_by_step':{k:score(v)[1] for k,v in results.items()},'selection_rule':'max worst domain, >=0.5pp gain, <=1pp loss per domain; one frozen candidate must pass same gate on separate audit groups or retain V1; no retries','limitations':'Audit used as confirmation gate, not final unbiased test; single known positive, weak labels, exact dedup only; not official MTEB; no SciFact retention guarantee. DETECT/LOCATE diagnostics exploratory; learned diagonal weights are basis dependent.','calibration_weights':w,'export_probe_max_abs_error':err,'candidate_files':{str(p.relative_to(dest)):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in dest.rglob('*') if p.is_file()},'candidate_path':str(dest)}
    atomic_json(ROOT/'selection.json',out);print(json.dumps({k:v for k,v in out.items() if k not in ('per_domain','diagnostics','calibration_weights','candidate_files')},indent=2),flush=True)

if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='export':export()
    else:
        for s in map(int,sys.argv[1:]):candidate(s)
