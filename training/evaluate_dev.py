import sys, pathlib, json, math, gc
import numpy as np, torch
from sentence_transformers import SentenceTransformer
ROOT=pathlib.Path(__file__).resolve().parent; C=json.loads((ROOT/'config.json').read_text())

def base():
    model=SentenceTransformer(C['base'],revision=C['revision'],device='cuda:0',model_kwargs={'torch_dtype':torch.float32},local_files_only=True)
    model.max_seq_length=C['eval_max_tokens']; model.eval(); return model

def apply(model,step):
    if step==0:return
    delta=torch.load(ROOT/f'candidate_{step}.pt',map_location='cpu',weights_only=True)
    params=dict(model.named_parameters())
    with torch.no_grad():
        for k,v in delta.items(): params[k].copy_(v)

def encode(model,texts):
    for batch in (32,16,8,4,2,1):
        try:return model.encode(texts,batch_size=batch,normalize_embeddings=True,prompt='',show_progress_bar=False,convert_to_numpy=True)
        except torch.cuda.OutOfMemoryError:
            gc.collect(); torch.cuda.empty_cache()
    raise RuntimeError('Validation OOM at all batch sizes')

def evaluate(model,rows):
    result={}
    domains=sorted({r['domain'] for r in rows})
    selected=[r for dom in domains for r in [x for x in rows if x['domain']==dom][:C['dev_cap']]]
    docs=list(dict.fromkeys([r[k] for r in selected for k in ('p','n')]+[r[k] for r in rows for k in ('p','n')]))[:C['dev_pool_cap']]
    docset=set(docs); assert all(r[k] in docset for r in selected for k in ('p','n'))
    index={d:i for i,d in enumerate(docs)}; d=encode(model,docs)
    for dom in sorted({r['domain'] for r in rows}):
        data=[r for r in rows if r['domain']==dom][:C['dev_cap']]
        q=encode(model,[C['query_prefix']+r['q'] for r in data]); s=q@d.T
        pos=np.array([index[r['p']] for r in data]); neg=np.array([index[r['n']] for r in data]); y=s[np.arange(len(data)),pos]
        ranks=(s>=y[:,None]).sum(1) # conservative tie handling; includes target
        ndcg=np.where(ranks<=10,1/np.log2(ranks+1),0)
        result[dom]={'n':len(data),'candidate_count':len(docs),'recall_at_10':float((ranks<=10).mean()),'median_rank':float(np.median(ranks)),'proxy_ndcg_at_10':float(ndcg.mean()),'triplet_accuracy':float((y>s[np.arange(len(data)),neg]).mean())}
    return result
if __name__=='__main__':
    rows=[json.loads(x) for x in (ROOT/'dev.jsonl').read_text(encoding='utf-8').split('\n') if x.strip()]
    for step in map(int,sys.argv[1:]):
        output=ROOT/f'validation_{step}.json'
        if output.exists():continue
        model=base(); apply(model,step); scores=evaluate(model,rows)
        tmp=output.with_suffix('.tmp'); tmp.write_text(json.dumps(scores,indent=2)); tmp.replace(output)
        print(step,json.dumps(scores),flush=True); del model; gc.collect(); torch.cuda.empty_cache()
