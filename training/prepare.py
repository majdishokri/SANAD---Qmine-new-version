

import json, random, hashlib, re, collections, pathlib
from datasets import load_dataset
from huggingface_hub import HfApi, snapshot_download
from sklearn.feature_extraction.text import TfidfVectorizer
ROOT=pathlib.Path(__file__).resolve().parent
cfg=json.loads((ROOT/'config.json').read_text()); rng=random.Random(cfg['seed']); api=HfApi(token=False)
revisions={}; samples=[]; counts=collections.Counter()
def norm(s): return ' '.join(str(s or '').split()).casefold()
def h(s): return hashlib.sha256(norm(s).encode()).hexdigest()
def rev(repo):
    if repo not in revisions: revisions[repo]=api.dataset_info(repo).sha
    return revisions[repo]
ALLOWED={'sentence-transformers/msmarco-distilbert-margin-mse-sym-mnrl-mean-v2','qiaojin/PubMedQA','azza1625/createdebate-arguments','virattt/financial-qa-10K','MaartenGr/arxiv_nlp'}
def get(repo, config, split='train', streaming=False):
    if repo not in ALLOWED or split!='train': raise ValueError(f'Forbidden training/selection source: {repo}/{split}')
    return load_dataset(repo, config, split=split, revision=rev(repo), streaming=streaming, token=False)
def add(domain,q,p,n,group=None):
    q,p,n=(str(x or '').strip() for x in (q,p,n))
    if min(map(len,(q,p,n)))<15 or len({h(q),h(p),h(n)})<3: return False
    samples.append(dict(domain=domain,q=q,p=p,n=n,group=str(group or h(q))))
    counts[domain]+=1; return True
# Streaming avoids downloading the full large training collection.
# FIX v2.1: general retrieval + expanded PubMedQA artificial training pairs.
repo='sentence-transformers/msmarco-distilbert-margin-mse-sym-mnrl-mean-v2'
seen=set()
for r in get(repo,'triplet-hard',streaming=True).shuffle(seed=42,buffer_size=3000):
    qid=h(r['query'])
    if qid not in seen and add('general',r['query'],r['positive'],r['negative']):
        seen.add(qid)
    if counts['general']>=cfg['max_msmarco']: break
assert counts['general']>=500, 'Insufficient general data'
print('general',counts['general'],flush=True)
repo='qiaojin/PubMedQA'
pairs=[]; seen_q=set(); seen_p=set(); seen_id=set()
for r in get(repo,'pqa_artificial',streaming=True).shuffle(seed=42,buffer_size=3000):
    q=str(r['question'] or '').strip(); ctx=r['context']
    if isinstance(ctx,dict): parts=ctx.get('contexts') or []
    elif isinstance(ctx,list):
        parts=[t for x in ctx if isinstance(x,dict) for t in ([x.get('contexts')] if isinstance(x.get('contexts'),str) else (x.get('contexts') or []))]
    else: parts=[]
    if isinstance(parts,str): parts=[parts]
    pos=' '.join(str(t) for t in parts if t).strip(); gid=str(r['pubid'])
    qh,ph=h(q),h(pos)
    if min(len(q),len(pos))<15 or qh==ph or qh in seen_q or ph in seen_p or gid in seen_id: continue
    seen_q.add(qh); seen_p.add(ph); seen_id.add(gid); pairs.append((q,pos,gid))
    if len(pairs)>=cfg['max_pubmed']: break
assert len(pairs)>=500, f'Only {len(pairs)} valid biomedical pairs'
print('biomedical pairs collected',len(pairs),flush=True)
def bio_dev(gid):
    return int(hashlib.sha256(('biomedical|'+gid).encode()).hexdigest()[:8],16)%5==0
# Mine negatives inside each partition; never use validation passages as training negatives.
for flag in (False,True):
    part=[x for x in pairs if bio_dev(x[2])==flag]
    assert len(part)>=20, 'Insufficient biomedical partition'
    texts=[x[1] for x in part]
    vec=TfidfVectorizer(stop_words='english',max_features=30000,ngram_range=(1,2))
    docs=vec.fit_transform(texts); qs=vec.transform([x[0] for x in part])
    for i,(q,pos,gid) in enumerate(part):
        scores=(qs[i]@docs.T).toarray().ravel(); scores[i]=-1
        for j in scores.argsort()[::-1]:
            if j!=i and add('biomedical',q,pos,texts[j],gid): break
assert counts['biomedical']>=500, f'Only {counts["biomedical"]} valid biomedical triplets'
print('biomedical',counts['biomedical'],flush=True)
# CreateDebate: disputed replies across opposing sides. Partition by debate URL.
# Negative = same-side nonidentical argument (weak negative, not gold irrelevance).
repo='azza1625/createdebate-arguments'
ds=get(repo,'default').select_columns(['argumentId','parentId','argumentBody','argumentSide','argumentTag','debateUrl'])
def argid(v): return str(v).removeprefix('arg')
by_id={argid(r['argumentId']):r for r in ds}
by_side=collections.defaultdict(list)
for r in by_id.values():
    if r['argumentSide'] and len(str(r['argumentBody'] or ''))>=15: by_side[(r['debateUrl'],r['argumentSide'])].append(r)
children=list(by_id.values()); rng.shuffle(children); seen=set()
for r in children:
    if str(r['argumentTag']).casefold()!='disputed': continue
    parent=by_id.get(argid(r['parentId']))
    if not parent or parent['debateUrl']!=r['debateUrl'] or not parent['argumentSide'] or not r['argumentSide'] or parent['argumentSide']==r['argumentSide']: continue
    if h(parent['argumentBody']) in seen: continue
    candidates=[x for x in by_side[(parent['debateUrl'],parent['argumentSide'])] if x['argumentId']!=parent['argumentId']]
    if candidates and add('argument',parent['argumentBody'],r['argumentBody'],rng.choice(candidates)['argumentBody'],r['debateUrl']): seen.add(h(parent['argumentBody']))
    if counts['argument']>=cfg['max_debate']: break
assert counts['argument']>=300, 'Insufficient verified disputed pairs'
print('argument',counts['argument'],flush=True)

# External finance (10-K passages) and post-2020 scientific title/abstract retrieval.
# These are proxies, not FiQA or citation relevance labels.
def partition(domain,g): return int(hashlib.sha256((domain+'|'+g).encode()).hexdigest()[:8],16)%5==0
def new_pairs(domain, pairs):
    for flag in (False,True):
        part=[x for x in pairs if partition(domain,x[2])==flag]
        assert len(part)>=50, (domain,flag,len(part))
        docs=[x[1] for x in part]; v=TfidfVectorizer(stop_words='english',max_features=30000,ngram_range=(1,2))
        X=v.fit_transform(docs); Q=v.transform([x[0] for x in part])
        for i,(q,p,g) in enumerate(part):
            scores=(Q[i]@X.T).toarray().ravel(); scores[i]=-1
            for j in scores.argsort()[::-1]:
                if j!=i and part[j][2]!=g and add(domain,q,p,docs[j],g):break
    assert counts[domain]>=300, (domain,counts[domain])
for domain,repo,cap in [('finance','virattt/financial-qa-10K',cfg['max_finance']),('science','MaartenGr/arxiv_nlp',cfg['max_science'])]:
    pairs=[]; seenq=set(); seenp=set()
    for r in get(repo,'default').shuffle(seed=cfg['seed']):
        if domain=='finance': q,p,g=r['question'],r['context'],str(r['ticker'])
        else:
            if int(r['Years'])<2021:continue
            q,p=r['Titles'],r['Abstracts']; g=h(q)
        q,p=str(q or '').strip(),str(p or '').strip()
        if min(len(q),len(p))<15 or h(q) in seenq or h(p) in seenp:continue
        seenq.add(h(q));seenp.add(h(p));pairs.append((q,p,g))
        if len(pairs)>=cap:break
    new_pairs(domain,pairs)
    print(domain,counts[domain],flush=True)

# Split by query identity or entire debate. Filter exact text collisions in dev.
def dev_group(r): return int(hashlib.sha256((r['domain']+'|'+r['group']).encode()).hexdigest()[:8],16)%5==0
train=[r for r in samples if not dev_group(r)]; dev0=[r for r in samples if dev_group(r)]
train_text={h(r[k]) for r in train for k in ('q','p','n')}
# Disallow exact train/dev text collisions across all source domains.
train_q={h(r['q']) for r in train}
dev=[r for r in dev0 if h(r['q']) not in train_q and not any(h(r[k]) in train_text for k in ('q','p','n'))]
assert not ({(r['domain'],r['group']) for r in train}&{(r['domain'],r['group']) for r in dev})
assert not ({h(r['q']) for r in train}&{h(r['q']) for r in dev})
rng.shuffle(train); rng.shuffle(dev)
for domain in counts:
    assert sum(r['domain']==domain for r in dev)>=50, f'Insufficient dev {domain}'
for name,data in [('train',train),('dev',dev)]:
    (ROOT/f'{name}.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=True)+'\n' for r in data))
    print(name,dict(collections.Counter(r['domain'] for r in data)),flush=True)
manifest={'protocol':cfg['protocol'],'source_revisions':revisions,'sources':{'sentence-transformers/msmarco-distilbert-margin-mse-sym-mnrl-mean-v2':{'config':'triplet-hard','split':'train','domain':'general'},'qiaojin/PubMedQA':{'config':'pqa_artificial','split':'train','domain':'biomedical'},'azza1625/createdebate-arguments':{'config':'default','split':'train','domain':'argument'},'virattt/financial-qa-10K':{'config':'default','split':'train','domain':'finance'},'MaartenGr/arxiv_nlp':{'config':'default','split':'train','domain':'science','filter':'Years>=2021'}},'train_counts':dict(collections.Counter(r['domain'] for r in train)), 'dev_counts':dict(collections.Counter(r['domain'] for r in dev)), 'file_sha256':{n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ['train.jsonl','dev.jsonl']},'limitations':'PubMedQA artificial QA pairs with weak lexical negatives; no target benchmark datasets loaded; exact train/dev dedup only; external near-duplicate and upstream benchmark overlap not audited; V1 inherited SciFact exposure; SciFact retention not measured; dispute negative is weakly labeled.'}
assert set(revisions)==ALLOWED
(ROOT/'data_manifest.json').write_text(json.dumps(manifest,indent=2))
snapshot_download(cfg['base'],revision=cfg['revision'],ignore_patterns=['*.bin','*.onnx','*.h5','*.ot'],token=False)
print('Data prepared and base weights cached.',flush=True)
