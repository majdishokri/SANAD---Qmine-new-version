"""SANAD-HOK V14: query-time convex ranking, best-proximity diagnostics and scoped memory.
No target labels are consumed by search(). All numerical certificates are conditional on predicted preferences.
"""
from __future__ import annotations
import hashlib, json, sqlite3, unicodedata, re
from pathlib import Path
import numpy as np

VERSION='14.0'
EPS=1e-12

def key(s):
    return hashlib.sha256(unicodedata.normalize('NFKC',re.sub(r'\s+',' ',str(s)).strip()).casefold().encode()).hexdigest()

def unit(x):
    x=np.asarray(x,dtype=np.float64)
    if not np.isfinite(x).all(): raise ValueError('nonfinite embedding')
    n=np.linalg.norm(x,axis=-1,keepdims=True)
    if np.any(n<=EPS): raise ValueError('zero embedding')
    return x/n

def features(q,d):
    d=np.asarray(d);q=np.asarray(q)
    return np.concatenate([np.sqrt(d.shape[-1])*d*q,np.abs(d-q)],axis=-1)

class Preference:
    """Ridge regression of grade-group mean pair differences; source-balanced, query-balanced.
    A unit Gaussian prior on the correction coefficients fixes ridge=1 in summed loss.
    This is a design convention, not a claim of statistical optimality.
    """
    def __init__(self,weights,model_id):
        self.weights={k:np.asarray(v,dtype=np.float64) for k,v in weights.items()};self.model_id=str(model_id)
        if not self.weights or any(v.ndim!=1 or not np.isfinite(v).all() for v in self.weights.values()): raise ValueError('invalid weights')
    def predict(self,q,D,intent='general'):
        if intent not in self.weights: raise ValueError('unsupported intent: '+intent)
        return D@q+features(q,D)@self.weights[intent]
    def save(self,p):
        np.savez_compressed(p,model_id=np.array(self.model_id),**self.weights)
    @classmethod
    def load(cls,p,model_id):
        with np.load(p,allow_pickle=False) as a:
            if str(a['model_id'])!=model_id: raise ValueError('teacher/model identity mismatch')
            return cls({k:a[k] for k in a.files if k!='model_id'},model_id)

def fit_preference(rows_by_source,encode,model_id):
    """rows are R1 train only; each grade group contributes one mean feature."""
    blocks={}
    for source,rows in rows_by_source.items():
        if not rows: continue
        Q=unit(encode([r['q'] for r in rows],True)); docs=list(dict.fromkeys(t for r in rows for t in r['positive']+r['negative']))
        D=unit(encode(docs,False)); ix={t:i for i,t in enumerate(docs)}; X=[];Y=[];W=[]
        for q,r in zip(Q,rows):
            ds=D[[ix[t] for t in r['positive']+r['negative']]];g=np.asarray(r['grades'],float)
            if len(g)!=len(ds) or not np.isfinite(g).all(): raise ValueError('invalid grades')
            vals=np.unique(g); fs=features(q,ds); means={v:(fs[g==v].mean(0),float((ds[g==v]@q).mean())) for v in vals}
            pairs=[(a,b) for a in vals for b in vals if a>b]
            for a,b in pairs:
                fa,sa=means[a];fb,sb=means[b];X.append(fa-fb);Y.append((a-b)/(vals[-1]-vals[0])-(sa-sb));W.append(1/len(pairs))
        if X: blocks[source]=(np.array(X,np.float32),np.array(Y,np.float64),np.array(W,np.float64))
    if not blocks: raise ValueError('no preference training pairs')
    # Source selection is explicit and semantic; general pools all sources.
    modes={'general':list(blocks)}
    for mode,terms in [('argument',('debate','argkp','argument')),('biomedical',('relish','clinical','bio','trec')),('product',('esci','amazon'))]:
        names=[s for s in blocks if any(t in s.lower() for t in terms)]
        if names:modes[mode]=names
    weights={}
    for mode,names in modes.items():
        dim=blocks[names[0]][0].shape[1]; H=np.eye(dim);rhs=np.zeros(dim); mass=sum(blocks[s][2].sum() for s in names)/len(names)
        for s in names:
            X,y,w=blocks[s];w=w*(mass/w.sum());
            for start in range(0,len(X),1024):
                a=X[start:start+1024].astype(np.float64); b=w[start:start+1024]; c=a*np.sqrt(b[:,None]);H+=c.T@c;rhs+=a.T@(b*y[start:start+1024])
        weights[mode]=np.linalg.solve(H,rhs)
        print('fit',mode,'sources',names,'pairs',sum(len(blocks[s][0]) for s in names),flush=True)
    return Preference(weights,model_id)

def best_proximity(A,B,tol=1e-8,max_iter=512):
    """Frank-Wolfe minimum norm on conv(A)-conv(B). Feasible pair, primal/dual distance bounds.
    The lower bound uses min_z <w/||w||,z>, not a stagnation test.
    """
    A=np.asarray(A,float); B=np.asarray(B,float)
    if tol<=0 or max_iter<0 or not np.isfinite(A).all() or not np.isfinite(B).all() or A.ndim!=2 or B.ndim!=2 or not len(A) or not len(B) or A.shape[1]!=B.shape[1]:raise ValueError('bad hulls')
    a=A[0].copy(); b=B[0].copy(); lower=0.
    for k in range(max_iter+1):
        w=a-b;upper=float(np.linalg.norm(w));
        if upper<=EPS: return dict(a=a,b=b,lower=0.,upper=upper,gap=upper,iterations=k,converged=upper<=tol)
        i=int(np.argmin(A@w));j=int(np.argmax(B@w));v=A[i]-B[j]
        lower=max(lower,0.,min(upper,float(w@v/upper)));gap=upper-lower
        if gap<=tol or k==max_iter: return dict(a=a,b=b,lower=lower,upper=upper,gap=gap,iterations=k,converged=gap<=tol)
        step=v-w;den=float(step@step)
        if den<=EPS: return dict(a=a,b=b,lower=lower,upper=upper,gap=gap,iterations=k,converged=False)
        t=float(np.clip(-w@step/den,0,1));a=(1-t)*a+t*A[i];b=(1-t)*b+t*B[j]

def fixed_point(q,D,teacher,k=10,tol=1e-7,max_iter=2000):
    """HOK-style explicit contraction for anchored squared-hinge rank loss.
    J(z)=.5||z-q||² + .5 sum_i w_i [m_i - <a_i,z>]_+².
    H=I+A^T diag(w) A bounds all generalized Hessians, L<=1+sum w||a||².
    T=I-grad J/L is contractive with c=1-1/L; ||z-z*||<=L||z-Tz||=||grad J||.
    All preference constraints are inferred, not relevance judgments.
    """
    q=unit(q); D=unit(D); teacher=np.asarray(teacher,float)
    if D.ndim!=2 or q.ndim!=1 or D.shape[1]!=len(q) or not len(D) or teacher.shape!=(len(D),) or not np.isfinite(teacher).all() or k<1 or tol<=0 or max_iter<0:raise ValueError('bad inputs')
    order=np.argsort(-teacher,kind='stable');top=order[:k];rest=order[k:];bps=None; pairs=[];margins=[];weights=[]
    if len(rest) and teacher[top[-1]]>teacher[rest[0]]:
        bps=best_proximity(D[top],D[rest])
    # A certified geometric lower bound on the predicted partition's max margin.
    for i in top:
        for j in rest:
            diff=teacher[i]-teacher[j]
            if diff>0:pairs.append((i,j));margins.append(min(2.,max(0. if bps is None else bps['lower'],diff)));weights.append(min(2.,diff))
    for pos,i in enumerate(top):
        for j in top[pos+1:]:
            diff=teacher[i]-teacher[j]
            if diff>0:pairs.append((i,j));margins.append(min(2.,diff));weights.append(min(2.,diff))
    if not pairs: return q,dict(converged=True,error_bound=0.,iterations=0,contraction=0.,hull=None,pairs=0,rank_certificate=False)
    ij=np.asarray(pairs); A=D[ij[:,0]]-D[ij[:,1]]; m=np.asarray(margins); w=np.asarray(weights);w/=w.sum()
    L=1+float(w@np.einsum('ij,ij->i',A,A)); z=q.copy()
    for it in range(max_iter+1):
        h=np.maximum(m-A@z,0.);grad=z-q-A.T@(w*h);error=float(np.linalg.norm(grad))
        if error<=tol or it==max_iter:break
        z=z-grad/L
    scores=D@z;rank=np.argsort(-scores,kind='stable'); kk=min(k,len(D)); # certificate: ordered top-k incl boundary vs exact optimizer
    gaps=scores[rank[:kk-1]]-scores[rank[1:kk]]
    if len(rank)>kk:gaps=np.r_[gaps,scores[rank[kk-1]]-scores[rank[kk]]]
    cert=bool(np.all(gaps>2*error))
    return z,dict(converged=error<=tol,error_bound=error,iterations=it,contraction=1-1/L,hull=None if bps is None else {a:bps[a] for a in ('lower','upper','gap','iterations','converged')},pairs=len(pairs),rank_certificate=cert,objective=float(.5*np.sum((z-q)**2)+.5*w@(h*h)))

class Memory:
    """Private per-scope SQLite. Inferred tags/exposures never become verified labels.
    Feedback is query-document specific, and only explicit feedback affects future ranking.
    """
    def __init__(self,path,model_id,corpus_id):
        self.db=sqlite3.connect(str(path));self.model_id=model_id;self.corpus_id=corpus_id
        self.db.executescript('''CREATE TABLE IF NOT EXISTS context(model TEXT, corpus TEXT, PRIMARY KEY(model,corpus));
        CREATE TABLE IF NOT EXISTS queries(scope TEXT, intent TEXT, qid TEXT, text TEXT, vec BLOB, PRIMARY KEY(scope,intent,qid));
        CREATE TABLE IF NOT EXISTS exposure(scope TEXT,intent TEXT,qid TEXT,doc TEXT,seen INTEGER,rank INTEGER,score REAL,tag TEXT, PRIMARY KEY(scope,intent,qid,doc));
        CREATE TABLE IF NOT EXISTS feedback(scope TEXT,intent TEXT,qid TEXT,doc TEXT,grade INTEGER, PRIMARY KEY(scope,intent,qid,doc));''')
        saved=self.db.execute('SELECT model,corpus FROM context').fetchall()
        if saved and saved!=[(model_id,corpus_id)]:self.db.close();raise ValueError('memory belongs to different model/corpus')
        self.db.execute('INSERT OR IGNORE INTO context VALUES (?,?)',(model_id,corpus_id));self.db.commit()
    def record(self,scope,intent,query,q,rows):
        qid=key(query)
        with self.db:
            self.db.execute('INSERT OR IGNORE INTO queries VALUES (?,?,?,?,?)',(scope,intent,qid,query,np.asarray(q,dtype='<f8').tobytes()))
            self.db.executemany('''INSERT INTO exposure VALUES (?,?,?,?,1,?,?,?) ON CONFLICT(scope,intent,qid,doc) DO UPDATE SET seen=seen+1,rank=excluded.rank,score=excluded.score,tag=excluded.tag''',[(scope,intent,qid,r['id'],i+1,r['score'],'predicted_top10' if i<10 else 'observed') for i,r in enumerate(rows)])
        return qid
    def label(self,scope,intent,qid,doc,grade):
        if grade not in (0,1,2):raise ValueError('grade must be 0,1,2')
        if not self.db.execute('SELECT 1 FROM exposure WHERE scope=? AND intent=? AND qid=? AND doc=?',(scope,intent,qid,doc)).fetchone():raise ValueError('feedback requires a recorded exposure')
        with self.db:self.db.execute('INSERT OR REPLACE INTO feedback VALUES (?,?,?,?,?)',(scope,intent,qid,doc,grade))
    def evidence(self,scope,intent,q,ids,query=None,transfer=True):
        idx={d:i for i,d in enumerate(ids)};num=np.zeros(len(ids));den=np.zeros(len(ids))
        for doc,grade,buf,qid in self.db.execute('SELECT f.doc,f.grade,q.vec,f.qid FROM feedback f JOIN queries q USING(scope,intent,qid) WHERE f.scope=? AND f.intent=?',(scope,intent)):
            if doc not in idx or (not transfer and qid!=key(query)):continue
            v=np.frombuffer(buf,dtype='<f8');sim=max(0.,float(q@v))**2;i=idx[doc];num[i]+=sim*(grade-1);den[i]+=sim
        return num/(1+den),den
    def shortlist(self,scope,intent,q,limit):
        """Approximate graph recall: nearest prior query, then its exposure neighbors.
        No inferred exposure is treated as a relevance label. Explicit opt-in only.
        """
        rows=self.db.execute('SELECT qid,vec FROM queries WHERE scope=? AND intent=?',(scope,intent)).fetchall()
        if not rows:return []
        ranked=sorted(((float(q@np.frombuffer(v,dtype='<f8')),qid) for qid,v in rows),key=lambda x:(-x[0],x[1]))
        out=[]; seen=set()
        for sim,qid in ranked:
            if sim<=0:break
            for (doc,) in self.db.execute('SELECT doc FROM exposure WHERE scope=? AND intent=? AND qid=? ORDER BY rank,doc',(scope,intent,qid)):
                if doc not in seen:seen.add(doc);out.append(doc)
                if len(out)>=limit:return out
        return out
    def cached_query(self,scope,intent,query):
        r=self.db.execute('SELECT vec FROM queries WHERE scope=? AND intent=? AND qid=?',(scope,intent,key(query))).fetchone()
        return None if r is None else unit(np.frombuffer(r[0],dtype='<f8'))
    def related(self,scope,intent,doc,limit=10):
        return self.db.execute('''SELECT b.doc,COUNT(*) FROM exposure a JOIN exposure b USING(scope,intent,qid) WHERE a.scope=? AND a.intent=? AND a.doc=? AND b.doc<>? GROUP BY b.doc ORDER BY COUNT(*) DESC,b.doc LIMIT ?''',(scope,intent,doc,doc,limit)).fetchall()
    def topics(self,scope,intent,doc,limit=20):
        """Query-derived associations; provenance is explicit, not truth labels."""
        rows=self.db.execute("SELECT q.text,e.tag,e.seen,e.rank,f.grade FROM exposure e JOIN queries q USING(scope,intent,qid) LEFT JOIN feedback f USING(scope,intent,qid,doc) WHERE e.scope=? AND e.intent=? AND e.doc=? ORDER BY e.seen DESC,e.rank,q.qid LIMIT ?",(scope,intent,doc,limit)).fetchall()
        return [dict(query=q,association=tag,seen=n,rank=r,verified_grade=g) for q,tag,n,r,g in rows]
    def confirmed(self,scope,intent,query):
        return dict(self.db.execute('SELECT doc,grade FROM feedback WHERE scope=? AND intent=? AND qid=?',(scope,intent,key(query))).fetchall())
    def clear_scope(self,scope):
        with self.db:
            for table in ('feedback','exposure','queries'):self.db.execute(f'DELETE FROM {table} WHERE scope=?',(scope,))
    def close(self):self.db.close()

class Engine:
    def __init__(self,docs,vectors,encode,model_id,teacher,memory=None):
        self.docs=docs;self.D=np.asarray(vectors);self.encode=encode;self.model_id=model_id;self.teacher=teacher;self.memory=memory
        if not docs or len(docs)!=len(self.D) or len({d['id'] for d in docs})!=len(docs) or (teacher is not None and teacher.model_id!=model_id) or self.D.ndim!=2:raise ValueError('index identity/shape invalid')
        if not np.isfinite(self.D).all() or not np.allclose(np.linalg.norm(self.D,axis=1),1,atol=1e-5):raise ValueError('index must contain normalized finite embeddings')
    def search(self,query,intent='general',scope=None,adaptive=False,candidates=100,limit=10,approximate=False,transfer=True):
        if (adaptive or approximate) and (self.memory is None or not scope):raise ValueError('adaptive mode requires explicit memory scope')
        if approximate and not adaptive:raise ValueError('approximate graph retrieval requires adaptive mode')
        if not isinstance(query,str) or not query.strip() or candidates<1 or limit<1:raise ValueError('bad request')
        cached=self.memory.cached_query(scope,intent,query) if adaptive else None
        q=unit(self.encode([query],True)[0]) if cached is None else cached
        ids=[d['id'] for d in self.docs]; idmap={d:i for i,d in enumerate(ids)}
        count=min(len(ids),max(candidates,limit)); graph_used=False
        pool=np.arange(len(ids));
        if approximate:
            proposed=self.memory.shortlist(scope,intent,q,count)
            if len(proposed)>=count:
                pool=np.array([idmap[d] for d in proposed if d in idmap],dtype=int);graph_used=len(pool)>=count
                if not graph_used:pool=np.arange(len(ids))
        base=np.empty(len(pool),dtype=np.float64)
        for start in range(0,len(pool),8192):
            batch=pool[start:start+8192];base[start:start+len(batch)]=self.D[batch]@q
        ix=pool[np.lexsort((np.asarray(ids)[pool],-base))[:count]]
        if adaptive:
            confirmed=self.memory.confirmed(scope,intent,query);extra=[idmap[d] for d,g in confirmed.items() if d in idmap and g>0];ix=np.array(list(dict.fromkeys([*ix,*extra])),dtype=int)
        D=self.D[ix];base=D@q;teacher=base.copy() if self.teacher is None else self.teacher.predict(q,D,intent)
        evidence=np.zeros(len(ix));support=np.zeros(len(ix))
        if adaptive:evidence,support=self.memory.evidence(scope,intent,q,[ids[i] for i in ix],query=query,transfer=transfer);teacher=teacher+evidence
        # No independent preference evidence means no speculative query change.
        if self.teacher is None and not np.any(evidence):
            scores=base;cert=dict(converged=True,error_bound=0.,iterations=0,pairs=0,hull=None,rank_certificate=False,fallback='no_preference_evidence')
        else:
            z,cert=fixed_point(q,D,teacher);scores=D@z
            if not cert['converged']:scores=base;cert['fallback']='cosine';cert['rank_certificate']=False
        order=np.lexsort((np.asarray([ids[i] for i in ix]),-scores));rows=[dict(id=ids[ix[j]],text=self.docs[ix[j]]['text'],score=float(scores[j]),cosine=float(base[j]),predicted_preference=float(teacher[j]),feedback_support=float(support[j])) for j in order]
        if adaptive:self.memory.record(scope,intent,query,q,rows)
        return dict(query_id=key(query),results=rows[:limit],candidate_count=len(ix),certificate=cert,mode='adaptive' if adaptive else 'frozen',intent=intent,graph_shortlist_used=graph_used,query_cache_hit=cached is not None,corpus_scored=len(pool),corpus_size=len(ids),scope=scope if adaptive else None)

def ndcg(scores,grades,k=10):
    s=np.asarray(scores);g=np.asarray(grades);order=np.argsort(-s,kind='stable')[:k];discount=1/np.log2(np.arange(2,len(order)+2)); ideal=float((np.exp2(np.sort(g)[::-1][:k])-1)@discount)
    return float((np.exp2(g[order])-1)@discount/ideal) if ideal>0 else None
