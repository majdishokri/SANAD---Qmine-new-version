"""SANAD-Qmine V5: DETECT/LOCATE-inspired diagnostics + convex MFR metric fit.
RF constants and Toeplitz assumptions are deliberately not transferred.
All calculations use fixed-encoder, normalized query/document embeddings.
"""
import numpy as np


def project(w, lo=.75, hi=1.25):
    """Exact (up to floating point) Euclidean projection onto box + mean-one."""
    w=np.asarray(w,dtype=np.float64)
    if w.ndim!=1 or not np.isfinite(w).all() or not 0<lo<1<hi: raise ValueError('invalid projection input')
    a,b=float(w.min()-hi),float(w.max()-lo)
    for _ in range(64):
        t=(a+b)/2
        if np.clip(w-t,lo,hi).mean()>1: a=t
        else: b=t
    return np.clip(w-(a+b)/2,lo,hi)


def features(q,p,n):
    q,p,n=(np.asarray(a,dtype=np.float64) for a in (q,p,n))
    if q.ndim!=2 or q.shape!=p.shape or q.shape!=n.shape or not all(np.isfinite(a).all() for a in (q,p,n)): raise ValueError('invalid embedding arrays')
    return q*(p-n)


def diagnostic(ref,cur,domains,seed=42,blocks=32):
    """Matched baseline residuals; block scores, anchored median, marginal W1.
    Null thresholds are empirical baseline half-split scores (not RF thresholds).
    Descriptive only: blocks depend on encoder basis and W1 does not prove harm.
    """
    ref,cur=np.asarray(ref,float),np.asarray(cur,float); domains=np.asarray(domains)
    if ref.shape!=cur.shape or ref.ndim!=2 or len(ref)!=len(domains) or not np.isfinite(ref).all() or not np.isfinite(cur).all(): raise ValueError('invalid diagnostic inputs')
    parts=np.array_split(np.arange(ref.shape[1]),min(blocks,ref.shape[1]))
    def block(x): return np.stack([x[:,i].sum(1) for i in parts],1)
    rb,cb=block(ref),block(cur); rng=np.random.default_rng(seed)
    levels=np.unique(domains); scale=[]; residual=[]; wasser=[]; thresholds=[]; wthresholds=[]
    probs=np.linspace(.025,.975,20)
    for dom in levels:
        ids=np.flatnonzero(domains==dom); a,b=rb[ids],cb[ids]
        if len(a)<16: raise ValueError('at least 16 calibration examples per domain required')
        s=np.maximum(1.4826*np.median(np.abs(a-np.median(a,0)),0),.002)
        scale.append(s); residual.append((np.median(b,0)-np.median(a,0))/s)
        wasser.append(np.abs(np.quantile(b,probs,axis=0)-np.quantile(a,probs,axis=0)).mean(0)/s)
        null=[]; wn=[]
        for _ in range(64):
            perm=rng.permutation(len(a)); x,y=a[perm[:len(a)//2]],a[perm[len(a)//2:]]
            null.append(np.abs(np.median(x,0)-np.median(y,0))/s)
            wn.append(np.abs(np.quantile(x,probs,axis=0)-np.quantile(y,probs,axis=0)).mean(0)/s)
        thresholds.append(max(.05,float(np.quantile(np.max(null,axis=1),.99))))
        wthresholds.append(max(.05,float(np.quantile(np.max(wn,axis=1),.99))))
    R=np.stack(residual); W=np.stack(wasser); limits=np.array(thresholds)
    inlier=np.max(np.abs(R),axis=1)<=limits
    anchored=int(inlier.sum())>=2
    # Abstain from subtracting common shift when too few trusted domains remain.
    anchor=np.median(R[inlier],axis=0) if anchored else np.zeros(R.shape[1]); relative=R-anchor
    # LOCATE-inspired per-coordinate standardized paired differences. No claim of identifying causal faults.
    delta=cur-ref; coord=[]; agreement=[]
    for dom in levels:
        ids=rng.permutation(np.flatnonzero(domains==dom)); a=delta[ids]; half=len(a)//2
        s=np.maximum(np.std(ref[ids],axis=0),1e-5)
        coord.append(a.mean(0)/s)
        agreement.append(np.sign(a[:half].mean(0))==np.sign(a[half:].mean(0)))
    drift=np.mean(np.abs(coord),axis=0); agree=np.mean(agreement,axis=0)
    # DETECT block evidence adds a bounded stability penalty, never a hard fault label.
    block_risk=np.mean(np.minimum(2,np.abs(relative)/limits[:,None])+np.minimum(2,W/np.asarray(wthresholds)[:,None]),axis=0)
    risk=1+np.minimum(4,drift)*(2-agree)
    for j,idx in enumerate(parts):risk[idx]+=block_risk[j]
    rows={}
    for i,dom in enumerate(levels):
        order=np.sort(np.abs(relative[i])); on=float(order[-1]); off=float(order[-2]) if len(order)>1 else 0.
        rows[str(dom)]={'absolute_max':float(np.abs(R[i]).max()),'relative_max':on,'second_max':off,'baseline_limit':float(limits[i]),'marginal_w1_max':float(W[i].max()),'w1_limit':wthresholds[i],'absolute_shift':bool(not inlier[i]),'relative_pattern':('not_flagged' if on<=limits[i] else ('localized' if off<=limits[i] else 'distributed')) if anchored else 'unanchored','distribution_shift':bool(W[i].max()>wthresholds[i])}
    return risk, {'domain_diagnostics':rows,'anchored':bool(anchored),'anchor_domains':[str(x) for x in levels[inlier]],'largest_drift_coordinates':np.argsort(drift)[-min(20,len(drift)):][::-1].tolist(),'mean_coordinate_risk':float(risk.mean()),'threshold_note':'99th percentile of 64 random baseline half-split maximum statistics; exploratory, not a calibrated deployment false-alarm guarantee.'}


def fit_metric(X,domains,risk,lo=.75,hi=1.25,ridge=.02,margin=.20,max_iter=1500,tol=1e-9):
    """Domain-balanced convex quadratic: .5*sum a_i (x_i^T w-y_i)^2 + ridge/(2d)*sum risk_j(w_j-1)^2.
    Target y=max(unweighted margin,margin); optimization uses dot margin, export uses weighted cosine.
    Exact projection and conservative Lipschitz upper bound via maximum absolute Hessian row sum.
    """
    X=np.asarray(X,float); domains=np.asarray(domains); risk=np.asarray(risk,float)
    if X.ndim!=2 or len(X)!=len(domains) or risk.shape!=(X.shape[1],) or not np.isfinite(X).all() or not np.isfinite(risk).all() or np.any(risk<=0) or ridge<=0: raise ValueError('invalid fit inputs')
    d=X.shape[1]; levels,counts=np.unique(domains,return_counts=True); a=np.zeros(len(X))
    for dom,c in zip(levels,counts): a[domains==dom]=1/(len(levels)*c)
    base=X.sum(1); y=np.maximum(base,margin); reg=ridge*risk/d
    H=X.T@(a[:,None]*X)+np.diag(reg); b=X.T@(a*y)+reg
    L=float(np.max(np.sum(np.abs(H),axis=1))); m=float(reg.min()); w=np.ones(d)
    def obj(v): return float(.5*np.dot(a,(X@v-y)**2)+.5*np.dot(reg,(v-1)**2))
    initial=obj(w)
    # Exact projected-gradient fixed point; no acceleration claim.
    for k in range(1,max_iter+1):
        new=project(w-(H@w-b)/L,lo,hi); change=float(np.linalg.norm(new-w)); w=new
        if change<=tol: break
    residual=float(np.linalg.norm(project(w-(H@w-b)/L,lo,hi)-w)); final=obj(w)
    feasible=bool(np.all(w>=lo-1e-10) and np.all(w<=hi+1e-10) and abs(w.mean()-1)<1e-10)
    ok=bool(feasible and residual<=tol and final<=initial+1e-12)
    return w,{'converged':ok,'iterations':k,'fixed_point_residual':residual,'objective_initial':initial,'objective_final':final,'L_upper':L,'m_lower':m,'contraction_bound':float(1-m/L),'optimizer_distance_bound':float(residual*L/m),'weight_min':float(w.min()),'weight_max':float(w.max()),'weight_mean':float(w.mean()),'max_abs_change':float(np.max(np.abs(w-1))),'feasible':feasible}


def transform(x,w):
    x=np.asarray(x,dtype=np.float32); w=np.asarray(w,dtype=np.float32)
    if x.ndim!=2 or w.shape!=(x.shape[1],) or not np.isfinite(x).all() or not np.isfinite(w).all() or np.any(w<=0): raise ValueError('invalid transform')
    z=x*np.sqrt(w)[None,:]; norms=np.linalg.norm(z,axis=1,keepdims=True)
    if np.any(norms<=1e-12): raise ValueError('zero embedding')
    return z/norms
