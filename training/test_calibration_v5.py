import numpy as np
from calibration_v5 import project,features,diagnostic,fit_metric,transform
rng=np.random.default_rng(42)
# Projection and idempotence.
z=rng.normal(size=64);w=project(z);assert abs(w.mean()-1)<1e-12 and w.min()>=.75 and w.max()<=1.25
assert np.allclose(project(w),w,atol=1e-12)
# Known diagonal cosine equals transformed dot product.
q=rng.normal(size=(12,64));q/=np.linalg.norm(q,axis=1,keepdims=True);p=rng.normal(size=q.shape);p/=np.linalg.norm(p,axis=1,keepdims=True)
a=transform(q,w);b=transform(p,w); manual=(q*w*p).sum(1)/np.sqrt((q*q*w).sum(1)*(p*p*w).sum(1));assert np.allclose((a*b).sum(1),manual,atol=1e-6)
# Controlled feature distortion (not a claim about real encoder data).
X=rng.normal(0,.006,(320,64));X[:,3]+=.018; X[:,5]-=.014;domains=np.repeat(['a','b','c','d'],80)
ref=X.copy();cur=X.copy();cur[domains=='d',3]+=.08
risk0,d0=diagnostic(ref,ref,domains);assert np.allclose(risk0,1) and all(not v['distribution_shift'] for v in d0['domain_diagnostics'].values())
risk,d=diagnostic(ref,cur,domains);assert d['anchored'] and 'd' not in d['anchor_domains'] and d['domain_diagnostics']['d']['distribution_shift'];assert risk[3]>risk0[3]
w,info=fit_metric(X,domains,np.ones(64),max_iter=2000,tol=1e-9);assert info['converged'],info;assert info['objective_final']<info['objective_initial'];assert w[3]>1 and w[5]<1
# A zero-signal problem should retain unit weights.
w0,i0=fit_metric(np.zeros((32,8)),np.repeat(['a','b'],16),np.ones(8));assert i0['converged'] and np.allclose(w0,1)
# Budget exhaustion cannot authorize a calibration.
_,bad=fit_metric(X,domains,np.ones(64),max_iter=1,tol=1e-15);assert not bad['converged']
# Dimension realistic numerical solver smoke test, no actual encoder.
D=1024;xx=rng.normal(0,.001,(640,D));xx[:,0]+=.02;xx[:,1]-=.02;ww,ii=fit_metric(xx,np.repeat(['a','b','c','d','e'],128),np.ones(D),max_iter=1500,tol=1e-9);assert ii['converged'],ii
print('PASS: bounded projection, diagonal cosine, baseline null, localized shift, risk penalty, fixed-point fit, zero-signal, abstention, 1024-d solver')
print('Synthetic 64-d solver:',info);print('Synthetic 1024-d solver:',ii)
