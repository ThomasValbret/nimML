#!/usr/bin/env python3
"""Independent sklearn / NumPy references for weighted sparse penalized models."""
import json
from pathlib import Path
import numpy as np
import scipy
from scipy.special import expit, logsumexp
import sklearn
from sklearn.linear_model import ElasticNet, Lasso, LogisticRegression

seed=20261225
rng=np.random.default_rng(seed)
def f32(x): return np.asarray(x,dtype=np.float32).astype(np.float64)

def regression(name,x,y,q,mass,alpha,ratio,intercept):
    x,y,q,mass=map(f32,(x,y,q,mass))
    s=mass/mass.sum()
    center=s@x if intercept else np.zeros(x.shape[1])
    ym=s@y if intercept else 0.
    xc=x-center
    if ratio==0:
        w=np.linalg.solve(xc.T@(s[:,None]*xc)+alpha*np.eye(x.shape[1]),xc.T@(s*(y-ym)))
        bias=ym
    else:
        fit=(Lasso(alpha=alpha,fit_intercept=intercept,tol=1e-13,max_iter=100000) if ratio==1 else
             ElasticNet(alpha=alpha,l1_ratio=ratio,fit_intercept=intercept,tol=1e-13,max_iter=100000))
        fit.fit(xc,y,sample_weight=mass)
        w,bias=fit.coef_,fit.intercept_
    err=xc@w+bias-y
    grad=xc.T@(s*err)+alpha*(1-ratio)*w
    kkt=np.max(np.where(w!=0,abs(grad+alpha*ratio*np.sign(w)),np.maximum(0,abs(grad)-alpha*ratio)))
    if intercept: kkt=max(kkt,abs(s@err))
    assert kkt<1e-8,(name,kkt)
    obj=(s@(err**2))/2+alpha*ratio*abs(w).sum()+alpha*(1-ratio)*(w@w)/2
    return dict(name=name,kind="regression",x=x,y=y,q=q,mass=mass,alpha=alpha,ratio=ratio,intercept=intercept,
                weights=w,bias=bias-center@w,pred=(q-center)@w+bias,objective=obj,reference_kkt=kkt)

def classification(name,x,y,q,mass,alpha,ratio,intercept):
    x,q,mass=map(f32,(x,q,mass))
    s=mass/mass.sum()
    center=s@x if intercept else np.zeros(x.shape[1])
    xc=x-center
    # Mean likelihood weighted by sample mass; sklearn's C = 1/(sum weights * alpha).
    fit=LogisticRegression(solver="saga",C=1/(mass.sum()*alpha),l1_ratio=ratio,
                           fit_intercept=intercept,tol=1e-13,max_iter=200000,random_state=42)
    fit.fit(xc,y,sample_weight=mass)
    w=fit.coef_; z=xc@w.T+fit.intercept_
    idx=np.searchsorted(fit.classes_,y)
    if len(fit.classes_)==2:
        loss=s@np.logaddexp(0,np.where(idx==1,-z[:,0],z[:,0]))
        r=(expit(z[:,0])-(idx==1))[:,None]
    else:
        loss=s@(logsumexp(z,axis=1)-z[np.arange(len(y)),idx])
        r=np.exp(z-logsumexp(z,axis=1,keepdims=True))-np.eye(len(fit.classes_))[idx]
    g=(r*s[:,None]).T@xc+alpha*(1-ratio)*w
    kkt=np.max(np.where(w!=0,abs(g+alpha*ratio*np.sign(w)),np.maximum(0,abs(g)-alpha*ratio)))
    if intercept: kkt=max(kkt,np.max(abs(s@r)))
    assert fit.n_iter_.max()<fit.max_iter and kkt<1e-7,(name,kkt)
    obj=loss+alpha*ratio*abs(w).sum()+alpha*(1-ratio)*(w*w).sum()/2
    return dict(name=name,kind="classification",x=x,y=y,q=q,mass=mass,alpha=alpha,ratio=ratio,intercept=intercept,
                classes=fit.classes_,coef=w,objective=obj,prob=fit.predict_proba(q-center),pred=fit.predict(q-center),
                reference_kkt=kkt)

x=rng.normal(size=(51,7)); q=rng.normal(size=(13,7))
x[rng.random(x.shape)<.6]=0; q[rng.random(q.shape)<.6]=0
x[:,5]=3; q[:,5]=3; q[0,5]=0; x[:,6]=0; q[:,6]=0
x[0,:]=0; x[0,5]=3
mass=rng.integers(0,9,len(x))/4
mass[0]=0
y=x@np.array([2,-1,.3,0,0,.4,0])+1+rng.normal(scale=.03,size=len(x))
binary=np.where(x[:,0]-.7*x[:,1]+rng.normal(scale=.4,size=len(x))>.1,17,-5)
multi=np.array([-5,17,29])[np.argmax(x[:,:3]+rng.normal(scale=.3,size=(len(x),3)),axis=1)]
cases=[
    regression("weighted_lasso",x,y,q,mass,.09,1,True),
    regression("weighted_elastic_net",x,y,q,mass,.15,.4,True),
    regression("weighted_ridge",x,y,q,mass,.12,0,True),
    regression("weighted_no_intercept",x,y,q,mass,.15,.7,False),
    regression("weighted_large_offset",1e8+24*x[:,:4],y,1e8+24*q[:,:4],mass,.3,.5,True),
    classification("weighted_binary_l1",x,binary,q,mass,.09,1,True),
    classification("weighted_binary_elastic",x,binary,q,mass,.12,.4,True),
    classification("weighted_binary_ridge",x,binary,q,mass,.1,0,True),
    classification("weighted_multiclass_elastic",x,multi,q,mass,.1,.4,True),
    classification("weighted_multiclass_ridge",x,multi,q,mass,.09,0,True),
    classification("weighted_multiclass_no_intercept",x,multi,q,mass,.12,.5,False),
]
def convert(x):
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,np.generic): return x.item()
    raise TypeError(type(x))
path=Path(__file__).resolve().parents[1]/"tests/fixtures/independent_oracles/weighted_linear.json"
path.write_text(json.dumps(dict(schema=1,seed=seed,numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,
                                cases=cases),default=convert,separators=(",",":"),allow_nan=False)+"\n")
print(len(cases),"certified cases")
