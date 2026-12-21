#!/usr/bin/env python3
"""Independent sklearn/SciPy references for zero-preserving CSR workflows."""
import json
from pathlib import Path
import numpy as np
import scipy
from scipy import sparse
from scipy.special import expit, logsumexp
import sklearn
from sklearn.preprocessing import StandardScaler, MaxAbsScaler, normalize
from sklearn.linear_model import ElasticNet, LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import mean_absolute_error
seed=20261227
rng=np.random.default_rng(seed)
def f32(x): return np.asarray(x,dtype=np.float32).astype(np.float64)

def transform(name,x,w):
    x,w=map(f32,(x,w)); a=sparse.csr_matrix(x)
    s=StandardScaler(with_mean=False).fit(a,sample_weight=w)
    # The reference's variance is population variance including zeros.
    scale=np.where(np.sqrt(s.var_)<1e-7,1,np.sqrt(s.var_))
    maxabs=MaxAbsScaler().fit(a[w>0]).scale_
    v=s.var_
    chosen=np.flatnonzero(v>0)
    if len(chosen)>3:
        chosen=np.sort(sorted(chosen,key=lambda j:(-v[j],j))[:3])
    return dict(name=name,kind="transform",x=x,w=w,var=v,scale=scale,maxabs=maxabs,
                standardized=f32(a.multiply(1/scale).toarray()),maxscaled=f32(a.multiply(1/maxabs).toarray()),
                l1=f32(normalize(a,norm="l1").toarray()),l2=f32(normalize(a,norm="l2").toarray()),
                linf=f32(normalize(a,norm="max").toarray()),selected=chosen,selectedX=x[:,chosen])

def reg(name,x,y,w,q):
    x,y,w,q=map(f32,(x,y,w,q)); alpha=.065; ratio=.6
    def fit(train,query):
        a=sparse.csr_matrix(x[train])
        sc=StandardScaler(with_mean=False).fit(a,sample_weight=w[train])
        scale=np.where(np.sqrt(sc.var_)<1e-7,1,np.sqrt(sc.var_))
        z=sparse.csr_matrix(f32(a.multiply(1/scale).toarray()))
        qq=sparse.csr_matrix(f32(query/scale))
        model=ElasticNet(alpha=alpha,l1_ratio=ratio,tol=1e-12,max_iter=100000)
        model.fit(z,y[train],sample_weight=w[train])
        return model.predict(qq),scale
    pred,scale=fit(np.arange(len(y)),q)
    oof=np.empty_like(y); folds=[]; vals=[]; mass=[]
    for test in np.array_split(np.arange(len(y)),3):
        train=np.setdiff1d(np.arange(len(y)),test)
        v,_=fit(train,x[test]); oof[test]=v
        vals.append(mean_absolute_error(y[test],v,sample_weight=w[test])); mass.append(w[test].sum())
        folds.append(dict(train=train,test=test))
    return dict(name=name,kind="regression",x=x,y=y,w=w,q=q,alpha=alpha,ratio=ratio,scale=scale,pred=pred,
                oof=oof,folds=folds,scores=vals,masses=mass,massMean=np.average(vals,weights=mass))

def logit(name,x,y,w,q):
    x,w,q=map(f32,(x,w,q)); alpha=.1; ratio=.4
    a=sparse.csr_matrix(x)
    scale=MaxAbsScaler().fit(a[w>0]).scale_
    train=sparse.csr_matrix(f32(x/scale)); test=sparse.csr_matrix(f32(q/scale))
    model=LogisticRegression(solver="saga",C=1/(w.sum()*alpha),l1_ratio=ratio,max_iter=100000,tol=1e-12,random_state=42)
    # Zero-mass rows do not enter the mathematical objective. Remove them
    # only in the external solver: SAGA otherwise uses their outlier norms
    # to choose a step size and can reach max_iter with an invalid solution.
    keep=w>0
    model.fit(train[keep],y[keep],sample_weight=w[keep])
    z=np.asarray(train@model.coef_.T)+model.intercept_
    idx=np.searchsorted(model.classes_,y)
    mass=w/w.sum()
    if len(model.classes_)==2:
        residual=(expit(z[:,0])-(idx==1))[:,None]
    else:
        residual=np.exp(z-logsumexp(z,axis=1,keepdims=True))-np.eye(len(model.classes_))[idx]
    g=np.asarray((residual*mass[:,None]).T@train)+alpha*(1-ratio)*model.coef_
    kkt=max(np.max(np.where(model.coef_!=0,abs(g+alpha*ratio*np.sign(model.coef_)),
                           np.maximum(0,abs(g)-alpha*ratio))),np.max(abs(mass@residual)))
    assert model.n_iter_.max()<model.max_iter and kkt<1e-8,(name,kkt)
    return dict(name=name,kind="logistic",x=x,y=y,w=w,q=q,alpha=alpha,ratio=ratio,classes=model.classes_,
                pred=model.predict(test),prob=model.predict_proba(test),reference_kkt=kkt)

def nb(name,x,y,q):
    x,q=map(f32,(x,q))
    a=sparse.csr_matrix(f32(normalize(sparse.csr_matrix(x),norm="l2").toarray()))
    qq=sparse.csr_matrix(f32(normalize(sparse.csr_matrix(q),norm="l2").toarray()))
    model=MultinomialNB(alpha=.7).fit(a,y)
    return dict(name=name,kind="nb",x=x,y=y,q=q,classes=model.classes_,alpha=.7,pred=model.predict(qq),prob=model.predict_proba(qq))

n=48; d=9
x=rng.normal(size=(n,d)); q=rng.normal(size=(15,d))
x[rng.random(x.shape)<.72]=0; q[rng.random(q.shape)<.72]=0
x[0]=0; q[0]=0; x[:,7]=0; q[:,7]=0
w=rng.integers(0,12,n)/4; w[0]=0
x[0,4]=1000 # zero weight outlier
y=x@np.array([1.3,-1.7,.3,0,.2,0,0,0,.5])+rng.normal(0,.1,n)
labels=np.where(x[:,0]-.6*x[:,1]+rng.normal(size=n)*.4>0,17,-4)
multi=np.array([-5,7,23])[np.argmax(x[:,:3]+rng.normal(size=(n,3))*.4,axis=1)]
large=x.copy(); large[:,8]=1e8+24*x[:,8]
cases=[
    transform("weighted_sparse_transforms",x,w),
    transform("weighted_large_offset",large,w),
    transform("all_zero_rows_and_columns",[[0,0,0,0],[0,2,0,1],[0,4,0,1],[0,0,0,7]],[1,1,1,0]),
    reg("weighted_sparse_pipeline_cv",x,y,w,q),
    logit("weighted_sparse_binary",x,labels,w,q),
    logit("weighted_sparse_multiclass",x,multi,w,q),
    nb("sparse_normalize_multinomial",np.abs(x),multi,np.abs(q)),
]
def convert(x):
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,np.generic): return x.item()
    raise TypeError(type(x))
path=Path(__file__).resolve().parents[1]/"tests/fixtures/independent_oracles/sparse_workflows.json"
path.write_text(json.dumps(dict(schema=1,seed=seed,numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,
                                cases=cases),default=convert,separators=(",",":"),allow_nan=False)+"\n")
print(len(cases),"certified cases")
