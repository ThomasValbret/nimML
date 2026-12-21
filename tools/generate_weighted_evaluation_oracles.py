#!/usr/bin/env python3
"""Independent sklearn / NumPy references for weighted evaluation and fit."""
import json
from pathlib import Path
import numpy as np
import scipy
from scipy.special import logsumexp
import sklearn
from sklearn import metrics
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNet

seed = 20261226
rng = np.random.default_rng(seed)
def f32(x):
    return np.asarray(x, dtype=np.float32).astype(np.float64)

def reliability(p, event, w, bins=5):
    idx = np.minimum(bins-1, (p*bins).astype(int))
    data = []
    for i in range(bins):
        selected = idx == i
        mass = w[selected].sum()
        conf = np.average(p[selected], weights=w[selected]) if mass else 0
        acc = np.average(event[selected], weights=w[selected]) if mass else 0
        data.append([int(selected.sum()), mass, conf, acc])
    arr = np.asarray(data)
    err = np.abs(arr[:,2]-arr[:,3])
    return dict(bins=data,ece=np.dot(arr[:,1],err)/w.sum(),mce=err.max())

def ranks(y,p,w):
    positive = w[y==1].sum()
    negative = w[y==0].sum()
    return [metrics.roc_auc_score(y,p,sample_weight=w) if positive and negative else None,
            metrics.average_precision_score(y,p,sample_weight=w) if positive else None]

def binary(name,y,p,w):
    p,w=map(f32,(p,w))
    return dict(name=name,kind="binary",y=y,p=p,w=w,ranking=ranks(y,p,w),
                logloss=-np.average(np.log(np.clip(np.where(y,p,1-p),1e-15,1-1e-15)),weights=w),
                reliability=reliability(p,y,w))

def regression(name,y,p,w):
    y,p,w=map(f32,(y,p,w))
    return dict(name=name,kind="regression",y=y,p=p,w=w,
                mae=metrics.mean_absolute_error(y,p,sample_weight=w),
                mse=metrics.mean_squared_error(y,p,sample_weight=w))

def classification(name,y,p,w,order):
    p,w=map(f32,(p,w))
    idx=np.array([list(order).index(v) for v in y])
    hot=np.eye(len(order))[idx]
    pred=order[p.argmax(axis=1)]
    prec,rec,f1,support=metrics.precision_recall_fscore_support(y,pred,labels=order,sample_weight=w,zero_division=0)
    acc=metrics.accuracy_score(y,pred,sample_weight=w)
    present=support>0
    byclass=[ranks(hot[:,i],p[:,i],w) for i in range(len(order))]
    agg=[]
    for j in range(2):
        defined=np.array([v[j] is not None for v in byclass])
        values=np.array([v[j] for v in byclass if v[j] is not None])
        agg.append([values.mean(),np.average(values,weights=support[defined])] if len(values) else [None,None])
    logits=np.log(np.maximum(p,1e-30))
    return dict(name=name,kind="multiclass",y=y,p=p,w=w,order=order,pred=pred,
                confusion=metrics.confusion_matrix(y,pred,labels=order,sample_weight=w),
                report=np.stack([prec,rec,f1,support],axis=1),
                acc=acc,balanced=rec[present].mean(),macro=np.stack([prec,rec,f1]).mean(axis=1),
                weighted=np.average(np.stack([prec,rec,f1]),weights=support,axis=1),
                logloss=-np.average(np.log(np.maximum(p[np.arange(len(y)),idx],1e-15)),weights=w),
                brier=np.average(np.sum((p-hot)**2,axis=1),weights=w),
                logits=f32(logits),nll=np.average(logsumexp(f32(logits),axis=1)-f32(logits)[np.arange(len(y)),idx],weights=w),
                top2=np.average((np.argsort(-p,axis=1,kind="stable")[:,:2]==idx[:,None]).any(axis=1),weights=w),
                ranking=byclass,macroRanking=[a[0] for a in agg],weightedRanking=[a[1] for a in agg],
                micro=ranks(hot.ravel(),p.ravel(),np.repeat(w,len(order))),
                reliability=reliability(p.max(axis=1),pred==y,w))

def workflow(name,x,y,w,q):
    x,y,w,q=map(f32,(x,y,w,q))
    alpha=.08; ratio=.7
    def fit(train,query):
        scaler=StandardScaler().fit(x[train],sample_weight=w[train])
        # Nim ML transforms into Float32 before fitting the downstream model.
        model=ElasticNet(alpha=alpha,l1_ratio=ratio,tol=1e-12,max_iter=100000)
        model.fit(f32((x[train]-scaler.mean_)/f32(scaler.scale_)),y[train],sample_weight=w[train])
        return model.predict(f32((query-scaler.mean_)/f32(scaler.scale_))),scaler
    pred,scaler=fit(np.arange(len(y)),q)
    folds=[]; vals=[]; masses=[]; oof=np.empty_like(y)
    for test in np.array_split(np.arange(len(y)),3):
        train=np.setdiff1d(np.arange(len(y)),test)
        v,_=fit(train,x[test]); oof[test]=v
        vals.append(metrics.mean_absolute_error(y[test],v,sample_weight=w[test]))
        masses.append(w[test].sum())
        folds.append(dict(train=train,test=test))
    return dict(name=name,kind="pipeline",x=x,y=y,w=w,q=q,pred=pred,
                mean=scaler.mean_,scale=scaler.scale_,alpha=alpha,ratio=ratio,folds=folds,
                scores=vals,masses=masses,oof=oof,massMean=np.average(vals,weights=masses))

n=47; order=np.array([17,-4,9]); w=rng.integers(0,20,n)/8
y=rng.choice(order,n); p=rng.integers(1,7,(n,3)).astype(float); p/=p.sum(axis=1,keepdims=True)
b=rng.integers(0,2,n); bp=rng.integers(0,9,n)/8
x=rng.normal(size=(n,4)); x[:,3]=3.; q=rng.normal(size=(8,4)); q[:,3]=3
target=x@np.array([2.,-.8,.03,.1])+rng.normal(0,.1,n)
cases=[
    regression("fractional_errors",rng.normal(size=n),rng.normal(size=n),w),
    regression("extreme_mass_ratio",[0,1e20,-1e20],[1,-1e20,1e20],[1e30,1e-30,0]),
    binary("tied_binary",b,bp,w),
    binary("zero_positive_mass",b,bp,w*(b==0)),
    binary("zero_negative_mass",b,bp,w*(b==1)),
    classification("arbitrary_class_order",y,p,w,order),
    classification("zero_class_mass",y,p,w*(y!=9),order),
    workflow("weighted_standardize_elastic_cv",x,target,w,q),
    workflow("weighted_standardize_shifted_cv",1e8+24*x,target,w,1e8+24*q),
]
def convert(x):
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,np.generic): return x.item()
    raise TypeError(type(x))
path=Path(__file__).resolve().parents[1]/"tests/fixtures/independent_oracles/weighted_evaluation.json"
path.write_text(json.dumps(dict(schema=1,seed=seed,numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,
                                cases=cases),default=convert,separators=(",",":"),allow_nan=False)+"\n")
print(len(cases),"certified cases")
