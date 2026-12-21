#!/usr/bin/env python3
"""Independent weighted NB statistics and exact small SVM dual KKT certificates."""
import itertools
import json
import math
from pathlib import Path
import numpy as np
import scipy
from scipy import sparse
from scipy.special import logsumexp
from scipy.spatial.distance import cdist
import sklearn
from sklearn.naive_bayes import MultinomialNB, GaussianNB
from sklearn.svm import LinearSVC

seed=20261229
rng=np.random.default_rng(seed)
def f32(x):
    return np.asarray(x,dtype=np.float32).astype(np.float64)

def gaussian(name,x,y,w,q,smoothing):
    x,y,w,q=map(f32,(x,y,w,q))
    smoothing=float(np.float32(smoothing))
    keep=w>0
    classes=np.unique(y[keep]).astype(int)
    means=[]; variances=[]; priors=[]
    # Remove zero-mass rows for the external model so class discovery
    # follows the documented positive-mass rule. Absolute smoothing is
    # intentionally applied to the population variance, not sklearn's
    # global-relative epsilon.
    ref=GaussianNB(var_smoothing=0).fit(x[keep],y[keep],sample_weight=w[keep])
    for c in classes:
        sel=(y==c)&keep
        x1=x[sel]; w1=w[sel]; mass=math.fsum(w1)
        mu=np.array([math.fsum(w1*x1[:,j])/mass for j in range(x.shape[1])])
        var=np.array([math.fsum(w1*(x1[:,j]-mu[j])**2)/mass for j in range(x.shape[1])])
        means.append(mu); variances.append(var+smoothing); priors.append(mass/math.fsum(w))
    # Cross-check independently where sklearn's sum arithmetic is well-conditioned.
    np.testing.assert_allclose(means,ref.theta_,rtol=1e-10,atol=1e-7)
    np.testing.assert_allclose(np.array(variances)-smoothing,ref.var_,rtol=1e-8,atol=1e-7)
    means,variances=f32(means),f32(variances) # persisted F32 model layout
    scores=np.log(priors)-.5*np.sum(np.log(2*np.pi*variances)+(q[:,None,:]-means)**2/variances,axis=2)
    return dict(name=name,kind="gaussian",x=x,y=y,w=w,q=q,smoothing=smoothing,
                classes=classes,mean=means,var=variances,prior=np.log(priors),
                pred=classes[scores.argmax(axis=1)],prob=np.exp(scores-logsumexp(scores,axis=1,keepdims=True)))

def multinomial(name,x,y,w,q,alpha):
    x,y,w,q=map(f32,(x,y,w,q)); keep=w>0
    ref=MultinomialNB(alpha=alpha).fit(sparse.csr_matrix(x[keep]),y[keep],sample_weight=w[keep])
    classes=ref.classes_.astype(int)
    counts=np.array([np.sum(x[(y==c)&keep]*w[(y==c)&keep,None],axis=0) for c in classes])
    np.testing.assert_allclose(counts,ref.feature_count_,rtol=1e-13,atol=1e-12)
    return dict(name=name,kind="multinomial",x=x,y=y,w=w,q=q,alpha=alpha,
                classes=classes,pred=ref.predict(sparse.csr_matrix(q)),prob=ref.predict_proba(sparse.csr_matrix(q)))

def exhaustive_dual(q):
    """Enumerate active sets, solve stationarity directly, certify bound KKT."""
    n=len(q)
    for k in range(1,n+1):
        for active in itertools.combinations(range(n),k):
            alpha=np.zeros(n)
            idx=np.array(active)
            a=np.linalg.solve(q[np.ix_(idx,idx)],np.ones(k))
            if a.min()<=0: continue
            alpha[idx]=a
            grad=q@alpha-1
            residual=max(np.max(abs(grad[idx])),np.max(np.maximum(0,-grad[alpha==0]),initial=0))
            if residual<1e-10: return alpha,residual
    raise AssertionError("no KKT-certified dual optimum")

def svm(name,x,y,w,q,cost,bias,gamma=None):
    x,y,w,q=map(f32,(x,y,w,q)); keep=w>0
    train=x[keep]; labels=y[keep]; weights=w[keep]; ids=np.unique(labels).astype(int)
    if gamma is None:
        base=train@train.T; cross=q@train.T
    else:
        base=np.exp(-gamma*cdist(train,train,"sqeuclidean"))
        cross=np.exp(-gamma*cdist(q,train,"sqeuclidean"))
    base+=bias*bias; cross+=bias*bias
    margins=[]; errors=[]; supports=[]
    for cid in ([ids[1]] if len(ids)==2 else ids):
        sign=np.where(labels==cid,1.,-1.)
        dual=sign[:,None]*sign[None,:]*base+np.diag(1/(2*cost*weights))
        a,kkt=exhaustive_dual(dual)
        supports.append(a>0); errors.append(kkt)
        margins.append(cross@(sign*a))
    margin=np.array(margins).T
    if len(ids)==2: margin=np.concatenate([-margin,margin],axis=1)
    if gamma is None:
        # Distinct primal implementation (liblinear) cross-check.
        svc=LinearSVC(C=cost,dual=False,loss="squared_hinge",fit_intercept=bias!=0,
                      intercept_scaling=bias or 1,tol=1e-12,max_iter=100000)
        svc.fit(train,labels,sample_weight=weights)
        m=svc.decision_function(q)
        if len(ids)==2: m=np.stack([-m,m],axis=1)
        np.testing.assert_allclose(margin,m,rtol=3e-6,atol=3e-6)
    return dict(name=name,kind="kernel_svm" if gamma is not None else "linear_svm",
                x=x,y=y,w=w,q=q,classes=ids,cost=cost,bias=bias,gamma=gamma,
                pred=ids[margin.argmax(axis=1)],margin=margin,reference_kkt=max(errors),
                support=int(np.any(supports,axis=0).sum()))

# Zero-only class 99, fractional and unequal mass.
x=rng.normal(size=(11,4)); x[:,3]=2.0
y=np.array([-5,7,23,-5,7,23,-5,7,23,-5,99])
w=np.array([.25,2.,1.5,1.25,4.,.75,2.,1.,.5,2.,0.])
x[-1]=1e5
q=rng.normal(size=(8,4)); q[:,3]=2.
counts=rng.integers(0,7,(11,5)).astype(float); counts[:,3]=0; counts[-1]=10000
cq=rng.integers(0,6,(9,5)).astype(float); cq[0]=0
sx=rng.normal(size=(10,3)); sx[rng.random(sx.shape)<.5]=0; sx[-1]=1e10
sy=np.array([-5,7,23,-5,7,23,-5,7,23,99]); sw=np.array([.5,1.,2.,.25,3.,1.25,1.5,2.,.5,0.])
sq=rng.normal(size=(9,3)); sq[0]=0
binary=np.where(sy==7,7,-5); binary[-1]=99
cases=[
    gaussian("fractional_gaussian_multiclass",x,y,w,q,.1),
    gaussian("gaussian_large_offset",1e8+x*32,y,w,1e8+q*32,1.0),
    gaussian("gaussian_constant_features",np.ones_like(x),y,w,np.ones_like(q),.25),
    multinomial("fractional_multinomial_sparse",counts,y,w,cq,.7),
    multinomial("multinomial_small_smoothing",counts,y,w,cq,.001),
    multinomial("multinomial_larger_raw_mass",counts,y,w*8,cq,.7),
    svm("linear_binary_weighted",sx,binary,sw,sq,.8,0.),
    svm("linear_multiclass_bias",sx,sy,sw,sq,.65,1.7),
    svm("linear_binary_bias",sx,binary,sw,sq,1.25,1.),
    svm("rbf_binary_weighted",sx,binary,sw,sq,1.,0.7,.45),
    svm("rbf_multiclass_weighted",sx,sy,sw,sq,.8,1.,.8),
]
def convert(x):
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,np.generic): return x.item()
    raise TypeError(type(x))
path=Path(__file__).resolve().parents[1]/"tests/fixtures/independent_oracles/weighted_nb_svm.json"
path.write_text(json.dumps(dict(schema=1,seed=seed,numpy=np.__version__,scipy=scipy.__version__,
    sklearn=sklearn.__version__,cases=cases),default=convert,separators=(",",":"),allow_nan=False)+"\n")
print(len(cases),"independent cases; max KKT",max(c.get("reference_kkt",0) for c in cases))
