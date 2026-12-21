#!/usr/bin/env python3
"""Independent raw-mass streaming oracles: NumPy/math.fsum, sklearn batch and partial_fit."""
import json
import math
from pathlib import Path
import numpy as np
import scipy
from scipy.special import logsumexp
from scipy.sparse import csr_matrix
import sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB, MultinomialNB

seed=20261330
rng=np.random.default_rng(seed)
def f32(x): return np.asarray(x,dtype=np.float32).astype(np.float64)
def moments(x,w):
    mass=math.fsum(w)
    mu=np.array([math.fsum(w*x[:,j])/mass for j in range(x.shape[1])])
    var=np.array([math.fsum(w*(x[:,j]-mu[j])**2)/mass for j in range(x.shape[1])])
    return mass,mu,var

def standardizer(name,x,w,q,extreme=False):
    x,w,q=map(f32,(x,w,q))
    keep=w>0
    mass,mu,var=moments(x[keep],w[keep])
    scale=np.where(np.sqrt(var)<1e-7,1.,np.sqrt(var))
    if not extreme:
        ref=StandardScaler().fit(x[keep],sample_weight=w[keep])
        np.testing.assert_allclose(mu,ref.mean_,atol=1e-8,rtol=1e-12)
        np.testing.assert_allclose(var,ref.var_,atol=1e-10,rtol=1e-8)
    return dict(name=name,kind="standardizer",x=x,w=w,q=q,mass=mass,count=int(keep.sum()),
                mean=mu,var=var,transformed=(q-mu)/scale)

def gaussian(name,x,y,w,q,smoothing,extreme=False):
    x,y,w,q=map(f32,(x,y,w,q))
    keep=w>0
    ids=np.unique(y[keep]).astype(int)
    stats=[moments(x[(y==c)&keep],w[(y==c)&keep]) for c in ids]
    masses=np.array([t[0] for t in stats]); means=np.stack([t[1] for t in stats])
    var=np.stack([t[2] for t in stats])
    if not extreme:
        ref=GaussianNB(var_smoothing=0).fit(x[keep],y[keep],sample_weight=w[keep])
        np.testing.assert_allclose(means,ref.theta_,atol=1e-7,rtol=1e-12)
        np.testing.assert_allclose(var,ref.var_,atol=1e-10,rtol=1e-8)
    v=var+smoothing
    scores=np.log(masses/math.fsum(masses))-.5*np.sum(np.log(2*np.pi*v)+(q[:,None,:]-means)**2/v,axis=2)
    return dict(name=name,kind="gaussian",x=x,y=y,w=w,q=q,smoothing=smoothing,
                classes=ids,mass=masses,count=[int(((y==c)&keep).sum()) for c in ids],
                mean=means,var=var,pred=ids[scores.argmax(axis=1)],
                prob=np.exp(scores-logsumexp(scores,axis=1,keepdims=True)))

def multinomial(name,x,y,w,q,alpha):
    x,y,w,q=map(f32,(x,y,w,q)); keep=w>0
    ref=MultinomialNB(alpha=alpha).fit(csr_matrix(x[keep]),y[keep],sample_weight=w[keep])
    ids=ref.classes_.astype(int)
    mass=np.array([math.fsum(w[(y==c)&keep]) for c in ids])
    counts=np.stack([[math.fsum(w[(y==c)&keep]*x[(y==c)&keep,j]) for j in range(x.shape[1])] for c in ids])
    np.testing.assert_allclose(counts,ref.feature_count_,rtol=1e-12,atol=1e-12)
    online=MultinomialNB(alpha=alpha)
    for indices in np.array_split(np.flatnonzero(keep),3):
        online.partial_fit(csr_matrix(x[indices]),y[indices],classes=ids,sample_weight=w[indices])
    np.testing.assert_allclose(online.predict_proba(csr_matrix(q)),ref.predict_proba(csr_matrix(q)),atol=1e-12)
    return dict(name=name,kind="multinomial",x=x,y=y,w=w,q=q,alpha=alpha,
                classes=ids,mass=mass,count=[int(((y==c)&keep).sum()) for c in ids],
                feature=counts,pred=ref.predict(csr_matrix(q)),prob=ref.predict_proba(csr_matrix(q)))

x=rng.normal(size=(12,4)); x[:,3]=3.; x[[0,5,11]]=1e5
y=np.array([99,-4,7,23,-4,99,7,23,-4,7,23,99])
w=np.array([0.,.25,2.,1.5,1.25,0.,4.,.75,2.,1.,.5,0.])
q=rng.normal(size=(6,4)); q[:,3]=3.
counts=rng.integers(0,8,(12,5)).astype(float); counts[:,3]=0; counts[[0,5,11]]=10000
cq=rng.integers(0,7,(7,5)).astype(float); cq[0]=0
ex=np.array([[1e20],[0],[-1e20],[3]])
ew=np.array([1e-30,1e30,1e-30,1e-30])
ey=np.array([-4,-4,-4,7])
cases=[
    standardizer("fractional_standardize",x,w,q),
    standardizer("offset_standardize",1e8+x*32,w,1e8+q*32),
    standardizer("zero_chunks_standardize",x,np.where(np.arange(len(w))<6,0,w),q),
    standardizer("extreme_mass_standardize",ex,ew,[[0],[1e-10]],extreme=True),
    gaussian("fractional_gaussian",x,y,w,q,.1),
    gaussian("large_offset_gaussian",1e8+x*32,y,w,1e8+q*32,1.0),
    gaussian("zero_chunks_gaussian",x,y,np.where(np.arange(len(w))<6,0,w),q,.25),
    gaussian("extreme_mass_gaussian",ex,ey,ew,[[0],[3]],1e-25,extreme=True),
    multinomial("fractional_multinomial",counts,y,w,cq,.7),
    multinomial("raw_scale_multinomial",counts,y,w*8,cq,.7),
    multinomial("zero_chunks_multinomial",counts,y,np.where(np.arange(len(w))<6,0,w),cq,.001),
    multinomial("single_positive_class",counts,y,np.where(y==7,w,0),cq,.3),
]
def convert(x):
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,np.generic): return x.item()
    raise TypeError(type(x))
path=Path(__file__).resolve().parents[1]/"tests/fixtures/independent_oracles/weighted_incremental.json"
path.write_text(json.dumps(dict(schema=1,seed=seed,numpy=np.__version__,scipy=scipy.__version__,
    sklearn=sklearn.__version__,cases=cases),default=convert,separators=(",",":"),allow_nan=False)+"\n")
print(len(cases),"independent weighted incremental cases")
