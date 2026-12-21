#!/usr/bin/env python3
"""Independent full-batch weighted gradient and historical-assignment references."""
import json
import math
from pathlib import Path
import numpy as np
import sklearn
from sklearn.cluster import MiniBatchKMeans

seed=20261332
rng=np.random.default_rng(seed)
def f32(x): return np.asarray(x,dtype=np.float32).astype(np.float64)
def softmax(z):
    p=np.exp(z-z.max(axis=1,keepdims=True))
    return p/p.sum(axis=1,keepdims=True)

def linear(name,x,y,w,q,batch,epochs,rate,l2=0.,decay=0.,classes=()):
    x,y,w,q=map(f32,(x,y,w,q))
    ids=np.asarray(sorted(classes),dtype=int)
    a=np.column_stack([x,np.ones(len(x))])
    aq=np.column_stack([q,np.ones(len(q))])
    coef=np.zeros((a.shape[1],max(1,len(ids))))
    updates=0; observed=[]; snapshots=[]
    for _ in range(epochs):
        for start in range(0,len(x),batch):
            true=np.arange(start,min(start+batch,len(x)))
            i=true[w[true]>0]
            if len(i):
                z=a[i]@coef
                if len(ids):
                    residual=softmax(z)-(y[i,None]==ids[None,:])
                else:
                    residual=z-y[i,None]
                mass=math.fsum(w[i])
                # Independent full gradient, raw numerator then normalization.
                g=np.array([[math.fsum(w[i]*a[i,f]*residual[:,c])/mass
                             for c in range(coef.shape[1])] for f in range(coef.shape[0])])
                g[:-1]+=l2*coef[:-1]
                coef-=rate/math.sqrt(1+decay*updates)*g
                updates+=1
                observed.extend(w[i])
            snapshots.append(dict(weights=coef.copy(),mass=math.fsum(observed),count=len(observed),updates=updates))
    z=aq@coef
    pred=ids[np.argmax(z,axis=1)] if len(ids) else z[:,0]
    return dict(name=name,kind="linear",x=x,y=y,w=w,q=q,batch=batch,epochs=epochs,rate=rate,l2=l2,decay=decay,
                classes=ids,snapshots=snapshots,pred=pred,prob=softmax(z) if len(ids) else [])

def cluster(name,x,w,q,qw,initial,batch,epochs,compare_sklearn=False):
    x,w,q,qw,initial=map(f32,(x,w,q,qw,initial))
    c=initial.copy(); histories=[[] for _ in c]; masses=[[] for _ in c]
    snapshots=[]; updates=0
    ref=None
    if compare_sklearn:
        ref=MiniBatchKMeans(n_clusters=len(c),init=initial,n_init=1,batch_size=batch,
            reassignment_ratio=0,random_state=0)
    def assign(rows):
        dd=np.array([[math.fsum((row-center)**2) for center in c] for row in rows])
        labels=np.argmin(dd,axis=1)
        return labels,dd[np.arange(len(rows)),labels]
    for _ in range(epochs):
        for start in range(0,len(x),batch):
            i=np.arange(start,min(start+batch,len(x)))
            i=i[w[i]>0]
            if len(i):
                a,_=assign(x[i])
                for j,k in zip(i,a):
                    histories[k].append(x[j]*w[j]); masses[k].append(w[j])
                for k,history in enumerate(histories):
                    if history:
                        c[k]=[math.fsum(v[f] for v in history)/math.fsum(masses[k]) for f in range(c.shape[1])]
                updates+=1
                if ref is not None:
                    ref.partial_fit(x[i],sample_weight=w[i])
                    np.testing.assert_allclose(c,ref.cluster_centers_,rtol=1e-12,atol=1e-10)
            snapshots.append(dict(centers=c.copy(),counts=[len(v) for v in histories],masses=[math.fsum(v) for v in masses],
                count=sum(map(len,histories)),updates=updates))
    labels,ds=assign(q)
    return dict(name=name,kind="cluster",x=x,w=w,q=q,qw=qw,initial=initial,batch=batch,epochs=epochs,
                snapshots=snapshots,pred=labels,inertia=math.fsum(qw*ds))

x=rng.normal(size=(11,3)); y=rng.normal(size=11); q=rng.normal(size=(5,3))
w=np.array([0,0,0,.25,3,1,7,0,1.5,2,4])
cy=np.array([-5,2,9,-5,2,-5,9,2,9,-5,2])
xc=np.array([[0,1],[10,1],[2,1],[11,1],[4,1],[9,1],[100,1],[7,1],[12,1]])
wc=np.array([1,3,2,1,5,1,0,2,4])
qc=np.array([[0,1],[6,1],[10,1],[100,1]])
qwc=np.array([2,1,3,0])
ic=np.array([[0,1],[10,1]])
cases=[
    linear("regression_uneven_zero_batch",x,y,w,q,3,4,.2,.1,.4),
    linear("regression_scaled_mass",x,y,w*16,q,3,4,.2,.1,.4),
    linear("regression_unit",x,y,np.ones(len(x)),q,4,3,.13,.02,.1),
    linear("multiclass_fixed_vocab",x,cy,w,q,3,5,.3,.05,.2,[-5,2,9,42]),
    linear("binary_weighted",x,np.where(cy==-5,-5,9),w,q,5,3,.4,.01,.5,[-5,9]),
    linear("regression_extreme_mass",[[0],[0],[1]],[1,3,4],[3e38,3e38,1],[[0],[1]],3,1,.1),
    linear("regression_cancellation",[[0],[0],[0]],[1e30,3,-1e30],[1,1,1],[[0]],3,1,1.),
    cluster("frozen_weighted_sklearn",xc,wc,qc,qwc,ic,3,3,True),
    cluster("frozen_scaled_mass",xc,wc*8,qc,qwc*8,ic,3,3,True),
    cluster("empty_batches_and_centers",[[0],[100],[2],[3],[0],[5]],[0,0,1,3,0,2],[[0],[3],[100]],[1,2,0],[[0],[100],[200]],2,2),
    cluster("large_offset",[[1e8],[1e8+8],[1e8+24],[1e8+40]],[1,3,2,5],[[1e8],[1e8+32]],[3,4],[[1e8],[1e8+40]],2,2),
    cluster("compensated_history",[[1e30],[3],[-1e30]],[1,1,1],[[0]],[1],[[0]],2,1),
    cluster("extreme_mass_and_values",[[3e38],[-3e38],[0]],[3e38,3e38,1],[[0],[3e38]],[1,3e38],[[0]],3,1),
]
def convert(x):
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,np.generic): return x.item()
    raise TypeError(type(x))
path=Path(__file__).resolve().parents[1]/"tests/fixtures/independent_oracles/weighted_online_learning.json"
path.write_text(json.dumps(dict(schema=1,seed=seed,numpy=np.__version__,sklearn=sklearn.__version__,
    cases=cases),default=convert,separators=(",",":"),allow_nan=False)+"\n")
print(len(cases),"independent weighted online cases")
