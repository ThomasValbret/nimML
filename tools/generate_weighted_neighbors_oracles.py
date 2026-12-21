#!/usr/bin/env python3
"""Frozen independent weighted KNN (full sort/math.fsum) and sklearn Lloyd oracles."""
import json
import math
from pathlib import Path
import numpy as np
import sklearn
from sklearn.cluster import KMeans
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

seed=20261331
rng=np.random.default_rng(seed)
def f32(x): return np.asarray(x,dtype=np.float32).astype(np.float64)

def knn(name,x,y,w,q,k,classification=True,unit_check=False):
    x,y,w,q=map(f32,(x,y,w,q))
    active=np.flatnonzero(w>0)
    ids=np.unique(y[active]).astype(int) if classification else np.array([],dtype=int)
    pred=[]; probs=[]
    for row in q:
        order=sorted(active,key=lambda i:(math.fsum((row-x[i])**2),i))[:k]
        mass=math.fsum(w[order])
        if classification:
            votes=[math.fsum(w[i] for i in order if y[i]==c) for c in ids]
            pred.append(int(ids[np.argmax(votes)]))
            probs.append([v/mass for v in votes])
        else:
            pred.append(math.fsum(w[i]*y[i] for i in order)/mass)
    if unit_check:
        estimator=(KNeighborsClassifier if classification else KNeighborsRegressor)(n_neighbors=k,algorithm="brute")
        estimator.fit(x[active],y[active])
        np.testing.assert_allclose(estimator.predict(q),pred,rtol=1e-12,atol=1e-12)
        if classification: np.testing.assert_allclose(estimator.predict_proba(q),probs,rtol=1e-12,atol=1e-12)
    return dict(name=name,kind="knn",x=x,y=y,w=w,q=q,k=k,classification=classification,ids=ids,pred=pred,prob=probs)

def lloyd(name,x,w,init,iters=50,sk=True):
    x,w,init=map(f32,(x,w,init))
    active=np.flatnonzero(w>0); xa=x[active]; wa=w[active]
    c=init.copy()
    prev=None; count=0
    def assign(c,rows):
        distances=np.array([[math.fsum((row-centre)**2) for centre in c] for row in rows])
        labels=np.argmin(distances,axis=1)
        return labels,distances[np.arange(len(rows)),labels]
    for _ in range(iters):
        a,_=assign(c,xa)
        if prev is not None and np.array_equal(a,prev): break
        prev=a.copy(); count+=1
        for j in range(len(c)):
            sel=a==j
            if np.any(sel):
                c[j]=[math.fsum(wa[sel]*xa[sel,f])/math.fsum(wa[sel]) for f in range(x.shape[1])]
    a,d=assign(c,xa)
    mass=[math.fsum(wa[a==j]) for j in range(len(c))]
    objective=math.fsum(wa*d)
    if sk:
        ref=KMeans(n_clusters=len(init),init=init,n_init=1,max_iter=iters,tol=0,algorithm="lloyd",random_state=0).fit(xa,sample_weight=wa)
        np.testing.assert_allclose(c,ref.cluster_centers_,rtol=1e-12,atol=1e-9)
        np.testing.assert_allclose(objective,ref.inertia_,rtol=1e-11,atol=1e-9)
        np.testing.assert_array_equal(a,ref.labels_)
    return dict(name=name,kind="kmeans",x=x,w=w,init=init,iters=iters,centers=c,masses=mass,inertia=objective,
                converged=bool(np.array_equal(a,prev)),iterations=count,pred=assign(c,x)[0])

x=rng.normal(size=(27,4)); q=rng.normal(size=(8,4)); y=rng.choice([-5,2,9],27)
w=rng.choice([0,.125,1,2,9],27)
reg=rng.normal(size=27)*100
cluster=np.vstack([rng.normal(loc=i*10,scale=.7,size=(13,3)) for i in [0,1,2]])
cw=rng.choice([0,.5,1,7],len(cluster)); init=np.array([[0,0,0],[10,10,10],[20,20,20]])
cases=[
    knn("weighted_multiclass",x,y,w,q,5),
    knn("weighted_regression",x,reg,w,q,7,False),
    knn("unit_class",x,y,np.ones(len(x)),q,5,unit_check=True),
    knn("unit_regression",x,reg,np.ones(len(x)),q,7,False,True),
    knn("zero_excluded_stable_tie",[[0],[2],[2],[1]],[9,-5,2,99],[1,1,100,0],[[1],[2]],2),
    knn("shifted_distances",[[1e8],[1e8+8],[1e8+16]],[-5,2,9],[1,1,2],[[1e8+8],[1e8+16]],1),
    knn("signed_cancellation",[[0],[0],[0]],[1e30,3,-1e30],[1,1,1],[[0]],3,False),
    lloyd("lloyd_weighted",cluster,cw,init),
    lloyd("lloyd_raw_scale",cluster,cw*16,init),
    lloyd("lloyd_one_update",[[0],[1],[5],[10]],[1,1,1,1],[[0],[1]],1,sk=False),
    lloyd("lloyd_duplicates",[[2],[2],[2],[100]],[1,1,1,0],[[2],[2],[2]],sk=False),
    lloyd("lloyd_large_offset",[[1e8],[1e8+8],[1e8+32],[1e8+40]],[1,3,2,5],[[1e8],[1e8+40]],sk=False),
    lloyd("lloyd_extreme_weighted",[[3e38],[-3e38],[0]],[3e38,3e38,1],[[0]],sk=False),
]
def convert(x):
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,np.generic): return x.item()
    raise TypeError(type(x))
path=Path(__file__).resolve().parents[1]/"tests/fixtures/independent_oracles/weighted_neighbors.json"
path.write_text(json.dumps(dict(schema=1,seed=seed,numpy=np.__version__,sklearn=sklearn.__version__,cases=cases),
    default=convert,separators=(",",":"),allow_nan=False)+"\n")
print(len(cases),"independent weighted neighbors cases")
