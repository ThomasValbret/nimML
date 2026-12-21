#!/usr/bin/env python3
"""Independent sklearn CART and exhaustive NumPy weighted residual boosting."""
import json
from pathlib import Path
import numpy as np
import scipy
from scipy.special import softmax, logsumexp
import sklearn
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier

seed=20261228
rng=np.random.default_rng(seed)
def f32(x):
    return np.asarray(x,dtype=np.float32).astype(np.float64)

def tree(name,x,y,w,kind,depth):
    x,y,w=map(f32,(x,y,w))
    # Query only observed values: sklearn uses midpoints, NimML lower endpoints.
    q=x[w>0].copy()
    cls=DecisionTreeClassifier if kind=="classification" else DecisionTreeRegressor
    model=cls(max_depth=depth,random_state=0).fit(x,y,sample_weight=w)
    return dict(name=name,kind=kind,x=x,y=y,w=w,q=q,depth=depth,pred=model.predict(q))

# Brute force child SSE directly, rather than NimML prefix/suffix gain identity.
def residual_tree(x,y,w,depth):
    keep=np.flatnonzero(w>0)
    def fit(ix,remaining):
        mean=np.average(y[ix],weights=w[ix])
        if remaining:
            best=None
            risk=np.dot(w[ix],(y[ix]-mean)**2)
            for col in range(x.shape[1]):
                for threshold in np.unique(x[ix,col])[:-1]:
                    mask=x[ix,col]<=threshold
                    l,r=ix[mask],ix[~mask]
                    loss=sum(np.dot(w[j],(y[j]-np.average(y[j],weights=w[j]))**2) for j in (l,r))
                    if loss<risk-1e-14:
                        risk=loss
                        best=(col,threshold,l,r)
            if best is not None:
                col,threshold,l,r=best
                return (col,threshold,fit(l,remaining-1),fit(r,remaining-1))
        return float(np.float32(mean))
    node=fit(keep,depth)
    def predict(row,n):
        if isinstance(n,float): return n
        return predict(row,n[2] if row[n[0]]<=n[1] else n[3])
    return np.array([predict(row,node) for row in x])

def boost(name,x,y,w,depth,steps,rate,classification=False):
    x,y,w=map(f32,(x,y,w))
    keep=w>0
    if classification:
        order=np.unique(y[keep])
        labels=y[:,None]==order
        priors=np.average(labels,axis=0,weights=w)
        z=np.tile(np.log(priors),(len(y),1))
        loss=lambda: np.average(logsumexp(z[keep],axis=1)-np.sum(z[keep]*labels[keep],axis=1),weights=w[keep])
        history=[loss()]
        for _ in range(steps):
            residual=f32(labels-softmax(z,axis=1))
            for k in range(len(order)):
                z[:,k]+=rate*residual_tree(x,residual[:,k],w,depth)
            history.append(loss())
        return dict(name=name,kind="boost_classification",x=x,y=y,w=w,q=x,depth=depth,
                    steps=steps,rate=rate,classes=order.astype(int),pred=order[z.argmax(axis=1)],
                    prob=softmax(z,axis=1),history=history)
    pred=np.full(len(y),np.average(y,weights=w))
    loss=lambda: np.average((y-pred)**2,weights=w)
    history=[loss()]
    for _ in range(steps):
        pred+=rate*residual_tree(x,f32(y-pred),w,depth)
        history.append(loss())
    return dict(name=name,kind="boost_regression",x=x,y=y,w=w,q=x,depth=depth,
                steps=steps,rate=rate,pred=pred,history=history)

x=np.arange(17)[:,None]
w=rng.integers(1,20,len(x))/4
w[[3,12]]=0
y=np.sin(x[:,0]/3)*3+rng.normal(0,.1,len(x))
labels=np.array([-5,-5,-5,77,9,9,9,9,9,23,23,23,77,-5,-5,-5,-5])
cases=[
    tree("fractional_weight_regression",x,y,w,"regression",2),
    tree("weighted_mode_multiclass",x,labels,w,"classification",2),
    tree("constant_feature_weighted_leaf",np.ones_like(x),y,w,"regression",3),
    tree("weighted_class_leaf",np.ones_like(x),labels,w,"classification",3),
    boost("weighted_squared_error",x,y,w,2,6,.25),
    boost("weighted_multiclass_first_order",x,labels,w,1,7,.35,True),
    boost("weighted_binary_first_order",x,np.where(labels==9,17,-4),w,1,7,.3,True),
    boost("weighted_priors",x,labels,w,0,0,.2,True),
]
def convert(x):
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,np.generic): return x.item()
    raise TypeError(type(x))
path=Path(__file__).resolve().parents[1]/"tests/fixtures/independent_oracles/weighted_ensembles.json"
path.write_text(json.dumps(dict(schema=1,seed=seed,numpy=np.__version__,scipy=scipy.__version__,
    sklearn=sklearn.__version__,cases=cases),default=convert,separators=(",",":"),allow_nan=False)+"\n")
print(len(cases),"independent cases")
