#!/usr/bin/env python3
"""Regenerate small frozen independent reference fixtures (not a test dependency).

All inputs are rounded to the exact binary32 values submitted to NimML; the
references operate in binary64. No NimML implementation is imported.
"""
from pathlib import Path
import json
import warnings
import numpy as np
import scipy
from scipy.special import logsumexp, expit
from scipy.optimize import minimize
import sklearn
from sklearn import metrics
from sklearn.datasets import load_iris, load_diabetes
from sklearn.isotonic import IsotonicRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.naive_bayes import MultinomialNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "independent_oracles"
SEED = 20261220
rng = np.random.default_rng(SEED)
def f32(x): return np.asarray(x, dtype=np.float32).astype(np.float64)
def rnd(shape, divisor=8): return f32(rng.integers(-32,33,shape)/divisor)
def out(name, cases):
    data = {"schema":1,"seed":SEED,"numpy":np.__version__,"scipy":scipy.__version__,
            "sklearn":sklearn.__version__,"cases":cases}
    def convert(x):
        if isinstance(x,np.ndarray): return x.tolist()
        if isinstance(x,np.generic): return x.item()
        raise TypeError(type(x))
    (ROOT/name).write_text(json.dumps(data,default=convert,separators=(",",":"),allow_nan=False)+"\n")
    print(name,len(cases),"cases")

def ranking(y,s):
    # Missing classes have explicit undefined metrics (null), not a score.
    return [float(metrics.roc_auc_score(y,s)) if 0 < y.sum() < len(y) else None,
            float(metrics.average_precision_score(y,s)) if y.sum()>0 else None]
def aggregate(scores,support,weighted):
    result=[]
    for j in range(2):
        ok=[i for i,v in enumerate(scores) if v[j] is not None]
        result.append(float(np.average([scores[i][j] for i in ok],
                      weights=[support[i] for i in ok] if weighted else None)) if ok else None)
    return result
def mc_case(name,order,yi,logits):
    yi=np.asarray(yi); order=np.asarray(order); logits=f32(logits)
    p=f32(np.exp(logits-logsumexp(logits,axis=1,keepdims=True)))
    true=order[yi]; pi=np.argmax(p,axis=1); pred=order[pi]
    oh=np.eye(len(order),dtype=int)[yi]
    mat=metrics.confusion_matrix(true,pred,labels=order)
    rates=metrics.precision_recall_fscore_support(true,pred,labels=order,zero_division=0)
    av={a:list(metrics.precision_recall_fscore_support(true,pred,labels=order,average=a,zero_division=0)[:3])
        for a in ("macro","micro","weighted")}
    scores=[ranking(oh[:,j],logits[:,j]) for j in range(len(order))]
    support=oh.sum(axis=0)
    confidence=p.max(axis=1); correct=pi==yi
    bins=7; reliability=[]
    for b in range(bins):
        mask=np.minimum((confidence*bins).astype(int),bins-1)==b
        reliability.append([int(mask.sum()),float(confidence[mask].mean()) if mask.any() else 0,
                            float(correct[mask].mean()) if mask.any() else 0])
    errors=[abs(v[1]-v[2]) for v in reliability]
    # Stable descending sort with first column as tie-break (documented convention).
    ranks=np.argsort(-logits,axis=1,kind="stable")
    return dict(name=name,kind="multiclass",order=order,y=true,p=p,logits=logits,
      pred=pred,expected=dict(confusion=mat,rates=np.array(rates[:3]).T,averages=av,
      balanced=float(np.mean(np.diag(mat)[support>0]/support[support>0])),
      accuracy=float(metrics.accuracy_score(true,pred)),
      log_loss=float(-np.log(np.maximum(p[np.arange(len(yi)),yi],1e-15)).mean()),
      logit_nll=float(np.mean(logsumexp(logits,axis=1)-logits[np.arange(len(yi)),yi])),
      brier=float(np.mean(np.sum((p-oh)**2,axis=1))),
      topk=[float(np.mean(np.any(ranks[:,:k]==yi[:,None],axis=1))) for k in range(1,len(order)+1)],
      ranking=scores,macro=aggregate(scores,support,False),weighted=aggregate(scores,support,True),
      micro=ranking(oh.ravel(),logits.ravel()),bins=reliability,
      ece=sum(v[0]*err for v,err in zip(reliability,errors))/len(yi),
      mce=max((err for v,err in zip(reliability,errors) if v[0]),default=0)))
def cal_case(name,x,y,q):
    x,y,q=f32(x),np.asarray(y,dtype=int),f32(q)
    center=(x.min()+x.max())/2; scale=max(x.max()-center,center-x.min()) or 1
    t=(x-center)/scale; l2=.03
    def objective(ab):
        v=ab[0]*t+ab[1]
        loss=np.mean(np.logaddexp(0,v)-y*v)+l2*ab[0]**2/2
        e=expit(v)-y
        return loss,np.array([np.mean(e*t)+l2*ab[0],np.mean(e)])
    fit=minimize(objective,[0,np.log(y.mean()/(1-y.mean()))],jac=True,method="BFGS",
                 options={"gtol":1e-11,"maxiter":1000})
    assert np.max(np.abs(objective(fit.x)[1]))<1e-8,fit
    iso=IsotonicRegression(out_of_bounds="clip").fit(x,y)
    return dict(name=name,kind="calibration",x=x,y=y,q=q,l2=l2,
                platt=expit(fit.x[0]*(q-center)/scale+fit.x[1]),
                objective=objective(fit.x)[0],isotonic=iso.predict(q))

def regression(name,x,y,q,alpha):
    x,y,q=f32(x),f32(y),f32(q)
    # Match the public intercept-augmented minimum-norm contract, including
    # the bias in the unregularized rank-deficient solution.
    a=np.column_stack([x,np.ones(len(x))]); aq=np.column_stack([q,np.ones(len(q))])
    if alpha:
        reg=np.eye(a.shape[1])*np.sqrt(alpha); reg[-1,-1]=0
        a=np.vstack([a,reg]); ysolve=np.r_[y,np.zeros(reg.shape[0])]
    else: ysolve=y
    w=np.linalg.lstsq(a,ysolve,rcond=1e-10)[0]
    return dict(name=name,kind="regression",x=x,y=y,q=q,alpha=alpha,w=w,pred=aq@w)
def pca(name,x,q,k):
    x,q=f32(x),f32(q); m=PCA(n_components=k,svd_solver="full").fit(x)
    return dict(name=name,kind="pca",x=x,q=q,k=k,ratios=m.explained_variance_ratio_,
                total=np.var(x,axis=0,ddof=1).sum(),reconstruction=m.inverse_transform(m.transform(q)))
def classic_case():
    # Strictly separated classes, no k-neighbour voting ties; count features
    # remain nonnegative with sparse rows and some zero-only queries.
    order=np.array([-5,7,42])
    x=np.vstack([rng.integers(0,3,(12,6)) for _ in order])
    for i in range(3): x[i*12:(i+1)*12,i]+=9
    y=np.repeat(order,12); q=np.vstack([np.eye(6,dtype=int)[:3]*8,np.zeros((1,6),int),x[[3,16,30]]])
    x,q=f32(x),f32(q)
    m=MultinomialNB(alpha=.75).fit(x,y)
    return dict(name="sparse_count_text",kind="nb",x=x,y=y,q=q,order=order,
      prob=m.predict_proba(q),pred=m.predict(q))
def knn_case():
    # Distinct distances, k=3; check both regression and classifier.
    x=rnd((25,4)); q=f32(rnd((9,4))+np.array([.023,.047,.061,.079]))
    y=np.where(x[:,0]+x[:,1]>0,23,-7); target=f32(x@np.array([.5,-1,2,.25])+2)
    ds=((q[:,None]-x)**2).sum(axis=2)
    assert np.all(np.diff(np.sort(ds,axis=1),axis=1)>1e-7)
    return dict(name="knn_non_tied",kind="knn",x=x,y=y,q=q,target=target,
      pred=KNeighborsClassifier(n_neighbors=3).fit(x,y).predict(q),
      regression=KNeighborsRegressor(n_neighbors=3).fit(x,target).predict(q))
def cluster_case():
    # Known three clusters, labels compared only as a co-membership relation.
    centers=np.array([[-12,-11],[13,-10],[1,15]])
    x=f32(np.vstack([c+rng.integers(-4,5,(16,2))/4 for c in centers]))
    m=KMeans(n_clusters=3,n_init=20,random_state=SEED).fit(x)
    return dict(name="three_separated_clusters",kind="kmeans",x=x,labels=m.labels_,inertia=m.inertia_)
def gaussian_case():
    x=f32(np.vstack([rnd((18,3))/4-4,rnd((18,3))/4+4]))
    y=np.repeat([-11,17],18); q=f32(np.vstack([rnd((8,3))/4-3,rnd((8,3))/4+3]))
    return dict(name="gaussian_separated",kind="gaussian",x=x,y=y,q=q,
                pred=GaussianNB().fit(x,y).predict(q))
def temporal_case():
    n=72; t=np.arange(n); x=f32(np.column_stack([t/8,np.sin(t*.3),rng.integers(-4,5,n)/4]))
    y=f32(2*x[:,0]+.8*x[:,1]+.3*x[:,2]+np.where(t>=48,4,0)+rng.normal(0,.15,n))
    alphas=[0.,.1,10.,100.]; folds=list(TimeSeriesSplit(n_splits=4,test_size=9,gap=3,max_train_size=24).split(x))
    rows=[]; predictions=[]; scores=[]
    for a in alphas:
        p=[]; s=[]
        for train,test in folds:
            m=make_pipeline(StandardScaler(),Ridge(alpha=a,solver="svd")).fit(x[train],y[train])
            v=m.predict(x[test]); p.extend(v); s.append(metrics.mean_squared_error(y[test],v))
        predictions.append(p); scores.append(s)
    rows=np.concatenate([b for a,b in folds])
    return dict(name="drift_rolling_gap",kind="temporal",x=x,y=y,alphas=alphas,
      folds=[dict(train=a,test=b) for a,b in folds],rows=rows,predictions=predictions,
      scores=scores,best=int(np.argmin(np.mean(scores,axis=1))))
def iris_case():
    ds=load_iris()
    x=f32(ds.data); y=np.asarray([11,-7,42])[ds.target]
    # Every fifth row per original sorted class is held out.
    train=np.arange(len(y))%5!=0
    xt=x[train]; yt=y[train]; q=x[~train]; actual=y[~train]
    gn=GaussianNB().fit(xt,yt)
    return dict(name="iris_real_holdout",kind="iris",x=xt,y=yt,q=q,actual=actual,
       pred=gn.predict(q),accuracy=metrics.accuracy_score(actual,gn.predict(q)))
def diabetes_case():
    ds=load_diabetes(scaled=False)
    # Deterministic bounded subset; no network, bundled benchmark data.
    train=np.arange(0,160,1); test=np.arange(160,184,1)
    scaler=StandardScaler().fit(ds.data[train])
    return regression("diabetes_real_ridge",scaler.transform(ds.data[train]),ds.target[train],scaler.transform(ds.data[test]),.25)
ROOT.mkdir(parents=True,exist_ok=True)
with warnings.catch_warnings():
    warnings.simplefilter("ignore", category=UserWarning)
    q=np.linspace(-5,5,27)
    x=rng.integers(-6,7,100)/2; y=(rng.random(100)<expit(x-.4)).astype(int)
    out("evaluation.json",[
       mc_case("imbalanced_permuted_ties",[9,-3,42,7],rng.choice(4,73,p=[.7,.2,.08,.02]),rnd((73,4),16)),
       mc_case("missing_truth_class",[100,-8,2],rng.integers(0,2,41),rnd((41,3),8)),
       mc_case("single_truth_all_ties",[3,9,-2],np.full(11,2),np.zeros((11,3))),
       mc_case("extreme_logits",[14,-1,4],[0,1,2,0,1,2],[[1000,-1000,0],[1000,0,-1000],[-1000,0,1000],[1e5,1e5,0],[0,0,0],[0,-1e5,1e5]]),
       cal_case("tied_noisy_scores",x,y,q),
       cal_case("reversed_scores",-x,y,q),
       cal_case("constant_imbalanced",np.ones(17),[0]*3+[1]*14,[-5,1,4])])
    x=rnd((36,5)); y=f32(x@np.array([.5,-1,2,.125,-.3])+2+rng.normal(0,.1,36))
    col=rnd((24,3)); col=np.column_stack([col,col[:,0]+col[:,1]])
    wide=rnd((5,8)); wp=rnd((9,8))
    # Offset features represent increments of >= one binary32 ULP.
    off=f32(rnd((32,5))*8+np.array([1e7,-1e7,0,0,4e6]))
    out("numerics.json",[
       regression("tall_noisy",x,y,rnd((8,5)),0),
       regression("rank_deficient",col,col@np.array([1,2,-1,.5])+1,rnd((7,4)),0),
       regression("underdetermined",wide,rnd((5,)),wp,0),
       regression("strong_ridge",x,y,rnd((8,5)),25),
       pca("tall_anisotropic",x*np.array([1,2,.25,3,1]),rnd((7,5)),3),
       pca("wide",wide,wp,3),
       pca("large_offsets",off,off[:6],2),diabetes_case()])
    out("estimators.json",[classic_case(),gaussian_case(),knn_case(),cluster_case(),temporal_case(),iris_case()])

# Analytical gradients of arbitrary upstream cotangents, not a NimML
# finite-difference oracle. All shapes and flattened arrays are explicit.
def shaped(x):
    return {"shape":list(x.shape),"values":np.asarray(x).reshape(-1)}
def dense_case(act):
    x=rnd((7,5),16); w=rnd((5,4),32); b=rnd((4,),32)+.03125
    z=x@w+b; gy=rnd(z.shape,16)
    if act=="none": y=z; dz=gy
    elif act=="relu":
        # At exactly zero, use the conventional derivative 0.
        y=np.maximum(z,0); dz=gy*(z>0)
    elif act=="sigmoid": y=expit(z); dz=gy*y*(1-y)
    else: y=np.tanh(z); dz=gy*(1-y*y)
    return dict(name="dense_"+act,kind="dense",activation=act,
                **{k:shaped(v) for k,v in dict(x=x,w=w,b=b,y=y,gy=gy,
                gx=dz@w.T,gw=x.T@dz,gb=dz.sum(axis=0)).items()})
def conv_case(name,shape,oc,kh,kw,sh,sw,ph,pw):
    # NCHW cross-correlation with zero padding, no flipped kernel.
    n,ic,h,w=shape
    a=rnd(shape,24); kernel=rnd((oc,ic,kh,kw),32); b=rnd((oc,),32)
    oh=(h+2*ph-kh)//sh+1; ow=(w+2*pw-kw)//sw+1
    y=np.zeros((n,oc,oh,ow)); gy=rnd(y.shape,24)
    ap=np.pad(a,((0,0),(0,0),(ph,ph),(pw,pw)))
    gxp=np.zeros_like(ap); gw=np.zeros_like(kernel); gb=np.sum(gy,axis=(0,2,3))
    for batch in range(n):
        for i in range(oh):
            for j in range(ow):
                region=ap[batch,:,i*sh:i*sh+kh,j*sw:j*sw+kw]
                for k in range(oc):
                    y[batch,k,i,j]=np.sum(region*kernel[k])+b[k]
                    g=gy[batch,k,i,j]
                    gw[k]+=region*g
                    gxp[batch,:,i*sh:i*sh+kh,j*sw:j*sw+kw]+=kernel[k]*g
    gx=gxp[:,:,ph:ph+h,pw:pw+w]
    return dict(name=name,kind="conv",stride=[sh,sw],padding=[ph,pw],
               **{k:shaped(v) for k,v in dict(x=a,w=kernel,b=b,y=y,gy=gy,
                                           gx=gx,gw=gw,gb=gb).items()})
out("neural.json",[dense_case(a) for a in ["none","relu","sigmoid","tanh"]]+[
    conv_case("conv_rectangular_stride",(2,2,5,7),3,2,3,2,1,1,0),
    conv_case("conv_winograd_3x3",(1,2,7,8),2,3,3,1,1,1,1)])

# Independent non-supervised references, with no arbitrary label-ID equality
# assumption for agglomerative partitions. Use exact submitted binary32 inputs.
from scipy.cluster.hierarchy import linkage, cut_tree
from sklearn.cluster import DBSCAN
from sklearn.datasets import make_moons
def unsupervised_case(name,x,truth,eps,min_samples):
    x=f32(x)
    truth=np.asarray(truth)
    db=DBSCAN(eps=eps,min_samples=min_samples,algorithm="brute").fit(x)
    labels=db.labels_
    use=labels!=-1
    refs={}
    for method in ("single","complete","average","ward"):
        z=linkage(x,method=method)
        refs[method]=dict(heights=z[:,2],sizes=z[:,3].astype(int),
                          cut2=cut_tree(z,n_clusters=2)[:,0],
                          cut3=cut_tree(z,n_clusters=3)[:,0])
    return dict(name=name,x=x,eps=eps,min_samples=min_samples,truth=truth,
                db_labels=labels,core_indices=db.core_sample_indices_,
                ari=metrics.adjusted_rand_score(truth,labels),
                nmi=metrics.normalized_mutual_info_score(truth,labels),
                silhouette=metrics.silhouette_samples(x,truth),
                db_index=metrics.davies_bouldin_score(x,truth),
                filtered_silhouette=metrics.silhouette_samples(x[use],labels[use]),
                filtered_db_index=metrics.davies_bouldin_score(x[use],labels[use]),
                hierarchy=refs)
moon_x,moon_y=make_moons(n_samples=80,noise=.025,random_state=42)
moon_x=np.vstack([moon_x,[[4.,4.],[-4.,-4.]]])
moon_y=np.r_[moon_y,[2,2]]
groups=rng.normal(size=(45,3))*.11+np.repeat([[-3,0,1],[0,4,-1],[4,0,0]],15,axis=0)
out("clustering.json",[
    unsupervised_case("two_moons_noise",moon_x,moon_y,.23,3),
    unsupervised_case("three_blobs_noise",np.vstack([groups,[[9,8,7]]]),np.r_[np.repeat([7,42,-8],15),99],.45,3),
    unsupervised_case("irregular_1d",np.array([0,.13,.31,.52,3.8,4.14,4.42,4.51,9.3])[:,None],
                      [9,9,9,9,-7,-7,-7,-7,123],.4,2)])

# LOF numerical parity with sklearn, including novelty scoring. Isolation
# Forest random streams differ: compare independent ranking on easy labelled
# anomalies, not exact scores, and use analytic path tests in the direct suite.
from sklearn.neighbors import LocalOutlierFactor
from sklearn.ensemble import IsolationForest
from sklearn.feature_selection import f_classif, f_regression
def anomaly_case(name,train,query,truth,k):
    x=f32(train); q=f32(query); truth=np.asarray(truth,dtype=int)
    lof=LocalOutlierFactor(n_neighbors=k,novelty=True,algorithm="brute").fit(x)
    forest=IsolationForest(n_estimators=128,max_samples=min(64,len(x)),random_state=33).fit(x)
    iso=-forest.score_samples(q)
    return dict(name=name,kind="anomaly",x=x,q=q,truth=truth,k=k,
        lof_train=-lof.negative_outlier_factor_,lof_query=-lof.score_samples(q),
        iso_reference_auc=metrics.roc_auc_score(truth,iso),
        # Query anomaly separation is intentionally strong. Independent
        # random forests need not use the exact same partitions or scaling.
        iso_min_auc=.95)
normal=rng.normal(size=(64,2))*.25
query=np.vstack([rng.normal(size=(24,2))*.15,[[7,7],[-8,6],[9,-8],[-7,-9]]])
multi=np.vstack([rng.normal(size=(35,2))*.12+[-3,0],rng.normal(size=(35,2))*.35+[3,0]])
multiq=np.vstack([rng.normal(size=(10,2))*.1+[-3,0],rng.normal(size=(10,2))*.1+[3,0],
                 [[0,7],[0,-9],[-10,9],[10,-9]]])
def selection_case(name,x,y,labels):
    x=f32(x); y=f32(y); labels=f32(labels)
    n,d=x.shape
    # Algebraically convert independent scipy/sklearn test statistics to
    # bounded effect sizes; handle constant and perfect separation explicitly.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fr=f_regression(x,y,force_finite=False)[0]
        fc=f_classif(x,labels)[0]
    with np.errstate(divide="ignore",invalid="ignore"):
        r2=np.where(np.isposinf(fr),1,fr/(fr+n-2))
        df=len(np.unique(labels))-1
        eta=np.where(np.isposinf(fc),1,fc*df/(fc*df+n-df-1))
    r2=np.where(np.isfinite(r2),np.clip(r2,0,1),0)
    eta=np.where(np.isfinite(eta),np.clip(eta,0,1),0)
    # No exact rank expectations for numerically tied near-zero columns.
    def top(scores,k): return sorted(sorted(range(d),key=lambda j:(-scores[j],j))[:k])
    return dict(name=name,kind="selection",x=x,y=y,labels=labels,variance=x.var(axis=0),
                r2=r2,eta=eta,k=2,reg_indices=top(r2,2),class_indices=top(eta,2))
sx=rng.normal(size=(48,5)); y=3*sx[:,0]+.8*sx[:,2]+rng.normal(size=48)*.2
labs=np.where(sx[:,1]>.6,19,np.where(sx[:,1]<-.6,-9,4))
sx[:,4]=7
sx2=rng.integers(-20,21,size=(36,5)).astype(float); y2=sx2[:,0]+sx2[:,3]*2
labs2=np.where(sx2[:,2]<-5,-8,np.where(sx2[:,2]>5,27,3)); sx2[:,4]=1
out("anomaly_selection.json",[
    anomaly_case("single_blob_novelty",normal,query,np.r_[np.zeros(24),np.ones(4)],5),
    anomaly_case("two_densities_novelty",multi,multiq,np.r_[np.zeros(20),np.ones(4)],7),
    selection_case("multiclass_effect_sizes",sx,y,labs),
    selection_case("integer_features",sx2,y2,labs2)])

# Kernel PCA signs and rotations are not unique; compare the projected Gram
# matrix with sklearn and the sorted nondegenerate spectrum in FP64.
from sklearn.decomposition import KernelPCA
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.kernel_approximation import RBFSampler
from sklearn.random_projection import GaussianRandomProjection, SparseRandomProjection
def kernel_case(name,x,q,k,kernel,gamma):
    x,q=f32(x),f32(q)
    # Anchor the linear kernel at the first training point for equivalent,
    # numerically stable centering with large real-world feature offsets.
    a,b=(x-x[0],q-x[0]) if kernel=="linear" else (x,q)
    m=KernelPCA(n_components=k,kernel=kernel,gamma=gamma,eigen_solver="dense").fit(a)
    z=np.vstack([m.transform(a),m.transform(b)])
    return dict(name=name,kind="kernel",x=x,q=q,k=k,kernel=kernel,gamma=gamma,
                spectrum=m.eigenvalues_,gram=z@z.T)
def approx_case(name,x,gamma):
    x=f32(x); k=8192
    exact=rbf_kernel(x,gamma=gamma)
    z=RBFSampler(gamma=gamma,n_components=k,random_state=33).fit_transform(x)
    g=GaussianRandomProjection(n_components=k,random_state=33).fit_transform(x)
    s=SparseRandomProjection(n_components=k,density=1/3,random_state=33).fit_transform(x)
    gram=x@x.T
    scale=max(1,float(np.max(np.abs(gram))))
    return dict(name=name,kind="approx",x=x,k=k,gamma=gamma,rbf=exact,gram=gram,
                reference_rbf_max=float(np.max(np.abs(z@z.T-exact))),
                reference_gauss_max=float(np.max(np.abs(g@g.T-gram)))/scale,
                reference_sparse_max=float(np.max(np.abs(s@s.T-gram)))/scale,
                tolerance=.065,scale=scale)
px=rng.normal(size=(14,3))
pq=rng.normal(size=(5,3))
out("projections.json",[
    kernel_case("rbf_nonlinear",px,pq,3,"rbf",.7),
    kernel_case("linear_offset",1e8+24*px,1e8+24*pq,2,"linear",1),
    kernel_case("rbf_small_gamma",px,pq,2,"rbf",1e-8),
    approx_case("random_gram_quality",rng.normal(size=(6,4)),.4)])

# Empirical binned MI, rather than sklearn's continuous kNN estimator.
# Independent factorization via np.unique/rankdata; sklearn contingency MI.
from scipy.stats import rankdata
from sklearn.metrics import mutual_info_score
def mi_codes(v,bins,mode):
    if mode=="discrete":
        return np.unique(v,return_inverse=True)[1]
    if np.min(v)==np.max(v): return np.zeros(len(v),dtype=int)
    if mode=="uniform":
        return np.minimum(bins-1,np.floor(bins*(v-v.min())/(v.max()-v.min())).astype(int))
    return np.minimum(bins-1,np.floor(bins*(rankdata(v,method="average")-.5)/len(v)).astype(int))
def mi_case(name,x,y,k,bins,mode,target,weight=1):
    x,y=f32(x),f32(y)
    cols=np.column_stack([mi_codes(x[:,j],bins,mode) for j in range(x.shape[1])])
    labels=np.unique(y,return_inverse=True)[1] if target=="classification" else mi_codes(y,bins,mode)
    scores=np.array([mutual_info_score(cols[:,j],labels) for j in range(x.shape[1])])
    pairs=np.array([[mutual_info_score(cols[:,i],cols[:,j]) for j in range(x.shape[1])] for i in range(x.shape[1])])
    # Max-anchored numerical tie rule; exact full redundancy matrix here is
    # intentionally independent of NimML's streaming selected-column updates.
    def choose(w):
        done=[]
        for i in range(k):
            candidates=[j for j in range(len(scores)) if j not in done]
            vals={j:scores[j]-(w*np.mean(pairs[j,done]) if done else 0) for j in candidates}
            peak=max(vals.values())
            done.append(min(j for j in candidates if peak-vals[j]<=1e-12*max(1,w)))
        return sorted(done)
    return dict(name=name,x=x,y=y,k=k,bins=bins,mode=mode,target=target,weight=weight,
                relevance=scores,mi=choose(0),mrmr=choose(weight))
bits=np.array([[a,b,c] for a in range(2) for b in range(2) for c in range(2)]*4)
bx=np.c_[bits[:,0],bits[:,0],bits[:,1],bits[:,2],np.ones(len(bits))]
tx=np.array([-4,-3,-2,-1,1,2,3,4],dtype=float)
ux=rng.normal(size=(48,5))
ux[:,1]=ux[:,0]*3
qx=rng.integers(0,7,size=(49,5)).astype(float);qx[:,1]=qx[:,0];qx[:,4]=1
out("multivariate_selection.json",[
    mi_case("duplicate_complementary_bits",bx,20*bits[:,0]+7*bits[:,1]-11,2,4,"discrete","classification"),
    mi_case("nonlinear_discrete_regression",np.c_[tx,tx**2,np.ones(8)],tx**2,2,8,"discrete","regression"),
    mi_case("uniform_regression",ux,ux[:,0]**2+.5*ux[:,2],3,7,"uniform","regression",.8),
    mi_case("quantile_ties_classification",qx,np.where(qx[:,0]>3,19,np.where(qx[:,2]<2,-7,42)),3,5,"quantile","classification"),
    mi_case("large_offset_quantile",1e8+24*ux,np.where(ux[:,0]>0,40,-9),2,8,"quantile","classification",1.3)])

# Streaming covariance PCA is compared to direct full SVD, not another
# covariance accumulator. Nyström references use independently computed
# kernel matrices and spectral pseudoinverse (Gram avoids arbitrary signs).
srng=np.random.default_rng(SEED+20)
def streaming_case(name,x,q,k,batch):
    x,q=f32(x),f32(q)
    m=PCA(n_components=k,svd_solver="full").fit(x)
    z=np.vstack([m.transform(x),m.transform(q)])
    return dict(name=name,kind="incremental",x=x,q=q,k=k,batch=batch,
                ratios=m.explained_variance_ratio_,total=np.var(x,axis=0,ddof=1).sum(),
                mean=m.mean_,gram=z@z.T)
def nystrom_case(name,l,q,k,kernel,gamma):
    l,q=f32(l),f32(q)
    kernel_fn=(lambda a,b: rbf_kernel(a,b,gamma=gamma)) if kernel=="rbf" else (lambda a,b: a@b.T)
    w=kernel_fn(l,l); c=kernel_fn(np.vstack([l,q]),l)
    e,v=np.linalg.eigh(w)
    e=e[-k:][::-1]; v=v[:,-k:][:,::-1]
    pseudo=(v/e)@v.T
    return dict(name=name,kind="nystrom",x=l,q=q,k=k,kernel=kernel,gamma=gamma,
                spectrum=e,gram=c@pseudo@c.T)
sx=srng.normal(size=(27,5)); sq=srng.normal(size=(7,5))
sl=srng.normal(size=(9,3)); st=srng.normal(size=(6,3))
out("scalable_projections.json",[
    streaming_case("stream_uneven_batches",sx,sq,3,7),
    streaming_case("stream_offset_single_rows",1e8+24*sx,1e8+24*sq,2,1),
    streaming_case("stream_wide_short",srng.normal(size=(6,12)),srng.normal(size=(3,12)),3,2),
    nystrom_case("rbf_full_landmark_rank",sl,st,9,"rbf",.7),
    nystrom_case("rbf_truncated_rank",sl,st,4,"rbf",.7),
    nystrom_case("linear_truncated_rank",sl,st,2,"linear",1)])

# Online methods: vectorized FP64 reference gradient and frozen-assignment
# cluster means, independently of NimML's per-coefficient/per-row loops.
orng=np.random.default_rng(SEED+21)
def online_case(name,x,y,q,batch,epochs,rate,l2,decay,classes=None):
    x,y,q=f32(x),f32(y),f32(q)
    a=np.c_[x,np.ones(len(x))]; b=np.c_[q,np.ones(len(q))]
    target=y[:,None] if classes is None else (y[:,None]==np.array(classes)[None,:]).astype(float)
    w=np.zeros((a.shape[1],target.shape[1])); updates=0
    for _ in range(epochs):
        for start in range(0,len(a),batch):
            ax=a[start:start+batch]; ty=target[start:start+batch]; score=ax@w
            if classes is not None: score=np.exp(score-logsumexp(score,axis=1,keepdims=True))
            grad=ax.T@(score-ty)/len(ax)
            grad[:-1]+=l2*w[:-1]
            w-=rate/np.sqrt(1+decay*updates)*grad
            updates+=1
    score=b@w
    prob=None if classes is None else np.exp(score-logsumexp(score,axis=1,keepdims=True))
    pred=score if classes is None else np.asarray(classes)[np.argmax(score,axis=1)]
    return dict(name=name,kind="linear",x=x,y=y,q=q,batch=batch,epochs=epochs,
                rate=rate,l2=l2,decay=decay,classes=[] if classes is None else classes,
                weights=w,pred=pred,prob=prob,updates=updates)
def minibatch_case(name,x,initial,q,batch,epochs):
    x,centers,q=f32(x),f32(initial),f32(q)
    counts=np.zeros(len(centers),dtype=int)
    for _ in range(epochs):
        for start in range(0,len(x),batch):
            a=x[start:start+batch]
            ids=np.argmin(((a[:,None,:]-centers[None,:,:])**2).sum(axis=2),axis=1)
            for k in range(len(centers)):
                assigned=a[ids==k]
                if not len(assigned): continue
                total=counts[k]+len(assigned)
                centers[k]=(counts[k]*centers[k]+assigned.sum(axis=0))/total
                counts[k]=total
    ds=((q[:,None,:]-centers[None,:,:])**2).sum(axis=2)
    return dict(name=name,kind="cluster",x=x,initial=f32(initial),q=q,batch=batch,
                epochs=epochs,centers=centers,counts=counts,pred=np.argmin(ds,axis=1),
                inertia=np.min(ds,axis=1).sum())
ox=orng.normal(size=(31,4)); oq=orng.normal(size=(11,4))
oy=ox@np.array([.5,-1,2,-.25])+0.75
oc=np.array([-11,7,43])[np.argmax(ox[:,:3],axis=1)]
out("online_learning.json",[
    online_case("regression_uneven_decay_l2",ox,oy,oq,7,5,.12,.08,.2),
    online_case("regression_singletons",ox,oy,oq,1,3,.04,0,0),
    online_case("multiclass_noncontiguous_ids",ox,oc,oq,6,6,.2,.04,.05,[-11,7,43]),
    online_case("multiclass_absent_vocabulary",ox,np.where(oc==43,7,oc),oq,11,4,.3,0,0,[-11,7,43]),
    minibatch_case("cluster_uneven_empty",ox,[[0,0,0,0],[1,1,1,1],[100,100,100,100]],oq,7,3),
    minibatch_case("cluster_large_offset",1e8+24*ox,1e8+24*ox[:4],1e8+24*oq,5,2)])

# Penalized linear regression: compare with sklearn's independently fitted
# ElasticNet/Lasso and NumPy's direct ridge solve. Float32 inputs are frozen.
from sklearn.linear_model import ElasticNet, Lasso
rrng=np.random.default_rng(SEED+22)
def regularized_case(name,x,y,q,alpha,ratio,intercept=True):
    x,y,q=f32(x),f32(y),f32(q)
    if ratio==0:
        xm=x.mean(axis=0) if intercept else np.zeros(x.shape[1])
        ym=y.mean() if intercept else 0.
        xc=x-xm
        w=np.linalg.solve(xc.T@xc+len(x)*alpha*np.eye(x.shape[1]),xc.T@(y-ym))
        b=ym-xm@w
    else:
        cls=Lasso(alpha=alpha,fit_intercept=intercept,max_iter=100000,tol=1e-13) if ratio==1 else ElasticNet(
            alpha=alpha,l1_ratio=ratio,fit_intercept=intercept,max_iter=100000,tol=1e-13)
        cls.fit(x,y)
        w,b=cls.coef_,cls.intercept_
    err=y-(x@w+b)
    obj=(err@err)/(2*len(x))+alpha*ratio*np.abs(w).sum()+alpha*(1-ratio)*(w@w)/2
    return dict(name=name,x=x,y=y,q=q,alpha=alpha,ratio=ratio,intercept=intercept,
                weights=w,bias=b,pred=q@w+b,objective=obj,selected=np.flatnonzero(w!=0))
rx=rrng.normal(size=(38,6)); rx[:,3]=.8*rx[:,0]+.2*rx[:,3]
rx[:,5]=3; rq=rrng.normal(size=(9,6));rq[:,5]=3
ry=rx@np.array([2,-1.3,0,.4,0,0])+2+rrng.normal(scale=.03,size=len(rx))
wx=rrng.normal(size=(12,23));wq=rrng.normal(size=(7,23))
wy=wx[:,0]*3-wx[:,3]*2+wx[:,8]+.2
offsetx=1e8+24*rrng.normal(size=(31,3));offsetq=1e8+24*rrng.normal(size=(7,3))
offsety=(f32(offsetx)-1e8)@np.array([.3,-1,0])+2
out("regularized_regression.json",[
    regularized_case("lasso_correlated_constant",rx,ry,rq,.12,1),
    regularized_case("elastic_net_correlated",rx,ry,rq,.2,.4),
    regularized_case("ridge_direct_solve",rx,ry,rq,.15,0),
    regularized_case("wide_underdetermined",wx,wy,wq,.24,.65),
    regularized_case("no_intercept",rx,ry,rq,.2,.8,False),
    regularized_case("zero_support",rx,ry,rq,20,1),
    regularized_case("large_offset",offsetx,offsety,offsetq,.2,.8)])

# Incremental sufficient statistics: independent FP64 batch reductions and
# log-domain posterior; sklearn's observed-class multinomial model.
irng=np.random.default_rng(SEED+23)
def incremental_standard(name,x,q,batch):
    x,q=f32(x),f32(q)
    mean=x.mean(axis=0); var=x.var(axis=0)
    scale=np.where(np.sqrt(var)<1e-7,1.,np.sqrt(var))
    return dict(name=name,kind="standard",x=x,q=q,batch=batch,mean=mean,var=var,
                pred=(q-mean)/scale)
def incremental_bayes(name,x,y,q,classes,batch,kind,smoothing):
    x,q=f32(x),f32(q); y=np.asarray(y,dtype=int); classes=np.array(classes)
    counts=np.array([(y==i).sum() for i in classes])
    observed=counts>0
    scores=np.full((len(q),len(classes)),-np.inf)
    sums=np.array([x[y==i].sum(axis=0) for i in classes])
    means=np.array([x[y==i].mean(axis=0) if n else np.zeros(x.shape[1]) for i,n in zip(classes,counts)])
    var=np.array([x[y==i].var(axis=0) if n else np.zeros(x.shape[1]) for i,n in zip(classes,counts)])
    if kind=="gaussian":
        v=var[observed]+smoothing
        scores[:,observed]=np.log(counts[observed]/len(x))-.5*np.sum(np.log(2*np.pi*v)+(q[:,None,:]-means[observed])**2/v,axis=2)
        prob=np.exp(scores-logsumexp(scores,axis=1,keepdims=True))
    else:
        fit=MultinomialNB(alpha=smoothing).fit(x,y)
        prob=np.zeros_like(scores); prob[:,observed]=fit.predict_proba(q)
    return dict(name=name,kind=kind,x=x,q=q,y=y,classes=classes,batch=batch,
                smoothing=smoothing,counts=counts,means=means,var=var,sums=sums,
                prob=prob,pred=classes[np.argmax(prob,axis=1)])
ix=irng.normal(size=(27,4)); iq=irng.normal(size=(9,4)); ix[:,-1]=2; iq[:,-1]=2
iy=np.array([-7,3,18])[np.arange(len(ix))%3]
mx=irng.integers(0,8,(23,5)).astype(float)/4; mx[::3,:]=0; mx[:,2]=0
mq=irng.integers(0,5,(8,5)).astype(float)/4; mq[0,:]=0
my=np.array([-9,4])[np.arange(len(mx))%2]
out("incremental_statistics.json",[
    incremental_standard("uneven_constant",ix,iq,5),
    incremental_standard("large_offset_singletons",1e8+24*ix,1e8+24*iq,1),
    incremental_bayes("gaussian_uneven_absent",ix,iy,iq,[-7,3,18,91],5,"gaussian",.2),
    incremental_bayes("gaussian_offset_singleton",1e8+24*ix,np.where(np.arange(len(ix))==0,-7,3),1e8+24*iq,[-7,3,18],1,"gaussian",2.),
    incremental_bayes("multinomial_fractional_empty",mx,my,mq,[-9,4,22],5,"multinomial",.4),
    incremental_bayes("multinomial_balanced",mx[:22],my[:22],mq,[-9,4],1,"multinomial",2.)])

# Logistic L1/L2: independently fitted sklearn SAGA, using the same mean
# likelihood convention (C = 1/(N*alpha)). Center in FP64 but never rescale.
from sklearn.linear_model import LogisticRegression
lrng=np.random.default_rng(SEED+24)
def logistic_case(name,x,y,q,alpha,ratio,intercept=True):
    x,q=f32(x),f32(q); y=np.asarray(y,dtype=int)
    center=x.mean(axis=0) if intercept else np.zeros(x.shape[1])
    fit=LogisticRegression(solver="saga",C=1/(len(x)*alpha),l1_ratio=ratio,
                           fit_intercept=intercept,tol=1e-12,max_iter=200000,random_state=42)
    fit.fit(x-center,y)
    assert fit.n_iter_.max()<fit.max_iter,name
    w=fit.coef_
    z=(x-center)@w.T+fit.intercept_
    idx=np.searchsorted(fit.classes_,y)
    if len(fit.classes_)==2:
        loss=np.logaddexp(0,np.where(idx==1,-z[:,0],z[:,0])).mean()
        residual=(expit(z[:,0])-(idx==1))[:,None]
    else:
        loss=(logsumexp(z,axis=1)-z[np.arange(len(y)),idx]).mean()
        residual=np.exp(z-logsumexp(z,axis=1,keepdims=True))-np.eye(len(fit.classes_))[idx]
    g=residual.T@(x-center)/len(x)+alpha*(1-ratio)*w
    kkt=np.max(np.where(w!=0,np.abs(g+alpha*ratio*np.sign(w)),np.maximum(0,np.abs(g)-alpha*ratio)))
    if intercept: kkt=max(kkt,np.max(np.abs(residual.mean(axis=0))))
    assert kkt<1e-7,(name,kkt)
    obj=loss+alpha*ratio*np.abs(w).sum()+alpha*(1-ratio)*(w*w).sum()/2
    return dict(name=name,x=x,y=y,q=q,alpha=alpha,ratio=ratio,intercept=intercept,
                classes=fit.classes_,coef=w,objective=obj,prob=fit.predict_proba(q-center),
                pred=fit.predict(q-center),support=np.flatnonzero(np.max(np.abs(w),axis=0)>1e-7))
lx=lrng.normal(size=(64,5)); lq=lrng.normal(size=(11,5)); lx[:,-1]=2;lq[:,-1]=2
ly=np.where(lx[:,0]-0.7*lx[:,1]+.3*lrng.normal(size=len(lx))>.1,17,-5)
lm=np.array([-5,17,29])[np.argmax(lx[:,:3]+lrng.normal(scale=.25,size=(len(lx),3)),axis=1)]
wide=lrng.normal(size=(16,25)); wq=lrng.normal(size=(7,25)); wy=np.where(wide[:,0]+wide[:,2]>0,2,9)
offset=1e8+24*lx; oq=1e8+24*lq
out("regularized_logistic.json",[
    logistic_case("binary_l1_constant",lx,ly,lq,.13,1.),
    logistic_case("binary_mixed",lx,ly,lq,.15,.45),
    logistic_case("binary_ridge",lx,ly,lq,.1,0.),
    logistic_case("multiclass_mixed",lx,lm,lq,.12,.6),
    logistic_case("multiclass_l1",lx,lm,lq,.07,1.),
    logistic_case("multiclass_ridge",lx,lm,lq,.1,0.),
    logistic_case("wide_no_intercept",wide,wy,wq,.18,.6,False),
    logistic_case("offset_binary",offset,ly,oq,1.5,.4)])
