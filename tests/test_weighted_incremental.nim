## Direct contract checks for raw weighted, mergeable sufficient statistics.
import std/math
import nimml

proc data(shape:openArray[int];v:openArray[float32]):Tensor =
  result=empty(shape)
  doAssert result.numel==v.len
  for i,x in v: result.basePtr[i]=x
proc near(a,b:float64;tol=1e-10) =
  doAssert classify(a) notin {fcNan,fcInf,fcNegInf} and abs(a-b)<=tol*max(1.0,abs(b)), $a & " != " & $b
proc close(a,b:Tensor;tol=1e-6) =
  doAssert a.shape==b.shape
  let aa=a.contiguous; let bb=b.contiguous
  for i in 0..<a.numel: near(aa.basePtr[i],bb.basePtr[i],tol)
template rejects(body:untyped) =
  block:
    var rejected=false
    try: body
    except ValueError: rejected=true
    doAssert rejected

let x=data([6,2],[0'f32,1,2,1,4,1,10,1,14,1,1000,1])
let y=data([6],[-4'f32,-4,-4,7,7,99])
let w=data([6,1],[1'f32,2,1,1,3,0])
let q=data([3,2],[2'f32,1,6,1,13,1])
let ids= @[-4,7]
let g=fitWeightedIncrementalGaussianNB(x,y,w,batchSize=2,smoothing=0.25)
doAssert g.incrementalClasses==ids and g.incrementalCounts== @[3,2]
doAssert g.incrementalClassMasses== @[4.0,4.0] and g.incrementalMass==8
doAssert g.incrementalSampleCount==5
near(g.incrementalGaussianMeans[0,0],2); near(g.incrementalGaussianMeans[1,0],13)
near(g.incrementalGaussianVariances[0,0],2); near(g.incrementalGaussianVariances[1,0],3)
near(g.incrementalGaussianVariances[0,1],0)
let gp=g.predictIncrementalGaussianProba(q)
close(gp,fitGaussianNB(x,y,w,smoothing=0.25'f32).predictGaussianProba(q))
let s=fitWeightedIncrementalStandardizer(x,w,batchSize=2)
near(s.incrementalMean[0],7.5); near(s.incrementalVariance[0],32.75)
near(s.incrementalScale[1],1)
doAssert s.incrementalMass==8 and s.incrementalSampleCount==5
let sp=s.incrementalStandardize(q)
let m=fitWeightedIncrementalMultinomialNB(x,y,w,batchSize=2,alpha=0.7)
doAssert m.incrementalCounts== @[3,2] and m.incrementalClassMasses== @[4.0,4.0]
near(m.incrementalFeatureCounts[0,0],8); near(m.incrementalFeatureCounts[1,0],52)
let mp=m.predictIncrementalMultinomialProba(q)
close(mp,fitMultinomialNB(x,y,w,alpha=0.7).predictMultinomialProba(q))
let csr=fitWeightedIncrementalMultinomialNB(toCSR(x),y,w,alpha=0.7)
doAssert encodeClassicModel(csr)==encodeClassicModel(m)
close(csr.predictIncrementalMultinomialProba(toCSR(q)),mp,0)

# Resume and merge with fixed vocabulary, including entirely zero batches
# and a class absent from the first nonzero shard.
var gs=newWeightedIncrementalGaussianNB(2,ids,smoothing=0.25)
var ss=newWeightedIncrementalStandardizer(2)
var ms=newWeightedIncrementalMultinomialNB(2,ids,alpha=0.7)
let gb0=encodeClassicModel(gs)
let sb0=encodeClassicModel(ss)
let mb0=encodeClassicModel(ms)
gs.partialFitGaussianNB(x.slice(0,5,6),y.slice(0,5,6),w.slice(0,5,6))
ss.partialFitStandardizer(x.slice(0,5,6),w.slice(0,5,6))
ms.partialFitMultinomialNB(toCSR(x.slice(0,5,6)),y.slice(0,5,6),w.slice(0,5,6))
doAssert encodeClassicModel(gs)==gb0 and encodeClassicModel(ss)==sb0 and encodeClassicModel(ms)==mb0
rejects: discard gs.predictIncrementalGaussianProba(q)
rejects: discard ss.incrementalStandardize(q)
rejects: discard ms.predictIncrementalMultinomialProba(q)
for i in 0..<6:
  let xx=x.slice(0,i,i+1); let yy=y.slice(0,i,i+1); let ww=w.slice(0,i,i+1)
  gs.partialFitGaussianNB(xx,yy,ww)
  ss.partialFitStandardizer(xx,ww)
  if i mod 2==0: ms.partialFitMultinomialNB(xx,yy,ww)
  else: ms.partialFitMultinomialNB(toCSR(xx),yy,ww)
  gs=decodeClassicModel(encodeClassicModel(gs),WeightedIncrementalGaussianNB)
  ss=decodeClassicModel(encodeClassicModel(ss),WeightedIncrementalStandardizer)
  ms=decodeClassicModel(encodeClassicModel(ms),WeightedIncrementalMultinomialNB)
  if i<3:
    let p=gs.predictIncrementalGaussianProba(q)
    let pm=ms.predictIncrementalMultinomialProba(q)
    for r in 0..<q.shape[0]:
      near(p[r,0],1,0); near(p[r,1],0,0)
      near(pm[r,0],1,0); near(pm[r,1],0,0)
close(gs.predictIncrementalGaussianProba(q),gp)
close(ss.incrementalStandardize(q),sp)
close(ms.predictIncrementalMultinomialProba(q),mp,0)
let snapshot=gs
let saved=encodeClassicModel(snapshot)
var ga=fitWeightedIncrementalGaussianNB(x.slice(0,0,3),y.slice(0,0,3),w.slice(0,0,3),smoothing=0.25,classes=ids)
let gb=fitWeightedIncrementalGaussianNB(x.slice(0,3,6),y.slice(0,3,6),w.slice(0,3,6),smoothing=0.25,classes=ids)
ga.mergeGaussianNB(gb)
close(ga.predictIncrementalGaussianProba(q),gp)
var gbReverse=gb; gbReverse.mergeGaussianNB(fitWeightedIncrementalGaussianNB(x.slice(0,0,3),y.slice(0,0,3),w.slice(0,0,3),smoothing=0.25,classes=ids))
close(gbReverse.predictIncrementalGaussianProba(q),gp)
var sa=fitWeightedIncrementalStandardizer(x.slice(0,0,3),w.slice(0,0,3))
sa.mergeStandardizers(fitWeightedIncrementalStandardizer(x.slice(0,3,6),w.slice(0,3,6)))
close(sa.incrementalStandardize(q),sp)
var ma=fitWeightedIncrementalMultinomialNB(x.slice(0,0,3),y.slice(0,0,3),w.slice(0,0,3),alpha=0.7,classes=ids)
ma.mergeMultinomialNB(fitWeightedIncrementalMultinomialNB(toCSR(x.slice(0,3,6)),y.slice(0,3,6),w.slice(0,3,6),alpha=0.7,classes=ids))
close(ma.predictIncrementalMultinomialProba(q),mp,0)
# Valid operations update a copy, not earlier snapshots.
gs.mergeGaussianNB(gs)
doAssert gs.incrementalMass==16 and gs.incrementalSampleCount==10
doAssert encodeClassicModel(snapshot)==saved
close(gs.predictIncrementalGaussianProba(q),gp)

# Exact weighted population variance for highly asymmetric masses; updating
# in either order must preserve the small but nonzero cross term.
let ex=data([2,1],[1e20'f32,0])
let ew=data([2],[1e-30'f32,1e30])
let expected=pow(float64(ex[0,0]),2)*float64(ew[0])/float64(ew[1])
let es=fitWeightedIncrementalStandardizer(ex,ew,batchSize=1)
doAssert es.incrementalVariance[0]>0
near(es.incrementalVariance[0]/expected,1,1e-10)
let rx=data([2,1],[0'f32,1e20])
let rw=data([2],[1e30'f32,1e-30])
near(fitWeightedIncrementalStandardizer(rx,rw).incrementalVariance[0]/expected,1,1e-10)
var ea=fitWeightedIncrementalStandardizer(ex.slice(0,0,1),ew.slice(0,0,1))
ea.mergeStandardizers(fitWeightedIncrementalStandardizer(ex.slice(0,1,2),ew.slice(0,1,2)))
near(ea.incrementalVariance[0]/expected,1,1e-10)
# Unit weights reproduce unweighted population statistics (not old batch Gaussian).
let ud=fitIncrementalStandardizer(x)
let wu=fitWeightedIncrementalStandardizer(x,ones([6]))
for j in 0..<x.shape[1]:
  near(ud.incrementalMean[j],wu.incrementalMean[j])
  near(ud.incrementalVariance[j],wu.incrementalVariance[j])
close(fitWeightedIncrementalGaussianNB(x,y,ones([6]),smoothing=0.25).predictIncrementalGaussianProba(q),
      fitIncrementalGaussianNB(x,y,smoothing=0.25).predictIncrementalGaussianProba(q))
let scaled=fitWeightedIncrementalGaussianNB(x,y,data([6],[4'f32,8,4,4,12,0]),smoothing=0.25)
close(scaled.predictIncrementalGaussianProba(q),gp)
# Noncontiguous views and empty queries.
let tx=x.transpose().contiguous.transpose()
close(fitWeightedIncrementalStandardizer(tx,w).incrementalStandardize(q),sp)
doAssert g.predictIncrementalGaussianProba(empty([0,2])).shape== @[0,2]
doAssert m.predictIncrementalMultinomialProba(csrFromCOO(0,2,[])).shape== @[0,2]

# Invalid and zero-only rows; previous state must remain byte identical.
let bady=data([6],[-4'f32,-4,-4,7,7,0.5])
let badx=data([6,2],[0'f32,1,2,1,4,1,10,1,14,1,Inf.float32,1])
let negx=data([6,2],[0'f32,1,2,1,4,1,10,1,14,1,-1,1])
let beforeG=encodeClassicModel(gs); let beforeS=encodeClassicModel(ss); let beforeM=encodeClassicModel(ms)
for badw in [data([6],[1'f32,1,1,1,1,-1]),data([6],[1'f32,1,1,1,1,NaN.float32]),ones([6,2]),ones([5])]:
  rejects: gs.partialFitGaussianNB(x,y,badw)
  rejects: ss.partialFitStandardizer(x,badw)
  rejects: ms.partialFitMultinomialNB(toCSR(x),y,badw)
rejects: gs.partialFitGaussianNB(x,bady,w)
rejects: gs.partialFitGaussianNB(badx,y,w)
rejects: gs.partialFitGaussianNB(x,data([6],[-4'f32,-4,-4,7,88,99]),w)
rejects: ss.partialFitStandardizer(badx,w)
rejects: ms.partialFitMultinomialNB(negx,y,w)
rejects: ms.partialFitMultinomialNB(toCSR(negx),y,w)
rejects: ms.partialFitMultinomialNB(x,bady,zeros([6]))
rejects: gs.partialFitGaussianNB(x,y,w,maxBytes=1)
rejects: ss.partialFitStandardizer(x,w,maxWork=1)
rejects: ms.partialFitMultinomialNB(toCSR(x),y,w,maxBytes=1)
rejects: gs.mergeGaussianNB(newWeightedIncrementalGaussianNB(2,ids,smoothing=0.01))
rejects: ss.mergeStandardizers(newWeightedIncrementalStandardizer(2,minScale=0.01))
rejects: ms.mergeMultinomialNB(newWeightedIncrementalMultinomialNB(2,ids,alpha=0.01))
doAssert encodeClassicModel(gs)==beforeG and encodeClassicModel(ss)==beforeS and encodeClassicModel(ms)==beforeM
rejects: discard fitWeightedIncrementalGaussianNB(x,y,zeros([6]))
rejects: discard fitWeightedIncrementalMultinomialNB(x,y,zeros([6]))
rejects: discard fitWeightedIncrementalStandardizer(x,zeros([6]))
rejects: discard decodeClassicModel(beforeG,IncrementalGaussianNB)
rejects: discard decodeClassicModel(beforeS,IncrementalStandardizer)
rejects: discard decodeClassicModel(beforeM,IncrementalMultinomialNB)
rejects: discard decodeClassicModel(beforeG[0..<beforeG.len-1],WeightedIncrementalGaussianNB)
rejects: discard decodeClassicModel(beforeM,WeightedIncrementalMultinomialNB,classicLimits(maxItems=1))

# Dense pipeline preprocessing and estimator persistence, sparse probability
# mode and old unweighted codecs remain independently usable.
let spec=persistentWeightedPipeline([incrementalStandardizeStep(batchSize=1)],
    persistentWeightedIncrementalGaussianNBEstimator(batchSize=2,smoothing=0.25,probabilities=true,classOrder=ids))
let p=fitWeightedPipeline(spec,x,y,w)
let pbytes=encodeClassicModel(p)
close(p.predict(q),decodeClassicModel(pbytes,FittedPipeline).predict(q),0)
let plainfit=fitWeightedIncrementalGaussianNB(s.incrementalStandardize(x),y,w,smoothing=0.25)
close(p.predict(q),plainfit.predictIncrementalGaussianProba(s.incrementalStandardize(q)))
let mSpec=persistentWeightedPipeline([],persistentWeightedIncrementalMultinomialNBEstimator(alpha=0.7,probabilities=true,classOrder=ids))
close(fitWeightedPipeline(mSpec,x,y,w).predict(q),mp)
let mSparse=sparsePipeline([],sparseIncrementalMultinomialNBEstimator(alpha=0.7,probabilities=true,classOrder=ids))
let sm=fitSparsePipeline(mSparse,toCSR(x),y,w)
close(sm.predict(toCSR(q)),mp)
close(decodeClassicModel(encodeClassicModel(sm),FittedSparsePipeline).predict(toCSR(q)),mp)
rejects: discard weightedIncrementalGaussianNBEstimator(probabilities=true)
# Lot 36: an explicitly declared class with zero training mass is retained.
# Its probability column is exactly zero, including after serialization.
let declared= @[-4,7,99]
let extendedG=fitWeightedPipeline(persistentWeightedPipeline([],
  persistentWeightedIncrementalGaussianNBEstimator(smoothing=0.25,probabilities=true,classOrder=declared)),x,y,w)
let extendedS=fitSparsePipeline(sparsePipeline([],
  sparseIncrementalMultinomialNBEstimator(alpha=0.7,probabilities=true,classOrder=declared)),toCSR(x),y,w)
let g3=extendedG.predict(q)
let s3=extendedS.predict(toCSR(q))
doAssert g3.shape== @[3,3] and s3.shape== @[3,3]
for r in 0..<3:
  for c in 0..<2:
    near(g3[r,c],gp[r,c],1e-6)
    near(s3[r,c],mp[r,c],1e-6)
  near(g3[r,2],0,0)
  near(s3[r,2],0,0)
close(decodeClassicModel(encodeClassicModel(extendedG),FittedPipeline).predict(q),g3,0)
close(decodeClassicModel(encodeClassicModel(extendedS),FittedSparsePipeline).predict(toCSR(q)),s3,0)
# Still reject a vocabulary omitting a positive-mass class (7).
rejects: discard fitWeightedPipeline(persistentWeightedPipeline([],persistentWeightedIncrementalGaussianNBEstimator(probabilities=true,classOrder= @[-4,99])),x,y,w)
rejects: discard fitSparsePipeline(sparsePipeline([],sparseIncrementalMultinomialNBEstimator(probabilities=true,classOrder= @[-4,99])),toCSR(x),y,w)
# Use exactly the same per-feature reduction order across worker counts.
for threads in [1,4]:
  let ctx=newExecutionContext(threads=threads,backend=backendScalar,deterministic=true)
  withContext(ctx):
    doAssert encodeClassicModel(fitWeightedIncrementalGaussianNB(x,y,w,batchSize=2,smoothing=0.25))==encodeClassicModel(g)
    doAssert encodeClassicModel(fitWeightedIncrementalStandardizer(x,w,batchSize=2))==encodeClassicModel(s)
    doAssert encodeClassicModel(fitWeightedIncrementalMultinomialNB(x,y,w,batchSize=2,alpha=0.7))==encodeClassicModel(m)
  shutdown(ctx)
# Force a workload exceeding the pool fan-out threshold (131072 cells).
let big=empty([1024,128]); let by=empty([1024]); let bw=empty([1024])
for i in 0..<1024:
  by[i]=Scalar(if i mod 2==0: -4 else: 7)
  bw[i]=Scalar(i mod 7)*0.25'f32
  for j in 0..<128: big[i,j]=Scalar((i*3+j*5) mod 29)
var gsBytes,ssBytes,msBytes:string
var pred:Tensor
for threads in [1,4]:
  let ctx=newExecutionContext(threads=threads,backend=backendScalar,deterministic=true)
  withContext(ctx):
    let bg=fitWeightedIncrementalGaussianNB(big,by,bw,batchSize=1024)
    let bs=fitWeightedIncrementalStandardizer(big,bw,batchSize=1024)
    let bm=fitWeightedIncrementalMultinomialNB(big,by,bw,batchSize=1024)
    let res=bg.predictIncrementalGaussianProba(big)
    if threads==1:
      gsBytes=encodeClassicModel(bg); ssBytes=encodeClassicModel(bs); msBytes=encodeClassicModel(bm); pred=res
    else:
      doAssert encodeClassicModel(bg)==gsBytes and encodeClassicModel(bs)==ssBytes and encodeClassicModel(bm)==msBytes
      close(res,pred,0)
  shutdown(ctx)
echo "weighted incremental statistics: OK"
