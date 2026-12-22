## Direct weighted online training, atomicity, resume, numerical and pool tests.
import std/math
import nimml
import nimml/classic/persist_codec

proc data(shape:openArray[int];v:openArray[float32]):Tensor =
  result=empty(shape)
  doAssert result.numel==v.len
  for i,x in v: result.basePtr[i]=x
proc near(a,b:float64;tol=1e-10) =
  doAssert classify(a) notin {fcNan,fcInf,fcNegInf} and abs(a-b)<=tol*max(1.0,abs(b)), $a & " != " & $b
proc close[T:float32|float64](a,b:TensorOf[T];tol=1e-8) =
  doAssert a.shape==b.shape
  let aa=a.contiguous; let bb=b.contiguous
  for i in 0..<a.numel: near(float64(aa.basePtr[i]),float64(bb.basePtr[i]),tol)
template rejects(body:untyped) =
  block:
    var rejected=false
    try: body
    except ValueError: rejected=true
    doAssert rejected

let x=data([4,1],[1'f32,3,100,2])
let y=data([4],[2'f32,4,99,3])
let w=data([4,1],[1'f32,3,0,2])
let zero=zeros([4])
var m=newWeightedOnlineRegressor(1,learningRate=0.1,l2=0.5,decay=1)
let blank=encodeClassicModel(m)
m.partialFitOnline(x,y,zero)
doAssert encodeClassicModel(m)==blank
m.partialFitOnline(x,y,w)
near(m.onlineWeights[0,0],5.0/6)
near(m.onlineWeights[1,0],1.0/3)
doAssert m.onlineUpdates==1 and m.onlineSampleCount==3 and m.onlineMass==6
let first=encodeClassicModel(m)
var resumed=decodeClassicModel(first,WeightedOnlineLinear)
let snapshot=m
m.partialFitOnline(x,y,zero)
doAssert encodeClassicModel(m)==first
m.partialFitOnline(x,y,w); resumed.partialFitOnline(x,y,w)
doAssert encodeClassicModel(m)==encodeClassicModel(resumed)
doAssert encodeClassicModel(snapshot)==first and m.onlineMass==12 and m.onlineSampleCount==6
let scaled=data([4],[10'f32,30,0,20])
var ms=newWeightedOnlineRegressor(1,learningRate=0.1,l2=0.5,decay=1)
ms.partialFitOnline(x,y,scaled); ms.partialFitOnline(x,y,scaled)
close(ms.onlineWeights,m.onlineWeights,1e-14)
near(ms.onlineMass,120)
# Replicating weighted observations in a single batch produces the same
# mean-gradient step, but not the same counts/mass semantics as arbitrary batches.
var unit=newOnlineRegressor(1,learningRate=0.1,l2=0.5,decay=1)
let xr=data([6,1],[1'f32,3,3,3,2,2])
let yr=data([6],[2'f32,4,4,4,3,3])
unit.partialFitOnline(xr,yr); unit.partialFitOnline(xr,yr)
close(unit.onlineWeights,m.onlineWeights,1e-14)
# Zero batch and invalid rows cannot change counters or state.
let old=encodeClassicModel(m)
rejects: m.partialFitOnline(x,y,w,maxWork=1)
rejects: m.partialFitOnline(x,y,w,maxBytes=1)
rejects: m.partialFitOnline(x,y,data([4],[1'f32,1,-1,1]))
rejects: m.partialFitOnline(x,data([4],[2'f32,4,NaN.float32,3]),w)
rejects: m.partialFitOnline(data([4,1],[1'f32,3,Inf.float32,2]),y,zero)
doAssert encodeClassicModel(m)==old
rejects: discard fitWeightedOnlineRegressor(x,y,zero,batchSize=2)
var explosive=newWeightedOnlineRegressor(1,learningRate=1e308)
let before=encodeClassicModel(explosive)
rejects: explosive.partialFitOnline(data([1,1],[1e30'f32]),data([1],[1e30'f32]),data([1],[3e38'f32]))
rejects: explosive.partialFitOnline(csrFromCOO(1,1,[(0,0,1e30'f32)]),
  data([1],[1e30'f32]),data([1],[3e38'f32]))
doAssert encodeClassicModel(explosive)==before
# Compensation across highly mixed-sign gradients, raw-weight extremes.
var cancel=newWeightedOnlineRegressor(1,learningRate=1)
cancel.partialFitOnline(data([3,1],[0'f32,0,0]),data([3],[1e30'f32,3,-1e30]),data([3],[1'f32,1,1]))
near(cancel.onlineWeights[1,0],1,1e-12)
var huge=newWeightedOnlineRegressor(1,learningRate=0.1)
huge.partialFitOnline(data([2,1],[0'f32,0]),data([2],[1'f32,3]),data([2],[3e38'f32,3e38]))
near(huge.onlineWeights[1,0],0.2)
doAssert huge.onlineMass>3.402823466e38
# Fixed class vocabulary, including initially absent class and zero-row validation.
let cx=data([6,2],[-2'f32,0,-3,0,2,0,3,0,0,3,0,4])
let cy=data([6],[-7'f32,-7,42,42,19,19])
let cw=data([6],[1'f32,3,1,2,0,0])
var classifier=newWeightedOnlineClassifier(2,[42,19,-7],learningRate=0.3)
classifier.partialFitOnline(cx,cy,cw)
doAssert classifier.onlineClassOrder== @[-7,19,42]
let probs=classifier.onlineProbabilities(cx)
for i in 0..<6: near(float64(probs[i,0])+float64(probs[i,1])+float64(probs[i,2]),1,1e-6)
let classified=encodeClassicModel(classifier)
rejects: classifier.partialFitOnline(cx,data([6],[-7'f32,-7,42,42,19,17]),cw)
doAssert classified==encodeClassicModel(classifier)
var c2=decodeClassicModel(classified,WeightedOnlineLinear)
classifier.partialFitOnline(cx,cy,data([6],[0'f32,0,0,0,2,4])); c2.partialFitOnline(cx,cy,data([6],[0'f32,0,0,0,2,4]))
doAssert encodeClassicModel(classifier)==encodeClassicModel(c2)
let pipe=fitWeightedPipeline(persistentWeightedPipeline([],persistentWeightedOnlineClassifierEstimator(
  [42,19,-7],batchSize=6,epochs=1,learningRate=0.3,probabilities=true)),cx,cy,cw)
close(pipe.predict(cx),probs,0)
close(decodeClassicModel(encodeClassicModel(pipe),FittedPipeline).predict(cx),probs,0)
let cf=[FoldIndices(train: @[0,1,2],test: @[3,4,5]),FoldIndices(train: @[3,4,5],test: @[0,1,2])]
let coof=weightedOutOfFoldPredict(weightedPipeline([],weightedOnlineClassifierEstimator(
  [42,19,-7],batchSize=3,epochs=2,probabilities=true)),cx,cy,cw,cf)
doAssert coof.predictions.shape== @[6,3]
for i in 0..<6: near(float64(coof.predictions[i,0])+float64(coof.predictions[i,1])+float64(coof.predictions[i,2]),1,1e-6)
let regspec=persistentWeightedPipeline([],persistentWeightedOnlineRegressorEstimator(batchSize=4,epochs=2,
  learningRate=0.1,l2=0.5,decay=1))
close(fitWeightedPipeline(regspec,x,y,w).predict(x),m.onlinePredict(x),0)
let folds=[FoldIndices(train: @[0,1],test: @[2,3]),FoldIndices(train: @[2,3],test: @[0,1])]
let oof=weightedOutOfFoldPredict(weightedPipeline([],weightedOnlineRegressorEstimator(batchSize=4,epochs=2)),x,y,w,folds)
doAssert oof.rows== @[0,1,2,3] and oof.predictions.shape== @[4,1]
# KMeans: initial centers contribute no pseudo-mass; assignments frozen per batch.
let init=data([3,1],[0'f32,10,100])
let bx=data([5,1],[0'f32,4,9,11,100])
let bw=data([5],[1'f32,3,4,1,0])
var km=newWeightedMiniBatchKMeans(init)
let km0=encodeClassicModel(km)
km.partialFitMiniBatchKMeans(bx,zeros([5]))
doAssert encodeClassicModel(km)==km0
km.partialFitMiniBatchKMeans(bx,bw)
doAssert km.miniBatchCounts== @[2,2,0]
doAssert km.miniBatchMasses== @[4.0,5,0] and km.miniBatchMass==9
near(km.miniBatchCenters[0,0],3); near(km.miniBatchCenters[1,0],9.4); near(km.miniBatchCenters[2,0],100)
near(km.miniBatchInertia(bx,bw),15.2)
let kblob=encodeClassicModel(km)
let ks=km
var kr=decodeClassicModel(kblob,WeightedMiniBatchKMeans)
let bx2=data([3,1],[3'f32,8,90])
let bw2=data([3,1],[2'f32,3,4])
km.partialFitMiniBatchKMeans(bx2,bw2); kr.partialFitMiniBatchKMeans(bx2,bw2)
doAssert encodeClassicModel(km)==encodeClassicModel(kr) and encodeClassicModel(ks)==kblob
doAssert km.miniBatchMasses== @[6.0,8,4] and km.miniBatchSampleCount==7 and km.miniBatchUpdates==2
near(km.miniBatchCenters[0,0],3); near(km.miniBatchCenters[1,0],71.0/8); near(km.miniBatchCenters[2,0],90)
let preserved=encodeClassicModel(km)
rejects: km.partialFitMiniBatchKMeans(bx2,bw2,maxBytes=1)
rejects: km.partialFitMiniBatchKMeans(data([1,1],[NaN.float32]),zeros([1]))
rejects: km.partialFitMiniBatchKMeans(bx2,data([3],[1'f32,-1,1]))
doAssert preserved==encodeClassicModel(km)
# Opposite large products separated by a tiny contribution; preserve sums in checkpoint.
var kc=newWeightedMiniBatchKMeans(data([1,1],[0'f32]))
kc.partialFitMiniBatchKMeans(data([2,1],[1e30'f32,3]),data([2],[1'f32,1]))
kc=decodeClassicModel(encodeClassicModel(kc),WeightedMiniBatchKMeans)
kc.partialFitMiniBatchKMeans(data([1,1],[-1e30'f32]),data([1],[1'f32]))
near(kc.miniBatchCenters[0,0],1,0)
let bigmass=data([2],[3e38'f32,3e38])
var bigk=newWeightedMiniBatchKMeans(data([1,1],[0'f32]))
bigk.partialFitMiniBatchKMeans(data([2,1],[-3e38'f32,3e38]),bigmass)
near(bigk.miniBatchCenters[0,0],0,0)
doAssert bigk.miniBatchMass>3.402823466e38
discard decodeClassicModel(encodeClassicModel(bigk),WeightedMiniBatchKMeans)
let fit=fitWeightedMiniBatchKMeans(bx,bw,2,batchSize=3,epochs=3,seed=12)
doAssert fit.miniBatchSampleCount==12 and fit.miniBatchMass==27
doAssert encodeClassicModel(fit)==encodeClassicModel(fitWeightedMiniBatchKMeans(bx,bw,2,batchSize=3,epochs=3,seed=12))
rejects: discard fitWeightedMiniBatchKMeans(bx,bw,5)
rejects: discard fitWeightedMiniBatchKMeans(bx,zeros([5]),2)
# Decoder rejects checksum-valid invalid mass and inconsistent centers.
var writer=beginClassicWrite(cmWeightedOnlineLinear,classicLimits())
writer.encodeClassicPayload(newOnlineRegressor(1))
writer.putF64(1); writer.putF64(0)
rejects: discard decodeClassicModel(finishClassicWrite(move(writer)),WeightedOnlineLinear)
var writer2=beginClassicWrite(cmWeightedMiniBatchKMeans,classicLimits())
writer2.encodeClassicPayload(newMiniBatchKMeans(init))
writer2.putSeq64(@[1.0,0,0]); writer2.putSeq64(@[0.0,0,0])
writer2.putTensor(zerosOf[float64]([3,1])); writer2.putTensor(zerosOf[float64]([3,1]))
rejects: discard decodeClassicModel(finishClassicWrite(move(writer2)),WeightedMiniBatchKMeans)
var oldCluster=newMiniBatchKMeans(data([1,1],[0'f32]))
oldCluster.partialFitMiniBatchKMeans(data([1,1],[2'f32]))
var writer3=beginClassicWrite(cmWeightedMiniBatchKMeans,classicLimits())
writer3.encodeClassicPayload(oldCluster)
writer3.putSeq64(@[1.0]); writer3.putSeq64(@[0.0])
writer3.putTensor(zerosOf[float64]([1,1])); writer3.putTensor(zerosOf[float64]([1,1]))
rejects: discard decodeClassicModel(finishClassicWrite(move(writer3)),WeightedMiniBatchKMeans)
rejects: discard decodeClassicModel(kblob,MiniBatchKMeans)
rejects: discard decodeClassicModel(classified[0..^2],WeightedOnlineLinear)
# Strided input and positive-row multicore work (above pool threshold).
let raw=empty([64,1536]); let sy=empty([1536]); let sw=empty([1536])
for i in 0..<1536:
  sy[i]=Scalar(i mod 4-2); sw[i]=Scalar(i mod 7)
  for j in 0..<64: raw[j,i]=Scalar(i mod 4)+Scalar((i*3+j*5) mod 13)/8
let sx=raw.transpose
var cvBytes,kmBytes:string
for threads in [1,4]:
  let ctx=newExecutionContext(threads=threads,backend=backendScalar,deterministic=true)
  withContext(ctx):
    var cm=newWeightedOnlineClassifier(64,[-2,-1,0,1])
    var clusters=newWeightedMiniBatchKMeans(sx.slice(0,0,4))
    cm.partialFitOnline(sx,sy,sw); clusters.partialFitMiniBatchKMeans(sx,sw)
    cm.partialFitOnline(sx,sy,sw); clusters.partialFitMiniBatchKMeans(sx,sw)
    if threads==1:
      cvBytes=encodeClassicModel(cm); kmBytes=encodeClassicModel(clusters)
    else:
      doAssert cvBytes==encodeClassicModel(cm) and kmBytes==encodeClassicModel(clusters)
    doAssert cm.onlinePredict(empty([0,64])).shape== @[0,1]
    doAssert clusters.predictMiniBatchKMeans(empty([0,64])).len==0
  shutdown(ctx)

block sparseOnline:
  let dense=data([5,3],[0'f32,0,0, 0,2,0, -1,0,4, 0,0,0, 3,0,0])
  let csr=toCSR(dense)
  let labels=data([5],[-3'f32,1,7,-3,1])
  let weights=data([5],[2'f32,1,0,0,3])
  let classes=[7,-3,1]
  let fitted=fitWeightedOnlineClassifier(csr,labels,weights,classes,2,3,0.2,0.3,0.5)
  let reference=fitWeightedOnlineClassifier(dense,labels,weights,classes,2,3,0.2,0.3,0.5)
  doAssert encodeClassicModel(fitted)==encodeClassicModel(reference)
  doAssert fitted.onlineUpdates==6 and fitted.onlineSampleCount==9
  close(fitted.onlineProbabilities(csr),reference.onlineProbabilities(dense))
  close(fitted.onlinePredict(csr),reference.onlinePredict(dense))
  var resumed=decodeClassicModel(encodeClassicModel(fitted),WeightedOnlineLinear)
  var baseline=reference
  resumed.partialFitOnline(dense,labels,weights)
  baseline.partialFitOnline(csr,labels,weights)
  doAssert encodeClassicModel(resumed)==encodeClassicModel(baseline)
  let before=encodeClassicModel(resumed)
  let zero=zeros([5])
  resumed.partialFitOnline(csr,labels,zero)
  rejects: resumed.partialFitOnline(csr,data([5],[-3'f32,1,99,-3,1]),weights)
  rejects: resumed.partialFitOnline(csr,labels,weights,maxWork=1)
  rejects: resumed.partialFitOnline(csr,labels,weights,maxBytes=1)
  rejects: resumed.partialFitOnline(toCSR(x),y,w)
  rejects: discard fitWeightedOnlineRegressor(csr,labels,zero)
  rejects: discard fitted.onlinePredict(csr,maxBytes=1)
  rejects: discard fitted.onlineProbabilities(csr,maxWork=1)
  doAssert before==encodeClassicModel(resumed)
  let blank=csrFromCOO(0,3,[])
  doAssert fitted.onlinePredict(blank).shape == @[0,1]
  doAssert fitted.onlineProbabilities(blank).shape == @[0,3]

block sparseWide:
  # A dense Float32 copy would require 40 MB. Only two entries are stored.
  let wide=csrFromCOO(1000,10000,[(0,9999,2'f32),(999,0,3'f32)])
  let targets=zeros([1000]); targets.basePtr[0]=4; targets.basePtr[999]=2
  let weights=zeros([1000]); weights.basePtr[0]=1; weights.basePtr[999]=1
  let reg=fitWeightedOnlineRegressor(wide,targets,weights,1000,1,0.5,
    maxWork=100000,maxBytes=300000)
  let pred=reg.onlinePredict(wide,maxWork=10000,maxBytes=12000)
  near(pred.basePtr[0],5.5)
  near(pred.basePtr[1],1.5)
  near(pred.basePtr[999],6.0)
  rejects: discard reg.onlineProbabilities(wide)
  rejects: discard fitWeightedOnlineRegressor(wide,targets,weights,1,1,maxWork=100000)

block sparseClusters:
  let dense=data([6,3],[0'f32,0,0, 0,2,0, -1,0,4, 0,0,0, 3,0,0, 0,0,-2])
  let csr=toCSR(dense)
  let weights=data([6],[2'f32,1,0,0,3,2])
  let initial=data([3,3],[0'f32,0,0, 0,2,0, 0,0,10])
  var a=newWeightedMiniBatchKMeans(initial)
  var b=a
  for e in 0..<3:
    for start in countup(0,5,2):
      let stop=min(start+2,6)
      let xx=dense.slice(0,start,stop); let ww=weights.slice(0,start,stop)
      a.partialFitMiniBatchKMeans(xx,ww)
      b.partialFitMiniBatchKMeans(toCSR(xx),ww)
      doAssert encodeClassicModel(a)==encodeClassicModel(b)
      b=decodeClassicModel(encodeClassicModel(b),WeightedMiniBatchKMeans)
  doAssert a.predictMiniBatchKMeans(dense)==b.predictMiniBatchKMeans(csr)
  near(a.miniBatchInertia(dense,weights),b.miniBatchInertia(csr,weights),0)
  let fa=fitWeightedMiniBatchKMeans(dense,weights,2,batchSize=2,epochs=3,seed=12)
  let fb=fitWeightedMiniBatchKMeans(csr,weights,2,batchSize=2,epochs=3,seed=12)
  doAssert encodeClassicModel(fa)==encodeClassicModel(fb)
  let signedZero=data([2,1],[-0.0'f32,-0.0'f32])
  let zeroWeights=ones([2])
  let za=fitWeightedMiniBatchKMeans(signedZero,zeroWeights,2)
  let zb=fitWeightedMiniBatchKMeans(toCSR(signedZero),zeroWeights,2)
  doAssert encodeClassicModel(za)==encodeClassicModel(zb)
  let saved=encodeClassicModel(b)
  b.partialFitMiniBatchKMeans(csr,zeros([6]))
  rejects: b.partialFitMiniBatchKMeans(csr,data([6],[2'f32,1,-1,0,3,2]))
  rejects: b.partialFitMiniBatchKMeans(csr,weights,maxWork=1)
  rejects: b.partialFitMiniBatchKMeans(csr,weights,maxBytes=1)
  rejects: b.partialFitMiniBatchKMeans(csrFromCOO(6,4,[]),weights)
  rejects: b.partialFitMiniBatchKMeans(csrFromCOO(0,3,[]),zeros([0]))
  rejects: discard fitWeightedMiniBatchKMeans(csr,zeros([6]),2)
  rejects: discard fitWeightedMiniBatchKMeans(csr,weights,5)
  rejects: discard fitWeightedMiniBatchKMeans(csr,weights,2,maxWork=1)
  rejects: discard b.predictMiniBatchKMeans(csr,maxBytes=1)
  rejects: discard b.miniBatchInertia(csr,weights,maxWork=1)
  doAssert encodeClassicModel(b)==saved
  doAssert b.predictMiniBatchKMeans(csrFromCOO(0,3,[])).len==0
  # Direct differences retain small distances beside large equal coordinates.
  let extreme=data([2,2],[1e30'f32,1, 1e30'f32,3])
  let query=data([1,2],[1e30'f32,2.5])
  let model=newWeightedMiniBatchKMeans(extreme)
  doAssert model.predictMiniBatchKMeans(toCSR(query))== @[1]
  near(model.miniBatchInertia(toCSR(query),ones([1])),0.25,0)
  # A CSR zero observation must change the denominator, not the numerator.
  var z=newWeightedMiniBatchKMeans(data([1,2],[7'f32,3]))
  z.partialFitMiniBatchKMeans(csrFromCOO(2,2,[(0,1,4'f32)]),data([2],[1'f32,3]))
  near(z.miniBatchCenters[0,0],0,0)
  near(z.miniBatchCenters[0,1],1,0)
  doAssert z.miniBatchMass==4 and z.miniBatchCounts== @[2]
  # Compensated cancellation across checkpoint boundaries.
  var compensated=newWeightedMiniBatchKMeans(data([1,1],[0'f32]))
  compensated.partialFitMiniBatchKMeans(csrFromCOO(2,1,[(0,0,1e30'f32),(1,0,3'f32)]),ones([2]))
  compensated=decodeClassicModel(encodeClassicModel(compensated),WeightedMiniBatchKMeans)
  compensated.partialFitMiniBatchKMeans(csrFromCOO(1,1,[(0,0,-1e30'f32)]),ones([1]))
  near(compensated.miniBatchCenters[0,0],1,0)

block sparseClusterWide:
  # 10.24 MB of dense features; declared fit scratch budget is 350 kB.
  let wide=csrFromCOO(256,10000,[(0,9999,2'f32),(255,0,3'f32)])
  let weights=zeros([256]); weights.basePtr[0]=1; weights.basePtr[255]=3
  let model=fitWeightedMiniBatchKMeans(wide,weights,1,batchSize=256,epochs=1,
    maxWork=3000000,maxBytes=350000)
  near(model.miniBatchCenters[0,0],2.25,0)
  near(model.miniBatchCenters[0,9999],0.5,0)
  near(model.miniBatchInertia(wide,weights,maxWork=3000000,maxBytes=10000),9.75,0)
  doAssert model.predictMiniBatchKMeans(wide,maxWork=3000000,maxBytes=5000).len==256

block parallelSparseClusters:
  let x=zeros([1024,64])
  let weights=empty([1024])
  let centers=zeros([4,64])
  for j in 0..<4: centers[j,j]=Scalar(j+1)
  for i in 0..<1024:
    weights[i]=Scalar(i mod 5)
    if i mod 7!=0:
      x[i,i mod 64]=Scalar(i mod 13+1)
      x[i,(i+17) mod 64]=Scalar(i mod 3-1)
  let sparse=toCSR(x)
  var baseline:string
  var baselinePred:seq[int]
  var baselineInertia:float64
  for threads in [1,2,4]:
    let ctx=newExecutionContext(threads=threads,backend=backendScalar,deterministic=true)
    withContext(ctx):
      var denseModel=newWeightedMiniBatchKMeans(centers)
      var sparseModel=newWeightedMiniBatchKMeans(centers)
      for batch in 0..<3:
        denseModel.partialFitMiniBatchKMeans(x,weights)
        sparseModel.partialFitMiniBatchKMeans(sparse,weights)
        doAssert encodeClassicModel(denseModel)==encodeClassicModel(sparseModel)
      let pred=sparseModel.predictMiniBatchKMeans(sparse)
      let inertia=sparseModel.miniBatchInertia(sparse,weights)
      doAssert pred==denseModel.predictMiniBatchKMeans(x)
      near(inertia,denseModel.miniBatchInertia(x,weights),0)
      if threads==1:
        baseline=encodeClassicModel(sparseModel)
        baselinePred=pred; baselineInertia=inertia
      else:
        doAssert encodeClassicModel(sparseModel)==baseline
        doAssert pred==baselinePred
        near(inertia,baselineInertia,0)
    shutdown(ctx)

echo "weighted online learning PASS"
