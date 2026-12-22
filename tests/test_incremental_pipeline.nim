## Incremental pipeline lifecycle, dense/CSR parity and transactional persistence.
import std/[math,os,tempfiles]
import nimml
import nimml/classic/persist_codec

proc data(shape:openArray[int];v:openArray[float32]):Tensor =
  result=empty(shape)
  doAssert result.numel==v.len
  for i,x in v: result.basePtr[i]=x
proc same(a,b:Tensor;tol=0.0) =
  doAssert a.shape==b.shape
  let aa=a.contiguous; let bb=b.contiguous
  for i in 0..<aa.numel:
    doAssert abs(float64(aa.basePtr[i])-float64(bb.basePtr[i]))<=tol
template rejects(body:untyped) =
  block:
    var rejected=false
    try: body
    except ValueError: rejected=true
    doAssert rejected

let x=data([4,3],[2'f32,0,0, 0,4,0, 100,100,100, 4,0,0])
let y=data([4],[1'f32,3,99,2])
let w=data([4],[1'f32,2,0,1])
let csr=toCSR(x)
let scaled=data([4,3],[0.5'f32,0,0, 0,1,0, 25,25,100, 1,0,0])

block linearPipeline:
  var a=newIncrementalPipeline(newWeightedOnlineRegressor(3,learningRate=0.1),ipMaxAbs)
  var b=a
  let emptyState=encodeClassicModel(a)
  rejects: a.freezeIncrementalPipeline()
  rejects: a.partialFitIncrementalPipeline(x,y,w)
  rejects: discard a.predict(x)
  a.calibrateIncrementalPipeline(x,zeros([4]))
  doAssert encodeClassicModel(a)==emptyState
  a.calibrateIncrementalPipeline(x.slice(0,0,2),w.slice(0,0,2))
  b.calibrateIncrementalPipeline(toCSR(x.slice(0,0,2)),w.slice(0,0,2))
  doAssert encodeClassicModel(a)==encodeClassicModel(b)
  b=decodeClassicModel(encodeClassicModel(b),IncrementalPipeline)
  let before=encodeClassicModel(a)
  rejects: a.calibrateIncrementalPipeline(data([1,3],[NaN.float32,0,0]),zeros([1]))
  rejects: a.calibrateIncrementalPipeline(x,w,maxBytes=1)
  doAssert encodeClassicModel(a)==before
  a.calibrateIncrementalPipeline(x.slice(0,2,4),w.slice(0,2,4))
  b.calibrateIncrementalPipeline(toCSR(x.slice(0,2,4)),w.slice(0,2,4))
  a.freezeIncrementalPipeline(); b.freezeIncrementalPipeline()
  doAssert a.pipelineFrozen and b.pipelineFrozen
  same(a.transformIncrementalFeatures(x),scaled)
  same(b.transformIncrementalFeatures(csr).toDense,scaled)
  doAssert encodeClassicModel(a)==encodeClassicModel(b)
  let frozen=encodeClassicModel(a)
  rejects: a.calibrateIncrementalPipeline(x,w)
  a.freezeIncrementalPipeline()
  a.partialFitIncrementalPipeline(x,y,zeros([4]))
  doAssert encodeClassicModel(a)==frozen
  var direct=newWeightedOnlineRegressor(3,learningRate=0.1)
  for i in 0..<3:
    direct.partialFitOnline(scaled,y,w)
    a.partialFitIncrementalPipeline(x,y,w)
    b.partialFitIncrementalPipeline(csr,y,w)
    doAssert encodeClassicModel(a)==encodeClassicModel(b)
    same(a.predict(x),direct.onlinePredict(scaled))
    same(b.predict(csr),direct.onlinePredict(scaled))
    b=decodeClassicModel(encodeClassicModel(b),IncrementalPipeline)
  doAssert a.pipelineSampleCount==9 and a.pipelineMass==12
  let trained=encodeClassicModel(a)
  rejects: a.partialFitIncrementalPipeline(x,y,data([4],[1'f32,2,-1,1]))
  rejects: a.partialFitIncrementalPipeline(csr,y,w,maxWork=1)
  rejects: a.partialFitIncrementalPipeline(csr,y,w,maxBytes=1)
  rejects: a.partialFitIncrementalPipeline(csrFromCOO(4,4,[]),y,w)
  rejects: a.partialFitIncrementalPipeline(x,w)
  rejects: discard a.incrementalPipelineProbabilities(x)
  doAssert encodeClassicModel(a)==trained
  rejects: discard decodeClassicModel(trained[0..^2],IncrementalPipeline)
  rejects: discard decodeClassicModel(trained,WeightedOnlineLinear)
  let (f,path)=createTempFile("nimml-incremental-pipeline-", ".bin")
  close(f)
  try:
    saveClassicModel(a,path)
    let restored=loadClassicModel(path,IncrementalPipeline)
    doAssert encodeClassicModel(restored)==trained
  finally:
    if fileExists(path): removeFile(path)

block classifierAndNB:
  let labels=data([4],[-3'f32,7,-3,7])
  var a=newIncrementalPipeline(newWeightedOnlineClassifier(3,[7,-3]),ipMaxAbs)
  var b=a
  a.calibrateIncrementalPipeline(x,w); a.freezeIncrementalPipeline()
  b.calibrateIncrementalPipeline(csr,w); b.freezeIncrementalPipeline()
  a.partialFitIncrementalPipeline(x,labels,w)
  b.partialFitIncrementalPipeline(csr,labels,w)
  doAssert encodeClassicModel(a)==encodeClassicModel(b)
  same(a.incrementalPipelineProbabilities(x),b.incrementalPipelineProbabilities(csr))
  doAssert a.pipelineClassOrder== @[-3,7]
  var nb=newIncrementalPipeline(newWeightedIncrementalMultinomialNB(3,[-3,7]),ipMaxAbs)
  nb.calibrateIncrementalPipeline(csr,w); nb.freezeIncrementalPipeline()
  var direct=newWeightedIncrementalMultinomialNB(3,[-3,7])
  for i in 0..<2:
    nb.partialFitIncrementalPipeline(csr,labels,w)
    direct.partialFitMultinomialNB(toCSR(scaled),labels,w)
    same(nb.incrementalPipelineProbabilities(csr),direct.predictIncrementalMultinomialProba(toCSR(scaled)))
    nb=decodeClassicModel(encodeClassicModel(nb),IncrementalPipeline)
  rejects: discard newIncrementalPipeline(newWeightedIncrementalMultinomialNB(3,[-3,7]),ipStandardize)

block centeredGaussian:
  let labels=data([4],[-3'f32,7,-3,7])
  var p=newIncrementalPipeline(newWeightedIncrementalGaussianNB(3,[-3,7]),ipStandardize)
  p.calibrateIncrementalPipeline(x,w)
  p=decodeClassicModel(encodeClassicModel(p),IncrementalPipeline)
  p.freezeIncrementalPipeline()
  let standard=fitWeightedIncrementalStandardizer(x,w)
  let features=standard.incrementalStandardize(x)
  same(p.transformIncrementalFeatures(x),features)
  var direct=newWeightedIncrementalGaussianNB(3,[-3,7])
  p.partialFitIncrementalPipeline(x,labels,w)
  direct.partialFitGaussianNB(features,labels,w)
  same(p.incrementalPipelineProbabilities(x),direct.predictIncrementalGaussianProba(features))
  let before=encodeClassicModel(p)
  rejects: p.partialFitIncrementalPipeline(csr,labels,w)
  doAssert encodeClassicModel(p)==before

block clusteringPipeline:
  let centers=data([2,3],[0'f32,0,0, 4,4,0])
  var p=newIncrementalPipeline(newWeightedMiniBatchKMeans(centers),ipMaxAbs)
  var q=p
  p.calibrateIncrementalPipeline(csr,w); q.calibrateIncrementalPipeline(x,w)
  p.freezeIncrementalPipeline(); q.freezeIncrementalPipeline()
  var direct=newWeightedMiniBatchKMeans(data([2,3],[0'f32,0,0, 1,1,0]))
  for i in 0..<3:
    p.partialFitIncrementalPipeline(csr,w); q.partialFitIncrementalPipeline(x,w)
    direct.partialFitMiniBatchKMeans(scaled,w)
    doAssert encodeClassicModel(p)==encodeClassicModel(q)
    doAssert p.predictIncrementalClusters(csr)==direct.predictMiniBatchKMeans(scaled)
    doAssert p.incrementalPipelineInertia(csr,w)==direct.miniBatchInertia(scaled,w)
    p=decodeClassicModel(encodeClassicModel(p),IncrementalPipeline)
  doAssert p.pipelineMass==12 and p.pipelineSampleCount==9
  rejects: p.partialFitIncrementalPipeline(csr,y,w)

block wideSparse:
  let wide=csrFromCOO(100,10000,[(0,9999,2'f32),(99,0,3'f32)])
  let weights=ones([100])
  var p=newIncrementalPipeline(newWeightedOnlineRegressor(10000),ipMaxAbs)
  p.calibrateIncrementalPipeline(wide,weights,maxWork=100000,maxBytes=150000)
  p.freezeIncrementalPipeline(maxWork=100000,maxBytes=150000)
  let z=p.transformIncrementalFeatures(wide,maxWork=100000,maxBytes=150000)
  doAssert z.nnz==2 and z.valueAt(0)==1 and z.valueAt(1)==1
  p.partialFitIncrementalPipeline(wide,zeros([100]),weights,maxWork=100000,maxBytes=200000)
  doAssert p.pipelineSampleCount==100
  doAssert p.predict(wide,maxWork=100000,maxBytes=150000).shape== @[100,1]

block invalidPayload:
  var writer=beginClassicWrite(cmIncrementalPipeline,classicLimits())
  writer.putInt(4); writer.putU32(uint32(ord(ipIdentity))); writer.putU32(uint32(ord(ieOnlineLinear)))
  writer.putBool(true); writer.putBool(false)
  writer.encodeClassicPayload(newWeightedOnlineRegressor(3))
  rejects: discard decodeClassicModel(finishClassicWrite(move(writer)),IncrementalPipeline)
  var writer2=beginClassicWrite(cmIncrementalPipeline,classicLimits())
  writer2.putInt(3); writer2.putU32(999'u32); writer2.putU32(0)
  rejects: discard decodeClassicModel(finishClassicWrite(move(writer2)),IncrementalPipeline)

block identityContract:
  let p=newIncrementalPipeline(newWeightedOnlineRegressor(2))
  doAssert p.pipelineInputWidth==2 and p.pipelineFeatureWidth==2
  let a=data([2,2],[1'f32,2,3,4]).transpose
  same(p.transformIncrementalFeatures(a),a)
  rejects: discard p.transformIncrementalFeatures(data([1,2],[NaN.float32,0]))
  rejects: discard p.transformIncrementalFeatures(a,maxBytes=1)
  rejects: discard p.transformIncrementalFeatures(a,maxWork=1)
  rejects: discard p.transformIncrementalFeatures(toCSR(a),maxWork= -1)
  var writer=beginClassicWrite(cmIncrementalPipeline,classicLimits())
  writer.putInt(2); writer.putU32(uint32(ord(ipMaxAbs))); writer.putU32(uint32(ord(ieOnlineLinear)))
  writer.putBool(true); writer.putBool(true)
  writer.putSeq64(@[1.0,1e-100])
  writer.encodeClassicPayload(newWeightedOnlineRegressor(2))
  rejects: discard decodeClassicModel(finishClassicWrite(move(writer)),IncrementalPipeline)

echo "incremental pipeline PASS"
