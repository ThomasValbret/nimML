## Resumable weighted pipelines with an explicit calibration/freeze boundary.
import ../core/[alloc,tensor]
import ../ops/sparse
import ../data/sample_weights
import ./[persist_codec,online_learning,incremental_statistics]

type
  IncrementalPreprocessing* = enum
    ipIdentity, ipMaxAbs, ipStandardize
  IncrementalEstimatorKind* = enum
    ieOnlineLinear, ieGaussianNB, ieMultinomialNB, ieMiniBatchKMeans
  IncrementalPipeline* = object
    width:int
    preprocessing:IncrementalPreprocessing
    kind:IncrementalEstimatorKind
    frozen,seen:bool
    maxima:seq[float64]
    standardizer:WeightedIncrementalStandardizer
    linear:WeightedOnlineLinear
    gaussian:WeightedIncrementalGaussianNB
    multinomial:WeightedIncrementalMultinomialNB
    clusters:WeightedMiniBatchKMeans

const PipelineMaxF32=3.4028234663852886e38

proc require(ok:bool;message:string) =
  if not ok: raise newException(ValueError,message)
proc budget(work,bytes:float64;maxWork,maxBytes:int) =
  require(maxWork>=0 and maxBytes>=0 and work<=float64(maxWork) and
    bytes<=float64(maxBytes),"incremental pipeline stage budget exceeded")

proc pipelineWidth*(p:IncrementalPipeline):int = p.width
proc pipelineInputWidth*(p:IncrementalPipeline):int =
  require(p.width>0,"uninitialized incremental pipeline")
  p.width
proc pipelineFeatureWidth*(p:IncrementalPipeline):int =
  p.pipelineInputWidth
proc pipelinePreprocessing*(p:IncrementalPipeline):IncrementalPreprocessing = p.preprocessing
proc pipelineEstimatorKind*(p:IncrementalPipeline):IncrementalEstimatorKind = p.kind
proc pipelineFrozen*(p:IncrementalPipeline):bool = p.frozen
proc pipelineSampleCount*(p:IncrementalPipeline):int =
  case p.kind
  of ieOnlineLinear: p.linear.onlineSampleCount
  of ieGaussianNB: p.gaussian.incrementalSampleCount
  of ieMultinomialNB: p.multinomial.incrementalSampleCount
  of ieMiniBatchKMeans: p.clusters.miniBatchSampleCount
proc pipelineMass*(p:IncrementalPipeline):float64 =
  case p.kind
  of ieOnlineLinear: p.linear.onlineMass
  of ieGaussianNB: p.gaussian.incrementalMass
  of ieMultinomialNB: p.multinomial.incrementalMass
  of ieMiniBatchKMeans: p.clusters.miniBatchMass
proc pipelineClassOrder*(p:IncrementalPipeline):seq[int] =
  case p.kind
  of ieOnlineLinear: p.linear.onlineClassOrder
  of ieGaussianNB: p.gaussian.incrementalClasses
  of ieMultinomialNB: p.multinomial.incrementalClasses
  of ieMiniBatchKMeans: @[]

proc initPipeline(width:int;kind:IncrementalEstimatorKind;preprocessing:IncrementalPreprocessing;
  minScale:float64):IncrementalPipeline =
  require(width>0 and width<=MaxOnlineParameters,"invalid pipeline width")
  require(finiteNumber(minScale) and minScale>0,"invalid pipeline minimum scale")
  require(kind!=ieMultinomialNB or preprocessing!=ipStandardize,
    "centered preprocessing is incompatible with multinomial NB")
  result.width=width; result.kind=kind; result.preprocessing=preprocessing
  case preprocessing
  of ipIdentity: result.frozen=true
  of ipMaxAbs: result.maxima=newSeq[float64](width)
  of ipStandardize: result.standardizer=newWeightedIncrementalStandardizer(width,minScale)

proc newIncrementalPipeline*(model:WeightedOnlineLinear;preprocessing=ipIdentity;
  minScale=1e-7):IncrementalPipeline =
  require(model.onlineSampleCount==0,"pipeline requires a fresh estimator")
  result=initPipeline(model.onlineWidth,ieOnlineLinear,preprocessing,minScale)
  result.linear=model
proc newIncrementalPipeline*(model:WeightedIncrementalGaussianNB;preprocessing=ipIdentity;
  minScale=1e-7):IncrementalPipeline =
  require(model.incrementalSampleCount==0,"pipeline requires a fresh estimator")
  result=initPipeline(model.incrementalWidth,ieGaussianNB,preprocessing,minScale)
  result.gaussian=model
proc newIncrementalPipeline*(model:WeightedIncrementalMultinomialNB;preprocessing=ipIdentity;
  minScale=1e-7):IncrementalPipeline =
  require(model.incrementalSampleCount==0,"pipeline requires a fresh estimator")
  result=initPipeline(model.incrementalWidth,ieMultinomialNB,preprocessing,minScale)
  result.multinomial=model
proc newIncrementalPipeline*(model:WeightedMiniBatchKMeans;preprocessing=ipIdentity;
  minScale=1e-7):IncrementalPipeline =
  ## Initial centers are raw coordinates; freeze transforms them once.
  require(model.miniBatchSampleCount==0,"pipeline requires a fresh estimator")
  result=initPipeline(model.miniBatchWidth,ieMiniBatchKMeans,preprocessing,minScale)
  result.clusters=model

proc denseRows(p:IncrementalPipeline;x:Tensor;allowEmpty=false):int =
  require(p.width>0 and x!=nil and x.shape.len==2 and x.shape[1]==p.width and
    (allowEmpty or x.shape[0]>0),"invalid incremental pipeline dense features")
  x.shape[0]
proc sparseRows(p:IncrementalPipeline;x:CsrMatrix;allowEmpty=false):int =
  require(p.width>0 and x!=nil and x.cols==p.width and (allowEmpty or x.rows>0),
    "invalid incremental pipeline sparse features")
  require(p.preprocessing!=ipStandardize and p.kind!=ieGaussianNB,
    "centered standardization and Gaussian NB are dense-only")
  x.rows
proc copyMaxima(p:IncrementalPipeline):seq[float64] =
  result=newSeq[float64](p.maxima.len)
  for i,v in p.maxima: result[i]=v

proc calibrateIncrementalPipeline*(p:var IncrementalPipeline;x,sampleWeight:Tensor;
  maxWork=DefaultOnlineWork;maxBytes=DefaultOnlineBytes) =
  require(not p.frozen,"pipeline preprocessing already frozen")
  let n=p.denseRows(x); let d=p.width
  case p.preprocessing
  of ipIdentity: require(false,"identity needs no calibration")
  of ipStandardize:
    var next=p.standardizer
    next.partialFitStandardizer(x,sampleWeight,maxWork,maxBytes)
    p.standardizer=next
  of ipMaxAbs:
    let nd=float64(n)*float64(d)
    budget(2*nd+float64(n)+float64(d),4*nd+16*float64(n)+8*float64(d),maxWork,maxBytes)
    let w=checkedSampleWeights(sampleWeight,n,true)
    let a=x.contiguous
    var next=p.copyMaxima
    for i in 0..<n:
      for j in 0..<d:
        let v=float64(a.basePtr[i*d+j])
        require(finiteNumber(v),"nonfinite pipeline calibration input")
        if w.values[i]>0: next[j]=max(next[j],abs(v))
    if w.total>0:
      p.maxima=next; p.seen=true

proc calibrateIncrementalPipeline*(p:var IncrementalPipeline;x:CsrMatrix;sampleWeight:Tensor;
  maxWork=DefaultOnlineWork;maxBytes=DefaultOnlineBytes) =
  require(not p.frozen and p.preprocessing==ipMaxAbs,"sparse calibration requires unfrozen max-abs")
  let n=p.sparseRows(x); let d=p.width
  budget(float64(x.nnz)+float64(n)+float64(d),
    16*float64(n)+8*float64(d),maxWork,maxBytes)
  let w=checkedSampleWeights(sampleWeight,n,true)
  if w.total==0: return
  var next=p.copyMaxima
  for i in 0..<n:
    if w.values[i]>0:
      for t in x.rowStart(i)..<x.rowEnd(i):
        let j=x.columnAt(t)
        next[j]=max(next[j],abs(float64(x.valueAt(t))))
  p.maxima=next; p.seen=true

proc transformIncrementalFeatures*(p:IncrementalPipeline;x:Tensor;
  maxWork=DefaultOnlineWork;maxBytes=DefaultOnlineBytes):Tensor =
  require(p.frozen,"freeze pipeline preprocessing before use")
  let n=p.denseRows(x,true); let d=p.width
  case p.preprocessing
  of ipIdentity:
    let nd=float64(n)*float64(d)
    budget(nd,if x.isContiguous: 0.0 else: 4*nd,maxWork,maxBytes)
    let a=x.contiguous
    for i in 0..<a.numel:
      require(finiteNumber(float64(a.basePtr[i])),"nonfinite identity pipeline input")
    result=x
  of ipStandardize: result=p.standardizer.incrementalStandardize(x,maxWork,maxBytes)
  of ipMaxAbs:
    let nd=float64(n)*float64(d)
    budget(2*nd+float64(d),8*nd,maxWork,maxBytes)
    let a=x.contiguous
    result=empty([n,d])
    for i in 0..<n:
      for j in 0..<d:
        let v=float64(a.basePtr[i*d+j])/p.maxima[j]
        require(finiteNumber(v) and abs(v)<=PipelineMaxF32,"invalid scaled dense value")
        let f=Scalar(v)
        result.basePtr[i*d+j]=if f==0: 0'f32 else: f
proc transformIncrementalFeatures*(p:IncrementalPipeline;x:CsrMatrix;
  maxWork=DefaultOnlineWork;maxBytes=DefaultOnlineBytes):CsrMatrix =
  require(p.frozen,"freeze pipeline preprocessing before use")
  let n=p.sparseRows(x,true)
  case p.preprocessing
  of ipIdentity:
    budget(0,0,maxWork,maxBytes)
    result=x
  of ipMaxAbs:
    budget(4*float64(x.nnz)+float64(n)+float64(p.width),
      12*float64(x.nnz)+8*(float64(n)+1),maxWork,maxBytes)
    result=divideCsrColumns(x,p.maxima)
  of ipStandardize: require(false,"sparse centering is unsupported")

proc freezeIncrementalPipeline*(p:var IncrementalPipeline;
  maxWork=DefaultOnlineWork;maxBytes=DefaultOnlineBytes) =
  require(p.width>0,"uninitialized incremental pipeline")
  if p.frozen: return
  var next=p
  case p.preprocessing
  of ipIdentity: require(false,"invalid identity pipeline state")
  of ipMaxAbs:
    require(p.seen,"max-abs calibration needs positive sample mass")
    budget(float64(p.width),8*float64(p.width),maxWork,maxBytes)
    next.maxima=p.copyMaxima
    for v in next.maxima.mitems:
      if v==0: v=1
  of ipStandardize:
    require(p.standardizer.incrementalMass>0,"standardizer calibration needs positive sample mass")
  next.frozen=true
  if next.kind==ieMiniBatchKMeans:
    # Check before copying centers and constructing the replacement estimator.
    let k=float64(next.clusters.miniBatchCounts.len)
    let kd=k*float64(next.width)
    budget(8*kd+float64(next.width),64*kd+64*k+8*float64(next.width),maxWork,maxBytes)
    let centers=next.clusters.miniBatchCenters
    let raw=empty(centers.shape)
    for i in 0..<raw.numel: raw.basePtr[i]=Scalar(centers.basePtr[i])
    let scaled=next.transformIncrementalFeatures(raw,maxWork,maxBytes)
    next.clusters=newWeightedMiniBatchKMeans(scaled)
  p=next

proc partialFitIncrementalPipeline*[X:Tensor|CsrMatrix](p:var IncrementalPipeline;x:X;y,sampleWeight:Tensor;
  maxWork=DefaultOnlineWork;maxBytes=DefaultOnlineBytes) =
  require(p.kind!=ieMiniBatchKMeans,"use unlabeled pipeline update for clustering")
  let features=p.transformIncrementalFeatures(x,maxWork,maxBytes)
  var next=p
  case p.kind
  of ieOnlineLinear: next.linear.partialFitOnline(features,y,sampleWeight,maxWork,maxBytes)
  of ieGaussianNB:
    when X is Tensor: next.gaussian.partialFitGaussianNB(features,y,sampleWeight,maxWork,maxBytes)
    else: require(false,"Gaussian NB is dense-only")
  of ieMultinomialNB: next.multinomial.partialFitMultinomialNB(features,y,sampleWeight,maxWork,maxBytes)
  of ieMiniBatchKMeans: require(false,"clustering does not accept labels")
  p=next
proc partialFitIncrementalPipeline*[X:Tensor|CsrMatrix](p:var IncrementalPipeline;x:X;sampleWeight:Tensor;
  maxWork=DefaultOnlineWork;maxBytes=DefaultOnlineBytes) =
  require(p.kind==ieMiniBatchKMeans,"supervised pipeline needs targets")
  let features=p.transformIncrementalFeatures(x,maxWork,maxBytes)
  var next=p
  next.clusters.partialFitMiniBatchKMeans(features,sampleWeight,maxWork,maxBytes)
  p=next

proc predictIncrementalClusters*[X:Tensor|CsrMatrix](p:IncrementalPipeline;x:X;
  maxWork=DefaultOnlineWork;maxBytes=DefaultOnlineBytes):seq[int] =
  require(p.kind==ieMiniBatchKMeans,"pipeline is not a clusterer")
  p.clusters.predictMiniBatchKMeans(p.transformIncrementalFeatures(x,maxWork,maxBytes),maxWork,maxBytes)
proc incrementalPipelineInertia*[X:Tensor|CsrMatrix](p:IncrementalPipeline;x:X;sampleWeight:Tensor;
  maxWork=DefaultOnlineWork;maxBytes=DefaultOnlineBytes):float64 =
  require(p.kind==ieMiniBatchKMeans,"pipeline is not a clusterer")
  p.clusters.miniBatchInertia(p.transformIncrementalFeatures(x,maxWork,maxBytes),sampleWeight,maxWork,maxBytes)
proc predict*[X:Tensor|CsrMatrix](p:IncrementalPipeline;x:X;
  maxWork=DefaultOnlineWork;maxBytes=DefaultOnlineBytes):Tensor =
  let features=p.transformIncrementalFeatures(x,maxWork,maxBytes)
  case p.kind
  of ieOnlineLinear: result=p.linear.onlinePredict(features,maxWork,maxBytes)
  of ieGaussianNB:
    when X is Tensor: result=p.gaussian.predictIncrementalGaussianNB(features,maxWork,maxBytes)
    else: require(false,"Gaussian NB is dense-only")
  of ieMultinomialNB: result=p.multinomial.predictIncrementalMultinomialNB(features,maxWork,maxBytes)
  of ieMiniBatchKMeans:
    let ids=p.clusters.predictMiniBatchKMeans(features,maxWork,maxBytes)
    result=empty([ids.len,1])
    for i,v in ids: result.basePtr[i]=Scalar(v)
proc incrementalPipelineProbabilities*[X:Tensor|CsrMatrix](p:IncrementalPipeline;x:X;
  maxWork=DefaultOnlineWork;maxBytes=DefaultOnlineBytes):Tensor =
  let features=p.transformIncrementalFeatures(x,maxWork,maxBytes)
  case p.kind
  of ieOnlineLinear: result=p.linear.onlineProbabilities(features,maxWork,maxBytes)
  of ieGaussianNB:
    when X is Tensor: result=p.gaussian.predictIncrementalGaussianProba(features,maxWork,maxBytes)
    else: require(false,"Gaussian NB is dense-only")
  of ieMultinomialNB: result=p.multinomial.predictIncrementalMultinomialProba(features,maxWork,maxBytes)
  of ieMiniBatchKMeans: require(false,"clustering has no class probabilities")

proc checkPipeline(p:IncrementalPipeline) =
  codecCheck(p.width>0 and p.width<=MaxOnlineParameters,"invalid incremental pipeline width")
  codecCheck(p.kind!=ieMultinomialNB or p.preprocessing!=ipStandardize,"incompatible pipeline preprocessing")
  let width=case p.kind
    of ieOnlineLinear: p.linear.onlineWidth
    of ieGaussianNB: p.gaussian.incrementalWidth
    of ieMultinomialNB: p.multinomial.incrementalWidth
    of ieMiniBatchKMeans: p.clusters.miniBatchWidth
  codecCheck(width==p.width,"pipeline estimator width mismatch")
  codecCheck(p.frozen or p.pipelineSampleCount==0,"trained estimator in calibration state")
  case p.preprocessing
  of ipIdentity: codecCheck(p.frozen and not p.seen,"invalid identity pipeline state")
  of ipMaxAbs:
    codecCheck(p.maxima.len==p.width and (not p.frozen or p.seen),"invalid pipeline maxima state")
    for v in p.maxima:
      codecCheck(finiteNumber(v) and v>=0 and v<=PipelineMaxF32 and
        (p.seen or v==0) and (not p.frozen or v>0),"invalid pipeline maximum")
      # MaxAbs maxima come from Float32 features (or the unit fallback).
      codecCheck(float64(Scalar(v))==v,"pipeline maximum is not representable in Float32")
  of ipStandardize:
    codecCheck(not p.seen and p.standardizer.incrementalWidth==p.width and
      (not p.frozen or p.standardizer.incrementalMass>0),"invalid pipeline standardizer state")

proc encodeClassicPayload*(w:var ClassicWriter;p:IncrementalPipeline) =
  p.checkPipeline()
  w.putInt(p.width); w.putU32(uint32(ord(p.preprocessing))); w.putU32(uint32(ord(p.kind)))
  w.putBool(p.frozen); w.putBool(p.seen)
  case p.preprocessing
  of ipIdentity: discard
  of ipMaxAbs: w.putSeq64(p.maxima)
  of ipStandardize: w.encodeClassicPayload(p.standardizer)
  case p.kind
  of ieOnlineLinear: w.encodeClassicPayload(p.linear)
  of ieGaussianNB: w.encodeClassicPayload(p.gaussian)
  of ieMultinomialNB: w.encodeClassicPayload(p.multinomial)
  of ieMiniBatchKMeans: w.encodeClassicPayload(p.clusters)

proc decodeClassicPayload*(r:var ClassicReader;_:typedesc[IncrementalPipeline]):IncrementalPipeline =
  result.width=r.getInt()
  let prep=r.getU32(); let kind=r.getU32()
  codecCheck(prep<=uint32(ord(high(IncrementalPreprocessing))) and
    kind<=uint32(ord(high(IncrementalEstimatorKind))),"invalid incremental pipeline tag")
  result.preprocessing=IncrementalPreprocessing(prep)
  result.kind=IncrementalEstimatorKind(kind)
  result.frozen=r.getBool(); result.seen=r.getBool()
  case result.preprocessing
  of ipIdentity: discard
  of ipMaxAbs: result.maxima=r.getSeq64()
  of ipStandardize: result.standardizer=r.decodeClassicPayload(WeightedIncrementalStandardizer)
  case result.kind
  of ieOnlineLinear: result.linear=r.decodeClassicPayload(WeightedOnlineLinear)
  of ieGaussianNB: result.gaussian=r.decodeClassicPayload(WeightedIncrementalGaussianNB)
  of ieMultinomialNB: result.multinomial=r.decodeClassicPayload(WeightedIncrementalMultinomialNB)
  of ieMiniBatchKMeans: result.clusters=r.decodeClassicPayload(WeightedMiniBatchKMeans)
  result.checkPipeline()
