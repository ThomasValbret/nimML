## CSR-native fit/predict, preprocessing and validation. Dense pipelines are
## deliberately separate: unsupported transforms are not silently densified.
import std/[math]
import ../core/[alloc,tensor]
import ../ops/sparse
import ../data/[rng,validation,sample_weights,class_labels]
import ./[sparse_transform,persist_codec,regularized_regression,regularized_logistic,
          multinomial_nb,incremental_statistics,svm,pipeline]

type
  SparseStepKind* = enum sspStandardize,sspMaxAbs,sspNormalize,sspVariance,
    sspElasticNetSelector,sspLogisticSelector
  SparseStepSpec* = object
    kind:SparseStepKind
    norm:CsrRowNorm
    threshold,alpha,ratio,tolerance:float64
    maxFeatures,iterations:int
  SparseEstimatorKind = enum sekCustom,sekElasticNet,sekLogistic,sekMultinomialNB,sekIncrementalMultinomialNB,sekLinearSVM,sekWeightedIncrementalMultinomialNB
  SparsePredictFn* = proc(x:CsrMatrix):Tensor {.closure.}
  SparseEstimatorFactory* = proc(x:CsrMatrix;y,sampleWeight:Tensor;rng:Rng):SparsePredictFn {.closure.}
  SparseEstimatorSpec* = object
    kind:SparseEstimatorKind
    probabilities,intercept:bool
    classOrder:seq[int]
    alpha,ratio,tolerance,biasScale:float64
    iterations:int
    custom:SparseEstimatorFactory
  SparsePipelineSpec* = object
    steps:seq[SparseStepSpec]
    estimator:SparseEstimatorSpec
  SparseFittedStep = object
    case kind:SparseStepKind
    of sspStandardize,sspMaxAbs: scale:SparseColumnScale
    of sspNormalize: norm:CsrRowNorm
    of sspVariance,sspElasticNetSelector,sspLogisticSelector: selection:SparseFeatureSelection
  FittedSparsePipeline* = ref object
    inputWidth,transformedWidth:int
    steps:seq[SparseFittedStep]
    probabilities:bool
    case kind:SparseEstimatorKind
    of sekCustom: predictor:SparsePredictFn
    of sekElasticNet: regression:RegularizedRegression
    of sekLogistic: logistic:RegularizedLogistic
    of sekMultinomialNB: multinomial:MultinomialNB
    of sekIncrementalMultinomialNB: incremental:IncrementalMultinomialNB
    of sekWeightedIncrementalMultinomialNB: weightedIncremental:WeightedIncrementalMultinomialNB
    of sekLinearSVM: svm:LinearSVM

proc require(ok:bool;msg:string) =
  if not ok: raise newException(ValueError,msg)
proc sparseStandardizeStep*(minScale=1e-7):SparseStepSpec =
  require(finiteNumber(minScale) and minScale>0,"invalid sparse minimum scale")
  SparseStepSpec(kind:sspStandardize,threshold:minScale)
proc sparseMaxAbsStep*():SparseStepSpec = SparseStepSpec(kind:sspMaxAbs)
proc sparseNormalizeStep*(norm=crnL2):SparseStepSpec = SparseStepSpec(kind:sspNormalize,norm:norm)
proc sparseVarianceStep*(threshold=0.0;maxFeatures=0):SparseStepSpec =
  SparseStepSpec(kind:sspVariance,threshold:threshold,maxFeatures:maxFeatures)
proc sparseElasticNetSelectorStep*(alpha=0.1;l1Ratio=0.5;minAbsCoefficient=0.0;maxFeatures=0;
    maxSweeps=1000;tolerance=1e-7):SparseStepSpec =
  SparseStepSpec(kind:sspElasticNetSelector,alpha:alpha,ratio:l1Ratio,threshold:minAbsCoefficient,
    maxFeatures:maxFeatures,iterations:maxSweeps,tolerance:tolerance)
proc sparseLassoSelectorStep*(alpha=0.1;minAbsCoefficient=0.0;maxFeatures=0;
    maxSweeps=1000;tolerance=1e-7):SparseStepSpec =
  sparseElasticNetSelectorStep(alpha,1.0,minAbsCoefficient,maxFeatures,maxSweeps,tolerance)
proc sparseLogisticSelectorStep*(alpha=0.1;l1Ratio=0.5;minAbsCoefficient=0.0;maxFeatures=0;
    maxIterations=2000;tolerance=1e-7):SparseStepSpec =
  SparseStepSpec(kind:sspLogisticSelector,alpha:alpha,ratio:l1Ratio,threshold:minAbsCoefficient,
    maxFeatures:maxFeatures,iterations:maxIterations,tolerance:tolerance)

proc sparseElasticNetEstimator*(alpha=0.1;l1Ratio=0.5;fitIntercept=true;maxSweeps=1000;
    tolerance=1e-7):SparseEstimatorSpec =
  SparseEstimatorSpec(kind:sekElasticNet,alpha:alpha,ratio:l1Ratio,intercept:fitIntercept,
    iterations:maxSweeps,tolerance:tolerance)
proc sparseLassoEstimator*(alpha=0.1;fitIntercept=true;maxSweeps=1000;tolerance=1e-7):SparseEstimatorSpec =
  sparseElasticNetEstimator(alpha,1.0,fitIntercept,maxSweeps,tolerance)
proc checkedOrder(ids:seq[int];probabilities:bool) =
  if probabilities: require(ids.len>0,"sparse probability output needs explicit sorted class IDs")
  if ids.len>0: checkIds(ids)
proc sparseRegularizedLogisticEstimator*(alpha=0.1;l1Ratio=0.5;fitIntercept=true;probabilities=false;
    maxIterations=2000;tolerance=1e-7;classOrder:seq[int]= @[]):SparseEstimatorSpec =
  checkedOrder(classOrder,probabilities)
  SparseEstimatorSpec(kind:sekLogistic,alpha:alpha,ratio:l1Ratio,intercept:fitIntercept,
    probabilities:probabilities,iterations:maxIterations,tolerance:tolerance,classOrder:classOrder)
proc sparseMultinomialNBEstimator*(alpha=1.0;probabilities=false;classOrder:seq[int]= @[]):SparseEstimatorSpec =
  checkedOrder(classOrder,probabilities)
  SparseEstimatorSpec(kind:sekMultinomialNB,alpha:alpha,probabilities:probabilities,classOrder:classOrder)
proc sparseIncrementalMultinomialNBEstimator*(alpha=1.0;probabilities=false;
    classOrder:seq[int]= @[]):SparseEstimatorSpec =
  checkedOrder(classOrder,probabilities)
  SparseEstimatorSpec(kind:sekIncrementalMultinomialNB,alpha:alpha,probabilities:probabilities,classOrder:classOrder)
proc sparseLinearSVMEstimator*(cost=1.0;maxEpochs=1000;tol=1e-4;biasScale=1.0):SparseEstimatorSpec =
  SparseEstimatorSpec(kind:sekLinearSVM,alpha:cost,iterations:maxEpochs,tolerance:tol,biasScale:biasScale)
proc sparseCustomEstimator*(factory:SparseEstimatorFactory):SparseEstimatorSpec =
  require(factory!=nil,"missing sparse estimator")
  SparseEstimatorSpec(kind:sekCustom,custom:factory)

proc sparsePipeline*(steps:openArray[SparseStepSpec];estimator:SparseEstimatorSpec):SparsePipelineSpec =
  if estimator.kind==sekCustom: require(estimator.custom!=nil,"missing sparse estimator")
  SparsePipelineSpec(steps: @steps,estimator:estimator)

proc checkSparseXY*(x:CsrMatrix;y:Tensor) =
  require(x!=nil and x.rows>0 and x.cols>0 and y!=nil and
    y.shape.len in [1,2] and y.shape[0]==x.rows and
    (y.shape.len==1 or y.shape[1]==1),"sparse pipeline requires CSR [N,D] and scalar targets")
proc sparseGatherTensor*(x:Tensor;indices:openArray[int]):Tensor =
  ## Used only for row-aligned scalar data or dense prediction outputs.
  require(x!=nil and x.shape.len in [1,2],"invalid sparse-aligned tensor")
  let t=x.contiguous
  let d=if x.shape.len==1: 1 else: x.shape[1]
  for r in indices: require(r>=0 and r<x.shape[0],"invalid row index")
  result=empty([indices.len,d])
  if d>0:
    for i,r in indices:
      copyMem(offsetPtr(result.basePtr,i*d),offsetPtr(t.basePtr,r*d),d*sizeof(Scalar))
proc own(x:Tensor):Tensor =
  if x==nil: return nil
  result=empty(x.shape)
  result.copyInto(x)

proc apply(s:SparseFittedStep;x:CsrMatrix):CsrMatrix =
  case s.kind
  of sspStandardize,sspMaxAbs: applySparseScale(s.scale,x)
  of sspNormalize: normalizeCsrRows(x,s.norm)
  of sspVariance,sspElasticNetSelector,sspLogisticSelector: applySparseSelection(s.selection,x)

proc fitSparsePipeline*(spec:SparsePipelineSpec;x:CsrMatrix;y:Tensor;sampleWeight:Tensor=nil;
    rng:Rng=nil):FittedSparsePipeline =
  ## CSR immutable input; copy target and weights for callback isolation.
  checkSparseXY(x,y)
  if sampleWeight!=nil:
    discard checkedSampleWeights(sampleWeight,x.rows)
    require(spec.estimator.kind in {sekElasticNet,sekLogistic,sekMultinomialNB,sekIncrementalMultinomialNB,sekLinearSVM,sekCustom},"estimator does not support sample weights")
  let target=own(y).reshape([x.rows,1])
  let weights=if sampleWeight==nil: nil else: own(sampleWeight).reshape([x.rows,1])
  var a=x
  var steps:seq[SparseFittedStep]
  for s in spec.steps:
    let step=case s.kind
      of sspStandardize: SparseFittedStep(kind:sspStandardize,scale:fitSparseStandardize(a,weights,s.threshold))
      of sspMaxAbs: SparseFittedStep(kind:sspMaxAbs,scale:fitSparseMaxAbs(a,weights))
      of sspNormalize: SparseFittedStep(kind:sspNormalize,norm:s.norm)
      of sspVariance: SparseFittedStep(kind:sspVariance,selection:fitSparseVarianceSelector(a,weights,s.threshold,s.maxFeatures))
      of sspElasticNetSelector: SparseFittedStep(kind:sspElasticNetSelector,
        selection:fitSparseElasticNetSelector(a,target,weights,s.alpha,s.ratio,s.threshold,s.maxFeatures,s.iterations,s.tolerance))
      of sspLogisticSelector: SparseFittedStep(kind:sspLogisticSelector,
        selection:fitSparseLogisticSelector(a,target,weights,s.alpha,s.ratio,s.threshold,s.maxFeatures,s.iterations,s.tolerance))
    a=step.apply(a)
    steps.add(step)
  let e=spec.estimator
  let random=if rng==nil: newRng(0) else: rng
  case e.kind
  of sekElasticNet:
    let m=fitElasticNet(a,target,e.alpha,e.ratio,e.intercept,e.iterations,e.tolerance,sampleWeight=weights)
    require(m.regularizedConverged,"sparse pipeline Elastic Net did not converge")
    result=FittedSparsePipeline(kind:sekElasticNet,regression:m)
  of sekLogistic:
    let m=fitRegularizedLogistic(a,target,e.alpha,e.ratio,e.intercept,e.iterations,e.tolerance,sampleWeight=weights)
    require(m.regularizedLogisticConverged,"sparse pipeline logistic did not converge")
    require(e.classOrder.len==0 or m.regularizedLogisticClasses==e.classOrder,"sparse classifier class order mismatch")
    result=FittedSparsePipeline(kind:sekLogistic,logistic:m)
  of sekMultinomialNB:
    let m=if weights==nil: fitMultinomialNB(a,target,e.alpha)
          else: fitMultinomialNB(a,target,weights,e.alpha)
    require(e.classOrder.len==0 or m.classes==e.classOrder,"sparse NB class order mismatch")
    result=FittedSparsePipeline(kind:sekMultinomialNB,multinomial:m)
  of sekIncrementalMultinomialNB:
    if weights==nil:
      let m=fitIncrementalMultinomialNB(a,target,e.alpha,classes=e.classOrder)
      require(e.classOrder.len==0 or m.incrementalClasses==e.classOrder,"sparse incremental NB class order mismatch")
      result=FittedSparsePipeline(kind:sekIncrementalMultinomialNB,incremental:m)
    else:
      let m=fitWeightedIncrementalMultinomialNB(a,target,weights,e.alpha,classes=e.classOrder)
      require(e.classOrder.len==0 or m.incrementalClasses==e.classOrder,"weighted sparse incremental NB class order mismatch")
      result=FittedSparsePipeline(kind:sekWeightedIncrementalMultinomialNB,weightedIncremental:m)
  of sekWeightedIncrementalMultinomialNB: raise newException(ValueError,"invalid fitted-only sparse kind")
  of sekLinearSVM:
    let m=if weights==nil: fitLinearSVM(a,target,e.alpha,e.iterations,e.tolerance,e.biasScale,random)
          else: fitLinearSVM(a,target,weights,e.alpha,e.iterations,e.tolerance,e.biasScale,random)
    if weights!=nil:
      for d in m.svmDiagnostics: require(d.converged,"weighted sparse SVM did not converge")
    result=FittedSparsePipeline(kind:sekLinearSVM,svm:m)
  of sekCustom:
    require(e.custom!=nil,"missing sparse estimator")
    let p=e.custom(a,target,weights,random)
    require(p!=nil,"sparse estimator returned no predictor")
    result=FittedSparsePipeline(kind:sekCustom,predictor:p)
  result.steps=move(steps)
  result.inputWidth=x.cols; result.transformedWidth=a.cols; result.probabilities=e.probabilities

proc pipelineInputWidth*(p:FittedSparsePipeline):int =
  require(p!=nil and p.inputWidth>0,"unfitted sparse pipeline")
  p.inputWidth
proc pipelineFeatureWidth*(p:FittedSparsePipeline):int =
  discard p.pipelineInputWidth
  p.transformedWidth

proc transformSparseFeatures*(p:FittedSparsePipeline;x:CsrMatrix):CsrMatrix =
  require(p!=nil and x!=nil and p.inputWidth>0 and x.cols==p.inputWidth,"sparse pipeline input width mismatch")
  result=x
  for s in p.steps: result=s.apply(result)
  require(result.cols==p.transformedWidth,"sparse transformed width mismatch")
proc predict*(p:FittedSparsePipeline;x:CsrMatrix):Tensor =
  let a=p.transformSparseFeatures(x)
  result=case p.kind
    of sekElasticNet: regularizedPredict(p.regression,a)
    of sekLogistic:
      if p.probabilities: predictRegularizedLogisticProba(p.logistic,a) else: predictRegularizedLogistic(p.logistic,a)
    of sekMultinomialNB:
      if p.probabilities: predictMultinomialProba(p.multinomial,a) else: predictMultinomialNB(p.multinomial,a)
    of sekIncrementalMultinomialNB:
      if p.probabilities: predictIncrementalMultinomialProba(p.incremental,a) else: predictIncrementalMultinomialNB(p.incremental,a)
    of sekWeightedIncrementalMultinomialNB:
      if p.probabilities: predictIncrementalMultinomialProba(p.weightedIncremental,a) else: predictIncrementalMultinomialNB(p.weightedIncremental,a)
    of sekLinearSVM: predictLinearSVM(p.svm,a)
    of sekCustom: p.predictor(a)
  require(result!=nil and result.shape.len in [1,2] and result.shape[0]==a.rows and
    (result.shape.len==1 or result.shape[1]>0),"sparse predictor returned incompatible shape")
proc isPersistable*(p:FittedSparsePipeline):bool = p!=nil and p.kind!=sekCustom

proc estimatorWidth(p:FittedSparsePipeline):int =
  case p.kind
  of sekElasticNet: p.regression.regularizedWidth
  of sekLogistic: p.logistic.regularizedLogisticWidth
  of sekMultinomialNB: classicWidth(p.multinomial)
  of sekIncrementalMultinomialNB: p.incremental.incrementalWidth
  of sekWeightedIncrementalMultinomialNB:
    codecCheck(p.weightedIncremental.incrementalMass>0,"unfitted weighted sparse NB")
    p.weightedIncremental.incrementalWidth
  of sekLinearSVM: classicWidth(p.svm)
  of sekCustom: raise newException(ClassicFormatError,"custom sparse estimator is not persistable")

proc classicWidth*(p:FittedSparsePipeline):int =
  codecCheck(p.isPersistable and p.inputWidth>0 and p.transformedWidth>0,"invalid sparse pipeline")
  codecCheck(not p.probabilities or p.kind in {sekLogistic,sekMultinomialNB,sekIncrementalMultinomialNB,sekWeightedIncrementalMultinomialNB},"invalid sparse probability mode")
  var width=p.inputWidth
  for s in p.steps:
    case s.kind
    of sspStandardize,sspMaxAbs:
      codecCheck(classicWidth(s.scale)==width,"sparse scale width mismatch")
    of sspNormalize: discard
    of sspVariance,sspElasticNetSelector,sspLogisticSelector:
      codecCheck(classicWidth(s.selection)==width,"sparse selection width mismatch")
      width=s.selection.selectedSparseFeatures.len
  codecCheck(width==p.transformedWidth and width==p.estimatorWidth,"sparse estimator width mismatch")
  p.inputWidth

proc encodeClassicPayload*(w:var ClassicWriter;p:FittedSparsePipeline) =
  w.putInt(classicWidth(p)); w.putInt(p.transformedWidth); w.putCount(p.steps.len)
  for s in p.steps:
    # Step subtype IDs are internal to the new wire tag; no legacy changes.
    w.putU32(uint32(ord(s.kind)))
    case s.kind
    of sspStandardize,sspMaxAbs: w.encodeClassicPayload(s.scale)
    of sspNormalize: w.putU32(uint32(ord(s.norm)))
    of sspVariance,sspElasticNetSelector,sspLogisticSelector: w.encodeClassicPayload(s.selection)
  w.putBool(p.probabilities)
  case p.kind
  of sekElasticNet: w.writeTag(cmRegularizedRegression); w.encodeClassicPayload(p.regression)
  of sekLogistic: w.writeTag(cmRegularizedLogistic); w.encodeClassicPayload(p.logistic)
  of sekMultinomialNB: w.writeTag(cmMultinomialNB); w.encodeClassicPayload(p.multinomial)
  of sekIncrementalMultinomialNB: w.writeTag(cmIncrementalMultinomialNB); w.encodeClassicPayload(p.incremental)
  of sekWeightedIncrementalMultinomialNB: w.writeTag(cmWeightedIncrementalMultinomialNB); w.encodeClassicPayload(p.weightedIncremental)
  of sekLinearSVM: w.writeTag(cmLinearSVM); w.encodeClassicPayload(p.svm)
  of sekCustom: raise newException(ClassicFormatError,"custom sparse estimator is not persistable")
proc decodeClassicPayload*(r:var ClassicReader;_:typedesc[FittedSparsePipeline]):FittedSparsePipeline =
  let input=r.getInt(); let width=r.getInt(); let n=r.getCount(4)
  var steps:seq[SparseFittedStep]
  for i in 0..<n:
    let tag=r.getU32()
    codecCheck(tag<=uint32(ord(high(SparseStepKind))),"invalid sparse pipeline step")
    let kind=SparseStepKind(tag)
    case kind
    of sspStandardize: steps.add(SparseFittedStep(kind:sspStandardize,scale:r.decodeClassicPayload(SparseColumnScale)))
    of sspMaxAbs: steps.add(SparseFittedStep(kind:sspMaxAbs,scale:r.decodeClassicPayload(SparseColumnScale)))
    of sspNormalize:
      let norm=r.getU32(); codecCheck(norm<=uint32(ord(high(CsrRowNorm))),"invalid sparse norm")
      steps.add(SparseFittedStep(kind:sspNormalize,norm:CsrRowNorm(norm)))
    of sspVariance: steps.add(SparseFittedStep(kind:sspVariance,selection:r.decodeClassicPayload(SparseFeatureSelection)))
    of sspElasticNetSelector: steps.add(SparseFittedStep(kind:sspElasticNetSelector,selection:r.decodeClassicPayload(SparseFeatureSelection)))
    of sspLogisticSelector: steps.add(SparseFittedStep(kind:sspLogisticSelector,selection:r.decodeClassicPayload(SparseFeatureSelection)))
  let mode=r.getBool()
  result=case r.readTag()
    of cmRegularizedRegression: FittedSparsePipeline(kind:sekElasticNet,regression:r.decodeClassicPayload(RegularizedRegression))
    of cmRegularizedLogistic: FittedSparsePipeline(kind:sekLogistic,logistic:r.decodeClassicPayload(RegularizedLogistic))
    of cmMultinomialNB: FittedSparsePipeline(kind:sekMultinomialNB,multinomial:r.decodeClassicPayload(MultinomialNB))
    of cmIncrementalMultinomialNB: FittedSparsePipeline(kind:sekIncrementalMultinomialNB,incremental:r.decodeClassicPayload(IncrementalMultinomialNB))
    of cmWeightedIncrementalMultinomialNB: FittedSparsePipeline(kind:sekWeightedIncrementalMultinomialNB,weightedIncremental:r.decodeClassicPayload(WeightedIncrementalMultinomialNB))
    of cmLinearSVM: FittedSparsePipeline(kind:sekLinearSVM,svm:r.decodeClassicPayload(LinearSVM))
    else: raise newException(ClassicFormatError,"invalid sparse pipeline estimator tag")
  result.inputWidth=input; result.transformedWidth=width; result.steps=move(steps); result.probabilities=mode
  discard classicWidth(result)

proc sparseKFoldIndices*(n,k:int;rng:Rng=nil):seq[FoldIndices] =
  require(k>=2 and k<=n,"invalid sparse fold count")
  var order=newSeq[int](n)
  for i in 0..<n: order[i]=i
  if rng!=nil: rng.shuffle(order)
  var start=0
  for f in 0..<k:
    let size=n div k+ord(f<n mod k)
    var fold:FoldIndices
    for i,r in order:
      if i>=start and i<start+size: fold.test.add(r)
      else: fold.train.add(r)
    result.add(move(fold))
    start+=size

proc validateSparseSplits*(x:CsrMatrix;y,sampleWeight:Tensor;folds:openArray[FoldIndices]) =
  checkSparseXY(x,y)
  if sampleWeight==nil: validatePipelineSplits(folds,x.rows)
  else: validateWeightedSplits(folds,sampleWeight,x.rows)
proc foldSeed(r:Rng):uint64 = uint64(r.nextU32()) or (uint64(r.nextU32()) shl 32)

proc evaluateSparsePipelineSplits*(spec:SparsePipelineSpec;x:CsrMatrix;y:Tensor;
    folds:openArray[FoldIndices];score:WeightedScoreFn;sampleWeight:Tensor=nil;seed=0'u64):WeightedCrossValidationResult =
  ## A nil sampleWeight requests ordinary fits and unit-mass held-out scores.
  ## Every fit touches only training CSR rows.
  require(score!=nil,"missing sparse score callback")
  validateSparseSplits(x,y,sampleWeight,folds)
  let random=newRng(seed)
  for f in folds:
    let wt=if sampleWeight==nil: nil else: sparseGatherTensor(sampleWeight,f.train)
    let model=fitSparsePipeline(spec,gatherCsrRows(x,f.train),sparseGatherTensor(y,f.train),wt,newRng(foldSeed(random)))
    let wtest=if sampleWeight==nil: ones([f.test.len,1]) else: sparseGatherTensor(sampleWeight,f.test)
    let total=checkedSampleWeights(wtest,f.test.len).total
    let value=score(model.predict(gatherCsrRows(x,f.test)),sparseGatherTensor(y,f.test),wtest)
    require(finiteNumber(value),"nonfinite sparse score")
    result.foldScores.add(value); result.foldWeights.add(total); result.foldSizes.add(f.test.len)
  result.summarizeWeightedFolds()
proc evaluateSparsePipelineSplits*(spec:SparsePipelineSpec;x:CsrMatrix;y:Tensor;
    folds:openArray[FoldIndices];score:ScoreFn;seed=0'u64):WeightedCrossValidationResult =
  require(score!=nil,"missing sparse score callback")
  let weighted:WeightedScoreFn=proc(p,y,w:Tensor):float64=score(p,y)
  evaluateSparsePipelineSplits(spec,x,y,folds,weighted,seed=seed)

proc crossValidateSparsePipeline*(spec:SparsePipelineSpec;x:CsrMatrix;y:Tensor;k:int;
    score:WeightedScoreFn;sampleWeight:Tensor=nil;mode=cvKFold;groups:Tensor=nil;seed=0'u64;
    shuffle=true):WeightedCrossValidationResult =
  checkSparseXY(x,y)
  let rng=if shuffle: newRng(seed) else: nil
  let fs=case mode
    of cvKFold: sparseKFoldIndices(x.rows,k,rng)
    of cvStratified: stratifiedFoldIndices(y,k,rng)
    of cvGrouped:
      require(groups!=nil and groups.numel==x.rows,"missing group IDs")
      groupedFoldIndices(groups,k,rng)
  evaluateSparsePipelineSplits(spec,x,y,fs,score,sampleWeight,seed xor 0xd1b54a32d192ed03'u64)
proc crossValidateSparseTimeSeriesPipeline*(spec:SparsePipelineSpec;x:CsrMatrix;y:Tensor;nSplits:int;
    score:WeightedScoreFn;sampleWeight:Tensor=nil;testSize=0;gap=0;maxTrainSize=0;minTrainSize=1;
    seed=0'u64):WeightedCrossValidationResult =
  checkSparseXY(x,y)
  evaluateSparsePipelineSplits(spec,x,y,timeSeriesFoldIndices(x.rows,nSplits,testSize,gap,maxTrainSize,minTrainSize),
    score,sampleWeight,seed)

proc sparseOutOfFoldPredict*(spec:SparsePipelineSpec;x:CsrMatrix;y:Tensor;
    folds:openArray[FoldIndices];sampleWeight:Tensor=nil;seed=0'u64):WeightedOutOfFoldPredictions =
  validateSparseSplits(x,y,sampleWeight,folds)
  var owners=newSeq[int](x.rows); var positions=newSeq[int](x.rows)
  for k,f in folds:
    for row in f.test: owners[row]=k+1
  for row,owner in owners:
    if owner>0:
      positions[row]=result.rows.len; result.rows.add(row); result.foldIds.add(owner-1)
  result.truth=sparseGatherTensor(y,result.rows)
  result.sampleWeight=if sampleWeight==nil: ones([result.rows.len,1]) else: sparseGatherTensor(sampleWeight,result.rows)
  let random=newRng(seed)
  var width=0
  for f in folds:
    let wt=if sampleWeight==nil: nil else: sparseGatherTensor(sampleWeight,f.train)
    let model=fitSparsePipeline(spec,gatherCsrRows(x,f.train),sparseGatherTensor(y,f.train),wt,newRng(foldSeed(random)))
    let pred=model.predict(gatherCsrRows(x,f.test)).contiguous
    let d=if pred.shape.len==1: 1 else: pred.shape[1]
    require(d>0 and (width==0 or width==d),"inconsistent sparse fold prediction width")
    if width==0:
      width=d; result.predictions=empty([result.rows.len,d])
    for i,row in f.test:
      copyMem(offsetPtr(result.predictions.basePtr,positions[row]*d),offsetPtr(pred.basePtr,i*d),d*sizeof(Scalar))
