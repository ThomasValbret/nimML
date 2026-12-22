## Fit/predict contracts for traditional estimators and train-only transforms.
## Each fit returns a distinct fitted object; specs hold configuration only.
import std/math
import ../core/[alloc,tensor]
import ../data/[dataset,transform,rng,validation,class_labels,sample_weights]
import ./[linear,pca,knn,weighted_neighbors,tree,naivebayes,multinomial_nb,svm,boosting,persist_codec,public_model_codecs,feature_selection,projections,nystrom,online_learning,regularized_regression,incremental_statistics,regularized_logistic]

type
  PredictFn* = proc(x:Tensor):Tensor {.closure.}
  EstimatorFactory* = proc(x,y:Tensor; rng:Rng):PredictFn {.closure.}
  ScoreFn* = proc(pred,truth:Tensor):float64 {.closure.}
  WeightedEstimatorFactory* = proc(x,y,sampleWeight:Tensor;rng:Rng):PredictFn {.closure.}
  WeightedScoreFn* = proc(pred,truth,sampleWeight:Tensor):float64 {.closure.}
  BuiltinEncoder = proc(w:var ClassicWriter) {.closure.}
  FittedBuiltin = object
    kind:ClassicModelTag
    width:int
    mode:bool # logistic probability vs label; KNN class vs regression
    predictor:PredictFn
    encoder:BuiltinEncoder
  PersistentEstimatorFactory* = proc(x,y:Tensor;rng:Rng):FittedBuiltin {.closure.}
  PersistentWeightedEstimatorFactory* = proc(x,y,sampleWeight:Tensor;rng:Rng):FittedBuiltin {.closure.}
  PreprocessKind* = enum ppStandardize,ppMinMax,ppPCA,ppFeatureSelect,ppKernelPCA,ppRandomProjection,ppRandomFourierFeatures,ppNystrom,ppIncrementalStandardize
  PreprocessSpec* = object
    kind*:PreprocessKind
    components*:int
    pcaSolver*:PcaSolver
    pcaBatchSize*:int # zero selects the existing batch PCA
    landmarkCount*:int
    standardizerBatchSize*:int
    standardizerMinScale*:float64
    selectionKind*:FeatureSelectionKind
    varianceThreshold*:float64
    miBins*:int
    miBinning*:MutualInformationBinning
    miRedundancyWeight*:float64
    selectionAlpha*,selectionL1Ratio*,selectionTolerance*,selectionMinAbs*:float64
    selectionMaxSweeps*:int
    kernelKind*:KernelPcaKind
    projectionKind*:RandomProjectionKind
    projectionGamma*:float64
    projectionSeed*:uint64
  PipelineSpec* = object
    steps*:seq[PreprocessSpec]
    estimator*:EstimatorFactory
    persistent:PersistentEstimatorFactory
    weighted:WeightedEstimatorFactory
    weightedPersistent:PersistentWeightedEstimatorFactory
  FittedStep = object
    case kind:PreprocessKind
    of ppStandardize: standard:StandardizeParams
    of ppMinMax: minmax:MinMaxParams
    of ppPCA: pca:PCA
    of ppFeatureSelect: selector:FeatureSelector
    of ppKernelPCA: kernelPca:KernelPCA
    of ppRandomProjection: projection:RandomProjection
    of ppRandomFourierFeatures: fourier:RandomFourierFeatures
    of ppNystrom: nystrom:Nystrom
    of ppIncrementalStandardize:
      onlineStandardizer:IncrementalStandardizer
      weightedOnlineStandardizer:WeightedIncrementalStandardizer
  FittedPipeline* = ref object
    inputWidth:int
    transformedWidth:int
    steps:seq[FittedStep]
    predictor:PredictFn
    builtin:FittedBuiltin
  CrossValidationMode* = enum cvKFold,cvStratified,cvGrouped
  CrossValidationResult* = object
    foldScores*:seq[float64]
    foldSizes*:seq[int]
    mean*,stddev*:float64
  WeightedCrossValidationResult* = object
    foldScores*,foldWeights*:seq[float64]
    foldSizes*:seq[int]
    mean*,stddev*,massWeightedMean*:float64

proc standardizeStep*():PreprocessSpec = PreprocessSpec(kind:ppStandardize)
proc incrementalStandardizeStep*(batchSize=256;minScale=1e-7):PreprocessSpec =
  if batchSize<=0 or not finiteNumber(minScale) or minScale<=0:
    raise newException(ValueError,"invalid incremental standardize step")
  PreprocessSpec(kind:ppIncrementalStandardize,standardizerBatchSize:batchSize,
    standardizerMinScale:minScale)

proc minMaxStep*():PreprocessSpec = PreprocessSpec(kind:ppMinMax)
proc pcaStep*(components:int;solver=pcaAuto):PreprocessSpec =
  if components<1: raise newException(ValueError,"PCA step needs positive component count")
  PreprocessSpec(kind:ppPCA,components:components,pcaSolver:solver)

proc incrementalPcaStep*(components:int;batchSize=256):PreprocessSpec =
  if components<1 or batchSize<1: raise newException(ValueError,"invalid incremental PCA step")
  PreprocessSpec(kind:ppPCA,components:components,pcaBatchSize:batchSize)

proc varianceSelectorStep*(threshold=0.0):PreprocessSpec =
  PreprocessSpec(kind:ppFeatureSelect,selectionKind:fsVariance,varianceThreshold:threshold)
proc regressionSelectorStep*(k:int):PreprocessSpec =
  if k<1: raise newException(ValueError,"selector k must be positive")
  PreprocessSpec(kind:ppFeatureSelect,selectionKind:fsRegression,components:k)
proc classificationSelectorStep*(k:int):PreprocessSpec =
  if k<1: raise newException(ValueError,"selector k must be positive")
  PreprocessSpec(kind:ppFeatureSelect,selectionKind:fsClassification,components:k)

proc mutualInformationStep*(k:int;target=miClassification;bins=16;binning=miQuantile):PreprocessSpec =
  if k<1: raise newException(ValueError,"selector k must be positive")
  PreprocessSpec(kind:ppFeatureSelect,
    selectionKind:(if target==miClassification: fsMIClassification else: fsMIRegression),
    components:k,miBins:bins,miBinning:binning)
proc mrmrStep*(k:int;target=miClassification;bins=16;binning=miQuantile;redundancyWeight=1.0):PreprocessSpec =
  if k<1: raise newException(ValueError,"selector k must be positive")
  PreprocessSpec(kind:ppFeatureSelect,
    selectionKind:(if target==miClassification: fsMRMRClassification else: fsMRMRRegression),
    components:k,miBins:bins,miBinning:binning,miRedundancyWeight:redundancyWeight)

proc elasticNetSelectorStep*(alpha=0.1;l1Ratio=0.5;maxFeatures=0;
                             minAbsCoefficient=0.0;maxSweeps=1000;tolerance=1e-7):PreprocessSpec =
  PreprocessSpec(kind:ppFeatureSelect,selectionKind:fsElasticNetRegression,
    components:maxFeatures,selectionAlpha:alpha,selectionL1Ratio:l1Ratio,
    selectionTolerance:tolerance,selectionMinAbs:minAbsCoefficient,selectionMaxSweeps:maxSweeps)

proc lassoSelectorStep*(alpha=0.1;maxFeatures=0;minAbsCoefficient=0.0;
                        maxSweeps=1000;tolerance=1e-7):PreprocessSpec =
  elasticNetSelectorStep(alpha,1.0,maxFeatures,minAbsCoefficient,maxSweeps,tolerance)

proc regularizedLogisticSelectorStep*(alpha=0.1;l1Ratio=0.5;maxFeatures=0;
                                      minAbsCoefficient=0.0;maxIterations=2000;tolerance=1e-7):PreprocessSpec =
  PreprocessSpec(kind:ppFeatureSelect,selectionKind:fsElasticNetClassification,
    components:maxFeatures,selectionAlpha:alpha,selectionL1Ratio:l1Ratio,
    selectionTolerance:tolerance,selectionMinAbs:minAbsCoefficient,selectionMaxSweeps:maxIterations)

proc kernelPcaStep*(k:int;kernel=kpRbf;gamma=1.0):PreprocessSpec =
  PreprocessSpec(kind:ppKernelPCA,components:k,kernelKind:kernel,projectionGamma:gamma)
proc randomProjectionStep*(k:int;kind=rpGaussian;seed=0'u64):PreprocessSpec =
  PreprocessSpec(kind:ppRandomProjection,components:k,projectionKind:kind,projectionSeed:seed)
proc randomFourierStep*(k:int;gamma=1.0;seed=0'u64):PreprocessSpec =
  PreprocessSpec(kind:ppRandomFourierFeatures,components:k,projectionGamma:gamma,projectionSeed:seed)

proc nystromStep*(landmarks,k:int;kernel=kpRbf;gamma=1.0;seed=0'u64):PreprocessSpec =
  if landmarks<1 or k<1 or k>landmarks: raise newException(ValueError,"invalid Nyström step")
  PreprocessSpec(kind:ppNystrom,landmarkCount:landmarks,components:k,kernelKind:kernel,projectionGamma:gamma,projectionSeed:seed)

proc pipeline*(steps:openArray[PreprocessSpec]; estimator:EstimatorFactory):PipelineSpec =
  if estimator==nil: raise newException(ValueError,"pipeline requires an estimator factory")
  PipelineSpec(steps: @steps,estimator:estimator)

proc persistentPipeline*(steps:openArray[PreprocessSpec];estimator:PersistentEstimatorFactory):PipelineSpec =
  ## Opt-in alternative to closure-only pipelines. Existing factory and
  ## Predictor contracts are unchanged; only the data of built-ins is saved.
  if estimator==nil: raise newException(ValueError,"pipeline requires a persistent estimator")
  PipelineSpec(steps: @steps,persistent:estimator)

proc weightedPipeline*(steps:openArray[PreprocessSpec];estimator:WeightedEstimatorFactory):PipelineSpec =
  if estimator==nil: raise newException(ValueError,"weighted pipeline requires an estimator")
  PipelineSpec(steps: @steps,weighted:estimator)
proc persistentWeightedPipeline*(steps:openArray[PreprocessSpec];estimator:PersistentWeightedEstimatorFactory):PipelineSpec =
  if estimator==nil: raise newException(ValueError,"weighted pipeline requires a persistent estimator")
  PipelineSpec(steps: @steps,weightedPersistent:estimator)

proc checkXY(x,y:Tensor) =
  if x==nil or y==nil or x.shape.len!=2 or x.shape[0]<=0 or x.shape[1]<=0 or
     y.shape.len notin [1,2] or (y.shape.len==2 and y.shape[1]!=1) or
     y.shape[0]!=x.shape[0]:
    raise newException(ValueError,"pipeline requires X [N,D] and y [N] or [N,1]")

proc owned(x:Tensor):Tensor =
  result=empty(x.shape)
  result.copyInto(x)

proc apply(s:FittedStep;x:Tensor):Tensor =
  case s.kind
  of ppStandardize: applyStandardize(x,s.standard)
  of ppMinMax: applyMinMax(x,s.minmax)
  of ppPCA: pcaTransform(s.pca,x)
  of ppFeatureSelect: selectFeatures(s.selector,x)
  of ppKernelPCA: kernelPcaTransform(s.kernelPca,x)
  of ppRandomProjection: randomProjectionTransform(s.projection,x)
  of ppRandomFourierFeatures: randomFourierTransform(s.fourier,x)
  of ppNystrom: nystromTransform(s.nystrom,x)
  of ppIncrementalStandardize:
    if s.weightedOnlineStandardizer.incrementalWidth>0: incrementalStandardize(s.weightedOnlineStandardizer,x)
    else: incrementalStandardize(s.onlineStandardizer,x)

proc fitOwnedPipeline(spec:PipelineSpec;x,target:Tensor;rng:Rng):FittedPipeline =
  if spec.weighted!=nil or spec.weightedPersistent!=nil or (spec.estimator==nil)==(spec.persistent==nil):
    raise newException(ValueError,"pipeline requires exactly one estimator")
  var features=x
  result=FittedPipeline(inputWidth:x.shape[1])
  for step in spec.steps:
    let fitted=case step.kind
      of ppStandardize: FittedStep(kind:ppStandardize,standard:fitStandardizeMatrix(features))
      of ppIncrementalStandardize: FittedStep(kind:ppIncrementalStandardize,onlineStandardizer:fitIncrementalStandardizer(features,step.standardizerBatchSize,step.standardizerMinScale))
      of ppMinMax: FittedStep(kind:ppMinMax,minmax:fitMinMaxMatrix(features))
      of ppPCA:
        if step.pcaBatchSize<0: raise newException(ValueError,"invalid PCA batch size")
        let m=if step.pcaBatchSize>0: fitIncrementalPCA(features,step.components,step.pcaBatchSize)
              else: fitPCA(features,step.components,step.pcaSolver)
        FittedStep(kind:ppPCA,pca:m)
      of ppFeatureSelect:
        let selector=case step.selectionKind
          of fsVariance: fitVarianceSelector(features,step.varianceThreshold)
          of fsRegression: fitRegressionSelector(features,target,step.components)
          of fsClassification: fitClassificationSelector(features,target,step.components)
          of fsMIClassification,fsMIRegression:
            let task=if step.selectionKind==fsMIClassification: miClassification else: miRegression
            fitMutualInformationSelector(features,target,step.components,task,step.miBins,step.miBinning)
          of fsMRMRClassification,fsMRMRRegression:
            let task=if step.selectionKind==fsMRMRClassification: miClassification else: miRegression
            fitMrmrSelector(features,target,step.components,task,step.miBins,step.miBinning,step.miRedundancyWeight)
          of fsElasticNetRegression:
            fitElasticNetSelector(features,target,step.selectionAlpha,step.selectionL1Ratio,step.components,
              step.selectionMinAbs,step.selectionMaxSweeps,step.selectionTolerance)
          of fsElasticNetClassification:
            fitRegularizedLogisticSelector(features,target,step.selectionAlpha,step.selectionL1Ratio,step.components,
              step.selectionMinAbs,step.selectionMaxSweeps,step.selectionTolerance)
        FittedStep(kind:ppFeatureSelect,selector:selector)
      of ppKernelPCA: FittedStep(kind:ppKernelPCA,kernelPca:fitKernelPCA(features,step.components,step.kernelKind,step.projectionGamma))
      of ppRandomProjection: FittedStep(kind:ppRandomProjection,projection:fitRandomProjection(features,step.components,step.projectionKind,step.projectionSeed))
      of ppRandomFourierFeatures: FittedStep(kind:ppRandomFourierFeatures,fourier:fitRandomFourierFeatures(features,step.components,step.projectionGamma,step.projectionSeed))
      of ppNystrom: FittedStep(kind:ppNystrom,nystrom:fitNystrom(features,step.landmarkCount,step.components,step.kernelKind,step.projectionGamma,step.projectionSeed))
    features=fitted.apply(features)
    result.steps.add(fitted)
  result.transformedWidth=features.shape[1]
  let r=if rng==nil: newRng(0) else: rng
  if spec.persistent!=nil:
    result.builtin=spec.persistent(features,target,r)
    if result.builtin.width!=result.transformedWidth or result.builtin.encoder==nil:
      raise newException(ValueError,"persistent estimator returned incompatible state")
    result.predictor=result.builtin.predictor
  else:
    result.predictor=spec.estimator(features,target,r)
  if result.predictor==nil: raise newException(ValueError,"estimator returned no predictor")

proc fitPipeline*(spec:PipelineSpec;x,y:Tensor; rng:Rng=nil):FittedPipeline =
  ## Own training data (including KNN storage); custom factories must return
  ## fresh model state and must not capture mutable state from other fits.
  checkXY(x,y)
  fitOwnedPipeline(spec,owned(x),owned(y).reshape([x.shape[0],1]),rng)

proc fitOwnedWeightedPipeline(spec:PipelineSpec;x,target,weights:Tensor;rng:Rng):FittedPipeline =
  if spec.estimator!=nil or spec.persistent!=nil or (spec.weighted==nil)==(spec.weightedPersistent==nil):
    raise newException(ValueError,"weighted pipeline requires exactly one weighted estimator")
  discard checkedSampleWeights(weights,x.shape[0])
  # Reject unsupported data-dependent transforms rather than dropping weights.
  for step in spec.steps:
    if step.kind notin {ppStandardize,ppMinMax,ppFeatureSelect,ppRandomProjection,ppRandomFourierFeatures,ppIncrementalStandardize} or
        (step.kind==ppFeatureSelect and step.selectionKind notin {fsElasticNetRegression,fsElasticNetClassification}):
      raise newException(ValueError,"preprocessing step has no weighted fit")
  var features=x
  result=FittedPipeline(inputWidth:x.shape[1])
  for step in spec.steps:
    let fitted=case step.kind
      of ppStandardize: FittedStep(kind:ppStandardize,standard:fitStandardizeMatrix(features,weights))
      of ppIncrementalStandardize:
        FittedStep(kind:ppIncrementalStandardize,weightedOnlineStandardizer:fitWeightedIncrementalStandardizer(features,weights,step.standardizerBatchSize,step.standardizerMinScale))
      of ppMinMax: FittedStep(kind:ppMinMax,minmax:fitMinMaxMatrix(features,weights))
      of ppFeatureSelect:
        let selector=if step.selectionKind==fsElasticNetRegression:
            fitElasticNetSelector(features,target,weights,step.selectionAlpha,step.selectionL1Ratio,step.components,
              step.selectionMinAbs,step.selectionMaxSweeps,step.selectionTolerance)
          else:
            fitRegularizedLogisticSelector(features,target,weights,step.selectionAlpha,step.selectionL1Ratio,step.components,
              step.selectionMinAbs,step.selectionMaxSweeps,step.selectionTolerance)
        FittedStep(kind:ppFeatureSelect,selector:selector)
      of ppRandomProjection: FittedStep(kind:ppRandomProjection,projection:fitRandomProjection(features,step.components,step.projectionKind,step.projectionSeed))
      of ppRandomFourierFeatures: FittedStep(kind:ppRandomFourierFeatures,fourier:fitRandomFourierFeatures(features,step.components,step.projectionGamma,step.projectionSeed))
      else: raise newException(ValueError,"preprocessing step has no weighted fit")
    features=fitted.apply(features)
    result.steps.add(fitted)
  result.transformedWidth=features.shape[1]
  let r=if rng==nil: newRng(0) else: rng
  if spec.weightedPersistent!=nil:
    result.builtin=spec.weightedPersistent(features,target,weights,r)
    if result.builtin.width!=result.transformedWidth or result.builtin.encoder==nil:
      raise newException(ValueError,"weighted persistent estimator returned incompatible state")
    result.predictor=result.builtin.predictor
  else:
    result.predictor=spec.weighted(features,target,weights,r)
  if result.predictor==nil: raise newException(ValueError,"weighted estimator returned no predictor")

proc fitWeightedPipeline*(spec:PipelineSpec;x,y,sampleWeight:Tensor;rng:Rng=nil):FittedPipeline =
  ## Own data and weights; custom factories must return fresh model state.
  checkXY(x,y)
  discard checkedSampleWeights(sampleWeight,x.shape[0])
  fitOwnedWeightedPipeline(spec,owned(x),owned(y).reshape([x.shape[0],1]),
    owned(sampleWeight).reshape([x.shape[0],1]),rng)

proc pipelineInputWidth*(p:FittedPipeline):int =
  if p==nil or p.predictor==nil: raise newException(ValueError,"unfitted pipeline")
  p.inputWidth
proc pipelineFeatureWidth*(p:FittedPipeline):int =
  discard p.pipelineInputWidth
  p.transformedWidth

proc transformFeatures*(p:FittedPipeline;x:Tensor):Tensor =
  if p==nil or p.predictor==nil or x==nil or x.shape.len!=2 or x.shape[1]!=p.inputWidth:
    raise newException(ValueError,"pipeline: incompatible features or unfitted model")
  result=x.contiguous
  for s in p.steps: result=s.apply(result)

proc predict*(p:FittedPipeline;x:Tensor):Tensor =
  ## Predictor must be read-only on its input; custom callbacks are not sandboxed.
  let features=p.transformFeatures(x)
  if features.shape[1]!=p.transformedWidth:
    raise newException(ValueError,"pipeline: inconsistent transformed width")
  result=p.predictor(features)
  if result==nil or result.shape.len notin [1,2] or result.shape[0]!=x.shape[0] or
      (result.shape.len==2 and result.shape[1]<=0):
    raise newException(ValueError,"pipeline predictor returned incompatible shape")

proc linearEstimator*(ridge=0'f32;solver=lrAuto;rcond=1e-10):EstimatorFactory =
  result=proc(x,y:Tensor;rng:Rng):PredictFn =
    let model=fitLinearRegression(x,y,ridge,solver,rcond)
    result=proc(z:Tensor):Tensor=predictLinearRegression(model,z)

proc logisticEstimator*(epochs=400;lr=0.1'f32;l2=0'f32;probabilities=false):EstimatorFactory =
  result=proc(x,y:Tensor;rng:Rng):PredictFn =
    for c in classIds(y):
      if c notin [0,1]: raise newException(ValueError,"logistic expects binary labels")
    let model=fitLogisticRegression(x,y,epochs,lr,l2)
    result=proc(z:Tensor):Tensor =
      if probabilities: predictLogisticProba(model,z)
      else: predictLogistic(model,z)

proc knnEstimator*(k:int;classify=true):EstimatorFactory =
  result=proc(x,y:Tensor;rng:Rng):PredictFn =
    if k<1 or k>x.shape[0]: raise newException(ValueError,"invalid KNN k")
    if classify: discard classIds(y)
    let model=fitKNN(x,y,k)
    result=proc(z:Tensor):Tensor=knnPredict(model,z,classify)

proc treeEstimator*(kind:TreeKind;maxDepth=8;minSamples=2;maxFeatures=0):EstimatorFactory =
  result=proc(x,y:Tensor;rng:Rng):PredictFn =
    if kind==tkClassify: discard classIds(y)
    let model=fitDecisionTree(x,y,kind,maxDepth,minSamples,maxFeatures,rng)
    result=proc(z:Tensor):Tensor=predictTree(model,z)

proc forestEstimator*(kind:TreeKind;nTrees=20;maxDepth=8;minSamples=2):EstimatorFactory =
  result=proc(x,y:Tensor;rng:Rng):PredictFn =
    if nTrees<1: raise newException(ValueError,"empty forest")
    if kind==tkClassify: discard classIds(y)
    let model=fitRandomForest(x,y,kind,nTrees,maxDepth,minSamples,rng)
    result=proc(z:Tensor):Tensor=predictForest(model,z)

proc gaussianNBEstimator*(smoothing=1e-9'f32):EstimatorFactory =
  result=proc(x,y:Tensor;rng:Rng):PredictFn =
    discard classIds(y)
    if classify(smoothing) in {fcNan,fcInf,fcNegInf} or smoothing<=0:
      raise newException(ValueError,"positive finite NB smoothing required")
    let model=fitGaussianNB(x,y,smoothing)
    result=proc(z:Tensor):Tensor=predictGaussianNB(model,z)

proc multinomialNBEstimator*(alpha=1.0):EstimatorFactory =
  result=proc(x,y:Tensor;rng:Rng):PredictFn =
    let model=fitMultinomialNB(x,y,alpha)
    result=proc(z:Tensor):Tensor=predictMultinomialNB(model,z)

proc gather(x:Tensor;rows:openArray[int]):Tensor =
  let xc=x.contiguous
  let d=if x.shape.len==1: 1 else: x.shape[1]
  result=empty([rows.len,d])
  for i,r in rows:
    copyMem(offsetPtr(result.basePtr,i*d),offsetPtr(xc.basePtr,r*d),d*sizeof(Scalar))

proc validateFolds(folds:openArray[FoldIndices];n:int) =
  if folds.len<2 or folds.len>n: raise newException(ValueError,"invalid fold count")
  var owner=newSeq[int](n)
  for i in 0..<n: owner[i]= -1
  for f,s in folds:
    if s.test.len<1 or s.train.len+s.test.len!=n:
      raise newException(ValueError,"invalid fold sizes")
    for i in s.test:
      if i<0 or i>=n or owner[i]>=0:
        raise newException(ValueError,"duplicate or invalid test row")
      owner[i]=f
  for o in owner:
    if o<0: raise newException(ValueError,"test folds must cover every row")
  var seen=newSeq[int](n)
  for f,s in folds:
    for i in s.train:
      if i<0 or i>=n or owner[i]==f or seen[i]==f+1:
        raise newException(ValueError,"training fold overlaps test or repeats rows")
      seen[i]=f+1

proc validatePipelineSplits*(folds:openArray[FoldIndices];n:int) =
  ## Partial held-out coverage is permitted, but each test row appears
  ## exactly once at most. A training fold may reuse earlier test rows.
  if n<2 or folds.len<1 or folds.len>n: raise newException(ValueError,"invalid split count")
  var owner=newSeq[int](n)
  var seen=newSeq[int](n)
  for f,s in folds:
    if s.test.len==0 or s.train.len==0 or s.test.len>n or s.train.len>n-s.test.len:
      raise newException(ValueError,"invalid split sizes")
    for i in s.test:
      if i<0 or i>=n or owner[i]!=0:
        raise newException(ValueError,"duplicate or invalid test row")
      owner[i]=f+1
    for i in s.train:
      if i<0 or i>=n or owner[i]==f+1 or seen[i]==f+1:
        raise newException(ValueError,"training split overlaps test or repeats rows")
      seen[i]=f+1

proc evaluateSplits(spec:PipelineSpec;x,y:Tensor;folds:openArray[FoldIndices];
                    score:ScoreFn;seed:uint64):CrossValidationResult =
  let rng=newRng(seed)
  let xc=x.contiguous; let yc=y.contiguous
  for f in folds:
    let fitSeed=uint64(rng.nextU32()) or (uint64(rng.nextU32()) shl 32)
    let m=fitOwnedPipeline(spec,gather(xc,f.train),gather(yc,f.train),newRng(fitSeed))
    let v=score(m.predict(gather(xc,f.test)),gather(yc,f.test))
    if classify(v) in {fcNan,fcInf,fcNegInf}: raise newException(ValueError,"nonfinite fold score")
    result.foldScores.add(v)
    result.foldSizes.add(f.test.len)
  for v in result.foldScores: result.mean+=v/float64(folds.len)
  for v in result.foldScores: result.stddev+=(v-result.mean)*(v-result.mean)/float64(folds.len)
  result.stddev=sqrt(result.stddev)

proc crossValidatePipeline*(spec:PipelineSpec;x,y:Tensor;folds:openArray[FoldIndices];
                            score:ScoreFn;seed=0'u64):CrossValidationResult =
  ## Legacy full-partition contract, unchanged.
  checkXY(x,y)
  if score==nil: raise newException(ValueError,"missing scoring function")
  validateFolds(folds,x.shape[0])
  evaluateSplits(spec,x,y,folds,score,seed)

proc evaluatePipelineSplits*(spec:PipelineSpec;x,y:Tensor;folds:openArray[FoldIndices];
                              score:ScoreFn;seed=0'u64):CrossValidationResult =
  ## Explicit potentially partial folds, including holdout and time series.
  checkXY(x,y)
  if score==nil: raise newException(ValueError,"missing scoring function")
  validatePipelineSplits(folds,x.shape[0])
  evaluateSplits(spec,x,y,folds,score,seed)

proc crossValidateTimeSeriesPipeline*(spec:PipelineSpec;x,y:Tensor;nSplits:int;score:ScoreFn;
                                      testSize=0;gap=0;maxTrainSize=0;minTrainSize=1;
                                      seed=0'u64):CrossValidationResult =
  checkXY(x,y)
  evaluatePipelineSplits(spec,x,y,timeSeriesFoldIndices(x.shape[0],nSplits,testSize,
    gap,maxTrainSize,minTrainSize),score,seed)

type OutOfFoldPredictions* = object
  rows*,foldIds*:seq[int] # ascending original row order, zero-based
  predictions*,truth*:Tensor # [held,C] and [held,1]

proc outOfFoldPredict*(spec:PipelineSpec;x,y:Tensor;folds:openArray[FoldIndices];
                       seed=0'u64):OutOfFoldPredictions =
  ## Returns only covered rows, never fills untested rows with fake zeros.
  ## Predictors must expose the same output columns in every fold.
  checkXY(x,y)
  let n=x.shape[0]
  validatePipelineSplits(folds,n)
  var owners=newSeq[int](n)
  var positions=newSeq[int](n)
  for f,s in folds:
    for row in s.test: owners[row]=f+1
  for i,f in owners:
    if f>0:
      positions[i]=result.rows.len
      result.rows.add(i)
      result.foldIds.add(f-1)
  let xc=x.contiguous; let yc=y.contiguous
  result.truth=gather(yc,result.rows)
  let rng=newRng(seed)
  var width=0
  for f in folds:
    let fitSeed=uint64(rng.nextU32()) or (uint64(rng.nextU32()) shl 32)
    let m=fitOwnedPipeline(spec,gather(xc,f.train),gather(yc,f.train),newRng(fitSeed))
    let pred=m.predict(gather(xc,f.test)).contiguous
    let d=if pred.shape.len==1: 1 else: pred.shape[1]
    if d<1 or (width>0 and d!=width): raise newException(ValueError,"inconsistent fold output width")
    if width==0:
      width=d
      result.predictions=empty([result.rows.len,d])
    for i,row in f.test:
      copyMem(offsetPtr(result.predictions.basePtr,positions[row]*d),
              offsetPtr(pred.basePtr,i*d),d*sizeof(Scalar))

proc crossValidatePipeline*(spec:PipelineSpec;x,y:Tensor;k:int;score:ScoreFn;
                            mode=cvKFold;groups:Tensor=nil;seed=0'u64;
                            shuffle=true):CrossValidationResult =
  checkXY(x,y)
  let r=if shuffle: newRng(seed) else: nil
  var folds:seq[FoldIndices]
  case mode
  of cvKFold:
    for (train,test) in kFoldSplits(tensorDataset(x,y),k,r):
      folds.add(FoldIndices(train:train.indices,test:test.indices))
  of cvStratified: folds=stratifiedFoldIndices(y,k,r)
  of cvGrouped:
    if groups==nil or groups.numel!=x.shape[0]:
      raise newException(ValueError,"group ID required for every row")
    folds=groupedFoldIndices(groups,k,r)
  crossValidatePipeline(spec,x,y,folds,score,seed xor 0xd1b54a32d192ed03'u64)

proc summarizeWeightedFolds*(r:var WeightedCrossValidationResult) =
  if r.foldScores.len==0 or r.foldScores.len!=r.foldWeights.len or r.foldScores.len!=r.foldSizes.len:
    raise newException(ValueError,"invalid weighted fold summary")
  r.mean=0; r.stddev=0; r.massWeightedMean=0
  var total=0.0
  for i,v in r.foldScores:
    if not finiteNumber(v) or not finiteNumber(r.foldWeights[i]) or r.foldWeights[i]<=0 or r.foldSizes[i]<=0:
      raise newException(ValueError,"invalid weighted fold score or mass")
    total+=r.foldWeights[i]
    r.mean+=v/float64(r.foldScores.len)
  for i,v in r.foldScores:
    r.stddev+=(v-r.mean)*(v-r.mean)/float64(r.foldScores.len)
    r.massWeightedMean+=v*(r.foldWeights[i]/total)
  r.stddev=sqrt(r.stddev)
  if not finiteNumber(total) or not finiteNumber(r.mean) or not finiteNumber(r.stddev) or not finiteNumber(r.massWeightedMean):
    raise newException(ValueError,"nonfinite weighted fold summary")

proc validateWeightedSplits*(folds:openArray[FoldIndices];sampleWeight:Tensor;n:int) =
  validatePipelineSplits(folds,n)
  let w=checkedSampleWeights(sampleWeight,n)
  for f in folds:
    var train=0.0; var test=0.0
    for i in f.train: train+=w.values[i]
    for i in f.test: test+=w.values[i]
    if train<=0 or test<=0: raise newException(ValueError,"weighted fold has zero train or test mass")

proc evaluateWeightedPipelineSplits*(spec:PipelineSpec;x,y,sampleWeight:Tensor;
    folds:openArray[FoldIndices];score:WeightedScoreFn;seed=0'u64):WeightedCrossValidationResult =
  checkXY(x,y)
  if score==nil: raise newException(ValueError,"missing weighted score")
  validateWeightedSplits(folds,sampleWeight,x.shape[0])
  let rng=newRng(seed)
  let xc=x.contiguous; let yc=y.contiguous; let wc=sampleWeight.contiguous
  for f in folds:
    let fitSeed=uint64(rng.nextU32()) or (uint64(rng.nextU32()) shl 32)
    let m=fitOwnedWeightedPipeline(spec,gather(xc,f.train),gather(yc,f.train),gather(wc,f.train),newRng(fitSeed))
    let wt=gather(wc,f.test)
    let total=checkedSampleWeights(wt,f.test.len).total
    let v=score(m.predict(gather(xc,f.test)),gather(yc,f.test),wt)
    if not finiteNumber(v): raise newException(ValueError,"nonfinite weighted fold score")
    result.foldScores.add(v); result.foldSizes.add(f.test.len); result.foldWeights.add(total)
  result.summarizeWeightedFolds()

proc crossValidateWeightedPipeline*(spec:PipelineSpec;x,y,sampleWeight:Tensor;folds:openArray[FoldIndices];
    score:WeightedScoreFn;seed=0'u64):WeightedCrossValidationResult =
  checkXY(x,y)
  validateFolds(folds,x.shape[0])
  evaluateWeightedPipelineSplits(spec,x,y,sampleWeight,folds,score,seed)

proc crossValidateWeightedPipeline*(spec:PipelineSpec;x,y,sampleWeight:Tensor;k:int;score:WeightedScoreFn;
    mode=cvKFold;groups:Tensor=nil;seed=0'u64;shuffle=true):WeightedCrossValidationResult =
  checkXY(x,y)
  let r=if shuffle: newRng(seed) else: nil
  var folds:seq[FoldIndices]
  case mode
  of cvKFold:
    for (train,test) in kFoldSplits(tensorDataset(x,y),k,r):
      folds.add(FoldIndices(train:train.indices,test:test.indices))
  of cvStratified: folds=stratifiedFoldIndices(y,k,r)
  of cvGrouped:
    if groups==nil or groups.numel!=x.shape[0]: raise newException(ValueError,"group ID required for every row")
    folds=groupedFoldIndices(groups,k,r)
  crossValidateWeightedPipeline(spec,x,y,sampleWeight,folds,score,seed xor 0xd1b54a32d192ed03'u64)

proc crossValidateWeightedTimeSeriesPipeline*(spec:PipelineSpec;x,y,sampleWeight:Tensor;nSplits:int;
    score:WeightedScoreFn;testSize=0;gap=0;maxTrainSize=0;minTrainSize=1;seed=0'u64):WeightedCrossValidationResult =
  checkXY(x,y)
  evaluateWeightedPipelineSplits(spec,x,y,sampleWeight,timeSeriesFoldIndices(x.shape[0],nSplits,testSize,gap,maxTrainSize,minTrainSize),score,seed)

type WeightedOutOfFoldPredictions* = object
  rows*,foldIds*:seq[int]
  predictions*,truth*,sampleWeight*:Tensor

proc weightedOutOfFoldPredict*(spec:PipelineSpec;x,y,sampleWeight:Tensor;folds:openArray[FoldIndices];
    seed=0'u64):WeightedOutOfFoldPredictions =
  checkXY(x,y)
  let n=x.shape[0]
  validateWeightedSplits(folds,sampleWeight,n)
  var owners=newSeq[int](n); var positions=newSeq[int](n)
  for f,s in folds:
    for row in s.test: owners[row]=f+1
  for i,f in owners:
    if f>0:
      positions[i]=result.rows.len; result.rows.add(i); result.foldIds.add(f-1)
  let xc=x.contiguous; let yc=y.contiguous; let wc=sampleWeight.contiguous
  result.truth=gather(yc,result.rows)
  result.sampleWeight=gather(wc,result.rows)
  let rng=newRng(seed)
  var width=0
  for f in folds:
    let fitSeed=uint64(rng.nextU32()) or (uint64(rng.nextU32()) shl 32)
    let m=fitOwnedWeightedPipeline(spec,gather(xc,f.train),gather(yc,f.train),gather(wc,f.train),newRng(fitSeed))
    let pred=m.predict(gather(xc,f.test)).contiguous
    let d=if pred.shape.len==1: 1 else: pred.shape[1]
    if d<1 or (width>0 and d!=width): raise newException(ValueError,"inconsistent fold output width")
    if width==0:
      width=d; result.predictions=empty([result.rows.len,d])
    for i,row in f.test:
      copyMem(offsetPtr(result.predictions.basePtr,positions[row]*d),offsetPtr(pred.basePtr,i*d),d*sizeof(Scalar))

proc linearSVMEstimator*(cost=1.0;maxEpochs=1000;tol=1e-4;biasScale=1.0):EstimatorFactory =
  result=proc(x,y:Tensor;rng:Rng):PredictFn =
    let model=fitLinearSVM(x,y,cost,maxEpochs,tol,biasScale,rng)
    result=proc(z:Tensor):Tensor=predictLinearSVM(model,z)

proc kernelSVMEstimator*(cost=1.0;gamma=0.0;maxEpochs=1000;tol=1e-4;
                         biasScale=1.0;maxKernelBytes=128*1024*1024):EstimatorFactory =
  result=proc(x,y:Tensor;rng:Rng):PredictFn =
    let model=fitKernelSVM(x,y,cost,gamma,maxEpochs,tol,biasScale,maxKernelBytes,rng)
    result=proc(z:Tensor):Tensor=predictKernelSVM(model,z)

proc gradientBoostRegressorEstimator*(nEstimators=50;maxDepth=3;minSamples=2;
                                      learningRate=0.1;maxFeatures=0):EstimatorFactory =
  result=proc(x,y:Tensor;rng:Rng):PredictFn =
    let model=fitGradientBoostRegressor(x,y,nEstimators,maxDepth,minSamples,learningRate,maxFeatures,rng)
    result=proc(z:Tensor):Tensor=predictGradientBoostRegressor(model,z)

proc gradientBoostClassifierEstimator*(nEstimators=50;maxDepth=3;minSamples=2;
                                       learningRate=0.1;maxFeatures=0):EstimatorFactory =
  result=proc(x,y:Tensor;rng:Rng):PredictFn =
    let model=fitGradientBoostClassifier(x,y,nEstimators,maxDepth,minSamples,learningRate,maxFeatures,rng)
    result=proc(z:Tensor):Tensor=predictGradientBoostClassifier(model,z)

# --- Serializable built-in factories are deliberately opt-in. The fitted
# object retains typed model state in a local encoder; the wire contains
# only tagged data, and the trusted decoder reconstructs the predictor.
proc builtin[T](m:T;mode=false):FittedBuiltin =
  when T is OnlineLinear or T is WeightedOnlineLinear: result.width=m.onlineWidth
  elif T is RegularizedRegression: result.width=m.regularizedWidth
  elif T is RegularizedLogistic: result.width=m.regularizedLogisticWidth
  elif T is IncrementalGaussianNB or T is IncrementalMultinomialNB or T is WeightedIncrementalGaussianNB or T is WeightedIncrementalMultinomialNB: result.width=m.incrementalWidth
  elif T is WeightedKNN: result.width=m.weightedKNNWidth
  else: result.width=classicWidth(m)
  result.mode=mode
  when T is LinearRegression:
    result.kind=cmLinear
    result.predictor=proc(x:Tensor):Tensor=predictLinearRegression(m,x)
  elif T is LogisticRegression:
    result.kind=cmLogistic
    result.predictor=proc(x:Tensor):Tensor =
      if mode: predictLogisticProba(m,x) else: predictLogistic(m,x)
  elif T is KNN:
    result.kind=cmKNN
    if mode: discard classIds(m.y)
    result.predictor=proc(x:Tensor):Tensor=knnPredict(m,x,mode)
  elif T is WeightedKNN:
    result.kind=cmWeightedKNN
    codecCheck(not mode or m.weightedKNNClassifier,"weighted KNN probabilities require classification")
    result.predictor=proc(x:Tensor):Tensor =
      if mode: predictWeightedKNNProba(m,x) else: predictWeightedKNN(m,x)
  elif T is DecisionTree:
    result.kind=cmTree
    result.predictor=proc(x:Tensor):Tensor=predictTree(m,x)
  elif T is RandomForest:
    result.kind=cmForest
    result.predictor=proc(x:Tensor):Tensor=predictForest(m,x)
  elif T is GaussianNB:
    result.kind=cmGaussianNB
    result.predictor=proc(x:Tensor):Tensor =
      if mode: predictGaussianProba(m,x) else: predictGaussianNB(m,x)
  elif T is MultinomialNB:
    result.kind=cmMultinomialNB
    result.predictor=proc(x:Tensor):Tensor =
      if mode: predictMultinomialProba(m,x) else: predictMultinomialNB(m,x)
  elif T is LinearSVM:
    result.kind=cmLinearSVM
    result.predictor=proc(x:Tensor):Tensor=predictLinearSVM(m,x)
  elif T is KernelSVM:
    result.kind=cmKernelSVM
    result.predictor=proc(x:Tensor):Tensor=predictKernelSVM(m,x)
  elif T is GradientBoostRegressor:
    result.kind=cmBoostRegressor
    result.predictor=proc(x:Tensor):Tensor=predictGradientBoostRegressor(m,x)
  elif T is GradientBoostClassifier:
    result.kind=cmBoostClassifier
    result.predictor=proc(x:Tensor):Tensor=predictGradientBoostClassifier(m,x)
  elif T is OnlineLinear:
    result.kind=cmOnlineLinear
    codecCheck(not mode or m.onlineClassOrder.len>=2,"online probabilities require classification")
    result.predictor=proc(x:Tensor):Tensor =
      if mode: onlineProbabilities(m,x) else: onlinePredict(m,x)
  elif T is WeightedOnlineLinear:
    result.kind=cmWeightedOnlineLinear
    codecCheck(m.onlineMass>0,"unfitted weighted online pipeline")
    codecCheck(not mode or m.onlineClassOrder.len>=2,"weighted online probabilities require classification")
    result.predictor=proc(x:Tensor):Tensor =
      if mode: onlineProbabilities(m,x) else: onlinePredict(m,x)
  elif T is RegularizedRegression:
    result.kind=cmRegularizedRegression
    codecCheck(m.regularizedConverged,"nonconverged regularized pipeline")
    result.predictor=proc(x:Tensor):Tensor=regularizedPredict(m,x)
  elif T is RegularizedLogistic:
    result.kind=cmRegularizedLogistic
    codecCheck(m.regularizedLogisticConverged,"nonconverged regularized logistic pipeline")
    result.predictor=proc(x:Tensor):Tensor =
      if mode: predictRegularizedLogisticProba(m,x) else: predictRegularizedLogistic(m,x)
  elif T is IncrementalGaussianNB:
    result.kind=cmIncrementalGaussianNB
    codecCheck(m.incrementalSampleCount>0,"unfitted incremental Gaussian pipeline")
    result.predictor=proc(x:Tensor):Tensor =
      if mode: predictIncrementalGaussianProba(m,x) else: predictIncrementalGaussianNB(m,x)
  elif T is IncrementalMultinomialNB:
    result.kind=cmIncrementalMultinomialNB
    codecCheck(m.incrementalSampleCount>0,"unfitted incremental multinomial pipeline")
    result.predictor=proc(x:Tensor):Tensor =
      if mode: predictIncrementalMultinomialProba(m,x) else: predictIncrementalMultinomialNB(m,x)
  elif T is WeightedIncrementalGaussianNB:
    result.kind=cmWeightedIncrementalGaussianNB
    codecCheck(m.incrementalMass>0,"unfitted weighted incremental Gaussian pipeline")
    result.predictor=proc(x:Tensor):Tensor =
      if mode: predictIncrementalGaussianProba(m,x) else: predictIncrementalGaussianNB(m,x)
  elif T is WeightedIncrementalMultinomialNB:
    result.kind=cmWeightedIncrementalMultinomialNB
    codecCheck(m.incrementalMass>0,"unfitted weighted incremental multinomial pipeline")
    result.predictor=proc(x:Tensor):Tensor =
      if mode: predictIncrementalMultinomialProba(m,x) else: predictIncrementalMultinomialNB(m,x)
  else:
    {.error:"unsupported persistent pipeline model".}
  result.encoder=proc(w:var ClassicWriter) = w.encodeClassicPayload(m)

proc persistentLinearEstimator*(ridge=0'f32;solver=lrAuto;rcond=1e-10):PersistentEstimatorFactory =
  result=proc(x,y:Tensor;rng:Rng):FittedBuiltin =
    builtin(fitLinearRegression(x,y,ridge,solver,rcond))

proc persistentLogisticEstimator*(epochs=400;lr=0.1'f32;l2=0'f32;probabilities=false):PersistentEstimatorFactory =
  result=proc(x,y:Tensor;rng:Rng):FittedBuiltin =
    for c in classIds(y):
      if c notin [0,1]: raise newException(ValueError,"logistic expects binary labels")
    builtin(fitLogisticRegression(x,y,epochs,lr,l2),probabilities)

proc persistentKNNEstimator*(k:int;classify=true):PersistentEstimatorFactory =
  result=proc(x,y:Tensor;rng:Rng):FittedBuiltin =
    if k<1 or k>x.shape[0]: raise newException(ValueError,"invalid KNN k")
    builtin(fitKNN(x,y,k),classify)

proc persistentTreeEstimator*(kind:TreeKind;maxDepth=8;minSamples=2;maxFeatures=0):PersistentEstimatorFactory =
  result=proc(x,y:Tensor;rng:Rng):FittedBuiltin =
    if kind==tkClassify: discard classIds(y)
    builtin(fitDecisionTree(x,y,kind,maxDepth,minSamples,maxFeatures,rng))

proc persistentForestEstimator*(kind:TreeKind;nTrees=20;maxDepth=8;minSamples=2):PersistentEstimatorFactory =
  result=proc(x,y:Tensor;rng:Rng):FittedBuiltin =
    if nTrees<1: raise newException(ValueError,"empty forest")
    if kind==tkClassify: discard classIds(y)
    builtin(fitRandomForest(x,y,kind,nTrees,maxDepth,minSamples,rng))

proc persistentGaussianNBEstimator*(smoothing=1e-9'f32):PersistentEstimatorFactory =
  result=proc(x,y:Tensor;rng:Rng):FittedBuiltin =
    discard classIds(y)
    if not finiteNumber(smoothing) or smoothing<=0: raise newException(ValueError,"invalid NB smoothing")
    builtin(fitGaussianNB(x,y,smoothing))

proc persistentMultinomialNBEstimator*(alpha=1.0):PersistentEstimatorFactory =
  result=proc(x,y:Tensor;rng:Rng):FittedBuiltin =
    builtin(fitMultinomialNB(x,y,alpha))

proc persistentLinearSVMEstimator*(cost=1.0;maxEpochs=1000;tol=1e-4;biasScale=1.0):PersistentEstimatorFactory =
  result=proc(x,y:Tensor;rng:Rng):FittedBuiltin =
    builtin(fitLinearSVM(x,y,cost,maxEpochs,tol,biasScale,rng))

proc persistentKernelSVMEstimator*(cost=1.0;gamma=0.0;maxEpochs=1000;tol=1e-4;
                                   biasScale=1.0;maxKernelBytes=128*1024*1024):PersistentEstimatorFactory =
  result=proc(x,y:Tensor;rng:Rng):FittedBuiltin =
    builtin(fitKernelSVM(x,y,cost,gamma,maxEpochs,tol,biasScale,maxKernelBytes,rng))

proc persistentGradientBoostRegressorEstimator*(nEstimators=50;maxDepth=3;minSamples=2;
                                                learningRate=0.1;maxFeatures=0):PersistentEstimatorFactory =
  result=proc(x,y:Tensor;rng:Rng):FittedBuiltin =
    builtin(fitGradientBoostRegressor(x,y,nEstimators,maxDepth,minSamples,learningRate,maxFeatures,rng))

proc persistentGradientBoostClassifierEstimator*(nEstimators=50;maxDepth=3;minSamples=2;
                                                 learningRate=0.1;maxFeatures=0):PersistentEstimatorFactory =
  result=proc(x,y:Tensor;rng:Rng):FittedBuiltin =
    builtin(fitGradientBoostClassifier(x,y,nEstimators,maxDepth,minSamples,learningRate,maxFeatures,rng))

proc isPersistable*(p:FittedPipeline):bool =
  p!=nil and p.builtin.encoder!=nil

proc stepWidth(s:FittedStep;width:int):int =
  case s.kind
  of ppStandardize:
    codecCheck(classicWidth(s.standard)==width,"standardize pipeline width mismatch")
    width
  of ppMinMax:
    codecCheck(classicWidth(s.minmax)==width,"min-max pipeline width mismatch")
    width
  of ppPCA:
    codecCheck(classicWidth(s.pca)==width,"PCA pipeline width mismatch")
    s.pca.components.shape[1]
  of ppFeatureSelect:
    codecCheck(s.selector.selectorWidth==width,"selector pipeline width mismatch")
    s.selector.selectedFeatures.len
  of ppKernelPCA:
    codecCheck(s.kernelPca.kernelPcaWidth==width,"Kernel PCA pipeline width mismatch")
    s.kernelPca.kernelPcaComponents
  of ppRandomProjection:
    codecCheck(s.projection.projectionWidth==width,"random projection pipeline width mismatch")
    s.projection.projectionComponents
  of ppRandomFourierFeatures:
    codecCheck(s.fourier.fourierWidth==width,"Fourier pipeline width mismatch")
    s.fourier.fourierComponents
  of ppNystrom:
    codecCheck(s.nystrom.nystromWidth==width,"Nyström pipeline width mismatch")
    s.nystrom.nystromComponents
  of ppIncrementalStandardize:
    if s.weightedOnlineStandardizer.incrementalWidth>0:
      codecCheck(s.weightedOnlineStandardizer.incrementalWidth==width and s.weightedOnlineStandardizer.incrementalMass>0,"invalid weighted incremental standardizer pipeline")
    else:
      codecCheck(s.onlineStandardizer.incrementalWidth==width and s.onlineStandardizer.incrementalSampleCount>0,"invalid incremental standardizer pipeline")
    width

proc classicWidth*(p:FittedPipeline):int =
  codecCheck(p.isPersistable and p.inputWidth>0 and p.transformedWidth>0,
    "only explicitly persistent built-in pipelines can be saved")
  var width=p.inputWidth
  for s in p.steps: width=stepWidth(s,width)
  codecCheck(width==p.transformedWidth and width==p.builtin.width,"pipeline estimator width mismatch")
  p.inputWidth

proc encodeClassicPayload*(w:var ClassicWriter;p:FittedPipeline) =
  w.putInt(classicWidth(p)); w.putInt(p.transformedWidth); w.putCount(p.steps.len)
  for s in p.steps:
    case s.kind
    of ppStandardize:
      w.writeTag(cmStandardize); w.encodeClassicPayload(s.standard)
    of ppMinMax:
      w.writeTag(cmMinMax); w.encodeClassicPayload(s.minmax)
    of ppPCA:
      w.writeTag(cmPCA); w.encodeClassicPayload(s.pca)
    of ppFeatureSelect:
      w.writeTag(cmFeatureSelector); w.encodeClassicPayload(s.selector)
    of ppKernelPCA:
      w.writeTag(cmKernelPCA); w.encodeClassicPayload(s.kernelPca)
    of ppRandomProjection:
      w.writeTag(cmRandomProjection); w.encodeClassicPayload(s.projection)
    of ppRandomFourierFeatures:
      w.writeTag(cmRandomFourierFeatures); w.encodeClassicPayload(s.fourier)
    of ppNystrom:
      w.writeTag(cmNystrom); w.encodeClassicPayload(s.nystrom)
    of ppIncrementalStandardize:
      if s.weightedOnlineStandardizer.incrementalWidth>0:
        w.writeTag(cmWeightedIncrementalStandardizer); w.encodeClassicPayload(s.weightedOnlineStandardizer)
      else:
        w.writeTag(cmIncrementalStandardizer); w.encodeClassicPayload(s.onlineStandardizer)
  w.writeTag(p.builtin.kind); w.putBool(p.builtin.mode)
  p.builtin.encoder(w)

proc readBuiltin(r:var ClassicReader):FittedBuiltin =
  let kind=r.readTag(); let mode=r.getBool()
  codecCheck(not mode or kind in [cmLogistic,cmKNN,cmOnlineLinear,cmIncrementalGaussianNB,cmIncrementalMultinomialNB,cmRegularizedLogistic,cmGaussianNB,cmMultinomialNB,cmWeightedIncrementalGaussianNB,cmWeightedIncrementalMultinomialNB,cmWeightedKNN,cmWeightedOnlineLinear],"invalid pipeline estimator mode")
  case kind
  of cmLinear: builtin(r.decodeClassicPayload(LinearRegression))
  of cmLogistic: builtin(r.decodeClassicPayload(LogisticRegression),mode)
  of cmKNN: builtin(r.decodeClassicPayload(KNN),mode)
  of cmWeightedKNN: builtin(r.decodeClassicPayload(WeightedKNN),mode)
  of cmTree: builtin(r.decodeClassicPayload(DecisionTree))
  of cmForest: builtin(r.decodeClassicPayload(RandomForest))
  of cmGaussianNB: builtin(r.decodeClassicPayload(GaussianNB),mode)
  of cmMultinomialNB: builtin(r.decodeClassicPayload(MultinomialNB),mode)
  of cmLinearSVM: builtin(r.decodeClassicPayload(LinearSVM))
  of cmKernelSVM: builtin(r.decodeClassicPayload(KernelSVM))
  of cmBoostRegressor: builtin(r.decodeClassicPayload(GradientBoostRegressor))
  of cmBoostClassifier: builtin(r.decodeClassicPayload(GradientBoostClassifier))
  of cmOnlineLinear: builtin(r.decodeClassicPayload(OnlineLinear),mode)
  of cmWeightedOnlineLinear: builtin(r.decodeClassicPayload(WeightedOnlineLinear),mode)
  of cmRegularizedRegression: builtin(r.decodeClassicPayload(RegularizedRegression))
  of cmRegularizedLogistic: builtin(r.decodeClassicPayload(RegularizedLogistic),mode)
  of cmIncrementalGaussianNB: builtin(r.decodeClassicPayload(IncrementalGaussianNB),mode)
  of cmIncrementalMultinomialNB: builtin(r.decodeClassicPayload(IncrementalMultinomialNB),mode)
  of cmWeightedIncrementalGaussianNB: builtin(r.decodeClassicPayload(WeightedIncrementalGaussianNB),mode)
  of cmWeightedIncrementalMultinomialNB: builtin(r.decodeClassicPayload(WeightedIncrementalMultinomialNB),mode)
  else: raise newException(ClassicFormatError,"unsupported pipeline estimator kind")

proc decodeClassicPayload*(r:var ClassicReader;_:typedesc[FittedPipeline]):FittedPipeline =
  let input=r.getInt(); let transformed=r.getInt()
  codecCheck(input>0 and transformed>0,"invalid pipeline dimensions")
  result=FittedPipeline(inputWidth:input,transformedWidth:transformed)
  let n=r.getCount(4)
  var width=input
  for i in 0..<n:
    let step=case r.readTag()
      of cmStandardize: FittedStep(kind:ppStandardize,standard:r.decodeClassicPayload(StandardizeParams))
      of cmMinMax: FittedStep(kind:ppMinMax,minmax:r.decodeClassicPayload(MinMaxParams))
      of cmPCA: FittedStep(kind:ppPCA,pca:r.decodeClassicPayload(PCA))
      of cmFeatureSelector: FittedStep(kind:ppFeatureSelect,selector:r.decodeClassicPayload(FeatureSelector))
      of cmKernelPCA: FittedStep(kind:ppKernelPCA,kernelPca:r.decodeClassicPayload(KernelPCA))
      of cmRandomProjection: FittedStep(kind:ppRandomProjection,projection:r.decodeClassicPayload(RandomProjection))
      of cmRandomFourierFeatures: FittedStep(kind:ppRandomFourierFeatures,fourier:r.decodeClassicPayload(RandomFourierFeatures))
      of cmNystrom: FittedStep(kind:ppNystrom,nystrom:r.decodeClassicPayload(Nystrom))
      of cmIncrementalStandardizer: FittedStep(kind:ppIncrementalStandardize,onlineStandardizer:r.decodeClassicPayload(IncrementalStandardizer))
      of cmWeightedIncrementalStandardizer: FittedStep(kind:ppIncrementalStandardize,weightedOnlineStandardizer:r.decodeClassicPayload(WeightedIncrementalStandardizer))
      else: raise newException(ClassicFormatError,"unsupported pipeline transform")
    width=stepWidth(step,width)
    result.steps.add(step)
  codecCheck(width==transformed,"invalid pipeline transformed width")
  result.builtin=r.readBuiltin()
  codecCheck(result.builtin.width==width,"invalid pipeline estimator width")
  result.predictor=result.builtin.predictor


proc onlineRegressorEstimator*(batchSize=64;epochs=10;learningRate=0.01;l2=0.0;
                               decay=0.0):EstimatorFactory =
  result=proc(x,y:Tensor;rng:Rng):PredictFn =
    let model=fitOnlineRegressor(x,y,batchSize,epochs,learningRate,l2,decay)
    result=proc(q:Tensor):Tensor=onlinePredict(model,q)

proc onlineClassifierEstimator*(classes:openArray[int];batchSize=64;epochs=10;
                                learningRate=0.1;l2=0.0;decay=0.0;
                                probabilities=false):EstimatorFactory =
  let ids= @classes
  result=proc(x,y:Tensor;rng:Rng):PredictFn =
    let model=fitOnlineClassifier(x,y,ids,batchSize,epochs,learningRate,l2,decay)
    result=proc(q:Tensor):Tensor =
      if probabilities: onlineProbabilities(model,q) else: onlinePredict(model,q)

proc persistentOnlineRegressorEstimator*(batchSize=64;epochs=10;learningRate=0.01;
                                         l2=0.0;decay=0.0):PersistentEstimatorFactory =
  result=proc(x,y:Tensor;rng:Rng):FittedBuiltin =
    builtin(fitOnlineRegressor(x,y,batchSize,epochs,learningRate,l2,decay))

proc persistentOnlineClassifierEstimator*(classes:openArray[int];batchSize=64;epochs=10;
                                          learningRate=0.1;l2=0.0;decay=0.0;
                                          probabilities=false):PersistentEstimatorFactory =
  let ids= @classes
  result=proc(x,y:Tensor;rng:Rng):FittedBuiltin =
    builtin(fitOnlineClassifier(x,y,ids,batchSize,epochs,learningRate,l2,decay),probabilities)


proc elasticNetEstimator*(alpha=0.1;l1Ratio=0.5;fitIntercept=true;maxSweeps=1000;
                          tolerance=1e-7):EstimatorFactory =
  result=proc(x,y:Tensor;rng:Rng):PredictFn =
    let model=fitElasticNet(x,y,alpha,l1Ratio,fitIntercept,maxSweeps,tolerance)
    if not model.regularizedConverged: raise newException(ValueError,"Elastic Net estimator did not converge")
    result=proc(q:Tensor):Tensor=regularizedPredict(model,q)

proc lassoEstimator*(alpha=0.1;fitIntercept=true;maxSweeps=1000;tolerance=1e-7):EstimatorFactory =
  elasticNetEstimator(alpha,1.0,fitIntercept,maxSweeps,tolerance)

proc persistentElasticNetEstimator*(alpha=0.1;l1Ratio=0.5;fitIntercept=true;
                                    maxSweeps=1000;tolerance=1e-7):PersistentEstimatorFactory =
  result=proc(x,y:Tensor;rng:Rng):FittedBuiltin =
    builtin(fitElasticNet(x,y,alpha,l1Ratio,fitIntercept,maxSweeps,tolerance))

proc persistentLassoEstimator*(alpha=0.1;fitIntercept=true;maxSweeps=1000;
                                tolerance=1e-7):PersistentEstimatorFactory =
  persistentElasticNetEstimator(alpha,1.0,fitIntercept,maxSweeps,tolerance)


proc incrementalGaussianNBEstimator*(batchSize=256;smoothing=1e-9;probabilities=false;
                                      classes:seq[int]= @[]):EstimatorFactory =
  let ids=classes
  result=proc(x,y:Tensor;rng:Rng):PredictFn =
    let model=fitIncrementalGaussianNB(x,y,batchSize,smoothing,classes=ids)
    result=proc(q:Tensor):Tensor =
      if probabilities: predictIncrementalGaussianProba(model,q) else: predictIncrementalGaussianNB(model,q)

proc incrementalMultinomialNBEstimator*(batchSize=256;alpha=1.0;probabilities=false;
                                         classes:seq[int]= @[]):EstimatorFactory =
  let ids=classes
  result=proc(x,y:Tensor;rng:Rng):PredictFn =
    let model=fitIncrementalMultinomialNB(x,y,batchSize,alpha,classes=ids)
    result=proc(q:Tensor):Tensor =
      if probabilities: predictIncrementalMultinomialProba(model,q) else: predictIncrementalMultinomialNB(model,q)

proc persistentIncrementalGaussianNBEstimator*(batchSize=256;smoothing=1e-9;probabilities=false;
                                                classes:seq[int]= @[]):PersistentEstimatorFactory =
  let ids=classes
  result=proc(x,y:Tensor;rng:Rng):FittedBuiltin =
    builtin(fitIncrementalGaussianNB(x,y,batchSize,smoothing,classes=ids),probabilities)

proc persistentIncrementalMultinomialNBEstimator*(batchSize=256;alpha=1.0;probabilities=false;
                                                   classes:seq[int]= @[]):PersistentEstimatorFactory =
  let ids=classes
  result=proc(x,y:Tensor;rng:Rng):FittedBuiltin =
    builtin(fitIncrementalMultinomialNB(x,y,batchSize,alpha,classes=ids),probabilities)

proc regularizedLogisticEstimator*(alpha=0.1;l1Ratio=0.5;fitIntercept=true;probabilities=false;
                                   maxIterations=2000;tolerance=1e-7):EstimatorFactory =
  result=proc(x,y:Tensor;rng:Rng):PredictFn =
    let model=fitRegularizedLogistic(x,y,alpha,l1Ratio,fitIntercept,maxIterations,tolerance)
    if not model.regularizedLogisticConverged: raise newException(ValueError,"regularized logistic estimator did not converge")
    result=proc(q:Tensor):Tensor =
      if probabilities: predictRegularizedLogisticProba(model,q) else: predictRegularizedLogistic(model,q)
proc persistentRegularizedLogisticEstimator*(alpha=0.1;l1Ratio=0.5;fitIntercept=true;probabilities=false;
                                             maxIterations=2000;tolerance=1e-7):PersistentEstimatorFactory =
  result=proc(x,y:Tensor;rng:Rng):FittedBuiltin =
    builtin(fitRegularizedLogistic(x,y,alpha,l1Ratio,fitIntercept,maxIterations,tolerance),probabilities)


proc weightedElasticNetEstimator*(alpha=0.1;l1Ratio=0.5;fitIntercept=true;maxSweeps=1000;
    tolerance=1e-7):WeightedEstimatorFactory =
  result=proc(x,y,sampleWeight:Tensor;rng:Rng):PredictFn =
    let model=fitElasticNet(x,y,sampleWeight,alpha,l1Ratio,fitIntercept,maxSweeps,tolerance)
    if not model.regularizedConverged: raise newException(ValueError,"weighted Elastic Net estimator did not converge")
    result=proc(q:Tensor):Tensor=regularizedPredict(model,q)
proc weightedLassoEstimator*(alpha=0.1;fitIntercept=true;maxSweeps=1000;tolerance=1e-7):WeightedEstimatorFactory =
  weightedElasticNetEstimator(alpha,1.0,fitIntercept,maxSweeps,tolerance)
proc persistentWeightedElasticNetEstimator*(alpha=0.1;l1Ratio=0.5;fitIntercept=true;maxSweeps=1000;
    tolerance=1e-7):PersistentWeightedEstimatorFactory =
  result=proc(x,y,sampleWeight:Tensor;rng:Rng):FittedBuiltin =
    builtin(fitElasticNet(x,y,sampleWeight,alpha,l1Ratio,fitIntercept,maxSweeps,tolerance))
proc persistentWeightedLassoEstimator*(alpha=0.1;fitIntercept=true;maxSweeps=1000;tolerance=1e-7):PersistentWeightedEstimatorFactory =
  persistentWeightedElasticNetEstimator(alpha,1.0,fitIntercept,maxSweeps,tolerance)

proc checkWeightedOrder(order:seq[int];probabilities:bool) =
  if probabilities and order.len<2:
    raise newException(ValueError,"weighted probability factories require explicit sorted classes")
  for i,id in order:
    if checkedClassId(float64(Scalar(id)))!=id or (i>0 and order[i-1]>=id):
      raise newException(ValueError,"invalid weighted classifier class order")
proc checkWeightedModelOrder(m:RegularizedLogistic;order:seq[int]) =
  if order.len>0 and m.regularizedLogisticClasses!=order:
    raise newException(ValueError,"weighted training fold lacks or changes expected classes")

proc weightedRegularizedLogisticEstimator*(alpha=0.1;l1Ratio=0.5;fitIntercept=true;probabilities=false;
    maxIterations=2000;tolerance=1e-7;classOrder:seq[int]= @[]):WeightedEstimatorFactory =
  let ids=classOrder
  checkWeightedOrder(ids,probabilities)
  result=proc(x,y,sampleWeight:Tensor;rng:Rng):PredictFn =
    let m=fitRegularizedLogistic(x,y,sampleWeight,alpha,l1Ratio,fitIntercept,maxIterations,tolerance)
    if not m.regularizedLogisticConverged: raise newException(ValueError,"weighted logistic estimator did not converge")
    checkWeightedModelOrder(m,ids)
    result=proc(q:Tensor):Tensor =
      if probabilities: m.predictRegularizedLogisticProba(q) else: m.predictRegularizedLogistic(q)
proc persistentWeightedRegularizedLogisticEstimator*(alpha=0.1;l1Ratio=0.5;fitIntercept=true;probabilities=false;
    maxIterations=2000;tolerance=1e-7;classOrder:seq[int]= @[]):PersistentWeightedEstimatorFactory =
  let ids=classOrder
  checkWeightedOrder(ids,probabilities)
  result=proc(x,y,sampleWeight:Tensor;rng:Rng):FittedBuiltin =
    let m=fitRegularizedLogistic(x,y,sampleWeight,alpha,l1Ratio,fitIntercept,maxIterations,tolerance)
    checkWeightedModelOrder(m,ids)
    builtin(m,probabilities)

proc weightedTreeEstimator*(kind:TreeKind;maxDepth=8;minSamples=2;maxFeatures=0):WeightedEstimatorFactory =
  result=proc(x,y,sampleWeight:Tensor;rng:Rng):PredictFn =
    discard checkedSampleWeights(sampleWeight,x.shape[0])
    let m=fitDecisionTree(x,y,kind,maxDepth,minSamples,maxFeatures,rng,sampleWeight)
    result=proc(q:Tensor):Tensor=predictTree(m,q)
proc persistentWeightedTreeEstimator*(kind:TreeKind;maxDepth=8;minSamples=2;maxFeatures=0):PersistentWeightedEstimatorFactory =
  result=proc(x,y,sampleWeight:Tensor;rng:Rng):FittedBuiltin =
    discard checkedSampleWeights(sampleWeight,x.shape[0])
    builtin(fitDecisionTree(x,y,kind,maxDepth,minSamples,maxFeatures,rng,sampleWeight))

proc weightedForestEstimator*(kind:TreeKind;nTrees=20;maxDepth=8;minSamples=2):WeightedEstimatorFactory =
  result=proc(x,y,sampleWeight:Tensor;rng:Rng):PredictFn =
    discard checkedSampleWeights(sampleWeight,x.shape[0])
    if nTrees<1: raise newException(ValueError,"empty forest")
    let m=fitRandomForest(x,y,kind,nTrees,maxDepth,minSamples,rng,sampleWeight)
    result=proc(q:Tensor):Tensor=predictForest(m,q)
proc persistentWeightedForestEstimator*(kind:TreeKind;nTrees=20;maxDepth=8;minSamples=2):PersistentWeightedEstimatorFactory =
  result=proc(x,y,sampleWeight:Tensor;rng:Rng):FittedBuiltin =
    discard checkedSampleWeights(sampleWeight,x.shape[0])
    if nTrees<1: raise newException(ValueError,"empty forest")
    builtin(fitRandomForest(x,y,kind,nTrees,maxDepth,minSamples,rng,sampleWeight))

proc weightedGradientBoostRegressorEstimator*(nEstimators=50;maxDepth=3;minSamples=2;learningRate=0.1;maxFeatures=0):WeightedEstimatorFactory =
  result=proc(x,y,sampleWeight:Tensor;rng:Rng):PredictFn =
    discard checkedSampleWeights(sampleWeight,x.shape[0])
    let m=fitGradientBoostRegressor(x,y,nEstimators,maxDepth,minSamples,learningRate,maxFeatures,rng,sampleWeight)
    result=proc(q:Tensor):Tensor=predictGradientBoostRegressor(m,q)
proc persistentWeightedGradientBoostRegressorEstimator*(nEstimators=50;maxDepth=3;minSamples=2;learningRate=0.1;maxFeatures=0):PersistentWeightedEstimatorFactory =
  result=proc(x,y,sampleWeight:Tensor;rng:Rng):FittedBuiltin =
    discard checkedSampleWeights(sampleWeight,x.shape[0])
    builtin(fitGradientBoostRegressor(x,y,nEstimators,maxDepth,minSamples,learningRate,maxFeatures,rng,sampleWeight))

proc weightedGradientBoostClassifierEstimator*(nEstimators=50;maxDepth=3;minSamples=2;learningRate=0.1;maxFeatures=0):WeightedEstimatorFactory =
  result=proc(x,y,sampleWeight:Tensor;rng:Rng):PredictFn =
    discard checkedSampleWeights(sampleWeight,x.shape[0])
    let m=fitGradientBoostClassifier(x,y,nEstimators,maxDepth,minSamples,learningRate,maxFeatures,rng,sampleWeight)
    result=proc(q:Tensor):Tensor=predictGradientBoostClassifier(m,q)
proc persistentWeightedGradientBoostClassifierEstimator*(nEstimators=50;maxDepth=3;minSamples=2;learningRate=0.1;maxFeatures=0):PersistentWeightedEstimatorFactory =
  result=proc(x,y,sampleWeight:Tensor;rng:Rng):FittedBuiltin =
    discard checkedSampleWeights(sampleWeight,x.shape[0])
    builtin(fitGradientBoostClassifier(x,y,nEstimators,maxDepth,minSamples,learningRate,maxFeatures,rng,sampleWeight))

proc weightedGradientBoostProbabilityEstimator*(classOrder:seq[int];nEstimators=50;maxDepth=3;
    minSamples=2;learningRate=0.1;maxFeatures=0):WeightedEstimatorFactory =
  let ids=classOrder
  checkWeightedOrder(ids,true)
  result=proc(x,y,sampleWeight:Tensor;rng:Rng):PredictFn =
    discard checkedSampleWeights(sampleWeight,x.shape[0])
    let m=fitGradientBoostClassifier(x,y,nEstimators,maxDepth,minSamples,learningRate,maxFeatures,rng,sampleWeight)
    if m.classes!=ids: raise newException(ValueError,"weighted training fold lacks or changes expected classes")
    result=proc(q:Tensor):Tensor=predictGradientBoostProba(m,q)

proc checkNBOrder(ids:seq[int];probabilities:bool) =
  if probabilities and ids.len==0:
    raise newException(ValueError,"weighted NB probabilities require explicit sorted classes")
  checkWeightedOrder(ids,false)
proc checkNBClasses(actual,expected:seq[int]) =
  if expected.len>0 and actual!=expected:
    raise newException(ValueError,"weighted NB training fold lacks or changes expected classes")

proc weightedGaussianNBEstimator*(smoothing=1e-9'f32;probabilities=false;
    classOrder:seq[int]= @[]):WeightedEstimatorFactory =
  let ids=classOrder
  checkNBOrder(ids,probabilities)
  result=proc(x,y,sampleWeight:Tensor;rng:Rng):PredictFn =
    let m=fitGaussianNB(x,y,sampleWeight,smoothing)
    checkNBClasses(m.classes,ids)
    result=proc(q:Tensor):Tensor =
      if probabilities: predictGaussianProba(m,q) else: predictGaussianNB(m,q)
proc persistentWeightedGaussianNBEstimator*(smoothing=1e-9'f32;probabilities=false;
    classOrder:seq[int]= @[]):PersistentWeightedEstimatorFactory =
  let ids=classOrder
  checkNBOrder(ids,probabilities)
  result=proc(x,y,sampleWeight:Tensor;rng:Rng):FittedBuiltin =
    let m=fitGaussianNB(x,y,sampleWeight,smoothing)
    checkNBClasses(m.classes,ids)
    builtin(m,probabilities)
proc weightedMultinomialNBEstimator*(alpha=1.0;probabilities=false;
    classOrder:seq[int]= @[]):WeightedEstimatorFactory =
  let ids=classOrder
  checkNBOrder(ids,probabilities)
  result=proc(x,y,sampleWeight:Tensor;rng:Rng):PredictFn =
    let m=fitMultinomialNB(x,y,sampleWeight,alpha)
    checkNBClasses(m.classes,ids)
    result=proc(q:Tensor):Tensor =
      if probabilities: predictMultinomialProba(m,q) else: predictMultinomialNB(m,q)
proc persistentWeightedMultinomialNBEstimator*(alpha=1.0;probabilities=false;
    classOrder:seq[int]= @[]):PersistentWeightedEstimatorFactory =
  let ids=classOrder
  checkNBOrder(ids,probabilities)
  result=proc(x,y,sampleWeight:Tensor;rng:Rng):FittedBuiltin =
    let m=fitMultinomialNB(x,y,sampleWeight,alpha)
    checkNBClasses(m.classes,ids)
    builtin(m,probabilities)

proc requireWeightedSVMConvergence(ds:seq[SVMDiagnostics]) =
  for d in ds:
    if not d.converged: raise newException(ValueError,"weighted SVM estimator did not converge")

proc weightedLinearSVMEstimator*(cost=1.0;maxEpochs=1000;tol=1e-4;biasScale=1.0):WeightedEstimatorFactory =
  result=proc(x,y,sampleWeight:Tensor;rng:Rng):PredictFn =
    let m=fitLinearSVM(x,y,sampleWeight,cost,maxEpochs,tol,biasScale,rng)
    requireWeightedSVMConvergence(m.svmDiagnostics)
    result=proc(q:Tensor):Tensor=predictLinearSVM(m,q)
proc persistentWeightedLinearSVMEstimator*(cost=1.0;maxEpochs=1000;tol=1e-4;biasScale=1.0):PersistentWeightedEstimatorFactory =
  result=proc(x,y,sampleWeight:Tensor;rng:Rng):FittedBuiltin =
    let m=fitLinearSVM(x,y,sampleWeight,cost,maxEpochs,tol,biasScale,rng)
    requireWeightedSVMConvergence(m.svmDiagnostics)
    builtin(m)
proc weightedKernelSVMEstimator*(cost=1.0;gamma=0.0;maxEpochs=1000;tol=1e-4;biasScale=1.0;
    maxKernelBytes=128*1024*1024):WeightedEstimatorFactory =
  result=proc(x,y,sampleWeight:Tensor;rng:Rng):PredictFn =
    let m=fitKernelSVM(x,y,sampleWeight,cost,gamma,maxEpochs,tol,biasScale,maxKernelBytes,rng)
    requireWeightedSVMConvergence(m.svmDiagnostics)
    result=proc(q:Tensor):Tensor=predictKernelSVM(m,q)
proc persistentWeightedKernelSVMEstimator*(cost=1.0;gamma=0.0;maxEpochs=1000;tol=1e-4;biasScale=1.0;
    maxKernelBytes=128*1024*1024):PersistentWeightedEstimatorFactory =
  result=proc(x,y,sampleWeight:Tensor;rng:Rng):FittedBuiltin =
    let m=fitKernelSVM(x,y,sampleWeight,cost,gamma,maxEpochs,tol,biasScale,maxKernelBytes,rng)
    requireWeightedSVMConvergence(m.svmDiagnostics)
    builtin(m)


proc weightedIncrementalGaussianNBEstimator*(batchSize=256;smoothing=1e-9;probabilities=false;
    classOrder:seq[int]= @[]):WeightedEstimatorFactory =
  let ids=classOrder
  checkNBOrder(ids,probabilities)
  result=proc(x,y,sampleWeight:Tensor;rng:Rng):PredictFn =
    let m=fitWeightedIncrementalGaussianNB(x,y,sampleWeight,batchSize,smoothing,classes=ids)
    checkNBClasses(m.incrementalClasses,ids)
    result=proc(q:Tensor):Tensor =
      if probabilities: predictIncrementalGaussianProba(m,q) else: predictIncrementalGaussianNB(m,q)

proc persistentWeightedIncrementalGaussianNBEstimator*(batchSize=256;smoothing=1e-9;probabilities=false;
    classOrder:seq[int]= @[]):PersistentWeightedEstimatorFactory =
  let ids=classOrder
  checkNBOrder(ids,probabilities)
  result=proc(x,y,sampleWeight:Tensor;rng:Rng):FittedBuiltin =
    let m=fitWeightedIncrementalGaussianNB(x,y,sampleWeight,batchSize,smoothing,classes=ids)
    checkNBClasses(m.incrementalClasses,ids)
    builtin(m,probabilities)

proc weightedIncrementalMultinomialNBEstimator*(batchSize=256;alpha=1.0;probabilities=false;
    classOrder:seq[int]= @[]):WeightedEstimatorFactory =
  let ids=classOrder
  checkNBOrder(ids,probabilities)
  result=proc(x,y,sampleWeight:Tensor;rng:Rng):PredictFn =
    let m=fitWeightedIncrementalMultinomialNB(x,y,sampleWeight,batchSize,alpha,classes=ids)
    checkNBClasses(m.incrementalClasses,ids)
    result=proc(q:Tensor):Tensor =
      if probabilities: predictIncrementalMultinomialProba(m,q) else: predictIncrementalMultinomialNB(m,q)

proc persistentWeightedIncrementalMultinomialNBEstimator*(batchSize=256;alpha=1.0;probabilities=false;
    classOrder:seq[int]= @[]):PersistentWeightedEstimatorFactory =
  let ids=classOrder
  checkNBOrder(ids,probabilities)
  result=proc(x,y,sampleWeight:Tensor;rng:Rng):FittedBuiltin =
    let m=fitWeightedIncrementalMultinomialNB(x,y,sampleWeight,batchSize,alpha,classes=ids)
    checkNBClasses(m.incrementalClasses,ids)
    builtin(m,probabilities)

proc checkWeightedKNNOrder(k:int;classify,probabilities:bool;ids:seq[int]) =
  if k<1 or (not classify and (probabilities or ids.len>0)):
    raise newException(ValueError,"invalid weighted KNN pipeline configuration")
  checkWeightedOrder(ids,probabilities)

proc weightedKNNEstimator*(k:int;classify=true;probabilities=false;
    classOrder:seq[int]= @[]):WeightedEstimatorFactory =
  let ids=classOrder
  checkWeightedKNNOrder(k,classify,probabilities,ids)
  result=proc(x,y,sampleWeight:Tensor;rng:Rng):PredictFn =
    let m=fitWeightedKNN(x,y,sampleWeight,k,classify)
    checkNBClasses(m.weightedKNNClasses,ids)
    result=proc(q:Tensor):Tensor =
      if probabilities: predictWeightedKNNProba(m,q) else: predictWeightedKNN(m,q)

proc persistentWeightedKNNEstimator*(k:int;classify=true;probabilities=false;
    classOrder:seq[int]= @[]):PersistentWeightedEstimatorFactory =
  let ids=classOrder
  checkWeightedKNNOrder(k,classify,probabilities,ids)
  result=proc(x,y,sampleWeight:Tensor;rng:Rng):FittedBuiltin =
    let m=fitWeightedKNN(x,y,sampleWeight,k,classify)
    checkNBClasses(m.weightedKNNClasses,ids)
    builtin(m,probabilities)

proc weightedOnlineRegressorEstimator*(batchSize=64;epochs=10;learningRate=0.01;
  l2=0.0;decay=0.0):WeightedEstimatorFactory =
  result=proc(x,y,sampleWeight:Tensor;rng:Rng):PredictFn =
    let model=fitWeightedOnlineRegressor(x,y,sampleWeight,batchSize,epochs,learningRate,l2,decay)
    result=proc(q:Tensor):Tensor=onlinePredict(model,q)

proc persistentWeightedOnlineRegressorEstimator*(batchSize=64;epochs=10;learningRate=0.01;
  l2=0.0;decay=0.0):PersistentWeightedEstimatorFactory =
  result=proc(x,y,sampleWeight:Tensor;rng:Rng):FittedBuiltin =
    builtin(fitWeightedOnlineRegressor(x,y,sampleWeight,batchSize,epochs,learningRate,l2,decay))

proc weightedOnlineClassifierEstimator*(classes:openArray[int];batchSize=64;epochs=10;
  learningRate=0.1;l2=0.0;decay=0.0;probabilities=false):WeightedEstimatorFactory =
  let ids= @classes
  result=proc(x,y,sampleWeight:Tensor;rng:Rng):PredictFn =
    let model=fitWeightedOnlineClassifier(x,y,sampleWeight,ids,batchSize,epochs,learningRate,l2,decay)
    result=proc(q:Tensor):Tensor =
      if probabilities: onlineProbabilities(model,q) else: onlinePredict(model,q)

proc persistentWeightedOnlineClassifierEstimator*(classes:openArray[int];batchSize=64;epochs=10;
  learningRate=0.1;l2=0.0;decay=0.0;probabilities=false):PersistentWeightedEstimatorFactory =
  let ids= @classes
  result=proc(x,y,sampleWeight:Tensor;rng:Rng):FittedBuiltin =
    builtin(fitWeightedOnlineClassifier(x,y,sampleWeight,ids,batchSize,epochs,learningRate,l2,decay),probabilities)
