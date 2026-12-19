## Fit/predict contracts for traditional estimators and train-only transforms.
## Each fit returns a distinct fitted object; specs hold configuration only.
import std/math
import ../core/[alloc,tensor]
import ../data/[dataset,transform,rng,validation,class_labels]
import ./[linear,pca,knn,tree,naivebayes,multinomial_nb,svm,boosting]

type
  PredictFn* = proc(x:Tensor):Tensor {.closure.}
  EstimatorFactory* = proc(x,y:Tensor; rng:Rng):PredictFn {.closure.}
  ScoreFn* = proc(pred,truth:Tensor):float64 {.closure.}
  PreprocessKind* = enum ppStandardize,ppMinMax,ppPCA
  PreprocessSpec* = object
    kind*:PreprocessKind
    components*:int
    pcaSolver*:PcaSolver
  PipelineSpec* = object
    steps*:seq[PreprocessSpec]
    estimator*:EstimatorFactory
  FittedStep = object
    case kind:PreprocessKind
    of ppStandardize: standard:StandardizeParams
    of ppMinMax: minmax:MinMaxParams
    of ppPCA: pca:PCA
  FittedPipeline* = ref object
    inputWidth:int
    transformedWidth:int
    steps:seq[FittedStep]
    predictor:PredictFn
  CrossValidationMode* = enum cvKFold,cvStratified,cvGrouped
  CrossValidationResult* = object
    foldScores*:seq[float64]
    foldSizes*:seq[int]
    mean*,stddev*:float64

proc standardizeStep*():PreprocessSpec = PreprocessSpec(kind:ppStandardize)
proc minMaxStep*():PreprocessSpec = PreprocessSpec(kind:ppMinMax)
proc pcaStep*(components:int;solver=pcaAuto):PreprocessSpec =
  if components<1: raise newException(ValueError,"PCA step needs positive component count")
  PreprocessSpec(kind:ppPCA,components:components,pcaSolver:solver)

proc pipeline*(steps:openArray[PreprocessSpec]; estimator:EstimatorFactory):PipelineSpec =
  if estimator==nil: raise newException(ValueError,"pipeline requires an estimator factory")
  PipelineSpec(steps: @steps,estimator:estimator)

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

proc fitOwnedPipeline(spec:PipelineSpec;x,target:Tensor;rng:Rng):FittedPipeline =
  if spec.estimator==nil: raise newException(ValueError,"missing estimator")
  var features=x
  result=FittedPipeline(inputWidth:x.shape[1])
  for step in spec.steps:
    let fitted=case step.kind
      of ppStandardize: FittedStep(kind:ppStandardize,standard:fitStandardizeMatrix(features))
      of ppMinMax: FittedStep(kind:ppMinMax,minmax:fitMinMaxMatrix(features))
      of ppPCA: FittedStep(kind:ppPCA,pca:fitPCA(features,step.components,step.pcaSolver))
    features=fitted.apply(features)
    result.steps.add(fitted)
  result.transformedWidth=features.shape[1]
  result.predictor=spec.estimator(features,target,if rng==nil: newRng(0) else: rng)
  if result.predictor==nil: raise newException(ValueError,"estimator returned no predictor")

proc fitPipeline*(spec:PipelineSpec;x,y:Tensor; rng:Rng=nil):FittedPipeline =
  ## Own training data (including KNN storage); custom factories must return
  ## fresh model state and must not capture mutable state from other fits.
  checkXY(x,y)
  fitOwnedPipeline(spec,owned(x),owned(y).reshape([x.shape[0],1]),rng)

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
  if result==nil or result.shape.len notin [1,2] or result.shape[0]!=x.shape[0]:
    raise newException(ValueError,"pipeline predictor returned incompatible rows")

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

proc crossValidatePipeline*(spec:PipelineSpec;x,y:Tensor;folds:openArray[FoldIndices];
                            score:ScoreFn;seed=0'u64):CrossValidationResult =
  ## Sequential folds share the current execution context but no fitted
  ## transform/model state. Score is the unweighted mean of fold scores.
  checkXY(x,y)
  if score==nil: raise newException(ValueError,"missing scoring function")
  validateFolds(folds,x.shape[0])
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
