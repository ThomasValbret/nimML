## Inference persistence for traditional ML models and fitted pipelines.
## The format has a whitelisted wire type and no executable deserialization.
import std/[os,tempfiles]
import ./atomic_fs
when defined(posix):
  from posix import fsync
import ../classic/[persist_codec,public_model_codecs,linear,kmeans,knn,weighted_neighbors,naivebayes,
                   multinomial_nb,tree,pca,svm,boosting,calibration,binary_calibration,pipeline,clustering,anomaly,feature_selection,projections,nystrom,online_learning,regularized_regression,incremental_statistics,regularized_logistic,sparse_transform,sparse_pipeline,incremental_pipeline]
import ../data/transform

export ClassicFormatError, ClassicModelLimits, classicLimits, ClassicModelVersion

template modelTag(T:typedesc):ClassicModelTag =
  when T is LinearRegression: cmLinear
  elif T is LogisticRegression: cmLogistic
  elif T is KMeans: cmKMeans
  elif T is KNN: cmKNN
  elif T is WeightedKNN: cmWeightedKNN
  elif T is WeightedKMeans: cmWeightedKMeans
  elif T is GaussianNB: cmGaussianNB
  elif T is MultinomialNB: cmMultinomialNB
  elif T is DecisionTree: cmTree
  elif T is RandomForest: cmForest
  elif T is PCA: cmPCA
  elif T is StandardizeParams: cmStandardize
  elif T is MinMaxParams: cmMinMax
  elif T is LinearSVM: cmLinearSVM
  elif T is KernelSVM: cmKernelSVM
  elif T is GradientBoostRegressor: cmBoostRegressor
  elif T is GradientBoostClassifier: cmBoostClassifier
  elif T is TemperatureCalibration: cmTemperature
  elif T is PlattCalibration: cmPlatt
  elif T is IsotonicCalibration: cmIsotonic
  elif T is FittedPipeline: cmPipeline
  elif T is DBSCAN: cmDBSCAN
  elif T is Agglomerative: cmAgglomerative
  elif T is IsolationForest: cmIsolationForest
  elif T is LocalOutlierFactor: cmLOF
  elif T is FeatureSelector: cmFeatureSelector
  elif T is KernelPCA: cmKernelPCA
  elif T is RandomProjection: cmRandomProjection
  elif T is RandomFourierFeatures: cmRandomFourierFeatures
  elif T is Nystrom: cmNystrom
  elif T is OnlineLinear: cmOnlineLinear
  elif T is WeightedOnlineLinear: cmWeightedOnlineLinear
  elif T is WeightedMiniBatchKMeans: cmWeightedMiniBatchKMeans
  elif T is IncrementalPipeline: cmIncrementalPipeline
  elif T is MiniBatchKMeans: cmMiniBatchKMeans
  elif T is RegularizedRegression: cmRegularizedRegression
  elif T is IncrementalStandardizer: cmIncrementalStandardizer
  elif T is IncrementalGaussianNB: cmIncrementalGaussianNB
  elif T is IncrementalMultinomialNB: cmIncrementalMultinomialNB
  elif T is RegularizedLogistic: cmRegularizedLogistic
  elif T is SparseColumnScale: cmSparseColumnScale
  elif T is SparseFeatureSelection: cmSparseFeatureSelection
  elif T is FittedSparsePipeline: cmSparsePipeline
  elif T is WeightedIncrementalStandardizer: cmWeightedIncrementalStandardizer
  elif T is WeightedIncrementalGaussianNB: cmWeightedIncrementalGaussianNB
  elif T is WeightedIncrementalMultinomialNB: cmWeightedIncrementalMultinomialNB
  else: {.error:"unsupported classic model type".}

proc encodeClassicModel*[T](m:T;limits=classicLimits()):string =
  ## Returns the complete binary versioned artifact, including checksum.
  var w=beginClassicWrite(modelTag(T),limits)
  w.encodeClassicPayload(m)
  finishClassicWrite(move(w))

proc decodeClassicModel*[T](data:sink string;_:typedesc[T];limits=classicLimits()):T =
  ## Type is explicit: artifacts cannot instantiate arbitrary runtime types.
  var r=beginClassicRead(move(data),modelTag(T),limits)
  try:
    result=r.decodeClassicPayload(T)
    finishClassicRead(r)
  except ClassicFormatError:
    raise
  except ValueError as e:
    raise newException(ClassicFormatError,e.msg)

proc readClassicFile(path:string;l:ClassicModelLimits):string =
  checkLimits(l)
  var f:File
  if not open(f,path,fmRead): raise newException(IOError,"cannot open classic model")
  try:
    let n=getFileSize(f)
    codecCheck(n>=int64(ClassicOverhead) and n<=int64(l.maxBytes),"invalid classic model file size")
    result=newString(int(n))
    codecCheck(f.readBuffer(addr result[0],result.len)==result.len,"truncated classic model file")
    var c:char
    codecCheck(f.readBuffer(addr c,1)==0,"classic model file grew during read")
  finally: close(f)

proc writeClassicFile(path,data:string) =
  ## Same-directory exclusive temporary file; destination replaced only
  ## after successful write/flush/fsync. Parent must already exist.
  let dir=if parentDir(path).len==0: "." else: parentDir(path)
  let (f,tmp)=createTempFile(".nimml-classic-",".tmp",dir)
  var opened=true
  try:
    if data.len>0 and f.writeBuffer(unsafeAddr data[0],data.len)!=data.len:
      raise newException(IOError,"incomplete classic model write")
    f.flushFile()
    when defined(posix):
      if fsync(cint(f.getOsFileHandle()))!=0: raise newException(IOError,"classic model fsync failed")
    close(f); opened=false
    maybeFail("classicModel.beforeRename")
    moveFile(tmp,path)
    # Publication is atomic on the same filesystem; directory fsync
    # is best effort, matching the existing checkpoint contract.
    when defined(posix):
      try: fsyncDir(dir)
      except CatchableError: discard
  finally:
    if opened: close(f)
    if fileExists(tmp): removeFile(tmp)

proc saveClassicModel*[T](m:T;path:string;limits=classicLimits()) =
  ## Validate and encode before replacing an existing artifact.
  writeClassicFile(path,encodeClassicModel(m,limits))

proc loadClassicModel*[T](path:string;_:typedesc[T];limits=classicLimits()):T =
  decodeClassicModel(readClassicFile(path,limits),T,limits)
