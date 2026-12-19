## Direct/compound inference persistence, exact bits, bounded hostile parser.
import std/[os,tempfiles,strutils]
import nimml
import nimml/io/[hash_sha256,atomic_fs]

proc data(shape:openArray[int];values:openArray[float32]):Tensor =
  result=empty(shape)
  doAssert result.numel==values.len
  for i,v in values: result.basePtr[i]=v
proc exact(a,b:Tensor) =
  doAssert a.shape==b.shape
  let a=a.contiguous; let b=b.contiguous
  for i in 0..<a.numel: doAssert cast[uint32](a.basePtr[i])==cast[uint32](b.basePtr[i])
template rejects(body:untyped) =
  block:
    var bad=false
    try: body
    except ValueError: bad=true
    doAssert bad
proc roundTrip[T](m:T):T =
  let encoded=encodeClassicModel(m)
  result=decodeClassicModel(encoded,T)
  doAssert encodeClassicModel(result)==encoded

let x=data([6,3],[0'f32,1,3, 0,1,4, 2,1,0, 3,2,0, 4,0,1, 5,0,1])
let label=data([6],[7'f32,7,-5,-5,9,9])
let binary=data([6,1],[0'f32,0,0,1,1,1])
let target=data([6,1],[1'f32,2,3,4,5,6])
let q=data([3,3],[0'f32,1,3.5, 2.5,1.5,0, 4.5,0,1])
let linear=fitLinearRegression(x,target,ridge=0.1)
let restoredLinear=roundTrip(linear)
exact(predictLinearRegression(linear,q),predictLinearRegression(restoredLinear,q))
doAssert linear.r2==restoredLinear.r2
let logistic=fitLogisticRegression(x,binary,epochs=15)
let restoredLog=roundTrip(logistic)
exact(predictLogisticProba(logistic,q),predictLogisticProba(restoredLog,q))
doAssert restoredLog.losses==logistic.losses
let km=fitKMeans(x,3,iters=3,rng=newRng(44))
let restoredKM=roundTrip(km)
exact(km.centers,restoredKM.centers)
doAssert predictKMeans(km,q)==predictKMeans(restoredKM,q)
let knn=fitKNN(x,label,3)
let restoredKNN=roundTrip(knn)
exact(knnPredict(knn,q),knnPredict(restoredKNN,q))
exact(knnPredict(knn,q,false),knnPredict(restoredKNN,q,false))
let gnb=fitGaussianNB(x,label)
exact(predictGaussianNB(gnb,q),predictGaussianNB(roundTrip(gnb),q))
let nb=fitMultinomialNB(toCSR(x),label)
let restoredNB=roundTrip(nb)
doAssert classes(restoredNB)==classes(nb)
exact(predictMultinomialProba(nb,toCSR(q)),predictMultinomialProba(restoredNB,toCSR(q)))
let tree=fitDecisionTree(x,label,tkClassify,maxDepth=3,rng=newRng(23))
let restoredTree=roundTrip(tree)
exact(predictTree(tree,q),predictTree(restoredTree,q))
doAssert restoredTree.maxDepth==tree.maxDepth and restoredTree.minSamples==tree.minSamples
let forest=fitRandomForest(x,target,tkRegress,nTrees=6,maxDepth=3,rng=newRng(12))
exact(predictForest(forest,q),predictForest(roundTrip(forest),q))
let leaf=fitDecisionTree(x,target,tkRegress,maxDepth=0)
exact(predictTree(leaf,q),predictTree(roundTrip(leaf),q))
let pca=fitPCA(x,2)
let rpca=roundTrip(pca)
exact(pcaTransform(pca,q),pcaTransform(rpca,q))
exact(pcaInverse(pca,pcaTransform(pca,q)),pcaInverse(rpca,pcaTransform(rpca,q)))
doAssert pca.explained==rpca.explained and pca.totalVar==rpca.totalVar

# A representable mean may hide an FP64 offset below one Float32 ULP.
let offset=data([3,2],[100000000'f32,1,100000000,2,100000008,3])
let standard=fitStandardizeMatrix(offset)
let resStandard=roundTrip(standard)
exact(applyStandardize(offset,standard),applyStandardize(offset,resStandard))
doAssert applyStandardize(offset,standard).basePtr[0]!=0
let precisePca=fitPCA(offset,2)
exact(pcaTransform(precisePca,offset),pcaTransform(roundTrip(precisePca),offset))
let mm=fitMinMaxMatrix(offset)
exact(applyMinMax(offset,mm),applyMinMax(offset,roundTrip(mm)))
# Manually constructed standardizer without private preciseMean supported.
let manual=StandardizeParams(mean:zeros([2]),std:ones([2]))
exact(applyStandardize(offset,manual),applyStandardize(offset,roundTrip(manual)))

let svm=fitLinearSVM(toCSR(x),label,maxEpochs=7,tol=1e-10)
let rsvm=roundTrip(svm)
exact(decisionLinearSVM(svm,toCSR(q)),decisionLinearSVM(rsvm,toCSR(q)))
doAssert svmDiagnostics(svm)==svmDiagnostics(rsvm)
let kernel=fitKernelSVM(x,label,cost=10,gamma=0.7)
let rkernel=roundTrip(kernel)
exact(decisionKernelSVM(kernel,q),decisionKernelSVM(rkernel,q))
doAssert supportCount(kernel)==supportCount(rkernel) and svmDiagnostics(kernel)==svmDiagnostics(rkernel)
let gb=fitGradientBoostRegressor(x,target,nEstimators=5,maxDepth=2)
let rgb=roundTrip(gb)
exact(predictGradientBoostRegressor(gb,q),predictGradientBoostRegressor(rgb,q))
doAssert lossHistory(gb)==lossHistory(rgb)
let gc=fitGradientBoostClassifier(x,label,nEstimators=4,maxDepth=2)
let rgc=roundTrip(gc)
exact(predictGradientBoostProba(gc,q),predictGradientBoostProba(rgc,q))
exact(decisionGradientBoostClassifier(gc,q),decisionGradientBoostClassifier(rgc,q))
doAssert classes(gc)==classes(rgc) and lossHistory(gc)==lossHistory(rgc)
let base=fitGradientBoostClassifier(x,label,nEstimators=0)
exact(predictGradientBoostProba(base,q),predictGradientBoostProba(roundTrip(base),q))
let scores=data([4,2],[4'f32,0,4,0,4,0,4,0])
let cal=fitTemperatureScaling(scores,data([4],[0'f32,0,0,1]))
let rcal=roundTrip(cal)
exact(applyTemperatureScaling(cal,scores),applyTemperatureScaling(rcal,scores))
doAssert cal.temperature==rcal.temperature and cal.beforeNll==rcal.beforeNll

# Every built-in pipeline adapter, including prediction mode flags.
proc testPipeline(f:PersistentEstimatorFactory;target:Tensor;
                  steps:seq[PreprocessSpec];legacy:EstimatorFactory) =
  let spec=persistentPipeline(steps,f)
  let m=fitPipeline(spec,x,target,newRng(42))
  let legacyFit=fitPipeline(pipeline(steps,legacy),x,target,newRng(42))
  doAssert isPersistable(m) and not isPersistable(legacyFit)
  let back=roundTrip(m)
  doAssert isPersistable(back)
  exact(m.predict(q),legacyFit.predict(q))
  exact(m.predict(q),back.predict(q))
  exact(m.transformFeatures(q),back.transformFeatures(q))
  rejects: discard encodeClassicModel(legacyFit)
  rejects: discard back.predict(zeros([2,4]))
testPipeline(persistentLinearEstimator(ridge=0.1),target,@[standardizeStep(),pcaStep(2)],linearEstimator(ridge=0.1))
testPipeline(persistentLogisticEstimator(epochs=15,probabilities=true),binary,@[minMaxStep()],logisticEstimator(epochs=15,probabilities=true))
testPipeline(persistentLogisticEstimator(epochs=15),binary,@[],logisticEstimator(epochs=15))
testPipeline(persistentKNNEstimator(3),label,@[standardizeStep()],knnEstimator(3))
testPipeline(persistentKNNEstimator(2,false),target,@[],knnEstimator(2,false))
testPipeline(persistentTreeEstimator(tkClassify),label,@[],treeEstimator(tkClassify))
testPipeline(persistentForestEstimator(tkRegress,nTrees=4),target,@[standardizeStep()],forestEstimator(tkRegress,nTrees=4))
testPipeline(persistentGaussianNBEstimator(),label,@[],gaussianNBEstimator())
testPipeline(persistentMultinomialNBEstimator(),label,@[minMaxStep()],multinomialNBEstimator())
testPipeline(persistentLinearSVMEstimator(maxEpochs=25),label,@[standardizeStep()],linearSVMEstimator(maxEpochs=25))
testPipeline(persistentKernelSVMEstimator(gamma=0.5),label,@[],kernelSVMEstimator(gamma=0.5))
testPipeline(persistentGradientBoostRegressorEstimator(nEstimators=3),target,@[],gradientBoostRegressorEstimator(nEstimators=3))
testPipeline(persistentGradientBoostClassifierEstimator(nEstimators=3),label,@[minMaxStep()],gradientBoostClassifierEstimator(nEstimators=3))

let pipe=fitPipeline(persistentPipeline([standardizeStep(),pcaStep(2),minMaxStep()],persistentKNNEstimator(1)),
                     x,label,newRng(4))
let pipeBytes=encodeClassicModel(pipe)
let custom=fitPipeline(pipeline([],proc(x,y:Tensor;rng:Rng):PredictFn =
  proc(z:Tensor):Tensor=zeros([z.shape[0],1])),x,label)
rejects: discard encodeClassicModel(custom)
# Persistent factory is also usable in existing cross-validation.
let cv=crossValidatePipeline(persistentPipeline([standardizeStep()],persistentLinearEstimator()),
                             x,target,3,meanSquaredError,seed=5)
doAssert cv.foldScores.len==3

# Hostile envelope checks, including recomputed digest to reach schema checks.
proc replace64(s:var string;offset:int;v:uint64) =
  for i in 0..<8: s[offset+i]=char((v shr (8*i)) and 255)
proc rehash(s:var string) =
  let prefix=s[0..<s.len-64]
  s=prefix & sha256(prefix)
# Golden bytes generated independently in Python with struct.pack("<IIQ"),
# struct.pack("<Iqqffd") and hashlib.sha256, including negative zero.
let golden=LinearRegression(w:data([2,1],[-0.0'f32,1.5]),r2:0.25)
let goldenHex="4e494d434d4c0000010000000100000024000000000000000200000002000000000000000100000000000000000000800000c03f000000000000d03f34653263363662363662376661636237636634633733636638396339616536663634363135663266623637393939323930383535303237333337343865626166"
let goldenWire=parseHexStr(goldenHex)
doAssert encodeClassicModel(golden)==goldenWire
let goldenBack=decodeClassicModel(goldenWire,LinearRegression)
doAssert cast[uint32](goldenBack.w.basePtr[0])==0x80000000'u32
doAssert goldenBack.r2==0.25
let linBytes=encodeClassicModel(linear)
doAssert linBytes[0..<8]=="NIMCML\0\0" and linBytes[8]==char(1) and linBytes[12]==char(1)
rejects: discard decodeClassicModel(linBytes,LogisticRegression)
for n in 0..<linBytes.len:
  rejects: discard decodeClassicModel(linBytes[0..<n],LinearRegression)
rejects: discard decodeClassicModel(linBytes & "extra",LinearRegression)
var corrupt=linBytes
corrupt[40]=char(ord(corrupt[40]) xor 1)
rejects: discard decodeClassicModel(corrupt,LinearRegression)
corrupt=linBytes; corrupt[8]=char(2); rehash(corrupt)
rejects: discard decodeClassicModel(corrupt,LinearRegression)
corrupt=linBytes; replace64(corrupt,16,high(uint64)); rehash(corrupt)
rejects: discard decodeClassicModel(corrupt,LinearRegression)
# Tensor rank starts at 24, first dimension at 28.
corrupt=linBytes; replace64(corrupt,28,high(uint64)); rehash(corrupt)
rejects: discard decodeClassicModel(corrupt,LinearRegression)
corrupt=linBytes; replace64(corrupt,28,uint64(high(int))); rehash(corrupt)
rejects: discard decodeClassicModel(corrupt,LinearRegression)
corrupt=linBytes; corrupt[24]=char(3); rehash(corrupt)
rejects: discard decodeClassicModel(corrupt,LinearRegression)
corrupt=linBytes
# rank/dims: 4+16 bytes; first scalar at 44, set quiet NaN.
corrupt[44]=char(0); corrupt[45]=char(0); corrupt[46]=char(192); corrupt[47]=char(127)
rehash(corrupt)
rejects: discard decodeClassicModel(corrupt,LinearRegression)
corrupt=pipeBytes; replace64(corrupt,24,44); rehash(corrupt)
rejects: discard decodeClassicModel(corrupt,FittedPipeline)
rejects: discard decodeClassicModel(linBytes,LinearRegression,classicLimits(maxBytes=linBytes.len-1))
rejects: discard encodeClassicModel(linear,classicLimits(maxBytes=linBytes.len-1))
rejects: discard encodeClassicModel(forest,classicLimits(maxNodes=1))
rejects: discard decodeClassicModel(encodeClassicModel(forest),RandomForest,classicLimits(maxNodes=1))
rejects: discard decodeClassicModel(pipeBytes,FittedPipeline,classicLimits(maxItems=1))
# Tree branch feature field follows 8+1+8+8+8 metadata + lead bool.
let treeBytes=encodeClassicModel(tree)
corrupt=treeBytes; replace64(corrupt,58,99); rehash(corrupt)
rejects: discard decodeClassicModel(corrupt,DecisionTree)
# A cycle in publicly writable tree nodes is not serialized.
let savedLeft=tree.root.left
tree.root.left=tree.root
rejects: discard encodeClassicModel(tree)
tree.root.left=savedLeft

# Structured fuzz: mutate payload bytes and recompute SHA to exercise
# readers beyond the envelope guard. Accepted mutations must produce the
# same canonical wire bytes; no parser crash, defect or unbounded allocation.
proc fuzz[T](m:T;seed:uint64) =
  let good=encodeClassicModel(m)
  let r=newRng(seed)
  for i in 0..<150:
    var b=good
    let pos=24+int(r.nextU32() mod uint32(good.len-88))
    b[pos]=char(ord(b[pos]) xor (1 shl int(r.nextU32() mod 8)))
    rehash(b)
    try:
      let restored=decodeClassicModel(b,T,classicLimits(maxBytes=1024*1024,maxItems=4096,maxNodes=4096))
      doAssert encodeClassicModel(restored)==b
    except ClassicFormatError: discard
fuzz(linear,1); fuzz(nb,2); fuzz(tree,3); fuzz(svm,4)
fuzz(kernel,5); fuzz(gb,6); fuzz(gc,7); fuzz(pipe,8)
# Strided direct KNN input is serialized in logical order, without aliasing.
let strided=x.transpose.contiguous.transpose
let sk=fitKNN(strided,label,1)
let restoredSK=roundTrip(sk)
exact(knnPredict(sk,q),knnPredict(restoredSK,q))
sk.X.basePtr[0]=100
doAssert restoredSK.X.basePtr[0]!=100
rejects: discard knnPredict(fitKNN(x,full([6,1],1.25),1),q)
# A late budget failure after allocating an earlier tensor must unwind too.
let late=newExecutionContext(threads=1,memoryLimit=64)
withContext(late):
  var rejected=false
  try: discard decodeClassicModel(pipeBytes,FittedPipeline)
  except MemoryLimitError: rejected=true
  doAssert rejected and late.memoryUsed==0
shutdown(late)

# Memory-limit failures leave no charged tensor buffers behind.
let limited=newExecutionContext(threads=1,memoryLimit=16)
withContext(limited):
  var rejected=false
  try: discard decodeClassicModel(pipeBytes,FittedPipeline)
  except MemoryLimitError: rejected=true
  doAssert rejected and limited.memoryUsed==0
shutdown(limited)

# File round trip and atomic failure preserves prior bytes.
let dir=createTempDir("nimml-classic-test-","")
try:
  let path=dir/"model.nimml"
  saveClassicModel(pipe,path)
  doAssert readFile(path)==pipeBytes
  let back=loadClassicModel(path,FittedPipeline)
  exact(back.predict(q),pipe.predict(q))
  gAtomicFailHook=proc(step:string) =
    if step=="classicModel.beforeRename": raise newException(IOError,"injected failure")
  var failed=false
  try: saveClassicModel(linear,path)
  except IOError: failed=true
  finally: gAtomicFailHook=nil
  doAssert failed and readFile(path)==pipeBytes
  var files=0
  for kind,name in walkDir(dir): inc files
  doAssert files==1
  saveClassicModel(linear,path)
  exact(predictLinearRegression(loadClassicModel(path,LinearRegression),q),predictLinearRegression(linear,q))
  rejects: discard loadClassicModel(path,LinearRegression,classicLimits(maxBytes=linBytes.len-1))
finally: removeDir(dir)

# Loaded legacy models must not read beyond their stored feature width.
rejects: discard predictGaussianNB(roundTrip(gnb),zeros([1,4]))
rejects: discard knnPredict(restoredKNN,zeros([1,4]))
rejects: discard predictKMeans(restoredKM,zeros([1,4]))
rejects: discard predictLogisticProba(restoredLog,zeros([1,4]))
rejects: discard predictTree(restoredTree,zeros([1,4]))
rejects: discard predictForest(roundTrip(forest),zeros([1,4]))

echo "classic model persistence: all model/pipeline round trips and hostile inputs passed"
