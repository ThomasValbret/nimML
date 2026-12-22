## Independent oracle cases for sparse algebra, metrics, folds, and pipeline.
import std/[math,sets,tables]
import nimml

proc data(shape:openArray[int];v:openArray[float32]):Tensor =
  result=empty(shape)
  doAssert result.numel==v.len
  for i,x in v: result.basePtr[i]=x
proc near(a,b:float64;tol=1e-6) =
  doAssert abs(a-b)<=tol, $a & " != " & $b
proc close(a,b:Tensor;tol=1e-6) =
  doAssert a.shape==b.shape
  let a=a.contiguous; let b=b.contiguous
  for i in 0..<a.numel: near(a.basePtr[i],b.basePtr[i],tol)
template rejects(body:untyped) =
  block:
    var rejected=false
    try: body
    except ValueError: rejected=true
    doAssert rejected

# ---------------- validation: imbalanced and uncommon signed class IDs
let labels=data([11,1],[9'f32,9,9,9,9,9,9,-3,-3,-3,42])
let folds=stratifiedFoldIndices(labels,4,newRng(44))
let foldsAgain=stratifiedFoldIndices(labels,4,newRng(44))
doAssert folds==foldsAgain
var coverage=initHashSet[int]()
var counts=initTable[int,seq[int]]()
for f,split in folds:
  doAssert split.test.len in [2,3]
  doAssert split.train.len+split.test.len==11
  let train=toHashSet(split.train)
  for i in split.test:
    doAssert i notin train and i notin coverage
    coverage.incl(i)
    let c=int(labels.basePtr[i])
    if c notin counts: counts[c]=newSeq[int](4)
    inc counts[c][f]
doAssert coverage.len==11
for _,c in counts: doAssert max(c)-min(c)<=1
let groups=data([11],[1'f32,1,1,2,2,3,3,3,4,5,5])
let gf=groupedFoldIndices(groups,3,newRng(18))
doAssert gf==groupedFoldIndices(groups,3,newRng(18))
var groupOwner=initTable[int,int]()
coverage.clear()
for f,split in gf:
  for i in split.test:
    doAssert i notin coverage
    coverage.incl(i)
    let c=int(groups.basePtr[i])
    if c in groupOwner: doAssert groupOwner[c]==f
    else: groupOwner[c]=f
doAssert coverage.len==11 and groupOwner.len==5
rejects: discard groupedFoldIndices(groups,6)
rejects: discard stratifiedFoldIndices(data([2],[1'f32,1.5]),2)
rejects: discard stratifiedFoldIndices(labels,12)
let ds=tensorDataset(zeros([11,2]),labels)
var dsCoverage=0
for (train,test) in stratifiedKFoldSplits(ds,4,newRng(44)):
  doAssert train.parent==ds and test.parent==ds
  dsCoverage+=test.len
doAssert dsCoverage==11

# ---------------- metrics: analytic values, ties, global streaming RMSE
let truth=data([4,1],[0'f32,1,0,1])
let scores=data([4],[0.2'f32,0.8,0.8,0.9])
near(rocAuc(scores,truth),0.875)
near(averagePrecision(scores,truth),5.0/6.0)
near(rocAuc(full([4],1),truth),0.5)
near(averagePrecision(full([4],1),truth),0.5)
near(binaryLogLoss(full([4],0.5),truth),ln(2.0))
near(binaryLogLoss(truth,truth),0.0,1e-12)
rejects: discard rocAuc(scores,zeros([4]))
rejects: discard averagePrecision(scores,zeros([4]))
rejects: discard binaryLogLoss(full([4],1.2),truth)
rejects: discard rocAuc(scores,data([4],[0'f32,1,2,1]))
let predIds=data([4],[-3'f32,-3,9,9]); let trueIds=data([4,1],[-3'f32,-3,-3,9])
near(labelAccuracy(predIds,trueIds),0.75)
near(balancedAccuracy(predIds,trueIds),5.0/6.0)
let reg=data([4,1],[0'f32,1,2,3]); let actual=data([4,1],[0'f32,1,2,7])
near(meanAbsoluteError(reg,actual),1)
near(meanSquaredError(reg,actual),4)
near(rootMeanSquaredError(reg,actual),2)
let metric:Metric=metricRMSE()
metric.update(reg.slice(0,0,3),actual.slice(0,0,3),3)
metric.update(reg.slice(0,3,4),actual.slice(0,3,4),1)
near(metric.result,2)
metric.reset(); near(metric.result,0)
rejects: discard meanSquaredError(reg,actual.reshape([4]))

# ---------------- pipeline fit and inference ownership
let features=data([6,2],[0'f32,10,1,12,2,14,3,16,4,18,5,20])
let targets=data([6],[1'f32,3,5,7,9,11])
let spec=pipeline([standardizeStep(),pcaStep(1)],linearEstimator())
let fitted=fitPipeline(spec,features,targets)
close(fitted.predict(features),targets.reshape([6,1]),2e-5)
doAssert fitted.transformFeatures(features).shape== @[6,1]
let cv=crossValidatePipeline(spec,features,targets,3,meanSquaredError,seed=5)
doAssert cv.foldScores.len==3 and cv.foldSizes== @[2,2,2]
near(cv.mean,0,1e-8)
doAssert cv==crossValidatePipeline(spec,features,targets,3,meanSquaredError,seed=5)
# Independent leak oracle: means must reflect *only* fold train samples.
let leakX=data([6,1],[0'f32,1,2,100,101,102])
let leakY=zeros([6,1])
var fittedMeans:seq[float64]
let probe:EstimatorFactory=proc(x,y:Tensor;rng:Rng):PredictFn =
  var sum=0.0
  for i in 0..<x.numel: sum+=float64(x.basePtr[i])
  fittedMeans.add(sum/float64(x.numel))
  result=proc(z:Tensor):Tensor=z
let leakSpec=pipeline([standardizeStep()],probe)
let leakCV=crossValidatePipeline(leakSpec,leakX,leakY,2,meanSquaredError,shuffle=false)
for v in fittedMeans: near(v,0,1e-6)
# Train mean 101 or 1, standard deviation sqrt(2/3).
# Test mean deviation is +/-100, MSE=15001 in normalized coordinates.
near(leakCV.mean,15001,0.01)
var bad = @[FoldIndices(train: @[0,1,2],test: @[0,1,2]),
          FoldIndices(train: @[0,1,2],test: @[3,4,5])]
rejects: discard crossValidatePipeline(leakSpec,leakX,leakY,bad,meanSquaredError)
let knnX=data([2,1],[0'f32,10]); let knnY=data([2],[0'f32,1])
let ownedModel=fitPipeline(pipeline([],knnEstimator(1)),knnX,knnY)
knnX.basePtr[0]=100
knnY.basePtr[0]=99
close(ownedModel.predict(data([1,1],[0'f32])),data([1,1],[0'f32]))
rejects: discard fitted.predict(zeros([1,3]))
# classifier adapters use class IDs, not probability threshold.
let cx=data([8,2],[1'f32,0,2,0,3,0,4,0,0,1,0,2,0,3,0,4])
let cy=data([8],[3'f32,3,3,3,7,7,7,7])
let nbSpec=pipeline([],multinomialNBEstimator())
let nc=crossValidatePipeline(nbSpec,cx,cy,4,labelAccuracy,mode=cvStratified,seed=10)
near(nc.mean,1)
let treeCV=crossValidatePipeline(pipeline([],treeEstimator(tkClassify)),cx,cy,4,labelAccuracy,mode=cvStratified,seed=10)
near(treeCV.mean,1)

# ---------------- sparse canonicalization and independent dense oracle
let dense=data([4,5],[1'f32,0,2,0,0,0,0,0,0,0,3,0,0,-1,0,0,0,4,0,5])
let csr=toCSR(dense)
doAssert csr.shape== @[4,5] and csr.nnz==6
close(csr.toDense,dense)
close(transposeCSR(csr).toDense,dense.transpose)
close(transposeCSR(transposeCSR(csr)).toDense,dense)
close(toCSR(dense.transpose).toDense,dense.transpose)
let coo=csrFromCOO(2,3,[(1,2,3'f32),(0,1,4'f32),(0,1,-4'f32),(1,2,2'f32)])
doAssert coo.nnz==1
close(toDense(coo),data([2,3],[0'f32,0,0,0,0,5]))
rejects: discard csrMatrix(1,2,[0,2],[1,1],[1'f32,2])
rejects: discard csrMatrix(1,2,[0,2],[0,2],[1'f32,2])
rejects: discard csrMatrix(1,2,[0,1],[0],[0'f32])
rejects: discard csrMatrix(2,1,[0,2,1],[0],[1'f32])
rejects: discard csrFromCOO(1,1,[(0,1,1'f32)])
rejects: discard csrMatmul(csr,zeros([4,2]))
let vector=data([5],[1'f32,2,3,4,5])
close(csrMatmul(csr,vector),data([4],[7'f32,0,-1,37]))
let matrix=data([5,2],[1'f32,2,3,4,5,6,7,8,9,10])
let denseRef=zeros([4,2]); matmul(denseRef,dense,matrix)
close(csrMatmul(csr,matrix),denseRef)
close(csrMatmul(csr,matrix.transpose.transpose),denseRef)
doAssert csrMatmul(toCSR(zeros([0,5])),matrix).shape== @[0,2]
close(csrMatmul(toCSR(zeros([3,0])),zeros([0,2])),zeros([3,2]))
doAssert toDense(transposeCSR(toCSR(zeros([0,3])))).shape== @[3,0]

# ---------------- exact multinomial oracle and multithread parity
let m=fitMultinomialNB(toCSR(cx),cy)
doAssert m.classes== @[3,7]
close(predictMultinomialNB(m,cx),cy.reshape([8,1]))
let proba=predictMultinomialProba(m,data([3,2],[1'f32,0,0,1,0,0]))
# prior=1/2, class counts (10,0)/(0,10), alpha=1 -> probabilities (11/12,1/12).
near(proba.basePtr[0],11.0/12.0); near(proba.basePtr[1],1.0/12.0)
near(proba.basePtr[2],1.0/12.0); near(proba.basePtr[3],11.0/12.0)
near(proba.basePtr[4],0.5); near(proba.basePtr[5],0.5)
let huge=fitMultinomialNB(cx,cy,1e300)
close(predictMultinomialProba(huge,zeros([1,2])),data([1,2],[0.5'f32,0.5]))
rejects: discard fitMultinomialNB(dense,zeros([4,1]))
rejects: discard predictMultinomialNB(m,data([1,2],[-1'f32,2]))
rejects: discard fitMultinomialNB(cx,cy,0)
# A larger workload actually crosses the pool's work threshold.
let big=zeros([512,128])
for r in 0..<512:
  for j in 0..<16: big.basePtr[r*128+(r*7+j*3) mod 128]=Scalar((j mod 5)+1)
let sparseBig=toCSR(big)
let rhs=full([128,16],0.25)
let expected=zeros([512,16]); matmul(expected,big,rhs)
let mono=newExecutionContext(threads=1,backend=backendScalar,deterministic=true)
let multi=newExecutionContext(threads=4,backend=backendAuto,deterministic=true)
var one,many:Tensor
withContext(mono): one=csrMatmul(sparseBig,rhs)
withContext(multi): many=csrMatmul(sparseBig,rhs)
close(one,many,0)
close(one,expected,0)
let textRows=full([20000,2],1)
let textCsr=toCSR(textRows)
var probs1,probs4:Tensor
withContext(mono): probs1=predictMultinomialProba(m,textCsr)
withContext(multi): probs4=predictMultinomialProba(m,textCsr)
close(probs1,probs4,0)
shutdown(mono); shutdown(multi)
echo "classic workflow, ranking, CSR and multinomial Bayes oracles OK"

# Matrix fast path has exactly the same fit/application as the Dataset API.
let mx=data([3,3],[100000000'f32,0,-2,100000008,0,4,100000016,0,8]).transpose
let mds=tensorDataset(mx,zeros([3,1]))
let s1=fitStandardize(mds); let s2=fitStandardizeMatrix(mx)
close(s1.mean,s2.mean,0); close(s1.std,s2.std,0)
close(applyStandardize(mx,s1),applyStandardize(mx,s2),0)
let mm1=fitMinMax(mds); let mm2=fitMinMaxMatrix(mx)
close(mm1.lo,mm2.lo,0); close(mm1.hi,mm2.hi,0)
close(applyMinMax(mx,mm1),applyMinMax(mx,mm2),0)
let bounded=newExecutionContext(threads=1,memoryLimit=2048)
withContext(bounded):
  block:
    let tiny=toCSR(dense)
    doAssert bounded.memoryUsed>=tiny.storageBytes
  doAssert bounded.memoryUsed==0
  var limited=false
  try: discard toCSR(big)
  except MemoryLimitError: limited=true
  doAssert limited and bounded.memoryUsed==0
shutdown(bounded)
echo "matrix transform parity and CSR memory accounting OK"
let realRhs=empty([16,128])
let rr=newRng(439)
for i in 0..<realRhs.numel: realRhs.basePtr[i]=rr.nextF32()-0.5'f32
let strided=realRhs.transpose
let got=csrMatmul(sparseBig,strided)
for r in 0..<sparseBig.rows:
  for j in 0..<16:
    var s=0.0
    for i in sparseBig.rowStart(r)..<sparseBig.rowEnd(r):
      s+=float64(sparseBig.valueAt(i))*float64(realRhs.basePtr[j*128+sparseBig.columnAt(i)])
    near(got.basePtr[r*16+j],Scalar(s),0)
let rankN=101
let rankScores=empty([rankN]); let rankTruth=empty([rankN])
let rankRng=newRng(12)
for i in 0..<rankN:
  rankScores.basePtr[i]=Scalar(rankRng.nextU32() mod 8)
  rankTruth.basePtr[i]=Scalar(i mod 2)
var wins=0.0; var pairs=0
for i in 0..<rankN:
  if rankTruth.basePtr[i]==1:
    for j in 0..<rankN:
      if rankTruth.basePtr[j]==0:
        inc pairs
        if rankScores.basePtr[i]>rankScores.basePtr[j]: wins+=1
        elif rankScores.basePtr[i]==rankScores.basePtr[j]: wins+=0.5
near(rocAuc(rankScores,rankTruth),wins/float64(pairs),1e-14)
echo "ordered multi-RHS products and pairwise rank oracle OK"

# Lot 36: dense and CSR custom predictors share a nonempty output-width contract.
block pipelineOutputContract:
  let badDense:EstimatorFactory=proc(x,y:Tensor;rng:Rng):PredictFn =
    result=proc(z:Tensor):Tensor=zeros([z.shape[0],0])
  let badSparse:SparseEstimatorFactory=proc(x:CsrMatrix;y,w:Tensor;rng:Rng):SparsePredictFn =
    result=proc(z:CsrMatrix):Tensor=zeros([z.rows,0])
  let dm=fitPipeline(pipeline([],badDense),features,targets)
  let sm=fitSparsePipeline(sparsePipeline([],sparseCustomEstimator(badSparse)),toCSR(features),targets)
  rejects: discard dm.predict(features)
  rejects: discard sm.predict(toCSR(features))
  doAssert fitted.pipelineInputWidth==2 and fitted.pipelineFeatureWidth==1
  doAssert sm.pipelineInputWidth==2 and sm.pipelineFeatureWidth==2

# The declared vocabulary must survive a weighted training fold missing a class.
block fixedWeightedVocabulary:
  let x=data([4,2],[1'f32,0,2,0,0,1,0,2])
  let y=data([4],[-3'f32,-3,7,7])
  let w=ones([4])
  let ids= @[-3,7,42]
  let denseNB=weightedPipeline([],weightedIncrementalMultinomialNBEstimator(probabilities=true,classOrder=ids))
  let denseG=weightedPipeline([],weightedIncrementalGaussianNBEstimator(probabilities=true,classOrder=ids))
  let persistNB=persistentWeightedPipeline([],persistentWeightedIncrementalMultinomialNBEstimator(probabilities=true,classOrder=ids))
  let persistG=persistentWeightedPipeline([],persistentWeightedIncrementalGaussianNBEstimator(probabilities=true,classOrder=ids))
  let sparseNB=sparsePipeline([],sparseIncrementalMultinomialNBEstimator(probabilities=true,classOrder=ids))
  let a=fitWeightedPipeline(denseNB,x,y,w).predict(x)
  let b=fitWeightedPipeline(denseG,x,y,w).predict(x)
  let c=decodeClassicModel(encodeClassicModel(fitWeightedPipeline(persistNB,x,y,w)),FittedPipeline).predict(x)
  let d=decodeClassicModel(encodeClassicModel(fitWeightedPipeline(persistG,x,y,w)),FittedPipeline).predict(x)
  let e=decodeClassicModel(encodeClassicModel(fitSparsePipeline(sparseNB,toCSR(x),y,w)),FittedSparsePipeline).predict(toCSR(x))
  close(a,c,0); close(b,d,0); close(a,e,0)
  for probs in [a,b,c,d,e]:
    doAssert probs.shape== @[4,3]
    for i in 0..<4: near(probs[i,2],0,0)
