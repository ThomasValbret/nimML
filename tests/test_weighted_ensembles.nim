## Weighted CART/forest/first-order boosting: contract, edge cases, persistence.
import std/math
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

let x=data([5,1],[0'f32,1,2,3,100])
let y=data([5],[-4'f32,7,7,-4,99])
let w=data([5],[10'f32,1,1,1,0])
let target=data([5],[0'f32,1,3,4,1e30])
let query=data([4,1],[0'f32,1,2,3])
let scale=data([5],[40'f32,4,4,4,0])
let classifier=fitDecisionTree(x,y,tkClassify,maxDepth=1,sampleWeight=w)
doAssert classifier.root.thr==0
close(predictTree(classifier,query),data([4,1],[-4'f32,7,7,7]))
let weightedLeaf=fitDecisionTree(x,y,tkClassify,maxDepth=0,sampleWeight=w)
close(predictTree(weightedLeaf,query),full([4,1],-4))
let tie=fitDecisionTree(data([2,1],[0'f32,1]),data([2],[7'f32,-4]),tkClassify,maxDepth=0,sampleWeight=ones([2]))
close(predictTree(tie,query),full([4,1],-4))
let reg=fitDecisionTree(x,target,tkRegress,maxDepth=1,sampleWeight=w)
doAssert reg.root.thr==1
close(predictTree(reg,query),data([4,1],[1'f32/11,1'f32/11,3.5,3.5]))
let meanTree=fitDecisionTree(x,target,tkRegress,maxDepth=0,sampleWeight=w)
close(predictTree(meanTree,query),full([4,1],8'f32/13))
close(predictTree(fitDecisionTree(x,target,tkRegress,maxDepth=1,sampleWeight=scale),query),predictTree(reg,query),0)
close(predictTree(decodeClassicModel(encodeClassicModel(reg),DecisionTree),query),predictTree(reg,query),0)
# Extreme dynamic range: independent suffix mass must not disappear in subtraction.
let extreme=data([2],[1e30'f32,1e-30])
let xy=data([2,1],[0'f32,1])
let yy=data([2],[0'f32,1])
for kind in [tkRegress,tkClassify]:
  let t=fitDecisionTree(xy,yy,kind,maxDepth=1,sampleWeight=extreme)
  close(predictTree(t,xy),yy.reshape([2,1]),0)
# A negligible extreme target must not erase the separation between
# ordinary targets (anchoring all sums at that first target loses it).
let outlierTree=fitDecisionTree(data([3,1],[0'f32,1,2]),data([3],[1e30'f32,0,1]),tkRegress,
  maxDepth=1,sampleWeight=data([3],[1e-38'f32,1e30,1e30]))
doAssert outlierTree.root.thr==1
close(predictTree(outlierTree,data([2,1],[1'f32,2])),data([2,1],[0'f32,1]))
# Float32-adjacent features and large target offset.
let adjacent=data([2,1],[1'f32,1.0000001192092896'f32])
let large=data([2],[1e8'f32,1e8'f32+8])
close(predictTree(fitDecisionTree(adjacent,large,tkRegress,maxDepth=1,sampleWeight=ones([2])),adjacent),large.reshape([2,1]),0)
# All rows and scalar labels are validated, even with zero mass.
for invalid in [zeros([5]),data([5],[1'f32,1,1,1,-1]),data([5],[1'f32,1,1,1,NaN.float32]),ones([5,2]),ones([4])]:
  rejects: discard fitDecisionTree(x,y,tkClassify,sampleWeight=invalid)
  rejects: discard fitRandomForest(x,y,tkClassify,sampleWeight=invalid)
  rejects: discard fitGradientBoostRegressor(x,target,sampleWeight=invalid)
  rejects: discard fitGradientBoostClassifier(x,y,sampleWeight=invalid)
rejects: discard fitDecisionTree(x,data([5],[0'f32,1,2,3,0.5]),tkClassify,sampleWeight=w)
rejects: discard fitDecisionTree(data([5,1],[0'f32,1,2,3,Inf.float32]),target,tkRegress,sampleWeight=w)
rejects: discard fitDecisionTree(x,data([5],[0'f32,1,2,3,NaN.float32]),tkRegress,sampleWeight=w)
rejects: discard fitGradientBoostClassifier(x,y,sampleWeight=data([5],[1'f32,0,0,0,0]))

# Independent computation from the deterministic uniform bootstrap.
let rf=fitRandomForest(x,target,tkRegress,nTrees=17,maxDepth=0,rng=newRng(42),sampleWeight=w)
let r=newRng(42)
var avg=0.0
for t in rf.trees:
  var total=0.0; var sum=0.0
  for i in 0..<4:
    let j=r.choice(4)
    total+=float64(w.basePtr[j])
    sum+=float64(w.basePtr[j])*float64(target.basePtr[j])
  discard r.nextU32()
  near(t.root.value,sum/total)
  avg+=float64(Scalar(sum/total))/17
close(predictForest(rf,query),full([4,1],Scalar(avg)))
close(predictForest(decodeClassicModel(encodeClassicModel(rf),RandomForest),query),predictForest(rf,query),0)

# First-order boosting: zero-stage weighted means/priors and residual stages.
let baseline=fitGradientBoostRegressor(x,target,nEstimators=0,sampleWeight=w)
close(predictGradientBoostRegressor(baseline,query),full([4,1],8'f32/13))
let boosted=fitGradientBoostRegressor(x,target,nEstimators=20,maxDepth=2,learningRate=0.2,sampleWeight=w)
let h=lossHistory(boosted)
for i in 1..<h.len: doAssert h[i]<=h[i-1]+1e-10
doAssert h[^1]<h[0]*0.001
let cls=fitGradientBoostClassifier(x,y,nEstimators=0,sampleWeight=w)
doAssert classes(cls)== @[-4,7]
let initial=predictGradientBoostProba(cls,query)
near(initial.basePtr[0],11.0/13); near(initial.basePtr[1],2.0/13)
let c=fitGradientBoostClassifier(x,y,nEstimators=12,maxDepth=2,learningRate=0.5,sampleWeight=w)
let ch=lossHistory(c)
for i in 1..<ch.len: doAssert ch[i]<=ch[i-1]+1e-10
close(predictGradientBoostProba(c,query),
      predictGradientBoostProba(decodeClassicModel(encodeClassicModel(c),GradientBoostClassifier),query),0)
close(predictGradientBoostProba(c,query),
      predictGradientBoostProba(fitGradientBoostClassifier(x,y,nEstimators=12,maxDepth=2,learningRate=0.5,sampleWeight=scale),query),0)

# Fitted pipelines: no training weights persisted; fold weights preserved.
let treeSpec=persistentWeightedPipeline([],persistentWeightedTreeEstimator(tkRegress,maxDepth=1))
let p=fitWeightedPipeline(treeSpec,x,target,w)
close(p.predict(query),predictTree(reg,query),0)
close(decodeClassicModel(encodeClassicModel(p),FittedPipeline).predict(query),p.predict(query),0)
let probSpec=weightedPipeline([],weightedGradientBoostProbabilityEstimator(@[-4,7],nEstimators=0))
close(fitWeightedPipeline(probSpec,x,y,w).predict(query),initial,0)
rejects: discard fitWeightedPipeline(weightedPipeline([],weightedGradientBoostProbabilityEstimator(@[-4,7,99])),x,y,w)
for spec in [persistentWeightedPipeline([],persistentWeightedForestEstimator(tkRegress,nTrees=3)),
             persistentWeightedPipeline([],persistentWeightedGradientBoostRegressorEstimator(nEstimators=3)),
             persistentWeightedPipeline([],persistentWeightedGradientBoostClassifierEstimator(nEstimators=3))]:
  let model=fitWeightedPipeline(spec,x,y,w,rng=newRng(123))
  let restored=decodeClassicModel(encodeClassicModel(model),FittedPipeline)
  close(model.predict(query),restored.predict(query),0)

# Evaluation receives train-only features/weights and returns held-out mass.
let folds = @[FoldIndices(train: @[0,1],test: @[2,3,4]),
              FoldIndices(train: @[2,3,4],test: @[0,1])]
let cvSpec=persistentWeightedPipeline([standardizeStep()],persistentWeightedTreeEstimator(tkRegress,maxDepth=0))
let cv=crossValidateWeightedPipeline(cvSpec,x,target,w,folds,weightedMeanAbsoluteError)
near(cv.foldWeights[0],2); near(cv.foldWeights[1],11)
near(cv.foldScores[0],3.5-1.0/11)
near(cv.foldScores[1],(10*3.5+2.5)/11)
let oof=weightedOutOfFoldPredict(cvSpec,x,target,w,folds)
close(oof.predictions,data([5,1],[3.5'f32,3.5,1'f32/11,1'f32/11,1'f32/11]))

# Force parallel feature and forest workloads, compare exact fitted wire bytes.
let bx=empty([240,36]); let by=empty([240]); let bw=empty([240])
for i in 0..<240:
  by.basePtr[i]=Scalar((i*3 mod 17)-8)
  bw.basePtr[i]=Scalar(i mod 7)
  for j in 0..<36: bx.basePtr[i*36+j]=Scalar((j*11+i*13+j*i mod 31) mod 97)
var treeBytes,forestBytes:string
for budget in [1,4]:
  let ctx=newExecutionContext(threads=budget,backend=backendScalar,deterministic=true)
  withContext(ctx):
    let t=fitDecisionTree(bx,by,tkRegress,maxDepth=4,rng=newRng(2),sampleWeight=bw)
    let f=fitRandomForest(bx,by,tkClassify,nTrees=12,maxDepth=4,rng=newRng(2),sampleWeight=bw)
    let tb=encodeClassicModel(t); let fb=encodeClassicModel(f)
    if budget==1: treeBytes=tb; forestBytes=fb
    else: doAssert tb==treeBytes and fb==forestBytes
  shutdown(ctx)
echo "weighted ensembles passed"
