import std/[math,unittest]
import nimml
import nimml/classic/persist_codec

proc matrix(n,d:int;xs:openArray[float32]):Tensor =
  result=empty([n,d])
  doAssert xs.len==result.numel
  for i,v in xs: result.basePtr[i]=v
proc near(a,b:float64;tol=1e-10):bool = abs(a-b)<=tol

suite "Anomaly and feature selection":
  test "isolation path correction, constant/duplicate data, deterministic seed":
    let x=matrix(4,1,[3'f32,3,3,3])
    let m=fitIsolationForest(x,nTrees=12,maxSamples=4,seed=8)
    for s in m.isolationScores(x): check near(s,0.5)
    let pair=matrix(2,1,[0'f32,99])
    for s in fitIsolationForest(pair,nTrees=3).isolationScores(pair): check near(s,0.5)
    let t=empty([101,2])
    for i in 0..<100:
      t.basePtr[2*i]=float32(i mod 10)/10
      t.basePtr[2*i+1]=float32(i div 10)/10
    t.basePtr[200]=20; t.basePtr[201]=20
    let fit=fitIsolationForest(t,64,64,42)
    let scores=fit.isolationScores(t)
    check scores[100]>scores[55]+0.2
    for v in scores: check v>0 and v<=1
    let restored=decodeClassicModel(encodeClassicModel(fit),IsolationForest)
    check restored.isolationScores(t)==scores
    check fitIsolationForest(t,64,64,42).isolationScores(t)==scores
    check restored.isolationScores(empty([0,2])).len==0
    check near(anomalyThreshold([0.0,1,2,3,4],0.25),3)
    check anomalyFlags([1.0,2,2,3],2)== @[false,false,false,true]
  test "LOF train excludes self, novelty includes fitted matches; tie and ownership":
    let x=matrix(4,1,[0'f32,1,3,10])
    let m=fitLocalOutlierFactor(x,1)
    let train=m.lofTrainingScores
    for i,v in [1.0,1,2,3.5]: check near(train[i],v,4e-10)
    check near(m.lofScores(matrix(1,1,[10'f32]))[0],1)
    let restored=decodeClassicModel(encodeClassicModel(m),LocalOutlierFactor)
    check restored.lofTrainingScores==train
    check restored.lofScores(x)==m.lofScores(x)
    let q=matrix(1,1,[8'f32]); let previous=m.lofScores(q)
    x.basePtr[3]=100
    check m.lofScores(q)==previous
    let dup=fitLocalOutlierFactor(matrix(4,1,[2'f32,2,2,2]),2)
    for v in dup.lofTrainingScores: check v==1
    check dup.lofScores(empty([0,1])).len==0
    # In query 1 both 0 and 2 equally close. Original index wins.
    let tied=fitLocalOutlierFactor(matrix(4,1,[0'f32,2,2.1,10]),1)
    check near(tied.lofScores(matrix(1,1,[1'f32]))[0],1)
    let strided=matrix(2,4,[0'f32,1,3,10,0,0,0,0]).transpose
    for i,v in train: check near(fitLocalOutlierFactor(strided,1).lofTrainingScores[i],v)
  test "feature relevance, constants, tie order, strided input and fitted state":
    let x=matrix(4,4,[0'f32,0,1,7, 1,1,0,7, 2,2,0,7, 3,3,1,7])
    let y=matrix(4,1,[0'f32,1,2,3])
    let labels=matrix(4,1,[-9'f32,-9,45,45])
    let variance=fitVarianceSelector(x,0.5)
    check variance.selectedFeatures== @[0,1]
    check near(variance.featureScores[0],1.25)
    let reg=fitRegressionSelector(x,y,1)
    check reg.selectedFeatures== @[0]
    check near(reg.featureScores[0],1)
    check near(reg.featureScores[2],0)
    check near(reg.featureScores[3],0)
    let clf=fitClassificationSelector(x,labels,2)
    check clf.selectedFeatures== @[0,1]
    check near(clf.featureScores[0],0.8)
    check near(clf.featureScores[2],0)
    let restored=decodeClassicModel(encodeClassicModel(clf),FeatureSelector)
    check restored.selectedFeatures==clf.selectedFeatures
    check restored.featureScores==clf.featureScores
    let selected=restored.selectFeatures(x)
    check selected.shape== @[4,2]
    for i in 0..<4: check selected.basePtr[2*i]==float32(i)
    let st=matrix(4,4,[0'f32,1,2,3,0,1,2,3,1,0,0,1,7,7,7,7]).transpose
    check fitRegressionSelector(st,y,1).featureScores==reg.featureScores
    let wide=matrix(4,1,[1e8'f32,1e8'f32+8,1e8'f32+16,1e8'f32+24])
    check near(varianceFeatureScores(wide)[0],80)
    check near(regressionFeatureScores(wide,y)[0],1)
    check selected.shape== @[4,2]
    check restored.selectFeatures(empty([0,4])).shape== @[0,2]
    var ids=restored.selectedFeatures; ids[0]=99
    check restored.selectedFeatures== @[0,1]
  test "supervised selector fitted only on train, persistent pipelines":
    let x=matrix(5,2,[0'f32,4,1,0,2,3,3,1,4,9])
    let y=matrix(5,1,[0'f32,2,4,6,8])
    let spec=persistentPipeline([varianceSelectorStep(),regressionSelectorStep(1)],persistentLinearEstimator())
    let p=fitPipeline(spec,x,y)
    let q=matrix(2,2,[10'f32,999,20,-999])
    let pred=p.predict(q)
    check near(pred.basePtr[0],20,1e-4)
    check near(pred.basePtr[1],40,1e-4)
    let saved=decodeClassicModel(encodeClassicModel(p),FittedPipeline)
    let pred2=saved.predict(q)
    for i in 0..<2: check pred.basePtr[i]==pred2.basePtr[i]
    check saved.transformFeatures(q).shape== @[2,1]
    let classification=pipeline([classificationSelectorStep(1)],treeEstimator(tkClassify))
    let label=matrix(5,1,[0'f32,0,1,1,1])
    check fitPipeline(classification,x,label).transformFeatures(q).shape== @[2,1]
  test "validation and malformed model artifacts":
    let x=matrix(3,1,[0'f32,1,2])
    expect ValueError: discard fitIsolationForest(x,nTrees=0)
    expect ValueError: discard fitIsolationForest(x,maxNodes=1)
    expect ValueError: discard fitIsolationForest(x,maxFitWork=1)
    expect ValueError: discard fitIsolationForest(x).isolationScores(x,maxWork=1)
    expect ValueError: discard fitLocalOutlierFactor(x,k=3)
    expect ValueError: discard fitLocalOutlierFactor(x,k=1,maxDistancePairs=8)
    expect ValueError: discard fitLocalOutlierFactor(x,k=1,maxNeighborBytes=1)
    expect ValueError: discard fitLocalOutlierFactor(x,k=1).lofScores(x,maxDistancePairs=8)
    expect ValueError: discard fitVarianceSelector(x,Inf)
    expect ValueError: discard fitVarianceSelector(x,10)
    expect ValueError: discard fitRegressionSelector(x,x,2)
    expect ValueError: discard classificationFeatureScores(x,matrix(3,1,[0'f32,1.5,2]))
    expect ValueError: discard fitIsolationForest(matrix(2,1,[0'f32,NaN.float32]))
    expect ValueError: discard anomalyThreshold([1.0,2],0)
    expect ValueError: discard anomalyFlags([Inf],1)
    expect ClassicFormatError: discard encodeClassicModel(default(IsolationForest))
    expect ClassicFormatError: discard encodeClassicModel(default(LocalOutlierFactor))
    expect ClassicFormatError: discard encodeClassicModel(default(FeatureSelector))
    var w=beginClassicWrite(cmIsolationForest,classicLimits())
    w.putInt(1); w.putInt(2); w.putInt(1); w.putCount(1); w.putCount(1)
    w.putInt(0); w.putInt(0); w.putInt(0); w.putInt(2); w.putF64(0)
    expect ClassicFormatError: discard decodeClassicModel(finishClassicWrite(move(w)),IsolationForest)
  test "thread budgets preserve exact results":
    let x=empty([320,8]); let y=empty([320,1])
    for i in 0..<320:
      for f in 0..<8: x.basePtr[i*8+f]=float32((i*(f+1)+f*f) mod 499)/499
      y.basePtr[i]=float32(i mod 7)
    let one=newExecutionContext(threads=1,backend=backendScalar,deterministic=true)
    let four=newExecutionContext(threads=4,backend=backendAuto,deterministic=true)
    var a:IsolationForest; var b:LocalOutlierFactor; var scores,lof,features:seq[float64]
    withContext(one):
      a=fitIsolationForest(x,64,128,123)
      scores=a.isolationScores(x)
      b=fitLocalOutlierFactor(x,8)
      lof=b.lofScores(x)
      features=classificationFeatureScores(x,y)
    withContext(four):
      let a4=fitIsolationForest(x,64,128,123)
      let b4=fitLocalOutlierFactor(x,8)
      check encodeClassicModel(a4)==encodeClassicModel(a)
      check encodeClassicModel(b4)==encodeClassicModel(b)
      check a4.isolationScores(x)==scores
      check b4.lofScores(x)==lof
      check classificationFeatureScores(x,y)==features
    shutdown(one); shutdown(four)
