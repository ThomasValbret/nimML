import std/[math,unittest]
import nimml
import nimml/classic/persist_codec

proc matrix(n,d:int;xs:openArray[float32]):Tensor =
  result=empty([n,d])
  doAssert xs.len==result.numel
  for i,v in xs: result.basePtr[i]=v
proc near(a,b:float64;tol=1e-12):bool = abs(a-b)<=tol
proc same(a,b:Tensor):bool =
  if a.shape!=b.shape: return false
  for i in 0..<a.numel:
    if a.basePtr[i]!=b.basePtr[i]: return false
  true

proc balanced(repeats:int):tuple[x,y:Tensor] =
  let n=8*repeats
  result.x=empty([n,5]); result.y=empty([n,1])
  for i in 0..<n:
    let a=(i div 4) mod 2; let b=(i div 2) mod 2; let c=i mod 2
    result.x.basePtr[i*5]=float32(a)
    result.x.basePtr[i*5+1]=float32(a)
    result.x.basePtr[i*5+2]=float32(b)
    result.x.basePtr[i*5+3]=float32(c)
    result.x.basePtr[i*5+4]=7
    result.y.basePtr[i]=float32(20*a+7*b-11)

suite "Mutual information and multivariate feature selection":
  test "exact MI and greedy redundancy: keep complementary bits":
    let (x,y)=balanced(4)
    for mode in [miDiscrete,miQuantile,miUniform]:
      let scores=mutualInformationFeatureScores(x,y,bins=4,binning=mode)
      for f in 0..2: check near(scores[f],ln(2.0))
      check scores[3]==0 and scores[4]==0
      let mi=fitMutualInformationSelector(x,y,2,bins=4,binning=mode)
      check mi.selectedFeatures== @[0,1]
      let m=fitMrmrSelector(x,y,2,bins=4,binning=mode)
      check m.selectedFeatures== @[0,2]
      check m.featureScores==scores
      check m.selectorKind==fsMRMRClassification
      check fitMrmrSelector(x,y,2,bins=4,binning=mode,redundancyWeight=0).selectedFeatures==mi.selectedFeatures
      check fitMrmrSelector(x,y,1,bins=4,binning=mode).selectedFeatures== @[0]
  test "nonlinear relationship missed by Pearson; high entropy and regression":
    let x=matrix(8,2,[-4'f32,7,-3,7,-2,7,-1,7,1,7,2,7,3,7,4,7])
    let y=matrix(8,1,[16'f32,9,4,1,1,4,9,16])
    check near(regressionFeatureScores(x,y)[0],0)
    let m=fitMutualInformationSelector(x,y,1,target=miRegression,bins=8,binning=miDiscrete)
    check near(m.featureScores[0],ln(4.0))
    check m.featureScores[1]==0
    check m.selectedFeatures== @[0]
    let saved=decodeClassicModel(encodeClassicModel(m),FeatureSelector)
    check saved.featureScores==m.featureScores
    check saved.selectorKind==fsMIRegression
  test "quantile ties, row permutation and offsets":
    let x=matrix(8,1,[0'f32,0,0,0,1,1,2,3])
    let y=matrix(8,1,[0'f32,0,0,0,1,1,2,3])
    let score=mutualInformationFeatureScores(x,y,bins=4)[0]
    # The first four tied values remain together. Midranks: 1,2,3,3.
    let expected= -(0.5*ln(0.5)+2.0*0.25*ln(0.25))
    check near(score,expected)
    let perm=matrix(8,1,[24'f32,0,8,0,0,16,8,0])
    let labels=matrix(8,1,[3'f32,0,1,0,0,2,1,0])
    check near(mutualInformationFeatureScores(perm,labels,bins=4)[0],score)
    let offset=matrix(8,1,[1e8'f32,1e8'f32,1e8'f32,1e8'f32,1e8'f32+8,1e8'f32+8,1e8'f32+16,1e8'f32+24])
    check near(mutualInformationFeatureScores(offset,y,bins=4)[0],score)
  test "equal width extreme F32, noncontiguous input, constant target":
    let x=matrix(2,4,[-3e38'f32,-2e38,2e38,3e38,7,7,7,7]).transpose
    let y=matrix(4,1,[-10'f32,-10,20,20])
    let scores=mutualInformationFeatureScores(x,y,bins=2,binning=miUniform)
    check near(scores[0],ln(2.0)); check scores[1]==0
    let constant=matrix(4,1,[99'f32,99,99,99])
    check mutualInformationFeatureScores(x,constant)== @[0.0,0.0]
    check fitMrmrSelector(x,constant,1).selectedFeatures== @[0]
  test "persistent pipeline selects on fit only and keeps original query columns":
    let (x,y)=balanced(4)
    let p=fitPipeline(persistentPipeline([mrmrStep(2,bins=4,binning=miDiscrete)],persistentLinearEstimator()),x,y)
    let query=matrix(2,5,[4'f32,999,3,-999,0,7,-999,2,0,7])
    let z=p.transformFeatures(query)
    check same(z,matrix(2,2,[4'f32,3,7,2]))
    check near(p.predict(query).basePtr[0],90,1e-4)
    let restored=decodeClassicModel(encodeClassicModel(p),FittedPipeline)
    check same(p.predict(query),restored.predict(query))
    check same(restored.transformFeatures(query),z)
    let m=fitMrmrSelector(x,y,2,bins=4,binning=miDiscrete)
    check same(decodeClassicModel(encodeClassicModel(m),FeatureSelector).selectFeatures(query),z)
    check m.selectFeatures(empty([0,5])).shape== @[0,2]
    let p2=fitPipeline(pipeline([mutualInformationStep(1,bins=4,binning=miDiscrete)],linearEstimator()),x,y)
    check p2.transformFeatures(query).shape== @[2,1]
  test "reject invalid data, bounds, cardinality and malformed state":
    let (x,y)=balanced(1)
    expect ValueError: discard fitMrmrSelector(x,y,0)
    expect ValueError: discard fitMrmrSelector(x,y,6)
    expect ValueError: discard fitMrmrSelector(x,y,2,bins=1)
    expect ValueError: discard fitMrmrSelector(x,y,2,bins=257)
    expect ValueError: discard fitMrmrSelector(x,y,2,redundancyWeight=NaN)
    expect ValueError: discard fitMrmrSelector(x,y,2,redundancyWeight= -1)
    expect ValueError: discard fitMrmrSelector(x,y,2,maxClasses=3)
    expect ValueError: discard fitMrmrSelector(x,y,2,maxWork=1)
    expect ValueError: discard fitMrmrSelector(x,y,2,maxBytes=1)
    expect ValueError: discard fitMrmrSelector(x,empty([8,2]),2)
    expect ValueError: discard mutualInformationFeatureScores(x,matrix(8,1,[0'f32,1,2,3,4,5,6,0.5]))
    expect ValueError: discard mutualInformationFeatureScores(matrix(8,1,[1'f32,2,3,4,5,6,7,8]),y,bins=4,binning=miDiscrete)
    expect ValueError: discard mutualInformationFeatureScores(x,matrix(8,1,[0'f32,1,2,3,4,5,6,7]),target=miRegression,bins=4,binning=miDiscrete)
    var w=beginClassicWrite(cmFeatureSelector,classicLimits())
    w.putU32(uint32(ord(fsMIClassification))); w.putInt(1); w.putCount(1)
    w.putInt(0); w.putSeq64(@[100.0])
    expect ClassicFormatError: discard decodeClassicModel(finishClassicWrite(move(w)),FeatureSelector)
  test "one versus four threads, exact scores and selection":
    let (x,y)=balanced(4096)
    let a=newExecutionContext(threads=1,backend=backendScalar,deterministic=true)
    let b=newExecutionContext(threads=4,backend=backendAuto,deterministic=true)
    var first,second:FeatureSelector
    withContext(a): first=fitMrmrSelector(x,y,3,bins=4)
    withContext(b): second=fitMrmrSelector(x,y,3,bins=4)
    check first.featureScores==second.featureScores
    check first.selectedFeatures==second.selectedFeatures
    check encodeClassicModel(first)==encodeClassicModel(second)
    shutdown(a); shutdown(b)
