import std/[math,unittest]
import nimml
import nimml/classic/persist_codec

proc matrix(n,d:int;values:openArray[float32]):Tensor =
  result=empty([n,d])
  doAssert values.len==result.numel
  for i,v in values: result.basePtr[i]=v
proc near(a,b:float64;tol=1e-8):bool = abs(a-b)<=tol*max(1.0,abs(b))

suite "Regularized regression and embedded selection":
  test "orthogonal analytic Lasso, Elastic Net, ridge and unpenalized intercept":
    let x=matrix(4,3,[-1'f32,-1,5, -1,1,5, 1,-1,5, 1,1,5])
    let y=matrix(4,1,[6.75'f32,7.25,12.75,13.25])
    let m=fitLasso(x,y,alpha=0.5,tolerance=1e-12)
    check m.regularizedConverged
    check m.regularizedSelectedFeatures== @[0]
    check near(m.regularizedCoefficients[0],2.5)
    check m.regularizedCoefficients[1]==0
    check m.regularizedCoefficients[2]==0
    check near(m.regularizedIntercept,10)
    check near(m.regularizedObjective,1.40625)
    check m.regularizedKktViolation<1e-10
    let en=fitElasticNet(x,y,alpha=0.5,l1Ratio=0.5,tolerance=1e-12)
    check en.regularizedConverged
    check near(en.regularizedCoefficients[0],2.2)
    check en.regularizedCoefficients[1]==0
    let ridge=fitElasticNet(x,y,alpha=0.5,l1Ratio=0.0,tolerance=1e-12)
    check ridge.regularizedConverged
    check near(ridge.regularizedCoefficients[0],2)
    check near(ridge.regularizedCoefficients[1],1.0/6)
    check ridge.regularizedCoefficients[2]==0
    let pred=m.regularizedPredict(x)
    check pred.basePtr[0]==7.5'f32
    check pred.basePtr[3]==12.5'f32
  test "no intercept, constant target and all-zero solution":
    let x=matrix(2,1,[1'f32,1]); let y=matrix(2,1,[4'f32,4])
    let m=fitLasso(x,y,alpha=1,fitIntercept=false)
    check m.regularizedConverged
    check near(m.regularizedCoefficients[0],3)
    check m.regularizedIntercept==0
    let c=fitLasso(x,y,alpha=1)
    check c.regularizedConverged
    check c.regularizedSelectedFeatures.len==0
    check c.regularizedPredict(x).basePtr[0]==4
    expect ValueError: discard fitLassoSelector(x,y)
    let restored=decodeClassicModel(encodeClassicModel(m),RegularizedRegression)
    check restored.regularizedIntercept==0
    check encodeClassicModel(m)==encodeClassicModel(restored)
  test "FP64 centering and rank-one targets with large offsets":
    let x=matrix(4,1,[100000000'f32,100000008,100000016,100000024])
    let y=matrix(4,1,[100000000'f32,100000016,100000032,100000048]).reshape([4])
    let m=fitElasticNet(x,y,alpha=0.001,l1Ratio=1,tolerance=1e-10)
    check m.regularizedConverged
    check near(m.regularizedCoefficients[0],2-0.001/80)
    for i in 0..<4: check m.regularizedPredict(x).basePtr[i]==y.basePtr[i]
  test "selector uses nonzero coefficients, stable cap and train-only pipeline":
    let x=matrix(4,3,[-1'f32,-1,5, -1,1,5, 1,-1,5, 1,1,5])
    let y=matrix(4,1,[5'f32,9,11,15])
    let s=fitLassoSelector(x,y,alpha=0.5,maxFeatures=1)
    check s.selectorKind==fsElasticNetRegression
    check s.selectedFeatures== @[0]
    check near(s.featureScores[0],2.5)
    check near(s.featureScores[1],1.5)
    let all=fitLassoSelector(x,y,alpha=0.5,maxFeatures=3)
    check all.selectedFeatures== @[0,1]
    check fitLassoSelector(x,y,alpha=0.5,minAbsCoefficient=2).selectedFeatures== @[0]
    let r=decodeClassicModel(encodeClassicModel(s),FeatureSelector)
    check r.selectedFeatures==s.selectedFeatures
    let pp=fitPipeline(persistentPipeline([lassoSelectorStep(alpha=0.5,maxFeatures=2)],
      persistentElasticNetEstimator(alpha=0.5,l1Ratio=1)),x,y)
    let pp2=decodeClassicModel(encodeClassicModel(pp),FittedPipeline)
    let normal=fitPipeline(pipeline([lassoSelectorStep(alpha=0.5,maxFeatures=2)],
      lassoEstimator(alpha=0.5)),x,y)
    for i in 0..<4:
      check pp.predict(x).basePtr[i]==pp2.predict(x).basePtr[i]
      check pp.predict(x).basePtr[i]==normal.predict(x).basePtr[i]
  test "nonconvergence is explicit and pipelines reject it":
    let x=matrix(5,2,[0'f32,0,1,1,2,2,3,3,4,4.1])
    let y=matrix(5,1,[0'f32,2,4,6,8])
    let m=fitElasticNet(x,y,alpha=0.1,l1Ratio=0.5,maxSweeps=1,tolerance=1e-12)
    check not m.regularizedConverged
    check m.regularizedSweeps==1
    check m.regularizedRelativeKkt>1e-12
    expect ValueError: discard fitElasticNetSelector(x,y,alpha=0.1,maxSweeps=1,tolerance=1e-12)
    expect ValueError: discard fitPipeline(pipeline([],elasticNetEstimator(alpha=0.1,maxSweeps=1,tolerance=1e-12)),x,y)
    expect ValueError: discard fitPipeline(persistentPipeline([],persistentElasticNetEstimator(alpha=0.1,maxSweeps=1,tolerance=1e-12)),x,y)
    let restored=decodeClassicModel(encodeClassicModel(m),RegularizedRegression)
    check not restored.regularizedConverged
  test "budgets, invalid input and corrupt artifacts":
    let x=matrix(3,2,[1'f32,0,2,1,3,2]); let y=matrix(3,1,[1'f32,2,3])
    expect ValueError: discard fitLasso(x,y,alpha=0)
    expect ValueError: discard fitElasticNet(x,y,l1Ratio=1.1)
    expect ValueError: discard fitElasticNet(x,y,tolerance=NaN)
    expect ValueError: discard fitElasticNet(x,y,maxBytes=1)
    expect ValueError: discard fitElasticNet(x,y,maxWork=1)
    expect ValueError: discard fitElasticNet(matrix(1,1,[Inf.float32]),matrix(1,1,[1'f32]))
    expect ValueError: discard fitElasticNet(x,matrix(3,1,[1'f32,NaN.float32,2]))
    let m=fitLasso(x,y,alpha=1)
    expect ValueError: discard m.regularizedPredict(matrix(1,1,[0'f32]))
    expect ValueError: discard m.regularizedPredict(x,maxBytes=1)
    expect ValueError: discard m.regularizedPredict(matrix(1,2,[0'f32,Inf.float32]))
    var bytes=encodeClassicModel(m)
    expect ClassicFormatError: discard decodeClassicModel(bytes,OnlineLinear)
    bytes[30]=char(ord(bytes[30]) xor 1)
    expect ClassicFormatError: discard decodeClassicModel(bytes,RegularizedRegression)
    var w=beginClassicWrite(cmRegularizedRegression,classicLimits())
    w.putSeq64([1.0,2.0]); w.putSeq64([0.0]); w.putSeq64([0.0,0.0])
    w.putF64(0); w.putF64(0); w.putF64(1); w.putF64(0.5); w.putF64(1e-7)
    w.putBool(true); w.putInt(1); w.putF64(0); w.putF64(0); w.putF64(0)
    expect ClassicFormatError: discard decodeClassicModel(finishClassicWrite(move(w)),RegularizedRegression)
  test "thread and strided view parity with independent snapshots":
    let rows=1025; let cols=65
    let raw=empty([cols,rows]); let rng=newRng(73)
    for i in 0..<raw.numel: raw.basePtr[i]=rng.normal()
    let x=raw.transpose
    let y=empty([rows])
    for i in 0..<rows: y.basePtr[i]=2*x[i,0]-3*x[i,1]+x[i,3]+0.5'f32
    var refBytes:string
    for threads in [1,4]:
      let ctx=newExecutionContext(threads=threads,deterministic=true)
      withContext(ctx):
        let m=fitElasticNet(x,y,alpha=0.2,l1Ratio=0.8,tolerance=1e-9)
        check m.regularizedConverged
        check m.regularizedSelectedFeatures== @[0,1,3]
        check m.regularizedPredict(empty([0,cols])).shape== @[0,1]
        var w=m.regularizedCoefficients
        w[0]=100
        check m.regularizedCoefficients[0]!=100
        let restored=decodeClassicModel(encodeClassicModel(m),RegularizedRegression)
        check encodeClassicModel(m)==encodeClassicModel(restored)
        if threads==1: refBytes=encodeClassicModel(m)
        else: check refBytes==encodeClassicModel(m)
      shutdown(ctx)
