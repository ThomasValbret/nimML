import std/[math,unittest]
import nimml
import nimml/classic/persist_codec

proc matrix(n,d:int;values:openArray[float32]):Tensor =
  result=empty([n,d])
  doAssert values.len==result.numel
  for i,v in values: result.basePtr[i]=v
proc same(a,b:Tensor):bool =
  if a.shape!=b.shape: return false
  for i in 0..<a.numel:
    if a.basePtr[i]!=b.basePtr[i]: return false
  true

suite "Regularized logistic classification":
  test "binary L1 exact support, probabilities and arbitrary class IDs":
    let x=matrix(8,3,[-3'f32,7,0,-2,7,1,-1,7,0,-2,7,1,1,7,0,2,7,1,3,7,0,2,7,1])
    let y=matrix(8,1,[-9'f32,-9,-9,-9,12,12,12,12])
    let m=fitL1Logistic(x,y,alpha=0.1,tolerance=1e-8)
    check m.regularizedLogisticConverged
    check m.regularizedLogisticClasses== @[-9,12]
    check m.regularizedLogisticSelectedFeatures== @[0]
    check same(m.predictRegularizedLogistic(x),y)
    let p=m.predictRegularizedLogisticProba(x)
    check p.shape== @[8,2]
    for i in 0..<8: check abs(p.basePtr[2*i]+p.basePtr[2*i+1]-1)<1e-6
    let restored=decodeClassicModel(encodeClassicModel(m),RegularizedLogistic)
    check encodeClassicModel(restored)==encodeClassicModel(m)
    check same(restored.predictRegularizedLogisticProba(x),p)
  test "multiclass softmax, ridge and Elastic Net":
    let x=matrix(6,2,[3'f32,0,4,0,0,3,0,4,-3,-3,-4,-4])
    let y=matrix(6,1,[5'f32,5,-8,-8,20,20])
    for ratio in [0.0,0.5,1.0]:
      let m=fitRegularizedLogistic(x,y,alpha=0.1,l1Ratio=ratio,tolerance=1e-8)
      check m.regularizedLogisticConverged
      check m.regularizedLogisticClasses== @[-8,5,20]
      check m.regularizedLogisticCoefficients.shape== @[3,2]
      check same(m.predictRegularizedLogistic(x),y)
      let p=m.predictRegularizedLogisticProba(x)
      for i in 0..<6: check abs(p.basePtr[i*3]+p.basePtr[i*3+1]+p.basePtr[i*3+2]-1)<1e-6
  test "intercept-only empirical prior, constant features, tie and no intercept":
    let x=matrix(4,2,[3'f32,3,3,3,3,3,3,3])
    let y=matrix(4,1,[4'f32,4,4,9])
    let m=fitL1Logistic(x,y,alpha=1.0)
    check m.regularizedLogisticConverged
    check m.regularizedLogisticSelectedFeatures.len==0
    check abs(m.predictRegularizedLogisticProba(x).basePtr[1]-0.25)<1e-7
    check abs(m.regularizedLogisticIntercepts[0]-ln(1.0/3))<1e-10
    let z=fitL1Logistic(x,y,alpha=10.0,fitIntercept=false)
    check z.regularizedLogisticConverged
    check z.regularizedLogisticIntercepts== @[0.0]
    check z.predictRegularizedLogisticProba(x).basePtr[0]==0.5
    check z.predictRegularizedLogistic(x).basePtr[0]==4
  test "large common feature offset and stable saturated predictions":
    let x=matrix(4,1,[100000000'f32,100000008,100000032,100000040])
    let y=matrix(4,1,[-1'f32,-1,5,5])
    let m=fitRegularizedLogistic(x,y,alpha=0.5,tolerance=1e-7)
    check m.regularizedLogisticConverged
    check same(m.predictRegularizedLogistic(x),y)
    let p=m.predictRegularizedLogisticProba(matrix(2,1,[-1e30'f32,1e30]))
    check p.basePtr[0]==1
    check p.basePtr[3]==1
    check m.predictRegularizedLogisticProba(empty([0,1])).shape== @[0,2]
  test "malformed data, budgets and explicit nonconvergence":
    let x=matrix(4,2,[-2'f32,0,-1,0,1,0,2,0])
    let y=matrix(4,1,[1'f32,1,7,7])
    expect ValueError: discard fitRegularizedLogistic(x,y,alpha=0)
    expect ValueError: discard fitRegularizedLogistic(x,y,maxWork=1)
    expect ValueError: discard fitRegularizedLogistic(x,y,maxBytes=1)
    expect ValueError: discard fitRegularizedLogistic(x,matrix(4,1,[1'f32,1,1,1]))
    expect ValueError: discard fitRegularizedLogistic(x,matrix(4,1,[1'f32,1,1.5,2]))
    expect ValueError: discard fitRegularizedLogistic(matrix(4,2,[NaN.float32,0,0,0,1,0,2,0]),y)
    let m=fitRegularizedLogistic(x,y,maxIterations=1,tolerance=1e-12)
    check not m.regularizedLogisticConverged
    check not decodeClassicModel(encodeClassicModel(m),RegularizedLogistic).regularizedLogisticConverged
    expect ValueError: discard m.predictRegularizedLogistic(empty([2,3]))
    expect ValueError: discard m.predictRegularizedLogistic(x,maxWork=1)
    expect ValueError: discard fitPipeline(pipeline([],regularizedLogisticEstimator(maxIterations=1,tolerance=1e-12)),x,y)
  test "embedded selection, persistent and ordinary pipelines":
    let x=matrix(8,3,[-3'f32,7,0,-2,7,1,-1,7,0,-2,7,1,1,7,0,2,7,1,3,7,0,2,7,1])
    let y=matrix(8,1,[1'f32,1,1,1,7,7,7,7])
    let sel=fitRegularizedLogisticSelector(x,y,alpha=0.1,l1Ratio=1.0)
    check sel.selectorKind==fsElasticNetClassification
    check sel.selectedFeatures== @[0]
    check decodeClassicModel(encodeClassicModel(sel),FeatureSelector).selectedFeatures== @[0]
    expect ValueError: discard fitRegularizedLogisticSelector(x,y,alpha=100.0)
    let step=regularizedLogisticSelectorStep(alpha=0.1,l1Ratio=1.0)
    let p=fitPipeline(persistentPipeline([step],persistentRegularizedLogisticEstimator(probabilities=true)),x,y)
    let q=fitPipeline(pipeline([step],regularizedLogisticEstimator(probabilities=true)),x,y)
    check same(p.predict(x),q.predict(x))
    check same(p.predict(x),decodeClassicModel(encodeClassicModel(p),FittedPipeline).predict(x))
  test "multicore parity on strided features, codec corruption":
    let n=1025; let d=65
    let t=empty([d,n]); let y=empty([n])
    let rng=newRng(71)
    for i in 0..<t.numel: t.basePtr[i]=rng.normal()
    for i in 0..<n: y.basePtr[i]=Scalar(if t[0,i]>0: 7 else: -2)
    var old:string; var prior:Tensor
    for threads in [1,4]:
      let ctx=newExecutionContext(threads=threads,deterministic=true)
      withContext(ctx):
        let m=fitRegularizedLogistic(t.transpose,y,alpha=0.15,tolerance=1e-6,maxWork=2_000_000_000)
        check m.regularizedLogisticConverged
        let p=m.predictRegularizedLogisticProba(t.transpose)
        if threads==1:
          old=encodeClassicModel(m); prior=p
        else:
          check encodeClassicModel(m)==old
          check same(p,prior)
      shutdown(ctx)
    old[30]=char(ord(old[30]) xor 1)
    expect ClassicFormatError: discard decodeClassicModel(old,RegularizedLogistic)
    var w=beginClassicWrite(cmRegularizedLogistic,classicLimits())
    w.putIds([1,2],2); w.putSeq64([0.0]); w.putSeq64([0.0]); w.putSeq64([0.0,1.0])
    w.putF64(0.1); w.putF64(0.5); w.putF64(1e-7); w.putBool(false)
    w.putInt(1); w.putF64(0.5); w.putF64(0)
    expect ClassicFormatError: discard decodeClassicModel(finishClassicWrite(move(w)),RegularizedLogistic)
  test "weighted CSR and dense agree with replicated data and normalized mass":
    let x=matrix(6,3,[-3'f32,0,7,-2,1,7,0,3,7,0,4,7,3,-2,7,4,0,7])
    let y=matrix(6,1,[-8'f32,-8,5,5,20,20])
    let w=matrix(6,1,[2'f32,1,3,0,1,2])
    let wr=matrix(6,1,[20'f32,10,30,0,10,20])
    let r=matrix(9,3,[-3'f32,0,7,-3,0,7,-2,1,7,0,3,7,0,3,7,0,3,7,3,-2,7,4,0,7,4,0,7])
    let ry=matrix(9,1,[-8'f32,-8,-8,5,5,5,20,20,20])
    let q=matrix(3,3,[0'f32,0,0,0,2,7,4,-2,7])
    for intercept in [true,false]:
      for ratio in [0.0,0.5,1.0]:
        let oracle=fitRegularizedLogistic(r,ry,alpha=0.15,l1Ratio=ratio,fitIntercept=intercept,tolerance=1e-8)
        let a=fitRegularizedLogistic(x,y,w,alpha=0.15,l1Ratio=ratio,fitIntercept=intercept,tolerance=1e-8)
        let b=fitRegularizedLogistic(toCSR(x),y,alpha=0.15,l1Ratio=ratio,fitIntercept=intercept,tolerance=1e-8,sampleWeight=w)
        let c=fitRegularizedLogistic(toCSR(x),y,alpha=0.15,l1Ratio=ratio,fitIntercept=intercept,tolerance=1e-8,sampleWeight=wr)
        for m in [a,b,c]:
          check m.regularizedLogisticConverged
          check abs(m.regularizedLogisticObjective-oracle.regularizedLogisticObjective)<1e-9
          let restored=decodeClassicModel(encodeClassicModel(m),RegularizedLogistic)
          let p=restored.predictRegularizedLogisticProba(toCSR(q))
          let expected=oracle.predictRegularizedLogisticProba(q)
          let dense=restored.predictRegularizedLogisticProba(q)
          for i in 0..<p.numel:
            check abs(p.basePtr[i]-dense.basePtr[i])<1e-6
            # Pure multinomial L1 can have nonunique solutions outside train rows.
            if ratio<1: check abs(p.basePtr[i]-expected.basePtr[i])<3e-6
  test "weighted binary prior, no positive class mass and malformed weights":
    let x=zeros([4,2]); let y=matrix(4,1,[4'f32,4,9,9])
    let w=matrix(4,1,[1'f32,1,6,0])
    for m in [fitL1Logistic(x,y,w),fitL1Logistic(toCSR(x),y,sampleWeight=w)]:
      check m.regularizedLogisticConverged
      check abs(m.predictRegularizedLogisticProba(toCSR(x)).basePtr[1]-0.75)<1e-7
      check m.predictRegularizedLogisticProba(csrMatrix(0,2,[0],[],[])).shape== @[0,2]
    for bad in [zeros([4]),matrix(4,1,[1'f32,1,0,0]),matrix(4,1,[-1'f32,1,1,1]),
                matrix(4,1,[NaN.float32,1,1,1]),matrix(4,1,[Inf.float32,1,1,1]),zeros([2,2])]:
      expect ValueError: discard fitRegularizedLogistic(x,y,bad)
      expect ValueError: discard fitRegularizedLogistic(toCSR(x),y,sampleWeight=bad)
  test "wide CSR with budgets below dense allocation and deterministic context":
    let n=1000; let d=70000
    var rows=newSeq[int](n+1); var cols:seq[int]; var vals:seq[float32]
    let y=empty([n]); let w=empty([n])
    for i in 0..<n:
      if i mod 10!=0:
        cols.add(71); vals.add(float32(i mod 7)-3.5'f32)
      rows[i+1]=cols.len
      y.basePtr[i]=if i mod 10!=0 and vals[^1]>0: 9 else: -3
      w.basePtr[i]=float32(i mod 4+1)
    let x=csrMatrix(n,d,rows,cols,vals)
    var bytes:string
    for threads in [1,4]:
      let ctx=newExecutionContext(threads=threads,deterministic=true)
      withContext(ctx):
        let m=fitL1Logistic(x,y,alpha=0.1,sampleWeight=w,maxBytes=20_000_000,maxWork=500_000_000)
        check m.regularizedLogisticConverged
        check m.regularizedLogisticSelectedFeatures== @[71]
        if threads==1: bytes=encodeClassicModel(m)
        else: check bytes==encodeClassicModel(m)
      shutdown(ctx)
    expect ValueError: discard fitRegularizedLogistic(x,y,maxBytes=100)
    expect ValueError: discard fitRegularizedLogistic(x,y,maxWork=100)
