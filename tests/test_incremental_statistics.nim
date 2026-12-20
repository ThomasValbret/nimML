import std/[math,unittest]
import nimml
import nimml/classic/persist_codec

proc matrix(n,d:int;values:openArray[float32]):Tensor =
  result=empty([n,d])
  doAssert values.len==result.numel
  for i,v in values: result.basePtr[i]=v
proc near(a,b:float64;tol=1e-8):bool = abs(a-b)<=tol*max(1.0,abs(b))
proc same(a,b:Tensor):bool =
  if a.shape!=b.shape: return false
  for i in 0..<a.numel:
    if a.basePtr[i]!=b.basePtr[i]: return false
  true

suite "Incremental statistics and Naive Bayes":
  test "standardization batch/resume/merge at a large offset":
    let x=matrix(4,2,[100000000'f32,3,100000008,3,100000016,3,100000024,3])
    var a=newIncrementalStandardizer(2)
    a.partialFitStandardizer(x.slice(0,0,2))
    let snapshot=a
    var b=decodeClassicModel(encodeClassicModel(a),IncrementalStandardizer)
    a.partialFitStandardizer(x.slice(0,2,4))
    b.partialFitStandardizer(x.slice(0,2,4))
    check encodeClassicModel(a)==encodeClassicModel(b)
    check encodeClassicModel(a)==encodeClassicModel(fitIncrementalStandardizer(x,batchSize=1))
    check snapshot.incrementalSampleCount==2
    check a.incrementalSampleCount==4
    check a.incrementalMean== @[100000012.0,3.0]
    check near(a.incrementalVariance[0],80)
    check a.incrementalVariance[1]==0
    check a.incrementalScale[1]==1
    let z=a.incrementalStandardize(x)
    check near(z.basePtr[0],-12/sqrt(80.0),1e-6)
    check z.basePtr[1]==0
    var merged=snapshot
    let right=fitIncrementalStandardizer(x.slice(0,2,4))
    merged.mergeStandardizers(right)
    check merged.incrementalMean==a.incrementalMean
    check near(merged.incrementalVariance[0],a.incrementalVariance[0])
    check same(merged.incrementalStandardize(x),z)
    var emptyState=newIncrementalStandardizer(2)
    emptyState.mergeStandardizers(a)
    check encodeClassicModel(emptyState)==encodeClassicModel(a)
    emptyState.mergeStandardizers(newIncrementalStandardizer(2))
    check encodeClassicModel(emptyState)==encodeClassicModel(a)
  test "untrained standardizer, transaction, shape and count overflow":
    var a=newIncrementalStandardizer(2)
    expect ValueError: discard a.incrementalStandardize(matrix(1,2,[0'f32,0]))
    check decodeClassicModel(encodeClassicModel(a),IncrementalStandardizer).incrementalSampleCount==0
    a.partialFitStandardizer(matrix(1,2,[1'f32,2]))
    let old=encodeClassicModel(a)
    expect ValueError: a.partialFitStandardizer(matrix(1,2,[1'f32,NaN.float32]))
    expect ValueError: a.partialFitStandardizer(matrix(1,1,[1'f32]))
    expect ValueError: a.partialFitStandardizer(matrix(1,2,[1'f32,2]),maxBytes=1)
    expect ValueError: a.mergeStandardizers(newIncrementalStandardizer(2,minScale=0.1))
    check encodeClassicModel(a)==old
    check a.incrementalStandardize(empty([0,2])).shape== @[0,2]
    var w=beginClassicWrite(cmIncrementalStandardizer,classicLimits())
    w.putF64(1e-7); w.putInt(1); w.putCount(1)
    w.putInt(int(min(int64(high(int)),9_007_199_254_740_991'i64)))
    w.putSeq64([0.0]); w.putSeq64([0.0]); w.putSeq64([0.0])
    var full=decodeClassicModel(finishClassicWrite(move(w)),IncrementalStandardizer)
    let before=encodeClassicModel(full)
    expect ValueError: full.partialFitStandardizer(matrix(1,1,[1'f32]))
    check before==encodeClassicModel(full)
  test "Gaussian fixed class order, unseen classes, population variance and posterior":
    let x=matrix(4,2,[0'f32,0,2,2,8,8,10,10])
    let y=matrix(4,1,[-7'f32,-7,42,42]).reshape([4])
    var m=newIncrementalGaussianNB(2,[99,42,-7],smoothing=1)
    expect ValueError: discard m.predictIncrementalGaussianNB(x)
    m.partialFitGaussianNB(x.slice(0,0,2),y.slice(0,0,2))
    check m.incrementalClasses== @[-7,42,99]
    check m.incrementalCounts== @[2,0,0]
    let p0=m.predictIncrementalGaussianProba(x)
    for i in 0..<4:
      check p0.basePtr[i*3]==1
      check p0.basePtr[i*3+1]==0
      check p0.basePtr[i*3+2]==0
    let snapshot=m
    var restored=decodeClassicModel(encodeClassicModel(m),IncrementalGaussianNB)
    m.partialFitGaussianNB(x.slice(0,2,4),y.slice(0,2,4))
    restored.partialFitGaussianNB(x.slice(0,2,4),y.slice(0,2,4))
    check encodeClassicModel(m)==encodeClassicModel(restored)
    check snapshot.incrementalCounts== @[2,0,0]
    check m.incrementalGaussianMeans.basePtr[0]==1
    check m.incrementalGaussianMeans.basePtr[2]==9
    check m.incrementalGaussianVariances.basePtr[0]==1
    let p=m.predictIncrementalGaussianProba(matrix(1,2,[5'f32,5]))
    check near(p.basePtr[0],0.5)
    check near(p.basePtr[1],0.5)
    check p.basePtr[2]==0
    check m.predictIncrementalGaussianNB(matrix(1,2,[5'f32,5])).basePtr[0]== -7'f32
    let pred=m.predictIncrementalGaussianNB(x)
    for i in 0..<4: check pred.basePtr[i]==y.basePtr[i]
  test "Gaussian merge, strided data, no mutation on invalid labels":
    let raw=matrix(2,6,[100000000'f32,100000008,100000016,100000032,100000040,100000048,0,1,2,3,4,5])
    let x=raw.transpose
    let y=matrix(6,1,[-3'f32,4,-3,4,-3,4])
    var a=newIncrementalGaussianNB(2,[-3,4])
    var b=newIncrementalGaussianNB(2,[-3,4])
    a.partialFitGaussianNB(x.slice(0,0,2),y.slice(0,0,2))
    b.partialFitGaussianNB(x.slice(0,2,6),y.slice(0,2,6))
    a.mergeGaussianNB(b)
    let whole=fitIncrementalGaussianNB(x,y,batchSize=1)
    check a.incrementalCounts==whole.incrementalCounts
    for i in 0..<4:
      check near(a.incrementalGaussianMeans.basePtr[i],whole.incrementalGaussianMeans.basePtr[i],1e-14)
      check near(a.incrementalGaussianVariances.basePtr[i],whole.incrementalGaussianVariances.basePtr[i],1e-12)
    let old=encodeClassicModel(a)
    expect ValueError: a.partialFitGaussianNB(x,matrix(6,1,[-3'f32,4,-3,4,-3,99]))
    expect ValueError: a.partialFitGaussianNB(x,matrix(6,1,[-3'f32,4,-3,4,-3,4.5]))
    expect ValueError: a.partialFitGaussianNB(x,y,maxWork=1)
    expect ValueError: a.mergeGaussianNB(newIncrementalGaussianNB(2,[-3,4],smoothing=0.01))
    check old==encodeClassicModel(a)
    expect ValueError: discard newIncrementalGaussianNB(1,[1,1])
    expect ValueError: discard newIncrementalGaussianNB(1,[1,16_777_217])
  test "multinomial dense/CSR parity, exact sufficient stats and merge":
    let x=matrix(4,3,[4'f32,1,0,3,0,1,0,1,4,0,0,5])
    let y=matrix(4,1,[7'f32,7,-4,-4])
    var a=newIncrementalMultinomialNB(3,[7,-4,20])
    a.partialFitMultinomialNB(x.slice(0,0,2),y.slice(0,0,2))
    let p0=a.predictIncrementalMultinomialProba(x)
    for i in 0..<4:
      check p0.basePtr[i*3]==0
      check p0.basePtr[i*3+1]==1
      check p0.basePtr[i*3+2]==0
    var b=decodeClassicModel(encodeClassicModel(a),IncrementalMultinomialNB)
    a.partialFitMultinomialNB(x.slice(0,2,4),y.slice(0,2,4))
    b.partialFitMultinomialNB(toCSR(x.slice(0,2,4)),y.slice(0,2,4))
    check encodeClassicModel(a)==encodeClassicModel(b)
    check a.incrementalCounts== @[2,2,0]
    let sums=a.incrementalFeatureCounts
    check sums.basePtr[0]==0
    check sums.basePtr[2]==9
    check sums.basePtr[3]==7
    check a.predictIncrementalMultinomialNB(x).basePtr[0]==7
    check a.predictIncrementalMultinomialNB(x).basePtr[3]== -4
    check same(a.predictIncrementalMultinomialProba(x),a.predictIncrementalMultinomialProba(toCSR(x)))
    let batch=fitIncrementalMultinomialNB(toCSR(x),y,classes= @[20,7,-4])
    check encodeClassicModel(batch)==encodeClassicModel(a)
    var left=newIncrementalMultinomialNB(3,[-4,7,20])
    var right=left
    left.partialFitMultinomialNB(x.slice(0,0,2),y.slice(0,0,2))
    right.partialFitMultinomialNB(x.slice(0,2,4),y.slice(0,2,4))
    left.mergeMultinomialNB(right)
    check encodeClassicModel(left)==encodeClassicModel(a)
    let p=a.predictIncrementalMultinomialProba(matrix(1,3,[0'f32,0,0]))
    check p.basePtr[0]==0.5'f32
    check p.basePtr[1]==0.5'f32
    check p.basePtr[2]==0
  test "multinomial extreme alpha and invalid batches":
    let x=matrix(2,3,[1'f32,0,3,0,3,1])
    let y=matrix(2,1,[1'f32,5])
    for alpha in [1e-300,1e308]:
      var m=newIncrementalMultinomialNB(3,[1,5],alpha)
      m.partialFitMultinomialNB(x,y)
      let p=m.predictIncrementalMultinomialProba(x)
      for i in 0..<2: check near(p.basePtr[i*2]+p.basePtr[i*2+1],1,1e-6)
      let old=encodeClassicModel(m)
      expect ValueError: m.partialFitMultinomialNB(matrix(2,3,[1'f32,0,3,-1,3,1]),y)
      expect ValueError: m.partialFitMultinomialNB(toCSR(matrix(2,3,[1'f32,0,3,-1,3,1])),y)
      expect ValueError: m.partialFitMultinomialNB(x,y,maxBytes=1)
      expect ValueError: m.mergeMultinomialNB(newIncrementalMultinomialNB(3,[1,5],alpha=0.5))
      check encodeClassicModel(m)==old
      check m.predictIncrementalMultinomialProba(toCSR(empty([0,3]))).shape== @[0,2]
  test "persistent pipelines preserve output mode and fixed vocabulary":
    let x=matrix(4,2,[0'f32,1,1,0,8,9,9,8])
    let y=matrix(4,1,[1'f32,1,7,7])
    let spec=persistentPipeline([incrementalStandardizeStep(batchSize=1)],
      persistentIncrementalGaussianNBEstimator(batchSize=2,probabilities=true,classes= @[1,7,20]))
    let p=fitPipeline(spec,x,y)
    let z=p.predict(x)
    check z.shape== @[4,3]
    for i in 0..<4: check z.basePtr[i*3+2]==0
    let restored=decodeClassicModel(encodeClassicModel(p),FittedPipeline)
    check same(restored.predict(x),z)
    let ordinary=fitPipeline(pipeline([incrementalStandardizeStep(batchSize=1)],
      incrementalGaussianNBEstimator(batchSize=2,probabilities=true,classes= @[1,7,20])),x,y)
    check same(ordinary.predict(x),z)
    let mp=fitPipeline(persistentPipeline([],persistentIncrementalMultinomialNBEstimator(
      batchSize=1,probabilities=true)),x,y)
    check same(decodeClassicModel(encodeClassicModel(mp),FittedPipeline).predict(x),mp.predict(x))
  test "thread parity, strided input and corrupted codecs":
    let n=1025; let d=65
    let raw=empty([d,n]); let rng=newRng(61)
    for i in 0..<raw.numel: raw.basePtr[i]=abs(rng.normal())
    let x=raw.transpose
    let y=empty([n])
    for i in 0..<n: y.basePtr[i]=Scalar(i mod 3)
    var stdBytes,gBytes,mBytes:string
    var gp,mp:Tensor
    for threads in [1,4]:
      let ctx=newExecutionContext(threads=threads,deterministic=true)
      withContext(ctx):
        let s=fitIncrementalStandardizer(x,batchSize=n)
        let g=fitIncrementalGaussianNB(x,y,batchSize=n)
        let m=fitIncrementalMultinomialNB(x,y,batchSize=n)
        if threads==1:
          stdBytes=encodeClassicModel(s); gBytes=encodeClassicModel(g); mBytes=encodeClassicModel(m)
          gp=g.predictIncrementalGaussianProba(x); mp=m.predictIncrementalMultinomialProba(x)
        else:
          check stdBytes==encodeClassicModel(s)
          check gBytes==encodeClassicModel(g)
          check mBytes==encodeClassicModel(m)
          check same(gp,g.predictIncrementalGaussianProba(x))
          check same(mp,m.predictIncrementalMultinomialProba(x))
      shutdown(ctx)
    expect ClassicFormatError: discard decodeClassicModel(gBytes,IncrementalMultinomialNB)
    gBytes[30]=char(ord(gBytes[30]) xor 1)
    expect ClassicFormatError: discard decodeClassicModel(gBytes,IncrementalGaussianNB)
    var w=beginClassicWrite(cmIncrementalMultinomialNB,classicLimits())
    w.putInt(1); w.putF64(1); w.putIds([1,2])
    w.putCount(2); w.putInt(1); w.putInt(0)
    w.putSeq64([1.0,1.0])
    expect ClassicFormatError: discard decodeClassicModel(finishClassicWrite(move(w)),IncrementalMultinomialNB)
