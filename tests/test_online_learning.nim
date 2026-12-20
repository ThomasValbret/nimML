import std/[math,unittest]
import nimml
import nimml/classic/persist_codec

proc matrix(n,d:int;values:openArray[float32]):Tensor =
  result=empty([n,d])
  doAssert values.len==result.numel
  for i,v in values: result.basePtr[i]=v
proc near(a,b:float64;tol=1e-8):bool = abs(a-b)<=tol*max(1.0,abs(b))

suite "Online learning":
  test "one simultaneous gradient, bias and L2, exact continuation":
    let x=matrix(2,1,[1'f32,3])
    let y=matrix(2,1,[2'f32,4])
    var m=newOnlineRegressor(1,learningRate=0.1,l2=0.5,decay=1)
    m.partialFitOnline(x,y)
    let w=m.onlineWeights
    check near(w.basePtr[0],0.7)
    check near(w.basePtr[1],0.3)
    let snapshot=m
    var restored=decodeClassicModel(encodeClassicModel(m),OnlineLinear)
    m.partialFitOnline(x,y)
    restored.partialFitOnline(x,y)
    check encodeClassicModel(m)==encodeClassicModel(restored)
    check snapshot.onlineUpdates==1
    check near(snapshot.onlineWeights.basePtr[0],0.7)
    check m.onlineSampleCount==4
    w.basePtr[0]=100
    check near(snapshot.onlineWeights.basePtr[0],0.7)
  test "regression learns, uneven batches and pipeline round trip":
    let x=matrix(5,1,[-2'f32,-1,0,1,2])
    let y=matrix(5,1,[-3'f32,-1,1,3,5])
    let m=fitOnlineRegressor(x,y,batchSize=3,epochs=80,learningRate=0.15)
    for i in 0..<5: check near(m.onlinePredict(x).basePtr[i],y.basePtr[i],1e-4)
    check m.onlineUpdates==160
    let p=fitPipeline(persistentPipeline([standardizeStep()],persistentOnlineRegressorEstimator(
      batchSize=5,epochs=100,learningRate=0.2)),x,y)
    let z=p.predict(x)
    let z2=decodeClassicModel(encodeClassicModel(p),FittedPipeline).predict(x)
    for i in 0..<5:
      check near(z.basePtr[i],y.basePtr[i],1e-4)
      check z.basePtr[i]==z2.basePtr[i]
  test "multiclass fixed vocabulary, probabilities and restored state":
    let x=matrix(6,2,[-2'f32,0,-3,0,2,0,3,0,0,3,0,4])
    let y=matrix(6,1,[-7'f32,-7,42,42,19,19])
    var m=newOnlineClassifier(2,[42,19,-7],learningRate=0.3)
    check m.onlineClassOrder== @[-7,19,42]
    check m.onlinePredict(x).basePtr[0]== -7'f32
    for i in 0..<70: m.partialFitOnline(x,y)
    let p=m.onlineProbabilities(x)
    for i in 0..<6:
      check near(p.basePtr[i*3]+p.basePtr[i*3+1]+p.basePtr[i*3+2],1,1e-6)
      check m.onlinePredict(x).basePtr[i]==y.basePtr[i]
    var c=decodeClassicModel(encodeClassicModel(m),OnlineLinear)
    m.partialFitOnline(x,y); c.partialFitOnline(x,y)
    check encodeClassicModel(m)==encodeClassicModel(c)
    let pipe=fitPipeline(persistentPipeline([],persistentOnlineClassifierEstimator(
      [42,19,-7],batchSize=6,epochs=70,learningRate=0.3,probabilities=true)),x,y)
    let restored=decodeClassicModel(encodeClassicModel(pipe),FittedPipeline)
    for i in 0..<p.numel: check p.basePtr[i]==restored.predict(x).basePtr[i]
  test "bad batches are transactional and budgets enforce limits":
    var m=newOnlineClassifier(2,[1,5])
    let x=matrix(2,2,[1'f32,2,3,4]); let y=matrix(2,1,[1'f32,5])
    m.partialFitOnline(x,y)
    let old=encodeClassicModel(m)
    expect ValueError: m.partialFitOnline(x,matrix(2,1,[1'f32,4]))
    expect ValueError: m.partialFitOnline(x,matrix(2,1,[1'f32,1.5]))
    expect ValueError: m.partialFitOnline(x,matrix(2,1,[1'f32,Inf.float32]))
    expect ValueError: m.partialFitOnline(x,y,maxBytes=1)
    expect ValueError: m.partialFitOnline(x,y,maxWork=1)
    expect ValueError: discard m.onlinePredict(x,maxBytes=1)
    check old==encodeClassicModel(m)
    expect ValueError: discard newOnlineClassifier(2,[1,1])
    expect ValueError: discard newOnlineClassifier(2,[1,16_777_217])
    expect ValueError: discard newOnlineRegressor(high(int))
    expect ValueError: discard newOnlineRegressor(1,learningRate=NaN)
    var explosive=newOnlineRegressor(1,learningRate=1e308)
    let before=encodeClassicModel(explosive)
    expect ValueError: explosive.partialFitOnline(matrix(1,1,[1e30'f32]),matrix(1,1,[1e30'f32]))
    check before==encodeClassicModel(explosive)
  test "cluster counts, frozen assignment, empty center and resume":
    let initial=matrix(3,1,[0'f32,10,100])
    var m=newMiniBatchKMeans(initial)
    let x=matrix(4,1,[0'f32,4,9,11])
    m.partialFitMiniBatchKMeans(x)
    check m.miniBatchCounts== @[2,2,0]
    check m.miniBatchCenters.basePtr[0]==2
    check m.miniBatchCenters.basePtr[1]==10
    check m.miniBatchCenters.basePtr[2]==100
    let snapshot=m
    var restored=decodeClassicModel(encodeClassicModel(m),MiniBatchKMeans)
    let b=matrix(3,1,[3'f32,8,90])
    restored.partialFitMiniBatchKMeans(b); m.partialFitMiniBatchKMeans(b)
    check encodeClassicModel(m)==encodeClassicModel(restored)
    check m.miniBatchCounts== @[3,3,1]
    check snapshot.miniBatchCounts== @[2,2,0]
    check near(m.miniBatchCenters.basePtr[0],7.0/3)
    check near(m.miniBatchCenters.basePtr[1],28.0/3)
    check m.miniBatchCenters.basePtr[2]==90
    check m.predictMiniBatchKMeans(b)== @[0,1,2]
    let old=encodeClassicModel(m)
    expect ValueError: m.partialFitMiniBatchKMeans(matrix(1,1,[NaN.float32]))
    expect ValueError: m.partialFitMiniBatchKMeans(b,maxWork=1)
    check encodeClassicModel(m)==old
    check near(m.miniBatchInertia(b),20.0/9)
    let f=fitMiniBatchKMeans(x,2,batchSize=3,epochs=4,seed=12)
    check f.miniBatchSampleCount==16
    check encodeClassicModel(f)==encodeClassicModel(fitMiniBatchKMeans(x,2,batchSize=3,epochs=4,seed=12))
  test "strided data, deterministic parallel updates and empty queries":
    let raw=empty([16,701])
    let rng=newRng(67)
    for i in 0..<raw.numel: raw.basePtr[i]=rng.normal()
    let x=raw.transpose
    let y=empty([701,1])
    for i in 0..<701: y.basePtr[i]=Scalar(i mod 9-4)
    var refBytes,clusterBytes:string
    for threads in [1,4]:
      let ctx=newExecutionContext(threads=threads,deterministic=true)
      withContext(ctx):
        var model=newOnlineClassifier(16,[-4,-3,-2,-1,0,1,2,3,4])
        model.partialFitOnline(x,y)
        var clusters=newMiniBatchKMeans(x.slice(0,0,9))
        clusters.partialFitMiniBatchKMeans(x)
        check model.onlinePredict(empty([0,16])).shape== @[0,1]
        check model.onlineProbabilities(empty([0,16])).shape== @[0,9]
        check clusters.predictMiniBatchKMeans(empty([0,16])).len==0
        if threads==1:
          refBytes=encodeClassicModel(model); clusterBytes=encodeClassicModel(clusters)
        else:
          check refBytes==encodeClassicModel(model)
          check clusterBytes==encodeClassicModel(clusters)
      shutdown(ctx)
  test "codec type checks and corruption":
    let reg=newOnlineRegressor(2)
    var bytes=encodeClassicModel(reg)
    expect ClassicFormatError: discard decodeClassicModel(bytes,MiniBatchKMeans)
    bytes[30]=char(ord(bytes[30]) xor 1)
    expect ClassicFormatError: discard decodeClassicModel(bytes,OnlineLinear)
