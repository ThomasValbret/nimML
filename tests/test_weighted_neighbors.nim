## Direct numerical, contract, persistence and multicore tests.
import std/math
import nimml
import nimml/classic/persist_codec

proc data(shape:openArray[int];v:openArray[float32]):Tensor =
  result=empty(shape)
  doAssert result.numel==v.len
  for i,x in v: result.basePtr[i]=x
proc near(a,b:float64;tol=1e-10) =
  doAssert classify(a) notin {fcNan,fcInf,fcNegInf} and abs(a-b)<=tol*max(1.0,abs(b)), $a & " != " & $b
proc close(a,b:Tensor;tol=1e-6) =
  doAssert a.shape==b.shape
  for i in 0..<a.numel: near(a.contiguous.basePtr[i],b.contiguous.basePtr[i],tol)
template rejects(body:untyped) =
  block:
    var rejected=false
    try: body
    except ValueError: rejected=true
    doAssert rejected

let x=data([6,1],[0'f32,2,4,10,14,1])
let y=data([6],[-4'f32,7,7,-4,7,99])
let w=data([6,1],[1'f32,3,1,1,4,0])
let q=data([3,1],[1'f32,3,13])
let kn=fitWeightedKNN(x,y,w,2)
doAssert kn.weightedKNNClasses== @[-4,7]
doAssert kn.weightedKNNCount==5 and kn.weightedKNNNeighbors==2
close(kn.predictWeightedKNN(q),data([3,1],[7'f32,7,7]))
close(kn.predictWeightedKNNProba(q),data([3,2],[0.25'f32,0.75,0,1,0.2,0.8]))
let reg=fitWeightedKNN(x,x,w,2,false)
close(reg.predictWeightedKNN(q),data([3,1],[1.5'f32,2.5,13.2]))
rejects: discard reg.predictWeightedKNNProba(q)
let scaled=data([6],[10'f32,30,10,10,40,0])
close(fitWeightedKNN(x,y,scaled,2).predictWeightedKNNProba(q),kn.predictWeightedKNNProba(q),0)
let tie=fitWeightedKNN(data([3,1],[0'f32,2,2]),data([3],[7'f32,-4,99]),data([3],[1'f32,1,100]),2)
close(tie.predictWeightedKNN(data([1,1],[1'f32])),data([1,1],[-4'f32]))
let offset=data([3,1],[1e8'f32,1e8'f32+8,1e8'f32+16])
let offsetModel=fitWeightedKNN(offset,data([3],[0'f32,1,2]),data([3],[1'f32,1,1]),1)
close(offsetModel.predictWeightedKNN(offset),data([3,1],[0'f32,1,2]),0)
let extremes=data([3,1],[-3e38'f32,0,3e38'f32])
close(fitWeightedKNN(extremes,extremes,data([3],[1'f32,1,1]),1,false).predictWeightedKNN(extremes),extremes,0)
let cancellation=fitWeightedKNN(data([3,1],[0'f32,0,0]),data([3],[1e30'f32,3,-1e30]),data([3],[1'f32,1,1]),3,false)
near(cancellation.predictWeightedKNN(data([1,1],[0'f32]))[0,0],1,0)
let init=data([2,1],[0'f32,10])
let km=fitWeightedKMeans(x,w,2,initialCenters=init)
let c=km.weightedKMeansCenters
near(c[0,0],2); near(c[1,0],13.2)
doAssert km.weightedKMeansMasses== @[5.0,5.0] and km.weightedKMeansConverged
near(km.weightedKMeansInertia,20.8)
doAssert km.predictWeightedKMeans(q)== @[0,0,1]
let ks=fitWeightedKMeans(x,scaled,2,initialCenters=init)
near(ks.weightedKMeansInertia,10*km.weightedKMeansInertia)
near(ks.weightedKMeansCenters[1,0],c[1,0])
# Stop after a center update, with assignments that change on final prediction.
let capped=fitWeightedKMeans(data([4,1],[0'f32,1,5,10]),data([4],[1'f32,1,1,1]),2,iters=1,
                           initialCenters=data([2,1],[0'f32,1]))
doAssert capped.weightedKMeansIterations==1 and not capped.weightedKMeansConverged
near(capped.weightedKMeansCenters[1,0],16.0/3)
near(capped.weightedKMeansInertia,1+pow(5-16.0/3,2)+pow(10-16.0/3,2))
doAssert capped.weightedKMeansMasses== @[2.0,2.0]
let dup=fitWeightedKMeans(data([4,1],[2'f32,2,2,100]),data([4],[1'f32,1,1,0]),3,rng=newRng(7))
doAssert dup.weightedKMeansMasses== @[3.0,0,0] and dup.weightedKMeansConverged
near(dup.weightedKMeansInertia,0,0)
let huge=fitWeightedKMeans(extremes,data([3],[3e38'f32,1,3e38]),1,rng=newRng(1))
near(huge.weightedKMeansCenters[0,0],0,0)
doAssert huge.weightedKMeansInertia>1e110 and huge.weightedKMeansInertia<1e117
let extremeOne=fitWeightedKMeans(data([2,1],[3.402823466e38'f32,3.402823466e38'f32]),
                               data([2],[1'f32,3]),1)
discard decodeClassicModel(encodeClassicModel(extremeOne),WeightedKMeans)
# Ownership and round-trip.
let kblob=encodeClassicModel(kn); let mblob=encodeClassicModel(km)
let decoded=decodeClassicModel(kblob,WeightedKNN)
let decodedM=decodeClassicModel(mblob,WeightedKMeans)
doAssert encodeClassicModel(decoded)==kblob and encodeClassicModel(decodedM)==mblob
close(decoded.predictWeightedKNNProba(q),kn.predictWeightedKNNProba(q),0)
doAssert decodedM.predictWeightedKMeans(q)==km.predictWeightedKMeans(q)
let rc=decodeClassicModel(encodeClassicModel(reg),WeightedKNN)
close(rc.predictWeightedKNN(q),reg.predictWeightedKNN(q),0)
c[0,0]=999; doAssert km.weightedKMeansCenters[0,0]==2
let spec=persistentWeightedPipeline([incrementalStandardizeStep(batchSize=2)],
  persistentWeightedKNNEstimator(2,probabilities=true,classOrder= @[-4,7]))
let pipeline=fitWeightedPipeline(spec,x,y,w)
close(pipeline.predict(q),kn.predictWeightedKNNProba(q))
close(decodeClassicModel(encodeClassicModel(pipeline),FittedPipeline).predict(q),pipeline.predict(q),0)
let regressionSpec=weightedKNNEstimator(2,classify=false)
close(regressionSpec(x,x,w,nil)(q),reg.predictWeightedKNN(q),0)
rejects: discard persistentWeightedKNNEstimator(2,probabilities=true)
rejects: discard weightedKNNEstimator(2,classify=false,probabilities=true,classOrder= @[-4,7])
rejects: discard fitWeightedPipeline(persistentWeightedPipeline([],persistentWeightedKNNEstimator(2,classOrder= @[-4,7,99])),x,y,w)
rejects: discard fitWeightedKNN(x,y,w,6)
rejects: discard fitWeightedKMeans(x,w,6)
rejects: discard fitWeightedKMeans(x,w,1,iters=0)
rejects: discard fitWeightedKMeans(x,w,2,initialCenters=data([1,1],[0'f32]))
rejects: discard fitWeightedKNN(x,y,zeros([6]),1)
rejects: discard fitWeightedKMeans(x,zeros([6]),1)
rejects: discard fitWeightedKNN(x,y,data([6],[1'f32,1,1,1,1,-1]),1)
rejects: discard kn.predictWeightedKNN(data([1,2],[1'f32,2]))
rejects: discard km.predictWeightedKMeans(data([1,2],[1'f32,2]))
rejects: discard default(WeightedKNN).predictWeightedKNN(q)
rejects: discard default(WeightedKMeans).predictWeightedKMeans(q)
doAssert kn.predictWeightedKNN(empty([0,1])).shape== @[0,1]
doAssert km.predictWeightedKMeans(empty([0,1])).len==0
rejects: discard decodeClassicModel(kblob,WeightedKMeans)
rejects: discard decodeClassicModel(kblob[0..^2],WeightedKNN)
# Valid checksum, malformed weight / shape payload.
var wr=beginClassicWrite(cmWeightedKNN,classicLimits())
wr.putInt(1); wr.putBool(false); wr.putTensor(data([1,1],[1'f32])); wr.putTensor(data([1,1],[2'f32]))
wr.putSeq64(@[0.0])
rejects: discard decodeClassicModel(finishClassicWrite(move(wr)),WeightedKNN)
var wm=beginClassicWrite(cmWeightedKMeans,classicLimits())
wm.putTensor(emptyOf[float64]([1,0])); wm.putSeq64(@[1.0]); wm.putF64(0); wm.putInt(1); wm.putBool(true)
rejects: discard decodeClassicModel(finishClassicWrite(move(wm)),WeightedKMeans)
# Non-contiguous inputs, single fitted class, and held-out weighted folds.
let strided=data([2,4],[0'f32,2,10,14,1,1,1,1]).transpose()
let stridedW=data([4],[1'f32,3,1,4])
let stridedY=data([4],[-4'f32,-4,7,7])
let stridedInit=data([2,2],[0'f32,1,10,1])
let sk=fitWeightedKNN(strided,stridedY,stridedW,2)
close(sk.predictWeightedKNN(strided),stridedY.reshape([4,1]),0)
doAssert encodeClassicModel(sk)==encodeClassicModel(fitWeightedKNN(strided.contiguous,stridedY,stridedW,2))
doAssert encodeClassicModel(fitWeightedKMeans(strided,stridedW,2,initialCenters=stridedInit))==
  encodeClassicModel(fitWeightedKMeans(strided.contiguous,stridedW,2,initialCenters=stridedInit))
let one=fitWeightedKNN(x,y,data([6],[1'f32,0,0,1,0,0]),2)
doAssert one.weightedKNNClasses== @[-4]
close(one.predictWeightedKNNProba(q),data([3,1],[1'f32,1,1]),0)
let folds=[FoldIndices(train: @[0,2],test: @[1,3]),FoldIndices(train: @[1,3],test: @[0,2])]
let cvSpec=weightedPipeline([],weightedKNNEstimator(1))
let cv=crossValidateWeightedPipeline(cvSpec,strided,stridedY,stridedW,folds,weightedLabelAccuracy)
near(cv.massWeightedMean,1,0)
let oof=weightedOutOfFoldPredict(cvSpec,strided,stridedY,stridedW,folds)
doAssert oof.rows== @[0,1,2,3]
close(oof.predictions,stridedY.reshape([4,1]),0)
let invalidProba=weightedPipeline([],weightedKNNEstimator(1,probabilities=true,classOrder= @[-4,7]))
rejects: discard weightedOutOfFoldPredict(invalidProba,strided,stridedY,stridedW,
  [FoldIndices(train: @[0,1],test: @[2,3])])
# Validate even zero-weight rows and own the fit data.
y[5]=0.5
rejects: discard fitWeightedKNN(x,y,w,1)
x[5,0]=NaN
rejects: discard fitWeightedKNN(x,y,w,1,false)
rejects: discard fitWeightedKMeans(x,w,1)
x[0,0]=123; w[0,0]=99
doAssert encodeClassicModel(kn)==kblob and encodeClassicModel(km)==mblob
# Parallel distances/centroid columns and large top-k heap, fixed seed.
let big=empty([1024,64]); let bw=empty([1024]); let by=empty([1024])
for i in 0..<1024:
  bw[i]=Scalar(i mod 5+1); by[i]=Scalar(i mod 4)
  for j in 0..<64: big[i,j]=Scalar(i mod 4)*20+Scalar((i*3+j*5) mod 13)/8
var previousK,previousM:string
var pred:Tensor
for threads in [1,4]:
  let ctx=newExecutionContext(threads=threads,backend=backendScalar,deterministic=true)
  withContext(ctx):
    let largeK=fitWeightedKNN(big,by,bw,129)
    let largeM=fitWeightedKMeans(big,bw,4,rng=newRng(100))
    let res=largeK.predictWeightedKNNProba(big.slice(0,0,128))
    if threads==1:
      previousK=encodeClassicModel(largeK)
      previousM=encodeClassicModel(largeM)
      pred=res
    else:
      doAssert previousK==encodeClassicModel(largeK) and previousM==encodeClassicModel(largeM)
      close(res,pred,0)
    doAssert largeM.weightedKMeansConverged
  shutdown(ctx)
echo "weighted neighbors and clustering PASS"
