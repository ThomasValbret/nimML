## Synthetic in-memory codec measurements; legacy KNN query benchmark can
## be built from the same source against the previous revision.
import std/[monotimes,times,os,strutils]
import nimml

let threads=if paramCount()>0: parseInt(paramStr(1)) else: 4
let reps=if paramCount()>1: parseInt(paramStr(2)) else: 5
let ctx=newExecutionContext(threads=threads,backend=backendAuto,deterministic=true)
proc ms(t:MonoTime):float64 = float64(inNanoseconds(getMonoTime()-t))/1e6
proc digest(x:Tensor):uint64 =
  result=14695981039346656037'u64
  for i in 0..<x.numel: result=(result xor uint64(cast[uint32](x.basePtr[i])))*1099511628211'u64
proc synthetic(n,d:int;seed:uint64):tuple[x,y:Tensor] =
  result.x=empty([n,d]); result.y=empty([n,1])
  let r=newRng(seed)
  for i in 0..<n:
    result.y.basePtr[i]=Scalar(i mod 3)
    for j in 0..<d: result.x.basePtr[i*d+j]=Scalar(int(r.nextU32() mod 257)-128)/32
echo "case,threads,run,encode_ms,decode_ms,predict_ms,artifact_bytes,checksum"
withContext(ctx):
  let (x,y)=synthetic(8192,32,55)
  let (q,_)=synthetic(128,32,57)
  let knn=fitKNN(x,y,5)
  for n in [1,128]:
    let sample=q.slice(0,0,n)
    for i in -1..<reps:
      let t=getMonoTime()
      let z=knnPredict(knn,sample)
      let pred=ms(t)
      if i>=0: echo "knn_",n,",",threads,",",i,",0,0,",pred,",0,",digest(z)
  when not defined(classicLegacyBench):
    proc codecBench[T](name:string;m:T;predict:proc(m:T):Tensor) =
      let expected=digest(predict(m))
      for i in -1..<reps:
        let t=getMonoTime()
        let bytes=encodeClassicModel(m)
        let enc=ms(t)
        let t2=getMonoTime()
        let restored=decodeClassicModel(bytes,T)
        let dec=ms(t2)
        let t3=getMonoTime()
        let actual=predict(restored)
        let pred=ms(t3)
        let h=digest(actual)
        doAssert h==expected and encodeClassicModel(restored)==bytes
        if i>=0: echo name,",",threads,",",i,",",enc,",",dec,",",pred,",",bytes.len,",",h
    let p=fitPipeline(persistentPipeline([standardizeStep()],persistentKNNEstimator(5)),x,y,newRng(7))
    codecBench("pipeline_knn_8192x32",p,proc(m:FittedPipeline):Tensor=m.predict(q))
    let (a,b)=synthetic(512,8,66)
    let (z,_)=synthetic(1024,8,67)
    let f=fitRandomForest(a,b,tkClassify,nTrees=30,maxDepth=5,rng=newRng(17))
    codecBench("forest_30_depth5",f,proc(m:RandomForest):Tensor=predictForest(m,z))
    let (k,l)=synthetic(128,12,77)
    let (u,_)=synthetic(512,12,78)
    let svm=fitKernelSVM(k,l,maxEpochs=100,rng=newRng(11))
    codecBench("rbf_128x12",svm,proc(m:KernelSVM):Tensor=decisionKernelSVM(m,u))
shutdown(ctx)
