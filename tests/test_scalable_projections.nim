import std/[math,unittest]
import nimml
import nimml/classic/persist_codec

proc matrix(n,d:int;xs:openArray[float32]):Tensor =
  result=empty([n,d])
  doAssert xs.len==result.numel
  for i,v in xs: result.basePtr[i]=v
proc near(a,b:float64;tol=1e-6):bool = abs(a-b)<=tol*max(1.0,max(abs(a),abs(b)))
proc same(a,b:Tensor):bool =
  if a.shape!=b.shape: return false
  for i in 0..<a.numel:
    if a.basePtr[i]!=b.basePtr[i]: return false
  true
proc dot(a,b:Tensor;i,j:int):float64 =
  let d=a.shape[1]
  for f in 0..<d: result+=float64(a.basePtr[i*d+f])*float64(b.basePtr[j*d+f])
proc dist(a,b:Tensor;i,j:int):float64 =
  let d=a.shape[1]
  for f in 0..<d:
    let v=float64(a.basePtr[i*d+f])-float64(b.basePtr[j*d+f])
    result+=v*v
proc data(n,d:int):Tensor =
  result=empty([n,d]); let r=newRng(42)
  for i in 0..<result.numel: result.basePtr[i]=r.normal()

suite "Scalable projection methods":
  test "streaming PCA batch and merge equivalence, including singleton chunks":
    let x=data(47,5)
    let batch=fitPCA(x,3)
    let incPca=fitIncrementalPCA(x,3,batchSize=7)
    var a=newIncrementalPCA(5); var b=newIncrementalPCA(5)
    for i in 0..<20: a.partialFitPCA(x.slice(0,i,i+1))
    b.partialFitPCA(x.slice(0,20,47))
    a.mergeIncrementalPCA(b)
    check a.pcaSampleCount==47
    let m=a.finalizePCA(3)
    check near(m.totalVar,batch.totalVar)
    check near(m.totalVar,incPca.totalVar,1e-12)
    let z=m.pcaTransform(x); let zb=batch.pcaTransform(x)
    for i in 0..<47:
      for j in 0..<47: check near(dot(z,z,i,j),dot(zb,zb,i,j),2e-5)
    for k in 0..<3:
      check near(m.explained[k],batch.explained[k],2e-6)
      check near(m.explained[k],incPca.explained[k],1e-12)
    let reconstructed=m.pcaInverse(z)
    let restored=decodeClassicModel(encodeClassicModel(m),PCA)
    check same(restored.pcaInverse(restored.pcaTransform(x)),reconstructed)
  test "large offset, strided batches and immutable snapshots":
    let x=matrix(2,5,[1e8'f32,1e8+8,1e8+16,1e8+24,1e8+32,0,1,2,3,4]).transpose
    var a=newIncrementalPCA(2)
    a.partialFitPCA(x.slice(0,0,2))
    let snapshot=a
    let early=a.finalizePCA(1)
    let old=encodeClassicModel(early)
    a.partialFitPCA(x.slice(0,2,5))
    check snapshot.pcaSampleCount==2
    check encodeClassicModel(snapshot.finalizePCA(1))==old
    check encodeClassicModel(early)==old
    let m=a.finalizePCA(2)
    check near(m.totalVar,162.5)
    let z=m.pcaTransform(x)
    check near(dot(z,z,0,4),-260.0)
    check same(m.pcaInverse(z),x.contiguous)
  test "PCA validation, work and memory limits, no mutation on error":
    expect ValueError: discard newIncrementalPCA(high(int))
    expect ValueError: discard newIncrementalPCA(5,maxCovarianceBytes=1)
    var state=newIncrementalPCA(2)
    expect ValueError: discard state.finalizePCA(1)
    state.partialFitPCA(matrix(2,2,[0'f32,1,2,3]))
    let receipt=encodeClassicModel(state.finalizePCA(1))
    expect ValueError: state.partialFitPCA(matrix(1,2,[1'f32,NaN.float32]))
    expect ValueError: state.partialFitPCA(empty([0,2]))
    expect ValueError: state.partialFitPCA(data(2,3))
    expect ValueError: state.partialFitPCA(data(2,2),maxWork=1)
    expect ValueError: state.mergeIncrementalPCA(newIncrementalPCA(3))
    expect ValueError: discard state.finalizePCA(1,maxWork=1)
    check state.pcaSampleCount==2
    check encodeClassicModel(state.finalizePCA(1))==receipt
    let fixed=fitIncrementalPCA(matrix(3,2,[3'f32,4,3,4,3,4]),2,batchSize=1)
    check fixed.totalVar==0 and fixed.explained== @[0.0,0.0]
    expect ValueError: discard fitIncrementalPCA(data(4,2),1,batchSize=0)
  test "full-rank RBF landmark Gram exact and out-of-sample":
    let l=matrix(4,2,[0'f32,0,1,0,0,1,1,1])
    let q=matrix(3,2,[0.25'f32,0.5,1.5,-1,0,1])
    let m=fitNystromLandmarks(l,4,gamma=0.7)
    let z=m.nystromTransform(l); let zq=m.nystromTransform(q)
    for i in 0..<4:
      for j in 0..<4: check near(dot(z,z,i,j),exp(-0.7*dist(l,l,i,j)))
    for i in 0..<3:
      for j in 0..<4: check near(dot(zq,z,i,j),exp(-0.7*dist(q,l,i,j)))
    let standalone=m.nystromTransform(q.slice(0,0,1))
    for j in 0..<4: check standalone.basePtr[j]==zq.basePtr[j]
    let saved=encodeClassicModel(m)
    l.basePtr[0]=100
    check same(zq,m.nystromTransform(q))
    check same(zq,decodeClassicModel(saved,Nystrom).nystromTransform(q))
    check m.nystromTransform(empty([0,2])).shape== @[0,4]
  test "linear kernel spanning landmarks, sampled determinism and striding":
    let landmarks=matrix(2,2,[1'f32,0,0,2])
    let q=data(21,2)
    let m=fitNystromLandmarks(landmarks,2,kpLinear)
    let z=m.nystromTransform(q)
    for i in 0..<21:
      for j in 0..<21: check near(dot(z,z,i,j),dot(q,q,i,j))
    let a=fitNystrom(q,10,5,seed=8)
    let b=fitNystrom(q,10,5,seed=8)
    check encodeClassicModel(a)==encodeClassicModel(b)
    check encodeClassicModel(a)!=encodeClassicModel(fitNystrom(q,10,5,seed=9))
    let strided=q.transpose.contiguous.transpose
    check same(a.nystromTransform(strided),a.nystromTransform(q))
    check encodeClassicModel(a)==encodeClassicModel(fitNystrom(strided,10,5,seed=8))
  test "Nyström rank, budgets, nonfinite data and corrupted persistence":
    let x=data(12,3)
    expect ValueError: discard fitNystrom(x,13,1)
    expect ValueError: discard fitNystrom(x,5,6)
    expect ValueError: discard fitNystrom(x,5,2,gamma=NaN)
    expect ValueError: discard fitNystrom(x,5,2,maxBytes=1)
    expect ValueError: discard fitNystrom(x,5,2,maxWork=1)
    expect ValueError: discard fitNystromLandmarks(matrix(2,1,[1'f32,1]),2)
    let m=fitNystrom(x,6,3)
    expect ValueError: discard m.nystromTransform(x,maxWork=1)
    expect ValueError: discard m.nystromTransform(x,maxOutputBytes=1)
    expect ValueError: discard m.nystromTransform(data(2,2))
    x.basePtr[0]=NaN.float32
    expect ValueError: discard fitNystrom(x,6,3)
    expect ValueError: discard m.nystromTransform(x)
    var w=beginClassicWrite(cmNystrom,classicLimits())
    w.putU32(0); w.putF64(1); w.putTensor(data(2,3))
    w.putTensor(zerosOf[float64]([2,1])); w.putSeq64(@[0.0])
    expect ClassicFormatError: discard decodeClassicModel(finishClassicWrite(move(w)),Nystrom)
  test "pipeline fitting, old PCA wire tag, and persisted Nyström":
    let x=data(40,4); let y=empty([40,1])
    for i in 0..<40: y.basePtr[i]=x.basePtr[i*4]+2*x.basePtr[i*4+1]
    let p=fitPipeline(persistentPipeline([incrementalPcaStep(3,7),nystromStep(12,6,seed=7)],
                                       persistentLinearEstimator(ridge=0.01)),x,y)
    let saved=decodeClassicModel(encodeClassicModel(p),FittedPipeline)
    check p.transformFeatures(x).shape== @[40,6]
    check same(p.predict(x),saved.predict(x))
    check same(p.transformFeatures(x),saved.transformFeatures(x))
    let ordinary=fitPipeline(pipeline([incrementalPcaStep(3,7),nystromStep(12,6,seed=7)],
                                     linearEstimator(ridge=0.01)),x,y)
    check same(p.predict(x),ordinary.predict(x))
  test "one/four threads exact output parity":
    let x=data(256,24)
    let a=newExecutionContext(threads=1,backend=backendScalar,deterministic=true)
    let b=newExecutionContext(threads=4,backend=backendAuto,deterministic=true)
    var one,two:array[2,string]
    withContext(a):
      one[0]=encodeClassicModel(fitIncrementalPCA(x,4,32))
      one[1]=encodeClassicModel(fitNystrom(x,32,12,seed=8))
    withContext(b):
      two[0]=encodeClassicModel(fitIncrementalPCA(x,4,32))
      two[1]=encodeClassicModel(fitNystrom(x,32,12,seed=8))
    check one==two
    shutdown(a); shutdown(b)
