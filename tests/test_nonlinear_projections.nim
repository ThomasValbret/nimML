import std/[math,unittest]
import nimml
import nimml/classic/persist_codec

proc matrix(n,d:int;xs:openArray[float32]):Tensor =
  result=empty([n,d])
  doAssert xs.len==result.numel
  for i,v in xs: result.basePtr[i]=v
proc near(a,b:float64;tol=1e-6):bool = abs(a-b)<=tol
proc same(a,b:Tensor):bool =
  if a.shape!=b.shape: return false
  for i in 0..<a.numel:
    if a.basePtr[i]!=b.basePtr[i]: return false
  true
proc dot(x:Tensor;i,j:int):float64 =
  let d=x.shape[1]
  for f in 0..<d: result+=float64(x.basePtr[i*d+f])*float64(x.basePtr[j*d+f])

suite "Nonlinear and randomized projections":
  test "linear kernel spectrum, train centering, ownership and offset":
    let x=matrix(4,1,[0'f32,1,2,3])
    let m=fitKernelPCA(x,1,kpLinear)
    check near(m.kernelPcaEigenvalues[0],5,1e-11)
    let z=m.kernelPcaTransform(x)
    check near(abs(z.basePtr[3]-z.basePtr[0]),3)
    check near(float64(z.basePtr[0])+float64(z.basePtr[1])+float64(z.basePtr[2])+float64(z.basePtr[3]),0)
    let q=matrix(1,1,[4'f32]); let a=m.kernelPcaTransform(q)
    check near(abs(a.basePtr[0]),2.5)
    let batch=m.kernelPcaTransform(matrix(2,1,[4'f32,-10000]))
    check a.basePtr[0]==batch.basePtr[0]
    x.basePtr[3]=100
    check same(m.kernelPcaTransform(q),a)
    check same(decodeClassicModel(encodeClassicModel(m),KernelPCA).kernelPcaTransform(q),a)
    let offset=matrix(4,1,[1e8'f32,1e8'f32+8,1e8'f32+16,1e8'f32+24])
    check near(fitKernelPCA(offset,1,kpLinear).kernelPcaEigenvalues[0],320,1e-8)
  test "RBF two point analytic kernel and out-of-sample":
    let x=matrix(2,1,[0'f32,2])
    let m=fitKernelPCA(x,1,gamma=0.5)
    let lambda=1.0-exp(-2.0)
    check near(m.kernelPcaEigenvalues[0],lambda,1e-12)
    let z=m.kernelPcaTransform(x)
    check near(dot(z,0,0),lambda/2)
    check near(dot(z,0,1),-lambda/2)
    check near(m.kernelPcaTransform(matrix(1,1,[1'f32])).basePtr[0],0)
    check m.kernelPcaTransform(empty([0,1])).shape== @[0,1]
    let tiny=fitKernelPCA(x,1,gamma=1e-25)
    check near(tiny.kernelPcaEigenvalues[0]/4e-25,1.0,1e-12)
  test "Gaussian and Achlioptas approximate Gram, seeded mapping":
    let x=matrix(3,3,[1'f32,0,0,0,1,0,1,1,1])
    for kind in [rpGaussian,rpAchlioptas]:
      let m=fitRandomProjection(x,8192,kind,42)
      let z=m.randomProjectionTransform(x)
      for i in 0..<3:
        for j in 0..<3: check near(dot(z,i,j),dot(x,i,j),0.12)
      check same(z,newRandomProjection(3,8192,kind,42).randomProjectionTransform(x))
      check not same(z,newRandomProjection(3,8192,kind,43).randomProjectionTransform(x))
      check same(z,decodeClassicModel(encodeClassicModel(m),RandomProjection).randomProjectionTransform(x))
      check m.randomProjectionTransform(empty([0,3])).shape== @[0,8192]
  test "Fourier feature kernel approximation, bound, stride, repeatable mapping":
    let x=matrix(3,2,[0'f32,0,1,0,1,2])
    let m=fitRandomFourierFeatures(x,8192,0.5,19)
    let z=m.randomFourierTransform(x)
    for i in 0..<3:
      for j in 0..<3:
        var d=0.0
        for f in 0..<2:
          let delta=float64(x.basePtr[i*2+f])-float64(x.basePtr[j*2+f])
          d+=delta*delta
        check near(dot(z,i,j),exp(-0.5*d),0.04)
    for i in 0..<z.numel: check abs(float64(z.basePtr[i]))<=sqrt(2.0/8192)+1e-8
    check same(z,m.randomFourierTransform(matrix(2,3,[0'f32,1,1,0,0,2]).transpose))
    check same(z,decodeClassicModel(encodeClassicModel(m),RandomFourierFeatures).randomFourierTransform(x))
    check m.randomFourierTransform(empty([0,2])).shape== @[0,8192]
  test "persistent pipeline with all three stages":
    let x=matrix(5,2,[0'f32,0,1,0,0,1,1,1,2,1])
    let y=matrix(5,1,[0'f32,1,2,3,4])
    let spec=persistentPipeline([randomFourierStep(12,0.3,42),kernelPcaStep(3,kpLinear),randomProjectionStep(4,rpGaussian,17)],persistentLinearEstimator(ridge=0.01))
    let p=fitPipeline(spec,x,y)
    let restored=decodeClassicModel(encodeClassicModel(p),FittedPipeline)
    check p.transformFeatures(x).shape== @[5,4]
    check same(p.transformFeatures(x),restored.transformFeatures(x))
    check same(p.predict(x),restored.predict(x))
    check same(p.transformFeatures(x),fitPipeline(spec,x,y,newRng(99)).transformFeatures(x))
  test "validation and budget guards":
    let x=matrix(3,2,[0'f32,0,1,0,0,1])
    expect ValueError: discard fitKernelPCA(x,3)
    expect ValueError: discard fitKernelPCA(x,1,gamma=0)
    expect ValueError: discard fitKernelPCA(x,1,maxSamples=2)
    expect ValueError: discard fitKernelPCA(x,1,maxKernelBytes=31)
    expect ValueError: discard fitKernelPCA(x,1,maxDistancePairs=8)
    expect ValueError: discard fitKernelPCA(x,1,maxWork=1)
    expect ValueError: discard fitKernelPCA(matrix(3,1,[1'f32,1,1]),1)
    let m=fitKernelPCA(x,1)
    expect ValueError: discard m.kernelPcaTransform(x,maxDistancePairs=1)
    expect ValueError: discard m.kernelPcaTransform(x,maxWork=1)
    expect ValueError: discard m.kernelPcaTransform(empty([0,1]))
    expect ValueError: discard newRandomProjection(high(int),2)
    expect ValueError: discard newRandomFourierFeatures(2,0)
    expect ValueError: discard newRandomFourierFeatures(2,3,gamma=NaN)
    let r=newRandomProjection(2,3)
    expect ValueError: discard r.randomProjectionTransform(x,maxWork=1)
    expect ValueError: discard r.randomProjectionTransform(matrix(1,2,[NaN.float32,0]))
    var w=beginClassicWrite(cmRandomProjection,classicLimits())
    w.putU32(99); w.putTensor(emptyOf[float64]([2,3]))
    expect ClassicFormatError: discard decodeClassicModel(finishClassicWrite(move(w)),RandomProjection)
    var fw=beginClassicWrite(cmRandomFourierFeatures,classicLimits())
    fw.putF64(1); fw.putTensor(zerosOf[float64]([2,3])); fw.putSeq64(@[0.0,1.0,9.0])
    expect ClassicFormatError: discard decodeClassicModel(finishClassicWrite(move(fw)),RandomFourierFeatures)
  test "FP64 eigen solver magnitude and residual":
    let a=emptyOf[float64]([2,2])
    a.basePtr[0]=1e70; a.basePtr[1]=2e69; a.basePtr[2]=2e69; a.basePtr[3]=3e70
    var e,v:TensorOf[float64]
    eigh64(a,e,v)
    for i in 0..<2:
      for c in 0..<2:
        let av=a.basePtr[i*2]*v.basePtr[c]+a.basePtr[i*2+1]*v.basePtr[2+c]
        check near(av/1e70,e.basePtr[c]*v.basePtr[i*2+c]/1e70,1e-12)
  test "one versus four threads exact equality":
    let x=empty([80,12]); let r=newRng(23)
    for i in 0..<x.numel: x.basePtr[i]=r.normal()
    let a=newExecutionContext(threads=1,backend=backendScalar,deterministic=true)
    let b=newExecutionContext(threads=4,backend=backendAuto,deterministic=true)
    var one,two:array[3,Tensor]
    withContext(a):
      one[0]=fitKernelPCA(x,4).kernelPcaTransform(x)
      one[1]=newRandomProjection(12,100,seed=8).randomProjectionTransform(x)
      one[2]=newRandomFourierFeatures(12,100,seed=8).randomFourierTransform(x)
    withContext(b):
      two[0]=fitKernelPCA(x,4).kernelPcaTransform(x)
      two[1]=newRandomProjection(12,100,seed=8).randomProjectionTransform(x)
      two[2]=newRandomFourierFeatures(12,100,seed=8).randomFourierTransform(x)
    for i in 0..<3: check same(one[i],two[i])
    shutdown(a); shutdown(b)
