## Actual OpenCL execution; PoCL CPU is explicit, never GPU hardware proof.
import std/[math,os,json]
import nimml/core/tensor
import nimml/gpu

template rejected(body: untyped) =
  block:
    var failed=false
    try: body
    except OpenClError: failed=true
    doAssert failed

proc near(value,expected: float64; tolerance=1e-4) =
  doAssert classify(value) notin {fcNan,fcInf,fcNegInf}
  doAssert abs(value-expected) <= tolerance*(1+abs(expected)), $value & " != " & $expected

proc patterned(dims: openArray[int]; salt=0): Tensor =
  result=empty(dims)
  for i in 0..<result.numel: result.basePtr[i]=float32((i*7+salt) mod 19-9)/32'f32

proc compare(a: Tensor; b: TensorF64) =
  doAssert a.shape == b.shape
  for i in 0..<a.numel: near(float64(a.basePtr[i]),b.basePtr[i])

proc exact(a,b: Tensor) =
  doAssert a.shape == b.shape
  for i in 0..<a.numel: doAssert cast[uint32](a.basePtr[i]) == cast[uint32](b.basePtr[i])

type RefLayer = object
  w,b: TensorF64

proc referenceStep(layers: var seq[RefLayer]; x,y: TensorF64; rate: float64): float64 =
  ## Independent scalar FP64 forward/VJP, no NimML GEMM/autograd/optimizer.
  var acts = @[x]
  for li,layer in layers:
    let input=acts[^1]
    let outp=emptyOf[float64]([x.shape[0],layer.w.shape[1]])
    for r in 0..<outp.shape[0]:
      for j in 0..<outp.shape[1]:
        var value=layer.b.basePtr[j]
        for k in 0..<input.shape[1]: value+=input[r,k]*layer.w[k,j]
        if li<layers.high: value=max(0.0,value)
        outp[r,j]=value
    acts.add(outp)
  var upstream=emptyOf[float64](y.shape)
  for i in 0..<y.numel:
    let delta=acts[^1].basePtr[i]-y.basePtr[i]
    result+=delta*delta/float64(y.numel)
    upstream.basePtr[i]=2*delta/float64(y.numel)
  for li in countdown(layers.high,0):
    let input=acts[li]
    let dw=zerosOf[float64](layers[li].w.shape)
    let db=zerosOf[float64](layers[li].b.shape)
    let dx=zerosOf[float64](input.shape)
    for r in 0..<input.shape[0]:
      for j in 0..<upstream.shape[1]:
        let adjoint = if li<layers.high and acts[li+1][r,j]<=0: 0.0 else: upstream[r,j]
        db.basePtr[j]+=adjoint
        for k in 0..<input.shape[1]:
          dw[k,j]=dw[k,j]+input[r,k]*adjoint
          dx[r,k]=dx[r,k]+layers[li].w[k,j]*adjoint
    for i in 0..<dw.numel: layers[li].w.basePtr[i]-=rate*dw.basePtr[i]
    for i in 0..<db.numel: layers[li].b.basePtr[i]-=rate*db.basePtr[i]
    upstream=dx

let selection=getEnv("NIMML_OPENCL_TEST_DEVICE","gpu")
doAssert selection in ["cpu","gpu"]
let kind = if selection == "cpu": oclCpuTest else: oclGpu
let ctx=newOpenClContext(deviceKind=kind,memoryLimit=32*1024*1024)
let info=ctx.deviceInfo
doAssert info.isGpu == (kind == oclGpu)
var cases=0

block primitives:
  for (rows,cols) in [(1,1),(9,17),(17,19),(0,7),(7,0)]:
    let host=patterned([rows,cols])
    let dev=toDevice(ctx,host)
    let tr=transpose(dev)
    let trHost=toCpu(tr)
    let sums=sumRows(dev)
    let sumHost=toCpu(sums)
    doAssert trHost.shape == @[cols,rows] and sumHost.shape == @[cols]
    for j in 0..<cols:
      var total=0.0
      for r in 0..<rows:
        doAssert trHost[j,r] == host[r,j]
        total+=float64(host[r,j])
      near(float64(sumHost[j]),total)
    for value in [dev,tr,sums]: close(value)
    inc cases
  for count in [1,255,256,257,513]:
    let host=patterned([count])
    let target=patterned([count],3)
    let dev=toDevice(ctx,host)
    let truth=toDevice(ctx,target)
    let loss=mseLoss(dev,truth)
    let grad=mseGradient(dev,truth)
    let actual=toCpu(grad)
    var expected=0.0
    for i in 0..<count:
      let delta=float64(host[i])-float64(target[i])
      expected+=delta*delta/float64(count)
      near(float64(actual[i]),2*delta/float64(count))
    near(float64(toCpu(loss)[0]),expected)
    doAssert allFinite(dev)
    let next=sgdCandidate(dev,grad,0.125'f32)
    let nextHost=toCpu(next)
    for i in 0..<count: near(float64(nextHost[i]),float64(host[i])-0.125*float64(actual[i]))
    exact(toCpu(dev),host)
    for value in [dev,truth,loss,grad,next]: close(value)
    inc cases
  let invalid=ones([513])
  invalid[512]=float32(NaN)
  let bad=toDevice(ctx,invalid)
  doAssert not allFinite(bad)
  close(bad)
  invalid[512]=float32(Inf)
  let infinity=toDevice(ctx,invalid)
  doAssert not allFinite(infinity)
  close(infinity)
  let emptyDev=toDevice(ctx,zeros([0,2]))
  rejected: discard mseLoss(emptyDev,emptyDev)
  rejected: discard mseGradient(emptyDev,emptyDev)
  rejected: discard sgdCandidate(emptyDev,emptyDev,float32(NaN))
  rejected: discard sgdCandidate(emptyDev,emptyDev,0'f32)
  close(emptyDev)
  inc cases

block denseGradients:
  for (batch,ni,no) in [(5,3,4),(9,17,11),(0,3,4)]:
    let x=patterned([batch,ni])
    let w=patterned([ni,no],1)
    let bias=patterned([no],3)
    let g=patterned([batch,no],7)
    let dx=toDevice(ctx,x)
    let dw=toDevice(ctx,w)
    let db=toDevice(ctx,bias)
    let upstream=toDevice(ctx,g)
    for useRelu in [false,true]:
      let output=dense(dx,dw,db,useRelu=useRelu)
      let saved=toCpu(output)
      let grads=denseBackward(dx,dw,upstream,if useRelu:output else:nil)
      let inputGrad=toCpu(grads.input)
      let weightGrad=toCpu(grads.weight)
      let biasGrad=toCpu(grads.bias)
      for k in 0..<ni:
        for j in 0..<no:
          var expected=0.0
          for r in 0..<batch:
            if not useRelu or saved[r,j]>0: expected+=float64(x[r,k])*float64(g[r,j])
          near(float64(weightGrad[k,j]),expected)
      for j in 0..<no:
        var expected=0.0
        for r in 0..<batch:
          if not useRelu or saved[r,j]>0: expected+=float64(g[r,j])
        near(float64(biasGrad[j]),expected)
      for r in 0..<batch:
        for k in 0..<ni:
          var expected=0.0
          for j in 0..<no:
            if not useRelu or saved[r,j]>0: expected+=float64(w[k,j])*float64(g[r,j])
          near(float64(inputGrad[r,k]),expected)
      close(grads)
      close(output)
      inc cases
    for value in [dx,dw,db,upstream]: close(value)

block twoLayerTrajectory:
  let w1=patterned([2,3],3)
  let b1=full([3],0.2'f32)
  let w2=patterned([3,1],7)
  let b2=full([1],0.1'f32)
  let hostX=patterned([5,2],11)
  let hostY=patterned([5,1],2)
  let x=toDevice(ctx,hostX)
  let y=toDevice(ctx,hostY)
  let model=newOpenClMlp(ctx,[w1,w2],[b1,b2])
  var reference = @[RefLayer(w:w1.to(float64),b:b1.to(float64)),
                    RefLayer(w:w2.to(float64),b:b2.to(float64))]
  let expectedX=hostX.to(float64)
  let expectedY=hostY.to(float64)
  let steady=ctx.deviceBytes
  for step in 0..<12:
    let expected=referenceStep(reference,expectedX,expectedY,float64(0.05'f32))
    near(float64(trainStep(model,x,y,0.05'f32)),expected)
    let snapshot=parametersToCpu(model)
    for i in 0..<2:
      compare(snapshot.weights[i],reference[i].w)
      compare(snapshot.biases[i],reference[i].b)
    doAssert model.trainingSteps == step+1 and ctx.deviceBytes == steady
  let snapshot=parametersToCpu(model)
  rejected: discard trainStep(model,x,x)
  rejected: discard trainStep(model,x,y,-0.1'f32)
  let invalid=hostY.to(float32)
  invalid[0,0]=float32(NaN)
  let bad=toDevice(ctx,invalid)
  rejected: discard trainStep(model,x,bad)
  close(bad)
  let after=parametersToCpu(model)
  for i in 0..<2:
    exact(snapshot.weights[i],after.weights[i])
    exact(snapshot.biases[i],after.biases[i])
  doAssert model.trainingSteps == 12 and ctx.deviceBytes == steady
  close(model)
  close(model)
  rejected: discard predict(model,x)
  close(x)
  close(y)
  inc cases

block linearConvergence:
  let hx=empty([5,1])
  let hy=empty([5,1])
  for i in 0..<5:
    hx[i,0]=float32(i-2)*0.5'f32
    hy[i,0]=2*hx[i,0]+1
  let x=toDevice(ctx,hx)
  let y=toDevice(ctx,hy)
  let model=newOpenClMlp(ctx,[zeros([1,1])],[zeros([1])])
  let startLoss=trainStep(model,x,y,0.1'f32)
  var last=startLoss
  for i in 1..<60: last=trainStep(model,x,y,0.1'f32)
  doAssert last < startLoss*0.001'f32
  let prediction=predict(model,x)
  let got=toCpu(prediction)
  for i in 0..<5: near(float64(got[i,0]),float64(hy[i,0]),0.005)
  close(prediction)
  close(model)
  close(x)
  close(y)
  inc cases

block allocationRollback:
  var failures=0
  for budget in [128,192,256,320,512]:
    let limited=newOpenClContext(deviceKind=kind,memoryLimit=budget)
    let model=newOpenClMlp(limited,[ones([2,3]),ones([3,1])],[zeros([3]),zeros([1])])
    let x=toDevice(limited,ones([2,2]))
    let y=toDevice(limited,zeros([2,1]))
    let before=parametersToCpu(model)
    let used=limited.deviceBytes
    try: discard trainStep(model,x,y,0.1'f32)
    except OpenClMemoryError:
      inc failures
      doAssert model.trainingSteps == 0
      let after=parametersToCpu(model)
      for i in 0..<2:
        exact(before.weights[i],after.weights[i])
        exact(before.biases[i],after.biases[i])
    doAssert limited.deviceBytes == used
    close(model)
    close(x)
    close(y)
    doAssert limited.deviceBytes == 0
    close(limited)
  doAssert failures>=2
  inc cases

block nonfiniteCandidateRollback:
  let model=newOpenClMlp(ctx,[ones([1,1])],[zeros([1])])
  let x=toDevice(ctx,full([1,1],2'f32))
  let y=toDevice(ctx,zeros([1,1]))
  let snapshot=parametersToCpu(model)
  let used=ctx.deviceBytes
  rejected: discard trainStep(model,x,y,3e38'f32)
  doAssert model.trainingSteps == 0 and ctx.deviceBytes == used
  let after=parametersToCpu(model)
  exact(snapshot.weights[0],after.weights[0])
  exact(snapshot.biases[0],after.biases[0])
  close(model)
  close(x)
  close(y)
  inc cases

block foreignAndClosed:
  let other=newOpenClContext(deviceKind=kind)
  let model=newOpenClMlp(ctx,[ones([1,1])],[zeros([1])])
  let foreign=toDevice(other,ones([2,1]))
  rejected: discard trainStep(model,foreign,foreign)
  close(other)
  rejected: discard allFinite(foreign)
  close(foreign)
  close(model)
  inc cases

doAssert ctx.deviceBytes == 0
close(ctx)
let report = %*{"schema":"nimml-opencl-training/v1","cases":cases,
  "passed":true,"device":info.name,"platform":info.platform,"is_gpu":info.isGpu,
  "nim_version":NimVersion,"commit":getEnv("GITHUB_SHA"),
  "reference":"independent FP64 loops","hardware_qualified":info.isGpu}
let reportPath=getEnv("NIMML_OPENCL_TRAIN_REPORT")
if reportPath.len>0: writeFile(reportPath,$report & "\n")
echo "PASS OpenCL training: ",cases," scenarios, isGpu=",info.isGpu
