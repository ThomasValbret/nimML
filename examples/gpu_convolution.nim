## Manual resident convolution training with pure primitives, not Model/fit.
import std/[os,json]
import nimml/core/tensor
import nimml/gpu

let selection=if "--cpu-test" in commandLineParams(): oclCpuTest else: oclGpu
let ctx=newOpenClContext(deviceKind=selection,memoryLimit=8*1024*1024)
let info=ctx.deviceInfo
let hx=empty([2,1,5,7])
let target=empty(hx.shape)
for i in 0..<hx.numel:
  hx.basePtr[i]=float32((i*37+11) mod 101-50)/64'f32
  target.basePtr[i]=0.5'f32*hx.basePtr[i]+0.1'f32
let dx=toDevice(ctx,hx)
let dt=toDevice(ctx,target)
var weight=toDevice(ctx,zeros([1,1,3,3]))
var bias=toDevice(ctx,zeros([1]))
let config=openClConv2dConfig(paddingH=1,paddingW=1)
var first,last: float32
try:
  for step in 0..<60:
    var y,loss,upstream,nw,nb: OpenClTensor
    var grad: OpenClConv2dGrads
    try:
      y=conv2d(dx,weight,bias,config)
      loss=mseLoss(y,dt)
      last=toCpu(loss)[0] # Only one scalar readback during the step.
      if step == 0: first=last
      upstream=mseGradient(y,dt)
      grad=conv2dBackward(dx,weight,upstream,config)
      nw=sgdCandidate(weight,grad.weight,0.2'f32)
      nb=sgdCandidate(bias,grad.bias,0.2'f32)
      if not allFinite(nw) or not allFinite(nb):
        raise newException(OpenClNumericalError,"Nonfinite convolution update")
      # Both candidates exist and are valid before replacing either parameter.
      close(weight)
      close(bias)
      weight=nw
      bias=nb
      nw=nil
      nb=nil
    finally:
      close(grad)
      for t in [y,loss,upstream,nw,nb]: close(t)
  doAssert last < first*0.02'f32
finally:
  for t in [weight,bias,dt,dx]: close(t)
  doAssert ctx.deviceBytes == 0
  close(ctx)
let report = %*{"schema":"nimml-opencl-convolution-example/v1","passed":true,
  "steps":60,"initial_loss":first,"last_preupdate_loss":last,
  "device":info.name,"platform":info.platform,"is_gpu":info.isGpu,
  "hardware_qualified":info.isGpu,"nim_version":NimVersion,"commit":getEnv("GITHUB_SHA"),
  "scope":"synthetic same-batch manual convolution SGD, not held-out quality"}
let output=getEnv("NIMML_OPENCL_CONV_EXAMPLE_REPORT")
if output.len > 0: writeFile(output,$report & "\n")
echo "PASS resident convolution example; steps=60 isGpu=",info.isGpu," loss=",last
