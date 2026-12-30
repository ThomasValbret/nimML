## Actual OpenCL execution. FP64 oracle is independent of CPU optimizers.
import std/[math,os,json,tempfiles]
import nimml
import nimml/gpu

template rejected(body: untyped) =
  block:
    var failed=false
    try: body
    except OpenClError: failed=true
    doAssert failed

proc matrix(shape: openArray[int]; values: openArray[float32]): Tensor =
  result=empty(shape)
  doAssert result.numel==values.len
  for i,v in values: result.basePtr[i]=v

proc check(actual: Tensor; expected: seq[float64]) =
  doAssert actual.numel==expected.len
  for i,v in expected:
    let x=float64(actual.contiguous.basePtr[i])
    doAssert classify(x) notin {fcNan,fcInf,fcNegInf}
    doAssert abs(x-v) <= 3e-5+3e-4*abs(v), $i & ": " & $x & " != " & $v

proc exact(a,b: Tensor) =
  doAssert a.shape==b.shape
  for i in 0..<a.numel:
    doAssert cast[uint32](a.basePtr[i])==cast[uint32](b.basePtr[i])

type Params = tuple[weights,biases: seq[Tensor]]
proc exact(a,b: Params) =
  doAssert a.weights.len==b.weights.len and a.biases.len==b.biases.len
  for i in 0..<a.weights.len:
    exact(a.weights[i],b.weights[i]); exact(a.biases[i],b.biases[i])
proc exact(a,b: OpenClOptimizerSnapshot) =
  doAssert a.config==b.config and a.steps==b.steps
  for (left,right) in [(a.firstWeights,b.firstWeights),
      (a.secondWeights,b.secondWeights),(a.firstBiases,b.firstBiases),
      (a.secondBiases,b.secondBiases)]:
    doAssert left.len==right.len
    for i in 0..<left.len: exact(left[i],right[i])

let selection=getEnv("NIMML_OPENCL_TEST_DEVICE","gpu")
doAssert selection in ["cpu","gpu"]
let kind=if selection=="cpu": oclCpuTest else: oclGpu
let ctx=newOpenClContext(deviceKind=kind,memoryLimit=32*1024*1024)
let info=ctx.deviceInfo
doAssert info.isGpu==(kind==oclGpu)
var cases=0

# Two Dense layers; reference parameters are [W0,b0,W1,b1].
proc oracleStep(p,m,v: var seq[seq[float64]]; config: OpenClOptimizerConfig;
                step: int; lr: float32; x,y: Tensor): float64 =
  var hidden: array[9,float64]
  var pre: array[9,float64]
  var dy: array[6,float64]
  var grads = @[newSeq[float64](6),newSeq[float64](3),
                 newSeq[float64](6),newSeq[float64](2)]
  for row in 0..<3:
    for h in 0..<3:
      var z=p[1][h]
      for j in 0..<2: z+=float64(x[row,j])*p[0][j*3+h]
      pre[row*3+h]=z
      hidden[row*3+h]=max(0.0,z)
    for outCol in 0..<2:
      var z=p[3][outCol]
      for h in 0..<3: z+=hidden[row*3+h]*p[2][h*2+outCol]
      let delta=z-float64(y[row,outCol])
      result+=delta*delta/6.0
      dy[row*2+outCol]=2*delta/6.0
      grads[3][outCol]+=dy[row*2+outCol]
      for h in 0..<3: grads[2][h*2+outCol]+=hidden[row*3+h]*dy[row*2+outCol]
    for h in 0..<3:
      var dh=0.0
      for outCol in 0..<2: dh+=dy[row*2+outCol]*p[2][h*2+outCol]
      if pre[row*3+h]<=0: dh=0
      grads[1][h]+=dh
      for j in 0..<2: grads[0][j*3+h]+=float64(x[row,j])*dh
  let b1=float64(config.beta1)
  let b2=float64(config.beta2)
  let wd=float64(config.weightDecay)
  for layer in 0..<4:
    for j in 0..<p[layer].len:
      var g=grads[layer][j]
      if config.kind==oclAdam: g+=wd*p[layer][j]
      m[layer][j]=b1*m[layer][j]+(1-b1)*g
      v[layer][j]=b2*v[layer][j]+(1-b2)*g*g
      if config.kind==oclAdamW: p[layer][j]*=1-float64(lr)*wd
      p[layer][j]-=float64(lr)*(m[layer][j]/(1-pow(b1,float64(step)))) /
          (sqrt(v[layer][j]/(1-pow(b2,float64(step))))+float64(config.epsilon))

block trajectories:
  let x=matrix([3,2],[0.2'f32,-0.5,0.7,0.4,-0.3,0.8])
  let y=matrix([3,2],[0.3'f32,-0.1,0.4,0.9,-0.2,0.5])
  let w0=matrix([2,3],[0.4'f32,-0.2,0.3,0.1,0.5,-0.4])
  let b0=matrix([3],[0.4'f32,0.3,0.5])
  let w1=matrix([3,2],[0.2'f32,-0.3,0.4,0.1,-0.2,0.5])
  let b1=matrix([2],[0.1'f32,-0.2])
  let dx=toDevice(ctx,x)
  let dy=toDevice(ctx,y)
  for config in [openClAdam(),openClAdam(weightDecay=0.03'f32),
                 openClAdamW(weightDecay=0.03'f32),
                 openClAdamW(beta1=0,beta2=0,epsilon=1e-4'f32)]:
    let model=newOpenClMlp(ctx,[w0,w1],[b0,b1],optimizer=config)
    doAssert model.optimizerConfig==config
    doAssert model.optimizerStateToCpu.firstWeights.len==0
    var p,m,v: seq[seq[float64]]
    for tensor in [w0,b0,w1,b1]:
      var values: seq[float64]
      for j in 0..<tensor.numel: values.add(float64(tensor.basePtr[j]))
      p.add(values); m.add(newSeq[float64](values.len)); v.add(newSeq[float64](values.len))
    for step in 1..12:
      let rate=if step<=6: 0.01'f32 else: 0.003'f32
      let expected=oracleStep(p,m,v,config,step,rate,x,y)
      let observed=trainStep(model,dx,dy,learningRate=rate)
      doAssert abs(float64(observed)-expected)<3e-5+3e-4*abs(expected)
      let params=model.parametersToCpu
      let state=model.optimizerStateToCpu
      doAssert state.steps==step and state.config==config
      for i in 0..<2:
        check(params.weights[i],p[2*i]); check(params.biases[i],p[2*i+1])
        check(state.firstWeights[i],m[2*i]); check(state.firstBiases[i],m[2*i+1])
        check(state.secondWeights[i],v[2*i]); check(state.secondBiases[i],v[2*i+1])
    let before=model.optimizerStateToCpu
    let snapshot=model.optimizerStateToCpu
    snapshot.firstWeights[0].fill(777)
    exact(before,model.optimizerStateToCpu)
    close(model)
    inc cases
  close(dx); close(dy)

block decaySemantics:
  let x=toDevice(ctx,zeros([1,1]))
  let y=toDevice(ctx,zeros([1,1]))
  for config in [openClAdam(weightDecay=0.1'f32),openClAdamW(weightDecay=0.1'f32)]:
    let model=newOpenClMlp(ctx,[ones([1,1])],[zeros([1])],optimizer=config)
    doAssert trainStep(model,x,y,0.01'f32)==0
    let state=model.optimizerStateToCpu
    let weight=model.parametersToCpu.weights[0][0,0]
    if config.kind==oclAdamW:
      doAssert abs(weight-0.999'f32)<1e-6
      doAssert state.firstWeights[0][0,0]==0 and state.secondWeights[0][0,0]==0
    else:
      doAssert abs(weight-0.99'f32)<1e-6
      doAssert state.firstWeights[0][0,0]>0 and state.secondWeights[0][0,0]>0
    close(model)
    inc cases
  close(x); close(y)

block rollback:
  let zero=toDevice(ctx,zeros([1,1]))
  let huge=toDevice(ctx,full([1,1],1e20'f32))
  let one=toDevice(ctx,ones([1,1]))
  for initialized in [false,true]:
    let model=newOpenClMlp(ctx,[zeros([1,1])],[zeros([1])],optimizer=openClAdamW())
    if initialized: discard trainStep(model,zero,zero)
    let params=model.parametersToCpu
    let state=model.optimizerStateToCpu
    let bytes=ctx.deviceBytes
    # Loss and gradient are finite, but g^2 overflows the FP32 second moment.
    var numerical=false
    try: discard trainStep(model,huge,one)
    except OpenClNumericalError: numerical=true
    doAssert numerical
    exact(params,model.parametersToCpu); exact(state,model.optimizerStateToCpu)
    doAssert ctx.deviceBytes==bytes
    for rate in [0'f32,-1'f32,float32(NaN),float32(Inf)]:
      rejected: discard trainStep(model,zero,zero,rate)
    exact(state,model.optimizerStateToCpu)
    let twin=newOpenClMlp(ctx,[zeros([1,1])],[zeros([1])],optimizer=openClAdamW())
    if initialized: discard trainStep(twin,zero,zero)
    discard trainStep(model,one,one,0.01'f32)
    discard trainStep(twin,one,one,0.01'f32)
    exact(model.parametersToCpu,twin.parametersToCpu)
    exact(model.optimizerStateToCpu,twin.optimizerStateToCpu)
    close(model); close(twin)
    inc cases
  close(zero); close(huge); close(one)

block partialCandidateRollback:
  # The last layer stages valid parameters/moments before the first layer's
  # squared gradient overflows. Commit must cover the ENTIRE model.
  let zero=toDevice(ctx,zeros([1,1]))
  let huge=toDevice(ctx,full([1,1],1e20'f32))
  let one=toDevice(ctx,ones([1,1]))
  for initialized in [false,true]:
    let model=newOpenClMlp(ctx,[zeros([1,1]),ones([1,1])],
                           [ones([1]),zeros([1])],optimizer=openClAdam())
    if initialized: discard trainStep(model,zero,one)
    let params=model.parametersToCpu
    let state=model.optimizerStateToCpu
    let bytes=ctx.deviceBytes
    var numerical=false
    try: discard trainStep(model,huge,zero)
    except OpenClNumericalError: numerical=true
    doAssert numerical and ctx.deviceBytes==bytes
    exact(params,model.parametersToCpu)
    exact(state,model.optimizerStateToCpu)
    close(model)
    inc cases
  close(zero); close(huge); close(one)

block validationAndBudget:
  let before=ctx.deviceBytes
  rejected: discard openClAdam(beta1=1)
  rejected: discard openClAdam(beta2= -0.1'f32)
  rejected: discard openClAdam(epsilon=0)
  rejected: discard openClAdamW(weightDecay= -1)
  rejected: discard openClAdamW(beta1=float32(NaN))
  var invalid=openClAdam()
  invalid.epsilon=float32(Inf)
  rejected: discard newOpenClMlp(ctx,[ones([1,1])],[zeros([1])],optimizer=invalid)
  doAssert ctx.deviceBytes==before
  let small=newOpenClContext(deviceKind=kind,memoryLimit=32)
  let model=newOpenClMlp(small,[zeros([1,1])],[zeros([1])],optimizer=openClAdam())
  let x=toDevice(small,ones([1,1]))
  let y=toDevice(small,ones([1,1]))
  let params=model.parametersToCpu
  let state=model.optimizerStateToCpu
  let bytes=small.deviceBytes
  var limited=false
  try: discard trainStep(model,x,y)
  except OpenClMemoryError: limited=true
  doAssert limited and small.deviceBytes==bytes
  exact(params,model.parametersToCpu); exact(state,model.optimizerStateToCpu)
  close(model); close(x); close(y)
  doAssert small.deviceBytes==0
  close(small)
  inc cases

block modelApi:
  let source=sequential(dense(1,1))
  for value in source.params: value.fill(0)
  var config=openClAdamW(weightDecay=0.02'f32)
  let trained=toOpenCl(source,ctx,optimizer=config)
  let resident=toOpenCl(source,ctx,optimizer=config)
  config.weightDecay=10
  doAssert trained.optimizerConfig.weightDecay==0.02'f32
  let x=matrix([5,1],[-1'f32,-0.5,0,0.5,1])
  let y=matrix([5,1],[-1'f32,0,1,2,3])
  let history=fit(trained,x,y,epochs=3,batchSize=2,learningRate=0.03'f32,shuffle=false)
  for epoch in 0..<3:
    for first in [0,2,4]:
      let last=min(first+2,5)
      let dx=toDevice(ctx,x.slice(0,first,last))
      let dy=toDevice(ctx,y.slice(0,first,last))
      discard trainStep(resident,dx,dy,learningRate=0.03'f32)
      close(dx); close(dy)
  doAssert history.trainLoss.len==3 and trained.trainingSteps==9
  exact(trained.parametersToCpu,resident.parametersToCpu)
  exact(trained.optimizerStateToCpu,resident.optimizerStateToCpu)
  let bytes=ctx.deviceBytes
  discard evaluate(trained,x,y)
  doAssert ctx.deviceBytes==bytes and trained.trainingSteps==9
  let dir=createTempDir("nimml-opencl-adam-","")
  try:
    let path=dir / "model.safetensors"
    saveModel(trained,path)
    let restored=loadOpenClModel(ctx,path,optimizer=openClAdamW(weightDecay=0.02'f32))
    exact(trained.parametersToCpu,restored.parametersToCpu)
    doAssert restored.trainingSteps==0
    doAssert restored.optimizerStateToCpu.firstWeights.len==0
    close(restored)
  finally: removeDir(dir)
  for p in source.params:
    for i in 0..<p.numel: doAssert p.basePtr[i]==0
  close(trained); close(resident)
  inc cases

doAssert ctx.deviceBytes==0
close(ctx)
let report = %*{"schema":"nimml-opencl-adam/v1","cases":cases,"passed":true,
  "device":info.name,"platform":info.platform,"is_gpu":info.isGpu,
  "hardware_qualified":info.isGpu,"nim_version":NimVersion,
  "commit":getEnv("GITHUB_SHA"),"oracle":"independent scalar FP64",
  "trajectory_steps":12,"configurations":4}
let path=getEnv("NIMML_OPENCL_ADAM_REPORT")
if path.len>0: writeFile(path,$report & "\n")
echo "PASS OpenCL Adam/AdamW: ",cases," scenarios, isGpu=",info.isGpu
shutdownPool()
