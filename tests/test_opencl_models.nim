## High-level adapter qualification on a REQUIRED real OpenCL implementation.
## PoCL CPU is explicit and is never reported as physical-GPU qualification.
import std/[math,os,tempfiles,json]
import nimml
import nimml/gpu

template rejected(body: untyped) =
  block:
    var failed = false
    try: body
    except ValueError: failed = true
    doAssert failed

proc closeT(a,b: Tensor; atol=3e-5) =
  doAssert a.shape == b.shape
  let ac = a.contiguous
  let bc = b.contiguous
  for i in 0..<a.numel:
    let x = float64(ac.basePtr[i])
    let y = float64(bc.basePtr[i])
    doAssert classify(x) notin {fcNan,fcInf,fcNegInf}
    doAssert abs(x-y) <= atol+atol*abs(y), $i & ": " & $x & " != " & $y

proc exact(a,b: Tensor) =
  doAssert a.shape == b.shape
  let ac = a.contiguous
  let bc = b.contiguous
  for i in 0..<a.numel:
    doAssert cast[uint32](ac.basePtr[i]) == cast[uint32](bc.basePtr[i])

proc modelFixture(): Model =
  result = sequential(dense(2,4,"hidden"),activationLayer("relu","gate"),
                      dense(4,2,"output"))
  result.name = "Portable regression"
  for j,p in result.params:
    for i in 0..<p.numel:
      p.basePtr[i] = float32((i*3+j*5) mod 13-6)/32'f32

proc xy(): tuple[x,y: Tensor] =
  result.x = empty([7,2])
  result.y = empty([7,2])
  for i in 0..<7:
    let v = float32(i-3)/4'f32
    result.x[i,0] = v
    result.x[i,1] = 0.25'f32-v
    result.y[i,0] = 0.5'f32+v
    result.y[i,1] = -0.25'f32+2*v

proc equalModels(a,b: Model; tolerance=3e-5) =
  doAssert a.layers.len == b.layers.len and a.params.len == b.params.len
  for i,p in a.params: closeT(p,b.params[i],tolerance)

type CustomDense = ref object of DenseLayer

let selection = getEnv("NIMML_OPENCL_TEST_DEVICE","gpu")
doAssert selection in ["cpu","gpu"]
let kind = if selection == "cpu": oclCpuTest else: oclGpu
let ctx = newOpenClContext(deviceKind=kind,memoryLimit=64*1024*1024)
let info = ctx.deviceInfo
doAssert info.isGpu == (kind == oclGpu)
let dir = createTempDir("nimml-opencl-models-","")
var cases = 0
try:
  block modelSnapshots:
    let cpu = modelFixture()
    let (x,y) = xy()
    let expected = predict(cpu,x)
    let gpu = toOpenCl(cpu,ctx)
    doAssert trainingSteps(gpu) == 0
    closeT(predict(gpu,x),expected)
    let snapshot = toCpuModel(gpu)
    doAssert not isConfigured(snapshot) and not snapshot.isTraining
    doAssert snapshot.name == cpu.name
    for i,l in snapshot.layers: doAssert l.name == cpu.layers[i].name
    for g in snapshot.grads:
      for i in 0..<g.numel: doAssert g.basePtr[i] == 0
    for i,p in snapshot.params:
      exact(p,cpu.params[i])
      doAssert not sameBuffer(p,cpu.params[i])
    cpu.params[0].fill(42)
    snapshot.params[0].fill(-42)
    closeT(predict(gpu,x),expected)
    close(gpu)
    close(gpu)
    rejected: discard predict(gpu,x)
    rejected: discard toCpuModel(gpu)
    doAssert ctx.deviceBytes == 0
    inc cases

  block minibatchParity:
    let cpu = modelFixture()
    let gpu = toOpenCl(cpu,ctx)
    let (x,y) = xy()
    configure(cpu,sgd(lr=0.03'f32),lossMSE(),prepareOptimizations=false)
    let gh = fit(gpu,x,y,epochs=4,batchSize=3,learningRate=0.03'f32,
                 seed=11'u64,valX=x,valY=y)
    let ch = fit(cpu,x,y,epochs=4,batchSize=3,seed=11'u64,
                 valX=x,valY=y,verbose=false)
    doAssert gh.trainLoss.len == 4 and gh.valLoss.len == 4 and gh.wallSec.len == 4
    doAssert gh.metricHistory.len == 4 and trainingSteps(gpu) == 12
    for i in 0..<4:
      doAssert abs(gh.trainLoss[i]-ch.trainLoss[i]) < 3e-5
      doAssert abs(gh.valLoss[i]-ch.valLoss[i]) < 3e-5
    equalModels(toCpuModel(gpu),cpu)
    let prediction = predict(gpu,x)
    let expectedMse = meanSquaredError(prediction,y)
    let count = trainingSteps(gpu)
    for size in [1,3,7,128]:
      let score = evaluate(gpu,x,y,batchSize=size)
      doAssert abs(float64(score.loss)-expectedMse) < 3e-5
      doAssert score.metrics.len == 1 and score.metrics[0][0] == "rmse"
      doAssert abs(float64(score.metrics[0][1])-sqrt(expectedMse)) < 3e-5
      doAssert trainingSteps(gpu) == count
    close(gpu)
    doAssert ctx.deviceBytes == 0
    inc cases

  block shuffleReproducibility:
    let cpu = modelFixture()
    let a = toOpenCl(cpu,ctx)
    let b = toOpenCl(cpu,ctx)
    let (x,y) = xy()
    let ha = fit(a,x,y,epochs=3,batchSize=2,seed=19'u64)
    let hb = fit(b,x,y,epochs=3,batchSize=2,seed=19'u64)
    doAssert ha.trainLoss == hb.trainLoss
    let pa = parametersToCpu(a)
    let pb = parametersToCpu(b)
    for i,w in pa.weights:
      exact(w,pb.weights[i])
      exact(pa.biases[i],pb.biases[i])
    close(a)
    close(b)
    doAssert ctx.deviceBytes == 0
    inc cases

  block residentParityAndCheckpoints:
    let source = modelFixture()
    let a = toOpenCl(source,ctx)
    let b = toOpenCl(source,ctx)
    let (x,y) = xy()
    let dx = toDevice(ctx,x)
    let dy = toDevice(ctx,y)
    let resident = fit(a,dx,dy,epochs=3,learningRate=0.02'f32)
    let batches = fit(b,x,y,epochs=3,batchSize=64,learningRate=0.02'f32,shuffle=false)
    doAssert resident.trainLoss == batches.trainLoss
    let z = predict(a,dx)
    closeT(toCpu(z),predict(b,x))
    close(z)
    let path = dir / "model.safetensors"
    saveModel(a,path)
    let cpu = loadModel(path)
    doAssert not isConfigured(cpu)
    closeT(predict(cpu,x),predict(a,x))
    let restored = loadOpenClModel(ctx,path)
    doAssert trainingSteps(restored) == 0
    exact(predict(a,x),predict(restored,x))
    discard trainStep(a,dx,dy,learningRate=0.02'f32)
    discard trainStep(restored,dx,dy,learningRate=0.02'f32)
    exact(predict(a,x),predict(restored,x))
    for m in [a,b,restored]: close(m)
    close(dx)
    close(dy)
    doAssert ctx.deviceBytes == 0
    inc cases

  block strictConversion:
    let before = ctx.deviceBytes
    let missing: Model = nil
    rejected: discard toOpenCl(missing,ctx)
    rejected: discard toOpenCl(sequential("empty"),ctx)
    rejected: discard toOpenCl(sequential(dense(2,2),activationLayer("relu")),ctx)
    rejected: discard toOpenCl(sequential(dense(2,2),dense(2,2),dense(2,2)),ctx)
    rejected: discard toOpenCl(sequential(dense(2,2),activationLayer("tanh"),dense(2,2)),ctx)
    rejected: discard toOpenCl(sequential(denseMixed(2,2)),ctx)
    let fake = activationLayer("tanh")
    fake.actName = "relu"
    rejected: discard toOpenCl(sequential(dense(2,2),fake,dense(2,2)),ctx)
    let frozen = dense(2,2)
    setParameterTrainable(frozen.pW,false)
    rejected: discard toOpenCl(sequential(frozen),ctx)
    let first = dense(2,2)
    let second = dense(2,2)
    tieDenseWeight(second,first)
    rejected: discard toOpenCl(sequential(first,activationLayer("relu"),second),ctx)
    let ordinary = dense(2,2)
    let derived = CustomDense(W:ordinary.W,b:ordinary.b,pW:ordinary.pW,pB:ordinary.pB)
    installParameterSlots(derived,[derived.pW,derived.pB])
    rejected: discard toOpenCl(sequential(derived),ctx)
    let broken = dense(2,2)
    broken.W = ones([2,2])
    rejected: discard toOpenCl(sequential(broken),ctx)
    let graphModel = modelFixture()
    graphModel.graph = CompiledGraph()
    rejected: discard toOpenCl(graphModel,ctx)
    let invalid = modelFixture()
    invalid.params[0].basePtr[0] = NaN.float32
    rejected: discard toOpenCl(invalid,ctx)
    doAssert ctx.deviceBytes == before
    inc cases

  block trainingStateIsExplicit:
    let source = modelFixture()
    let opt = adam()
    configure(source,opt,lossMSE(),prepareOptimizations=false)
    rejected: discard toOpenCl(source,ctx)
    let setup = source.setup
    let (x,y) = xy()
    let before = predict(source,x)
    let gpu = toOpenCl(source,ctx,discardTrainingState=true)
    discard fit(gpu,x,y,epochs=2,shuffle=false)
    exact(predict(source,x),before)
    doAssert source.setup == setup and opt.t == 0
    close(gpu)
    doAssert ctx.deviceBytes == 0
    inc cases

  block rejectedInputsDoNotUpdate:
    let gpu = toOpenCl(modelFixture(),ctx)
    let (x,y) = xy()
    let before = parametersToCpu(gpu)
    let bytes = ctx.deviceBytes
    rejected: discard fit(gpu,x,y,epochs=0)
    rejected: discard fit(gpu,x,y,epochs=1,batchSize=0)
    rejected: discard fit(gpu,x,y,epochs=1,learningRate=NaN.float32)
    rejected: discard fit(gpu,x,y,epochs=1,valX=x)
    rejected: discard fit(gpu,x,y,epochs=1,valX=x,valY=ones([6,2]))
    rejected: discard fit(gpu,x,ones([7,1]),epochs=1)
    rejected: discard evaluate(gpu,zeros([0,2]),zeros([0,2]))
    let nonfinite = y.to(float32)
    nonfinite[6,1] = Inf.float32
    rejected: discard fit(gpu,x,nonfinite,epochs=2,batchSize=2)
    x.requiresGrad = true
    rejected: discard fit(gpu,x,y,epochs=1)
    rejected: discard predict(gpu,x)
    x.requiresGrad = false
    doAssert trainingSteps(gpu) == 0 and ctx.deviceBytes == bytes
    let after = parametersToCpu(gpu)
    for i,w in before.weights:
      exact(w,after.weights[i])
      exact(before.biases[i],after.biases[i])
    close(gpu)
    doAssert ctx.deviceBytes == 0
    inc cases

  block budgetAndContexts:
    let small = newOpenClContext(deviceKind=kind,memoryLimit=8)
    rejected: discard toOpenCl(modelFixture(),small)
    doAssert small.deviceBytes == 0
    close(small)
    let gpu = toOpenCl(modelFixture(),ctx)
    let other = newOpenClContext(deviceKind=kind)
    let (x,y) = xy()
    let dx = toDevice(other,x)
    let dy = toDevice(other,y)
    rejected: discard fit(gpu,dx,dy,epochs=1)
    doAssert trainingSteps(gpu) == 0
    close(dx)
    close(dy)
    close(other)
    close(gpu)
    doAssert ctx.deviceBytes == 0
    inc cases
finally:
  close(ctx)
  removeDir(dir)
shutdownPool()
let report = %*{"schema":"nimml-opencl-models/v1","cases":cases,"passed":true,
  "device":info.name,"platform":info.platform,"is_gpu":info.isGpu,
  "hardware_qualified":info.isGpu,"nim_version":NimVersion,"commit":getEnv("GITHUB_SHA")}
let path = getEnv("NIMML_OPENCL_MODELS_REPORT")
if path.len > 0: writeFile(path,$report & "\n")
echo "PASS OpenCL high-level model contracts: ",cases," scenarios, isGpu=",info.isGpu
