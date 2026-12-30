## Two-process CNN classification and exact session continuation example.
## Usage: gpu_cnn save|resume DIRECTORY [--cpu-test]
import std/[os,json]
import nimml
import nimml/gpu
import nimml/io/hash_sha256

proc images(): tuple[x,y,testX,testY: Tensor] =
  result.x = full([9,1,2,2],0.01'f32)
  result.y = empty([9,1])
  result.testX = full([3,1,2,2],0.025'f32)
  result.testY = empty([3,1])
  for i in 0..<9:
    let label = i mod 3
    result.x.basePtr[4*i+label] = 0.8'f32+float32(i div 3)*0.05'f32
    result.y[i,0] = float32(label)
  for label in 0..<3:
    result.testX.basePtr[4*label+label] = 0.875'f32
    result.testY[label,0] = float32(label)

proc source(): Model =
  result = sequential(conv2d(1,2,1,1,name="features"),activationLayer("relu"),
                      flatten("flatten"),dense(8,3,"classes"))
  for index,p in result.params:
    for i in 0..<p.numel:
      p.basePtr[i] = float32((i+index) mod 7-3)*0.02'f32
  let conv = ConvLayer(result.layers[0])
  conv.W.fill(0.3'f32)
  conv.b.fill(0.1'f32)

let args = commandLineParams()
doAssert args.len in [2,3] and args[0] in ["save","resume"]
let cpuTest = args.len == 3 and args[2] == "--cpu-test"
if args.len == 3: doAssert cpuTest
let ctx = newOpenClContext(deviceKind=(if cpuTest: oclCpuTest else: oclGpu))
let info = ctx.deviceInfo
let data = images()
let dir = args[1]
var session: OpenClTrainingSession
try:
  if args[0] == "save":
    doAssert not dirExists(dir)
    createDir(dir)
    let model = toOpenCl(source(),ctx,inputShape=[1,2,2],
      optimizer=openClAdamW(weightDecay=0.001'f32),lossKind=oclSparseCrossEntropy)
    try:
      session = newOpenClTrainingSession(model,data.x,data.y,batchSize=4,
        learningRate=0.03'f32,shuffle=true,seed=19)
    finally: close(model)
    for step in 0..<60:
      if step == 5: saveTrainingSessionCheckpoint(session,dir / "paused")
      discard trainNextBatch(session)
    saveTrainingSessionCheckpoint(session,dir / "continuous")
  else:
    session = loadOpenClTrainingSession(ctx,dir / "paused",data.x,data.y)
    for step in 5..<60: discard trainNextBatch(session)
    saveTrainingSessionCheckpoint(session,dir / "resumed")
    for file in ["session.json","model/state.json","model/tensors.safetensors"]:
      doAssert sha256File(dir / "continuous" / file) == sha256File(dir / "resumed" / file)
    let score = evaluate(session,data.testX,data.testY,batchSize=2)
    doAssert score.metrics[0][1] == 1'f32
    let cpu = toCpuModel(session)
    let logits = predict(session,data.testX)
    let exported = predict(cpu,data.testX)
    for i in 0..<logits.numel:
      doAssert abs(logits.basePtr[i]-exported.basePtr[i]) < 2e-5'f32
    let report = %*{"schema":"nimml-opencl-cnn-process/v1","passed":true,
      "steps":trainingSteps(session),"loss":score.loss,"accuracy":score.metrics[0][1],
      "device":info.name,"platform":info.platform,"version":info.version,
      "is_gpu":info.isGpu,"hardware_qualified":info.isGpu,
      "compiler":NimVersion,"commit":getEnv("GITHUB_SHA"),"two_process_resume":true}
    let path = getEnv("NIMML_OPENCL_CNN_PROCESS_REPORT")
    if path.len > 0: writeFile(path,$report)
    echo "PASS CNN two-process resume and synthetic holdout; isGpu=",info.isGpu
finally:
  close(session)
  close(ctx)
  shutdownPool()
