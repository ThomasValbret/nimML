## Two-process example. A GPU is required unless --cpu-test is explicit.
## Usage: gpu_pooling save|resume DIRECTORY [--cpu-test]
import std/[os,json,math]
import nimml
import nimml/gpu
import nimml/io/hash_sha256

proc images(rows: int; heldout: bool): tuple[x,y: Tensor] =
  result.x = empty([rows,3,4,4])
  result.y = empty([rows,1])
  for n in 0..<rows:
    let label = n mod 3
    result.y[n,0] = float32(label)
    for c in 0..<3:
      for p in 0..<16:
        let level = if c == label: (if heldout: 0.85'f32 else: 0.8'f32)
                    else: (if heldout: 0.08'f32 else: 0.05'f32)
        result.x.basePtr[(n*3+c)*16+p] = level+float32(p+1)*0.001'f32+float32(n div 3)*0.01'f32

proc source(): Model =
  # The middle stage deliberately has NO pool: v4 encodes a null stage.
  result = sequential(
    conv2d(3,3,1,1,name="first"),activationLayer("relu","r1"),maxPool2d(2,2,1,1,"max"),
    conv2d(3,3,1,1,name="middle"),activationLayer("relu","r2"),
    conv2d(3,3,1,1,name="last"),activationLayer("relu","r3"),avgPool2d(2,2,1,1,"avg"),
    flatten("flat"),dense(12,3,"classes"))
  for l in result.layers:
    if l of ConvLayer:
      let c = ConvLayer(l)
      c.W.fill(0)
      for i in 0..<3: c.W.basePtr[i*3+i] = 1
      c.b.fill(0.1'f32)
    elif l of DenseLayer:
      DenseLayer(l).W.fill(0)
      DenseLayer(l).b.fill(0)

proc main() =
  let args = commandLineParams()
  doAssert args.len in 2..3 and args[0] in ["save","resume"]
  if args.len == 3: doAssert args[2] == "--cpu-test"
  let kind = if args.len == 3: oclCpuTest else: oclGpu
  let ctx = newOpenClContext(deviceKind=kind,memoryLimit=16*1024*1024)
  defer: close(ctx)
  let info = ctx.deviceInfo
  doAssert info.isGpu == (kind == oclGpu)
  let train = images(9,false)
  let heldout = images(3,true)
  let root = args[1]
  var session: OpenClTrainingSession
  defer: close(session)
  if args[0] == "save":
    doAssert not dirExists(root) and not fileExists(root)
    createDir(root)
    let model = toOpenCl(source(),ctx,inputShape=[3,4,4],
      optimizer=openClAdamW(weightDecay=0.0001'f32),lossKind=oclSparseCrossEntropy)
    try:
      session = newOpenClTrainingSession(model,train.x,train.y,batchSize=4,
        learningRate=0.02'f32,seed=17)
    finally: close(model)
    for _ in 0..<5: discard trainNextBatch(session)
    saveTrainingSessionCheckpoint(session,root / "step-5")
    for _ in 5..<60: discard trainNextBatch(session)
    saveTrainingSessionCheckpoint(session,root / "continuous")
    echo "Saved pooled CNN at step 5 and continuous reference at step 60"
  else:
    session = loadOpenClTrainingSession(ctx,root / "step-5",train.x,train.y)
    doAssert trainingSteps(session) == 5
    for _ in 5..<60: discard trainNextBatch(session)
    saveTrainingSessionCheckpoint(session,root / "resumed")
    for name in ["session.json","model/state.json","model/tensors.safetensors","model/manifest.json"]:
      doAssert sha256File(root / "continuous" / name) == sha256File(root / "resumed" / name),name
    let topology = parseJson(readFile(root / "resumed" / "model" / "state.json"))
    doAssert topology["schema"].getStr() == OpenClPooledCnnCheckpointSchema
    doAssert topology["cnn"]["layers"][1]["pool"].kind == JNull
    let score = evaluate(session,heldout.x,heldout.y,batchSize=2)
    doAssert score.metrics[0][0] == "accuracy" and score.metrics[0][1] == 1'f32
    let logits = predict(session,heldout.x)
    let snapshot = toCpuModel(session)
    saveModel(snapshot,root / "inference.safetensors")
    let cpu = loadModel(root / "inference.safetensors")
    let cpuLogits = predict(cpu,heldout.x)
    doAssert logits.shape == cpuLogits.shape
    for i in 0..<logits.numel:
      doAssert abs(logits.basePtr[i]-cpuLogits.basePtr[i]) <= 3e-5'f32+3e-4'f32*abs(cpuLogits.basePtr[i])
    let report = %*{"schema":"nimml-opencl-pooled-cnn-example/v1","success":true,
      "commit":getEnv("GITHUB_SHA","local"),"nim_version":NimVersion,"device":info.name,
      "is_gpu":info.isGpu,"hardware_qualified":info.isGpu,"steps":trainingSteps(session),
      "resume_after":5,"separate_process_resume":true,"state_files_identical":true,
      "heldout_synthetic_rows":3,"accuracy":float64(score.metrics[0][1]),"cross_entropy":float64(score.loss)}
    let path = getEnv("NIMML_OPENCL_POOL_EXAMPLE_REPORT")
    if path.len > 0: writeFile(path,$report)
    echo "PASS pooled CNN two-process resume, synthetic holdout and CPU export"
  close(session)
  doAssert deviceBytes(ctx) == 0

main()
shutdownPool()
