## Native consumer for the independent Digits/PyTorch qualification.
## Usage: opencl_digits_reference audit|train|resume ROOT cpu|gpu
## No Python execution, host gradients or optimizer implementation in this worker.
import std/[os,json,tables,math]
import nimml
import nimml/gpu
import nimml/io/hash_sha256

type Tensors = Table[string,Tensor]

proc require(ok: bool; message: string) =
  if not ok: raise newException(ValueError,"Digits qualification: " & message)

proc source(data: Tensors): Model =
  result = sequential(
    conv2d(1,8,3,3,pH=1,pW=1,name="conv0"),activationLayer("relu","relu0"),
    maxPool2d(2,2,name="max"),
    conv2d(8,16,3,3,pH=1,pW=1,name="conv1"),activationLayer("relu","relu1"),
    avgPool2d(2,2,name="mean"),flatten("flat"),dense(64,10,"classes"))
  let slots = result.params
  require(slots.len == 6,"parameter count")
  for i in 0..<3:
    for (name,slot) in [("w" & $i,2*i),("b" & $i,2*i+1)]:
      require(slots[slot].shape == data[name].shape,"initial shape: " & name)
      slots[slot].copyInto(data[name])

proc optConfig(cfg: JsonNode; kind: string; audit: bool): OpenClOptimizerConfig =
  if kind == "sgd": return openClSgd()
  let node = cfg["optimizer"]
  let beta1 = float32(node["beta1"].getFloat())
  let beta2 = float32(node["beta2"].getFloat())
  let eps = float32((if audit: cfg["audit_epsilon"] else: node["epsilon"]).getFloat())
  let decay = float32(node["weight_decay"].getFloat())
  if kind == "adam": openClAdam(beta1,beta2,eps,decay)
  elif kind == "adamw": openClAdamW(beta1,beta2,eps,decay)
  else: raise newException(ValueError,"unknown optimizer")

proc stateOf[T: OpenClModel|OpenClTrainingSession](model: T): Tensors =
  result = initTable[string,Tensor]()
  let values = parametersToCpu(model)
  let state = optimizerStateToCpu(model)
  require(values.weights.len == 3 and values.biases.len == 3,"state geometry")
  for i in 0..<3:
    result["w" & $i] = values.weights[i]
    result["b" & $i] = values.biases[i]
  for i in 0..<state.firstWeights.len:
    result["m_w" & $i] = state.firstWeights[i]
    result["v_w" & $i] = state.secondWeights[i]
    result["m_b" & $i] = state.firstBiases[i]
    result["v_b" & $i] = state.secondBiases[i]

proc freshDir(path: string) =
  require(not fileExists(path) and not dirExists(path),"output already exists: " & path)
  createDir(path)

proc auditAll(ctx: OpenClContext; root: string; cfg: JsonNode; data: Tensors) =
  for kind in ["sgd","adam","adamw"]:
    let output = root / ("audit-" & kind)
    freshDir(output)
    let model = toOpenCl(source(data),ctx,inputShape=[1,8,8],
      optimizer=optConfig(cfg,kind,true),lossKind=oclSparseCrossEntropy)
    try:
      for step in 0..<cfg["audit_steps"].getInt():
        let bounds = cfg["audit_batches"][step]
        let first = bounds[0].getInt()
        let count = bounds[1].getInt()
        let rate = if step < 6: (if kind == "sgd": 0.03'f32 else: 0.003'f32)
                   else: (if kind == "sgd": 0.007'f32 else: 0.001'f32)
        var dx,dy,logits: OpenClTensor
        try:
          dx = toDevice(ctx,data["train_x"].slice(0,first,first+count))
          dy = toDevice(ctx,data["train_y"].slice(0,first,first+count))
          logits = predict(model,dx)
          let before = toCpu(logits)
          close(logits)
          logits = nil
          let loss = trainStep(model,dx,dy,learningRate=rate)
          require(trainingSteps(model) == step+1,"audit step counter")
          var observed = stateOf(model)
          observed["logits"] = before
          observed["loss"] = full([1],loss)
          saveF32(output / ("step-" & $(step+1) & ".safetensors"),observed)
        finally:
          close(logits); close(dy); close(dx)
    finally: close(model)
    require(deviceBytes(ctx) == 0,"audit device buffer leak")

proc finish(session: OpenClTrainingSession; output: string; data: Tensors; history: JsonNode) =
  saveTrainingSessionCheckpoint(session,output / "checkpoint")
  saveF32(output / "state.safetensors",stateOf(session))
  # Evaluation with an odd batch size also exercises pooled metric weighting.
  let score = evaluate(session,data["test_x"],data["test_y"],batchSize=73)
  require(score.metrics.len == 1 and score.metrics[0][0] == "accuracy","accuracy metric")
  let logits = predict(session,data["test_x"])
  let probabilities = predictProbabilities(session,data["test_x"])
  saveModel(toCpuModel(session),output / "inference.safetensors")
  let cpu = loadModel(output / "inference.safetensors")
  let cpuLogits = predict(cpu,data["test_x"])
  saveF32(output / "predictions.safetensors",
    {"logits":logits,"probabilities":probabilities,"cpu_logits":cpuLogits}.toTable)
  writeFile(output / "metrics.json",$(%*{"steps":trainingSteps(session),
    "loss":float64(score.loss),"accuracy":float64(score.metrics[0][1])}))
  writeFile(output / "history.json",$history)

proc train(ctx: OpenClContext; root: string; cfg: JsonNode; data: Tensors; resume: bool) =
  let rows = data["train_x"].shape[0]
  let batchSize = cfg["batch_size"].getInt()
  let batches = (rows-1) div batchSize+1
  let total = batches*cfg["epochs"].getInt()
  let output = root / (if resume: "resumed" else: "continuous")
  freshDir(output)
  var session: OpenClTrainingSession
  try:
    if resume:
      session = loadOpenClTrainingSession(ctx,root / "pause",data["train_x"],data["train_y"])
      require(trainingSteps(session) == cfg["pause"].getInt(),"restart counter")
    else:
      let model = toOpenCl(source(data),ctx,inputShape=[1,8,8],
        optimizer=optConfig(cfg,"adamw",false),lossKind=oclSparseCrossEntropy)
      try:
        session = newOpenClTrainingSession(model,data["train_x"],data["train_y"],
          batchSize=batchSize,learningRate=float32(cfg["rates"][0].getFloat()),
          shuffle=true,seed=uint64(cfg["seed"].getInt()))
      finally: close(model)
    let history = newJArray()
    while trainingSteps(session) < total:
      let step = trainingSteps(session)
      let rate = float32(cfg["rates"][step div batches].getFloat())
      setLearningRate(session,rate)
      let batchResult = trainNextBatch(session)
      let metadata = sessionStateToJson(session)
      let indices = newJArray()
      let start = batchResult.batch*batchSize
      for i in 0..<batchResult.samples: indices.add(metadata["indices"][start+i])
      history.add(%*{"step":trainingSteps(session),"epoch":batchResult.epoch,"batch":batchResult.batch,
        "indices":indices,"rate":float64(rate),"loss":float64(batchResult.loss)})
      if not resume and trainingSteps(session) == cfg["pause"].getInt():
        saveTrainingSessionCheckpoint(session,root / "pause")
    finish(session,output,data,history)
  finally: close(session)
  require(deviceBytes(ctx) == 0,"training device buffer leak")

proc main() =
  require(paramCount() == 3,"expected audit|train|resume ROOT cpu|gpu")
  let mode = paramStr(1)
  let root = paramStr(2)
  let selection = paramStr(3)
  require(mode in ["audit","train","resume"] and selection in ["cpu","gpu"],"invalid mode/device")
  let cfg = parseFile(root / "case.json")
  require(cfg["schema"].getStr() == "nimml-opencl-digits/v1","schema")
  require(sha256File(root / "fixture.safetensors") == cfg["fixture_sha256"].getStr(),"fixture hash")
  let data = loadF32(root / "fixture.safetensors")
  require(data["train_x"].shape == @[1347,1,8,8] and data["train_y"].shape == @[1347,1] and
    data["test_x"].shape == @[450,1,8,8] and data["test_y"].shape == @[450,1],"real dataset geometry")
  let kind = if selection == "cpu": oclCpuTest else: oclGpu
  let ctx = newOpenClContext(deviceKind=kind,memoryLimit=256*1024*1024)
  defer: close(ctx)
  let info = ctx.deviceInfo
  require(info.isGpu == (selection == "gpu"),"physical GPU requirement")
  if mode == "audit": auditAll(ctx,root,cfg,data)
  else: train(ctx,root,cfg,data,mode == "resume")
  require(deviceBytes(ctx) == 0,"final device buffer leak")
  let report = %*{"schema":"nimml-opencl-digits-device/v1","success":true,"mode":mode,
    "commit":getEnv("GITHUB_SHA","local"),"nim_version":NimVersion,"device":info.name,
    "vendor":info.vendor,"platform":info.platform,"version":info.version,
    "is_gpu":info.isGpu,"hardware_qualified":info.isGpu,"device_bytes_at_exit":deviceBytes(ctx)}
  writeFile(root / ("device-" & mode & ".json"),$report)
  echo "PASS native Digits ",mode,"; physical GPU: ",info.isGpu

let execution = newExecutionContext(threads=1,deterministic=true,seed=42)
try:
  withContext(execution): main()
finally:
  shutdown(execution)
shutdownPool()
