## Two-process restart example. Default requires a real GPU; --cpu-test is explicit.
## gpu_session save PATH [--cpu-test], then gpu_session resume PATH [--cpu-test]
import std/[os,json]
import nimml
import nimml/gpu
import nimml/io/hash_sha256

proc main() =
  if paramCount() notin [2,3] or paramStr(1) notin ["save","resume"] or
      (paramCount() == 3 and paramStr(3) != "--cpu-test"):
    raise newException(ValueError,"usage: gpu_session save|resume PATH [--cpu-test]")
  let cpu = paramCount() == 3
  let ctx = newOpenClContext(deviceKind=(if cpu: oclCpuTest else: oclGpu))
  defer: close(ctx)
  let info = ctx.deviceInfo
  let root = paramStr(2)
  let x = empty([7,2])
  let y = empty([7,2])
  for i in 0..<14:
    x.basePtr[i] = float32(i+1)*0.07'f32
    y.basePtr[i] = float32(i mod 5)*0.11'f32
  var session: OpenClTrainingSession
  defer: close(session)
  if paramStr(1) == "save":
    createDir(root)
    let source = sequential(dense(2,3),activationLayer("relu"),dense(3,2))
    for p in source.params:
      for i in 0..<p.numel: p.basePtr[i] = float32(i mod 5+1)*0.04'f32
    let model = toOpenCl(source,ctx,optimizer=openClAdamW())
    session = newOpenClTrainingSession(model,x,y,batchSize=3,
      learningRate=0.003'f32,seed=42'u64)
    close(model)
    for i in 0..<5: discard trainNextBatch(session)
    saveTrainingSessionCheckpoint(session,root / "interrupted")
    for i in 0..<7: discard trainNextBatch(session)
    saveTrainingSessionCheckpoint(session,root / "expected")
    echo "Saved mid-epoch state at step 5 and continuous reference at step 12"
  else:
    session = loadOpenClTrainingSession(ctx,root / "interrupted",x,y)
    for i in 0..<7: discard trainNextBatch(session)
    saveTrainingSessionCheckpoint(session,root / "actual")
    for name in ["session.json","model/state.json","model/tensors.safetensors"]:
      doAssert sha256File(root / "actual" / name) == sha256File(root / "expected" / name),name
    doAssert trainingSteps(session) == 12
    let report = %*{"schema":"nimml-opencl-session-process-qualification/v1",
      "passed":true,"steps_before":5,"steps_after":7,"device":info.name,
      "platform":info.platform,"version":info.version,"is_gpu":info.isGpu,
      "hardware_qualified":info.isGpu,"nim_version":NimVersion,"commit":getEnv("GITHUB_SHA"),
      "scope":"fresh process/context; model moments, permutation, RNG and partial-epoch state equal"}
    let output = getEnv("NIMML_OPENCL_SESSION_PROCESS_REPORT")
    if output.len > 0: writeFile(output,$report & "\n")
    echo "PASS fresh-process session continuation, isGpu=",info.isGpu

try: main()
finally: shutdownPool()
