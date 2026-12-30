## Same-device, minibatch-level continuation; no physical GPU claim on PoCL.
import std/[os,tempfiles,json,sha1,strutils,math]
import nimml
import nimml/gpu
import nimml/io/hash_sha256

template rejected(body: untyped) =
  block:
    var failed = false
    try: body
    except CatchableError: failed = true
    doAssert failed

proc exact(a,b: Tensor) =
  doAssert a.shape == b.shape
  let ac = a.contiguous
  let bc = b.contiguous
  for i in 0..<a.numel:
    doAssert cast[uint32](ac.basePtr[i]) == cast[uint32](bc.basePtr[i]), $i

proc stateOf(m: OpenClModel): OpenClTrainingSnapshot =
  let p = parametersToCpu(m)
  OpenClTrainingSnapshot(weights:p.weights,biases:p.biases,optimizer:optimizerStateToCpu(m))
proc stateOf(s: OpenClTrainingSession): OpenClTrainingSnapshot =
  let p = parametersToCpu(s)
  OpenClTrainingSnapshot(weights:p.weights,biases:p.biases,optimizer:optimizerStateToCpu(s))
proc same(a,b: OpenClTrainingSnapshot) =
  doAssert a.optimizer.config == b.optimizer.config and a.optimizer.steps == b.optimizer.steps
  for pair in [(a.weights,b.weights),(a.biases,b.biases),
      (a.optimizer.firstWeights,b.optimizer.firstWeights),
      (a.optimizer.secondWeights,b.optimizer.secondWeights),
      (a.optimizer.firstBiases,b.optimizer.firstBiases),
      (a.optimizer.secondBiases,b.optimizer.secondBiases)]:
    doAssert pair[0].len == pair[1].len
    for i in 0..<pair[0].len: exact(pair[0][i],pair[1][i])

proc source(): Model =
  result = sequential(dense(2,3,"hidden"),activationLayer("relu","act"),dense(3,2,"out"))
  result.name = "session-example"
  for p in result.params:
    for i in 0..<p.numel: p.basePtr[i] = float32(i mod 5+1)*0.04'f32

proc data(): tuple[x,y: Tensor] =
  result.x = empty([7,2])
  result.y = empty([7,2])
  for i in 0..<14:
    result.x.basePtr[i] = float32(i+1)*0.07'f32
    result.y.basePtr[i] = float32(i mod 5)*0.11'f32

proc refresh(path: string) =
  writeFile(path / "manifest.json",$(%*{"schema":OpenClSessionSchema,
    "session_sha256":sha256File(path / "session.json"),
    "model_state_sha256":sha256File(path / "model" / "state.json"),
    "model_tensors_sha256":sha256File(path / "model" / "tensors.safetensors"),
    "model_manifest_sha256":sha256File(path / "model" / "manifest.json")}))

proc refreshModel(path: string) =
  writeFile(path / "model" / "manifest.json",$(%*{"schema":OpenClCheckpointSchema,
    "state_sha1": $secureHashFile(path / "model" / "state.json"),
    "tensors_sha1": $secureHashFile(path / "model" / "tensors.safetensors")}))
  refresh(path)

let selection = getEnv("NIMML_OPENCL_TEST_DEVICE","gpu")
doAssert selection in ["cpu","gpu"]
let kind = if selection == "cpu": oclCpuTest else: oclGpu
let ctx = newOpenClContext(deviceKind=kind,memoryLimit=8*1024*1024)
let info = ctx.deviceInfo
doAssert info.isGpu == (kind == oclGpu)
let directory = createTempDir("nimml-opencl-sessions-","")
var cases = 0
let (x,y) = data()
try:
  block trajectories:
    for opt in [openClSgd(),openClAdam(weightDecay=0.03'f32),
                openClAdamW(weightDecay=0.03'f32)]:
      for shuffled in [false,true]:
        let reference = toOpenCl(source(),ctx,optimizer=opt)
        # Begin with nonzero optimizer history, rather than only pristine models.
        let dx = toDevice(ctx,x)
        let dy = toDevice(ctx,y)
        discard trainStep(reference,dx,dy,learningRate=0.013'f32)
        close(dx)
        close(dy)
        let continuous = newOpenClTrainingSession(reference,x,y,batchSize=3,
          learningRate=0.013'f32,shuffle=shuffled,seed=high(uint64))
        var resumed = newOpenClTrainingSession(reference,x,y,batchSize=3,
          learningRate=0.013'f32,shuffle=shuffled,seed=high(uint64))
        let dl = dataLoader(tensorDataset(x,y),3,shuffle=shuffled,rng=newRng(high(uint64)))
        var accumulated = 0.0
        var seen = 0
        for step in 0..<11:
          if step == 4:
            setLearningRate(continuous,0.004'f32)
            setLearningRate(resumed,0.004'f32)
          # Initial, mid-epoch, exactly-at-boundary and just-after-boundary saves.
          if step in [0,1,3,4,7]:
            let path = directory / ($opt.kind & "-" & $shuffled & "-" & $step)
            let before = sessionStateToJson(resumed)
            saveTrainingSessionCheckpoint(resumed,path)
            close(resumed)
            resumed = loadOpenClTrainingSession(ctx,path,x,y)
            doAssert sessionStateToJson(resumed) == before
            doAssert toCpuModel(resumed).name == "session-example"
            same(stateOf(continuous),stateOf(resumed))
          let a = trainNextBatch(continuous)
          let b = trainNextBatch(resumed)
          doAssert cast[uint32](a.loss) == cast[uint32](b.loss)
          doAssert a.epoch == b.epoch and a.batch == b.batch and a.samples == b.samples
          doAssert a.epochFinished == b.epochFinished and a.epochLoss == b.epochLoss
          doAssert sessionStateToJson(continuous) == sessionStateToJson(resumed)
          same(stateOf(continuous),stateOf(resumed))
          # Compare batch order/partial-batch accounting to the existing loader.
          if step mod 3 == 0:
            prepareEpoch(dl)
            accumulated = 0
            seen = 0
          let (xb,yb) = takeBatch(dl,step mod 3)
          let batchX = toDevice(ctx,xb)
          let batchY = toDevice(ctx,yb)
          let rate = if step < 4: 0.013'f32 else: 0.004'f32
          let loss = trainStep(reference,batchX,batchY,rate)
          close(batchY)
          close(batchX)
          accumulated += float64(loss)*float64(xb.shape[0])
          seen += xb.shape[0]
          doAssert cast[uint32](a.loss) == cast[uint32](loss)
          doAssert a.epochLoss == accumulated/float64(seen)
          doAssert a.samples == (if step mod 3 == 2: 1 else: 3)
          same(stateOf(continuous),stateOf(reference))
        exact(predict(continuous,x),predict(reference,x))
        close(resumed)
        close(continuous)
        close(reference)
        inc cases
  doAssert ctx.deviceBytes == 0

  block ownershipAndValidation:
    let (ownX,ownY) = data()
    let model = toOpenCl(source(),ctx)
    let s = newOpenClTrainingSession(model,ownX,ownY,batchSize=3)
    let control = newOpenClTrainingSession(model,ownX,ownY,batchSize=3)
    let snapshot = sessionStateToJson(s)
    let edited = sessionStateToJson(s)
    # JsonNode exposes array mutation through elems, not an integer []=.
    edited["indices"].elems[0] = %999
    edited["rng"]["state"] = %"0"
    doAssert sessionStateToJson(s) == snapshot
    ownX.fill(99)
    ownY.fill(99)
    close(model)
    doAssert trainNextBatch(s).loss == trainNextBatch(control).loss
    same(stateOf(s),stateOf(control))
    for badRate in [0'f32,-1'f32,NaN.float32,Inf.float32]:
      let before = sessionStateToJson(s)
      rejected: setLearningRate(s,badRate)
      doAssert sessionStateToJson(s) == before
    let path = directory / "owned"
    saveTrainingSessionCheckpoint(s,path)
    rejected: discard loadOpenClTrainingSession(ctx,path,ownX,ownY)
    let equivalentX = x.transpose.contiguous.transpose
    let equivalentY = y.transpose.contiguous.transpose
    let loaded = loadOpenClTrainingSession(ctx,path,equivalentX,equivalentY)
    same(stateOf(s),stateOf(loaded))
    close(loaded)
    close(s)
    rejected: discard trainNextBatch(s)
    close(s)
    close(control)
    let fresh = toOpenCl(source(),ctx)
    let used = ctx.deviceBytes
    rejected: discard newOpenClTrainingSession(fresh,x,y,batchSize=0)
    rejected: discard newOpenClTrainingSession(fresh,x,y,maxDataBytes=8)
    let badX = ones(x.shape)
    badX.requiresGrad = true
    rejected: discard newOpenClTrainingSession(fresh,badX,y)
    badX.requiresGrad = false
    badX.basePtr[0] = Inf.float32
    rejected: discard newOpenClTrainingSession(fresh,badX,y)
    doAssert ctx.deviceBytes == used
    close(fresh)
    inc cases

  block corruptionAndRestore:
    let path = directory / "oclAdam-true-4"
    let s = loadOpenClTrainingSession(ctx,path,x,y)
    let before = sessionStateToJson(s)
    let numerical = stateOf(s)
    let resident = ctx.deviceBytes
    for mode in 0..16:
      let broken = directory / ("broken-" & $mode)
      copyDir(path,broken)
      let meta = broken / "session.json"
      let root = parseJson(readFile(meta))
      case mode
      of 0: root["schema"] = %"unknown"
      of 1: root["cursor"] = %(-1)
      of 2: root["cursor"] = %4
      of 3: root["indices"].elems[0] = root["indices"][1]
      of 4: root["indices"].elems[0] = %7
      of 5: root["indices"] = %*[0,1]
      of 6: root["rng"]["inc"] = %"2"
      of 7: root["learning_rate"] = %0
      of 8: root["seen"] = %0
      of 9: root["weighted_loss"] = %(-1)
      of 10: root["initial_step"] = %0
      of 11: root["epoch"] = %high(int)
      of 12: root["x_shape"] = %*[7,3]
      of 13: root["data_sha256"] = %"wrong"
      of 14: root["extra"] = %true
      of 15:
        root["shuffle"] = %false
        root["indices"] = %*[6,5,4,3,2,1,0]
      else: root["rng"]["hasSpareGauss"] = %true
      writeFile(meta,$root)
      refresh(broken) # semantic rejection, not merely a stale hash
      rejected: restoreTrainingSessionCheckpoint(s,broken)
      doAssert sessionStateToJson(s) == before and ctx.deviceBytes == resident
      same(stateOf(s),numerical)
      removeDir(broken)
    let mismatched = directory / "model-step-mismatch"
    copyDir(path,mismatched)
    let mpath = mismatched / "model" / "state.json"
    let mroot = parseJson(readFile(mpath))
    mroot["step"] = %(mroot["step"].getInt()+1)
    writeFile(mpath,$mroot)
    refreshModel(mismatched)
    rejected: restoreTrainingSessionCheckpoint(s,mismatched)
    doAssert sessionStateToJson(s) == before
    # Advance then restore both optimizer AND cursor/rate/partial epoch state.
    discard trainNextBatch(s)
    setLearningRate(s,0.5'f32)
    restoreTrainingSessionCheckpoint(s,path)
    doAssert sessionStateToJson(s) == before
    same(stateOf(s),numerical)
    let control = loadOpenClTrainingSession(ctx,path,x,y)
    doAssert trainNextBatch(s).loss == trainNextBatch(control).loss
    same(stateOf(s),stateOf(control))
    close(control)
    close(s)
    inc cases

  block memoryRollbackAtEpochBoundary:
    let small = newOpenClContext(deviceKind=kind,memoryLimit=8192)
    let path = directory / "oclAdam-true-3" # cursor == numBatches
    let s = loadOpenClTrainingSession(small,path,x,y)
    let reference = loadOpenClTrainingSession(ctx,path,x,y)
    let before = sessionStateToJson(s)
    let numerical = stateOf(s)
    let used = small.deviceBytes
    # X upload (24 bytes) succeeds; Y upload cannot. RNG/order must roll back.
    let ballast = toDevice(small,zeros([(8192-used-28) div 4]))
    let occupied = small.deviceBytes
    rejected: discard trainNextBatch(s)
    doAssert small.deviceBytes == occupied and sessionStateToJson(s) == before
    same(stateOf(s),numerical)
    close(ballast)
    # A model restore also fails after partially uploading its candidate state.
    let ballast2 = toDevice(small,zeros([(8192-used-100) div 4]))
    let occupied2 = small.deviceBytes
    rejected: restoreTrainingSessionCheckpoint(s,directory / "oclAdam-true-4")
    doAssert small.deviceBytes == occupied2 and sessionStateToJson(s) == before
    same(stateOf(s),numerical)
    close(ballast2)
    doAssert trainNextBatch(s).loss == trainNextBatch(reference).loss
    doAssert sessionStateToJson(s) == sessionStateToJson(reference)
    same(stateOf(s),stateOf(reference))
    close(reference)
    close(s)
    doAssert small.deviceBytes == 0
    close(small)
    inc cases

  block publicationAndMismatch:
    let path = directory / "oclAdam-true-4"
    let s = loadOpenClTrainingSession(ctx,path,x,y)
    let checksum = sha256File(path / "manifest.json")
    rejected: saveTrainingSessionCheckpoint(s,path)
    doAssert sha256File(path / "manifest.json") == checksum
    rejected: saveTrainingSessionCheckpoint(s,directory / "small-file",maxBytes=204)
    doAssert not dirExists(directory / "small-file")
    rejected: discard loadOpenClTrainingSession(ctx,path,x,y,maxDataBytes=8)
    let changed = empty(x.shape)
    changed.copyInto(x)
    changed[0,0] = cast[float32](cast[uint32](changed[0,0])+1'u32)
    rejected: discard loadOpenClTrainingSession(ctx,path,changed,y)
    let broken = directory / "stale-checksum"
    copyDir(path,broken)
    writeFile(broken / "session.json",readFile(broken / "session.json") & " ")
    rejected: restoreTrainingSessionCheckpoint(s,broken)
    let link = directory / "linked"
    createSymlink(path,link)
    rejected: saveTrainingSessionCheckpoint(s,link)
    rejected: discard loadOpenClTrainingSession(ctx,link,x,y)
    removeFile(link)
    let other = loadOpenClTrainingSession(ctx,directory / "oclSgd-true-4",x,y)
    let otherBefore = sessionStateToJson(other)
    let used = ctx.deviceBytes
    rejected: restoreTrainingSessionCheckpoint(other,path)
    doAssert ctx.deviceBytes == used and sessionStateToJson(other) == otherBefore
    close(other)
    for entryKind,entry in walkDir(directory):
      doAssert not extractFilename(entry).startsWith(".nimml-opencl-session-")
    close(s)
    inc cases
  doAssert ctx.deviceBytes == 0
finally:
  close(ctx)
  removeDir(directory)
  shutdownPool()

let report = %*{"schema":"nimml-opencl-session-qualification/v1","cases":cases,
  "passed":true,"device":info.name,"platform":info.platform,"version":info.version,
  "is_gpu":info.isGpu,"hardware_qualified":info.isGpu,"selection":selection,
  "nim_version":NimVersion,"commit":getEnv("GITHUB_SHA"),
  "scope":"same-device minibatch resume; immutable data, PCG, cursor, rate and weighted epoch loss"}
let output = getEnv("NIMML_OPENCL_SESSION_REPORT")
if output.len > 0: writeFile(output,$report & "\n")
echo "PASS OpenCL training sessions: ",cases," scenarios, isGpu=",info.isGpu
