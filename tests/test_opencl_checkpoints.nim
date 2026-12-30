## Same-device restart qualification, not a cross-driver bitwise promise.
import std/[os,tempfiles,json,sha1,tables,math,strutils]
import nimml
import nimml/gpu

template rejected(body: untyped) =
  block:
    var failed=false
    try: body
    except CatchableError: failed=true
    doAssert failed

proc exact(a,b: Tensor) =
  doAssert a.shape == b.shape
  let ac=a.contiguous
  let bc=b.contiguous
  for i in 0..<a.numel:
    doAssert cast[uint32](ac.basePtr[i]) == cast[uint32](bc.basePtr[i]), $i

proc sameState(a,b: OpenClTrainingSnapshot) =
  doAssert a.optimizer.config == b.optimizer.config and a.optimizer.steps == b.optimizer.steps
  for pair in [(a.weights,b.weights),(a.biases,b.biases),
      (a.optimizer.firstWeights,b.optimizer.firstWeights),
      (a.optimizer.secondWeights,b.optimizer.secondWeights),
      (a.optimizer.firstBiases,b.optimizer.firstBiases),
      (a.optimizer.secondBiases,b.optimizer.secondBiases)]:
    doAssert pair[0].len == pair[1].len
    for i in 0..<pair[0].len: exact(pair[0][i],pair[1][i])

proc stateOf(m: OpenClModel): OpenClTrainingSnapshot =
  let p=parametersToCpu(m)
  OpenClTrainingSnapshot(weights:p.weights,biases:p.biases,optimizer:optimizerStateToCpu(m))

proc source(): Model =
  result=sequential(dense(2,3,"hidden"),activationLayer("relu","act"),dense(3,2,"out"))
  result.name="resume-example"
  for p in result.params:
    for i in 0..<p.numel: p.basePtr[i]=float32(i mod 5+1)*0.04'f32

proc refreshHashes(path: string) =
  let manifest = %*{"schema":OpenClCheckpointSchema,
    "state_sha1": $secureHashFile(path / "state.json"),
    "tensors_sha1": $secureHashFile(path / "tensors.safetensors")}
  writeFile(path / "manifest.json",$manifest)

proc rate(step: int): float32 =
  if step mod 2 == 0: 0.02'f32 else: 0.007'f32

let selection=getEnv("NIMML_OPENCL_TEST_DEVICE","gpu")
doAssert selection in ["cpu","gpu"]
let kind=if selection == "cpu": oclCpuTest else: oclGpu
let ctx=newOpenClContext(deviceKind=kind,memoryLimit=8*1024*1024)
let info=ctx.deviceInfo
doAssert info.isGpu == (kind == oclGpu)
let directory=createTempDir("nimml-opencl-checkpoints-","")
var cases=0
try:
  block resumeTrajectories:
    let x=ones([5,2])
    let y=full([5,2],0.7'f32)
    let dx=toDevice(ctx,x)
    let dy=toDevice(ctx,y)
    try:
      for opt in [openClSgd(),openClAdam(weightDecay=0.03'f32),
                  openClAdamW(weightDecay=0.03'f32)]:
        let m=toOpenCl(source(),ctx,optimizer=opt)
        let first=directory / ($opt.kind & "-initial")
        saveTrainingCheckpoint(m,first)
        let pristine=loadOpenClTrainingCheckpoint(ctx,first)
        sameState(stateOf(m),stateOf(pristine))
        close(pristine)
        for step in 0..<3: discard trainStep(m,dx,dy,learningRate=rate(step))
        let path=directory / $opt.kind
        let before=stateOf(m)
        let payload=ctx.deviceBytes
        saveTrainingCheckpoint(m,path)
        sameState(stateOf(m),before)
        doAssert ctx.deviceBytes == payload
        let resumed=loadOpenClTrainingCheckpoint(ctx,path)
        doAssert toCpuModel(resumed).name == "resume-example"
        sameState(stateOf(resumed),before)
        let restored=toOpenCl(source(),ctx,optimizer=opt)
        discard trainStep(restored,dx,dy,learningRate=0.1'f32)
        restoreTrainingCheckpoint(restored,path)
        sameState(stateOf(restored),before)
        close(restored)
        for step in 3..<7:
          let a=trainStep(m,dx,dy,learningRate=rate(step))
          let b=trainStep(resumed,dx,dy,learningRate=rate(step))
          doAssert cast[uint32](a) == cast[uint32](b)
          sameState(stateOf(m),stateOf(resumed))
        exact(predict(m,x),predict(resumed,x))
        doAssert trainingSteps(resumed) == 7
        close(resumed)
        close(m)
        inc cases
    finally:
      close(dx)
      close(dy)
  doAssert ctx.deviceBytes == 0

  block snapshotAndValidation:
    let m=toOpenCl(source(),ctx,optimizer=openClAdam())
    let x=toDevice(ctx,ones([3,2]))
    let y=toDevice(ctx,ones([3,2]))
    discard trainStep(m,x,y)
    let snapshot=stateOf(m)
    let engine=newOpenClMlpFromState(ctx,snapshot)
    sameState(snapshotTraining(engine),snapshot)
    let keep=snapshotTraining(engine)
    snapshot.weights[0][0,0]=99
    sameState(snapshotTraining(engine),keep)
    close(engine)
    let baseline=stateOf(m)
    for mode in 0..5:
      var bad=stateOf(m)
      case mode
      of 0: bad.optimizer.steps = -1
      of 1: bad.optimizer.secondWeights[0].basePtr[0] = -1
      of 2: bad.optimizer.firstBiases.setLen(0)
      of 3: bad.weights[0].basePtr[0] = NaN.float32
      of 4: bad.optimizer.steps = 0
      else: bad.biases[0].requiresGrad = true
      let used=ctx.deviceBytes
      rejected: discard newOpenClMlpFromState(ctx,bad)
      doAssert ctx.deviceBytes == used
      sameState(stateOf(m),baseline)
    close(x)
    close(y)
    close(m)
    inc cases

  block corruptionAndRollback:
    let original=directory / $oclAdamW
    let m=loadOpenClTrainingCheckpoint(ctx,original)
    let before=stateOf(m)
    let payload=ctx.deviceBytes
    for mode in 0..13:
      let broken=directory / ("broken-" & $mode)
      copyDir(original,broken)
      let metaPath=broken / "state.json"
      if mode <= 5:
        let root=parseJson(readFile(metaPath))
        case mode
        of 0: root["schema"] = %"unknown"
        of 1: root["step"] = %(-1)
        of 2: root["optimizer"]["beta1"] = %1
        of 3: root["widths"] = %*[2,4,2]
        of 4: root["step"] = %0
        else: root["extra"] = %true
        writeFile(metaPath,$root)
        refreshHashes(broken)
      elif mode <= 9:
        var tensors=loadF32(broken / "tensors.safetensors")
        case mode
        of 6: tensors.del("first_weight.0")
        of 7: tensors["second_weight.0"].basePtr[0] = -1
        of 8: tensors["weight.0"].basePtr[0] = Inf.float32
        else: tensors["extra"] = ones([1])
        saveF32(broken / "tensors.safetensors",tensors)
        refreshHashes(broken)
      elif mode == 10:
        writeFile(metaPath,readFile(metaPath) & " ") # stale integrity receipt
      elif mode == 11:
        removeFile(broken / "tensors.safetensors")
      elif mode == 12:
        let tensorPath=broken / "tensors.safetensors"
        var bytes=readFile(tensorPath)
        bytes[0]=char(255) # bad header length AND stale checksum
        writeFile(tensorPath,bytes)
      else:
        let tensorPath=broken / "tensors.safetensors"
        writeFile(tensorPath,readFile(tensorPath).replace("F32","F16"))
        refreshHashes(broken)
      rejected: restoreTrainingCheckpoint(m,broken)
      sameState(stateOf(m),before)
      doAssert ctx.deviceBytes == payload
      removeDir(broken)
    rejected: restoreTrainingCheckpoint(m,original,maxBytes=16)
    let other=toOpenCl(source(),ctx,optimizer=openClAdam())
    let otherBefore=stateOf(other)
    rejected: restoreTrainingCheckpoint(other,original)
    sameState(stateOf(other),otherBefore)
    close(other)
    let wrong=toOpenCl(sequential(dense(2,4),activationLayer("relu"),dense(4,2)),
                       ctx,optimizer=openClAdamW(weightDecay=0.03'f32))
    let wrongBefore=stateOf(wrong)
    rejected: restoreTrainingCheckpoint(wrong,original)
    sameState(stateOf(wrong),wrongBefore)
    close(wrong)
    # Failed restores must not perturb the next successful AdamW step.
    let reference=loadOpenClTrainingCheckpoint(ctx,original)
    let x=toDevice(ctx,ones([5,2]))
    let y=toDevice(ctx,full([5,2],0.7'f32))
    doAssert trainStep(m,x,y,rate(3)) == trainStep(reference,x,y,rate(3))
    sameState(stateOf(m),stateOf(reference))
    for t in [x,y]: close(t)
    close(reference)
    close(m)
    inc cases

  block publicationAndBudget:
    let path=directory / $oclAdam
    let m=loadOpenClTrainingCheckpoint(ctx,path)
    let hashBefore = $secureHashFile(path / "manifest.json")
    let used=ctx.deviceBytes
    rejected: saveTrainingCheckpoint(m,path)
    doAssert $secureHashFile(path / "manifest.json") == hashBefore
    let impossible=directory / "too-small"
    # Payload fits but the SafeTensors header does not: exercise staging cleanup.
    rejected: saveTrainingCheckpoint(m,impossible,maxBytes=204)
    doAssert not dirExists(impossible) and ctx.deviceBytes == used
    for entryKind,entry in walkDir(directory):
      doAssert not extractFilename(entry).startsWith(".nimml-opencl-state-")
    let alias=directory / "linked"
    createSymlink(path,alias)
    rejected: discard loadOpenClTrainingCheckpoint(ctx,alias)
    rejected: saveTrainingCheckpoint(m,alias)
    removeFile(alias)
    close(m)
    # Original P=68 bytes, restored Adam candidate needs 3P=204 bytes.
    # Limit allows partial candidate upload but not the complete replacement.
    let small=newOpenClContext(deviceKind=kind,memoryLimit=268)
    let target=toOpenCl(source(),small,optimizer=openClAdam(weightDecay=0.03'f32))
    let before=stateOf(target)
    let resident=small.deviceBytes
    rejected: restoreTrainingCheckpoint(target,path)
    doAssert small.deviceBytes == resident
    sameState(stateOf(target),before)
    close(target)
    doAssert small.deviceBytes == 0
    close(small)
    inc cases
  doAssert ctx.deviceBytes == 0
finally:
  close(ctx)
  removeDir(directory)
  shutdownPool()

let report = %*{"schema":"nimml-opencl-checkpoint-qualification/v1","cases":cases,
  "passed":true,"device":info.name,"platform":info.platform,"version":info.version,
  "is_gpu":info.isGpu,"hardware_qualified":info.isGpu,"selection":selection,
  "nim_version":NimVersion,"commit":getEnv("GITHUB_SHA"),
  "scope":"same-device optimizer-step resume; data order and rate caller-owned"}
let output=getEnv("NIMML_OPENCL_CHECKPOINT_REPORT")
if output.len > 0: writeFile(output,$report & "\n")
echo "PASS OpenCL checkpoints: ",cases," scenarios, isGpu=",info.isGpu
