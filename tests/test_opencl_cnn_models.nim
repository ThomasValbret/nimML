## Whole-model CNN transactions, scalar FP64 trajectories and exact resume.
import std/[os,tempfiles,json,sha1,math]
import nimml
import nimml/gpu
import ./support/opencl_cnn_oracle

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

proc near(a: Tensor; b: Host64; atol=3e-5; rtol=3e-4) =
  doAssert a.shape == b.shape
  let c = a.contiguous
  for i,v in b.data:
    let actual = float64(c.basePtr[i])
    doAssert classify(actual) notin {fcNan,fcInf,fcNegInf}
    doAssert abs(actual-v) <= atol+rtol*abs(v), $i & ": " & $actual & " vs " & $v

proc stateOf[T: OpenClModel|OpenClTrainingSession](m: T): OpenClTrainingSnapshot =
  let p = parametersToCpu(m)
  OpenClTrainingSnapshot(weights:p.weights,biases:p.biases,optimizer:optimizerStateToCpu(m))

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
  result = sequential(conv2d(1,2,2,2,sH=2,pH=1,name="conv-a"),activationLayer("relu","ra"),
    conv2d(2,2,1,2,name="conv-b"),activationLayer("relu","rb"),flatten("flat"),
    dense(8,3,"hidden"),activationLayer("relu","rc"),dense(3,2,"out"))
  result.name = "cnn-transaction"
  for index,p in result.params:
    for i in 0..<p.numel:
      p.basePtr[i] = if p.shape.len == 1: 0.05'f32 else: float32((i+index) mod 7+1)*0.03'f32

proc data(): tuple[x,mse,labels: Tensor] =
  result.x = empty([5,1,3,4])
  result.mse = empty([5,2])
  result.labels = empty([5,1])
  for i in 0..<result.x.numel: result.x.basePtr[i] = float32(i mod 11+1)*0.07'f32
  for i in 0..<result.mse.numel: result.mse.basePtr[i] = float32(i mod 5+1)*0.1'f32
  for i in 0..<5: result.labels[i,0] = float32(i mod 2)

proc refresh(path: string) =
  let root = parseJson(readFile(path / "state.json"))
  writeFile(path / "manifest.json",$(%*{"schema":root["schema"],
    "state_sha1": $secureHashFile(path / "state.json"),
    "tensors_sha1": $secureHashFile(path / "tensors.safetensors")}))

let selection = getEnv("NIMML_OPENCL_TEST_DEVICE","gpu")
doAssert selection in ["cpu","gpu"]
let kind = if selection == "cpu": oclCpuTest else: oclGpu
let ctx = newOpenClContext(deviceKind=kind,memoryLimit=8*1024*1024)
let info = ctx.deviceInfo
doAssert info.isGpu == (kind == oclGpu)
let dir = createTempDir("nimml-opencl-cnn-models-","")
let d = data()
var cases = 0
try:
  block ownedReshape:
    let host = empty([2,3,5])
    for i in 0..<host.numel: host.basePtr[i] = float32(i)-7'f32
    let original = toDevice(ctx,host)
    let flat = reshapeCopy(original,[2,15])
    rejected: discard reshapeCopy(original,[31])
    rejected: discard reshapeCopy(original,[-1])
    close(original)
    let restored = reshapeCopy(flat,[2,3,5])
    exact(toCpu(restored),host)
    close(restored)
    close(flat)
    let emptyDevice = toDevice(ctx,zeros([0,2,3]))
    let emptyFlat = reshapeCopy(emptyDevice,[0,6])
    doAssert toCpu(emptyFlat).shape == @[0,6]
    close(emptyFlat)
    close(emptyDevice)
    inc cases

  for objective in [oclMse,oclSparseCrossEntropy]:
    let y = if objective == oclMse: d.mse else: d.labels
    let x64 = host64(d.x)
    let y64 = host64(y)
    block finiteDifferences:
      var oracle = initOracle(source())
      let g = gradients64(oracle,x64,y64,objective)
      for p in 0..<oracle.weights.len:
        for at in [0,oracle.weights[p].data.high]:
          let old = oracle.weights[p].data[at]
          oracle.weights[p].data[at] = old+1e-5
          let hi = loss64(oracle,x64,y64,objective)
          oracle.weights[p].data[at] = old-1e-5
          let lo = loss64(oracle,x64,y64,objective)
          oracle.weights[p].data[at] = old
          doAssert abs((hi-lo)/2e-5-g.weights[p].data[at]) < 2e-7
        let old = oracle.biases[p].data[0]
        oracle.biases[p].data[0] = old+1e-5
        let hi = loss64(oracle,x64,y64,objective)
        oracle.biases[p].data[0] = old-1e-5
        let lo = loss64(oracle,x64,y64,objective)
        oracle.biases[p].data[0] = old
        doAssert abs((hi-lo)/2e-5-g.biases[p].data[0]) < 2e-7
      inc cases
    for opt in [openClSgd(),openClAdam(weightDecay=0.02'f32),openClAdamW(weightDecay=0.02'f32)]:
      let cpu = source()
      var oracle = initOracle(cpu)
      var model = toOpenCl(cpu,ctx,inputShape=[1,3,4],optimizer=opt,lossKind=objective)
      let initial = stateOf(model)
      let dx = toDevice(ctx,d.x)
      let dy = toDevice(ctx,y)
      near(predict(model,d.x),forward64(oracle,x64)[^1])
      for step in 0..<12:
        if step == 5:
          let path = dir / ($objective & "-" & $opt.kind)
          saveTrainingCheckpoint(model,path)
          doAssert parseJson(readFile(path / "state.json"))["schema"].getStr() == OpenClCnnCheckpointSchema
          let before = stateOf(model)
          close(model)
          model = loadOpenClTrainingCheckpoint(ctx,path)
          same(before,stateOf(model))
        let rate = if step < 7: 0.005'f32 else: 0.002'f32
        let expected = step64(oracle,x64,y64,objective,opt,rate)
        let loss = trainStep(model,dx,dy,learningRate=rate)
        doAssert abs(float64(loss)-expected) <= 3e-5+3e-4*abs(expected)
        let actual = stateOf(model)
        for i in 0..<oracle.weights.len:
          near(actual.weights[i],oracle.weights[i])
          near(actual.biases[i],oracle.biases[i])
          if opt.kind != oclSgd:
            near(actual.optimizer.firstWeights[i],oracle.mw[i])
            near(actual.optimizer.secondWeights[i],oracle.vw[i])
            near(actual.optimizer.firstBiases[i],oracle.mb[i])
            near(actual.optimizer.secondBiases[i],oracle.vb[i])
        doAssert actual.optimizer.steps == oracle.steps
      for i in 0..<initial.weights.len:
        exact(cpu.params[2*i],initial.weights[i])
        exact(cpu.params[2*i+1],initial.biases[i])
      let exported = toCpuModel(model)
      doAssert exported.name == cpu.name and exported.layers.len == cpu.layers.len
      near(predict(exported,d.x),forward64(oracle,x64)[^1])
      let inference = dir / ($objective & "-" & $opt.kind & "-inference.safetensors")
      saveModel(model,inference)
      near(predict(loadModel(inference),d.x),forward64(oracle,x64)[^1])
      let imported = loadOpenClModel(ctx,inference,inputShape=[1,3,4],optimizer=opt,lossKind=objective)
      doAssert trainingSteps(imported) == 0
      exact(predict(imported,d.x),predict(model,d.x))
      close(imported)
      close(dy)
      close(dx)
      close(model)
      inc cases
  doAssert ctx.deviceBytes == 0

  for objective in [oclMse,oclSparseCrossEntropy]:
    let y = if objective == oclMse: d.mse else: d.labels
    let a = toOpenCl(source(),ctx,inputShape=[1,3,4],optimizer=openClAdamW(),lossKind=objective)
    let b = toOpenCl(source(),ctx,inputShape=[1,3,4],optimizer=openClAdamW(),lossKind=objective)
    let hist = fit(a,d.x,y,epochs=3,batchSize=2,learningRate=0.004'f32,seed=77,
                   valX=d.x,valY=y)
    let dl = dataLoader(tensorDataset(d.x,y),2,shuffle=true,rng=newRng(77))
    for epoch in 0..<3:
      prepareEpoch(dl)
      var weighted = 0.0
      for i in 0..<dl.numBatches:
        let (xb,yb) = takeBatch(dl,i)
        let dx = toDevice(ctx,xb)
        let dy = toDevice(ctx,yb)
        weighted += float64(trainStep(b,dx,dy,0.004'f32))*float64(xb.shape[0])
        close(dy)
        close(dx)
      doAssert hist.trainLoss[epoch] == float32(weighted/5)
    same(stateOf(a),stateOf(b))
    doAssert trainingSteps(a) == 9 and hist.valLoss.len == 3
    let batched = evaluate(a,d.x,y,batchSize=2)
    let full = evaluate(a,d.x,y,batchSize=5)
    doAssert abs(batched.loss-full.loss) < 2e-6'f32
    doAssert abs(batched.metrics[0][1]-full.metrics[0][1]) < 2e-6'f32
    doAssert predict(a,zeros([0,1,3,4])).shape == @[0,2]
    close(a)
    close(b)
    inc cases

  for objective in [oclMse,oclSparseCrossEntropy]:
    for opt in [openClSgd(),openClAdam(),openClAdamW()]:
      let y = if objective == oclMse: d.mse else: d.labels
      let model = toOpenCl(source(),ctx,inputShape=[1,3,4],optimizer=opt,lossKind=objective)
      let control = newOpenClTrainingSession(model,d.x,y,batchSize=2,seed=91)
      var resumed = newOpenClTrainingSession(model,d.x,y,batchSize=2,seed=91)
      close(model)
      for step in 0..<7:
        if step == 4:
          setLearningRate(control,0.002'f32)
          setLearningRate(resumed,0.002'f32)
        if step in [0,1,3,4]:
          let path = dir / ("session-" & $objective & "-" & $opt.kind & "-" & $step)
          saveTrainingSessionCheckpoint(resumed,path)
          close(resumed)
          resumed = loadOpenClTrainingSession(ctx,path,d.x,y)
        let first = trainNextBatch(control)
        let second = trainNextBatch(resumed)
        doAssert first == second
        same(stateOf(control),stateOf(resumed))
        doAssert sessionStateToJson(control) == sessionStateToJson(resumed)
      close(resumed)
      close(control)
      inc cases
  doAssert ctx.deviceBytes == 0

  block rejectionBeforeUpload:
    let used = ctx.deviceBytes
    rejected: discard toOpenCl(source(),ctx)
    rejected: discard toOpenCl(source(),ctx,inputShape=[1,3])
    rejected: discard toOpenCl(source(),ctx,inputShape=[1,4,4])
    rejected: discard toOpenCl(source(),ctx,inputShape=[0,3,4])
    let bad = source()
    bad.layers[1] = activationLayer("tanh")
    rejected: discard toOpenCl(bad,ctx,inputShape=[1,3,4])
    bad.layers[1] = activationLayer("relu")
    ConvLayer(bad.layers[0]).is1d = true
    rejected: discard toOpenCl(bad,ctx,inputShape=[1,3,4])
    ConvLayer(bad.layers[0]).is1d = false
    bad.layers[0].grads[0] = nil
    rejected: discard toOpenCl(bad,ctx,inputShape=[1,3,4])
    let model = toOpenCl(source(),ctx,inputShape=[1,3,4],lossKind=oclSparseCrossEntropy)
    let before = stateOf(model)
    let labels = empty(d.labels.shape)
    labels.copyInto(d.labels)
    labels[4,0] = 2
    rejected: discard fit(model,d.x,labels,epochs=1,batchSize=2)
    same(before,stateOf(model))
    rejected: discard predict(model,ones([5,12]))
    close(model)
    doAssert ctx.deviceBytes == used
    inc cases

  block lateConvolutionFailure:
    # Dense candidates are finite, but the earliest Conv candidate overflows.
    # Nothing (including the already-prepared Dense update) may commit.
    let cpu = sequential(conv2d(1,1,1,1),activationLayer("relu"),flatten(),dense(1,1))
    ConvLayer(cpu.layers[0]).W.fill(1e-20'f32)
    ConvLayer(cpu.layers[0]).b.fill(1)
    DenseLayer(cpu.layers[3]).W.fill(1)
    DenseLayer(cpu.layers[3]).b.fill(1)
    let a = toOpenCl(cpu,ctx,inputShape=[1,1,1])
    let b = toOpenCl(cpu,ctx,inputShape=[1,1,1])
    let dx = toDevice(ctx,full([1,1,1,1],1e20'f32))
    let dy = toDevice(ctx,zeros([1,1]))
    let before = stateOf(a)
    let used = ctx.deviceBytes
    rejected: discard trainStep(a,dx,dy,1e20'f32)
    same(stateOf(a),before)
    doAssert ctx.deviceBytes == used
    doAssert trainStep(a,dx,dy,1e-20'f32) == trainStep(b,dx,dy,1e-20'f32)
    same(stateOf(a),stateOf(b))
    close(dy)
    close(dx)
    close(a)
    close(b)
    inc cases

  block corruptedTopology:
    let original = dir / "oclMse-oclAdamW"
    let model = loadOpenClTrainingCheckpoint(ctx,original)
    let before = stateOf(model)
    let used = ctx.deviceBytes
    for mode in 0..10:
      let path = dir / ("broken-cnn-" & $mode)
      copyDir(original,path)
      let root = parseJson(readFile(path / "state.json"))
      let layer = root["cnn"]["layers"][0]
      case mode
      of 0: root["cnn"]["input"].elems[0] = %0
      of 1: layer["shape"].elems[1] = %3
      of 2: layer["stride"].elems[0] = %0
      of 3: layer["padding"].elems[1] = %(-1)
      of 4: root["cnn"]["layers"] = newJArray()
      of 5: root["widths"].elems[0] = %9
      of 6: root.delete("loss")
      of 7: root["schema"] = %OpenClClassificationCheckpointSchema
      of 8: root["cnn"]["extra"] = %true
      of 9: layer["shape"] = %"not an array"
      else: root["layer_names"] = newJArray()
      writeFile(path / "state.json",$root)
      refresh(path)
      rejected: restoreTrainingCheckpoint(model,path)
      same(stateOf(model),before)
      doAssert ctx.deviceBytes == used
    # Valid, same parameter sizes and Flatten width, DIFFERENT spatial sampling.
    let otherPath = dir / "other-geometry"
    copyDir(original,otherPath)
    let root = parseJson(readFile(otherPath / "state.json"))
    let layer = root["cnn"]["layers"][0]
    layer["stride"].elems[1] = %2
    layer["padding"].elems[1] = %1
    writeFile(otherPath / "state.json",$root)
    refresh(otherPath)
    let other = loadOpenClTrainingCheckpoint(ctx,otherPath)
    close(other)
    rejected: restoreTrainingCheckpoint(model,otherPath)
    same(stateOf(model),before)
    close(model)
    inc cases

  block memoryRollback:
    let limited = newOpenClContext(deviceKind=kind,memoryLimit=8192)
    let path = dir / "oclMse-oclAdamW"
    let model = loadOpenClTrainingCheckpoint(limited,path)
    let reference = loadOpenClTrainingCheckpoint(ctx,path)
    let before = stateOf(model)
    let used = limited.deviceBytes
    let ballast = toDevice(limited,zeros([(8192-used-100) div 4]))
    let occupied = limited.deviceBytes
    rejected: restoreTrainingCheckpoint(model,path)
    same(stateOf(model),before)
    doAssert limited.deviceBytes == occupied
    close(ballast)
    let dx = toDevice(limited,d.x)
    let dy = toDevice(limited,d.mse)
    let rx = toDevice(ctx,d.x)
    let ry = toDevice(ctx,d.mse)
    let more = toDevice(limited,zeros([(8192-limited.deviceBytes-32) div 4]))
    let full = limited.deviceBytes
    rejected: discard trainStep(model,dx,dy)
    doAssert limited.deviceBytes == full
    same(stateOf(model),before)
    close(more)
    doAssert trainStep(model,dx,dy) == trainStep(reference,rx,ry)
    same(stateOf(model),stateOf(reference))
    close(dx)
    close(dy)
    close(rx)
    close(ry)
    close(model)
    close(reference)
    doAssert limited.deviceBytes == 0
    close(limited)
    inc cases
  doAssert ctx.deviceBytes == 0
finally:
  close(ctx)
  removeDir(dir)
  shutdownPool()

let report = %*{"schema":"nimml-opencl-cnn-models/v1","passed":true,"cases":cases,
  "device":info.name,"platform":info.platform,"version":info.version,"is_gpu":info.isGpu,
  "hardware_qualified":info.isGpu,"compiler":NimVersion,"commit":getEnv("GITHUB_SHA"),
  "oracle":"independent scalar FP64 CNN forward, adjoints, SGD/Adam/AdamW",
  "trajectories":6,"steps_per_trajectory":12,"session_trajectories":6,
  "corrupt_topologies":11}
let reportPath = getEnv("NIMML_OPENCL_CNN_REPORT")
if reportPath.len > 0: writeFile(reportPath,$report)
echo "PASS OpenCL CNN models: ",cases," scenarios, isGpu=",info.isGpu
