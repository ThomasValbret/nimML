## Pooling primitives, whole CNN trajectories and topology-safe resume.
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

proc source(mode: int): Model =
  result = sequential(conv2d(1,2,2,2,name="conv-a"),activationLayer("relu","ra"))
  if mode == 1: result.add(avgPool2d(2,2,1,2,"pool-a"))
  else: result.add(maxPool2d(2,2,1,2,"pool-a"))
  var width = 18 # [2,3,3] after convolution and pooling, from [1,5,7].
  if mode == 2:
    result.add(conv2d(2,2,1,1,name="conv-b"))
    result.add(activationLayer("relu","rb"))
    result.add(avgPool2d(2,2,1,1,"pool-b"))
    width = 8
  result.add(flatten("flat"))
  result.add(dense(width,4,"hidden"))
  result.add(activationLayer("relu","rh"))
  result.add(dense(4,3,"out"))
  result.name = "pooled-cnn"
  for l in result.layers:
    if l of ConvLayer:
      let c = ConvLayer(l)
      for i in 0..<c.W.numel: c.W.basePtr[i] = 0.04'f32+float32(i)*0.003'f32
      c.b.fill(0.1'f32)
    elif l of DenseLayer:
      let d = DenseLayer(l)
      for i in 0..<d.W.numel: d.W.basePtr[i] = float32(i mod 11-5)*0.02'f32
      d.b.fill(0.3'f32)

proc data(): tuple[x,mse,labels: Tensor] =
  result.x = empty([5,1,5,7])
  result.mse = empty([5,3])
  result.labels = empty([5,1])
  for n in 0..<5:
    for i in 0..<35: result.x.basePtr[n*35+i] = float32(i+1)*0.02'f32+float32(n)*0.03'f32
    result.labels[n,0] = float32(n mod 3)
  for i in 0..<result.mse.numel: result.mse.basePtr[i] = float32(i mod 7)*0.05'f32

proc refresh(path: string) =
  let root = parseJson(readFile(path / "state.json"))
  writeFile(path / "manifest.json",$(%*{"schema":root["schema"],
    "state_sha1": $secureHashFile(path / "state.json"),
    "tensors_sha1": $secureHashFile(path / "tensors.safetensors")}))

let selection = getEnv("NIMML_OPENCL_TEST_DEVICE","gpu")
doAssert selection in ["cpu","gpu"]
let kind = if selection == "cpu": oclCpuTest else: oclGpu
let ctx = newOpenClContext(deviceKind=kind,memoryLimit=16*1024*1024)
let info = ctx.deviceInfo
doAssert info.isGpu == (kind == oclGpu)
let dir = createTempDir("nimml-opencl-pooling-","")
let d = data()
var cases = 0
try:
  for pk in [oclMaxPool,oclAvgPool]:
    for dims in [[2,3,7,9],[1,1,1,1],[1,2,3,7],[0,2,5,7],
                 [1,1,1,255],[1,1,1,256],[1,1,1,257],[1,1,7,10]]:
      let h = dims[2]
      let w = dims[3]
      let config = openClPool2dConfig(min(2,h),min(3,w),1,2,pk)
      # Noncontiguous host view and negative data, including all-negative windows.
      let storage = empty([dims[0],dims[1],h,w+2])
      for i in 0..<storage.numel: storage.basePtr[i] = float32(i mod 29-20)*0.125'f32
      let x = storage.slice(3,1,w+1)
      let expected = poolForward64(host64(x),config.kernelH,config.kernelW,
                                   config.strideH,config.strideW,pk == oclMaxPool)
      doAssert pool2dOutputShape(x.shape,config) == expected.shape
      let upstream = empty(expected.shape)
      for i in 0..<upstream.numel: upstream.basePtr[i] = float32(i mod 13-6)*0.25'f32
      let dx = toDevice(ctx,x)
      let dg = toDevice(ctx,upstream)
      let outp = pool2d(dx,config)
      let back = pool2dBackward(dx,dg,config)
      near(toCpu(outp),expected,2e-6,2e-5)
      near(toCpu(back),poolBackward64(host64(x),host64(upstream),config.kernelH,
        config.kernelW,config.strideH,config.strideW,pk == oclMaxPool),2e-6,2e-5)
      exact(toCpu(dx),x)
      exact(toCpu(dg),upstream)
      if dims[0] > 0:
        let cpu: Layer = if pk == oclMaxPool:
          maxPool2d(config.kernelH,config.kernelW,config.strideH,config.strideW)
        else: avgPool2d(config.kernelH,config.kernelW,config.strideH,config.strideW)
        let f = forwardCtx(cpu,x)
        near(toCpu(outp),host64(f.y),2e-6,2e-5)
        near(toCpu(back),host64(backwardCtx(cpu,f.ctx,upstream)),2e-6,2e-5)
      close(back); close(outp); close(dg); close(dx)
      doAssert deviceBytes(ctx) == 0
    inc cases

  block tiesAndGaps:
    let config = openClPool2dConfig(2,2,1,1)
    let x = toDevice(ctx,ones([1,1,3,3]))
    let g = empty([1,1,2,2])
    for i in 0..<4: g.basePtr[i] = float32(i+1)
    let dg = toDevice(ctx,g)
    let back = pool2dBackward(x,dg,config)
    let expected = zeros([1,1,3,3])
    expected.basePtr[0]=1; expected.basePtr[1]=2
    expected.basePtr[3]=3; expected.basePtr[4]=4
    exact(toCpu(back),expected)
    close(back); close(dg); close(x)
    let zero = zeros([1,1,2,2])
    zero.basePtr[0] = -0.0'f32
    let dz = toDevice(ctx,zero)
    let pz = pool2d(dz,openClPool2dConfig(2,2))
    doAssert cast[uint32](toCpu(pz).basePtr[0]) == 0x80000000'u32
    close(pz); close(dz)
    for pk in [oclMaxPool,oclAvgPool]:
      let host = ones([1,1,7,10])
      let cfg = openClPool2dConfig(2,2,3,4,pk)
      let dx = toDevice(ctx,host)
      let dg = toDevice(ctx,ones(pool2dOutputShape(host.shape,cfg)))
      let back = pool2dBackward(dx,dg,cfg)
      near(toCpu(back),poolBackward64(host64(host),host64(toCpu(dg)),2,2,3,4,pk == oclMaxPool))
      doAssert toCpu(back).basePtr[2*10+2] == 0
      close(back); close(dg); close(dx)
    inc cases

  for pk in [oclMaxPool,oclAvgPool]:
    let x = empty([1,1,3,4])
    for i in 0..<x.numel: x.basePtr[i] = float32(i+1)*0.125'f32
    let config = openClPool2dConfig(2,2,1,1,pk)
    let g = full([1,1,2,3],0.3'f32)
    var hx = host64(x)
    let hg = host64(g)
    let gradient = poolBackward64(hx,hg,2,2,1,1,pk == oclMaxPool)
    for i in 0..<x.numel:
      let old = hx.data[i]
      hx.data[i] = old+1e-5
      let plus = poolForward64(hx,2,2,1,1,pk == oclMaxPool)
      hx.data[i] = old-1e-5
      let minus = poolForward64(hx,2,2,1,1,pk == oclMaxPool)
      hx.data[i] = old
      var finite = 0.0
      for j in 0..<hg.data.len: finite += (plus.data[j]-minus.data[j])*hg.data[j]/2e-5
      doAssert abs(finite-gradient.data[i]) < 1e-8
    let dx = toDevice(ctx,x)
    let dg = toDevice(ctx,g)
    let back = pool2dBackward(dx,dg,config)
    near(toCpu(back),gradient,2e-6,2e-5)
    close(back); close(dg); close(dx)
    inc cases

  block invalidGeometry:
    rejected: discard openClPool2dConfig(0,2)
    rejected: discard openClPool2dConfig(2,2,0,1)
    rejected: discard openClPool2dConfig(2,2,-2,1)
    let cfg = openClPool2dConfig(2,3)
    doAssert cfg.strideH == 2 and cfg.strideW == 3
    for dims in [@[-1,1,3,3],@[1,0,3,3],@[1,1,1,3],@[1,1,3],
                 @[int(high(cint)),int(high(cint)),int(high(cint)),int(high(cint))]]:
      rejected: discard pool2dOutputShape(dims,cfg)
    let x = toDevice(ctx,ones([1,1,3,3]))
    let wrong = toDevice(ctx,ones([1,1,2,3]))
    let used = deviceBytes(ctx)
    rejected: discard pool2dBackward(x,wrong,openClPool2dConfig(2,2))
    rejected: discard pool2d(OpenClTensor(nil),cfg)
    doAssert deviceBytes(ctx) == used
    close(wrong); close(x)
    inc cases

  block nonfiniteAndOverflow:
    for pk in [oclMaxPool,oclAvgPool]:
      let cfg = openClPool2dConfig(2,2,1,1,pk)
      for bad in [NaN.float32,Inf.float32,NegInf.float32]:
        let host = ones([1,1,3,3])
        host.basePtr[8] = bad
        let x = toDevice(ctx,host)
        let g = toDevice(ctx,ones([1,1,2,2]))
        let before = deviceBytes(ctx)
        rejected: discard pool2d(x,cfg)
        rejected: discard pool2dBackward(x,g,cfg)
        doAssert deviceBytes(ctx) == before
        close(g); close(x)
      let x = toDevice(ctx,ones([1,1,3,3]))
      let invalid = toDevice(ctx,full([1,1,2,2],NaN.float32))
      let before = deviceBytes(ctx)
      rejected: discard pool2dBackward(x,invalid,cfg)
      doAssert deviceBytes(ctx) == before
      close(invalid); close(x)
    let huge = toDevice(ctx,full([1,1,2,2],3e38'f32))
    let before = deviceBytes(ctx)
    rejected: discard pool2d(huge,openClPool2dConfig(2,2,kind=oclAvgPool))
    doAssert deviceBytes(ctx) == before
    close(huge)
    inc cases

  block foreignAndClosed:
    let other = newOpenClContext(deviceKind=kind)
    let x = toDevice(ctx,ones([1,1,2,2]))
    let g = toDevice(other,ones([1,1,1,1]))
    rejected: discard pool2dBackward(x,g,openClPool2dConfig(2,2))
    close(other)
    rejected: discard pool2d(g,openClPool2dConfig(1,1))
    close(g); close(x)
    doAssert deviceBytes(other) == 0
    inc cases

  let opts = [openClSgd(),openClAdam(beta1=0.7'f32,beta2=0.8'f32,epsilon=0.01'f32),
              openClAdamW(beta1=0.7'f32,beta2=0.8'f32,epsilon=0.01'f32,weightDecay=0.01'f32)]
  for mode in 0..2:
    for objective in [oclMse,oclSparseCrossEntropy]:
      let y = if objective == oclMse: d.mse else: d.labels
      let hx = host64(d.x)
      let hy = host64(y)
      for opt in opts:
        let cpu = source(mode)
        var oracle = initOracle(cpu)
        var m = toOpenCl(cpu,ctx,inputShape=[1,5,7],optimizer=opt,lossKind=objective)
        let dx = toDevice(ctx,d.x)
        let dy = toDevice(ctx,y)
        for step in 0..<12:
          let rate = if step < 7: 0.002'f32 else: 0.001'f32
          let want = step64(oracle,hx,hy,objective,opt,rate)
          let got = trainStep(m,dx,dy,learningRate=rate)
          doAssert abs(float64(got)-want) < 3e-5+3e-4*abs(want)
          let actual = stateOf(m)
          doAssert actual.optimizer.steps == oracle.steps
          for i in 0..<actual.weights.len:
            near(actual.weights[i],oracle.weights[i])
            near(actual.biases[i],oracle.biases[i])
            if opt.kind != oclSgd:
              near(actual.optimizer.firstWeights[i],oracle.mw[i])
              near(actual.optimizer.secondWeights[i],oracle.vw[i])
              near(actual.optimizer.firstBiases[i],oracle.mb[i])
              near(actual.optimizer.secondBiases[i],oracle.vb[i])
          if step == 4:
            let path = dir / ("trajectory-" & $cases)
            saveTrainingCheckpoint(m,path)
            doAssert parseJson(readFile(path / "state.json"))["schema"].getStr() == OpenClPooledCnnCheckpointSchema
            let rebuilt = loadOpenClTrainingCheckpoint(ctx,path)
            same(actual,stateOf(rebuilt))
            close(m)
            m = rebuilt
        let cpuCopy = toCpuModel(m)
        near(predict(m,d.x),host64(predict(cpuCopy,d.x)))
        doAssert cpuCopy.layers.len == cpu.layers.len
        for i in 0..<cpu.layers.len: doAssert cpuCopy.layers[i].name == cpu.layers[i].name
        close(dy); close(dx); close(m)
        doAssert deviceBytes(ctx) == 0
        inc cases

  for mode in 0..2:
    let a = toOpenCl(source(mode),ctx,inputShape=[1,5,7],optimizer=opts[2],lossKind=oclSparseCrossEntropy)
    let b = toOpenCl(source(mode),ctx,inputShape=[1,5,7],optimizer=opts[2],lossKind=oclSparseCrossEntropy)
    let history = fit(a,d.x,d.labels,epochs=3,batchSize=2,seed=17,learningRate=0.002'f32)
    let loader = dataLoader(tensorDataset(d.x,d.labels),2,shuffle=true,rng=newRng(17))
    for epoch in 0..<3:
      prepareEpoch(loader)
      var total = 0.0
      for k in 0..<loader.numBatches:
        let (xb,yb) = takeBatch(loader,k)
        let dx = toDevice(ctx,xb)
        let dy = toDevice(ctx,yb)
        total += float64(trainStep(b,dx,dy,learningRate=0.002'f32))*float64(xb.shape[0])
        close(dy); close(dx)
      doAssert history.trainLoss[epoch] == float32(total/5)
    same(stateOf(a),stateOf(b))
    let score = evaluate(a,d.x,d.labels,batchSize=2)
    let whole = evaluate(a,d.x,d.labels,batchSize=5)
    doAssert abs(score.loss-whole.loss) < 1e-5 and abs(score.metrics[0][1]-whole.metrics[0][1]) < 1e-6
    let path = dir / ("inference-" & $mode & ".safetensors")
    saveModel(a,path)
    let restored = loadOpenClModel(ctx,path,inputShape=[1,5,7],lossKind=oclSparseCrossEntropy)
    exact(predict(a,d.x),predict(restored,d.x))
    doAssert trainingSteps(restored) == 0
    close(restored); close(b); close(a)
    inc cases

  for mode in 0..2:
    for opt in opts:
      let model = toOpenCl(source(mode),ctx,inputShape=[1,5,7],optimizer=opt,lossKind=oclSparseCrossEntropy)
      let a = newOpenClTrainingSession(model,d.x,d.labels,batchSize=2,seed=9,learningRate=0.002'f32)
      var b = newOpenClTrainingSession(model,d.x,d.labels,batchSize=2,seed=9,learningRate=0.002'f32)
      for step in 0..<8:
        if step == 4:
          setLearningRate(a,0.001'f32); setLearningRate(b,0.001'f32)
        let ra = trainNextBatch(a)
        let rb = trainNextBatch(b)
        doAssert ra == rb
        same(stateOf(a),stateOf(b))
        doAssert sessionStateToJson(a) == sessionStateToJson(b)
        if step in [1,2,5]:
          let path = dir / ("session-" & $cases & "-" & $step)
          saveTrainingSessionCheckpoint(b,path)
          let resumed = loadOpenClTrainingSession(ctx,path,d.x,d.labels)
          close(b)
          b = resumed
      close(b); close(a); close(model)
      doAssert deviceBytes(ctx) == 0
      inc cases

  block checkpointTopology:
    let m = toOpenCl(source(0),ctx,inputShape=[1,5,7],optimizer=opts[2])
    discard fit(m,d.x,d.mse,epochs=1,batchSize=5,learningRate=0.002'f32)
    let before = stateOf(m)
    let used = deviceBytes(ctx)
    let path = dir / "corruption"
    saveTrainingCheckpoint(m,path)
    let original = readFile(path / "state.json")
    for mutation in 0..8:
      let root = parseJson(original)
      let node = root["cnn"]["layers"][0]
      case mutation
      of 0: node["pool"]["kind"] = %"median"
      of 1: node["pool"]["kind"] = %0
      of 2: node["pool"]["kernel"].elems[0] = %0
      of 3: node["pool"]["stride"].elems[1] = %0
      of 4: node["pool"]["kernel"] = %*[2,2,2]
      of 5: node.delete("pool")
      of 6: node["pool"] = newJNull()
      of 7: root["schema"] = %OpenClCnnCheckpointSchema
      else: node["pool"]["kernel"].elems[0] = %100
      writeFile(path / "state.json",$root)
      refresh(path)
      rejected: restoreTrainingCheckpoint(m,path)
      doAssert deviceBytes(ctx) == used
      same(before,stateOf(m))
    # Same parameter sizes/Flatten width, different max-vs-mean semantics.
    let changed = parseJson(original)
    changed["cnn"]["layers"][0]["pool"]["kind"] = %"avg"
    writeFile(path / "state.json",$changed); refresh(path)
    rejected: restoreTrainingCheckpoint(m,path)
    same(before,stateOf(m))
    let accepted = loadOpenClTrainingCheckpoint(ctx,path)
    doAssert toCpuModel(accepted).layers[2] of AvgPoolLayer
    close(accepted)
    writeFile(path / "state.json",original); refresh(path)
    restoreTrainingCheckpoint(m,path)
    same(before,stateOf(m)); close(m)
    inc cases

  block modelRejectionsAndBudget:
    type DerivedPool = ref object of MaxPoolLayer
    let sourceModel = source(0)
    sourceModel.layers[2] = DerivedPool(kH:2,kW:2,sH:1,sW:2)
    rejected: discard toOpenCl(sourceModel,ctx,inputShape=[1,5,7])
    let invalid = source(1)
    AvgPoolLayer(invalid.layers[2]).sW = 0
    rejected: discard toOpenCl(invalid,ctx,inputShape=[1,5,7])
    let stateful = source(0)
    stateful.layers[2].params = @[ones([1])]
    stateful.layers[2].grads = @[zeros([1])]
    rejected: discard toOpenCl(stateful,ctx,inputShape=[1,5,7])
    doAssert deviceBytes(ctx) == 0
    let small = newOpenClContext(deviceKind=kind,memoryLimit=450)
    let m = toOpenCl(source(0),small,inputShape=[1,5,7])
    let before = stateOf(m)
    let used = deviceBytes(small)
    rejected: discard fit(m,d.x,d.mse,epochs=1,batchSize=2)
    same(before,stateOf(m)); doAssert deviceBytes(small) == used
    close(m); close(small)
    inc cases

  block latePoolOverflowRollback:
    let c = conv2d(1,1,1,1)
    c.W.fill(1); c.b.fill(0)
    let l = dense(9,2)
    for i in 0..<9:
      l.W[i,0] = 5e37'f32
      l.W[i,1] = -5e37'f32
    l.b.fill(0)
    let cpu = sequential(c,activationLayer("relu"),maxPool2d(3,3,1,1),flatten(),l)
    let a = toOpenCl(cpu,ctx,inputShape=[1,5,5],lossKind=oclSparseCrossEntropy)
    let b = toOpenCl(cpu,ctx,inputShape=[1,5,5],lossKind=oclSparseCrossEntropy)
    let host = zeros([1,1,5,5])
    host.basePtr[12] = 2e-38'f32
    let x = toDevice(ctx,host)
    let bad = toDevice(ctx,ones([1,1]))
    let good = toDevice(ctx,zeros([1,1]))
    let before = stateOf(a)
    let used = deviceBytes(ctx)
    # Dense VJP/candidates are finite; nine overlapping max windows then
    # overflow the gradient of the central Conv/ReLU output.
    rejected: discard trainStep(a,x,bad)
    same(before,stateOf(a)); doAssert deviceBytes(ctx) == used
    doAssert trainStep(a,x,good) == trainStep(b,x,good)
    same(stateOf(a),stateOf(b))
    close(good); close(bad); close(x); close(b); close(a)
    inc cases

  doAssert deviceBytes(ctx) == 0
  let report = %*{"schema":"nimml-opencl-pooling/v1","success":true,
    "scenario_groups":cases,"commit":getEnv("GITHUB_SHA","local"),"nim_version":NimVersion,
    "device":info.name,"platform":info.platform,"is_gpu":info.isGpu,
    "hardware_qualified":info.isGpu,"oracle":"scalar FP64 scatter and full CNN adjoint",
    "cnn_trajectories":18,"steps_per_trajectory":12,"session_trajectories":9}
  let path = getEnv("NIMML_OPENCL_POOL_REPORT")
  if path.len > 0: writeFile(path,$report)
  echo "PASS OpenCL pooling: ",cases," scenario groups; is_gpu=",info.isGpu
finally:
  close(ctx)
  removeDir(dir)
shutdownPool()
