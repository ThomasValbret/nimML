## Actual OpenCL execution. Independent scalar FP64 CE and two-layer SGD.
import std/[os,tempfiles,json,sha1,math]
import nimml
import nimml/gpu

template rejected(body: untyped) =
  block:
    var failed = false
    try: body
    except CatchableError: failed = true
    doAssert failed

proc closeEnough(a,b: float64; atol=3e-6; rtol=3e-5) =
  doAssert classify(a) notin {fcNan,fcInf,fcNegInf}
  doAssert abs(a-b) <= atol+rtol*abs(b), $a & " != " & $b

proc exact(a,b: Tensor) =
  doAssert a.shape == b.shape
  let ac=a.contiguous
  let bc=b.contiguous
  for i in 0..<a.numel:
    doAssert cast[uint32](ac.basePtr[i]) == cast[uint32](bc.basePtr[i])

proc same(a,b: OpenClTrainingSnapshot) =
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
proc stateOf(s: OpenClTrainingSession): OpenClTrainingSnapshot =
  let p=parametersToCpu(s)
  OpenClTrainingSnapshot(weights:p.weights,biases:p.biases,optimizer:optimizerStateToCpu(s))

proc reference(z: seq[float64]; labels: seq[int]; rows,cols: int):
    tuple[loss,accuracy:float64,prob,grad:seq[float64]] =
  result.prob=newSeq[float64](rows*cols)
  result.grad=newSeq[float64](rows*cols)
  for r in 0..<rows:
    var maximum=z[r*cols]
    var best=0
    for c in 1..<cols:
      if z[r*cols+c] > maximum:
        maximum=z[r*cols+c]
        best=c
    var denominator=0.0
    for c in 0..<cols: denominator+=exp(z[r*cols+c]-maximum)
    result.loss+=(maximum-z[r*cols+labels[r]]+ln(denominator))/float64(rows)
    if best == labels[r]: result.accuracy+=1.0/float64(rows)
    for c in 0..<cols:
      let p=exp(z[r*cols+c]-maximum)/denominator
      result.prob[r*cols+c]=p
      result.grad[r*cols+c]=(p-(if c == labels[r]: 1.0 else: 0.0))/float64(rows)

proc source(): Model =
  result=sequential(dense(2,4),activationLayer("relu"),dense(4,3))
  for p in result.params:
    for i in 0..<p.numel: p.basePtr[i]=float32(i mod 7+1)*0.035'f32

proc samples(): tuple[x,y:Tensor] =
  result.x=empty([5,2])
  result.y=empty([5,1])
  for i in 0..<10: result.x.basePtr[i]=float32(i+1)*0.09'f32
  for i in 0..<5: result.y[i,0]=float32(i mod 3)

type RefMlp = array[4,seq[float64]]
proc referenceStep(p: var RefMlp; x: Tensor; labels: seq[int]; rate: float64): float64 =
  let rows=x.shape[0]
  var hidden=newSeq[float64](rows*4)
  var logits=newSeq[float64](rows*3)
  for r in 0..<rows:
    for h in 0..<4:
      var value=p[1][h]
      for j in 0..<2: value+=float64(x[r,j])*p[0][j*4+h]
      hidden[r*4+h]=max(0.0,value)
    for c in 0..<3:
      var value=p[3][c]
      for h in 0..<4: value+=hidden[r*4+h]*p[2][h*3+c]
      logits[r*3+c]=value
  let objective=reference(logits,labels,rows,3)
  result=objective.loss
  var grads: RefMlp
  for i in 0..<4: grads[i]=newSeq[float64](p[i].len)
  for r in 0..<rows:
    for c in 0..<3:
      let g=objective.grad[r*3+c]
      grads[3][c]+=g
      for h in 0..<4: grads[2][h*3+c]+=hidden[r*4+h]*g
    for h in 0..<4:
      var g=0.0
      for c in 0..<3: g+=objective.grad[r*3+c]*p[2][h*3+c]
      if hidden[r*4+h] <= 0: g=0
      grads[1][h]+=g
      for j in 0..<2: grads[0][j*4+h]+=float64(x[r,j])*g
  for i in 0..<4:
    for j in 0..<p[i].len: p[i][j]-=rate*grads[i][j]

proc refresh(path:string) =
  let schema=parseJson(readFile(path / "state.json"))["schema"]
  writeFile(path / "manifest.json",$(%*{"schema":schema,
    "state_sha1": $secureHashFile(path / "state.json"),
    "tensors_sha1": $secureHashFile(path / "tensors.safetensors")}))

let selection=getEnv("NIMML_OPENCL_TEST_DEVICE","gpu")
doAssert selection in ["cpu","gpu"]
let kind=if selection == "cpu": oclCpuTest else: oclGpu
let ctx=newOpenClContext(deviceKind=kind,memoryLimit=16*1024*1024)
let info=ctx.deviceInfo
doAssert info.isGpu == (kind == oclGpu)
let directory=createTempDir("nimml-opencl-classification-","")
var cases=0
try:
  block primitives:
    for (rows,cols) in [(1,2),(3,5),(2,257),(257,3)]:
      let z=empty([rows,cols])
      let y=empty([rows,1])
      var logits=newSeq[float64](rows*cols)
      var labels=newSeq[int](rows)
      for i in 0..<z.numel:
        z.basePtr[i]=float32((i*7 mod 29)-14)*0.125'f32
        logits[i]=float64(z.basePtr[i])
      for r in 0..<rows:
        labels[r]=r mod cols
        y[r,0]=float32(labels[r])
      let expected=reference(logits,labels,rows,cols)
      let dz=toDevice(ctx,z)
      let dy=toDevice(ctx,y)
      let dp=softmax(dz)
      let dg=sparseCrossEntropyGradient(dz,dy)
      let dl=sparseCrossEntropyLoss(dz,dy)
      let da=sparseAccuracy(dz,dy)
      let actual=toCpu(dp)
      let grad=toCpu(dg)
      closeEnough(float64(toCpu(dl)[0]),expected.loss)
      closeEnough(float64(toCpu(da)[0]),expected.accuracy)
      for i in 0..<actual.numel:
        closeEnough(float64(actual.basePtr[i]),expected.prob[i])
        closeEnough(float64(grad.basePtr[i]),expected.grad[i])
      for r in 0..<rows:
        var total,zero=0.0
        for c in 0..<cols:
          total+=float64(actual[r,c])
          zero+=float64(grad[r,c])
        closeEnough(total,1)
        closeEnough(zero,0)
      # Max subtraction must preserve exact power-of-two shifts.
      for i in 0..<z.numel: z.basePtr[i]+=4096'f32
      let shifted=toDevice(ctx,z)
      let shiftedP=softmax(shifted)
      exact(actual,toCpu(shiftedP))
      for value in [shiftedP,shifted,da,dl,dg,dp,dy,dz]: close(value)
      inc cases
    let emptyInput=toDevice(ctx,zeros([0,3]))
    let emptyOutput=softmax(emptyInput)
    doAssert emptyOutput.shape == @[0,3]
    close(emptyOutput)
    close(emptyInput)
  doAssert ctx.deviceBytes == 0

  block extremesAndDerivatives:
    let z=empty([2,3])
    for i,v in [10000'f32,9999,9998,-10000,-9999,-9998]: z.basePtr[i]=v
    let labels=empty([2,1])
    labels[0,0]=2
    labels[1,0]=0
    let dz=toDevice(ctx,z)
    let dy=toDevice(ctx,labels)
    let dl=sparseCrossEntropyLoss(dz,dy)
    let dg=sparseCrossEntropyGradient(dz,dy)
    var host=newSeq[float64](6)
    for i in 0..<6: host[i]=float64(z.basePtr[i])
    let refValue=reference(host,@[2,0],2,3)
    closeEnough(float64(toCpu(dl)[0]),refValue.loss)
    let gradient=toCpu(dg)
    for i in 0..<6:
      let old=host[i]
      host[i]=old+1e-3
      let hi=reference(host,@[2,0],2,3).loss
      host[i]=old-1e-3
      let lo=reference(host,@[2,0],2,3).loss
      host[i]=old
      closeEnough(float64(gradient.basePtr[i]),(hi-lo)/2e-3)
    for value in [dl,dg,dy,dz]: close(value)
    # Large common offset must not erase log(C) through cancellation.
    let huge=toDevice(ctx,full([1,3],1e30'f32))
    let target=toDevice(ctx,zeros([1,1]))
    let hugeLoss=sparseCrossEntropyLoss(huge,target)
    closeEnough(float64(toCpu(hugeLoss)[0]),ln(3.0))
    for value in [hugeLoss,target,huge]: close(value)
    inc cases

  block invalidInputsAndBudget:
    let z=toDevice(ctx,ones([2,3]))
    for bad in [-1'f32,3,0.5'f32,NaN.float32,Inf.float32,16_777_216'f32]:
      let y=toDevice(ctx,full([2,1],bad))
      let used=ctx.deviceBytes
      rejected: discard sparseCrossEntropyLoss(z,y)
      rejected: discard sparseCrossEntropyGradient(z,y)
      rejected: discard sparseAccuracy(z,y)
      doAssert ctx.deviceBytes == used
      close(y)
    let wrong=toDevice(ctx,ones([2,3]))
    rejected: discard sparseCrossEntropyLoss(z,wrong)
    close(wrong)
    close(z)
    for bad in [NaN.float32,Inf.float32,-Inf.float32]:
      let invalid=toDevice(ctx,full([2,3],bad))
      let used=ctx.deviceBytes
      rejected: discard softmax(invalid)
      doAssert ctx.deviceBytes == used
      close(invalid)
    let other=newOpenClContext(deviceKind=kind,memoryLimit=24)
    let resident=toDevice(other,ones([2,3]))
    rejected: discard softmax(resident)
    doAssert other.deviceBytes == 24
    let foreign=toDevice(ctx,zeros([2,1]))
    rejected: discard sparseCrossEntropyLoss(resident,foreign)
    close(foreign)
    close(resident)
    close(other)
    inc cases

  block independentTraining:
    let cpu=source()
    var referenceParams: RefMlp
    for i,p in cpu.params:
      for j in 0..<p.numel: referenceParams[i].add(float64(p.basePtr[j]))
    let model=toOpenCl(cpu,ctx,lossKind=oclSparseCrossEntropy)
    let (x,y)=samples()
    let dx=toDevice(ctx,x)
    let dy=toDevice(ctx,y)
    for step in 0..<12:
      let rate=if step < 6: 0.05'f32 else: 0.013'f32
      let expected=referenceStep(referenceParams,x,@[0,1,2,0,1],float64(rate))
      closeEnough(float64(trainStep(model,dx,dy,rate)),expected)
      let actual=toCpuModel(model)
      for i,p in actual.params:
        for j in 0..<p.numel: closeEnough(float64(p.basePtr[j]),referenceParams[i][j])
      doAssert trainingSteps(model) == step+1
    close(dy)
    close(dx)
    close(model)
    inc cases

  block highLevelAndResume:
    let (x,y)=samples()
    for opt in [openClSgd(),openClAdam(),openClAdamW()]:
      let model=toOpenCl(source(),ctx,optimizer=opt,lossKind=oclSparseCrossEntropy)
      let dx=toDevice(ctx,x)
      let dy=toDevice(ctx,y)
      for i in 0..<3: discard trainStep(model,dx,dy,0.02'f32)
      let before=stateOf(model)
      let invalid=toDevice(ctx,full([5,1],0.5'f32))
      let used=ctx.deviceBytes
      rejected: discard trainStep(model,dx,invalid)
      same(stateOf(model),before)
      doAssert ctx.deviceBytes == used
      close(invalid)
      let path=directory / $opt.kind
      saveTrainingCheckpoint(model,path)
      doAssert parseJson(readFile(path / "state.json"))["schema"].getStr() == OpenClClassificationCheckpointSchema
      let resumed=loadOpenClTrainingCheckpoint(ctx,path)
      doAssert lossKind(resumed) == oclSparseCrossEntropy
      for i in 0..<4:
        doAssert trainStep(model,dx,dy,0.02'f32) == trainStep(resumed,dx,dy,0.02'f32)
        same(stateOf(model),stateOf(resumed))
      let full=evaluate(model,x,y,batchSize=5)
      let partial=evaluate(model,x,y,batchSize=2)
      closeEnough(float64(full.loss),float64(partial.loss))
      closeEnough(float64(full.metrics[0][1]),float64(partial.metrics[0][1]))
      doAssert partial.metrics[0][0] == "accuracy"
      let s=newOpenClTrainingSession(model,x,y,batchSize=2,seed=12)
      for i in 0..<2: discard trainNextBatch(s)
      saveTrainingSessionCheckpoint(s,path & "-session")
      let resumedSession=loadOpenClTrainingSession(ctx,path & "-session",x,y)
      doAssert lossKind(resumedSession) == oclSparseCrossEntropy
      for i in 0..<5:
        doAssert trainNextBatch(s).loss == trainNextBatch(resumedSession).loss
        same(stateOf(s),stateOf(resumedSession))
        doAssert sessionStateToJson(s) == sessionStateToJson(resumedSession)
      exact(predictProbabilities(s,x),predictProbabilities(resumedSession,x))
      close(resumedSession)
      close(s)
      close(resumed)
      close(model)
      close(dx)
      close(dy)
      inc cases

  block lossSchemaAndPreflight:
    let (x,y)=samples()
    let model=toOpenCl(source(),ctx,lossKind=oclSparseCrossEntropy)
    let path=directory / "loss-schema"
    saveTrainingCheckpoint(model,path)
    let before=stateOf(model)
    let mse=toOpenCl(source(),ctx)
    let old=directory / "legacy-mse"
    saveTrainingCheckpoint(mse,old)
    doAssert parseJson(readFile(old / "state.json"))["schema"].getStr() == OpenClCheckpointSchema
    let legacy=loadOpenClTrainingCheckpoint(ctx,old)
    doAssert lossKind(legacy) == oclMse
    close(legacy)
    rejected: restoreTrainingCheckpoint(model,old)
    rejected: restoreTrainingCheckpoint(mse,path)
    same(stateOf(model),before)
    close(mse)
    for mode in 0..2:
      let bad=directory / ("bad-loss-" & $mode)
      copyDir(path,bad)
      let root=parseJson(readFile(bad / "state.json"))
      case mode
      of 0: root["loss"] = %"unknown"
      of 1: root.delete("loss")
      else: root["schema"] = %OpenClCheckpointSchema
      writeFile(bad / "state.json",$root)
      refresh(bad)
      rejected: restoreTrainingCheckpoint(model,bad)
      same(stateOf(model),before)
    y[4,0]=0.5'f32
    rejected: discard fit(model,x,y,epochs=1,batchSize=2)
    doAssert trainingSteps(model) == 0
    same(stateOf(model),before)
    close(model)
    inc cases
  doAssert ctx.deviceBytes == 0
finally:
  close(ctx)
  removeDir(directory)
  shutdownPool()

let report = %*{"schema":"nimml-opencl-classification-qualification/v1","cases":cases,
  "passed":true,"device":info.name,"platform":info.platform,"version":info.version,
  "is_gpu":info.isGpu,"hardware_qualified":info.isGpu,"selection":selection,
  "nim_version":NimVersion,"commit":getEnv("GITHUB_SHA"),
  "scope":"stable sparse CE, FP64 gradients/SGD, optimizer and session resume; not a benchmark"}
let output=getEnv("NIMML_OPENCL_CLASSIFICATION_REPORT")
if output.len > 0: writeFile(output,$report & "\n")
echo "PASS OpenCL classification: ",cases," scenarios, isGpu=",info.isGpu
