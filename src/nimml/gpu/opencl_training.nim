## Included by opencl.nim: uses its private ownership/validation helpers.
## Manual Dense/ReLU backward and transactional optimizers; no CPU autograd.
import std/math

proc nativeTrain(a,b: ptr NativeBuffer; op,rows,cols: cint; rate: float32;
                 output: ptr ptr NativeBuffer; err: ptr char; cap: csize_t): cint
  {.cdecl, header: bridgeHeader, importc: "nml_cl_train", raises: [].}

type OpenClNumericalError* = object of OpenClError

proc trainOp(a,b: OpenClTensor; op: cint; dims: openArray[int];
             rows=0; cols=0; rate=0'f32): OpenClTensor =
  requirePair(a,b)
  result = outputTensor(a.owner,dims)
  var error: ErrorBuffer
  checked(nativeTrain(a.native,b.native,op,cint(rows),cint(cols),rate,
                       addr result.native,addr error[0],csize_t(error.len)),error)

proc sameShape(a,b: OpenClTensor) =
  requirePair(a,b)
  if a.dims != b.dims:
    raise newException(OpenClError,"OpenCL training shapes must match exactly")

proc transpose*(x: OpenClTensor): OpenClTensor =
  ## Owned device-side transpose, not a view and not a host transfer.
  requireTensor(x)
  if x.dims.len != 2:
    raise newException(OpenClError,"OpenCL transpose requires rank 2")
  trainOp(x,x,0,[x.dims[1],x.dims[0]],x.dims[0],x.dims[1])

proc sumRows*(x: OpenClTensor): OpenClTensor =
  requireTensor(x)
  if x.dims.len != 2:
    raise newException(OpenClError,"OpenCL sumRows requires rank 2")
  trainOp(x,x,1,[x.dims[1]],x.dims[0],x.dims[1])

proc reluBackward*(activation,upstream: OpenClTensor): OpenClTensor =
  ## Derivative zero at zero. Nonfinite inputs propagate to finite checks.
  sameShape(activation,upstream)
  trainOp(activation,upstream,2,activation.dims)

proc mseGradient*(prediction,target: OpenClTensor): OpenClTensor =
  ## Mean over ALL coefficients, not only the sample axis.
  sameShape(prediction,target)
  if prediction.count == 0:
    raise newException(OpenClError,"Mean MSE requires nonempty tensors")
  trainOp(prediction,target,3,prediction.dims)

proc partials(a,b: OpenClTensor; op: cint): OpenClTensor =
  let blocks = (a.count-1) div 256+1
  trainOp(a,b,op,[blocks,1])

proc mseLoss*(prediction,target: OpenClTensor): OpenClTensor =
  ## Device scalar [1]. Two-stage ordered FP32 reduction, no float atomics.
  sameShape(prediction,target)
  if prediction.count == 0:
    raise newException(OpenClError,"Mean MSE requires nonempty tensors")
  let chunks = partials(prediction,target,5)
  try: result = sumRows(chunks)
  finally: close(chunks)

proc readScalar(x: OpenClTensor): float32 =
  requireTensor(x)
  if x.count != 1:
    raise newException(OpenClError,"Expected a device scalar")
  var error: ErrorBuffer
  checked(nativeDownload(x.native,addr result,1,addr error[0],csize_t(error.len)),error)

proc allFinite*(x: OpenClTensor): bool =
  ## Device-side checks, with ONE FP32 flag downloaded (no tensor readback).
  requireTensor(x)
  if x.count == 0: return true
  let chunks = partials(x,x,6)
  var flag: OpenClTensor
  try:
    flag = sumRows(chunks)
    result = readScalar(flag) == 0'f32
  finally:
    close(flag)
    close(chunks)

proc requireFinite(x: OpenClTensor) =
  if not allFinite(x):
    raise newException(OpenClNumericalError,"Nonfinite OpenCL training value")

include ./opencl_classification

proc checkRate(rate: float32) =
  if classify(rate) in {fcNan,fcInf,fcNegInf} or rate <= 0:
    raise newException(OpenClError,"Learning rate must be finite and positive")

include ./opencl_optimizer

proc sgdCandidate*(value,gradient: OpenClTensor; learningRate: float32): OpenClTensor =
  ## Pure operation: value - learningRate*gradient, no in-place mutation.
  ## Caller must check finiteness before committing; trainStep does so.
  sameShape(value,gradient)
  checkRate(learningRate)
  trainOp(value,gradient,4,value.dims,rate=learningRate)

type OpenClDenseGrads* = object
  input*, weight*, bias*: OpenClTensor

proc close*(g: OpenClDenseGrads) =
  close(g.input)
  close(g.weight)
  close(g.bias)

proc denseBackward*(x,weight,upstream: OpenClTensor;
                    activation: OpenClTensor=nil): OpenClDenseGrads =
  ## Pass the forward output as activation only for Dense+ReLU.
  ## Fresh device gradients; no hidden cache, accumulation or parameter update.
  requirePair(x,weight)
  requirePair(x,upstream)
  if x.dims.len != 2 or weight.dims.len != 2 or x.dims[1] != weight.dims[0] or
      upstream.dims != @[x.dims[0],weight.dims[1]]:
    raise newException(OpenClError,"OpenCL Dense backward shape mismatch")
  if activation != nil: sameShape(activation,upstream)
  var grad=upstream
  var leftTranspose,rightTranspose: OpenClTensor
  try:
    if activation != nil: grad=reluBackward(activation,upstream)
    leftTranspose=transpose(x)
    rightTranspose=transpose(weight)
    result.weight=matmul(leftTranspose,grad)
    result.input=matmul(grad,rightTranspose)
    result.bias=sumRows(grad)
  except:
    close(result)
    raise
  finally:
    close(leftTranspose)
    close(rightTranspose)
    if activation != nil: close(grad)

type
  OpenClAdamState = object
    mw,vw,mb,vb: seq[OpenClTensor]
  OpenClOptimizerSnapshot* = object
    ## Detached diagnostics only; not a restorable training checkpoint.
    config*: OpenClOptimizerConfig
    steps*: int
    firstWeights*,secondWeights*,firstBiases*,secondBiases*: seq[Tensor]
  OpenClMlp* = ref object
    owner: OpenClContext
    weightsDev,biasesDev: seq[OpenClTensor]
    optimizer: OpenClOptimizerConfig
    adamState: OpenClAdamState
    stepsDone: int
    closed: bool

proc close(state: OpenClAdamState) =
  for value in state.mw: close(value)
  for value in state.vw: close(value)
  for value in state.mb: close(value)
  for value in state.vb: close(value)

proc close*(model: OpenClMlp) =
  ## Does not close the context or user-owned inputs.
  if model == nil or model.closed: return
  model.closed=true
  for value in model.weightsDev: close(value)
  for value in model.biasesDev: close(value)
  close(model.adamState)
  model.adamState=OpenClAdamState()
  model.weightsDev.setLen(0)
  model.biasesDev.setLen(0)
  model.owner=nil

proc requireModel(model: OpenClMlp) =
  if model == nil or model.closed:
    raise newException(OpenClError,"OpenCL MLP is nil or closed")
  requireContext(model.owner)

proc newOpenClMlp*(ctx: OpenClContext; weights,biases: openArray[Tensor];
                   optimizer=openClSgd()): OpenClMlp =
  ## Owned copies; hidden Dense layers use ReLU, final layer is linear.
  ## CPU arrays are initialization only, never consulted during training.
  requireContext(ctx)
  validateOptimizer(optimizer)
  if weights.len == 0 or weights.len != biases.len:
    raise newException(OpenClError,"Provide one weight and bias per OpenCL Dense layer")
  for i in 0..<weights.len:
    checkTensor(weights[i])
    checkTensor(biases[i])
    let ws=weights[i].shape
    if ws.len != 2 or ws[0] <= 0 or ws[1] <= 0 or biases[i].shape != @[ws[1]]:
      raise newException(OpenClError,"Invalid OpenCL MLP parameter shape")
    if i > 0 and weights[i-1].shape[1] != ws[0]:
      raise newException(OpenClError,"OpenCL MLP layers do not compose")
  result=OpenClMlp(owner:ctx,optimizer:optimizer)
  try:
    for i in 0..<weights.len:
      result.weightsDev.add(toDevice(ctx,weights[i]))
      result.biasesDev.add(toDevice(ctx,biases[i]))
      requireFinite(result.weightsDev[^1])
      requireFinite(result.biasesDev[^1])
  except:
    close(result)
    raise

proc trainingSteps*(model: OpenClMlp): int =
  requireModel(model)
  model.stepsDone

proc optimizerConfig*(model: OpenClMlp): OpenClOptimizerConfig =
  requireModel(model)
  model.optimizer

proc optimizerStateToCpu*(model: OpenClMlp): OpenClOptimizerSnapshot =
  ## Explicit detached snapshots. Moments are empty before the first success.
  requireModel(model)
  result.config=model.optimizer
  result.steps=model.stepsDone
  for value in model.adamState.mw: result.firstWeights.add(toCpu(value))
  for value in model.adamState.vw: result.secondWeights.add(toCpu(value))
  for value in model.adamState.mb: result.firstBiases.add(toCpu(value))
  for value in model.adamState.vb: result.secondBiases.add(toCpu(value))

proc parametersToCpu*(model: OpenClMlp): tuple[weights,biases: seq[Tensor]] =
  ## Explicit detached snapshots. No mutable device parameter handles escape.
  requireModel(model)
  for value in model.weightsDev: result.weights.add(toCpu(value))
  for value in model.biasesDev: result.biases.add(toCpu(value))

proc requireInput(model: OpenClMlp; x: OpenClTensor) =
  requireModel(model)
  requireTensor(x)
  if x.owner != model.owner or x.dims.len != 2 or x.dims[1] != model.weightsDev[0].dims[0]:
    raise newException(OpenClError,"Invalid OpenCL MLP input/context")

proc predict*(model: OpenClMlp; x: OpenClTensor): OpenClTensor =
  requireInput(model,x)
  var intermediates: seq[OpenClTensor]
  var current=x
  try:
    for i in 0..<model.weightsDev.len:
      current=dense(current,model.weightsDev[i],model.biasesDev[i],
                    useRelu=i<model.weightsDev.high)
      intermediates.add(current)
    result=current
  finally:
    for value in intermediates:
      if value != result: close(value)

proc oldMoment(values: seq[OpenClTensor]; i: int): OpenClTensor =
  if values.len == 0: nil else: values[i]

proc trainStep*(model: OpenClMlp; x,target: OpenClTensor;
                learningRate=0.01'f32; lossKind=oclMse): float32 =
  ## Returns PRE-update mean loss. Low-level caller selects the loss each call;
  ## OpenClModel owns/persists that choice. All parameters AND optimizer moments
  ## commit together. Only loss/finite flags cross to CPU; no tensor readbacks.
  requireInput(model,x)
  requirePair(x,target)
  let columns = model.weightsDev[^1].dims[1]
  let targets = if lossKind == oclMse: columns else: 1
  if x.dims[0] <= 0 or target.dims != @[x.dims[0],targets] or
      (lossKind == oclSparseCrossEntropy and columns notin 2..16_777_216):
    raise newException(OpenClError,"Invalid or empty OpenCL training targets")
  checkRate(learningRate)
  if model.stepsDone == high(int):
    raise newException(OpenClError,"OpenCL training step counter overflow")
  requireFinite(x)
  requireFinite(target)
  var activations = @[x]
  var temporaries: seq[OpenClTensor]
  var nextWeights = newSeq[OpenClTensor](model.weightsDev.len)
  var nextBiases = newSeq[OpenClTensor](model.biasesDev.len)
  var nextAdam: OpenClAdamState
  if model.optimizer.kind != oclSgd:
    nextAdam=OpenClAdamState(mw:newSeq[OpenClTensor](model.weightsDev.len),
      vw:newSeq[OpenClTensor](model.weightsDev.len),
      mb:newSeq[OpenClTensor](model.biasesDev.len),vb:newSeq[OpenClTensor](model.biasesDev.len))
  var committed=false
  try:
    for i in 0..<model.weightsDev.len:
      activations.add(dense(activations[^1],model.weightsDev[i],model.biasesDev[i],
                            useRelu=i<model.weightsDev.high))
      requireFinite(activations[^1])
    let loss = if lossKind == oclMse: mseLoss(activations[^1],target)
               else: sparseCrossEntropyLoss(activations[^1],target)
    temporaries.add(loss)
    result=readScalar(loss)
    if classify(result) in {fcNan,fcInf,fcNegInf}:
      raise newException(OpenClNumericalError,"Nonfinite OpenCL loss")
    var upstream = if lossKind == oclMse: mseGradient(activations[^1],target)
                   else: sparseCrossEntropyGradient(activations[^1],target)
    temporaries.add(upstream)
    for i in countdown(model.weightsDev.high,0):
      let activation = if i<model.weightsDev.high: activations[i+1] else: nil
      let grad=denseBackward(activations[i],model.weightsDev[i],upstream,activation)
      temporaries.add(grad.input)
      temporaries.add(grad.weight)
      temporaries.add(grad.bias)
      requireFinite(grad.input)
      requireFinite(grad.weight)
      requireFinite(grad.bias)
      if model.optimizer.kind == oclSgd:
        nextWeights[i]=sgdCandidate(model.weightsDev[i],grad.weight,learningRate)
        nextBiases[i]=sgdCandidate(model.biasesDev[i],grad.bias,learningRate)
        requireFinite(nextWeights[i])
        requireFinite(nextBiases[i])
      else:
        let weight=adamCandidate(model.weightsDev[i],grad.weight,
          oldMoment(model.adamState.mw,i),oldMoment(model.adamState.vw,i),
          model.optimizer,model.stepsDone+1,learningRate)
        nextWeights[i]=weight.value
        nextAdam.mw[i]=weight.moment
        nextAdam.vw[i]=weight.variance
        let bias=adamCandidate(model.biasesDev[i],grad.bias,
          oldMoment(model.adamState.mb,i),oldMoment(model.adamState.vb,i),
          model.optimizer,model.stepsDone+1,learningRate)
        nextBiases[i]=bias.value
        nextAdam.mb[i]=bias.moment
        nextAdam.vb[i]=bias.variance
      upstream=grad.input
    # No fallible GPU calls or allocations beyond this point.
    let oldWeights=model.weightsDev
    let oldBiases=model.biasesDev
    let oldAdam=model.adamState
    model.weightsDev=move(nextWeights)
    model.biasesDev=move(nextBiases)
    model.adamState=move(nextAdam)
    inc model.stepsDone
    committed=true
    for value in oldWeights: close(value)
    for value in oldBiases: close(value)
    close(oldAdam)
  finally:
    for i in 1..<activations.len: close(activations[i])
    for value in temporaries: close(value)
    if not committed:
      for value in nextWeights: close(value)
      for value in nextBiases: close(value)
      close(nextAdam)
