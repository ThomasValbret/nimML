## Shared resident engine: Conv/ReLU/(Pool) prefix, Flatten and Dense tail.
## All trainable parameters use the SAME candidate/commit transaction.
type
  OpenClAdamState = object
    mw,vw,mb,vb: seq[OpenClTensor]
  OpenClOptimizerSnapshot* = object
    config*: OpenClOptimizerConfig
    steps*: int
    firstWeights*,secondWeights*,firstBiases*,secondBiases*: seq[Tensor]
  OpenClMlp* = ref object
    owner: OpenClContext
    weightsDev,biasesDev: seq[OpenClTensor]
    optimizer: OpenClOptimizerConfig
    adamState: OpenClAdamState
    stepsDone: int
    cnn: OpenClCnnSpec
    closed: bool

proc close(state: OpenClAdamState) =
  for value in state.mw: close(value)
  for value in state.vw: close(value)
  for value in state.mb: close(value)
  for value in state.vb: close(value)

proc close*(model: OpenClMlp) =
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
    raise newException(OpenClError,"OpenCL network is nil or closed")
  requireContext(model.owner)

proc newOpenClMlp*(ctx: OpenClContext; weights,biases: openArray[Tensor];
                   optimizer=openClSgd(); cnn=OpenClCnnSpec()): OpenClMlp =
  requireContext(ctx)
  validateOptimizer(optimizer)
  validateNetworkParameters(weights,biases,cnn)
  result=OpenClMlp(owner:ctx,optimizer:optimizer,cnn:copyCnnSpec(cnn))
  try:
    for i in 0..<weights.len:
      result.weightsDev.add(toDevice(ctx,weights[i]))
      result.biasesDev.add(toDevice(ctx,biases[i]))
      requireFiniteGroup([result.weightsDev[^1],result.biasesDev[^1]])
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
  requireModel(model)
  result.config=model.optimizer
  result.steps=model.stepsDone
  for value in model.adamState.mw: result.firstWeights.add(toCpu(value))
  for value in model.adamState.vw: result.secondWeights.add(toCpu(value))
  for value in model.adamState.mb: result.firstBiases.add(toCpu(value))
  for value in model.adamState.vb: result.secondBiases.add(toCpu(value))

proc parametersToCpu*(model: OpenClMlp): tuple[weights,biases: seq[Tensor]] =
  requireModel(model)
  for value in model.weightsDev: result.weights.add(toCpu(value))
  for value in model.biasesDev: result.biases.add(toCpu(value))

proc requireInput(model: OpenClMlp; x: OpenClTensor) =
  requireModel(model)
  requireTensor(x)
  let sample = if model.cnn.layers.len == 0: @[model.weightsDev[0].dims[0]]
               else: @(model.cnn.inputShape)
  if x.owner != model.owner or x.dims.len != sample.len+1 or x.dims[1..^1] != sample:
    raise newException(OpenClError,"Invalid OpenCL network input/context")

proc layerForward(model: OpenClMlp; i: int; x: OpenClTensor): OpenClTensor =
  if i < model.cnn.layers.len:
    conv2d(x,model.weightsDev[i],model.biasesDev[i],model.cnn.layers[i].config,useRelu=true)
  else:
    dense(x,model.weightsDev[i],model.biasesDev[i],useRelu=i<model.weightsDev.high)

proc predict*(model: OpenClMlp; x: OpenClTensor): OpenClTensor =
  requireInput(model,x)
  var intermediates: seq[OpenClTensor]
  var current=x
  try:
    for i in 0..<model.weightsDev.len:
      if i > 0 and i == model.cnn.layers.len:
        current=reshapeCopy(current,[x.dims[0],model.weightsDev[i].dims[0]])
        intermediates.add(current)
      current=layerForward(model,i,current)
      intermediates.add(current)
      if i < model.cnn.layers.len and model.cnn.layers[i].pooling:
        current=pool2d(current,model.cnn.layers[i].pool)
        intermediates.add(current)
    result=current
  finally:
    for value in intermediates:
      if value != result: close(value)

proc oldMoment(values: seq[OpenClTensor]; i: int): OpenClTensor =
  if values.len == 0: nil else: values[i]

proc trainStep*(model: OpenClMlp; x,target: OpenClTensor;
                learningRate=0.01'f32; lossKind=oclMse): float32 =
  ## Every Conv and Dense candidate commits together. Pooling has no parameters.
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
  requireFiniteGroup([x,target])
  var inputs,outputs,temporaries: seq[OpenClTensor]
  var spatial = newSeq[OpenClTensor](model.cnn.layers.len)
  var nextWeights = newSeq[OpenClTensor](model.weightsDev.len)
  var nextBiases = newSeq[OpenClTensor](model.biasesDev.len)
  var nextAdam: OpenClAdamState
  if model.optimizer.kind != oclSgd:
    nextAdam=OpenClAdamState(mw:newSeq[OpenClTensor](model.weightsDev.len),
      vw:newSeq[OpenClTensor](model.weightsDev.len),
      mb:newSeq[OpenClTensor](model.weightsDev.len),vb:newSeq[OpenClTensor](model.weightsDev.len))
  var committed=false
  try:
    var current=x
    for i in 0..<model.weightsDev.len:
      if i > 0 and i == model.cnn.layers.len:
        current=reshapeCopy(current,[x.dims[0],model.weightsDev[i].dims[0]])
        temporaries.add(current)
      inputs.add(current)
      current=layerForward(model,i,current)
      outputs.add(current) # post-ReLU, BEFORE the optional pooling
      temporaries.add(current)
      requireFinite(current)
      if i < model.cnn.layers.len:
        if model.cnn.layers[i].pooling:
          # Current convolution/ReLU output was checked immediately above.
          current=poolOperation(current,nil,model.cnn.layers[i].pool,
                                false,inputsValidated=true)
          temporaries.add(current)
        spatial[i]=current
    let loss = if lossKind == oclMse: mseLoss(current,target)
               else: sparseCrossEntropyLoss(current,target)
    temporaries.add(loss)
    result=readScalar(loss)
    if classify(result) in {fcNan,fcInf,fcNegInf}:
      raise newException(OpenClNumericalError,"Nonfinite OpenCL loss")
    var upstream = if lossKind == oclMse: mseGradient(current,target)
                   else: sparseCrossEntropyGradient(current,target)
    temporaries.add(upstream)
    for i in countdown(model.weightsDev.high,0):
      var grad: OpenClDenseGrads
      if i < model.cnn.layers.len:
        if i == model.cnn.layers.high:
          upstream=reshapeCopy(upstream,spatial[i].dims)
          temporaries.add(upstream)
        if model.cnn.layers[i].pooling:
          # outputs[i] was checked during forward and is still owned/unchanged.
          # The preceding layer gradient was checked as a group; an optional
          # reshape is an exact copy. Pool output is still checked below.
          upstream=poolOperation(outputs[i],upstream,model.cnn.layers[i].pool,
                                 true,inputsValidated=true)
          temporaries.add(upstream)
        let cg=conv2dBackward(inputs[i],model.weightsDev[i],upstream,
                             model.cnn.layers[i].config,activation=outputs[i])
        grad=OpenClDenseGrads(input:cg.input,weight:cg.weight,bias:cg.bias)
      else:
        let activation = if i<model.weightsDev.high: outputs[i] else: nil
        grad=denseBackward(inputs[i],model.weightsDev[i],upstream,activation)
      temporaries.add(grad.input)
      temporaries.add(grad.weight)
      temporaries.add(grad.bias)
      requireFiniteGroup([grad.input,grad.weight,grad.bias])
      if model.optimizer.kind == oclSgd:
        nextWeights[i]=sgdCandidate(model.weightsDev[i],grad.weight,learningRate)
        nextBiases[i]=sgdCandidate(model.biasesDev[i],grad.bias,learningRate)
        requireFiniteGroup([nextWeights[i],nextBiases[i]])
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
    for value in temporaries: close(value)
    if not committed:
      for value in nextWeights: close(value)
      for value in nextBiases: close(value)
      close(nextAdam)
