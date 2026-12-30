## Optional Model <-> OpenCL adapter. Strict built-in Dense/ReLU/linear subset.
## Independent snapshots: no host parameter/optimizer alias or implicit fallback.
import std/[math, monotimes, times]
import ../core/[tensor, autograd]
import ../nn/[model, layer, parameter]
import ../nn/layers/[linear, activation]
import ../data/[dataset, dataloader, rng]
from ../train/fit import History, EvalResult
import ../io/checkpoint
import ./opencl
export History, EvalResult

type OpenClModel* = ref object
  engine: OpenClMlp
  owner: OpenClContext
  widths: seq[int]
  modelName: string
  layerNames: seq[string]
  objective: OpenClLossKind

proc require(ok: bool; message: string) =
  if not ok: raise newException(OpenClError,"OpenCL Model: " & message)

proc live(m: OpenClModel) =
  require(m != nil and m.engine != nil,"model is nil or closed")
  require(not m.owner.isClosed,"context is closed")

proc exactType(a,b: Layer): bool =
  ## Nim C/C++ RootObj RTTI is the leading pointer. The OpenCL backend is
  ## native-only. Reject derived classes: their overridden forward/backward
  ## must never be silently replaced by the built-in Dense/ReLU equations.
  a != nil and cast[ptr pointer](a)[] == cast[ptr pointer](b)[]

proc hostFinite(t: Tensor) =
  let c = t.contiguous
  for i in 0..<c.numel:
    if classify(c.basePtr[i]) in {fcNan,fcInf,fcNegInf}:
      raise newException(OpenClNumericalError,"Nonfinite OpenCL Model host input")

proc hostTargets(y: Tensor; rows,columns: int; objective: OpenClLossKind) =
  checkTensor(y)
  require(not y.requiresGrad,"detach host targets explicitly before transfer")
  let width = if objective == oclMse: columns else: 1
  require(y.shape == @[rows,width],"invalid target dimensions")
  hostFinite(y)
  if objective == oclSparseCrossEntropy:
    require(columns in 2..16_777_216,"invalid classification output width")
    let c = y.contiguous
    for i in 0..<c.numel:
      let value = c.basePtr[i]
      require(value >= 0 and value < float32(columns) and value == floor(value),
              "classification targets must be exact integer class IDs in [0,C)")

proc close*(m: OpenClModel) =
  ## Closing the model never closes its context or the source CPU model.
  if m == nil: return
  close(m.engine)
  m.engine = nil
  m.owner = nil

proc toOpenCl*(source: Model; ctx: OpenClContext;
               discardTrainingState=false; optimizer=openClSgd();
               lossKind=oclMse): OpenClModel =
  ## Snapshot structure and parameters, not CPU optimizer/gradients/caches.
  ## Loss is explicit; a configured CPU source does NOT transfer its setup.
  require(not ctx.isClosed,"context is nil or closed")
  require(source != nil,"source model is nil")
  require(source.graph == nil,"functional graphs are not supported")
  require(source.layers.len > 0 and source.layers.len mod 2 == 1,
          "expected Dense (ReLU Dense)* with a linear output")
  for l in source.layers: require(l != nil,"nil source layer")
  require(discardTrainingState or (source.setup == nil and
          not source.hasAutogradBound and not source.activationCheckpointingEnabled),
          "CPU training state is not transferable; use discardTrainingState=true for a weights-only snapshot")
  let denseType = DenseLayer()
  let activationType = ActivationLayer()
  var weights,biases: seq[Tensor]
  var widths: seq[int]
  var names: seq[string]
  for i,l in source.layers:
    names.add(l.name)
    if i mod 2 == 0:
      require(exactType(l,denseType),"layer " & $i & " must be a built-in Dense")
      let d = DenseLayer(l)
      require(d.densePrecision == dpFloat32,"mixed-precision Dense is not supported")
      require(d.pW != nil and d.pB != nil and d.parameters.len == 2 and
              d.params.len == 2 and d.grads.len == 2,"invalid Dense slots")
      require(d.W == d.pW.value and d.b == d.pB.value and
              d.parameters[0] == d.pW and d.parameters[1] == d.pB and
              d.params[0] == d.W and d.params[1] == d.b,
              "inconsistent Dense parameter aliases")
      require(d.pW.trainable and d.pB.trainable,"frozen parameters are not supported")
      checkTensor(d.W)
      checkTensor(d.b)
      require(d.W.shape.len == 2 and d.W.shape[0] > 0 and d.W.shape[1] > 0 and
              d.b.shape == @[d.W.shape[1]],"invalid Dense geometry")
      if widths.len == 0: widths.add(d.W.shape[0])
      require(widths[^1] == d.W.shape[0],"Dense layers do not compose")
      widths.add(d.W.shape[1])
      hostFinite(d.W)
      hostFinite(d.b)
      weights.add(d.W.detach)
      biases.add(d.b.detach)
    else:
      require(exactType(l,activationType),"layer " & $i & " must be a built-in ReLU")
      require(ActivationLayer(l).canonicalActivationName == "relu" and
              l.params.len == 0 and l.grads.len == 0 and l.parameters.len == 0,
              "only parameter-free ReLU is supported between Dense layers")
  let slots = source.trainingSlots
  require(slots.values.len == 2*weights.len,"unexpected parameter count")
  for i,owner in slots.ownerIndices:
    require(i == owner and slots.values[i] != nil,"shared or frozen parameter slot")
  require(lossKind == oclMse or widths[^1] in 2..16_777_216,
          "classification requires 2..2^24 output classes")
  result = OpenClModel(owner:ctx,widths:widths,modelName:source.name,
                       layerNames:names,objective:lossKind)
  result.engine = newOpenClMlp(ctx,weights,biases,optimizer=optimizer)

proc trainingSteps*(m: OpenClModel): int =
  live(m)
  trainingSteps(m.engine)

proc lossKind*(m: OpenClModel): OpenClLossKind =
  live(m)
  m.objective

proc optimizerConfig*(m: OpenClModel): OpenClOptimizerConfig =
  live(m)
  optimizerConfig(m.engine)

proc optimizerStateToCpu*(m: OpenClModel): OpenClOptimizerSnapshot =
  live(m)
  optimizerStateToCpu(m.engine)

proc parametersToCpu*(m: OpenClModel): tuple[weights,biases: seq[Tensor]] =
  live(m)
  parametersToCpu(m.engine)

proc toCpuModel*(m: OpenClModel): Model =
  ## Fresh ordinary unconfigured FP32 Model in eval mode, with zero grads.
  ## Output stays linear (logits for classifiers); no loss or RNG setup copied.
  live(m)
  let params = parametersToCpu(m.engine)
  result = sequential(m.modelName)
  for i,w in params.weights:
    let bias = params.biases[i]
    let l = DenseLayer(name:m.layerNames[2*i],training:false,
                       W:w,b:bias,pW:newParameter(w),pB:newParameter(bias))
    installParameterSlots(l,[l.pW,l.pB])
    result.add(l)
    if i < params.weights.high:
      let activation = activationLayer("relu",m.layerNames[2*i+1])
      activation.training = false
      result.add(activation)
  assignModelStableKeys(result)

proc saveModel*(m: OpenClModel; path: string) =
  ## Standard inference checkpoint, NOT loss/optimizer/session configuration.
  let snapshot = toCpuModel(m)
  checkpoint.saveModel(snapshot,path)

proc loadOpenClModel*(ctx: OpenClContext; path: string;
                      optimizer=openClSgd(); lossKind=oclMse): OpenClModel =
  ## Weights only: loss explicit, selected optimizer starts fresh at step zero.
  let source = checkpoint.loadModel(path)
  toOpenCl(source,ctx,optimizer=optimizer,lossKind=lossKind)

proc input(m: OpenClModel; x: Tensor; allowEmpty: bool) =
  live(m)
  checkTensor(x)
  require(not x.requiresGrad,"detach host inputs explicitly before transfer")
  require(x.shape.len == 2 and x.shape[1] == m.widths[0] and
          (allowEmpty or x.shape[0] > 0),"invalid input/sample dimensions")
  hostFinite(x)

proc pair(m: OpenClModel; x,y: Tensor; batchSize: int) =
  require(batchSize > 0,"batchSize must be positive")
  input(m,x,false)
  hostTargets(y,x.shape[0],m.widths[^1],m.objective)

proc predict*(m: OpenClModel; x: OpenClTensor): OpenClTensor =
  ## Always raw linear outputs, including logits for classification.
  live(m)
  predict(m.engine,x)

proc predict*(m: OpenClModel; x: Tensor): Tensor =
  input(m,x,true)
  let dx = toDevice(m.owner,x)
  var dy: OpenClTensor
  try:
    dy = predict(m.engine,dx)
    result = toCpu(dy)
  finally:
    close(dy)
    close(dx)

proc predictProbabilities*(m: OpenClModel; x: OpenClTensor): OpenClTensor =
  live(m)
  require(m.objective == oclSparseCrossEntropy,"probabilities require a classifier")
  let logits = predict(m,x)
  try: result = softmax(logits)
  finally: close(logits)

proc predictProbabilities*(m: OpenClModel; x: Tensor): Tensor =
  input(m,x,true)
  require(m.objective == oclSparseCrossEntropy,"probabilities require a classifier")
  let dx = toDevice(m.owner,x)
  var probabilities: OpenClTensor
  try:
    probabilities = predictProbabilities(m,dx)
    result = toCpu(probabilities)
  finally:
    close(probabilities)
    close(dx)

proc trainStep*(m: OpenClModel; x,y: OpenClTensor;
                learningRate=0.01'f32): float32 =
  live(m)
  trainStep(m.engine,x,y,learningRate,lossKind=m.objective)

proc evaluate*(m: OpenClModel; x,y: OpenClTensor): EvalResult =
  live(m)
  let width = if m.objective == oclMse: m.widths[^1] else: 1
  require(x.shape.len == 2 and x.shape[0] > 0 and
          y.shape == @[x.shape[0],width],"invalid evaluation targets")
  var prediction,loss,accuracy: OpenClTensor
  try:
    prediction = predict(m.engine,x)
    loss = if m.objective == oclMse: mseLoss(prediction,y)
           else: sparseCrossEntropyLoss(prediction,y)
    let value = toCpu(loss).basePtr[0]
    if classify(value) in {fcNan,fcInf,fcNegInf} or value < 0:
      raise newException(OpenClNumericalError,"Nonfinite OpenCL evaluation loss")
    result.loss = value
    if m.objective == oclMse:
      result.metrics = @[("rmse",sqrt(value))]
    else:
      accuracy = sparseAccuracy(prediction,y)
      result.metrics = @[("accuracy",toCpu(accuracy).basePtr[0])]
  finally:
    close(accuracy)
    close(loss)
    close(prediction)

proc evaluate*(m: OpenClModel; x,y: Tensor; batchSize=32): EvalResult =
  pair(m,x,y,batchSize)
  var sumLoss,correct = 0.0
  var start = 0
  while start < x.shape[0]:
    let stop = start + min(batchSize,x.shape[0]-start)
    var dx,dy: OpenClTensor
    try:
      dx = toDevice(m.owner,x.slice(0,start,stop))
      dy = toDevice(m.owner,y.slice(0,start,stop))
      let score = evaluate(m,dx,dy)
      sumLoss += float64(score.loss)*float64(stop-start)
      if m.objective == oclSparseCrossEntropy:
        correct += float64(score.metrics[0][1])*float64(stop-start)
    finally:
      close(dy)
      close(dx)
    start = stop
  result.loss = float32(sumLoss/float64(x.shape[0]))
  if m.objective == oclMse:
    result.metrics = @[("rmse",float32(sqrt(sumLoss/float64(x.shape[0]))))]
  else:
    result.metrics = @[("accuracy",float32(correct/float64(x.shape[0])))]

proc checkFit(m: OpenClModel; epochs,batches: int; learningRate: float32) =
  live(m)
  require(epochs > 0 and batches > 0,"epochs and batches must be positive")
  require(classify(learningRate) notin {fcNan,fcInf,fcNegInf} and learningRate > 0,
          "learningRate must be finite and positive")
  require(epochs <= (high(int)-trainingSteps(m)) div batches,"step counter overflow")

proc fit*(m: OpenClModel; x,y: OpenClTensor; epochs: int;
          learningRate=0.01'f32): History =
  checkFit(m,epochs,1,learningRate)
  discard evaluate(m,x,y)
  for epoch in 0..<epochs:
    let started = getMonoTime()
    result.trainLoss.add(trainStep(m,x,y,learningRate))
    result.wallSec.add(float32((getMonoTime()-started).inNanoseconds)*1e-9'f32)

proc fit*(m: OpenClModel; x,y: Tensor; epochs: int; batchSize=32;
          learningRate=0.01'f32; shuffle=true; seed=42'u64;
          valX: Tensor=nil; valY: Tensor=nil): History =
  ## Existing loader and transactional step; classification labels stay [N,1].
  pair(m,x,y,batchSize)
  require((valX == nil) == (valY == nil),"supply valX and valY together")
  if valX != nil: pair(m,valX,valY,batchSize)
  let size = min(batchSize,x.shape[0])
  let batches = (x.shape[0]-1) div size+1
  checkFit(m,epochs,batches,learningRate)
  let dl = dataLoader(tensorDataset(x,y),size,shuffle=shuffle,rng=newRng(seed))
  for epoch in 0..<epochs:
    let started = getMonoTime()
    prepareEpoch(dl)
    var sumLoss = 0.0
    var seen = 0
    for k in 0..<dl.numBatches:
      let (xb,yb) = takeBatch(dl,k)
      var dx,dy: OpenClTensor
      try:
        dx = toDevice(m.owner,xb)
        dy = toDevice(m.owner,yb)
        sumLoss += float64(trainStep(m,dx,dy,learningRate))*float64(xb.shape[0])
        seen += xb.shape[0]
      finally:
        close(dy)
        close(dx)
    result.trainLoss.add(float32(sumLoss/float64(seen)))
    if valX != nil:
      let score = evaluate(m,valX,valY,batchSize)
      result.valLoss.add(score.loss)
      result.metricHistory.add(score.metrics)
    result.wallSec.add(float32((getMonoTime()-started).inNanoseconds)*1e-9'f32)

include ./model_checkpoint
include ./training_session
