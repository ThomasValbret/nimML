## Included after model_checkpoint.nim. A session owns its model and data.
## Reuse the synchronous DataLoader's permutation/batch construction and the
## existing resident step; no CPU gradient or optimizer implementation here.
import ../io/hash_sha256

const
  OpenClSessionSchema* = "nimml-opencl-session/v1"
  sessionMetaLimit = 16*1024*1024
  sessionRowLimit = 1_000_000

type
  OpenClSessionState = ref object
    model: OpenClModel
    dataX,dataY: Tensor
    loader: DataLoader
    dataKey: string
    initialStep: int
    rate: float32
    seen: int
    weightedLoss: float64
  OpenClTrainingSession* = ref object
    state: OpenClSessionState
  OpenClBatchResult* = object
    loss*: float32                  ## Mean objective before this update.
    epoch*,batch*,samples*: int     ## Epoch is 1-based; batch is 0-based.
    epochFinished*: bool
    epochLoss*: float64             ## Weighted mean of committed batches so far.

proc liveSession(s: OpenClTrainingSession): OpenClSessionState =
  require(s != nil and s.state != nil,"training session is nil or closed")
  live(s.state.model)
  s.state

proc close*(s: OpenClTrainingSession) =
  if s != nil and s.state != nil:
    close(s.state.model)
    s.state = nil

proc sessionRate(rate: float32) =
  require(classify(rate) notin {fcNan,fcInf,fcNegInf} and rate > 0,
          "session learning rate must be finite and positive")

proc datasetKey(x,y: Tensor): string =
  ## Versioned, ordered SHA256 block digest of shapes and exact little-endian
  ## FP32 bits. Bounded scratch; no dependence on strides or host endianness.
  var signature = "nimml-opencl-session-data/v1\n"
  var bytes: array[16384,byte]
  for value in [x,y]:
    signature.add($value.shape & "\n")
    var start = 0
    while start < value.numel:
      let count = min(bytes.len div 4,value.numel-start)
      for i in 0..<count:
        let bits = cast[uint32](value.basePtr[start+i])
        for j in 0..<4: bytes[4*i+j] = byte((bits shr (8*j)) and 255)
      signature.add(sha256(bytes.toOpenArray(0,4*count-1)) & "\n")
      start += count
  sha256(signature)

proc ownedSessionData(x,y: Tensor; widths: seq[int]; maxDataBytes: int;
                      objective=oclMse; cnn=OpenClCnnSpec()): tuple[x,y: Tensor,key: string] =
  checkTensor(x)
  checkTensor(y)
  require(not x.requiresGrad and not y.requiresGrad,"detach session data explicitly")
  let sample = sampleShape(widths,cnn)
  require(x.shape.len == sample.len+1 and y.shape.len == 2 and
    x.shape[0] > 0 and x.shape[0] <= sessionRowLimit and x.shape[1..^1] == sample,
    "invalid session dataset shape/row limit")
  require(maxDataBytes >= 4 and x.numel <= maxDataBytes div 4 and
    y.numel <= maxDataBytes div 4-x.numel,"session host data budget")
  hostFinite(x)
  hostTargets(y,x.shape[0],widths[^1],objective)
  result.x = empty(x.shape)
  result.y = empty(y.shape)
  result.x.copyInto(x)
  result.y.copyInto(y)
  result.key = datasetKey(result.x,result.y)

proc sessionLoader(x,y: Tensor; size: int; shuffle: bool; random: Rng): DataLoader =
  ## makeBatch-only loader: no unused double buffers or prefetch worker.
  let rows = x.shape[0]
  require(size > 0 and size <= rows,"invalid session batch size")
  DataLoader(ds:tensorDataset(x,y),batchSize:size,shuffle:shuffle,rng:random,
    numBatches:(rows-1) div size+1,indices:newSeq[int](rows))

proc newOpenClTrainingSession*(source: OpenClModel; x,y: Tensor;
    batchSize=32; learningRate=0.01'f32; shuffle=true; seed=42'u64;
    maxDataBytes=256*1024*1024): OpenClTrainingSession =
  ## Independent copy INCLUDING optimizer history, topology and objective.
  live(source)
  sessionRate(learningRate)
  require(batchSize > 0,"session batchSize must be positive")
  let data = ownedSessionData(x,y,source.widths,maxDataBytes,source.objective,source.cnn)
  let dl = sessionLoader(data.x,data.y,min(batchSize,x.shape[0]),shuffle,newRng(seed))
  prepareEpoch(dl)
  let owned = OpenClModel(owner:source.owner,widths:source.widths,
    modelName:source.modelName,layerNames:source.layerNames,objective:source.objective,
    cnn:copyCnnSpec(source.cnn))
  let state = OpenClSessionState(model:owned,dataX:data.x,dataY:data.y,
    loader:dl,dataKey:data.key,initialStep:trainingSteps(source),rate:learningRate)
  result = OpenClTrainingSession(state:state)
  owned.engine = newOpenClMlpFromState(source.owner,snapshotTraining(source.engine))

proc trainingSteps*(s: OpenClTrainingSession): int = trainingSteps(liveSession(s).model)
proc lossKind*(s: OpenClTrainingSession): OpenClLossKind = lossKind(liveSession(s).model)
proc optimizerStateToCpu*(s: OpenClTrainingSession): OpenClOptimizerSnapshot =
  optimizerStateToCpu(liveSession(s).model)
proc parametersToCpu*(s: OpenClTrainingSession): tuple[weights,biases: seq[Tensor]] =
  parametersToCpu(liveSession(s).model)
proc toCpuModel*(s: OpenClTrainingSession): Model = toCpuModel(liveSession(s).model)
proc predict*(s: OpenClTrainingSession; x: Tensor): Tensor = predict(liveSession(s).model,x)
proc predictProbabilities*(s: OpenClTrainingSession; x: Tensor): Tensor =
  predictProbabilities(liveSession(s).model,x)
proc evaluate*(s: OpenClTrainingSession; x,y: Tensor; batchSize=32): EvalResult =
  evaluate(liveSession(s).model,x,y,batchSize)

proc setLearningRate*(s: OpenClTrainingSession; rate: float32) =
  let state = liveSession(s)
  sessionRate(rate)
  state.rate = rate

proc sessionStateToJson*(s: OpenClTrainingSession): JsonNode =
  ## Detached progress diagnostics; objective/topology live in the nested model.
  let state = liveSession(s)
  let dl = state.loader
  %*{"schema":OpenClSessionSchema,"x_shape":state.dataX.shape,
    "y_shape":state.dataY.shape,"data_sha256":state.dataKey,
    "batch_size":dl.batchSize,"shuffle":dl.shuffle,"epoch":dl.epoch,
    "cursor":dl.cursor,"initial_step":state.initialStep,"learning_rate":float64(state.rate),
    "indices":dl.indices,"rng":rngToJson(dl.rng),"seen":state.seen,
    "weighted_loss":state.weightedLoss}

proc trainNextBatch*(s: OpenClTrainingSession): OpenClBatchResult =
  ## Failure preserves model, cursor, permutation AND RNG, even at epoch start.
  let state = liveSession(s)
  let old = state.loader
  require(trainingSteps(state.model) < high(int),"session step overflow")
  var dl = old
  var sumLoss = state.weightedLoss
  var seen = state.seen
  if old.cursor == old.numBatches:
    require(old.epoch < high(int),"session epoch overflow")
    let random = Rng()
    rngFromJson(random,rngToJson(old.rng))
    dl = sessionLoader(state.dataX,state.dataY,old.batchSize,old.shuffle,random)
    dl.epoch = old.epoch
    prepareEpoch(dl)
    sumLoss = 0
    seen = 0
  let batch = dl.cursor
  let (xb,yb) = makeBatch(dl,batch)
  result = OpenClBatchResult(epoch:dl.epoch,batch:batch,samples:xb.shape[0],
    epochFinished:batch+1 == dl.numBatches)
  var dx,dy: OpenClTensor
  try:
    dx = toDevice(state.model.owner,xb)
    dy = toDevice(state.model.owner,yb)
    let loss = trainStep(state.model,dx,dy,state.rate)
    # The resident step committed. Only nonallocating host assignments follow.
    sumLoss += float64(loss)*float64(xb.shape[0])
    seen += xb.shape[0]
    dl.cursor = batch+1
    state.loader = dl
    state.seen = seen
    state.weightedLoss = sumLoss
    result.loss = loss
    result.epochLoss = sumLoss/float64(seen)
  finally:
    close(dy)
    close(dx)

include ./session_checkpoint
