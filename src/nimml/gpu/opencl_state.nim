## Included after opencl_training.nim; access to private device ownership.
## Detached host snapshots and complete candidate restoration, never in-place.
type OpenClTrainingSnapshot* = object
  weights*, biases*: seq[Tensor]
  optimizer*: OpenClOptimizerSnapshot

proc stateRequire(ok: bool; message: string) =
  if not ok: raise newException(OpenClError,"OpenCL training state: " & message)

proc checkStateTensor(t: Tensor; expected: openArray[int]; nonnegative=false) =
  checkTensor(t)
  stateRequire(t.shape == @expected and t.isContiguous and not t.requiresGrad,
               "expected detached contiguous tensor with matching shape")
  for i in 0..<t.numel:
    let v = t.basePtr[i]
    stateRequire(classify(v) notin {fcNan,fcInf,fcNegInf},"nonfinite tensor")
    if nonnegative: stateRequire(v >= 0'f32,"negative second moment")

proc validateTrainingSnapshot*(s: OpenClTrainingSnapshot) =
  ## Validate the WHOLE host state before any device allocation.
  let count = s.weights.len
  stateRequire(count > 0 and s.biases.len == count,"parameter counts")
  stateRequire(s.optimizer.steps >= 0,"negative committed step")
  let config = s.optimizer.config
  validateOptimizer(config)
  if config.kind == oclSgd:
    stateRequire(config == openClSgd(),"noncanonical SGD configuration")
  for i,w in s.weights:
    checkTensor(w)
    stateRequire(w.shape.len == 2 and w.shape[0] > 0 and w.shape[1] > 0,
                 "positive rank-2 Dense weight required")
    discard checkedCount(w.shape)
    if i > 0:
      stateRequire(s.weights[i-1].shape[1] == w.shape[0],"noncomposable layers")
    checkStateTensor(w,w.shape)
    checkStateTensor(s.biases[i],[w.shape[1]])
  let hasMoments = config.kind != oclSgd and s.optimizer.steps > 0
  let expected = if hasMoments: count else: 0
  for values in [s.optimizer.firstWeights,s.optimizer.secondWeights,
                 s.optimizer.firstBiases,s.optimizer.secondBiases]:
    stateRequire(values.len == expected,"missing or unexpected optimizer moments")
  if hasMoments:
    for i,w in s.weights:
      checkStateTensor(s.optimizer.firstWeights[i],w.shape)
      checkStateTensor(s.optimizer.secondWeights[i],w.shape,nonnegative=true)
      checkStateTensor(s.optimizer.firstBiases[i],s.biases[i].shape)
      checkStateTensor(s.optimizer.secondBiases[i],s.biases[i].shape,nonnegative=true)

proc snapshotTraining*(model: OpenClMlp): OpenClTrainingSnapshot =
  ## Explicit synchronous readback at a committed-step boundary. Exclusive use.
  requireModel(model)
  let params = parametersToCpu(model)
  result.weights = params.weights
  result.biases = params.biases
  result.optimizer = optimizerStateToCpu(model)
  validateTrainingSnapshot(result)

proc newOpenClMlpFromState*(ctx: OpenClContext;
                           state: OpenClTrainingSnapshot): OpenClMlp =
  ## Fresh ownership. An upload failure closes every partially created buffer.
  ## Does not mutate state or an existing model; no RNG is consumed.
  requireContext(ctx)
  validateTrainingSnapshot(state)
  result = newOpenClMlp(ctx,state.weights,state.biases,
                        optimizer=state.optimizer.config)
  try:
    for t in state.optimizer.firstWeights: result.adamState.mw.add(toDevice(ctx,t))
    for t in state.optimizer.secondWeights: result.adamState.vw.add(toDevice(ctx,t))
    for t in state.optimizer.firstBiases: result.adamState.mb.add(toDevice(ctx,t))
    for t in state.optimizer.secondBiases: result.adamState.vb.add(toDevice(ctx,t))
    result.stepsDone = state.optimizer.steps
  except:
    close(result)
    raise
