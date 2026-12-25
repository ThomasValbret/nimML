## Opt-in typed sequential Dense/activation/MSE + logits classification vertical.
## Strict FP32 or FP64; legacy Model/Layer/fit are untouched.
## Scoped read handles never expose canonical weights. Both backward paths
## stage gradients by owner and commit only after the entire batch succeeds.
import std/[math, tables]
import ../core/[tensor, dtype, autograd]
import ../ops/[typed_reduce, typed_logits, typed_normalization]
import ../optim/typed_optimizer

type
  TypedForwardOverflow = object of ValueError
  TypedActivation* = enum taIdentity, taRelu, taTanh, taSigmoid
  TypedDiffMode* = enum tdmManual, tdmAutograd
  TypedDenseSpec* = object
    weight*, bias*: TypedParameter
    activation*: TypedActivation
    gamma*, beta*: TypedParameter # both nil or both present: Dense -> LayerNorm -> activation
    normEpsilon*: float64
  Stage = object
    w,b,gamma,beta: int
    epsilon: float64
    activation: TypedActivation
  TypedMlp*[F] = ref object
    owners: seq[TypedParameter]
    stages: seq[Stage]
    inFeatures,outFeatures: int
    hasNorms: bool
  TypedBatchStatus* = enum tbAccepted, tbNonFinite
  TypedBatchResult*[F] = object
    status*: TypedBatchStatus
    sumSquared*: F
    elements*: int
    prediction*, inputGradient*: TensorOf[F]
  TypedTrainResult*[F] = object
    batch*: TypedBatchResult[F]
    update*: TypedStepResult
  TypedClassificationBatchResult*[F] = object
    status*: TypedBatchStatus
    sumLoss*: F
    samples*: int
    logits*, inputGradient*: TensorOf[F]
  TypedClassificationTrainResult*[F] = object
    batch*: TypedClassificationBatchResult[F]
    update*: TypedStepResult
  BatchWork[F] = object
    status: TypedBatchStatus
    total: F
    count: int
    prediction,inputGradient: TensorOf[F]
  GradStage[F] = ref object
    grads: seq[TensorOf[F]]

proc invalid(message: string) {.noreturn.} =
  raise newException(ValueError,message)

proc finite[F: SomeFloat](x: F): bool {.inline.} =
  classify(x) notin {fcNan,fcInf,fcNegInf}

proc typedDense*(weight,bias: TypedParameter;
                 activation = taIdentity): TypedDenseSpec =
  TypedDenseSpec(weight:weight,bias:bias,activation:activation)

proc typedDenseNorm*(weight,bias,gamma,beta: TypedParameter;
    activation = taIdentity; epsilon = 1e-5): TypedDenseSpec =
  if gamma == nil or beta == nil: invalid("typed DenseNorm requires gamma and beta")
  TypedDenseSpec(weight:weight,bias:bias,activation:activation,
    gamma:gamma,beta:beta,normEpsilon:epsilon)

proc newTypedMlp*[F: SomeFloat](stages: openArray[TypedDenseSpec];
                               _: typedesc[F]): TypedMlp[F] =
  if stages.len == 0: invalid("typed MLP requires at least one layer")
  result = TypedMlp[F]()
  var byKey = initTable[string,int]()
  proc register(p: TypedParameter; model: TypedMlp[F]): int =
    if not strictParameter(p,F): invalid("typed MLP requires strict matching FP32/FP64 parameter types")
    let key = p.stableKey
    if byKey.hasKey(key):
      result = byKey[key]
      if model.owners[result] != p: invalid("distinct typed owners share key")
    else:
      result = model.owners.len
      byKey[key] = result
      model.owners.add(p)
  for spec in stages:
    let wi = register(spec.weight,result)
    let bi = register(spec.bias,result)
    let w = spec.weight.parameterShape
    let b = spec.bias.parameterShape
    if w.len != 2 or b.len != 1 or w[0] <= 0 or w[1] <= 0 or b[0] != w[1]:
      invalid("typed Dense: weight [in,out] and bias [out] required")
    if result.stages.len == 0: result.inFeatures = w[0]
    elif result.outFeatures != w[0]: invalid("typed Dense: adjacent feature mismatch")
    result.outFeatures = w[1]
    var stage = Stage(w:wi,b:bi,gamma: -1,beta: -1,activation:spec.activation)
    if spec.gamma != nil or spec.beta != nil:
      if spec.gamma == nil or spec.beta == nil or
          spec.gamma.parameterShape != b or spec.beta.parameterShape != b:
        invalid("typed DenseNorm requires gamma/beta [out]")
      let eps = F(spec.normEpsilon)
      if not finite(eps) or eps <= F(0): invalid("invalid typed DenseNorm epsilon")
      result.hasNorms = true
      stage.gamma = register(spec.gamma,result)
      stage.beta = register(spec.beta,result)
      stage.epsilon = spec.normEpsilon
    result.stages.add(stage)

proc parameters*[F](model: TypedMlp[F]): seq[TypedParameter] = @(model.owners)

proc checkInput[F](model: TypedMlp[F]; x: TensorOf[F]) =
  if model == nil: invalid("nil typed MLP")
  checkTensor(x)
  if x.shape.len != 2 or x.shape[0] <= 0 or x.shape[1] != model.inFeatures:
    invalid("typed MLP input must be nonempty [batch,in]")

proc activate[F: SomeFloat](dst: TensorOf[F]; act: TypedActivation) =
  # dst is the freshly allocated, contiguous matmul output; fuse the
  # elementwise transformation in place instead of retaining preactivation.
  let p = dst.basePtr
  case act
  of taIdentity:
    for i in 0..<dst.numel:
      if not finite(p[i]): raise newException(TypedForwardOverflow,"nonfinite typed affine")
  of taRelu:
    for i in 0..<dst.numel:
      if not finite(p[i]): raise newException(TypedForwardOverflow,"nonfinite typed affine")
      if p[i] <= F(0): p[i] = F(0)
  of taTanh:
    for i in 0..<dst.numel:
      if not finite(p[i]): raise newException(TypedForwardOverflow,"nonfinite typed affine")
      p[i] = math.tanh(p[i])
  of taSigmoid:
    for i in 0..<dst.numel:
      let x = p[i]
      if not finite(x): raise newException(TypedForwardOverflow,"nonfinite typed affine")
      if x >= F(0): p[i] = F(1)/(F(1)+math.exp(-x))
      else:
        let z = math.exp(x)
        p[i] = z/(F(1)+z)

proc affine[F: SomeFloat](model: TypedMlp[F]; s: Stage; x: TensorOf[F];
    reads: seq[TypedRead[F]]; captureNorm: bool): tuple[y: TensorOf[F], norm: TypedNormCache[F]] =
  result.y = readParameterMatmul(reads[s.w],x.detach)
  addParameterBias(reads[s.b],result.y)
  if s.gamma >= 0:
    # Feature-sized snapshots only; all participating owners are held pinned
    # by the enclosing scoped read, and no canonical tensor escapes it.
    let gamma = model.owners[s.gamma].valueAs(F)
    let beta = model.owners[s.beta].valueAs(F)
    let norm = typedLayerNormForward(result.y,gamma,beta,F(s.epsilon),captureNorm)
    result.y = norm.output
    result.norm = norm.cache
  activate(result.y,s.activation)

proc predict*[F: SomeFloat](model: TypedMlp[F]; x: TensorOf[F]): TensorOf[F] =
  ## Explicit inference (untracked); no weight clone, one output per stage.
  model.checkInput(x)
  var output: TensorOf[F]
  withTypedReads(model.owners,F,proc(reads: seq[TypedRead[F]]) =
    var h = x.detach
    for s in model.stages: h = affine(model,s,h,reads,false).y
    output = h)
  output

proc activationGrad[F: SomeFloat](g,y: TensorOf[F]; act: TypedActivation;
                                  reuse: bool): TensorOf[F] =
  if act == taIdentity: return g.detach
  # Autograd's incoming adjoint belongs to its node. Manual mode owns g
  # exclusively and may reuse it as dZ.
  result = if reuse: g else: g.to(F)
  let p = result.basePtr
  let py = y.basePtr
  for i in 0..<result.numel:
    let v = py[i]
    let factor = case act
      of taRelu: (if v > F(0): F(1) else: F(0))
      of taTanh: F(1)-v*v
      of taSigmoid: v*(F(1)-v)
      of taIdentity: F(1)
    p[i] *= factor

proc stageGrad[F: SomeFloat](acc: GradStage[F]; idx: int; g: TensorOf[F]) =
  if acc.grads[idx] == nil:
    acc.grads[idx] = g # adopt the contraction result; no extra buffer copy
  else:
    let dst = acc.grads[idx].basePtr
    let src = g.basePtr
    for i in 0..<g.numel: dst[i] += src[i]

proc denseVjp[F: SomeFloat](model: TypedMlp[F]; s: Stage;
    x,y,g: TensorOf[F]; norm: TypedNormCache[F];
    reads: seq[TypedRead[F]]; acc: GradStage[F];
    reuse,needDx: bool): TensorOf[F] =
  var dz = activationGrad(g,y,s.activation,reuse)
  if s.gamma >= 0:
    let d = typedNormBackward(norm,dz.detach)
    if model.owners[s.gamma].isTrainable: stageGrad(acc,s.gamma,d.dGamma)
    if model.owners[s.beta].isTrainable: stageGrad(acc,s.beta,d.dBeta)
    dz = d.dx
  if model.owners[s.w].isTrainable:
    stageGrad(acc,s.w,matmulAs(unsafeTranspose(x.detach),dz.detach,F,F,F))
  if model.owners[s.b].isTrainable:
    let width = dz.shape[1]
    let db = emptyOf[F]([width])
    # Column views do not materialize a transpose or a broadcast.
    let dt = unsafeTranspose(dz.detach)
    for j in 0..<width:
      db.basePtr[j] = sumAs(unsafeSlice(dt,0,j,j+1),F)
    stageGrad(acc,s.b,db)
  if needDx: result = readParameterMatmul(reads[s.w],dz.detach,true)

proc affineTracked[F: SomeFloat](model: TypedMlp[F]; s: Stage; x: TensorOf[F];
    reads: seq[TypedRead[F]]; acc: GradStage[F]; needDx: bool): TensorOf[F] =
  let fw = affine(model,s,x,reads,true)
  result = fw.y
  let norm = fw.norm
  let y = result.detach # retain only raw activation storage in callback
  let input = x
  makeOp(result,@[input],proc(g: TensorOf[F]) {.gcsafe.} =
    let dx = denseVjp(model,s,input,y,g,norm,reads,acc,false,needDx)
    if needDx: addGrad(input,dx))

proc residual[F: SomeFloat](pred,target: TensorOf[F]): TensorOf[F] =
  result = emptyOf[F](pred.shape)
  let pp = pred.basePtr
  let pr = result.basePtr
  var cursor = newTensorReadCursor(target)
  for i in 0..<result.numel: pr[i] = pp[i]-nextTensorValue(cursor)

proc squaredSumTracked[F: SomeFloat](pred, diff: TensorOf[F]; loss: F): TensorOf[F] =
  result = fullOf[F]([1],loss)
  let p = pred
  makeOp(result,@[p],proc(g: TensorOf[F]) {.gcsafe.} =
    let dx = emptyOf[F](diff.shape)
    let s = F(2)*g.basePtr[0]
    for i in 0..<dx.numel: dx.basePtr[i] = s*diff.basePtr[i]
    addGrad(p,dx))

proc logitsSumTracked[F: SomeFloat](pred, gradient: TensorOf[F]; loss: F): TensorOf[F] =
  result = fullOf[F]([1],loss)
  makeOp(result,@[pred],proc(g: TensorOf[F]) {.gcsafe.} =
    let dx = emptyOf[F](gradient.shape)
    let scale = g.basePtr[0]
    for i in 0..<dx.numel: dx.basePtr[i] = scale*gradient.basePtr[i]
    addGrad(pred,dx))

proc accumulateSupervised[F: SomeFloat](model: TypedMlp[F]; x,target: TensorOf[F];
    labels: seq[int]; classification: static bool; mode: TypedDiffMode; lossScale: float64;
    captureInputGradient: bool): BatchWork[F] =
  model.checkInput(x)
  when classification:
    if model.stages[^1].activation != taIdentity:
      invalid("typed classification requires identity activation at logits output")
    if labels.len != x.shape[0]: invalid("typed MLP label count mismatch")
    for label in labels:
      if label < 0 or label >= model.outFeatures: invalid("typed MLP label out of range")
    let count = labels.len
  else:
    checkTensor(target)
    if target.shape != @[x.shape[0],model.outFeatures]:
      invalid("typed MLP target shape mismatch")
    let count = target.numel
  let scale = F(lossScale)
  if not finite(scale) or scale <= F(0): invalid("invalid typed MLP loss scale")
  if mode == tdmAutograd and not isGradEnabled(): invalid("typed MLP autograd disabled")
  var batch = BatchWork[F](status:tbNonFinite,count:count)
  try:
    withTypedReads(model.owners,F,proc(reads: seq[TypedRead[F]]) =
      let acc = GradStage[F](grads:newSeq[TensorOf[F]](model.owners.len))
      let input = x.detach
      var acts = @[input]
      if mode == tdmAutograd: input.requiresGrad = true
      var normCaches: seq[TypedNormCache[F]]
      if mode == tdmManual and model.hasNorms:
        normCaches = newSeq[TypedNormCache[F]](model.stages.len)
      for i,s in model.stages:
        if mode == tdmManual:
          let fw = affine(model,s,acts[^1],reads,true)
          acts.add(fw.y)
          if model.hasNorms: normCaches[i] = fw.norm
        else:
          acts.add(affineTracked(model,s,acts[^1],reads,acc,i > 0 or captureInputGradient))
      let pred = acts[^1]
      batch.prediction = pred.detach
      when classification:
        let loss = crossEntropyLogitsRaw(pred.detach,labels)
        let diff = loss.gradient
        batch.total = loss.sumLoss
        let factor = scale
      else:
        let diff = residual(pred,target)
        batch.total = dotAs(diff,diff,F)
        let factor = F(2)*scale
      if not finite(batch.total): return
      if mode == tdmManual:
        # Residual/logits adjoint is uniquely owned here; reuse its allocation.
        for i in 0..<diff.numel: diff.basePtr[i] *= factor
        var g = diff
        for i in countdown(model.stages.len-1,0):
          let cache = if model.hasNorms: normCaches[i] else: nil
          g = denseVjp(model,model.stages[i],acts[i],acts[i+1],g,cache,reads,acc,
                       true,i > 0 or captureInputGradient)
          acts[i+1] = nil
          if model.hasNorms: normCaches[i] = nil
        if captureInputGradient: batch.inputGradient = g
      else:
        let root = (when classification: logitsSumTracked(pred,diff,batch.total)
                    else: squaredSumTracked(pred,diff,batch.total))
        backward(root,fullOf[F]([1],scale))
        if captureInputGradient: batch.inputGradient = input.grad
      if captureInputGradient:
        if batch.inputGradient == nil: invalid("missing typed MLP input gradient")
        for i in 0..<batch.inputGradient.numel:
          if not finite(batch.inputGradient.basePtr[i]): return
      if commitReadGradients(reads,acc.grads): batch.status = tbAccepted)
  except TypedForwardOverflow, TypedNumericalError:
    batch.status = tbNonFinite
  batch

proc accumulateMse*[F: SomeFloat](model: TypedMlp[F]; x,target: TensorOf[F];
    mode = tdmManual; lossScale = 1.0; captureInputGradient = false): TypedBatchResult[F] =
  ## Accumulate scaled SUM-of-squared-error adjoints. Caller divides by
  ## total target elements across unequal microbatches at optimizer.step.
  ## On any nonfinite batch/combined gradient, leave all pending grads alone.
  let b = accumulateSupervised(model,x,target,@[],false,mode,lossScale,captureInputGradient)
  TypedBatchResult[F](status:b.status,sumSquared:b.total,elements:b.count,
    prediction:b.prediction,inputGradient:b.inputGradient)

proc accumulateCrossEntropy*[F: SomeFloat](model: TypedMlp[F]; x: TensorOf[F];
    labels: openArray[int]; mode = tdmManual; lossScale = 1.0;
    captureInputGradient = false): TypedClassificationBatchResult[F] =
  ## SUM of per-example logits cross-entropy, class-index labels.
  ## Divide gradients by total examples (not classes) across microbatches.
  let b = accumulateSupervised(model,x,nil,@labels,true,mode,lossScale,captureInputGradient)
  TypedClassificationBatchResult[F](status:b.status,sumLoss:b.total,samples:b.count,
    logits:b.prediction,inputGradient:b.inputGradient)

proc checkOptimizerBinding[F: SomeFloat](model: TypedMlp[F]; opt: TypedOptimizer) =
  if model == nil or opt == nil: invalid("nil typed MLP/optimizer")
  let owners = opt.parameters
  if owners.len != model.owners.len: invalid("optimizer owner set mismatch")
  var bound = initTable[string,TypedParameter]()
  for p in owners: bound[p.stableKey] = p
  for p in model.owners:
    if not bound.hasKey(p.stableKey) or bound[p.stableKey] != p:
      invalid("optimizer owner identity mismatch")
    if p.hasGradient: invalid("typed training step requires no pending gradients")
proc trainMseStep*[F: SomeFloat](model: TypedMlp[F]; opt: TypedOptimizer;
    x,target: TensorOf[F]; mode = tdmManual; lossScale = 1.0;
    captureInputGradient = false): TypedTrainResult[F] =
  ## One-batch convenience. For microbatches call accumulateMse + step.
  checkOptimizerBinding(model,opt)
  result.batch = accumulateMse(model,x,target,mode,lossScale,captureInputGradient)
  if result.batch.status == tbAccepted:
    result.update = opt.step(lossScale=lossScale,divisor=float64(result.batch.elements))
  else:
    result.update = TypedStepResult(status:typedSkippedNonFinite)


proc trainCrossEntropyStep*[F: SomeFloat](model: TypedMlp[F]; opt: TypedOptimizer;
    x: TensorOf[F]; labels: openArray[int]; mode = tdmManual; lossScale = 1.0;
    captureInputGradient = false): TypedClassificationTrainResult[F] =
  checkOptimizerBinding(model,opt)
  result.batch = accumulateCrossEntropy(model,x,labels,mode,lossScale,captureInputGradient)
  if result.batch.status == tbAccepted:
    result.update = opt.step(lossScale=lossScale,divisor=float64(result.batch.samples))
  else:
    result.update = TypedStepResult(status:typedSkippedNonFinite)
