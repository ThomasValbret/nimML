## Opt-in typed sequential Dense/activation/MSE vertical.
## Strict FP32 or FP64; legacy Model/Layer/fit are untouched.
## Scoped read handles never expose canonical weights. Both backward paths
## stage gradients by owner and commit only after the entire batch succeeds.
import std/[math, tables]
import ../core/[tensor, dtype, autograd]
import ../ops/typed_reduce
import ../optim/typed_optimizer

type
  TypedForwardOverflow = object of ValueError
  TypedActivation* = enum taIdentity, taRelu, taTanh, taSigmoid
  TypedDiffMode* = enum tdmManual, tdmAutograd
  TypedDenseSpec* = object
    weight*, bias*: TypedParameter
    activation*: TypedActivation
  Stage = object
    w,b: int
    activation: TypedActivation
  TypedMlp*[F] = ref object
    owners: seq[TypedParameter]
    stages: seq[Stage]
    inFeatures,outFeatures: int
  TypedBatchStatus* = enum tbAccepted, tbNonFinite
  TypedBatchResult*[F] = object
    status*: TypedBatchStatus
    sumSquared*: F
    elements*: int
    prediction*, inputGradient*: TensorOf[F]
  TypedTrainResult*[F] = object
    batch*: TypedBatchResult[F]
    update*: TypedStepResult
  GradStage[F] = ref object
    grads: seq[TensorOf[F]]

proc invalid(message: string) {.noreturn.} =
  raise newException(ValueError,message)

proc finite[F: SomeFloat](x: F): bool {.inline.} =
  classify(x) notin {fcNan,fcInf,fcNegInf}

proc typedDense*(weight,bias: TypedParameter;
                 activation = taIdentity): TypedDenseSpec =
  TypedDenseSpec(weight:weight,bias:bias,activation:activation)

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
    result.stages.add(Stage(w:wi,b:bi,activation:spec.activation))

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

proc affine[F: SomeFloat](s: Stage; x: TensorOf[F];
    reads: seq[TypedRead[F]]): TensorOf[F] =
  result = readParameterMatmul(reads[s.w],x.detach)
  addParameterBias(reads[s.b],result)
  activate(result,s.activation)

proc predict*[F: SomeFloat](model: TypedMlp[F]; x: TensorOf[F]): TensorOf[F] =
  ## Explicit inference (untracked); no weight clone, one output per stage.
  model.checkInput(x)
  var output: TensorOf[F]
  withTypedReads(model.owners,F,proc(reads: seq[TypedRead[F]]) =
    var h = x.detach
    for s in model.stages: h = affine(s,h,reads)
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
    x,y,g: TensorOf[F]; reads: seq[TypedRead[F]]; acc: GradStage[F];
    reuse,needDx: bool): TensorOf[F] =
  let dz = activationGrad(g,y,s.activation,reuse)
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
  result = affine(s,x,reads)
  let y = result.detach # retain only raw activation storage in callback
  let input = x
  makeOp(result,@[input],proc(g: TensorOf[F]) {.gcsafe.} =
    let dx = denseVjp(model,s,input,y,g,reads,acc,false,needDx)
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

proc accumulateMse*[F: SomeFloat](model: TypedMlp[F]; x,target: TensorOf[F];
    mode = tdmManual; lossScale = 1.0; captureInputGradient = false): TypedBatchResult[F] =
  ## Accumulate scaled SUM-of-squared-error adjoints. Caller divides by
  ## total target elements across unequal microbatches at optimizer.step.
  ## On any nonfinite batch/combined gradient, leave all pending grads alone.
  model.checkInput(x)
  checkTensor(target)
  if target.shape != @[x.shape[0],model.outFeatures]:
    invalid("typed MLP target shape mismatch")
  let scale = F(lossScale)
  if not finite(scale) or scale <= F(0): invalid("invalid typed MLP loss scale")
  if mode == tdmAutograd and not isGradEnabled(): invalid("typed MLP autograd disabled")
  var batch = TypedBatchResult[F](status:tbNonFinite,elements:target.numel)
  try:
    withTypedReads(model.owners,F,proc(reads: seq[TypedRead[F]]) =
      let acc = GradStage[F](grads:newSeq[TensorOf[F]](model.owners.len))
      let input = x.detach # separate metadata, share storage under exclusive call
      var acts = @[input]
      if mode == tdmAutograd: input.requiresGrad = true
      for i,s in model.stages:
        let h = if mode == tdmManual: affine(s,acts[^1],reads)
                else: affineTracked(model,s,acts[^1],reads,acc,i > 0 or captureInputGradient)
        acts.add(h)
      let pred = acts[^1]
      batch.prediction = pred.detach
      let diff = residual(pred,target)
      batch.sumSquared = dotAs(diff,diff,F)
      if not finite(batch.sumSquared): return
      if mode == tdmManual:
        # Residual is uniquely owned here; reuse its allocation for dLoss/dY.
        let factor = F(2)*scale
        for i in 0..<diff.numel: diff.basePtr[i] *= factor
        var g = diff
        for i in countdown(model.stages.len-1,0):
          g = denseVjp(model,model.stages[i],acts[i],acts[i+1],g,reads,acc,
                       true,i > 0 or captureInputGradient)
          acts[i+1] = nil
        if captureInputGradient: batch.inputGradient = g
      else:
        let root = squaredSumTracked(pred,diff,batch.sumSquared)
        backward(root,fullOf[F]([1],scale))
        if captureInputGradient: batch.inputGradient = input.grad
      if captureInputGradient:
        if batch.inputGradient == nil: invalid("missing typed MLP input gradient")
        for i in 0..<batch.inputGradient.numel:
          if not finite(batch.inputGradient.basePtr[i]): return
      if commitReadGradients(reads,acc.grads): batch.status = tbAccepted)
  except TypedForwardOverflow:
    batch.status = tbNonFinite
  batch

proc trainMseStep*[F: SomeFloat](model: TypedMlp[F]; opt: TypedOptimizer;
    x,target: TensorOf[F]; mode = tdmManual; lossScale = 1.0;
    captureInputGradient = false): TypedTrainResult[F] =
  ## One-batch convenience. For microbatches call accumulateMse + step.
  if model == nil or opt == nil: invalid("nil typed MLP/optimizer")
  let owners = opt.parameters
  if owners.len != model.owners.len: invalid("optimizer owner set mismatch")
  var bound = initTable[string,TypedParameter]()
  for p in owners: bound[p.stableKey] = p
  for p in model.owners:
    if not bound.hasKey(p.stableKey) or bound[p.stableKey] != p:
      invalid("optimizer owner identity mismatch")
    if p.hasGradient: invalid("trainMseStep requires no pending gradients")
  result.batch = accumulateMse(model,x,target,mode,lossScale,captureInputGradient)
  if result.batch.status == tbAccepted:
    result.update = opt.step(lossScale=lossScale,divisor=float64(result.batch.elements))
  else:
    result.update = TypedStepResult(status:typedSkippedNonFinite)
