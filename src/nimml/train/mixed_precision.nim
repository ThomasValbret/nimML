## Explicit dynamic loss scaling, with FP32 master parameters and gradients.
## Single batch; ordinary trainStep remains available for microbatch accumulation.
import ../core/[tensor, autograd]
import ../nn/model
import ../optim/optimizer
import ./[fit, loss, configure]

type
  LossScaler* = ref object
    current, maximum: float32
    interval, good: int
  MixedStepResult* = object
    loss*, scaleUsed*, nextScale*: float32
    stepped*: bool

func finite(x: float32): bool {.inline.} =
  (cast[uint32](x) and 0x7f800000'u32) != 0x7f800000'u32

proc lossScaler*(initial=1024.0'f32; growthInterval=2000;
                 maxScale=65536.0'f32): LossScaler =
  if not finite(initial) or not finite(maxScale) or initial < 1 or
      maxScale < initial or growthInterval < 1:
    raise newException(ValueError,"invalid loss scaler")
  LossScaler(current: initial,maximum: maxScale,interval: growthInterval)

proc lossScale*(s: LossScaler): float32 = s.current
proc successfulSteps*(s: LossScaler): int = s.good

proc allFinite(t: Tensor): bool =
  if t == nil: return false
  let c = t.contiguous
  for i in 0..<c.numel:
    if not finite(c.basePtr[i]): return false
  true

proc trainMixedStep*(model: Model; xb,yb: Tensor; loss: Loss; opt: Optimizer;
                     scaler: LossScaler; mode=dmManual; clipMax=0.0'f32): MixedStepResult =
  ## Scale the backward seed, not the master values. If the loss or any active
  ## gradient is nonfinite, leave optimizer moments, timestep and weights alone.
  ## Does not roll back forward-side RNG or stateful layers such as BatchNorm.
  if model == nil or opt == nil or scaler == nil or not model.isSequential or
      not finite(clipMax) or clipMax < 0:
    raise newException(ValueError,"invalid mixed training step")
  if loss.kind == lMaskedToken and mode == dmAutograd:
    raise newException(ValueError,"masked-token loss requires manual mode")
  let setup = getSetup(model)
  if setup != nil and setup.accumSteps != 1:
    raise newException(ValueError,"trainMixedStep supports one batch, not accumulation")
  assertUniformDiffMode(model)
  if mode == dmManual and model.hasAutogradBound:
    raise newException(ValueError,"mixed manual model is autograd-bound")
  discard model.trainingSlots
  zeroModelGrads(model)
  result.scaleUsed = scaler.current
  case mode
  of dmManual:
    let pred = forward(model,xb)
    result.loss = computeValue(loss,pred,yb)
    if finite(result.loss):
      let g = computeGrad(loss,pred,yb)
      let gc = g.contiguous
      for i in 0..<gc.numel: gc.basePtr[i] *= scaler.current
      discard backward(model,gc)
  of dmAutograd:
    if not model.hasAutogradBound: bindAutograd(model)
    let pred = forward(model,xb)
    let lt = computeLossTensor(loss,pred,yb)
    result.loss = lt.basePtr[0]
    if finite(result.loss): backward(lt,full(lt.shape,scaler.current))
  let slots = model.trainingSlots
  var ok = finite(result.loss)
  var active = false
  for i,p in slots.values:
    if p == nil or p.numel == 0: continue
    active = true
    if not allFinite(slots.grads[i]): ok = false
  if not ok:
    zeroModelGrads(model)
    scaler.good = 0
    scaler.current = max(1.0'f32,scaler.current*0.5'f32)
  elif active:
    stepModelParameters(model,opt,clipMax,1.0'f32/scaler.current)
    result.stepped = true
    inc scaler.good
    if scaler.good >= scaler.interval:
      scaler.current = min(scaler.maximum,scaler.current*2.0'f32)
      scaler.good = 0
  else:
    zeroModelGrads(model)
  result.nextScale = scaler.current
