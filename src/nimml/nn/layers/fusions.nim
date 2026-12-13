## Fusions d'opérateurs CNN : conv+biais+activation, norm+activation, pooling+ReLU.
## API cœur (pas sous `experimental/`). Les fusions réduisent les passes mémoire.
import ../../core/[alloc, tensor]
import ../../ops/simd
import ../../parallel/pool
import ../layer
import ./convolution
import ./pooling
import ./batch_norm

type
  FusedAct* = enum
    faNone = "none"
    faRelu = "relu"
    faSigmoid = "sigmoid"

  ConvBiasActLayer* = ref object of Layer
    ## Conv2D (+ biais déjà dans Conv) + activation fusionnée en place.
    conv*: ConvLayer
    act*: FusedAct
    cachePreAct: Tensor ## pré-activation pour backward

  NormActLayer* = ref object of Layer
    ## BatchNorm2D + activation fusionnée.
    bn*: BatchNorm2DLayer
    act*: FusedAct
    cachePreAct: Tensor

  PoolActLayer* = ref object of Layer
    ## MaxPool2D + ReLU fusionné (ReLU après pool).
    pool*: MaxPoolLayer
    act*: FusedAct
    cachePreAct: Tensor

proc applyActInPlace(p: ptr UncheckedArray[Scalar]; n: int; act: FusedAct) =
  case act
  of faNone: discard
  of faRelu:
    reluPS(p, p, n)
  of faSigmoid:
    sigmoidPS(p, p, n)

proc actBackwardMask(pre, gy: Tensor; act: FusedAct): Tensor =
  ## ∇x à partir de gy et de la pré-activation (ou post pour sigmoid).
  result = empty(gy.shape)
  let n = gy.numel
  let pp = pre.contiguous.basePtr
  let pg = gy.contiguous.basePtr
  let pr = result.basePtr
  case act
  of faNone:
    for i in 0..<n: pr[i] = pg[i]
  of faRelu:
    parallelFor(n, proc(t0, t1: int) {.gcsafe.} =
      for i in t0..<t1:
        pr[i] = if pp[i] > 0.0: pg[i] else: 0.0)
  of faSigmoid:
    # pre stocke la sortie sigmoid (y) pour v*(1-v)
    parallelFor(n, proc(t0, t1: int) {.gcsafe.} =
      for i in t0..<t1:
        let v = pp[i]
        pr[i] = pg[i] * v * (1.0 - v))

# ---------------- Conv + biais + activation

proc convBiasAct*(inC, outC, kH, kW: int; sH = 1, sW = 1, pH = 0, pW = 0;
                  act = faRelu; name = ""; kernel = ckAuto): ConvBiasActLayer =
  result = ConvBiasActLayer(name: name, training: true, act: act)
  result.conv = conv2d(inC, outC, kH, kW, sH, sW, pH, pW, name & "/conv", kernel)
  result.params = result.conv.params
  result.grads = result.conv.grads

method forward*(l: ConvBiasActLayer, x: Tensor): Tensor =
  result = forward(l.conv, x)
  if l.act == faNone:
    l.cachePreAct = nil
    return
  # Pour ReLU on garde la pré-activation ; pour sigmoid on écrase puis on stocke y.
  if l.act == faRelu:
    l.cachePreAct = empty(result.shape)
    l.cachePreAct.copyInto(result)
  let p = result.basePtr
  applyActInPlace(p, result.numel, l.act)
  if l.act == faSigmoid:
    l.cachePreAct = empty(result.shape)
    l.cachePreAct.copyInto(result)

method backward*(l: ConvBiasActLayer, gy: Tensor): Tensor =
  let g = if l.act == faNone: gy else: actBackwardMask(l.cachePreAct, gy, l.act)
  backward(l.conv, g)

# ---------------- Norm + activation

proc batchNormAct2d*(numFeatures: int; act = faRelu; eps = 1e-5, momentum = 0.1;
                     name = ""): NormActLayer =
  result = NormActLayer(name: name, training: true, act: act)
  result.bn = batchNorm2d(numFeatures, eps, momentum, name & "/bn")
  result.params = result.bn.params
  result.grads = result.bn.grads

method forward*(l: NormActLayer, x: Tensor): Tensor =
  result = forward(l.bn, x)
  if l.act == faNone:
    l.cachePreAct = nil
    return
  if l.act == faRelu:
    l.cachePreAct = empty(result.shape)
    l.cachePreAct.copyInto(result)
  applyActInPlace(result.basePtr, result.numel, l.act)
  if l.act == faSigmoid:
    l.cachePreAct = empty(result.shape)
    l.cachePreAct.copyInto(result)

method backward*(l: NormActLayer, gy: Tensor): Tensor =
  let g = if l.act == faNone: gy else: actBackwardMask(l.cachePreAct, gy, l.act)
  backward(l.bn, g)

# ---------------- Pool + activation

proc maxPoolAct2d*(kH, kW: int; sH = -1, sW = -1; act = faRelu;
                   name = ""): PoolActLayer =
  result = PoolActLayer(name: name, training: true, act: act)
  result.pool = maxPool2d(kH, kW, sH, sW, name & "/pool")

method forward*(l: PoolActLayer, x: Tensor): Tensor =
  result = forward(l.pool, x)
  if l.act == faNone:
    l.cachePreAct = nil
    return
  if l.act == faRelu:
    l.cachePreAct = empty(result.shape)
    l.cachePreAct.copyInto(result)
  applyActInPlace(result.basePtr, result.numel, l.act)
  if l.act == faSigmoid:
    l.cachePreAct = empty(result.shape)
    l.cachePreAct.copyInto(result)

method backward*(l: PoolActLayer, gy: Tensor): Tensor =
  let g = if l.act == faNone: gy else: actBackwardMask(l.cachePreAct, gy, l.act)
  backward(l.pool, g)
