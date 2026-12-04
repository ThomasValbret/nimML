## Couches NN à backward manuel (Dense, Conv2D, MaxPool, Flatten, Dropout, LayerNorm, activations).
import std/[math, random]
import ../core/[alloc, tensor, autograd]
import ../data/rng
import ./[elementwise, gemm, linalg, functional]

type
  Layer* = ref object of RootObj
    name*: string
    training*: bool
    params*: seq[Tensor]
    grads*: seq[Tensor]
    cacheY*: Tensor

  DenseLayer* = ref object of Layer
    W*, b*: Tensor
    cacheX: Tensor

  ConvLayer* = ref object of Layer
    W*, b*: Tensor
    inC*, outC*, kH*, kW*, sH*, sW*, pH*, pW*, Ho*, Wo*: int
    cacheX, cacheCols: Tensor

  MaxPoolLayer* = ref object of Layer
    kH*, kW*, sH*, sW*: int
    Ho*, Wo*: int
    cacheX, cacheArg: Tensor

  FlattenLayer* = ref object of Layer
    inShape: seq[int]

  DropoutLayer* = ref object of Layer
    p*: float32
    cacheMask: Tensor

  LayerNormLayer* = ref object of Layer
    d*: int
    eps*: float32
    gamma*, beta*: Tensor
    cacheXhat, cacheInvStd: Tensor

  ActivationLayer* = ref object of Layer
    act: proc(x: Tensor): Tensor {.gcsafe.}
    bwdMask: proc(y, g: Tensor): Tensor {.gcsafe.}

proc paramInit*(shape: openArray[int], mode = "he"): Tensor =
  result = empty(shape)
  case mode
  of "he":
    let fanIn = shape[0]
    result.randomNormalInPlace(0.0, sqrt(2.0 / float(fanIn)))
  of "xavier":
    let f = float(shape[0] + (if shape.len > 1: shape[1] else: shape[0]))
    result.randomNormalInPlace(0.0, sqrt(2.0 / f))
  else:
    result.randomNormalInPlace(0.0, 0.01)

# ============================================================ Dense
proc dense*(inF, outF: int, name = ""): DenseLayer =
  result = DenseLayer(name: name, training: true)
  result.W = paramInit([inF, outF], "he")
  result.b = zeros([outF])
  result.params = @[result.W, result.b]
  result.grads = @[zeros([inF, outF]), zeros([outF])]

proc forwardDense(l: DenseLayer, x: Tensor): Tensor =
  l.cacheX = x
  # y = xW + b  (manuel : pas de graphe autograd sur params)
  result = zeros([x.shape[0], l.W.shape[1]])
  matmul(result, x, l.W)
  let pb = l.b.basePtr
  let pr = result.basePtr
  let outF = l.W.shape[1]
  for i in 0..<x.shape[0]:
    for j in 0..<outF:
      pr[i * outF + j] += pb[j]

proc backwardDense(l: DenseLayer, gy: Tensor): Tensor =
  let x = l.cacheX
  var xT = empty([x.shape[1], x.shape[0]])
  transpose2D(xT, x)
  matmulAccum(l.grads[0], xT, gy)
  let gb = l.grads[1]
  for i in 0..<gy.shape[0]:
    let rp = i * gy.shape[1]
    for j in 0..<gy.shape[1]:
      gb.basePtr[j] += gy.basePtr[rp + j]
  # gx dim = inF = W.shape[0] (correctif revue)
  var gx = zeros([x.shape[0], l.W.shape[0]])
  matmulBA(gx, gy, l.W)
  gx

# ============================================================ Activations
proc activationLayer*(act: string, name = ""): ActivationLayer =
  result = ActivationLayer(name: name, training: true)
  case act
  of "relu":
    result.act = proc(x: Tensor): Tensor {.gcsafe.} = relu(x)
    result.bwdMask = proc(y, g: Tensor): Tensor {.gcsafe.} =
      result = empty(g.shape)
      for i in 0..<g.numel:
        result.basePtr[i] = if y.basePtr[i] > 0.0: g.basePtr[i] else: 0.0
  of "sigmoid":
    result.act = proc(x: Tensor): Tensor {.gcsafe.} = sigmoid(x)
    result.bwdMask = proc(y, g: Tensor): Tensor {.gcsafe.} =
      result = empty(g.shape)
      for i in 0..<g.numel:
        let v = y.basePtr[i]
        result.basePtr[i] = g.basePtr[i] * v * (1.0 - v)
  of "tanh":
    result.act = proc(x: Tensor): Tensor {.gcsafe.} = tanh(x)
    result.bwdMask = proc(y, g: Tensor): Tensor {.gcsafe.} =
      result = empty(g.shape)
      for i in 0..<g.numel:
        let v = y.basePtr[i]
        result.basePtr[i] = g.basePtr[i] * (1.0 - v * v)
  else:
    raise newException(ValueError, "activation inconnue: " & act)

proc forwardAct(l: ActivationLayer, x: Tensor): Tensor =
  noGrad:
    l.cacheY = l.act(x)
  result = l.cacheY

proc backwardAct(l: ActivationLayer, gy: Tensor): Tensor =
  l.bwdMask(l.cacheY, gy)

# ============================================================ Flatten
proc flattenTensor*(x: Tensor): Tensor =
  doAssert x.shape.len >= 2, "flatten: besoin batch"
  result = empty([x.shape[0], x.numel div x.shape[0]])
  result.copyInto(x)

proc flatten*(name = ""): FlattenLayer =
  FlattenLayer(name: name, training: true)

proc forwardFlatten(l: FlattenLayer, x: Tensor): Tensor =
  l.inShape = x.shape
  flattenTensor(x)

proc backwardFlatten(l: FlattenLayer, gy: Tensor): Tensor =
  result = empty(l.inShape)
  result.copyInto(gy)

# ============================================================ Dropout
proc dropoutLayer*(p: float32, name = ""): DropoutLayer =
  DropoutLayer(name: name, training: true, p: p)

proc forwardDropout(l: DropoutLayer, x: Tensor): Tensor =
  result = empty(x.shape)
  result.copyInto(x)
  if not l.training or l.p == 0.0:
    l.cacheMask = nil
    return
  l.cacheMask = empty(x.shape)
  let scale = 1.0 / (1.0 - l.p)
  for i in 0..<x.numel:
    let keep = rand(1.0) >= float(l.p)
    l.cacheMask.basePtr[i] = if keep: Scalar(scale) else: 0.0
    result.basePtr[i] *= l.cacheMask.basePtr[i]

proc backwardDropout(l: DropoutLayer, gy: Tensor): Tensor =
  result = empty(gy.shape)
  if l.cacheMask == nil:
    result.copyInto(gy)
    return
  result.mulInto(gy, l.cacheMask)

# ============================================================ LayerNorm
proc layerNorm*(d: int, eps = 1e-5, name = ""): LayerNormLayer =
  result = LayerNormLayer(name: name, training: true, d: d, eps: float32(eps))
  result.gamma = ones([d])
  result.beta = zeros([d])
  result.params = @[result.gamma, result.beta]
  result.grads = @[zeros([d]), zeros([d])]

proc forwardLayerNorm(l: LayerNormLayer, x: Tensor): Tensor =
  doAssert x.shape[^1] == l.d
  let N = x.numel div l.d
  result = empty(x.shape)
  l.cacheXhat = empty(x.shape)
  l.cacheInvStd = empty([N])
  let px = x.basePtr
  let pr = result.basePtr
  let pxh = l.cacheXhat.basePtr
  let piv = l.cacheInvStd.basePtr
  for n in 0..<N:
    let base = n * l.d
    var m: Scalar = 0
    for j in 0..<l.d: m += px[base + j]
    m /= Scalar(l.d)
    var v: Scalar = 0
    for j in 0..<l.d:
      let d = px[base + j] - m
      v += d * d
    v /= Scalar(l.d)
    let inv = 1.0 / sqrt(v + l.eps)
    piv[n] = inv
    for j in 0..<l.d:
      let xh = (px[base + j] - m) * inv
      pxh[base + j] = xh
      pr[base + j] = xh * l.gamma.basePtr[j] + l.beta.basePtr[j]

proc backwardLayerNorm(l: LayerNormLayer, gy: Tensor): Tensor =
  ## Gamma-weighted sums (correctif revue déc. 2026).
  doAssert gy.shape[^1] == l.d
  let N = gy.numel div l.d
  result = empty(gy.shape)
  let gc = gy.contiguous
  let pg = gc.basePtr
  let pgam = l.grads[0].basePtr
  let pbet = l.grads[1].basePtr
  let gamma = l.gamma.basePtr
  let pxh = l.cacheXhat.basePtr
  let inv = l.cacheInvStd.basePtr
  let pdx = result.basePtr
  for n in 0..<N:
    let base = n * l.d
    var sumH: Scalar = 0
    var sumHX: Scalar = 0
    for j in 0..<l.d:
      let g = pg[base + j]
      let xh = pxh[base + j]
      let h = g * gamma[j]
      sumH += h
      sumHX += h * xh
      pgam[j] += g * xh
      pbet[j] += g
    for j in 0..<l.d:
      let h = pg[base + j] * gamma[j]
      pdx[base + j] = inv[n] *
        (h - sumH / Scalar(l.d) - pxh[base + j] * sumHX / Scalar(l.d))

# ============================================================ Conv2D helpers
proc im2col*(x: Tensor, kH, kW, sH, sW, pH, pW, Ho, Wo: int): Tensor =
  let N = x.shape[0]; let C = x.shape[1]; let H = x.shape[2]; let W = x.shape[3]
  result = zeros([N * Ho * Wo, C * kH * kW])
  let px = x.basePtr; let pr = result.basePtr
  let stride = C * kH * kW
  var row = 0
  for n in 0..<N:
    for oh in 0..<Ho:
      for ow in 0..<Wo:
        var col = 0
        for c in 0..<C:
          for kh in 0..<kH:
            for kw in 0..<kW:
              let ih = oh * sH + kh - pH
              let iw = ow * sW + kw - pW
              if ih >= 0 and ih < H and iw >= 0 and iw < W:
                pr[row * stride + col] = px[n*C*H*W + c*H*W + ih*W + iw]
              inc col
        inc row

proc col2im*(cols: Tensor, N, C, H, W, kH, kW, sH, sW, pH, pW, Ho, Wo: int): Tensor =
  result = zeros([N, C, H, W])
  let pc = cols.basePtr; let pr = result.basePtr
  let stride = C * kH * kW
  var row = 0
  for n in 0..<N:
    for oh in 0..<Ho:
      for ow in 0..<Wo:
        var col = 0
        for c in 0..<C:
          for kh in 0..<kH:
            for kw in 0..<kW:
              let ih = oh * sH + kh - pH
              let iw = ow * sW + kw - pW
              if ih >= 0 and ih < H and iw >= 0 and iw < W:
                pr[n*C*H*W + c*H*W + ih*W + iw] += pc[row * stride + col]
              inc col
        inc row

proc weightMat*(W: Tensor): Tensor =
  let outC = W.shape[0]; let inC = W.shape[1]
  let kH = W.shape[2]; let kW = W.shape[3]
  result = zeros([inC * kH * kW, outC])
  let pw = W.basePtr; let pr = result.basePtr
  let ks = kH * kW
  for oc in 0..<outC:
    for c in 0..<inC:
      for kh in 0..<kH:
        for kw in 0..<kW:
          let rowIdx = c * ks + kh * kW + kw
          pr[rowIdx * outC + oc] = pw[oc * inC * ks + c * ks + kh * kW + kw]

proc nhwc2nchw*(x: Tensor, N, H, W, C: int): Tensor =
  result = zeros([N, C, H, W])
  let px = x.basePtr; let pr = result.basePtr
  for n in 0..<N:
    for h in 0..<H:
      for w in 0..<W:
        for c in 0..<C:
          pr[n*C*H*W + c*H*W + h*W + w] = px[n*H*W*C + h*W*C + w*C + c]

proc nchw2nhwcFlat*(x: Tensor, N, C, H, W: int): Tensor =
  result = zeros([N * H * W, C])
  let px = x.basePtr; let pr = result.basePtr
  var row = 0
  for n in 0..<N:
    for h in 0..<H:
      for w in 0..<W:
        for c in 0..<C:
          pr[row * C + c] = px[n*C*H*W + c*H*W + h*W + w]
        inc row

proc conv2d*(inC, outC, kH, kW: int, sH = 1, sW = 1,
             pH = 0, pW = 0, name = ""): ConvLayer =
  result = ConvLayer(name: name, training: true,
                     inC: inC, outC: outC,
                     kH: kH, kW: kW, sH: sH, sW: sW, pH: pH, pW: pW)
  result.W = paramInit([outC, inC, kH, kW], "he")
  result.b = zeros([outC])
  result.params = @[result.W, result.b]
  result.grads = @[zeros([outC, inC, kH, kW]), zeros([outC])]

proc forwardConv(l: ConvLayer, x: Tensor): Tensor =
  let N = x.shape[0]; let H = x.shape[2]; let W = x.shape[3]
  l.Ho = (H + 2 * l.pH - l.kH) div l.sH + 1
  l.Wo = (W + 2 * l.pW - l.kW) div l.sW + 1
  l.cacheX = x
  l.cacheCols = im2col(x, l.kH, l.kW, l.sH, l.sW, l.pH, l.pW, l.Ho, l.Wo)
  let wm = weightMat(l.W)
  var out2d = zeros([l.cacheCols.shape[0], l.outC])
  matmul(out2d, l.cacheCols, wm)
  let pb = l.b.basePtr
  let po = out2d.basePtr
  for i in 0..<out2d.shape[0]:
    for j in 0..<l.outC:
      po[i * l.outC + j] += pb[j]
  var t = empty([N, l.Ho, l.Wo, l.outC])
  t.copyInto(out2d)
  nhwc2nchw(t, N, l.Ho, l.Wo, l.outC)

proc backwardConv(l: ConvLayer, gy: Tensor): Tensor =
  let N = l.cacheX.shape[0]
  let H = l.cacheX.shape[2]; let W = l.cacheX.shape[3]
  let g2d = nchw2nhwcFlat(gy, N, l.outC, l.Ho, l.Wo)
  var colsT = empty([l.cacheCols.shape[1], l.cacheCols.shape[0]])
  transpose2D(colsT, l.cacheCols)
  var gWmat = zeros([l.cacheCols.shape[1], l.outC])
  matmul(gWmat, colsT, g2d)
  let ks = l.kH * l.kW
  for oc in 0..<l.outC:
    for c in 0..<l.inC:
      for kh in 0..<l.kH:
        for kw in 0..<l.kW:
          let rowIdx = c * ks + kh * l.kW + kw
          l.grads[0].basePtr[oc * l.inC * ks + c * ks + kh * l.kW + kw] +=
            gWmat.basePtr[rowIdx * l.outC + oc]
  for i in 0..<g2d.shape[0]:
    for j in 0..<g2d.shape[1]:
      l.grads[1].basePtr[j] += g2d.basePtr[i * g2d.shape[1] + j]
  let wm = weightMat(l.W)
  var wmT = empty([wm.shape[1], wm.shape[0]])
  transpose2D(wmT, wm)
  var gcols = zeros([g2d.shape[0], wm.shape[0]])
  matmul(gcols, g2d, wmT)
  col2im(gcols, N, l.inC, H, W, l.kH, l.kW, l.sH, l.sW, l.pH, l.pW, l.Ho, l.Wo)

# ============================================================ MaxPool2D
proc maxPool2d*(kH, kW: int, sH = -1, sW = -1, name = ""): MaxPoolLayer =
  let strideH = if sH < 0: kH else: sH
  let strideW = if sW < 0: kW else: sW
  MaxPoolLayer(name: name, training: true,
               kH: kH, kW: kW, sH: strideH, sW: strideW)

proc forwardMaxPool(l: MaxPoolLayer, x: Tensor): Tensor =
  let N = x.shape[0]; let C = x.shape[1]; let H = x.shape[2]; let W = x.shape[3]
  l.Ho = (H - l.kH) div l.sH + 1
  l.Wo = (W - l.kW) div l.sW + 1
  l.cacheX = x
  l.cacheArg = zeros([N, C, l.Ho, l.Wo])
  result = zeros([N, C, l.Ho, l.Wo])
  let px = x.basePtr; let pr = result.basePtr; let pa = l.cacheArg.basePtr
  for n in 0..<N:
    for c in 0..<C:
      for oh in 0..<l.Ho:
        for ow in 0..<l.Wo:
          var maxv: Scalar = -Inf
          var argIdx = 0
          for kh in 0..<l.kH:
            for kw in 0..<l.kW:
              let ih = oh * l.sH + kh
              let iw = ow * l.sW + kw
              let v = px[n*C*H*W + c*H*W + ih*W + iw]
              if v > maxv:
                maxv = v
                argIdx = ih * W + iw
          pr[n*C*l.Ho*l.Wo + c*l.Ho*l.Wo + oh*l.Wo + ow] = maxv
          pa[n*C*l.Ho*l.Wo + c*l.Ho*l.Wo + oh*l.Wo + ow] = Scalar(argIdx)

proc backwardMaxPool(l: MaxPoolLayer, gy: Tensor): Tensor =
  let N = l.cacheX.shape[0]; let C = l.cacheX.shape[1]
  let H = l.cacheX.shape[2]; let W = l.cacheX.shape[3]
  result = zeros([N, C, H, W])
  let pg = gy.basePtr; let pr = result.basePtr; let pa = l.cacheArg.basePtr
  for i in 0..<gy.numel:
    let argIdx = int(pa[i])
    let nc = i div (l.Ho * l.Wo)
    pr[nc * H * W + argIdx] += pg[i]

# ============================================================ Dispatcher (méthodes virtuelles —
# T12+ : overrides dans nn/transformer_*.nim ; branches T5 inchangées)
method forward*(l: Layer, x: Tensor): Tensor {.base.} =
  if l of DenseLayer: return forwardDense(DenseLayer(l), x)
  elif l of ConvLayer: return forwardConv(ConvLayer(l), x)
  elif l of MaxPoolLayer: return forwardMaxPool(MaxPoolLayer(l), x)
  elif l of FlattenLayer: return forwardFlatten(FlattenLayer(l), x)
  elif l of DropoutLayer: return forwardDropout(DropoutLayer(l), x)
  elif l of LayerNormLayer: return forwardLayerNorm(LayerNormLayer(l), x)
  elif l of ActivationLayer: return forwardAct(ActivationLayer(l), x)
  else: raise newException(ValueError, "forward: type non supporté")

method backward*(l: Layer, gy: Tensor): Tensor {.base.} =
  if l of DenseLayer: return backwardDense(DenseLayer(l), gy)
  elif l of ConvLayer: return backwardConv(ConvLayer(l), gy)
  elif l of MaxPoolLayer: return backwardMaxPool(MaxPoolLayer(l), gy)
  elif l of FlattenLayer: return backwardFlatten(FlattenLayer(l), gy)
  elif l of DropoutLayer: return backwardDropout(DropoutLayer(l), gy)
  elif l of LayerNormLayer: return backwardLayerNorm(LayerNormLayer(l), gy)
  elif l of ActivationLayer: return backwardAct(ActivationLayer(l), gy)
  else: raise newException(ValueError, "backward: type non supporté")

proc zeroLayerGrads*(l: Layer) =
  for g in l.grads:
    if g != nil: g.fill(0.0)

proc sgdStep*(l: Layer, lr: Scalar) =
  for i in 0..<l.params.len:
    axpy(l.params[i], l.grads[i], -lr)
