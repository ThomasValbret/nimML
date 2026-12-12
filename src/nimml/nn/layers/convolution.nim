import std/math
import ../../core/[alloc,tensor,autograd]
import ../../data/rng
import ../../ops/[elementwise,gemm,linalg,functional]
import ../layer
import ./initialization

type
  ConvLayer* = ref object of Layer
    W*, b*: Tensor
    inC*, outC*, kH*, kW*, sH*, sW*, pH*, pW*, Ho*, Wo*: int
    cacheX, cacheCols: Tensor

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
  if inC <= 0 or outC <= 0 or kH <= 0 or kW <= 0 or sH <= 0 or sW <= 0 or pH < 0 or pW < 0:
    raise newException(ValueError,"invalid convolution dimensions")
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


method forward*(l: ConvLayer,x: Tensor): Tensor = forwardConv(l,x)
method backward*(l: ConvLayer,gy: Tensor): Tensor = backwardConv(l,gy)
