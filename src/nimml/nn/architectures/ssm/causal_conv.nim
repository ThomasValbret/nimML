## Convolution causale depthwise 1D courte (canal par canal).
## Entrée / sortie : [B, T, C] ; poids : [C, K].
## y[b,t,c] = Σ_k W[c,k] · x[b, t−k, c]  (x hors bornes = 0).
import ../../../core/[alloc, tensor]
import ../../../parallel/pool
import ../../layer
import ../../layers/sequence_common
import ../../layers/initialization

type
  CausalConv1dCtx* = ref object of LayerCtx
    x*: Tensor ## [B,T,C] contigu (training)

  CausalConv1dLayer* = ref object of Layer
    channels*: int
    kernel*: int

proc causalConv1d*(channels, kernel: int; name = "causalConv1d"): CausalConv1dLayer =
  trCheck(channels > 0 and kernel >= 1, "causalConv1d dims")
  result = CausalConv1dLayer(name: name, training: true,
                             channels: channels, kernel: kernel)
  result.params = @[paramInit([channels, kernel], "he")]
  result.grads = @[zeros([channels, kernel])]

proc causalConv1dForward*(
    y, x, w: Tensor; channels, kernel: int) =
  ## Forward pur (buffers préalloués / fournis).
  doAssert x.shape.len == 3 and y.shape == x.shape
  let B = x.shape[0]
  let T = x.shape[1]
  let C = x.shape[2]
  doAssert C == channels and w.shape == @[C, kernel]
  doAssert x.isContiguous and y.isContiguous and w.isContiguous
  let pX = x.basePtr
  let pY = y.basePtr
  let pW = w.basePtr
  let work=if sameBuffer(y,x) or sameBuffer(y,w): 0.0 else: float64(B)*float64(T)*float64(C)*float64(kernel)
  parallelForWork(B*T,work,proc(lo,hi:int) {.gcsafe.} =
    for task in lo..<hi:
      let bi=task div T; let t=task mod T
      for c in 0..<C:
        var acc = Scalar(0)
        for k in 0..<kernel:
          let tp = t - k
          if tp >= 0:
            acc += pW[c * kernel + k] * pX[(bi * T + tp) * C + c]
        pY[(bi * T + t) * C + c] = acc
  )

proc causalConv1dBackward*(
    gx, gw, gy, x, w: Tensor; channels, kernel: int) =
  ## Accumulе gx et gw. gx/gw préalloués (zéros ou accum).
  doAssert gy.shape.len == 3 and x.shape == gy.shape
  let B = gy.shape[0]
  let T = gy.shape[1]
  let C = gy.shape[2]
  doAssert C == channels and w.shape == @[C, kernel]
  doAssert gx.shape == x.shape and gw.shape == w.shape
  let pX = x.basePtr
  let pW = w.basePtr
  let pGy = gy.basePtr
  let pGx = gx.basePtr
  let pGw = gw.basePtr
  var independent=not sameBuffer(gx,gw) and gx.isContiguous and gw.isContiguous
  for input in [gy,x,w]:
    if sameBuffer(gx,input) or sameBuffer(gw,input): independent=false
  if not independent:
    for bi in 0..<B:
      for t in 0..<T:
        for c in 0..<C:
          let g = pGy[(bi * T + t) * C + c]
          for k in 0..<kernel:
            let tp = t - k
            if tp >= 0:
              let xi = (bi * T + tp) * C + c
              pGw[c * kernel + k] += g * pX[xi]
              pGx[xi] += g * pW[c * kernel + k]
    return
  parallelForWork(C,float64(B)*float64(T)*float64(C)*float64(kernel),
    proc(lo,hi:int) {.gcsafe.} =
      # A channel owns all gx and gw entries; each keeps batch/time order.
      for c in lo..<hi:
        for bi in 0..<B:
          for t in 0..<T:
            let g=pGy[(bi*T+t)*C+c]
            for k in 0..<kernel:
              let tp=t-k
              if tp>=0:
                let xi=(bi*T+tp)*C+c
                pGw[c*kernel+k]+=g*pX[xi]
                pGx[xi]+=g*pW[c*kernel+k]
  )

proc forwardCausalConvCtx(l: CausalConv1dLayer, x: Tensor):
    tuple[y: Tensor, ctx: LayerCtx] =
  seqShape(x, l.channels)
  let xc = x.contiguous
  let y = zeros(xc.shape)
  causalConv1dForward(y, xc, l.params[0], l.channels, l.kernel)
  let saved = if l.training: trCopy(xc) else: nil
  (y, LayerCtx(CausalConv1dCtx(x: saved)))

proc backwardCausalConvCtx(l: CausalConv1dLayer, ctx: LayerCtx,
                           gy: Tensor): Tensor =
  let c = CausalConv1dCtx(ctx)
  trCheck(c.x != nil, "causalConv backward without training forward")
  trCheck(gy.shape == c.x.shape, "causalConv gy shape")
  let gx = zeros(c.x.shape)
  let gc = gy.contiguous
  causalConv1dBackward(gx, l.grads[0], gc, c.x, l.params[0],
                        l.channels, l.kernel)
  gx

method forwardCtx*(l: CausalConv1dLayer, x: Tensor):
    tuple[y: Tensor, ctx: LayerCtx] =
  forwardCausalConvCtx(l, x)

method backwardCtx*(l: CausalConv1dLayer, ctx: LayerCtx, gy: Tensor): Tensor =
  backwardCausalConvCtx(l, ctx, gy)

method forward*(l: CausalConv1dLayer, x: Tensor): Tensor =
  let pair = forwardCausalConvCtx(l, x)
  stashRunCtx(l, pair.ctx)
  pair.y

method backward*(l: CausalConv1dLayer, gy: Tensor): Tensor =
  backwardCausalConvCtx(l, takeRunCtx(l), gy)
