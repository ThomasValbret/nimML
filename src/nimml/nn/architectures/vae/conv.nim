## Autoencodeur / VAE convolutionnels (upsample nearest + Conv ; pas de ConvTranspose).
import std/math
import ../../../core/[alloc, tensor, autograd]
import ../../../data/rng
import ../../layer
import ../../model
import ../../layers/[convolution, flatten, linear, fusions]
import ../../layers/sequence_common
import ./elbo
import ./latent

type
  UpsampleNearest2d* = ref object of Layer
    ## Agrandissement ×2 spatial (NCHW) par voisin le plus proche.
    scale*: int
    cacheInShape: seq[int]

  ConvVaeCtx* = ref object of LayerCtx
    mu*, logvar*, z*, eps*: Tensor
    stemCtx*, downCtx*, flatCtx*: LayerCtx
    muCtx*, logvarCtx*: LayerCtx
    fcCtx*: LayerCtx
    up0Ctx*, conv0Ctx*, up1Ctx*, conv1Ctx*, outCtx*: LayerCtx
    featShape*: seq[int] ## [N,C,H,W] avant flatten

  ConvVae* = ref object of Layer
    ## VAE vision miniature : stem → down → flatten → μ/logvar → FC → upsample×2 → conv → …
    stem*: ConvBiasActLayer
    down*: ConvBiasActLayer
    flat*: FlattenLayer
    muHead*, logvarHead*: DenseLayer
    fc*: DenseLayer
    up0*, up1*: UpsampleNearest2d
    conv0*: ConvBiasActLayer
    conv1*: ConvBiasActLayer
    outConv*: ConvLayer
    latentDim*: int
    inC*, inH*, inW*: int
    midC*: int
    featH*, featW*: int
    beta*: Scalar
    freeBits*: Scalar
    reconKind*: ReconKind

proc upsampleNearest2d*(scale = 2; name = ""): UpsampleNearest2d =
  doAssert scale >= 2
  UpsampleNearest2d(name: name, training: true, scale: scale)

method forward*(l: UpsampleNearest2d; x: Tensor): Tensor =
  doAssert x.shape.len == 4, "upsampleNearest2d: NCHW"
  l.cacheInShape = x.shape
  let N = x.shape[0]
  let C = x.shape[1]
  let H = x.shape[2]
  let W = x.shape[3]
  let s = l.scale
  result = empty([N, C, H * s, W * s])
  let px = x.contiguous.basePtr
  let pr = result.basePtr
  let outHW = H * s * W * s
  for n in 0..<N:
    for c in 0..<C:
      let srcBase = (n * C + c) * H * W
      let dstBase = (n * C + c) * outHW
      for oh in 0..<(H * s):
        let ih = oh div s
        for ow in 0..<(W * s):
          let iw = ow div s
          pr[dstBase + oh * (W * s) + ow] = px[srcBase + ih * W + iw]

method backward*(l: UpsampleNearest2d; gy: Tensor): Tensor =
  let N = l.cacheInShape[0]
  let C = l.cacheInShape[1]
  let H = l.cacheInShape[2]
  let W = l.cacheInShape[3]
  let s = l.scale
  result = zeros([N, C, H, W])
  let pg = gy.contiguous.basePtr
  let pr = result.basePtr
  let outW = W * s
  let outHW = H * s * outW
  for n in 0..<N:
    for c in 0..<C:
      let srcBase = (n * C + c) * outHW
      let dstBase = (n * C + c) * H * W
      for oh in 0..<(H * s):
        let ih = oh div s
        for ow in 0..<outW:
          let iw = ow div s
          pr[dstBase + ih * W + iw] += pg[srcBase + oh * outW + ow]

proc syncTrain(v: ConvVae) =
  for ch in [Layer(v.stem), Layer(v.down), Layer(v.flat), Layer(v.muHead),
             Layer(v.logvarHead), Layer(v.fc), Layer(v.up0), Layer(v.conv0),
             Layer(v.up1), Layer(v.conv1), Layer(v.outConv)]:
    ch.training = v.training

proc convVae*(inC, inH, inW, latent: int;
              midC = 8;
              beta = 1.0'f32;
              freeBits = 0.0'f32;
              reconKind = rkMSE;
              name = "cvae"): ConvVae =
  ## Entrée [N,inC,inH,inW] avec inH,inW divisibles par 4.
  doAssert inH mod 4 == 0 and inW mod 4 == 0
  doAssert latent > 0 and midC > 0
  result = ConvVae(name: name, training: true, latentDim: latent,
                   inC: inC, inH: inH, inW: inW, midC: midC,
                   featH: inH div 4, featW: inW div 4,
                   beta: beta, freeBits: freeBits, reconKind: reconKind)
  result.stem = convBiasAct(inC, midC, 3, 3, 2, 2, 1, 1, faRelu,
                            name & "/stem", ckFused)
  result.down = convBiasAct(midC, midC * 2, 3, 3, 2, 2, 1, 1, faRelu,
                            name & "/down", ckFused)
  result.flat = flatten(name & "/fl")
  let flatF = midC * 2 * result.featH * result.featW
  result.muHead = dense(flatF, latent, name & "/mu")
  result.logvarHead = dense(flatF, latent, name & "/logvar")
  result.fc = dense(latent, flatF, name & "/fc")
  result.up0 = upsampleNearest2d(2, name & "/up0")
  result.conv0 = convBiasAct(midC * 2, midC, 3, 3, 1, 1, 1, 1, faRelu,
                             name & "/c0", ckFused)
  result.up1 = upsampleNearest2d(2, name & "/up1")
  result.conv1 = convBiasAct(midC, midC, 3, 3, 1, 1, 1, 1, faRelu,
                             name & "/c1", ckFused)
  result.outConv = conv2d(midC, inC, 3, 3, 1, 1, 1, 1, name & "/out", ckFused)
  for ch in [Layer(result.stem), Layer(result.down), Layer(result.flat),
             Layer(result.muHead), Layer(result.logvarHead), Layer(result.fc),
             Layer(result.up0), Layer(result.conv0), Layer(result.up1),
             Layer(result.conv1), Layer(result.outConv)]:
    attach(result, ch)

proc asModel*(v: ConvVae): Model =
  Model(layers: @[Layer(v)], name: v.name, graph: nil)

proc reshapeNCHW(t: Tensor; n, c, h, w: int): Tensor =
  ## Vue différentiable (Autograd) [N, C·H·W] → [N,C,H,W].
  reshape(t.contiguous, [n, c, h, w])

proc flattenNCHW(t: Tensor): Tensor =
  ## Vue différentiable [N,C,H,W] → [N, C·H·W].
  let n = t.shape[0]
  reshape(t.contiguous, [n, t.numel div n])

proc encode*(v: ConvVae; x: Tensor): tuple[mu, logvar: Tensor] =
  syncTrain(v)
  var h = forward(v.stem, x)
  h = forward(v.down, h)
  h = forward(v.flat, h)
  (forward(v.muHead, h), forward(v.logvarHead, h))

proc decode*(v: ConvVae; z: Tensor): Tensor =
  syncTrain(v)
  let n = z.shape[0]
  var h = forward(v.fc, z)
  h = reshapeNCHW(h, n, v.midC * 2, v.featH, v.featW)
  h = forward(v.up0, h)
  h = forward(v.conv0, h)
  h = forward(v.up1, h)
  h = forward(v.conv1, h)
  forward(v.outConv, h)

proc sample*(v: ConvVae; n: int; rng: Rng = nil): Tensor =
  decode(v, samplePrior([n, v.latentDim], rng))

proc forwardConvVae(v: ConvVae; x: Tensor; rng: Rng = nil): tuple[y: Tensor, ctx: LayerCtx] =
  syncTrain(v)
  let ctx = ConvVaeCtx()
  let s = forwardCtx(v.stem, x)
  ctx.stemCtx = s.ctx
  let d = forwardCtx(v.down, s.y)
  ctx.downCtx = d.ctx
  ctx.featShape = d.y.shape
  let f = forwardCtx(v.flat, d.y)
  ctx.flatCtx = f.ctx
  let muP = forwardCtx(v.muHead, f.y)
  let lvP = forwardCtx(v.logvarHead, f.y)
  ctx.mu = muP.y
  ctx.muCtx = muP.ctx
  ctx.logvar = lvP.y
  ctx.logvarCtx = lvP.ctx
  ctx.eps = samplePrior(ctx.mu.shape, rng)
  ctx.z = reparameterize(ctx.mu, ctx.logvar, eps = ctx.eps)
  let fcP = forwardCtx(v.fc, ctx.z)
  ctx.fcCtx = fcP.ctx
  let n = x.shape[0]
  var h = reshapeNCHW(fcP.y, n, v.midC * 2, v.featH, v.featW)
  let u0 = forwardCtx(v.up0, h)
  ctx.up0Ctx = u0.ctx
  let c0 = forwardCtx(v.conv0, u0.y)
  ctx.conv0Ctx = c0.ctx
  let u1 = forwardCtx(v.up1, c0.y)
  ctx.up1Ctx = u1.ctx
  let c1 = forwardCtx(v.conv1, u1.y)
  ctx.conv1Ctx = c1.ctx
  let o = forwardCtx(v.outConv, c1.y)
  ctx.outCtx = o.ctx
  (o.y, LayerCtx(ctx))

method forwardCtx*(v: ConvVae; x: Tensor): tuple[y: Tensor, ctx: LayerCtx] =
  forwardConvVae(v, x)

method forward*(v: ConvVae; x: Tensor): Tensor =
  let pair = forwardConvVae(v, x)
  stashRunCtx(v, pair.ctx)
  pair.y

method backwardCtx*(v: ConvVae; ctx: LayerCtx; gy: Tensor): Tensor =
  let c = ConvVaeCtx(ctx)
  var g = backwardCtx(v.outConv, c.outCtx, gy)
  g = backwardCtx(v.conv1, c.conv1Ctx, g)
  g = backwardCtx(v.up1, c.up1Ctx, g)
  g = backwardCtx(v.conv0, c.conv0Ctx, g)
  g = backwardCtx(v.up0, c.up0Ctx, g)
  # reshape NCHW → flat
  var gFlat = flattenNCHW(g)
  gFlat = backwardCtx(v.fc, c.fcCtx, gFlat)
  var gMu = empty(c.mu.shape)
  var gLv = empty(c.logvar.shape)
  let pg = gFlat.basePtr
  let pe = c.eps.basePtr
  let pl = c.logvar.basePtr
  for i in 0..<gFlat.numel:
    let std = Scalar(exp(0.5 * float64(pl[i])))
    gMu.basePtr[i] = pg[i]
    gLv.basePtr[i] = pg[i] * 0.5'f32 * std * pe[i]
  let ghMu = backwardCtx(v.muHead, c.muCtx, gMu)
  let ghLv = backwardCtx(v.logvarHead, c.logvarCtx, gLv)
  var gh = empty(ghMu.shape)
  for i in 0..<gh.numel:
    gh.basePtr[i] = ghMu.basePtr[i] + ghLv.basePtr[i]
  g = backwardCtx(v.flat, c.flatCtx, gh)
  g = backwardCtx(v.down, c.downCtx, g)
  backwardCtx(v.stem, c.stemCtx, g)

method backward*(v: ConvVae; gy: Tensor): Tensor =
  backwardCtx(v, takeRunCtx(v), gy)

proc bindVaeAutograd*(v: ConvVae) =
  bindAutograd(Layer(v))
  for ch in [Layer(v.stem), Layer(v.down), Layer(v.flat), Layer(v.muHead),
             Layer(v.logvarHead), Layer(v.fc), Layer(v.up0), Layer(v.conv0),
             Layer(v.up1), Layer(v.conv1), Layer(v.outConv)]:
    bindAutograd(ch)

proc computeVaeLoss*(v: ConvVae; x: Tensor;
                     beta = -1.0'f32; freeBits = -1.0'f32;
                     rng: Rng = nil): Tensor =
  ## ELBO via forward manuel + tenseurs ; Autograd si `bindVaeAutograd`.
  syncTrain(v)
  let b = if beta < 0: v.beta else: beta
  let fb = if freeBits < 0: v.freeBits else: freeBits
  if v.autogradBound:
    # Chemin Autograd : applyLayer sur sous-couches
    var h = applyLayer(v.stem, x)
    h = applyLayer(v.down, h)
    h = applyLayer(v.flat, h)
    let mu = applyLayer(v.muHead, h)
    let logvar = applyLayer(v.logvarHead, h)
    let z = reparameterize(mu, logvar, rng = rng)
    var d = applyLayer(v.fc, z)
    let n = x.shape[0]
    d = reshapeNCHW(d, n, v.midC * 2, v.featH, v.featW)
    # Upsample/conv n'ont pas tous forwardCtx migré — applyLayer utilise shim.
    d = applyLayer(v.up0, d)
    d = applyLayer(v.conv0, d)
    d = applyLayer(v.up1, d)
    d = applyLayer(v.conv1, d)
    let recon = applyLayer(v.outConv, d)
    return elboLoss(recon, x, mu, logvar, reconKind = v.reconKind,
                    beta = b, freeBits = fb)
  let pair = forwardConvVae(v, x, rng)
  let c = ConvVaeCtx(pair.ctx)
  elboLoss(pair.y, x, c.mu, c.logvar, reconKind = v.reconKind,
           beta = b, freeBits = fb)

proc trainVaeStep*(v: ConvVae; x: Tensor; lr: Scalar;
                   beta = -1.0'f32; freeBits = -1.0'f32;
                   rng: Rng = nil): float32 =
  if not v.autogradBound:
    bindVaeAutograd(v)
  zeroLayerGrads(v)
  let loss = computeVaeLoss(v, x, beta = beta, freeBits = freeBits, rng = rng)
  result = loss.basePtr[0]
  backward(loss)
  sgdStep(v, lr)

proc syntheticBlobs*(n, h, w: int; seed = 0'u64): Tensor =
  ## Images jouet [N,1,H,W] : blobs gaussiens (type MNIST synthétique).
  let rng = newRng(if seed == 0: 42'u64 else: seed)
  result = zeros([n, 1, h, w])
  for i in 0..<n:
    let cy = int(rng.nextBounded(uint32(h)))
    let cx = int(rng.nextBounded(uint32(w)))
    let sig = 1.2'f32 + 0.8'f32 * rng.nextF32()
    for y in 0..<h:
      for x in 0..<w:
        let dy = float32(y - cy)
        let dx = float32(x - cx)
        let v = Scalar(exp(-0.5 * float64((dy * dy + dx * dx) / (sig * sig))))
        result.basePtr[((i * h) + y) * w + x] = v
