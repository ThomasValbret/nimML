## VAE / β-VAE MLP : encodeur → (μ, logvar) → reparam → décodeur.
## Caches d'exécution dans `VaeCtx` (un par forward) — jamais d'état durable sur la couche.
import std/math
import ../../../core/[alloc, tensor, autograd]
import ../../../data/rng
import ../../layer
import ../../model
import ../../layers/[dense_fused, linear]
import ../../layers/sequence_common
import ./elbo
import ./latent

type
  VaeCtx* = ref object of LayerCtx
    mu*, logvar*, z*, eps*: Tensor
    encCtxs*: seq[LayerCtx]
    muCtx*, logvarCtx*: LayerCtx
    decCtxs*: seq[LayerCtx]
    h*: Tensor ## features partagées avant les têtes μ / logvar

  MlpVae* = ref object of Layer
    encoder*: seq[Layer]
    muHead*, logvarHead*: DenseLayer
    decoder*: seq[Layer]
    latentDim*: int
    beta*: Scalar
    freeBits*: Scalar
    reconKind*: ReconKind

proc syncTrain(v: MlpVae) =
  for l in v.encoder: l.training = v.training
  v.muHead.training = v.training
  v.logvarHead.training = v.training
  for l in v.decoder: l.training = v.training

proc mlpVae*(inF, latent: int;
             hidden: openArray[int] = [128, 64];
             hiddenAct = daRelu;
             outAct = daNone;
             beta = 1.0'f32;
             freeBits = 0.0'f32;
             reconKind = rkMSE;
             name = "vae"): MlpVae =
  ## VAE MLP. `beta > 1` ⇒ β-VAE. Sortie de `forward` = reconstruction.
  doAssert inF > 0 and latent > 0
  result = MlpVae(name: name, training: true, latentDim: latent,
                  beta: beta, freeBits: freeBits, reconKind: reconKind,
                  encoder: @[], decoder: @[])
  var prev = inF
  for i, h in hidden:
    let layer = Layer(denseFused(prev, h, hiddenAct, name = name & "/enc" & $i))
    result.encoder.add(layer)
    attach(result, layer)
    prev = h
  result.muHead = dense(prev, latent, name = name & "/mu")
  result.logvarHead = dense(prev, latent, name = name & "/logvar")
  attach(result, result.muHead)
  attach(result, result.logvarHead)
  prev = latent
  for i in countdown(hidden.len - 1, 0):
    let h = hidden[i]
    let j = hidden.len - 1 - i
    let layer = Layer(denseFused(prev, h, hiddenAct, name = name & "/dec" & $j))
    result.decoder.add(layer)
    attach(result, layer)
    prev = h
  let outLayer =
    if outAct == daNone: Layer(dense(prev, inF, name = name & "/out"))
    else: Layer(denseFused(prev, inF, outAct, name = name & "/out"))
  result.decoder.add(outLayer)
  attach(result, outLayer)

proc betaVae*(inF, latent: int;
              hidden: openArray[int] = [128, 64];
              beta = 4.0'f32;
              freeBits = 0.0'f32;
              reconKind = rkMSE;
              name = "bvae"): MlpVae =
  mlpVae(inF, latent, hidden, daRelu, daNone, beta, freeBits, reconKind, name)

proc asModel*(v: MlpVae): Model =
  ## Enveloppe mono-couche pour `configure` / `params` / `forward(m, x)`.
  Model(layers: @[Layer(v)], name: v.name, graph: nil)

proc encodeFeatures(v: MlpVae; x: Tensor; ctxs: var seq[LayerCtx]): Tensor =
  result = x
  ctxs = newSeq[LayerCtx](v.encoder.len)
  for i, l in v.encoder:
    let pair = forwardCtx(l, result)
    result = pair.y
    ctxs[i] = pair.ctx

proc decodeFrom(v: MlpVae; z: Tensor; ctxs: var seq[LayerCtx]): Tensor =
  result = z
  ctxs = newSeq[LayerCtx](v.decoder.len)
  for i, l in v.decoder:
    let pair = forwardCtx(l, result)
    result = pair.y
    ctxs[i] = pair.ctx

proc encode*(v: MlpVae; x: Tensor): tuple[mu, logvar: Tensor] =
  ## Distribution approximative q(z|x) = N(μ, diag(exp(logvar))).
  syncTrain(v)
  var encCtxs: seq[LayerCtx]
  let h = encodeFeatures(v, x, encCtxs)
  discard encCtxs
  (forward(v.muHead, h), forward(v.logvarHead, h))

proc decode*(v: MlpVae; z: Tensor): Tensor =
  syncTrain(v)
  var decCtxs: seq[LayerCtx]
  result = decodeFrom(v, z, decCtxs)
  discard decCtxs

proc sample*(v: MlpVae; n: int; rng: Rng = nil): Tensor =
  ## Tirage z ~ N(0,I) puis décodage.
  doAssert n > 0
  decode(v, samplePrior([n, v.latentDim], rng))

proc interpolateEncode*(v: MlpVae; x0, x1: Tensor; t: Scalar): Tensor =
  ## Encode x0/x1 (μ), interpole dans le latent, décode.
  let (mu0, _) = encode(v, x0)
  let (mu1, _) = encode(v, x1)
  decode(v, interpolate(mu0, mu1, t))

proc forwardVaeCtx(v: MlpVae; x: Tensor; rng: Rng = nil): tuple[y: Tensor, ctx: LayerCtx] =
  syncTrain(v)
  let ctx = VaeCtx()
  ctx.h = encodeFeatures(v, x, ctx.encCtxs)
  let muPair = forwardCtx(v.muHead, ctx.h)
  let lvPair = forwardCtx(v.logvarHead, ctx.h)
  ctx.mu = muPair.y
  ctx.muCtx = muPair.ctx
  ctx.logvar = lvPair.y
  ctx.logvarCtx = lvPair.ctx
  ctx.eps = samplePrior(ctx.mu.shape, rng)
  ctx.z = reparameterize(ctx.mu, ctx.logvar, eps = ctx.eps)
  let y = decodeFrom(v, ctx.z, ctx.decCtxs)
  (y, LayerCtx(ctx))

method forwardCtx*(v: MlpVae; x: Tensor): tuple[y: Tensor, ctx: LayerCtx] =
  forwardVaeCtx(v, x)

method forward*(v: MlpVae; x: Tensor): Tensor =
  let pair = forwardVaeCtx(v, x)
  stashRunCtx(v, pair.ctx)
  pair.y

proc lastVaeCtx*(v: MlpVae): VaeCtx =
  ## Contexte du dernier `forward` manuel (nil après `takeRunCtx` / backward).
  if v.runCtx.isNil: return nil
  VaeCtx(v.runCtx)

method backwardCtx*(v: MlpVae; ctx: LayerCtx; gy: Tensor): Tensor =
  ## Grad reconstruction → décodeur → reparam → têtes → encodeur.
  ## (La KL est ajoutée dans `computeVaeLoss` / Autograd, pas ici.)
  let c = VaeCtx(ctx)
  var gz = gy
  for i in countdown(v.decoder.len - 1, 0):
    gz = backwardCtx(v.decoder[i], c.decCtxs[i], gz)
  var gMu = empty(c.mu.shape)
  var gLv = empty(c.logvar.shape)
  let pg = gz.basePtr
  let pe = c.eps.basePtr
  let pl = c.logvar.basePtr
  let pmu = gMu.basePtr
  let plv = gLv.basePtr
  for i in 0..<gz.numel:
    let std = Scalar(exp(0.5 * float64(pl[i])))
    pmu[i] = pg[i]
    plv[i] = pg[i] * 0.5'f32 * std * pe[i]
  let ghMu = backwardCtx(v.muHead, c.muCtx, gMu)
  let ghLv = backwardCtx(v.logvarHead, c.logvarCtx, gLv)
  var gh = empty(ghMu.shape)
  let pa = gh.basePtr
  let pb = ghMu.basePtr
  let pc = ghLv.basePtr
  for i in 0..<gh.numel:
    pa[i] = pb[i] + pc[i]
  result = gh
  for i in countdown(v.encoder.len - 1, 0):
    result = backwardCtx(v.encoder[i], c.encCtxs[i], result)

method backward*(v: MlpVae; gy: Tensor): Tensor =
  backwardCtx(v, takeRunCtx(v), gy)

proc bindVaeAutograd*(v: MlpVae) =
  ## Lie le VAE et toutes les sous-couches à Autograd.
  bindAutograd(Layer(v))
  for l in v.encoder: bindAutograd(l)
  bindAutograd(v.muHead)
  bindAutograd(v.logvarHead)
  for l in v.decoder: bindAutograd(l)

proc applyStack(layers: seq[Layer]; x: Tensor; bound: bool): Tensor =
  result = x
  for l in layers:
    if bound: result = applyLayer(l, result)
    else: result = forward(l, result)

proc computeVaeLoss*(v: MlpVae; x: Tensor;
                     reconKind = rkMSE;
                     beta = -1.0'f32;
                     freeBits = -1.0'f32;
                     rng: Rng = nil;
                     useStoredReconKind = true): Tensor =
  ## Forward + ELBO scalaire. Avec `bindVaeAutograd` : graphe Autograd complet.
  ## `beta`/`freeBits` < 0 ⇒ valeurs stockées sur `v`.
  ## Si `useStoredReconKind`, ignore `reconKind` et utilise `v.reconKind`.
  syncTrain(v)
  let b = if beta < 0: v.beta else: beta
  let fb = if freeBits < 0: v.freeBits else: freeBits
  let kind = if useStoredReconKind: v.reconKind else: reconKind
  let useBound = v.autogradBound
  let h = applyStack(v.encoder, x, useBound)
  let mu =
    if useBound: applyLayer(v.muHead, h) else: forward(v.muHead, h)
  let logvar =
    if useBound: applyLayer(v.logvarHead, h) else: forward(v.logvarHead, h)
  let z = reparameterize(mu, logvar, rng = rng)
  let recon = applyStack(v.decoder, z, useBound)
  elboLoss(recon, x, mu, logvar, reconKind = kind, beta = b, freeBits = fb)

proc trainVaeStep*(v: MlpVae; x: Tensor; lr: Scalar;
                   beta = -1.0'f32; freeBits = -1.0'f32;
                   rng: Rng = nil): float32 =
  ## Un pas SGD via Autograd + `computeVaeLoss`.
  if not v.autogradBound:
    bindVaeAutograd(v)
  zeroLayerGrads(v)
  let loss = computeVaeLoss(v, x, beta = beta, freeBits = freeBits, rng = rng)
  result = loss.basePtr[0]
  backward(loss)
  sgdStep(v, lr)
