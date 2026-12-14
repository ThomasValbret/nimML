## LoRA adapters on SeqLinear: y = Wx+b + (α/r)·(x A) B, with merge/save.
import std/[math, tables, os]
import ../../core/[alloc, tensor]
import ../../ops/gemm
import ../../io/safetensors
import ../layer
import ./sequence_common
import ./sequence_linear
import ../architectures/transformer/models

type
  LoraCtx* = ref object of LayerCtx
    savedX*: Tensor
    savedDown*: Tensor ## x @ A  [rows, rank]
    baseCtx*: LayerCtx

  LoraLinearLayer* = ref object of Layer
    base*: SeqLinearLayer
    rank*: int
    alpha*: Scalar
    scale*: Scalar
    freezeBase*: bool
    merged*: bool

proc wrapLora*(base: SeqLinearLayer, rank: int, alpha = 1.0'f32,
               freezeBase = true, name = "lora"): LoraLinearLayer =
  trCheck(base != nil and rank > 0 and rank <= min(base.inF, base.outF),
          "LoRA rank/base")
  trCheck(alpha > 0 and alpha < Inf, "LoRA alpha")
  trCheck(base.params.len >= 1 and base.params[0] != nil, "LoRA base weight")
  result = LoraLinearLayer(name: name, training: true, base: base, rank: rank,
                           alpha: alpha, scale: alpha / Scalar(rank),
                           freezeBase: freezeBase, merged: false)
  # A [in, r] ~ N(0, 1/√in); B [r, out] = 0 so ΔW starts at 0.
  let a = initWeight([base.inF, rank], base.inF, rank)
  let b = zeros([rank, base.outF])
  result.params = @[a, b]
  result.grads = @[zeros([base.inF, rank]), zeros([rank, base.outF])]

proc attachLoraHead*(m: LanguageModelLayer, rank: int, alpha = 1.0'f32,
                     freezeBase = true): LoraLinearLayer =
  ## Wrap the LM projection head with LoRA and register adapter params on `m`.
  trCheck(m != nil and m.head != nil, "language model head")
  trCheck(m.loraHead == nil, "LoRA head already attached")
  result = wrapLora(m.head, rank, alpha, freezeBase, "lmLora")
  m.loraHead = result
  attach(m, result)

proc forwardLoraCtx(l: LoraLinearLayer, x: Tensor): tuple[y: Tensor, ctx: LayerCtx] =
  trCheck(x.shape.len in {2,3} and x.shape[^1] == l.base.inF, "LoRA shape")
  l.base.training = l.training
  let basePair = forwardCtx(l.base, x)
  if l.merged:
    return (basePair.y, LayerCtx(LoraCtx(baseCtx: basePair.ctx)))
  let rows = x.numel div l.base.inF
  let xc = x.contiguous
  let x2 = xc.reshape([rows, l.base.inF])
  let down = zeros([rows, l.rank])
  matmul(down, x2, l.params[0])
  let delta2 = zeros([rows, l.base.outF])
  matmul(delta2, down, l.params[1])
  for i in 0..<delta2.numel:
    delta2.basePtr[i] *= l.scale
  var shape = x.shape
  shape[^1] = l.base.outF
  let delta = delta2.reshape(shape)
  let y = trAdd(basePair.y, delta)
  var c = LoraCtx(baseCtx: basePair.ctx)
  if l.training:
    c.savedX = trCopy(xc)
    c.savedDown = down
  (y, LayerCtx(c))

proc backwardLoraCtx(l: LoraLinearLayer, ctx: LayerCtx, gy: Tensor): Tensor =
  let c = LoraCtx(ctx)
  if l.merged:
    return backwardCtx(l.base, c.baseCtx, gy)
  trCheck(c.savedX != nil and c.savedDown != nil,
          "LoRA backward without training forward")
  var expected = c.savedX.shape
  expected[^1] = l.base.outF
  trCheck(gy.shape == expected, "LoRA gradient shape")
  let rows = c.savedX.numel div l.base.inF
  let x2 = c.savedX.reshape([rows, l.base.inF])
  let gc = gy.contiguous
  let g2 = gc.reshape([rows, l.base.outF])
  # d(delta)/d(down) = gy * scale @ Bᵀ ; dB = downᵀ @ (gy*scale)
  var gScaled = empty([rows, l.base.outF])
  for i in 0..<g2.numel: gScaled.basePtr[i] = g2.basePtr[i] * l.scale
  let gDown = zeros([rows, l.rank])
  matmulBA(gDown, gScaled, l.params[1])
  let downT = c.savedDown.transpose.contiguous
  matmulAccum(l.grads[1], downT, gScaled)
  # dA = xᵀ @ gDown
  let xT = x2.transpose.contiguous
  matmulAccum(l.grads[0], xT, gDown)
  # dx from adapters: gDown @ Aᵀ
  let dxLora = zeros([rows, l.base.inF])
  matmulBA(dxLora, gDown, l.params[0])
  # Tied heads write into the shared embedding table — snapshot if frozen.
  var embSnap: Tensor = nil
  if l.freezeBase and l.base of TiedLmHeadLayer:
    embSnap = trCopy(TiedLmHeadLayer(l.base).embedding.grads[0])
  let dxBase = backwardCtx(l.base, c.baseCtx, gy)
  if l.freezeBase:
    for g in l.base.grads:
      if g != nil: g.fill(0)
    if embSnap != nil:
      TiedLmHeadLayer(l.base).embedding.grads[0].copyInto(embSnap)
  trAdd(dxBase, dxLora.reshape(c.savedX.shape))

method forwardCtx*(l: LoraLinearLayer, x: Tensor): tuple[y: Tensor, ctx: LayerCtx] =
  forwardLoraCtx(l, x)

method backwardCtx*(l: LoraLinearLayer, ctx: LayerCtx, gy: Tensor): Tensor =
  backwardLoraCtx(l, ctx, gy)

method forward*(l: LoraLinearLayer, x: Tensor): Tensor =
  let pair = forwardLoraCtx(l, x)
  stashRunCtx(l, pair.ctx)
  pair.y

method backward*(l: LoraLinearLayer, gy: Tensor): Tensor =
  backwardLoraCtx(l, takeRunCtx(l), gy)

proc mergeLora*(l: LoraLinearLayer) =
  ## Fold ΔW = (α/r)·A B into the base weight and clear adapters.
  ## Refuses tied LM heads: folding into E would also change token lookup.
  trCheck(not l.merged, "LoRA already merged")
  trCheck(not (l.base of TiedLmHeadLayer),
          "mergeLora on tied head would alter shared embeddings; keep adapters or untie")
  trCheck(l.base.params[0].shape == @[l.base.inF, l.base.outF], "base weight")
  var dW = zeros([l.base.inF, l.base.outF])
  matmul(dW, l.params[0], l.params[1])
  for i in 0..<dW.numel:
    l.base.params[0].basePtr[i] += l.scale * dW.basePtr[i]
  l.params[0].fill(0)
  l.params[1].fill(0)
  if l.grads[0] != nil: l.grads[0].fill(0)
  if l.grads[1] != nil: l.grads[1].fill(0)
  l.merged = true
  l.runCtx = nil

proc loraStateDict*(l: LoraLinearLayer): Table[string, Tensor] =
  result = initTable[string, Tensor]()
  result["lora_A"] = trCopy(l.params[0])
  result["lora_B"] = trCopy(l.params[1])

proc loadLoraStateDict*(l: LoraLinearLayer, tensors: Table[string, Tensor]) =
  trCheck(tensors.hasKey("lora_A") and tensors.hasKey("lora_B"), "LoRA keys")
  trCheck(tensors["lora_A"].shape == l.params[0].shape and
          tensors["lora_B"].shape == l.params[1].shape, "LoRA shapes")
  l.params[0].copyInto(tensors["lora_A"])
  l.params[1].copyInto(tensors["lora_B"])
  l.merged = false

proc saveLora*(l: LoraLinearLayer, path: string) =
  saveF32(path, l.loraStateDict())

proc loadLora*(l: LoraLinearLayer, path: string) =
  trCheck(fileExists(path), "LoRA checkpoint missing")
  loadLoraStateDict(l, loadF32(path))
