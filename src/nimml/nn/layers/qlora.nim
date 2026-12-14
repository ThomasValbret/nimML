## QLoRA : base quantifiée gelée (INT4/INT8 par blocs) + adaptateurs F32.
## Déquantification par bloc puis GEMM existant (sans modifier `ops/gemm`).
## Le backward n'accumule que sur A/B ; la base reste figée.
import std/[math, tables, os]
import ../../core/[alloc, tensor]
import ../../ops/gemm
import ../../io/safetensors
import ../layer
import ./sequence_common
import ./sequence_linear
import ../architectures/transformer/models

type
  QLoraCtx* = ref object of LayerCtx
    savedX*: Tensor
    savedDown*: Tensor

  QLoraLinearLayer* = ref object of Layer
    inF*, outF*: int
    rank*: int
    bits*: int                 ## 4 ou 8
    blockSize*: int            ## éléments par échelle (défaut 64)
    alpha*: Scalar
    scale*: Scalar             ## α/r
    codes: seq[uint8]          ## poids quantifiés (layout [in, out] aplati)
    scales: seq[Scalar]        ## une échelle par bloc
    bias: Tensor

proc qloraStorageBytes*(l: QLoraLinearLayer): int =
  ## Octets persistants : codes + scales + biais + adaptateurs F32.
  l.codes.len + (l.scales.len + l.bias.numel + l.params[0].numel +
                 l.params[1].numel) * sizeof(Scalar)

proc qloraFloatBaseBytes*(inF, outF: int): int =
  (inF * outF + outF) * sizeof(Scalar)

proc packCode(bits, q, pos: int; codes: var seq[uint8]) =
  if bits == 8:
    codes[pos] = uint8(q)
  elif pos mod 2 == 0:
    codes[pos div 2] = codes[pos div 2] or uint8(q)
  else:
    codes[pos div 2] = codes[pos div 2] or (uint8(q) shl 4)

proc unpackCode(bits, pos: int; codes: seq[uint8]): int =
  if bits == 8: int(codes[pos])
  elif pos mod 2 == 0: int(codes[pos div 2] and 0x0F'u8)
  else: int(codes[pos div 2] shr 4)

proc quantizeWeightBlocks(w: Tensor; bits, blockSize: int):
                          tuple[codes: seq[uint8], scales: seq[Scalar]] =
  trCheck(w.shape.len == 2, "poids QLoRA")
  let n = w.numel
  trCheck(blockSize > 0 and n > 0, "blockSize QLoRA")
  let qmax = if bits == 8: 127 else: 7
  let nBlocks = (n + blockSize - 1) div blockSize
  result.scales = newSeq[Scalar](nBlocks)
  result.codes = newSeq[uint8](if bits == 8: n else: (n + 1) div 2)
  let wp = w.contiguous.basePtr
  for b in 0..<nBlocks:
    let lo = b * blockSize
    let hi = min(n, lo + blockSize)
    var mx = 0.0
    for i in lo..<hi:
      let v = float64(wp[i])
      trCheck(v > -Inf and v < Inf, "poids non fini")
      mx = max(mx, abs(v))
    let scale = if mx == 0.0: 1.0 else: max(mx / float64(qmax), 1e-38)
    result.scales[b] = Scalar(scale)
    for i in lo..<hi:
      let v = float64(wp[i]) / scale
      let q = max(-qmax, min(qmax, int(round(v)))) + qmax
      packCode(bits, q, i, result.codes)

proc dequantCode(l: QLoraLinearLayer; pos: int): Scalar {.inline.} =
  let qmax = if l.bits == 8: 127 else: 7
  let q = unpackCode(l.bits, pos, l.codes) - qmax
  let b = pos div l.blockSize
  Scalar(float64(q) * float64(l.scales[b]))

proc matmulDequantBlocks(y: Tensor; x: Tensor; l: QLoraLinearLayer) =
  ## y[rows,out] = x[rows,in] @ W_dequant[in,out], W déquantifiée par blocs
  ## dans un tampon colonne puis GEMM existant (tuiles sur `out`).
  let rows = x.shape[0]
  let inF = l.inF
  let outF = l.outF
  ## Tampon de déquant pour un bloc de colonnes (évite W F32 complète).
  const colTile = 32
  var wTile = zeros([inF, colTile])
  var yTile = zeros([rows, colTile])
  var j = 0
  while j < outF:
    let jb = min(colTile, outF - j)
    ## Remplir wTile[:, 0..<jb]
    for c in 0..<jb:
      for i in 0..<inF:
        let pos = i * outF + (j + c)
        wTile.basePtr[i * colTile + c] = dequantCode(l, pos)
      for c2 in jb..<colTile:
        for i in 0..<inF:
          wTile.basePtr[i * colTile + c2] = 0
    ## yTile = x @ wTile[:,0..<jb] via sous-vues contiguës retaillées
    if jb == colTile:
      matmul(yTile, x, wTile)
      for r in 0..<rows:
        for c in 0..<jb:
          y.basePtr[r * outF + j + c] = yTile.basePtr[r * colTile + c]
    else:
      ## Petite tuile : produit direct (évite vue non contiguë).
      for r in 0..<rows:
        for c in 0..<jb:
          var s = 0.0
          for i in 0..<inF:
            s += float64(x.basePtr[r * inF + i]) *
                 float64(wTile.basePtr[i * colTile + c])
          y.basePtr[r * outF + j + c] = Scalar(s)
    j += jb

proc wrapQLora*(base: SeqLinearLayer; rank: int; bits = 4; blockSize = 64;
                alpha = 1.0'f32; name = "qlora"): QLoraLinearLayer =
  trCheck(base != nil and rank > 0 and rank <= min(base.inF, base.outF),
          "QLoRA rank/base")
  trCheck(bits in {4, 8}, "bits QLoRA")
  trCheck(blockSize > 0, "blockSize")
  trCheck(alpha > 0 and alpha < Inf, "alpha QLoRA")
  trCheck(base.params.len >= 2 and base.params[0] != nil, "poids base")
  let q = quantizeWeightBlocks(base.params[0], bits, blockSize)
  result = QLoraLinearLayer(name: name, training: true, inF: base.inF,
    outF: base.outF, rank: rank, bits: bits, blockSize: blockSize,
    alpha: alpha, scale: alpha / Scalar(rank), codes: q.codes, scales: q.scales,
    bias: trCopy(base.params[1]))
  let a = initWeight([base.inF, rank], base.inF, rank)
  let b = zeros([rank, base.outF])
  result.params = @[a, b]
  result.grads = @[zeros([base.inF, rank]), zeros([rank, base.outF])]

proc attachQLoraHead*(m: LanguageModelLayer; rank: int; bits = 4;
                      blockSize = 64; alpha = 1.0'f32): QLoraLinearLayer =
  trCheck(m != nil and m.head != nil, "tête LM")
  trCheck(m.loraHead == nil, "tête LoRA/QLoRA déjà attachée")
  result = wrapQLora(m.head, rank, bits, blockSize, alpha, "lmQLora")
  m.loraHead = result
  attach(m, result)

proc forwardQLoraCtx(l: QLoraLinearLayer; x: Tensor): tuple[y: Tensor, ctx: LayerCtx] =
  trCheck(x.shape.len in {2, 3} and x.shape[^1] == l.inF, "forme QLoRA")
  let rows = x.numel div l.inF
  let xc = x.contiguous
  let x2 = xc.reshape([rows, l.inF])
  let baseY2 = zeros([rows, l.outF])
  matmulDequantBlocks(baseY2, x2, l)
  addBiasRows(baseY2, l.bias)
  let down = zeros([rows, l.rank])
  matmul(down, x2, l.params[0])
  let delta2 = zeros([rows, l.outF])
  matmul(delta2, down, l.params[1])
  for i in 0..<delta2.numel:
    delta2.basePtr[i] *= l.scale
  for i in 0..<baseY2.numel:
    baseY2.basePtr[i] = baseY2.basePtr[i] + delta2.basePtr[i]
  var shape = x.shape
  shape[^1] = l.outF
  let y = baseY2.reshape(shape)
  var c = QLoraCtx()
  if l.training:
    c.savedX = trCopy(xc)
    c.savedDown = down
  (y, LayerCtx(c))

proc backwardQLoraCtx(l: QLoraLinearLayer; ctx: LayerCtx; gy: Tensor): Tensor =
  ## Gradients adaptateurs uniquement ; pas de grad sur codes/scales/biais base.
  let c = QLoraCtx(ctx)
  trCheck(c.savedX != nil and c.savedDown != nil, "QLoRA backward sans forward")
  var expected = c.savedX.shape
  expected[^1] = l.outF
  trCheck(gy.shape == expected, "gradient QLoRA")
  let rows = c.savedX.numel div l.inF
  let x2 = c.savedX.reshape([rows, l.inF])
  let g2 = gy.contiguous.reshape([rows, l.outF])
  var gScaled = empty([rows, l.outF])
  for i in 0..<g2.numel: gScaled.basePtr[i] = g2.basePtr[i] * l.scale
  let gDown = zeros([rows, l.rank])
  matmulBA(gDown, gScaled, l.params[1])
  let downT = c.savedDown.transpose.contiguous
  matmulAccum(l.grads[1], downT, gScaled)
  let xT = x2.transpose.contiguous
  matmulAccum(l.grads[0], xT, gDown)
  ## dx = gDown @ Aᵀ + gy @ W_dequantᵀ (base figée mais flux d'entrée)
  let dxLora = zeros([rows, l.inF])
  matmulBA(dxLora, gDown, l.params[0])
  ## Contribution de la base : gy @ Wᵀ via déquant par blocs (sans stocker W).
  let dxBase = zeros([rows, l.inF])
  const rowTile = 32
  var wT = zeros([l.outF, rowTile]) ## colonnes de Wᵀ = lignes de W
  var gTile = zeros([rows, rowTile])
  var i0 = 0
  while i0 < l.inF:
    let ib = min(rowTile, l.inF - i0)
    for col in 0..<ib:
      for o in 0..<l.outF:
        let pos = (i0 + col) * l.outF + o
        wT.basePtr[o * rowTile + col] = dequantCode(l, pos)
    if ib == rowTile:
      ## gTile = gy @ wT
      matmul(gTile, g2, wT)
      for r in 0..<rows:
        for col in 0..<ib:
          dxBase.basePtr[r * l.inF + i0 + col] = gTile.basePtr[r * rowTile + col]
    else:
      for r in 0..<rows:
        for col in 0..<ib:
          var s = 0.0
          for o in 0..<l.outF:
            s += float64(g2.basePtr[r * l.outF + o]) *
                 float64(wT.basePtr[o * rowTile + col])
          dxBase.basePtr[r * l.inF + i0 + col] = Scalar(s)
    i0 += ib
  for i in 0..<dxBase.numel:
    dxBase.basePtr[i] = dxBase.basePtr[i] + dxLora.basePtr[i]
  dxBase.reshape(c.savedX.shape)

method forwardCtx*(l: QLoraLinearLayer; x: Tensor): tuple[y: Tensor, ctx: LayerCtx] =
  forwardQLoraCtx(l, x)

method backwardCtx*(l: QLoraLinearLayer; ctx: LayerCtx; gy: Tensor): Tensor =
  backwardQLoraCtx(l, ctx, gy)

method forward*(l: QLoraLinearLayer; x: Tensor): Tensor =
  let pair = forwardQLoraCtx(l, x)
  stashRunCtx(l, pair.ctx)
  pair.y

method backward*(l: QLoraLinearLayer; gy: Tensor): Tensor =
  backwardQLoraCtx(l, takeRunCtx(l), gy)

proc qloraStateDict*(l: QLoraLinearLayer): Table[string, Tensor] =
  result = initTable[string, Tensor]()
  result["lora_A"] = trCopy(l.params[0])
  result["lora_B"] = trCopy(l.params[1])

proc loadQLoraStateDict*(l: QLoraLinearLayer; tensors: Table[string, Tensor]) =
  trCheck(tensors.hasKey("lora_A") and tensors.hasKey("lora_B"), "clés QLoRA")
  trCheck(tensors["lora_A"].shape == l.params[0].shape and
          tensors["lora_B"].shape == l.params[1].shape, "formes QLoRA")
  l.params[0].copyInto(tensors["lora_A"])
  l.params[1].copyInto(tensors["lora_B"])

proc saveQLora*(l: QLoraLinearLayer; path: string) =
  saveF32(path, l.qloraStateDict())

proc loadQLora*(l: QLoraLinearLayer; path: string) =
  trCheck(fileExists(path), "checkpoint QLoRA manquant")
  loadQLoraStateDict(l, loadF32(path))
