## INT8/INT4 per-output-channel weight storage for eval/inference only.
## INT8 : packing row-major + noyaux VNNI/NEON (dispatch matériel).
## Includes helpers to overlay QuantLinear onto a LanguageModelLayer (audit P6).
import std/math
import ../core/[alloc, tensor]
import ../ops/nn_layers
import ../nn/transformer_ops
import ../nn/[attention, transformer, transformer_models]
import ./cpu_features
when defined(amd64) or defined(i386):
  import ./x86/kernels_int8
when defined(arm64) or defined(aarch64):
  import ./arm/kernels_int8

type QuantLinearLayer* = ref object of Layer
  inF*, outF*, bits*: int
  codes*: seq[uint8]
  ## Packing INT8 signé [outF][inF] pour GEMV vectorisé (bits==8).
  packedI8*: seq[int8]
  scales*: seq[Scalar]
  bias*: Tensor

proc quantizedLinear*(l: SeqLinearLayer, bits = 8): QuantLinearLayer =
  trCheck(bits in {4, 8}, "quantization bits")
  let n = l.params[0].numel
  result = QuantLinearLayer(name: "quantizedLinear", training: false,
    inF: l.inF, outF: l.outF, bits: bits, bias: trCopy(l.params[1]))
  result.codes = newSeq[uint8](if bits == 8: n else: (n + 1) div 2)
  result.scales = newSeq[Scalar](l.outF)
  if bits == 8:
    result.packedI8 = newSeq[int8](n)
  let qmax = if bits == 8: 127 else: 7
  for j in 0..<l.outF:
    var mx = 0.0
    for i in 0..<l.inF:
      let v = float64(l.params[0].basePtr[i*l.outF+j])
      trCheck(v > -Inf and v < Inf, "non-finite weight")
      mx = max(mx, abs(v))
    let scale = if mx == 0: 1.0 else: max(mx/float64(qmax), 1e-38)
    result.scales[j] = Scalar(scale)
    for i in 0..<l.inF:
      let pos = i*l.outF+j
      let v = float64(l.params[0].basePtr[pos])/float64(result.scales[j])
      let q = max(-qmax, min(qmax, int(round(v))))
      if bits == 8:
        result.codes[pos] = uint8(q + qmax)
        result.packedI8[j * l.inF + i] = int8(q)
      elif pos mod 2 == 0:
        result.codes[pos div 2] = result.codes[pos div 2] or uint8(q + qmax)
      else:
        result.codes[pos div 2] = result.codes[pos div 2] or (uint8(q + qmax) shl 4)

proc weightCode(l: QuantLinearLayer, i: int): int =
  if l.bits == 8: int(l.codes[i])-127
  elif i mod 2 == 0: int(l.codes[i div 2] and 0x0F'u8)-7
  else: int(l.codes[i div 2] shr 4)-7

proc forwardInt8Fast(l: QuantLinearLayer; xRow, yRow: ptr UncheckedArray[Scalar]) =
  ## GEMV INT8 vectorisé (x86 AVX-512 / ARM NEON) ou repli scalaire.
  when defined(amd64) or defined(i386):
    if hardwareAvx512Fma() and l.packedI8.len == l.inF * l.outF:
      nml_int8_gemv_f32(yRow, xRow,
        cast[ptr UncheckedArray[int8]](addr l.packedI8[0]),
        cast[ptr UncheckedArray[Scalar]](addr l.scales[0]),
        l.bias.basePtr, l.inF.int64, l.outF.int64)
      return
  when defined(arm64) or defined(aarch64):
    if hardwareNeon() and l.packedI8.len == l.inF * l.outF:
      nml_neon_int8_gemv_f32(yRow, xRow,
        cast[ptr UncheckedArray[int8]](addr l.packedI8[0]),
        cast[ptr UncheckedArray[Scalar]](addr l.scales[0]),
        l.bias.basePtr, l.inF.int64, l.outF.int64)
      return
  for j in 0..<l.outF:
    var sum = 0.0
    let base = j * l.inF
    for i in 0..<l.inF:
      sum += float64(xRow[i]) * float64(l.packedI8[base + i])
    yRow[j] = Scalar(sum * float64(l.scales[j]) + float64(l.bias.basePtr[j]))

method forward*(l: QuantLinearLayer, x: Tensor): Tensor =
  trCheck(not l.training and x.shape.len in {2, 3} and x.shape[^1] == l.inF,
          "quantized linear is eval only")
  let xc = x.contiguous
  let rows = x.numel div l.inF
  var sh = x.shape
  sh[^1] = l.outF
  result = empty(sh)
  if l.bits == 8 and l.packedI8.len == l.inF * l.outF:
    for r in 0..<rows:
      forwardInt8Fast(l,
        cast[ptr UncheckedArray[Scalar]](addr xc.basePtr[r * l.inF]),
        cast[ptr UncheckedArray[Scalar]](addr result.basePtr[r * l.outF]))
    return
  for r in 0..<rows:
    for j in 0..<l.outF:
      var sum = 0.0
      for i in 0..<l.inF:
        sum += float64(xc.basePtr[r*l.inF+i])*float64(weightCode(l, i*l.outF+j))
      result.basePtr[r*l.outF+j] = Scalar(sum*float64(l.scales[j])+float64(l.bias.basePtr[j]))

method backward*(l: QuantLinearLayer, gy: Tensor): Tensor =
  raise newException(ValueError, "quantized projection is inference-only")

proc quantizedStorageBytes*(l: QuantLinearLayer): int =
  l.codes.len+(l.scales.len+l.bias.numel)*sizeof(Scalar)

proc asQuantLinear(l: Layer): QuantLinearLayer =
  if l == nil: return nil
  if l of QuantLinearLayer: return QuantLinearLayer(l)
  raise newException(ValueError, "expected QuantLinearLayer overlay")

proc enableAttentionQuant*(l: AttentionLayer, bits = 8) =
  ## Overlay INT4/INT8 projections; float weights remain for training restore.
  l.qQuant = quantizedLinear(l.qProj, bits)
  l.kQuant = quantizedLinear(l.kProj, bits)
  l.vQuant = quantizedLinear(l.vProj, bits)
  l.oQuant = quantizedLinear(l.oProj, bits)

proc disableAttentionQuant*(l: AttentionLayer) =
  l.qQuant = nil; l.kQuant = nil; l.vQuant = nil; l.oQuant = nil

proc enableFeedForwardQuant*(l: FeedForwardLayer, bits = 8) =
  l.upQuant = quantizedLinear(l.up, bits)
  l.downQuant = quantizedLinear(l.down, bits)
  if l.gate != nil:
    l.gateQuant = quantizedLinear(l.gate, bits)
  else:
    l.gateQuant = nil

proc disableFeedForwardQuant*(l: FeedForwardLayer) =
  l.upQuant = nil; l.gateQuant = nil; l.downQuant = nil

proc enableLanguageModelQuant*(m: LanguageModelLayer, bits = 8) =
  ## Switch LM eval path to QuantLinear for attention, FFN and LM head (P6).
  trCheck(bits in {4, 8}, "quantization bits")
  m.training = false
  for b in m.backbone.blocks:
    enableAttentionQuant(b.attn, bits)
    enableFeedForwardQuant(b.ff, bits)
  m.headQuant = quantizedLinear(m.head, bits)

proc disableLanguageModelQuant*(m: LanguageModelLayer) =
  for b in m.backbone.blocks:
    disableAttentionQuant(b.attn)
    disableFeedForwardQuant(b.ff)
  m.headQuant = nil

proc languageModelUsesQuant*(m: LanguageModelLayer): bool =
  if m.headQuant != nil: return true
  for b in m.backbone.blocks:
    if attentionUsesQuant(b.attn) or feedForwardUsesQuant(b.ff): return true
  false

proc seqLinearStorageBytes(l: SeqLinearLayer): int =
  (l.params[0].numel + l.params[1].numel) * sizeof(Scalar)

proc languageModelFloatLinearStorageBytes*(m: LanguageModelLayer): int =
  ## F32 storage of every SeqLinear used by the LM (attn + FFN + head).
  result = seqLinearStorageBytes(m.head)
  for b in m.backbone.blocks:
    let a = b.attn
    result += seqLinearStorageBytes(a.qProj) + seqLinearStorageBytes(a.kProj) +
              seqLinearStorageBytes(a.vProj) + seqLinearStorageBytes(a.oProj)
    result += seqLinearStorageBytes(b.ff.up) + seqLinearStorageBytes(b.ff.down)
    if b.ff.gate != nil: result += seqLinearStorageBytes(b.ff.gate)

proc languageModelQuantStorageBytes*(m: LanguageModelLayer): int =
  ## Storage of active QuantLinear overlays only (0 if quant disabled).
  if m.headQuant != nil:
    result += quantizedStorageBytes(asQuantLinear(m.headQuant))
  for b in m.backbone.blocks:
    let a = b.attn
    for q in [a.qQuant, a.kQuant, a.vQuant, a.oQuant]:
      if q != nil: result += quantizedStorageBytes(asQuantLinear(q))
    for q in [b.ff.upQuant, b.ff.gateQuant, b.ff.downQuant]:
      if q != nil: result += quantizedStorageBytes(asQuantLinear(q))
