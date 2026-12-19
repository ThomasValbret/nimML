## Quantification des projections linéaires — deux modes explicites :
##
## 1. Réversible (`quantizeReversible` / `dequantizeRestore`) : overlays
##    QuantLinear INT4/INT8 par canal de sortie. Les poids Float32 et leurs
##    gradients restent alloués pour permettre un retour à l'entraînement.
##    Coût mémoire : stock F32 + codes/packed INT + scales/biais (≈ +25 % sur
##    les poids des projections, pas une économie).
##
## 2. Compact définitif (`freezeForInference` / `toCompactInference`) : livré
##    dans une PR suivante — libère F32/grads/opt ; pas de retour train.
##
## INT8 : packing row-major [out][in] + noyaux VNNI/NEON (dispatch matériel).
import std/math
import ../core/[alloc, tensor]
import ../parallel/pool
import ./dispatch
import ../ops/nn_layers
import ../nn/transformer_ops
import ../nn/[attention, transformer, transformer_models, model]
import ../optim/optimizer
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

proc quantizedDense*(l: DenseLayer, bits = 8): QuantLinearLayer =
  ## Même schéma per-canal que `quantizedLinear`, à partir d'une Dense.
  trCheck(bits in {4, 8}, "quantization bits")
  trCheck(l.W != nil and l.b != nil and l.W.shape.len == 2, "Dense weights")
  let inF = l.W.shape[0]
  let outF = l.W.shape[1]
  let n = l.W.numel
  result = QuantLinearLayer(name: "quantizedDense", training: false,
    inF: inF, outF: outF, bits: bits, bias: trCopy(l.b))
  result.codes = newSeq[uint8](if bits == 8: n else: (n + 1) div 2)
  result.scales = newSeq[Scalar](outF)
  if bits == 8:
    result.packedI8 = newSeq[int8](n)
  let qmax = if bits == 8: 127 else: 7
  let wp = l.W.contiguous.basePtr
  for j in 0..<outF:
    var mx = 0.0
    for i in 0..<inF:
      let v = float64(wp[i*outF+j])
      trCheck(v > -Inf and v < Inf, "non-finite weight")
      mx = max(mx, abs(v))
    let scale = if mx == 0: 1.0 else: max(mx/float64(qmax), 1e-38)
    result.scales[j] = Scalar(scale)
    for i in 0..<inF:
      let pos = i*outF+j
      let v = float64(wp[pos])/float64(result.scales[j])
      let q = max(-qmax, min(qmax, int(round(v))))
      if bits == 8:
        result.codes[pos] = uint8(q + qmax)
        result.packedI8[j * inF + i] = int8(q)
      elif pos mod 2 == 0:
        result.codes[pos div 2] = result.codes[pos div 2] or uint8(q + qmax)
      else:
        result.codes[pos div 2] = result.codes[pos div 2] or (uint8(q + qmax) shl 4)

const channelsPerTask = 32

proc forwardCodeRange(l: QuantLinearLayer; xRow, yRow, scales, bias: ptr UncheckedArray[Scalar];
                      first, last: int) =
  ## Codes are input-major; traverse neighboring channels rather than
  ## repeatedly striding through the packed matrix. Preserve each channel's
  ## original float64 summation order (including odd widths/nibble offsets).
  var sums: array[channelsPerTask, float64]
  let count = last-first
  for i in 0..<l.inF:
    let base = i*l.outF+first
    let x = float64(xRow[i])
    if l.bits == 8:
      for j in 0..<count:
        sums[j] += x*float64(int(l.codes[base+j])-127)
    else:
      var j = 0
      # Odd row strides can start on the high nibble.
      if (base and 1) != 0:
        sums[0] += x*float64(int(l.codes[base div 2] shr 4)-7)
        inc j
      while j+1 < count:
        let code = l.codes[(base+j) div 2]
        sums[j] += x*float64(int(code and 0x0F'u8)-7)
        sums[j+1] += x*float64(int(code shr 4)-7)
        j += 2
      if j < count:
        sums[j] += x*float64(int(l.codes[(base+j) div 2] and 0x0F'u8)-7)
  for j in 0..<count:
    yRow[first+j] = Scalar(sums[j]*float64(scales[first+j])+float64(bias[first+j]))

proc forwardCodePair(l: QuantLinearLayer; x0,x1,y0,y1,scales,bias: ptr UncheckedArray[Scalar];
                     first,last: int) =
  ## Decode each code once for two independent rows. Each row accumulates
  ## input channels in the same float64 order as forwardCodeRange.
  var sums0,sums1: array[channelsPerTask,float64]
  let count = last-first
  for i in 0..<l.inF:
    let base = i*l.outF+first
    let a = float64(x0[i]); let b = float64(x1[i])
    template addCode(j: int; code: float64) =
      let w = code
      sums0[j] += a*w
      sums1[j] += b*w
    if l.bits == 8:
      for j in 0..<count: addCode(j,float64(int(l.codes[base+j])-127))
    else:
      var j = 0
      if (base and 1) != 0:
        addCode(0,float64(int(l.codes[base div 2] shr 4)-7))
        inc j
      while j+1 < count:
        let code = l.codes[(base+j) div 2]
        addCode(j,float64(int(code and 0x0F'u8)-7))
        addCode(j+1,float64(int(code shr 4)-7))
        j += 2
      if j < count:
        addCode(j,float64(int(l.codes[(base+j) div 2] and 0x0F'u8)-7))
  for j in 0..<count:
    let scale = float64(scales[first+j]); let b = float64(bias[first+j])
    y0[first+j] = Scalar(sums0[j]*scale+b)
    y1[first+j] = Scalar(sums1[j]*scale+b)

proc forwardInt8Range(xRow, yRow: ptr UncheckedArray[Scalar];
                      packed: ptr UncheckedArray[int8];
                      scales, bias: ptr UncheckedArray[Scalar];
                      inF, first, last: int; useSimd, useAvx2Exact: bool) =
  ## Every output channel is independent; keep SIMD on each contiguous range.
  when defined(amd64) or defined(i386):
    if useAvx2Exact:
      nml_avx2_int8_exact_f32(offsetPtr(yRow,first),xRow,
        offsetPtr(packed,first*inF),offsetPtr(scales,first),offsetPtr(bias,first),
        inF.int64,(last-first).int64)
      return
    if useSimd:
      nml_int8_gemv_f32(offsetPtr(yRow, first), xRow,
        offsetPtr(packed, first * inF), offsetPtr(scales, first),
        offsetPtr(bias, first), inF.int64, (last-first).int64)
      return
  when defined(arm64) or defined(aarch64):
    if useSimd:
      nml_neon_int8_gemv_f32(offsetPtr(yRow, first), xRow,
        offsetPtr(packed, first * inF), offsetPtr(scales, first),
        offsetPtr(bias, first), inF.int64, (last-first).int64)
      return
  for j in first..<last:
    var sum = 0.0
    let base = j * inF
    for i in 0..<inF:
      sum += float64(xRow[i]) * float64(packed[base + i])
    yRow[j] = Scalar(sum * float64(scales[j]) + float64(bias[j]))

proc forwardInt8Pair(x0,x1,y0,y1: ptr UncheckedArray[Scalar];
                     packed: ptr UncheckedArray[int8];
                     scales,bias: ptr UncheckedArray[Scalar];
                     inF,first,last: int; useSimd, useAvx2Exact: bool) =
  when defined(amd64) or defined(i386):
    if useAvx2Exact:
      nml_avx2_int8_exact_pair_f32(offsetPtr(y0,first),offsetPtr(y1,first),x0,x1,
        offsetPtr(packed,first*inF),offsetPtr(scales,first),offsetPtr(bias,first),
        inF.int64,(last-first).int64)
      return
    if useSimd:
      nml_int8_pair_f32(offsetPtr(y0,first),offsetPtr(y1,first),x0,x1,
        offsetPtr(packed,first*inF),offsetPtr(scales,first),offsetPtr(bias,first),
        inF.int64,(last-first).int64)
      return
  when defined(arm64) or defined(aarch64):
    if useSimd:
      nml_neon_int8_pair_f32(offsetPtr(y0,first),offsetPtr(y1,first),x0,x1,
        offsetPtr(packed,first*inF),offsetPtr(scales,first),offsetPtr(bias,first),
        inF.int64,(last-first).int64)
      return
  for j in first..<last:
    var sum0,sum1 = 0.0
    let base = j*inF
    for i in 0..<inF:
      let w = float64(packed[base+i])
      sum0 += float64(x0[i])*w
      sum1 += float64(x1[i])*w
    y0[j] = Scalar(sum0*float64(scales[j])+float64(bias[j]))
    y1[j] = Scalar(sum1*float64(scales[j])+float64(bias[j]))

method forward*(l: QuantLinearLayer, x: Tensor): Tensor =
  trCheck(not l.training and x.shape.len in {2, 3} and x.shape[^1] == l.inF,
          "quantized linear is eval only")
  let xc = x.contiguous
  let inF = l.inF
  let outF = l.outF
  let rows = x.numel div inF
  var sh = x.shape
  sh[^1] = outF
  result = empty(sh)
  if rows == 0 or outF == 0: return
  let px = xc.basePtr
  let py = result.basePtr
  let ps = cast[ptr UncheckedArray[Scalar]](unsafeAddr l.scales[0])
  let pb = l.bias.basePtr
  let hasPacked = l.bits == 8 and l.packedI8.len == inF * outF
  let pw = if hasPacked:
    cast[ptr UncheckedArray[int8]](unsafeAddr l.packedI8[0])
  else: nil
  # The same selected backend is used for every worker and for the serial path.
  let isa = activeIsa()
  let useSimd = (isa == isaAvx512Fma and hardwareAvx512Fma()) or
                (isa == isaNeon and hardwareNeon())
  # Avoid the tiled AVX2 setup cost on small projections.
  let useAvx2Exact = hasPacked and isa == isaAvx2Fma and inF >= 128 and
    outF >= 128 and inF*outF >= 65536 and hardwareAvx2Fma()
  let tiles = (outF - 1) div channelsPerTask + 1
  # Pair only when there is enough projection work and enough tiles remain
  # to occupy the current pool. Singletons and tiny/skinny matrices keep
  # the previous row kernel. Packed SIMD needs larger matrices to amortize
  # the second row: keep the old SIMD path below 256x256. No persistent unpack.
  let pairRows = rows div 2 + rows mod 2
  let paired = rows >= 2 and inF >= 64 and outF >= 64 and
    pairRows*tiles >= parallelCapacity() and
    (not (hasPacked and useSimd) or (inF >= 256 and outF >= 256))
  # Four live activation rows must fit in L1 with room for weights/output.
  # Measured mono-thread gain for medium-width projections; retain established
  # pair kernel for wider inputs and multi-thread contexts (mixed benchmarks).
  when defined(amd64) or defined(i386):
    if paired and hasPacked and useSimd and isa == isaAvx512Fma and rows >= 4 and
        inF >= 768 and inF <= 1024 and outF >= 768 and parallelCapacity() == 1:
      for r in countup(0,rows-1,4):
        let count = min(4,rows-r)
        if count == 4:
          nml_int8_quad_f32(offsetPtr(py,r*outF),offsetPtr(py,(r+1)*outF),
            offsetPtr(py,(r+2)*outF),offsetPtr(py,(r+3)*outF),
            offsetPtr(px,r*inF),offsetPtr(px,(r+1)*inF),
            offsetPtr(px,(r+2)*inF),offsetPtr(px,(r+3)*inF),
            pw,ps,pb,inF.int64,outF.int64)
        else:
          if count >= 2:
            forwardInt8Pair(offsetPtr(px,r*inF),offsetPtr(px,(r+1)*inF),
              offsetPtr(py,r*outF),offsetPtr(py,(r+1)*outF),pw,ps,pb,
              inF,0,outF,true,false)
          if count mod 2 != 0:
            let tail = r+count-1
            forwardInt8Range(offsetPtr(px,tail*inF),offsetPtr(py,tail*outF),
              pw,ps,pb,inF,0,outF,true,false)
      return
  let rowTasks = if paired: pairRows else: rows
  parallelForWork(rowTasks * tiles, float64(rows)*float64(inF)*float64(outF),
    proc(t0, t1: int) {.gcsafe.} =
      for task in t0..<t1:
        let r = if paired: 2*(task div tiles) else: task div tiles
        let first = (task mod tiles) * channelsPerTask
        let last = min(outF, first + channelsPerTask)
        let xRow = offsetPtr(px, r * inF)
        let yRow = offsetPtr(py, r * outF)
        if paired and r+1 < rows:
          let x1 = offsetPtr(px,(r+1)*inF)
          let y1 = offsetPtr(py,(r+1)*outF)
          if hasPacked: forwardInt8Pair(xRow,x1,yRow,y1,pw,ps,pb,inF,first,last,useSimd,useAvx2Exact)
          else: forwardCodePair(l,xRow,x1,yRow,y1,ps,pb,first,last)
        elif hasPacked:
          forwardInt8Range(xRow,yRow,pw,ps,pb,inF,first,last,useSimd,useAvx2Exact)
        else:
          forwardCodeRange(l,xRow,yRow,ps,pb,first,last)
  )

method backward*(l: QuantLinearLayer, gy: Tensor): Tensor =
  raise newException(ValueError, "quantized projection is inference-only")

proc quantizedStorageBytes*(l: QuantLinearLayer): int =
  ## Octets des codes (+ packedI8 INT8) + scales + biais.
  result = l.codes.len + l.packedI8.len +
           (l.scales.len + l.bias.numel) * sizeof(Scalar)

proc toQuantLinear*(l: Layer): QuantLinearLayer =
  ## Cast sûr vers `QuantLinearLayer` (nil → nil).
  if l == nil: return nil
  if l of QuantLinearLayer: return QuantLinearLayer(l)
  raise newException(ValueError, "expected QuantLinearLayer overlay")

proc asQuantLinear(l: Layer): QuantLinearLayer {.inline.} = toQuantLinear(l)

proc quantLinearFromPacked*(inF, outF, bits: int; packedI8: seq[int8];
                            codes: seq[uint8]; scales: seq[Scalar];
                            bias: Tensor): QuantLinearLayer =
  ## Reconstruit un QuantLinear depuis stockage compact (sans poids F32 source).
  trCheck(bits in {4, 8}, "quantization bits")
  trCheck(inF > 0 and outF > 0, "quant dims")
  trCheck(scales.len == outF, "scales length")
  trCheck(bias != nil and bias.numel == outF, "bias shape")
  result = QuantLinearLayer(name: "quantizedLinear", training: false,
    inF: inF, outF: outF, bits: bits, bias: bias, scales: scales,
    codes: codes, packedI8: packedI8)
  if bits == 8:
    trCheck(packedI8.len == inF * outF or codes.len == inF * outF,
            "INT8 codes/packed length")
  else:
    trCheck(codes.len == (inF * outF + 1) div 2, "INT4 codes length")

# ---------------------------------------------------------------------------
# Quantification réversible (expérimentation) — conserve les poids F32
# ---------------------------------------------------------------------------

proc quantizeAttentionReversible*(l: AttentionLayer, bits = 8) =
  ## Overlay INT4/INT8 ; les projections F32 restent pour `dequantizeRestore`.
  ## Mémoire projections ≈ F32 + INT (+ scales/biais), pas une réduction.
  l.qQuant = quantizedLinear(l.qProj, bits)
  l.kQuant = quantizedLinear(l.kProj, bits)
  l.vQuant = quantizedLinear(l.vProj, bits)
  l.oQuant = quantizedLinear(l.oProj, bits)

proc dequantizeAttentionRestore*(l: AttentionLayer) =
  l.qQuant = nil; l.kQuant = nil; l.vQuant = nil; l.oQuant = nil

proc quantizeFeedForwardReversible*(l: FeedForwardLayer, bits = 8) =
  l.upQuant = quantizedLinear(l.up, bits)
  l.downQuant = quantizedLinear(l.down, bits)
  if l.gate != nil:
    l.gateQuant = quantizedLinear(l.gate, bits)
  else:
    l.gateQuant = nil

proc dequantizeFeedForwardRestore*(l: FeedForwardLayer) =
  l.upQuant = nil; l.gateQuant = nil; l.downQuant = nil

proc quantizeReversible*(m: LanguageModelLayer, bits = 8) =
  ## Active les overlays QuantLinear (attn + FFN + tête) sans libérer le F32.
  ## Pour une vraie économie mémoire, utiliser `freezeForInference`.
  trCheck(not m.compactInference,
          "compact inference model: quantizeReversible unavailable")
  trCheck(bits in {4, 8}, "quantization bits")
  trCheck(not m.tiedEmbeddings, "quantizeReversible: tied LM head unsupported")
  trCheck(m.loraHead == nil, "quantizeReversible: detach LoRA/QLoRA head first")
  for b in m.backbone.blocks: discard requireDenseFfn(b)
  m.training = false
  for b in m.backbone.blocks:
    quantizeAttentionReversible(b.attn, bits)
    quantizeFeedForwardReversible(requireDenseFfn(b), bits)
  m.headQuant = quantizedLinear(m.head, bits)

proc dequantizeRestore*(m: LanguageModelLayer) =
  ## Retire les overlays ; les poids F32 d'origine restent inchangés.
  trCheck(not m.compactInference,
          "compact inference model: training/backward unavailable")
  for b in m.backbone.blocks: discard requireDenseFfn(b)
  for b in m.backbone.blocks:
    dequantizeAttentionRestore(b.attn)
    dequantizeFeedForwardRestore(requireDenseFfn(b))
  m.headQuant = nil

## Alias historiques (compat) — préférer `quantizeReversible` / `dequantizeRestore`.
proc enableAttentionQuant*(l: AttentionLayer, bits = 8) {.inline.} =
  quantizeAttentionReversible(l, bits)

proc disableAttentionQuant*(l: AttentionLayer) {.inline.} =
  dequantizeAttentionRestore(l)

proc enableFeedForwardQuant*(l: FeedForwardLayer, bits = 8) {.inline.} =
  quantizeFeedForwardReversible(l, bits)

proc disableFeedForwardQuant*(l: FeedForwardLayer) {.inline.} =
  dequantizeFeedForwardRestore(l)

proc enableLanguageModelQuant*(m: LanguageModelLayer, bits = 8) {.inline.} =
  quantizeReversible(m, bits)

proc disableLanguageModelQuant*(m: LanguageModelLayer) {.inline.} =
  dequantizeRestore(m)

proc languageModelUsesQuant*(m: LanguageModelLayer): bool =
  if m.headQuant != nil: return true
  for b in m.backbone.blocks:
    let ff = denseFfn(b)
    if attentionUsesQuant(b.attn) or (ff != nil and feedForwardUsesQuant(ff)):
      return true
  false

proc seqLinearStorageBytes*(l: SeqLinearLayer): int =
  if l == nil or l.params.len < 2: return 0
  if l.params[0] == nil or l.params[1] == nil: return 0
  (l.params[0].numel + l.params[1].numel) * sizeof(Scalar)

proc seqLinearGradStorageBytes*(l: SeqLinearLayer): int =
  if l == nil or l.grads.len < 2: return 0
  result = 0
  for g in l.grads:
    if g != nil: result += g.numel * sizeof(Scalar)

proc languageModelFloatLinearStorageBytes*(m: LanguageModelLayer): int =
  ## F32 storage of every SeqLinear used by the LM (attn + FFN + head).
  result = seqLinearStorageBytes(m.head)
  for b in m.backbone.blocks:
    let a = b.attn
    result += seqLinearStorageBytes(a.qProj) + seqLinearStorageBytes(a.kProj) +
              seqLinearStorageBytes(a.vProj) + seqLinearStorageBytes(a.oProj)
    let ff = requireDenseFfn(b)
    result += seqLinearStorageBytes(ff.up) + seqLinearStorageBytes(ff.down)
    if ff.gate != nil: result += seqLinearStorageBytes(ff.gate)

proc languageModelFloatLinearGradStorageBytes*(m: LanguageModelLayer): int =
  ## Gradients F32 des mêmes projections (0 après freeze compact).
  result = seqLinearGradStorageBytes(m.head)
  for b in m.backbone.blocks:
    let a = b.attn
    result += seqLinearGradStorageBytes(a.qProj) + seqLinearGradStorageBytes(a.kProj) +
              seqLinearGradStorageBytes(a.vProj) + seqLinearGradStorageBytes(a.oProj)
    let ff = requireDenseFfn(b)
    result += seqLinearGradStorageBytes(ff.up) + seqLinearGradStorageBytes(ff.down)
    if ff.gate != nil: result += seqLinearGradStorageBytes(ff.gate)

proc languageModelQuantStorageBytes*(m: LanguageModelLayer): int =
  ## Storage of active QuantLinear overlays only (0 if quant disabled).
  if m.headQuant != nil:
    result += quantizedStorageBytes(asQuantLinear(m.headQuant))
  for b in m.backbone.blocks:
    let a = b.attn
    for q in [a.qQuant, a.kQuant, a.vQuant, a.oQuant]:
      if q != nil: result += quantizedStorageBytes(asQuantLinear(q))
    let ff = denseFfn(b)
    if ff != nil:
      for q in [ff.upQuant, ff.gateQuant, ff.downQuant]:
        if q != nil: result += quantizedStorageBytes(asQuantLinear(q))

proc languageModelProjectionStorageBytes*(m: LanguageModelLayer): int =
  ## Total projections actives : F32 restants + overlays quantifiés.
  languageModelFloatLinearStorageBytes(m) + languageModelQuantStorageBytes(m)

proc reversibleQuantMemoryOverheadRatio*(m: LanguageModelLayer): float64 =
  ## (F32 + quant) / F32 après `quantizeReversible` ; > 1.0 (surcoût, pas gain).
  let f = languageModelFloatLinearStorageBytes(m)
  if f == 0: return 0.0
  float64(languageModelProjectionStorageBytes(m)) / float64(f)

# ---------------------------------------------------------------------------
# Conversion définitive — libère F32 / grads ; inférence seule
# ---------------------------------------------------------------------------

proc dropDuplicateInt8Codes(q: QuantLinearLayer) =
  ## En compact INT8, `packedI8` suffit au forward vectorisé / scalaire.
  if q != nil and q.bits == 8 and q.packedI8.len == q.inF * q.outF:
    q.codes = @[]

proc compactQuantLinearInPlace(q: Layer) =
  if q == nil: return
  dropDuplicateInt8Codes(asQuantLinear(q))

proc rebuildAttentionParams(l: AttentionLayer) =
  l.params = @[]
  l.grads = @[]
  for ch in [Layer(l.qProj), Layer(l.kProj), Layer(l.vProj), Layer(l.oProj)]:
    attach(l, ch)

proc rebuildFeedForwardParams(l: FeedForwardLayer) =
  l.params = @[]
  l.grads = @[]
  attach(l, l.up)
  if l.gate != nil: attach(l, l.gate)
  attach(l, l.down)

proc rebuildBlockParams(b: TransformerBlockLayer) =
  b.params = @[]
  b.grads = @[]
  for ch in [Layer(b.attn), Layer(b.norm1), Layer(b.norm2),
             Layer(b.ff), Layer(b.drop1), Layer(b.drop2)]:
    attach(b, ch)

proc rebuildBackboneParams(m: TokenBackbone) =
  m.params = @[]
  m.grads = @[]
  attach(m, m.embedding)
  attach(m, m.position)
  for b in m.blocks: attach(m, b)
  attach(m, m.norm)

proc rebuildLanguageModelParams(m: LanguageModelLayer) =
  m.params = @[]
  m.grads = @[]
  attach(m, m.backbone)
  attach(m, m.head)
  if m.loraHead != nil: attach(m, m.loraHead)

proc freezeAttentionForInference*(l: AttentionLayer, bits = 8) =
  ## Quantifie si besoin, puis libère les SeqLinear F32 Q/K/V/O.
  if not attentionUsesQuant(l):
    quantizeAttentionReversible(l, bits)
  for q in [l.qQuant, l.kQuant, l.vQuant, l.oQuant]:
    compactQuantLinearInPlace(q)
  clearAttentionTrainState(l)
  clearSeqLinearTrainState(l.qProj)
  clearSeqLinearTrainState(l.kProj)
  clearSeqLinearTrainState(l.vProj)
  clearSeqLinearTrainState(l.oProj)
  rebuildAttentionParams(l)
  l.training = false

proc freezeFeedForwardForInference*(l: FeedForwardLayer, bits = 8) =
  if not feedForwardUsesQuant(l):
    quantizeFeedForwardReversible(l, bits)
  for q in [l.upQuant, l.gateQuant, l.downQuant]:
    compactQuantLinearInPlace(q)
  clearFeedForwardTrainState(l)
  clearSeqLinearTrainState(l.up)
  if l.gate != nil: clearSeqLinearTrainState(l.gate)
  clearSeqLinearTrainState(l.down)
  rebuildFeedForwardParams(l)
  l.training = false

proc languageModelIsCompact*(m: LanguageModelLayer): bool {.inline.} =
  m.compactInference

proc sealLanguageModelCompact*(m: LanguageModelLayer; opt: Optimizer = nil) =
  ## Libère les F32/grads des projections déjà overlayées et pose le flag compact.
  ## Prérequis : overlays QuantLinear présents sur attn/FFN/tête.
  trCheck(not m.tiedEmbeddings, "sealLanguageModelCompact: tied LM head unsupported")
  trCheck(m.loraHead == nil, "sealLanguageModelCompact: detach LoRA/QLoRA head first")
  trCheck(languageModelUsesQuant(m), "sealLanguageModelCompact: missing QuantLinear")
  if m.compactInference:
    return
  for b in m.backbone.blocks: discard requireDenseFfn(b)
  for b in m.backbone.blocks:
    freezeAttentionForInference(b.attn, 8)
    freezeFeedForwardForInference(requireDenseFfn(b), 8)
    rebuildBlockParams(b)
  if m.headQuant == nil:
    raise newException(ValueError, "sealLanguageModelCompact: missing headQuant")
  compactQuantLinearInPlace(m.headQuant)
  clearSeqLinearTrainState(m.head)
  rebuildBackboneParams(m.backbone)
  rebuildLanguageModelParams(m)
  m.training = false
  m.backbone.training = false
  m.compactInference = true
  if opt != nil:
    resetState(opt)

proc freezeForInference*(m: LanguageModelLayer; bits = 8; opt: Optimizer = nil) =
  ## Conversion définitive : overlays QuantLinear + libération F32/grads des
  ## projections (attn, FFN, tête). Les embeddings / normes restent F32.
  ## Si `opt` est fourni, ses moments sont vidés. Pas de retour entraînement.
  trCheck(bits in {4, 8}, "quantization bits")
  trCheck(not m.tiedEmbeddings, "freezeForInference: tied LM head unsupported")
  trCheck(m.loraHead == nil, "freezeForInference: detach LoRA/QLoRA head first")
  if m.compactInference:
    ## Idempotent si déjà compact et overlays présents.
    trCheck(languageModelUsesQuant(m), "compact model missing QuantLinear")
    return
  for b in m.backbone.blocks: discard requireDenseFfn(b)
  if not languageModelUsesQuant(m):
    quantizeReversible(m, bits)
  else:
    m.training = false
  if m.headQuant == nil:
    m.headQuant = quantizedLinear(m.head, bits)
  sealLanguageModelCompact(m, opt)

proc toCompactInference*(m: LanguageModelLayer; bits = 8; opt: Optimizer = nil) {.inline.} =
  ## Alias de `freezeForInference`.
  freezeForInference(m, bits, opt)

proc compactInferenceWeightRatio*(m: LanguageModelLayer; floatBaselineBytes: int): float64 =
  ## quant_bytes / floatBaselineBytes ; attendu ≲ 0.30 pour INT8 après freeze.
  if floatBaselineBytes <= 0: return 0.0
  float64(languageModelQuantStorageBytes(m)) / float64(floatBaselineBytes)

proc freezeDenseForInference*(d: DenseLayer; bits = 8): QuantLinearLayer =
  ## Remplace une Dense par QuantLinear compact (F32 libéré). À réinsérer dans
  ## `Model.layers` à la place de `d`.
  trCheck(d != nil and d.W != nil, "Dense weights")
  result = quantizedDense(d, bits)
  dropDuplicateInt8Codes(result)
  clearDenseTrainState(d)
  result.training = false

proc freezeModelDensesForInference*(m: Model; bits = 8) =
  ## Remplace chaque `DenseLayer` du Sequential par un `QuantLinearLayer` compact.
  for i in 0..<m.layers.len:
    if m.layers[i] of DenseLayer:
      m.layers[i] = freezeDenseForInference(DenseLayer(m.layers[i]), bits)
  eval(m)
