## INT8/INT4 per-output-channel weight storage for eval/inference only.
import std/math
import ../core/[alloc, tensor]
import ../ops/nn_layers
import ../nn/transformer_ops

type QuantLinearLayer* = ref object of Layer
  inF*, outF*, bits*: int
  codes: seq[uint8]
  scales: seq[Scalar]
  bias: Tensor

proc quantizedLinear*(l: SeqLinearLayer, bits = 8): QuantLinearLayer =
  trCheck(bits in {4, 8}, "quantization bits")
  let n = l.params[0].numel
  result = QuantLinearLayer(name: "quantizedLinear", training: false,
    inF: l.inF, outF: l.outF, bits: bits, bias: trCopy(l.params[1]))
  result.codes = newSeq[uint8](if bits == 8: n else: (n + 1) div 2)
  result.scales = newSeq[Scalar](l.outF)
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
      let q = max(-qmax, min(qmax, int(round(v))))+qmax
      if bits == 8: result.codes[pos] = uint8(q)
      elif pos mod 2 == 0:
        result.codes[pos div 2] = result.codes[pos div 2] or uint8(q)
      else:
        result.codes[pos div 2] = result.codes[pos div 2] or (uint8(q) shl 4)

proc weightCode(l: QuantLinearLayer, i: int): int =
  if l.bits == 8: int(l.codes[i])-127
  elif i mod 2 == 0: int(l.codes[i div 2] and 0x0F'u8)-7
  else: int(l.codes[i div 2] shr 4)-7

method forward*(l: QuantLinearLayer, x: Tensor): Tensor =
  trCheck(not l.training and x.shape.len in {2, 3} and x.shape[^1] == l.inF,
          "quantized linear is eval only")
  let xc = x.contiguous
  let rows = x.numel div l.inF
  var sh = x.shape
  sh[^1] = l.outF
  result = empty(sh)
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
