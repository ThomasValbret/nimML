## T12 — projections, norms, activations, embeddings, positions, pooling.
import std/math
import ../core/[alloc, tensor]
import ../ops/[gemm, nn_layers]
import ../data/rng

proc trCheck*(ok: bool, msg: string) =
  if not ok: raise newException(ValueError, msg)

proc seqShape*(x: Tensor, d: int) =
  trCheck(x != nil and x.shape.len == 3, "expected [B,T,D]")
  trCheck(x.shape[0] > 0 and x.shape[1] > 0 and x.shape[2] == d,
          "invalid sequence shape")

proc trCopy*(x: Tensor): Tensor =
  result = empty(x.shape)
  result.copyInto(x)

proc trAdd*(a, b: Tensor): Tensor =
  trCheck(a.shape == b.shape, "residual shape mismatch")
  let ac = a.contiguous
  let bc = b.contiguous
  result = empty(a.shape)
  for i in 0..<a.numel:
    result.basePtr[i] = ac.basePtr[i] + bc.basePtr[i]

proc initWeight*(shape: openArray[int], fanIn, fanOut: int): Tensor =
  trCheck(fanIn > 0 and fanOut > 0, "invalid fan")
  result = empty(shape)
  let r = globalRng()
  let s = Scalar(sqrt(2.0 / (float64(fanIn) + float64(fanOut))))
  for i in 0..<result.numel:
    result.basePtr[i] = s * r.normal()

proc attach*(parent, child: Layer) =
  ## One owner per parameter; no implicit weight tying.
  for i, p in child.params:
    parent.params.add(p)
    parent.grads.add(child.grads[i])

type
  SeqLinearLayer* = ref object of Layer
    inF*, outF*: int
    saved: Tensor

proc seqLinear*(inF, outF: int, name = "seqLinear"): SeqLinearLayer =
  trCheck(inF > 0 and outF > 0, "invalid projection")
  result = SeqLinearLayer(name: name, training: true, inF: inF, outF: outF)
  result.params = @[initWeight([inF, outF], inF, outF), zeros([outF])]
  result.grads = @[zeros([inF, outF]), zeros([outF])]

method forward*(l: SeqLinearLayer, x: Tensor): Tensor =
  trCheck(x.shape.len in {2,3} and x.shape[^1] == l.inF, "linear shape")
  let rows = x.numel div l.inF
  trCheck(rows > 0, "empty projection")
  let xc = x.contiguous
  let x2 = xc.reshape([rows, l.inF])
  let y2 = zeros([rows, l.outF])
  matmul(y2, x2, l.params[0])
  for i in 0..<rows:
    for j in 0..<l.outF:
      y2.basePtr[i*l.outF+j] += l.params[1].basePtr[j]
  var shape = x.shape
  shape[^1] = l.outF
  result = y2.reshape(shape)
  l.saved = if l.training: trCopy(xc) else: nil

method backward*(l: SeqLinearLayer, gy: Tensor): Tensor =
  trCheck(l.saved != nil, "linear backward without training forward")
  var expected = l.saved.shape
  expected[^1] = l.outF
  trCheck(gy.shape == expected, "linear gradient shape")
  let rows = l.saved.numel div l.inF
  let x2 = l.saved.reshape([rows,l.inF])
  let gc = gy.contiguous
  let g2 = gc.reshape([rows,l.outF])
  let dx = zeros([rows,l.inF])
  matmulBA(dx, g2, l.params[0])
  let xt = x2.transpose.contiguous
  matmulAccum(l.grads[0], xt, g2)
  for i in 0..<rows:
    for j in 0..<l.outF:
      l.grads[1].basePtr[j] += g2.basePtr[i*l.outF+j]
  result = dx.reshape(l.saved.shape)
  l.saved = nil

type
  SeqNormKind* = enum snLayer, snRms
  SeqNormLayer* = ref object of Layer
    d*: int
    kind*: SeqNormKind
    eps*: float64
    savedZ, savedInv: Tensor

proc seqNorm*(d: int, kind = snLayer, eps = 1e-5,
              name = "seqNorm"): SeqNormLayer =
  trCheck(d > 0 and eps > 0 and eps < Inf, "invalid norm")
  result = SeqNormLayer(name: name, training: true, d: d, kind: kind, eps: eps)
  result.params = @[ones([d])]
  result.grads = @[zeros([d])]
  if kind == snLayer:
    result.params.add(zeros([d]))
    result.grads.add(zeros([d]))

method forward*(l: SeqNormLayer, x: Tensor): Tensor =
  trCheck(x.shape.len in {2,3} and x.shape[^1] == l.d, "norm shape")
  let xc = x.contiguous
  let rows = xc.numel div l.d
  let z = empty(x.shape)
  let iv = empty([rows])
  result = empty(x.shape)
  for r in 0..<rows:
    let base = r*l.d
    var mu, v: float64
    if l.kind == snLayer:
      for j in 0..<l.d: mu += float64(xc.basePtr[base+j])
      mu /= float64(l.d)
    for j in 0..<l.d:
      let a = float64(xc.basePtr[base+j]) - mu
      v += a*a
    let inv = 1.0 / sqrt(v/float64(l.d) + l.eps)
    iv.basePtr[r] = Scalar(inv)
    for j in 0..<l.d:
      let a = Scalar((float64(xc.basePtr[base+j])-mu)*inv)
      z.basePtr[base+j] = a
      result.basePtr[base+j] = a*l.params[0].basePtr[j]
      if l.kind == snLayer:
        result.basePtr[base+j] += l.params[1].basePtr[j]
  l.savedZ = if l.training: z else: nil
  l.savedInv = if l.training: iv else: nil

method backward*(l: SeqNormLayer, gy: Tensor): Tensor =
  trCheck(l.savedZ != nil and gy.shape == l.savedZ.shape, "norm cache")
  let gc = gy.contiguous
  let d = l.d
  result = empty(gy.shape)
  for r in 0..<(gy.numel div d):
    let base = r*d
    var sumH, sumHZ: float64
    for j in 0..<d:
      let g = gc.basePtr[base+j]
      let z = l.savedZ.basePtr[base+j]
      let h = float64(g)*float64(l.params[0].basePtr[j])
      sumH += h
      sumHZ += h*float64(z)
      l.grads[0].basePtr[j] += g*z
      if l.kind == snLayer: l.grads[1].basePtr[j] += g
    for j in 0..<d:
      let h = float64(gc.basePtr[base+j])*float64(l.params[0].basePtr[j])
      let z = float64(l.savedZ.basePtr[base+j])
      let meanH = if l.kind == snLayer: sumH/float64(d) else: 0.0
      result.basePtr[base+j] = Scalar(float64(l.savedInv.basePtr[r]) *
        (h - meanH - z*sumHZ/float64(d)))
  l.savedZ = nil
  l.savedInv = nil

type
  SeqActKind* = enum saRelu, saGelu, saSilu
  SeqActLayer* = ref object of Layer
    kind*: SeqActKind
    saved: Tensor

proc seqActivation*(kind: SeqActKind): SeqActLayer =
  SeqActLayer(name: "seqActivation", training: true, kind: kind)

proc logistic(x: float64): float64 =
  if x >= 0: 1.0/(1.0+exp(-x))
  else:
    let e = exp(x)
    e/(1.0+e)

proc actValue*(kind: SeqActKind, x: float64): float64 =
  case kind
  of saRelu: max(0.0,x)
  of saSilu: x*logistic(x)
  of saGelu:
    0.5*x*(1.0+tanh(sqrt(2.0/PI)*(x+0.044715*x*x*x)))

proc actDerivative*(kind: SeqActKind, x: float64): float64 =
  case kind
  of saRelu: (if x > 0: 1.0 else: 0.0)
  of saSilu:
    let s = logistic(x)
    s + x*s*(1.0-s)
  of saGelu:
    let a = sqrt(2.0/PI)
    let t = tanh(a*(x+0.044715*x*x*x))
    0.5*(1.0+t)+0.5*x*(1.0-t*t)*a*(1.0+3.0*0.044715*x*x)

method forward*(l: SeqActLayer, x: Tensor): Tensor =
  let xc = x.contiguous
  result = empty(x.shape)
  for i in 0..<x.numel:
    result.basePtr[i] = Scalar(actValue(l.kind,float64(xc.basePtr[i])))
  l.saved = if l.training: trCopy(xc) else: nil

method backward*(l: SeqActLayer, gy: Tensor): Tensor =
  trCheck(l.saved != nil and gy.shape == l.saved.shape, "activation cache")
  let gc = gy.contiguous
  result = empty(gy.shape)
  for i in 0..<gy.numel:
    result.basePtr[i] = gc.basePtr[i]*Scalar(actDerivative(l.kind,float64(l.saved.basePtr[i])))
  l.saved = nil

type SeqDropLayer* = ref object of Layer
  p*: float64
  mask: Tensor

proc seqDropout*(p = 0.0): SeqDropLayer =
  trCheck(p >= 0 and p < 1, "dropout probability")
  SeqDropLayer(name: "seqDropout", training: true, p: p)

method forward*(l: SeqDropLayer, x: Tensor): Tensor =
  result = trCopy(x)
  l.mask = nil
  if l.training:
    l.mask = ones(x.shape)
    let r = globalRng()
    for i in 0..<x.numel:
      if l.p > 0:
        l.mask.basePtr[i] = if float64(r.nextF32()) < l.p: 0.0'f32
                           else: Scalar(1.0/(1.0-l.p))
      result.basePtr[i] *= l.mask.basePtr[i]

method backward*(l: SeqDropLayer, gy: Tensor): Tensor =
  trCheck(l.mask != nil and gy.shape == l.mask.shape, "dropout cache")
  result = trCopy(gy)
  for i in 0..<gy.numel: result.basePtr[i] *= l.mask.basePtr[i]
  l.mask = nil

type TokenEmbeddingLayer* = ref object of Layer
  vocab*, d*: int
  padId*: int
  savedIds: seq[int]
  savedShape: seq[int]

proc tokenEmbedding*(vocab,d: int, padId = -1): TokenEmbeddingLayer =
  # Tensor float32 encodes integers exactly only up to 2^24.
  trCheck(vocab > 0 and vocab <= 16777216 and d > 0, "embedding dimensions")
  trCheck(padId >= -1 and padId < vocab, "padding id")
  result = TokenEmbeddingLayer(name: "tokenEmbedding", training: true,
                               vocab: vocab, d: d, padId: padId)
  result.params = @[initWeight([vocab,d],vocab,d)]
  result.grads = @[zeros([vocab,d])]
  if padId >= 0:
    for j in 0..<d: result.params[0].basePtr[padId*d+j] = 0

proc checkedToken*(v: Scalar, vocab: int): int =
  trCheck(v >= 0 and float64(v) < float64(vocab) and floor(float64(v)) == float64(v),
          "invalid token id")
  int(v)

method forward*(l: TokenEmbeddingLayer, x: Tensor): Tensor =
  trCheck(x.shape.len == 2 and x.numel > 0, "token ids [B,T]")
  let xc = x.contiguous
  result = zeros([x.shape[0],x.shape[1],l.d])
  l.savedIds.setLen(0)
  l.savedShape = @[]
  for i in 0..<x.numel:
    let id = checkedToken(xc.basePtr[i],l.vocab)
    if l.training: l.savedIds.add(id)
    if id != l.padId:
      for j in 0..<l.d:
        result.basePtr[i*l.d+j] = l.params[0].basePtr[id*l.d+j]
  if l.training: l.savedShape = x.shape

method backward*(l: TokenEmbeddingLayer, gy: Tensor): Tensor =
  trCheck(l.savedShape.len == 2 and gy.shape == @[l.savedShape[0],l.savedShape[1],l.d],
          "embedding gradient/cache")
  let gc = gy.contiguous
  for i,id in l.savedIds:
    if id != l.padId:
      for j in 0..<l.d:
        l.grads[0].basePtr[id*l.d+j] += gc.basePtr[i*l.d+j]
  result = zeros(l.savedShape) # discrete indices have no derivative
  l.savedIds.setLen(0)
  l.savedShape = @[]

type PositionKind* = enum pkSinusoidal, pkLearned, pkNone
type PositionLayer* = ref object of Layer
  d*, maxLen*: int
  kind*: PositionKind
  offset: int
  savedShape: seq[int]

proc positionLayer*(d,maxLen: int, kind = pkSinusoidal): PositionLayer =
  trCheck(d > 0 and maxLen > 0, "position dimensions")
  result = PositionLayer(name: "position", training: true, d: d,
                         maxLen: maxLen, kind: kind)
  if kind == pkLearned:
    result.params = @[initWeight([maxLen,d],d,d)]
    result.grads = @[zeros([maxLen,d])]

proc forwardAt*(l: PositionLayer, x: Tensor, offset: int): Tensor =
  seqShape(x,l.d)
  let t = x.shape[1]
  trCheck(offset >= 0 and offset <= l.maxLen-t, "position outside range")
  result = trCopy(x)
  for b in 0..<x.shape[0]:
    for i in 0..<t:
      for j in 0..<l.d:
        let a = float64(offset+i)/pow(10000.0,2.0*float64(j div 2)/float64(l.d))
        let p = case l.kind
          of pkNone: 0.0'f32
          of pkLearned: l.params[0].basePtr[(offset+i)*l.d+j]
          of pkSinusoidal: Scalar(if j mod 2 == 0: sin(a) else: cos(a))
        result.basePtr[(b*t+i)*l.d+j] += p
  l.offset = offset
  l.savedShape = if l.training: x.shape else: @[]

method forward*(l: PositionLayer, x: Tensor): Tensor = l.forwardAt(x,0)

method backward*(l: PositionLayer, gy: Tensor): Tensor =
  trCheck(l.savedShape.len == 3 and gy.shape == l.savedShape, "position cache")
  result = trCopy(gy)
  if l.kind == pkLearned:
    for b in 0..<gy.shape[0]:
      for i in 0..<gy.shape[1]:
        for j in 0..<l.d:
          l.grads[0].basePtr[(l.offset+i)*l.d+j] += result.basePtr[(b*gy.shape[1]+i)*l.d+j]
  l.savedShape = @[]

proc meanPool*(x: Tensor, lengths: openArray[int]): Tensor =
  trCheck(x.shape.len == 3 and lengths.len == x.shape[0], "pool shape")
  let xc = x.contiguous
  let bsz = x.shape[0]; let t = x.shape[1]; let d = x.shape[2]
  result = zeros([bsz,d])
  for b in 0..<bsz:
    trCheck(lengths[b] > 0 and lengths[b] <= t, "pool length")
    for j in 0..<d:
      var s = 0.0
      for i in 0..<lengths[b]: s += float64(xc.basePtr[(b*t+i)*d+j])
      result.basePtr[b*d+j] = Scalar(s/float64(lengths[b]))

proc meanPoolBackward*(gy: Tensor, t: int, lengths: openArray[int]): Tensor =
  trCheck(gy.shape.len == 2 and lengths.len == gy.shape[0], "pool gradient")
  let gc = gy.contiguous
  let d = gy.shape[1]
  result = zeros([gy.shape[0],t,d])
  for b in 0..<gy.shape[0]:
    trCheck(lengths[b] > 0 and lengths[b] <= t, "pool length")
    for i in 0..<lengths[b]:
      for j in 0..<d:
        result.basePtr[(b*t+i)*d+j] = gc.basePtr[b*d+j]/Scalar(lengths[b])
