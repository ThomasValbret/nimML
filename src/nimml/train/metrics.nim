## Free-function metrics + interchangeable Metric objects for fit/evaluate.
import std/[math, strutils]
import ../core/[alloc, tensor]

proc extractLabels*(y: Tensor, N: int): seq[int] =
  result = newSeq[int](N)
  let stride = y.numel div N
  for i in 0..<N: result[i] = int(y.basePtr[i * stride])

# ------------------------------------------------- accuracy
proc accuracy*(pred, yb: Tensor): float =
  let N = pred.shape[0]
  doAssert N > 0
  let C = if pred.shape.len == 2: pred.shape[1] else: 1
  let stride = yb.numel div N
  var ok = 0
  if C > 1:
    for i in 0..<N:
      var best = 0
      var bv = pred.basePtr[i * C]
      for j in 1..<C:
        let v = pred.basePtr[i * C + j]
        if v > bv: bv = v; best = j
      if best == int(yb.basePtr[i * stride]): inc ok
  else:
    for i in 0..<N:
      let p = (if pred.basePtr[i * C] >= 0.5: 1 else: 0)
      if p == int(yb.basePtr[i * stride]): inc ok
  float(ok) / float(N)

# ------------------------------------------------- confusion
proc confusionMatrix*(pred, yb: Tensor, nClasses: int): Tensor =
  doAssert pred.shape.len == 2 and pred.shape[1] == nClasses
  result = zeros([nClasses, nClasses])
  let N = pred.shape[0]
  let stride = yb.numel div N
  for i in 0..<N:
    var best = 0
    var bv = pred.basePtr[i * nClasses]
    for j in 1..<nClasses:
      let v = pred.basePtr[i * nClasses + j]
      if v > bv: bv = v; best = j
    let tk = int(yb.basePtr[i * stride])
    result.basePtr[tk * nClasses + best] += 1.0

proc printConfusion*(cm: Tensor) =
  let n = cm.shape[0]
  for i in 0..<n:
    var s = "  "
    for j in 0..<n:
      s &= align($int(cm.basePtr[i * n + j]), 6)
    echo "T", i, " │", s

# ------------------------------------------------- précision / rappel / f1 (binaire)
proc precisionRecallF1*(pred, yb: Tensor): (float, float, float) =
  let N = pred.shape[0]
  doAssert pred.shape.len == 2 and pred.shape[1] == 1
  var tp = 0
  var fp = 0
  var falseNeg = 0
  let stride = yb.numel div N
  for i in 0..<N:
    let p = if pred.basePtr[i] >= 0.5: 1 else: 0
    let t = int(yb.basePtr[i * stride])
    if p == 1 and t == 1: inc tp
    elif p == 1 and t == 0: inc fp
    elif p == 0 and t == 1: inc falseNeg
  let prec = float(tp) / max(1.0, float(tp + fp))
  let rec = float(tp) / max(1.0, float(tp + falseNeg))
  let f1 = if prec + rec > 0: 2.0 * prec * rec / (prec + rec) else: 0.0
  (prec, rec, f1)

# ------------------------------------------------- R²
proc r2score*(pred, yb: Tensor): float =
  doAssert pred.shape == yb.shape
  var mean: float64 = 0
  for i in 0..<yb.numel: mean += float64(yb.basePtr[i])
  mean /= float64(yb.numel)
  var ssTot: float64 = 0
  var ssRes: float64 = 0
  for i in 0..<yb.numel:
    let yi = float64(yb.basePtr[i])
    let pi = float64(pred.basePtr[i])
    ssTot += (yi - mean) * (yi - mean)
    ssRes += (yi - pi) * (yi - pi)
  if ssTot == 0.0:
    if ssRes == 0.0: 1.0 else: 0.0
  else:
    1.0 - ssRes / ssTot

# ------------------------------------------------- Metric objects
type
  Metric* = ref object of RootObj
    name*: string

method reset*(m: Metric) {.base.} =
  discard

method update*(m: Metric, pred, yb: Tensor, weight: int = 1) {.base.} =
  discard

method result*(m: Metric): float32 {.base.} =
  0.0'f32

type
  AccuracyMetric* = ref object of Metric
    correct: float64
    total: float64

proc metricAccuracy*(name = "accuracy"): AccuracyMetric =
  AccuracyMetric(name: name)

method reset*(m: AccuracyMetric) =
  m.correct = 0
  m.total = 0

method update*(m: AccuracyMetric, pred, yb: Tensor, weight: int = 1) =
  let n = if weight > 0: weight else: pred.shape[0]
  m.correct += accuracy(pred, yb) * float64(n)
  m.total += float64(n)

method result*(m: AccuracyMetric): float32 =
  if m.total <= 0: 0.0'f32 else: float32(m.correct / m.total)

type
  MeanMetric* = ref object of Metric
    ## Running mean of a scalar extracted by `score`.
    score*: proc(pred, yb: Tensor): float {.gcsafe.}
    sum: float64
    total: float64

proc metricMean*(name: string, score: proc(pred, yb: Tensor): float {.gcsafe.}): MeanMetric =
  MeanMetric(name: name, score: score)

method reset*(m: MeanMetric) =
  m.sum = 0
  m.total = 0

method update*(m: MeanMetric, pred, yb: Tensor, weight: int = 1) =
  let n = if weight > 0: weight else: pred.shape[0]
  m.sum += m.score(pred, yb) * float64(n)
  m.total += float64(n)

method result*(m: MeanMetric): float32 =
  if m.total <= 0: 0.0'f32 else: float32(m.sum / m.total)

proc metricR2*(name = "r2"): MeanMetric =
  metricMean(name, proc(pred, yb: Tensor): float {.gcsafe.} = r2score(pred, yb))

# ------------------------------------------------- précision jetons (LM)
proc tokenAccuracy*(pred, yb: Tensor; ignoreId = -100): float =
  ## Argmax sur logits `[B,T,V]` vs labels `[B,T]` (ignore `ignoreId`).
  doAssert pred.shape.len == 3 and yb.shape == @[pred.shape[0], pred.shape[1]],
           "tokenAccuracy shapes"
  let v = pred.shape[2]
  let z = pred.contiguous
  let y = yb.contiguous
  var ok = 0
  var n = 0
  for i in 0..<yb.numel:
    if y.basePtr[i] == Scalar(ignoreId): continue
    var best = 0
    var bv = z.basePtr[i * v]
    for j in 1..<v:
      let x = z.basePtr[i * v + j]
      if x > bv: bv = x; best = j
    if best == int(y.basePtr[i]): inc ok
    inc n
  if n == 0: 0.0 else: float(ok) / float(n)

type
  TokenAccuracyMetric* = ref object of Metric
    ignoreId*: int
    correct: float64
    total: float64

proc metricTokenAccuracy*(ignoreId = -100; name = "accuracy"): TokenAccuracyMetric =
  TokenAccuracyMetric(name: name, ignoreId: ignoreId)

method reset*(m: TokenAccuracyMetric) =
  m.correct = 0
  m.total = 0

method update*(m: TokenAccuracyMetric, pred, yb: Tensor, weight: int = 1) =
  let acc = tokenAccuracy(pred, yb, m.ignoreId)
  var nTok = 0
  let y = yb.contiguous
  for i in 0..<yb.numel:
    if y.basePtr[i] != Scalar(m.ignoreId): inc nTok
  let w = if nTok > 0: nTok else: (if weight > 0: weight else: 1)
  m.correct += acc * float64(w)
  m.total += float64(w)

method result*(m: TokenAccuracyMetric): float32 =
  if m.total <= 0: 0.0'f32 else: float32(m.correct / m.total)

# ------------------------------------------------- précision / rappel / F1 branchables (F-API3)
type
  PrfKind* = enum
    pkPrecision, pkRecall, pkF1

  BinaryPrfMetric* = ref object of Metric
    ## Accumulation binaire (seuil sur logit/proba scalaire).
    kind: PrfKind
    threshold*: float32
    tp, fp, fn: float64

proc prfFromCounts(tp, fp, fn: float64; kind: PrfKind): float32 =
  let prec = tp / max(1.0, tp + fp)
  let rec = tp / max(1.0, tp + fn)
  case kind
  of pkPrecision: float32(prec)
  of pkRecall: float32(rec)
  of pkF1:
    if prec + rec > 0: float32(2.0 * prec * rec / (prec + rec))
    else: 0.0'f32

proc metricPrecision*(name = "precision"; threshold = 0.5'f32): BinaryPrfMetric =
  BinaryPrfMetric(name: name, kind: pkPrecision, threshold: threshold)

proc metricRecall*(name = "recall"; threshold = 0.5'f32): BinaryPrfMetric =
  BinaryPrfMetric(name: name, kind: pkRecall, threshold: threshold)

proc metricF1*(name = "f1"; threshold = 0.5'f32): BinaryPrfMetric =
  BinaryPrfMetric(name: name, kind: pkF1, threshold: threshold)

method reset*(m: BinaryPrfMetric) =
  m.tp = 0
  m.fp = 0
  m.fn = 0

method update*(m: BinaryPrfMetric, pred, yb: Tensor, weight: int = 1) =
  ## `pred` `[N,1]` (ou `[N]`), labels binaires dans `yb`.
  doAssert pred.shape.len >= 1
  let N = pred.shape[0]
  let stride = yb.numel div N
  let c = if pred.shape.len == 2: pred.shape[1] else: 1
  doAssert c == 1, "metricPrecision/F1 binaire : une seule sortie"
  for i in 0..<N:
    let p = if pred.basePtr[i * c] >= m.threshold: 1 else: 0
    let t = int(yb.basePtr[i * stride])
    if p == 1 and t == 1: m.tp += 1.0
    elif p == 1 and t == 0: m.fp += 1.0
    elif p == 0 and t == 1: m.fn += 1.0

method result*(m: BinaryPrfMetric): float32 =
  prfFromCounts(m.tp, m.fp, m.fn, m.kind)

proc macroF1*(pred, yb: Tensor; nClasses: int): float =
  ## F1 macro one-vs-rest à partir de la matrice de confusion.
  let cm = confusionMatrix(pred, yb, nClasses)
  var sum = 0.0
  var used = 0
  for c in 0..<nClasses:
    var tp = float64(cm.basePtr[c * nClasses + c])
    var fp = 0.0
    var fn = 0.0
    for j in 0..<nClasses:
      if j != c:
        fp += float64(cm.basePtr[j * nClasses + c])
        fn += float64(cm.basePtr[c * nClasses + j])
    let prec = tp / max(1.0, tp + fp)
    let rec = tp / max(1.0, tp + fn)
    if tp + fp + fn > 0:
      if prec + rec > 0:
        sum += 2.0 * prec * rec / (prec + rec)
      inc used
  if used == 0: 0.0 else: sum / float(used)

type
  MacroF1Metric* = ref object of Metric
    nClasses*: int
    ## Confusion aplatie row-major (true × pred).
    counts: seq[float64]

proc metricMacroF1*(nClasses: int; name = "macro_f1"): MacroF1Metric =
  doAssert nClasses >= 2
  MacroF1Metric(name: name, nClasses: nClasses,
                counts: newSeq[float64](nClasses * nClasses))

method reset*(m: MacroF1Metric) =
  for i in 0..<m.counts.len: m.counts[i] = 0

method update*(m: MacroF1Metric, pred, yb: Tensor, weight: int = 1) =
  doAssert pred.shape.len == 2 and pred.shape[1] == m.nClasses
  let N = pred.shape[0]
  let stride = yb.numel div N
  let C = m.nClasses
  for i in 0..<N:
    var best = 0
    var bv = pred.basePtr[i * C]
    for j in 1..<C:
      let v = pred.basePtr[i * C + j]
      if v > bv: bv = v; best = j
    let tk = int(yb.basePtr[i * stride])
    doAssert tk >= 0 and tk < C
    m.counts[tk * C + best] += 1.0

method result*(m: MacroF1Metric): float32 =
  let C = m.nClasses
  var sum = 0.0
  var used = 0
  for c in 0..<C:
    var tp = m.counts[c * C + c]
    var fp = 0.0
    var fn = 0.0
    for j in 0..<C:
      if j != c:
        fp += m.counts[j * C + c]
        fn += m.counts[c * C + j]
    let prec = tp / max(1.0, tp + fp)
    let rec = tp / max(1.0, tp + fn)
    if tp + fp + fn > 0:
      if prec + rec > 0:
        sum += 2.0 * prec * rec / (prec + rec)
      inc used
  if used == 0: 0.0'f32 else: float32(sum / float(used))

proc resetAll*(metrics: openArray[Metric]) =
  for m in metrics: reset(m)

proc results*(metrics: openArray[Metric]): seq[(string, float32)] =
  for m in metrics: result.add((m.name, result(m)))
