## Free-function metrics + interchangeable Metric objects for fit/evaluate.
import std/[math, strutils]
import ../core/tensor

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

proc resetAll*(metrics: openArray[Metric]) =
  for m in metrics: reset(m)

proc results*(metrics: openArray[Metric]): seq[(string, float32)] =
  for m in metrics: result.add((m.name, result(m)))
