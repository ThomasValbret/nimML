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
iterator confusionPairs(pred,yb:Tensor;nClasses:int):tuple[truth,guess:int] =
  if pred==nil or yb==nil or nClasses<=0 or pred.shape.len!=2 or
     pred.shape[1]!=nClasses or yb.shape.len<1 or yb.shape[0]!=pred.shape[0]:
    raise newException(ValueError,"confusion matrix: incompatible inputs")
  let n=pred.shape[0]
  if n>0:
    if yb.numel div n<1:
      raise newException(ValueError,"confusion matrix: missing labels")
    let stride=yb.numel div n
    let pred=pred.contiguous
    let yb=yb.contiguous
    for i in 0..<n:
      var best=0
      var bv=pred.basePtr[i*nClasses]
      for j in 1..<nClasses:
        let v=pred.basePtr[i*nClasses+j]
        if v>bv: bv=v; best=j
      let label=float64(yb.basePtr[i*stride])
      if classify(label) in {fcNan,fcInf,fcNegInf} or
         label<0 or label>=float64(nClasses) or label!=floor(label):
        raise newException(ValueError,"confusion matrix: invalid class label")
      yield (int(label),best)

proc confusionMatrix*(pred,yb:Tensor,nClasses:int):Tensor =
  if nClasses<=0: raise newException(ValueError,"confusion matrix: invalid class count")
  result=zeros([nClasses,nClasses])
  for (truth,guess) in confusionPairs(pred,yb,nClasses):
    result.basePtr[truth*nClasses+guess]+=1.0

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
type R2Stats = object
  n:int
  mean,m2,sse:float64

proc accumulate(s:var R2Stats;pred,yb:Tensor) =
  if pred==nil or yb==nil or pred.shape!=yb.shape:
    raise newException(ValueError,"r2: incompatible targets")
  let pred=pred.contiguous
  let yb=yb.contiguous
  for i in 0..<yb.numel:
    let y=float64(yb.basePtr[i])
    let e=y-float64(pred.basePtr[i])
    inc s.n
    let d=y-s.mean
    s.mean+=d/float64(s.n)
    s.m2+=d*(y-s.mean)
    s.sse+=e*e

proc r2Value(s:R2Stats):float =
  if s.n==0: 0.0
  elif s.m2<=0: (if s.sse==0: 1.0 else: 0.0)
  else: 1.0-s.sse/s.m2

proc r2score*(pred,yb:Tensor):float =
  var s:R2Stats
  s.accumulate(pred,yb)
  if s.n==0: raise newException(ValueError,"r2: empty tensors")
  r2Value(s)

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

type R2Metric* = ref object of MeanMetric
  ## Global score, not a weighted average of batch scores.
  stats:R2Stats

proc metricR2*(name="r2"): MeanMetric =
  # Keep the historical return type for source compatibility.
  R2Metric(name:name,score:proc(pred,yb:Tensor):float {.gcsafe.}=r2score(pred,yb))

method reset*(m:R2Metric) =
  m.stats=R2Stats()

method update*(m:R2Metric,pred,yb:Tensor,weight:int=1) =
  ## Every tensor element is one observation; generic batch weight is ignored.
  m.stats.accumulate(pred,yb)

method result*(m:R2Metric):float32 =
  float32(r2Value(m.stats))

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
  let C=m.nClasses
  for (truth,guess) in confusionPairs(pred,yb,C):
    m.counts[truth*C+guess]+=1.0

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
