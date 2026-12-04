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
