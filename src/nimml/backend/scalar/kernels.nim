## Noyaux scalaires portables (repli M9 / oracle).
import std/math
import ../../core/alloc

type P = ptr UncheckedArray[Scalar]

proc scalarAddPS*(d, a, b: P; n: int) =
  for i in 0..<n: d[i] = a[i] + b[i]

proc scalarSubPS*(d, a, b: P; n: int) =
  for i in 0..<n: d[i] = a[i] - b[i]

proc scalarMulPS*(d, a, b: P; n: int) =
  for i in 0..<n: d[i] = a[i] * b[i]

proc scalarScalePS*(d, a: P; s: Scalar; n: int) =
  for i in 0..<n: d[i] = s * a[i]

proc scalarAxpyPS*(y, x: P; a: Scalar; n: int) =
  for i in 0..<n: y[i] += a * x[i]

proc scalarSumRangePS*(p: P; n: int): Scalar =
  var acc: Scalar = 0
  for i in 0..<n: acc += p[i]
  acc

proc scalarDotRangePS*(a, b: P; n: int): Scalar =
  var acc: Scalar = 0
  for i in 0..<n: acc += a[i] * b[i]
  acc

proc scalarExpPS*(d, a: P; n: int) =
  for i in 0..<n: d[i] = exp(a[i])

proc scalarLogPS*(d, a: P; n: int) =
  for i in 0..<n: d[i] = ln(a[i])

proc scalarSigmoidPS*(d, a: P; n: int) =
  for i in 0..<n: d[i] = 1'f32 / (1'f32 + exp(-a[i]))

proc scalarTanhPS*(d, a: P; n: int) =
  for i in 0..<n: d[i] = tanh(a[i])

proc scalarReluPS*(d, a: P; n: int) =
  for i in 0..<n: d[i] = max(a[i], 0'f32)

proc scalarAddBiasRowsPS*(y, bias: P; rows, cols: int) =
  for r in 0..<rows:
    for j in 0..<cols:
      y[r * cols + j] += bias[j]

proc scalarAddBiasRowsGradPS*(gb, gy: P; rows, cols: int) =
  for r in 0..<rows:
    for j in 0..<cols:
      gb[j] += gy[r * cols + j]

proc scalarSgdMomPS*(p, g, buf: P; n: int; lr, momentum, wd: Scalar) =
  for i in 0..<n:
    let gg = g[i] + wd * p[i]
    buf[i] = momentum * buf[i] + gg
    p[i] -= lr * buf[i]

proc scalarRmspropPS*(p, g, v: P; n: int; lr, alpha, eps, wd: Scalar) =
  for i in 0..<n:
    let gg = g[i] + wd * p[i]
    v[i] = alpha * v[i] + (1'f32 - alpha) * gg * gg
    p[i] -= lr * gg / (sqrt(v[i]) + eps)

proc scalarAdamPS*(p, g, m, v: P; n: int; lr, b1, b2, eps, bc1, bc2, wd: Scalar;
                   decoupled: bool) =
  for i in 0..<n:
    let gr = g[i] + (if not decoupled and wd != 0: wd * p[i] else: 0'f32)
    let mm = b1 * m[i] + (1'f32 - b1) * gr
    let vv = b2 * v[i] + (1'f32 - b2) * gr * gr
    m[i] = mm; v[i] = vv
    let upd = (mm / bc1) / (sqrt(vv / bc2) + eps)
    var par = p[i]
    if decoupled: par -= lr * wd * par
    p[i] = par - lr * upd

proc scalarMicro8x8*(c: P; ldc: int; ap, b: P; ldb, kc: int) =
  for k in 0..<kc:
    for r in 0..<8:
      let av = ap[k * 8 + r]
      for j in 0..<8:
        c[r * ldc + j] += av * b[k * ldb + j]
