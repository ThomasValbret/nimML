## Micro-noyaux vectoriels via dispatch ISA runtime (audit M9).
## AVX2/FMA confinés à `backend/x86/kernels_avx2.c` ; repli scalaire portable.
import ../core/alloc
import ../backend/dispatch

export dispatch

type P* = ptr UncheckedArray[Scalar]

proc addPS*(d, a, b: P; n: int) = dispatchAddPS(d, a, b, n)
proc subPS*(d, a, b: P; n: int) = dispatchSubPS(d, a, b, n)
proc mulPS*(d, a, b: P; n: int) = dispatchMulPS(d, a, b, n)
proc scalePS*(d, a: P; s: Scalar; n: int) = dispatchScalePS(d, a, s, n)
proc axpyPS*(y, x: P; a: Scalar; n: int) = dispatchAxpyPS(y, x, a, n)
proc sumRangePS*(p: P; n: int): Scalar = dispatchSumRangePS(p, n)
proc dotRangePS*(a, b: P; n: int): Scalar = dispatchDotRangePS(a, b, n)
proc dotPS*(a, b: P; n: int): Scalar = dotRangePS(a, b, n)
proc expPS*(d, a: P; n: int) = dispatchExpPS(d, a, n)
proc logPS*(d, a: P; n: int) = dispatchLogPS(d, a, n)
proc sigmoidPS*(d, a: P; n: int) = dispatchSigmoidPS(d, a, n)
proc tanhPS*(d, a: P; n: int) = dispatchTanhPS(d, a, n)
proc reluPS*(d, a: P; n: int) = dispatchReluPS(d, a, n)

proc addBiasRowsPS*(y, bias: P; rows, cols: int) =
  dispatchAddBiasRowsPS(y, bias, rows, cols)

proc addBiasRowsGradPS*(gb, gy: P; rows, cols: int) =
  dispatchAddBiasRowsGradPS(gb, gy, rows, cols)

proc sgdMomPS*(p, g, buf: ptr UncheckedArray[Scalar]; n: int;
               lr, momentum, wd: Scalar) =
  dispatchSgdMomPS(p, g, buf, n, lr, momentum, wd)

proc rmspropPS*(p, g, v: ptr UncheckedArray[Scalar]; n: int;
                lr, alpha, eps, wd: Scalar) =
  dispatchRmspropPS(p, g, v, n, lr, alpha, eps, wd)

proc adamPS*(p, g, m, v: ptr UncheckedArray[Scalar]; n: int;
             lr, b1, b2, eps, bc1, bc2, wd: Scalar;
             decoupled: bool) =
  dispatchAdamPS(p, g, m, v, n, lr, b1, b2, eps, bc1, bc2, wd, decoupled)
