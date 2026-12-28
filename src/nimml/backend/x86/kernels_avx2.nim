## Liaison Nim → noyaux C AVX2/FMA (TU isolée, audit M9).
## Non compilé hors x86 : le dispatch reste sur le scalaire.
import std/os
import ../../core/alloc

when defined(amd64) or defined(i386):
  const kernelPath = currentSourcePath().parentDir / "kernels_avx2.c"
  when defined(nimmlGemvComparison) and not defined(nimmlLot74Bench):
    {.compile(kernelPath, "-DNML_FREEZE_73").}
  elif defined(nimmlLot74Bench):
    {.compile(kernelPath, "-DNML_FREEZE_74").}
  else:
    {.compile: kernelPath.}

  proc nml_avx2_add_ps*(d, a, b: ptr UncheckedArray[Scalar]; n: int64) {.
    importc, cdecl.}
  proc nml_avx2_sub_ps*(d, a, b: ptr UncheckedArray[Scalar]; n: int64) {.
    importc, cdecl.}
  proc nml_avx2_mul_ps*(d, a, b: ptr UncheckedArray[Scalar]; n: int64) {.
    importc, cdecl.}
  proc nml_avx2_scale_ps*(d, a: ptr UncheckedArray[Scalar]; s: Scalar; n: int64) {.
    importc, cdecl.}
  proc nml_avx2_axpy_ps*(y, x: ptr UncheckedArray[Scalar]; a: Scalar; n: int64) {.
    importc, cdecl.}
  proc nml_avx2_sum_range_ps*(p: ptr UncheckedArray[Scalar]; n: int64): Scalar {.
    importc, cdecl.}
  proc nml_avx2_dot_range_ps*(a, b: ptr UncheckedArray[Scalar]; n: int64): Scalar {.
    importc, cdecl.}
  proc nml_avx2_exp_ps*(d, a: ptr UncheckedArray[Scalar]; n: int64) {.
    importc, cdecl.}
  proc nml_avx2_log_ps*(d, a: ptr UncheckedArray[Scalar]; n: int64) {.
    importc, cdecl.}
  proc nml_avx2_sigmoid_ps*(d, a: ptr UncheckedArray[Scalar]; n: int64) {.
    importc, cdecl.}
  proc nml_avx2_tanh_ps*(d, a: ptr UncheckedArray[Scalar]; n: int64) {.
    importc, cdecl.}
  proc nml_avx2_relu_ps*(d, a: ptr UncheckedArray[Scalar]; n: int64) {.
    importc, cdecl.}
  proc nml_avx2_add_bias_rows_ps*(y, bias: ptr UncheckedArray[Scalar];
                                  rows, cols: int64) {.importc, cdecl.}
  proc nml_avx2_add_bias_rows_grad_ps*(gb, gy: ptr UncheckedArray[Scalar];
                                       rows, cols: int64) {.importc, cdecl.}
  proc nml_avx2_sgd_mom_ps*(p, g, buf: ptr UncheckedArray[Scalar]; n: int64;
                            lr, momentum, wd: Scalar) {.importc, cdecl.}
  proc nml_avx2_rmsprop_ps*(p, g, v: ptr UncheckedArray[Scalar]; n: int64;
                            lr, alpha, eps, wd: Scalar) {.importc, cdecl.}
  proc nml_avx2_adam_ps*(p, g, m, v: ptr UncheckedArray[Scalar]; n: int64;
                         lr, b1, b2, eps, bc1, bc2, wd: Scalar;
                         decoupled: cint) {.importc, cdecl.}
  proc nml_avx2_micro8x8*(c: ptr UncheckedArray[Scalar]; ldc: int64;
                          ap, b: ptr UncheckedArray[Scalar];
                          ldb, kc: int64) {.importc, cdecl.}
