## Liaison Nim → noyaux C NEON (TU isolée, aarch64 uniquement).
import std/os
import ../../core/alloc

when defined(arm64) or defined(aarch64):
  const kernelPath = currentSourcePath().parentDir / "kernels_neon.c"
  {.compile: kernelPath.}

  proc nml_neon_add_ps*(d, a, b: ptr UncheckedArray[Scalar]; n: int64) {.
    importc, cdecl.}
  proc nml_neon_sub_ps*(d, a, b: ptr UncheckedArray[Scalar]; n: int64) {.
    importc, cdecl.}
  proc nml_neon_mul_ps*(d, a, b: ptr UncheckedArray[Scalar]; n: int64) {.
    importc, cdecl.}
  proc nml_neon_scale_ps*(d, a: ptr UncheckedArray[Scalar]; s: Scalar; n: int64) {.
    importc, cdecl.}
  proc nml_neon_axpy_ps*(y, x: ptr UncheckedArray[Scalar]; a: Scalar; n: int64) {.
    importc, cdecl.}
  proc nml_neon_sum_range_ps*(p: ptr UncheckedArray[Scalar]; n: int64): Scalar {.
    importc, cdecl.}
  proc nml_neon_dot_range_ps*(a, b: ptr UncheckedArray[Scalar]; n: int64): Scalar {.
    importc, cdecl.}
  proc nml_neon_exp_ps*(d, a: ptr UncheckedArray[Scalar]; n: int64) {.
    importc, cdecl.}
  proc nml_neon_log_ps*(d, a: ptr UncheckedArray[Scalar]; n: int64) {.
    importc, cdecl.}
  proc nml_neon_sigmoid_ps*(d, a: ptr UncheckedArray[Scalar]; n: int64) {.
    importc, cdecl.}
  proc nml_neon_tanh_ps*(d, a: ptr UncheckedArray[Scalar]; n: int64) {.
    importc, cdecl.}
  proc nml_neon_relu_ps*(d, a: ptr UncheckedArray[Scalar]; n: int64) {.
    importc, cdecl.}
  proc nml_neon_add_bias_rows_ps*(y, bias: ptr UncheckedArray[Scalar];
                                  rows, cols: int64) {.importc, cdecl.}
  proc nml_neon_add_bias_rows_grad_ps*(gb, gy: ptr UncheckedArray[Scalar];
                                       rows, cols: int64) {.importc, cdecl.}
  proc nml_neon_sgd_mom_ps*(p, g, buf: ptr UncheckedArray[Scalar]; n: int64;
                            lr, momentum, wd: Scalar) {.importc, cdecl.}
  proc nml_neon_rmsprop_ps*(p, g, v: ptr UncheckedArray[Scalar]; n: int64;
                            lr, alpha, eps, wd: Scalar) {.importc, cdecl.}
  proc nml_neon_adam_ps*(p, g, m, v: ptr UncheckedArray[Scalar]; n: int64;
                         lr, b1, b2, eps, bc1, bc2, wd: Scalar;
                         decoupled: cint) {.importc, cdecl.}
  proc nml_neon_micro8x8*(c: ptr UncheckedArray[Scalar]; ldc: int64;
                          ap, b: ptr UncheckedArray[Scalar];
                          ldb, kc: int64) {.importc, cdecl.}
