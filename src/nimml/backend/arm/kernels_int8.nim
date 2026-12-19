## Liaison INT8 NEON (aarch64).
import std/os

when defined(arm64) or defined(aarch64):
  const kernelPath = currentSourcePath().parentDir / "kernels_int8.c"
  {.compile: kernelPath.}

  proc nml_neon_int8_gemv_f32*(y, x: ptr UncheckedArray[float32];
                               w: ptr UncheckedArray[int8];
                               scales, bias: ptr UncheckedArray[float32];
                               inF, outF: int64) {.importc, cdecl.}

  proc nml_neon_int8_pair_f32*(y0,y1,x0,x1: ptr UncheckedArray[float32];
      w: ptr UncheckedArray[int8]; scales,bias: ptr UncheckedArray[float32];
      inF,outF: int64) {.importc, cdecl.}
