## Liaison INT8 / VNNI (x86).
import std/os

when defined(amd64) or defined(i386):
  const kernelPath = currentSourcePath().parentDir / "kernels_int8.c"
  {.compile: kernelPath.}

  proc nml_int8_gemv_f32*(y, x: ptr UncheckedArray[float32];
                          w: ptr UncheckedArray[int8];
                          scales, bias: ptr UncheckedArray[float32];
                          inF, outF: int64) {.importc, cdecl.}
  proc nml_vnni_gemv_u8i8*(y: ptr UncheckedArray[float32];
                           x_u8: ptr UncheckedArray[uint8];
                           w: ptr UncheckedArray[int8];
                           scales, bias: ptr UncheckedArray[float32];
                           inF, outF: int64; xScale: float32) {.importc, cdecl.}

  proc nml_int8_pair_f32*(y0,y1,x0,x1: ptr UncheckedArray[float32];
      w: ptr UncheckedArray[int8]; scales,bias: ptr UncheckedArray[float32];
      inF,outF: int64) {.importc, cdecl.}

  const avx2KernelPath = currentSourcePath().parentDir / "kernels_int8_avx2.c"
  {.compile: avx2KernelPath.}

  proc nml_avx2_int8_exact_f32*(y,x: ptr UncheckedArray[float32];
      w: ptr UncheckedArray[int8]; scales,bias: ptr UncheckedArray[float32];
      inF,outF: int64) {.importc, cdecl.}

  proc nml_avx2_int8_exact_pair_f32*(y0,y1,x0,x1: ptr UncheckedArray[float32];
      w: ptr UncheckedArray[int8]; scales,bias: ptr UncheckedArray[float32];
      inF,outF: int64) {.importc, cdecl.}


  proc nml_int8_quad_f32*(y0,y1,y2,y3,x0,x1,x2,x3: ptr UncheckedArray[float32];
      w: ptr UncheckedArray[int8]; scales,bias: ptr UncheckedArray[float32];
      inF,outF: int64) {.importc, cdecl.}
