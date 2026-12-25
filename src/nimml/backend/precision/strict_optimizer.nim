## Runtime-dispatched homogeneous strict optimizer kernels. No global
## architecture flags; unsupported CPUs/compilers retain the Nim oracle.
import ../dispatch

type StrictOptKernel* = proc(w,g,m,v: pointer; n: int64;
  mode,commit: cint; scale,divisor,lr,wd,momentum,b1,b2,eps,bc1,bc2: float64): cint
  {.cdecl,gcsafe,raises: [].}
type StrictOptDispatch* = object
  isa*: CpuIsa
  f32*, f64*: StrictOptKernel

when (defined(amd64) or defined(arm64) or defined(aarch64)) and
    (defined(gcc) or defined(clang)):
  import std/os
  const path = currentSourcePath().parentDir / "strict_optimizer.c"
  {.compile: path.}
  template declaration(name: untyped) =
    proc name(w,g,m,v: pointer; n: int64; mode,commit: cint;
      scale,divisor,lr,wd,momentum,b1,b2,eps,bc1,bc2: float64): cint
      {.importc,cdecl,gcsafe,raises: [].}
  when defined(amd64):
    declaration(nml_opt_avx2_f32)
    declaration(nml_opt_avx2_f64)
    declaration(nml_opt_avx512_f32)
    declaration(nml_opt_avx512_f64)
  else:
    declaration(nml_opt_neon_f32)
    declaration(nml_opt_neon_f64)

proc strictOptDispatch*(): StrictOptDispatch =
  when not defined(nimmlForceScalar):
    let isa = resolveForcedIsa(activeIsa())
    when defined(amd64) and (defined(gcc) or defined(clang)):
      if isa == isaAvx512Fma:
        return StrictOptDispatch(isa:isa,f32:nml_opt_avx512_f32,f64:nml_opt_avx512_f64)
      if isa == isaAvx2Fma:
        return StrictOptDispatch(isa:isa,f32:nml_opt_avx2_f32,f64:nml_opt_avx2_f64)
    when (defined(arm64) or defined(aarch64)) and (defined(gcc) or defined(clang)):
      if isa == isaNeon:
        return StrictOptDispatch(isa:isa,f32:nml_opt_neon_f32,f64:nml_opt_neon_f64)
  StrictOptDispatch(isa:isaScalar)
