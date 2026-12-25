## Isolated ISA-specific ordered contraction kernels. No global ISA flags.
## Contract: validated complete groups; writes finite lanes only; return
## successful lane bitset so caller can replay exceptional lanes exactly.
import ../dispatch

type
  OrderedKernel* = proc(dst, broadcast, lanes: pointer;
      k, broadcastStep, kStep, laneStep, dstStep: int64;
      add: cint): uint32 {.cdecl, gcsafe, raises: [].}
  OrderedMode* = enum orderedF64, orderedF32Product, orderedF64Product
  OrderedDispatch* = object
    kernel*: OrderedKernel
    isa*: CpuIsa
    lanes*: int

when (defined(amd64) or defined(arm64) or defined(aarch64)) and
    (defined(gcc) or defined(clang)):
  import std/os
  const path = currentSourcePath().parentDir / "ordered_contract.c"
  {.compile(path, "-ffp-contract=off -fno-fast-math").}
  template declaration(name: untyped) =
    proc name(dst, broadcast, lanes: pointer;
        k, broadcastStep, kStep, laneStep, dstStep: int64;
        add: cint): uint32 {.importc, cdecl, gcsafe, raises: [].}
  when defined(amd64):
    declaration(nml_ordered_avx2_f64)
    declaration(nml_ordered_avx2_f32)
    declaration(nml_ordered_avx2_wide)
    declaration(nml_ordered_avx512_f64)
    declaration(nml_ordered_avx512_f32)
    declaration(nml_ordered_avx512_wide)
  else:
    declaration(nml_ordered_neon_f64)
    declaration(nml_ordered_neon_f32)
    declaration(nml_ordered_neon_wide)

proc orderedDispatch*(mode: OrderedMode): OrderedDispatch =
  # Contexts normally resolve hardware before installing their TLS override.
  # Revalidate once per eligible operation, including raw TLS test overrides.
  # Never probe or dispatch inside K. Unsupported compilers remain scalar.
  when not defined(nimmlForceScalar):
    let isa = resolveForcedIsa(activeIsa())
    when defined(amd64) and (defined(gcc) or defined(clang)):
      if isa == isaAvx512Fma:
        return OrderedDispatch(isa:isa,lanes:8,kernel:
          (case mode
           of orderedF64: nml_ordered_avx512_f64
           of orderedF32Product: nml_ordered_avx512_f32
           of orderedF64Product: nml_ordered_avx512_wide))
      if isa == isaAvx2Fma:
        return OrderedDispatch(isa:isa,lanes:4,kernel:
          (case mode
           of orderedF64: nml_ordered_avx2_f64
           of orderedF32Product: nml_ordered_avx2_f32
           of orderedF64Product: nml_ordered_avx2_wide))
    when (defined(arm64) or defined(aarch64)) and (defined(gcc) or defined(clang)):
      if isa == isaNeon:
        return OrderedDispatch(isa:isa,lanes:2,kernel:
          (case mode
           of orderedF64: nml_ordered_neon_f64
           of orderedF32Product: nml_ordered_neon_f32
           of orderedF64Product: nml_ordered_neon_wide))
  OrderedDispatch(isa:isaScalar)

type
  StrictTileKernel* = proc(dst,broadcast,lanes: pointer;
      k,rs,bs,ks,ls,os,ol: int64; rows,add: cint): uint64 {.cdecl,gcsafe,raises: [].}
  StrictTileDispatch* = object
    kernel*: StrictTileKernel
    lanes*: int
    isa*: CpuIsa

when (defined(amd64) or defined(arm64) or defined(aarch64)) and
    (defined(gcc) or defined(clang)):
  template tileDeclaration(name: untyped) =
    proc name(dst,broadcast,lanes: pointer;
      k,rs,bs,ks,ls,os,ol: int64; rows,add: cint): uint64 {.importc,cdecl,gcsafe,raises: [].}
  when defined(amd64):
    tileDeclaration(nml_strict_avx2_f32)
    tileDeclaration(nml_strict_avx2_f64)
    tileDeclaration(nml_accurate_avx2_f32)
    tileDeclaration(nml_accurate_avx2_f64)
    tileDeclaration(nml_strict_avx512_f32)
    tileDeclaration(nml_strict_avx512_f64)
    tileDeclaration(nml_accurate_avx512_f32)
    tileDeclaration(nml_accurate_avx512_f64)
  else:
    tileDeclaration(nml_strict_neon_f32)
    tileDeclaration(nml_strict_neon_f64)
    tileDeclaration(nml_accurate_neon_f32)
    tileDeclaration(nml_accurate_neon_f64)

proc strictTileDispatch*(wide: bool; accurate=false): StrictTileDispatch =
  when not defined(nimmlForceScalar):
    let isa = resolveForcedIsa(activeIsa())
    when defined(amd64) and (defined(gcc) or defined(clang)):
      if isa == isaAvx512Fma:
        return StrictTileDispatch(isa:isa,lanes:(if wide or accurate: 8 else: 16),
          kernel:(if accurate:
                     (if wide:nml_accurate_avx512_f64 else:nml_accurate_avx512_f32)
                  else:
                     (if wide:nml_strict_avx512_f64 else:nml_strict_avx512_f32)))
      if isa == isaAvx2Fma:
        return StrictTileDispatch(isa:isa,lanes:(if wide or accurate: 4 else: 8),
          kernel:(if accurate:
                     (if wide:nml_accurate_avx2_f64 else:nml_accurate_avx2_f32)
                  else:
                     (if wide:nml_strict_avx2_f64 else:nml_strict_avx2_f32)))
    when (defined(arm64) or defined(aarch64)) and (defined(gcc) or defined(clang)):
      if isa == isaNeon:
        return StrictTileDispatch(isa:isa,lanes:(if wide or accurate: 2 else: 4),
          kernel:(if accurate:
                     (if wide:nml_accurate_neon_f64 else:nml_accurate_neon_f32)
                  else:
                     (if wide:nml_strict_neon_f64 else:nml_strict_neon_f32)))
  StrictTileDispatch(isa:isaScalar)
