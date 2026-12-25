## Runtime-dispatched ordered attention tiles. Strict scalar fallback remains
## in typed_attention. Dispatch is resolved outside parallel worker closures.
import ../dispatch

type
  AttentionScoreKernel* = proc(outp,q,k:pointer;count,width,keyStep:int64;
    scale:float64):uint64 {.cdecl,gcsafe,raises:[].}
  AttentionValueKernel* = proc(outp,v,weights:pointer;count,width,keyStep:int64;
    keep:float64) {.cdecl,gcsafe,raises:[].}
  OrderedAttentionDispatch* = object
    isa*:CpuIsa
    lanes*:int
    scores*:AttentionScoreKernel
    values*:AttentionValueKernel

when (defined(amd64) or defined(arm64) or defined(aarch64)) and
    (defined(gcc) or defined(clang)):
  import std/os
  const path=currentSourcePath().parentDir / "ordered_attention.c"
  # Apply flags at the external C compilation as well as the source pragma.
  # Do not depend on target-specific compiler defaults for contraction.
  {.compile(path, "-ffp-contract=off -fno-fast-math").}
  template scoreDecl(name:untyped) =
    proc name(outp,q,k:pointer;count,width,keyStep:int64;scale:float64):uint64
      {.importc,cdecl,gcsafe,raises:[].}
  template valueDecl(name:untyped) =
    proc name(outp,v,weights:pointer;count,width,keyStep:int64;keep:float64)
      {.importc,cdecl,gcsafe,raises:[].}
  when defined(amd64):
    scoreDecl(nml_attn_scores_avx2_f32)
    scoreDecl(nml_attn_scores_avx2_f64)
    scoreDecl(nml_attn_scores_avx512_f32)
    scoreDecl(nml_attn_scores_avx512_f64)
    valueDecl(nml_attn_values_avx2_f32)
    valueDecl(nml_attn_values_avx2_f64)
    valueDecl(nml_attn_values_avx512_f32)
    valueDecl(nml_attn_values_avx512_f64)
  else:
    scoreDecl(nml_attn_scores_neon_f32)
    scoreDecl(nml_attn_scores_neon_f64)
    valueDecl(nml_attn_values_neon_f32)
    valueDecl(nml_attn_values_neon_f64)

proc orderedAttentionDispatch*(wide:bool):OrderedAttentionDispatch =
  when not defined(nimmlForceScalar):
    let isa=resolveForcedIsa(activeIsa())
    when defined(amd64) and (defined(gcc) or defined(clang)):
      if isa==isaAvx512Fma:
        return OrderedAttentionDispatch(isa:isa,lanes:(if wide:8 else:16),
          scores:(if wide:nml_attn_scores_avx512_f64 else:nml_attn_scores_avx512_f32),
          values:(if wide:nml_attn_values_avx512_f64 else:nml_attn_values_avx512_f32))
      if isa==isaAvx2Fma:
        return OrderedAttentionDispatch(isa:isa,lanes:(if wide:4 else:8),
          scores:(if wide:nml_attn_scores_avx2_f64 else:nml_attn_scores_avx2_f32),
          values:(if wide:nml_attn_values_avx2_f64 else:nml_attn_values_avx2_f32))
    when (defined(arm64) or defined(aarch64)) and (defined(gcc) or defined(clang)):
      if isa==isaNeon:
        return OrderedAttentionDispatch(isa:isa,lanes:(if wide:2 else:4),
          scores:(if wide:nml_attn_scores_neon_f64 else:nml_attn_scores_neon_f32),
          values:(if wide:nml_attn_values_neon_f64 else:nml_attn_values_neon_f32))
  OrderedAttentionDispatch(isa:isaScalar)
