## Runtime-dispatched ordered attention tiles. Strict scalar fallback remains
## in typed_attention. Dispatch is resolved outside parallel worker closures.
import ../dispatch
from ./ordered_contract import cachedKernelIsa

type
  AttentionScoreKernel* = proc(outp,q,k:pointer;count,width,keyStep:int64;
    scale:float64):uint64 {.cdecl,gcsafe,raises:[].}
  AttentionValueKernel* = proc(outp,v,weights:pointer;count,width,keyStep:int64;
    keep:float64) {.cdecl,gcsafe,raises:[].}
  AttentionGradKernel* = proc(dq,dk,dv,cq,ck,cv,q,k,gy,prob,ds:pointer;
    count,keyWidth,valueWidth:int64) {.cdecl,gcsafe,raises:[].}
  AttentionQueryGradKernel* = proc(dq,cq,k,prob,ds:pointer;count,keyWidth:int64)
    {.cdecl,gcsafe,raises:[].}
  AttentionKvGradKernel* = proc(dk,dv,q,gy,prob,ds:pointer;
    rows,keyWidth,valueWidth,step,queries,first,last,gyHeadStep,gyRowStep:int64;comp:cint)
    {.cdecl,gcsafe,raises:[].}
  AttentionKvCompactKernel* = proc(dk,dv,q,gy,prob,ds:pointer;
    rows,keyWidth,valueWidth,step,queries,qHeadStep,gyHeadStep,gyRowStep:int64;comp:cint)
    {.cdecl,gcsafe,raises:[].}
  GradientRowsKernel* = proc(outp,src,indices:pointer;count,width,step:int64;
    add:cint) {.cdecl,gcsafe,raises:[].}
  OrderedAttentionDispatch* = object
    isa*:CpuIsa
    lanes*:int
    scores*,tailScores*:AttentionScoreKernel
    values*:AttentionValueKernel
    gradients*:AttentionGradKernel
    queryGrad*:AttentionQueryGradKernel
    kvGrad*,kvPairGrad*:AttentionKvGradKernel
    kvCompact*,kvCompactPair*:AttentionKvCompactKernel
    rows*:GradientRowsKernel

when (defined(amd64) or defined(arm64) or defined(aarch64)) and
    (defined(gcc) or defined(clang)):
  import std/os
  const path=currentSourcePath().parentDir / "ordered_attention.c"
  # Apply flags at the external C compilation as well as the source pragma.
  # Do not depend on target-specific compiler defaults for contraction.
  const flags = when defined(nimmlGemvComparison) and not defined(nimmlLot74Bench):
      "-ffp-contract=off -fno-fast-math -DNML_FREEZE_73"
    else:
      "-ffp-contract=off -fno-fast-math"
  {.compile(path, flags).}
  template scoreDecl(name:untyped) =
    proc name(outp,q,k:pointer;count,width,keyStep:int64;scale:float64):uint64
      {.importc,cdecl,gcsafe,raises:[].}
  template valueDecl(name:untyped) =
    proc name(outp,v,weights:pointer;count,width,keyStep:int64;keep:float64)
      {.importc,cdecl,gcsafe,raises:[].}
  template gradDecl(name:untyped) =
    proc name(dq,dk,dv,cq,ck,cv,q,k,gy,prob,ds:pointer;count,keyWidth,valueWidth:int64)
      {.importc,cdecl,gcsafe,raises:[].}
  template queryGradDecl(name:untyped) =
    proc name(dq,cq,k,prob,ds:pointer;count,keyWidth:int64)
      {.importc,cdecl,gcsafe,raises:[].}
  template kvGradDecl(name:untyped) =
    proc name(dk,dv,q,gy,prob,ds:pointer;rows,keyWidth,valueWidth,step,queries,first,last,gyHeadStep,gyRowStep:int64;comp:cint)
      {.importc,cdecl,gcsafe,raises:[].}
  template kvCompactDecl(name:untyped) =
    proc name(dk,dv,q,gy,prob,ds:pointer;rows,keyWidth,valueWidth,step,queries,qHeadStep,gyHeadStep,gyRowStep:int64;comp:cint)
      {.importc,cdecl,gcsafe,raises:[].}
  template rowsDecl(name:untyped) =
    proc name(outp,src,indices:pointer;count,width,step:int64;add:cint)
      {.importc,cdecl,gcsafe,raises:[].}
  scoreDecl(nml_attn_scores_tail_f32)
  scoreDecl(nml_attn_scores_tail_f64)
  when defined(amd64):
    scoreDecl(nml_attn_scores_avx2_f32)
    scoreDecl(nml_attn_scores_avx2_f64)
    scoreDecl(nml_attn_scores_avx512_f32)
    scoreDecl(nml_attn_scores_avx512_f64)
    valueDecl(nml_attn_values_avx2_f32)
    gradDecl(nml_attn_grad_avx2_f32)
    queryGradDecl(nml_attn_query_grad_avx2_f32)
    kvGradDecl(nml_attn_kv_grad_avx2_f32)
    kvCompactDecl(nml_attn_kv_compact_grad_avx2_f32)
    kvGradDecl(nml_attn_kv_pair_grad_avx2_f32)
    kvCompactDecl(nml_attn_kv_compact_pair_grad_avx2_f32)
    rowsDecl(nml_grad_rows_avx2_f32)
    valueDecl(nml_attn_values_avx2_f64)
    gradDecl(nml_attn_grad_avx2_f64)
    queryGradDecl(nml_attn_query_grad_avx2_f64)
    kvGradDecl(nml_attn_kv_grad_avx2_f64)
    kvCompactDecl(nml_attn_kv_compact_grad_avx2_f64)
    kvGradDecl(nml_attn_kv_pair_grad_avx2_f64)
    kvCompactDecl(nml_attn_kv_compact_pair_grad_avx2_f64)
    rowsDecl(nml_grad_rows_avx2_f64)
    valueDecl(nml_attn_values_avx512_f32)
    gradDecl(nml_attn_grad_avx512_f32)
    queryGradDecl(nml_attn_query_grad_avx512_f32)
    kvGradDecl(nml_attn_kv_grad_avx512_f32)
    kvCompactDecl(nml_attn_kv_compact_grad_avx512_f32)
    kvGradDecl(nml_attn_kv_pair_grad_avx512_f32)
    kvCompactDecl(nml_attn_kv_compact_pair_grad_avx512_f32)
    rowsDecl(nml_grad_rows_avx512_f32)
    valueDecl(nml_attn_values_avx512_f64)
    gradDecl(nml_attn_grad_avx512_f64)
    queryGradDecl(nml_attn_query_grad_avx512_f64)
    kvGradDecl(nml_attn_kv_grad_avx512_f64)
    kvCompactDecl(nml_attn_kv_compact_grad_avx512_f64)
    kvGradDecl(nml_attn_kv_pair_grad_avx512_f64)
    kvCompactDecl(nml_attn_kv_compact_pair_grad_avx512_f64)
    rowsDecl(nml_grad_rows_avx512_f64)
  else:
    scoreDecl(nml_attn_scores_neon_f32)
    scoreDecl(nml_attn_scores_neon_f64)
    valueDecl(nml_attn_values_neon_f32)
    gradDecl(nml_attn_grad_neon_f32)
    queryGradDecl(nml_attn_query_grad_neon_f32)
    kvGradDecl(nml_attn_kv_grad_neon_f32)
    kvCompactDecl(nml_attn_kv_compact_grad_neon_f32)
    kvGradDecl(nml_attn_kv_pair_grad_neon_f32)
    kvCompactDecl(nml_attn_kv_compact_pair_grad_neon_f32)
    rowsDecl(nml_grad_rows_neon_f32)
    valueDecl(nml_attn_values_neon_f64)
    gradDecl(nml_attn_grad_neon_f64)
    queryGradDecl(nml_attn_query_grad_neon_f64)
    kvGradDecl(nml_attn_kv_grad_neon_f64)
    kvCompactDecl(nml_attn_kv_compact_grad_neon_f64)
    kvGradDecl(nml_attn_kv_pair_grad_neon_f64)
    kvCompactDecl(nml_attn_kv_compact_pair_grad_neon_f64)
    rowsDecl(nml_grad_rows_neon_f64)

proc orderedAttentionDispatch*(wide:bool; requested=activeIsa()):OrderedAttentionDispatch =
  when not defined(nimmlForceScalar):
    let isa=cachedKernelIsa(requested)
    when defined(amd64) and (defined(gcc) or defined(clang)):
      if isa==isaAvx512Fma:
        return OrderedAttentionDispatch(isa:isa,lanes:(if wide:8 else:16),
          tailScores:(if wide:nml_attn_scores_tail_f64 else:nml_attn_scores_tail_f32),
          scores:(if wide:nml_attn_scores_avx512_f64 else:nml_attn_scores_avx512_f32),
          values:(if wide:nml_attn_values_avx512_f64 else:nml_attn_values_avx512_f32),
          gradients:(if wide:nml_attn_grad_avx512_f64 else:nml_attn_grad_avx512_f32),
          queryGrad:(if wide:nml_attn_query_grad_avx512_f64 else:nml_attn_query_grad_avx512_f32),
          kvGrad:(if wide:nml_attn_kv_grad_avx512_f64 else:nml_attn_kv_grad_avx512_f32),
          kvPairGrad:(if wide:nml_attn_kv_pair_grad_avx512_f64 else:nml_attn_kv_pair_grad_avx512_f32),
          kvCompact:(if wide:nml_attn_kv_compact_grad_avx512_f64 else:nml_attn_kv_compact_grad_avx512_f32),
          kvCompactPair:(if wide:nml_attn_kv_compact_pair_grad_avx512_f64 else:nml_attn_kv_compact_pair_grad_avx512_f32),
          rows:(if wide:nml_grad_rows_avx512_f64 else:nml_grad_rows_avx512_f32))
      if isa==isaAvx2Fma:
        return OrderedAttentionDispatch(isa:isa,lanes:(if wide:4 else:8),
          tailScores:(if wide:nml_attn_scores_tail_f64 else:nml_attn_scores_tail_f32),
          scores:(if wide:nml_attn_scores_avx2_f64 else:nml_attn_scores_avx2_f32),
          values:(if wide:nml_attn_values_avx2_f64 else:nml_attn_values_avx2_f32),
          gradients:(if wide:nml_attn_grad_avx2_f64 else:nml_attn_grad_avx2_f32),
          queryGrad:(if wide:nml_attn_query_grad_avx2_f64 else:nml_attn_query_grad_avx2_f32),
          kvGrad:(if wide:nml_attn_kv_grad_avx2_f64 else:nml_attn_kv_grad_avx2_f32),
          kvPairGrad:(if wide:nml_attn_kv_pair_grad_avx2_f64 else:nml_attn_kv_pair_grad_avx2_f32),
          kvCompact:(if wide:nml_attn_kv_compact_grad_avx2_f64 else:nml_attn_kv_compact_grad_avx2_f32),
          kvCompactPair:(if wide:nml_attn_kv_compact_pair_grad_avx2_f64 else:nml_attn_kv_compact_pair_grad_avx2_f32),
          rows:(if wide:nml_grad_rows_avx2_f64 else:nml_grad_rows_avx2_f32))
    when (defined(arm64) or defined(aarch64)) and (defined(gcc) or defined(clang)):
      if isa==isaNeon:
        return OrderedAttentionDispatch(isa:isa,lanes:(if wide:2 else:4),
          tailScores:(if wide:nml_attn_scores_tail_f64 else:nml_attn_scores_tail_f32),
          scores:(if wide:nml_attn_scores_neon_f64 else:nml_attn_scores_neon_f32),
          values:(if wide:nml_attn_values_neon_f64 else:nml_attn_values_neon_f32),
          gradients:(if wide:nml_attn_grad_neon_f64 else:nml_attn_grad_neon_f32),
          queryGrad:(if wide:nml_attn_query_grad_neon_f64 else:nml_attn_query_grad_neon_f32),
          kvGrad:(if wide:nml_attn_kv_grad_neon_f64 else:nml_attn_kv_grad_neon_f32),
          kvPairGrad:(if wide:nml_attn_kv_pair_grad_neon_f64 else:nml_attn_kv_pair_grad_neon_f32),
          kvCompact:(if wide:nml_attn_kv_compact_grad_neon_f64 else:nml_attn_kv_compact_grad_neon_f32),
          kvCompactPair:(if wide:nml_attn_kv_compact_pair_grad_neon_f64 else:nml_attn_kv_compact_pair_grad_neon_f32),
          rows:(if wide:nml_grad_rows_neon_f64 else:nml_grad_rows_neon_f32))
  OrderedAttentionDispatch(isa:isaScalar)

# Compatibility entry point: resolution alone has no real operation to
# measure. The typed backward caller now owns online tuning and telemetry.
proc orderedAttentionBackwardDispatch*[F:SomeFloat](_:typedesc[F];
    kw,vw,keySpan:int;compensated,adaptive:bool):OrderedAttentionDispatch =
  orderedAttentionDispatch(F is float64)
