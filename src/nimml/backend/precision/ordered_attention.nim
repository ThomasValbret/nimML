## Runtime-dispatched ordered attention tiles. Strict scalar fallback remains
## in typed_attention. Dispatch is resolved outside parallel worker closures.
import ../dispatch

type
  AttentionScoreKernel* = proc(outp,q,k:pointer;count,width,keyStep:int64;
    scale:float64):uint64 {.cdecl,gcsafe,raises:[].}
  AttentionValueKernel* = proc(outp,v,weights:pointer;count,width,keyStep:int64;
    keep:float64) {.cdecl,gcsafe,raises:[].}
  AttentionGradKernel* = proc(dq,dk,dv,cq,ck,cv,q,k,gy,prob,ds:pointer;
    count,keyWidth,valueWidth:int64) {.cdecl,gcsafe,raises:[].}
  GradientRowsKernel* = proc(outp,src,indices:pointer;count,width,step:int64;
    add:cint) {.cdecl,gcsafe,raises:[].}
  OrderedAttentionDispatch* = object
    isa*:CpuIsa
    lanes*:int
    scores*:AttentionScoreKernel
    values*:AttentionValueKernel
    gradients*:AttentionGradKernel
    rows*:GradientRowsKernel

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
  template gradDecl(name:untyped) =
    proc name(dq,dk,dv,cq,ck,cv,q,k,gy,prob,ds:pointer;count,keyWidth,valueWidth:int64)
      {.importc,cdecl,gcsafe,raises:[].}
  template rowsDecl(name:untyped) =
    proc name(outp,src,indices:pointer;count,width,step:int64;add:cint)
      {.importc,cdecl,gcsafe,raises:[].}
  when defined(amd64):
    scoreDecl(nml_attn_scores_avx2_f32)
    scoreDecl(nml_attn_scores_avx2_f64)
    scoreDecl(nml_attn_scores_avx512_f32)
    scoreDecl(nml_attn_scores_avx512_f64)
    valueDecl(nml_attn_values_avx2_f32)
    gradDecl(nml_attn_grad_avx2_f32)
    rowsDecl(nml_grad_rows_avx2_f32)
    valueDecl(nml_attn_values_avx2_f64)
    gradDecl(nml_attn_grad_avx2_f64)
    rowsDecl(nml_grad_rows_avx2_f64)
    valueDecl(nml_attn_values_avx512_f32)
    gradDecl(nml_attn_grad_avx512_f32)
    rowsDecl(nml_grad_rows_avx512_f32)
    valueDecl(nml_attn_values_avx512_f64)
    gradDecl(nml_attn_grad_avx512_f64)
    rowsDecl(nml_grad_rows_avx512_f64)
  else:
    scoreDecl(nml_attn_scores_neon_f32)
    scoreDecl(nml_attn_scores_neon_f64)
    valueDecl(nml_attn_values_neon_f32)
    gradDecl(nml_attn_grad_neon_f32)
    rowsDecl(nml_grad_rows_neon_f32)
    valueDecl(nml_attn_values_neon_f64)
    gradDecl(nml_attn_grad_neon_f64)
    rowsDecl(nml_grad_rows_neon_f64)

proc orderedAttentionDispatch*(wide:bool; requested=activeIsa()):OrderedAttentionDispatch =
  when not defined(nimmlForceScalar):
    let isa=resolveForcedIsa(requested)
    when defined(amd64) and (defined(gcc) or defined(clang)):
      if isa==isaAvx512Fma:
        return OrderedAttentionDispatch(isa:isa,lanes:(if wide:8 else:16),
          scores:(if wide:nml_attn_scores_avx512_f64 else:nml_attn_scores_avx512_f32),
          values:(if wide:nml_attn_values_avx512_f64 else:nml_attn_values_avx512_f32),
          gradients:(if wide:nml_attn_grad_avx512_f64 else:nml_attn_grad_avx512_f32),
          rows:(if wide:nml_grad_rows_avx512_f64 else:nml_grad_rows_avx512_f32))
      if isa==isaAvx2Fma:
        return OrderedAttentionDispatch(isa:isa,lanes:(if wide:4 else:8),
          scores:(if wide:nml_attn_scores_avx2_f64 else:nml_attn_scores_avx2_f32),
          values:(if wide:nml_attn_values_avx2_f64 else:nml_attn_values_avx2_f32),
          gradients:(if wide:nml_attn_grad_avx2_f64 else:nml_attn_grad_avx2_f32),
          rows:(if wide:nml_grad_rows_avx2_f64 else:nml_grad_rows_avx2_f32))
    when (defined(arm64) or defined(aarch64)) and (defined(gcc) or defined(clang)):
      if isa==isaNeon:
        return OrderedAttentionDispatch(isa:isa,lanes:(if wide:2 else:4),
          scores:(if wide:nml_attn_scores_neon_f64 else:nml_attn_scores_neon_f32),
          values:(if wide:nml_attn_values_neon_f64 else:nml_attn_values_neon_f32),
          gradients:(if wide:nml_attn_grad_neon_f64 else:nml_attn_grad_neon_f32),
          rows:(if wide:nml_grad_rows_neon_f64 else:nml_grad_rows_neon_f32))
  OrderedAttentionDispatch(isa:isaScalar)

when defined(amd64) and (defined(gcc) or defined(clang)):
  import std/[atomics,monotimes,times,algorithm]
  {.localPassC: "-ffp-contract=off -fno-fast-math".}

  # One selection per (dtype, key width, value width, policy, tile bucket).
  # Zero = unknown, -1 = being measured, positive = cached ISA + 1.
  var backwardChoices:array[32,Atomic[int]]

  proc tuneBackward[F:SomeFloat](a,b:OrderedAttentionDispatch;kw,vw,count:int;
      compensated:bool):CpuIsa =
    # Fixed synthetic complete tiles; no user tensors, allocation, thread
    # pool, model state, RNG or persistent profile. The calibration is a
    # microkernel proxy, not a promise of end-to-end speedup.
    var q,gy,dq,cq:array[128,F]
    var k,v,dk,dv,ck,cv:array[32*128,F]
    var prob,ds,scores:array[32,F]
    for i in 0..<128:
      q[i]=F(i mod 13-6)/F(64);gy[i]=F(i mod 17-8)/F(64)
    for i in 0..<count*kw:k[i]=F(i mod 19-9)/F(64)
    for i in 0..<count*vw:v[i]=F(i mod 23-11)/F(64)
    for i in 0..<count:prob[i]=F(1)/F(count);ds[i]=F(i mod 7-3)/F(128)
    template dotTail(lhs,rhs:untyped;first,last,width:int) =
      for t in first..<last:
        var sum,corr:F
        for z in 0..<width:
          let term=lhs[z]*rhs[t*width+z]
          let next=sum+term
          if abs(sum)>=abs(term):corr+=(sum-next)+term
          else:corr+=(term-next)+sum
          sum=next
        scores[t]=sum+corr
    template measure(d:OrderedAttentionDispatch):int64 =
      block:
        let start=getMonoTime()
        # A causal/windowed traversal includes partial tiles. Measure
        # representative full groups AND scalar remainder dots rather than
        # favoring the ISA with widest idealized full-vector throughput.
        for rep in 0..<2:
          for span in [count,count-1,count div 2+1,7]:
            let complete=(span div d.lanes)*d.lanes
            if complete>0:discard d.scores(addr scores[0],addr q[0],addr k[0],complete.int64,kw.int64,kw.int64,1.0)
            dotTail(q,k,complete,span,kw)
            if complete>0:discard d.scores(addr scores[0],addr gy[0],addr v[0],complete.int64,vw.int64,vw.int64,1.0)
            dotTail(gy,v,complete,span,vw)
            d.gradients(addr dq[0],addr dk[0],addr dv[0],
              (if compensated:addr cq[0] else:nil),(if compensated:addr ck[0] else:nil),
              (if compensated:addr cv[0] else:nil),addr q[0],addr k[0],addr gy[0],
              addr prob[0],addr ds[0],span.int64,kw.int64,vw.int64)
        (getMonoTime()-start).inNanoseconds
    discard measure(a);discard measure(b)
    var ta,tb:array[5,int64]
    for i in 0..<5:
      if i mod 2==0:ta[i]=measure(a);tb[i]=measure(b)
      else:tb[i]=measure(b);ta[i]=measure(a)
    ta.sort();tb.sort()
    # Hysteresis: preserve the baseline when noise dominates.
    if float64(ta[2])*1.10<float64(tb[2]):a.isa else:b.isa

proc orderedAttentionBackwardDispatch*[F:SomeFloat](_:typedesc[F];
    kw,vw,keySpan:int;compensated,adaptive:bool):OrderedAttentionDispatch =
  result=orderedAttentionDispatch(F is float64)
  when defined(amd64) and (defined(gcc) or defined(clang)) and
      not (defined(nimmlForceScalar) or defined(nimmlForceAvx2) or defined(nimmlForceAvx512) or defined(nimmlForceNeon)):
    if not adaptive or result.isa!=isaAvx512Fma or not hardwareAvx2Fma():return
    let narrow=orderedAttentionDispatch(F is float64,isaAvx2Fma)
    if narrow.scores==nil or result.scores==nil:return
    # Prefer the narrower available vector when a full wide score group
    # cannot fit the visible span; still use vector updates for wide rows.
    if keySpan<result.lanes and keySpan>=narrow.lanes and kw in [64,128] and vw in [64,128]:
      return narrow
    if keySpan<16 or kw notin [64,128] or vw notin [64,128]:return
    let large=keySpan>=64
    let idx=ord(F is float64)*16+ord(kw==128)*8+ord(vw==128)*4+ord(compensated)*2+ord(large)
    var chosen=backwardChoices[idx].load(moAcquire)
    if chosen==0:
      var expected=0
      if backwardChoices[idx].compareExchange(expected,-1,moAcquireRelease,moAcquire):
        let isa=tuneBackward[F](narrow,result,kw,vw,(if large:32 else:16),compensated)
        chosen=ord(isa)+1
        backwardChoices[idx].store(chosen,moRelease)
      else:chosen=expected
    if chosen==ord(isaAvx2Fma)+1:return narrow
