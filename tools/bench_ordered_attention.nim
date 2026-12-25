## Paired old scalar/ordered ISA attention on the same cache and context.
## Warmed modes alternate per repetition. Full geometry grid plus isolated
## score/value phase ablations and explicit hardware-backed ISA comparisons.
## Timed regions exclude compilation, setup and validation.
import std/[monotimes,times,math,os]
import nimml/core/tensor
import nimml/ops/typed_attention
import nimml/runtime/execution_context
import nimml/backend/dispatch
import nimml/backend/precision/ordered_attention

proc patterned[F:SomeFloat](dims:openArray[int];seed:int;_:typedesc[F]):TensorOf[F] =
  result=emptyOf[F](dims)
  for i in 0..<result.numel:result.basePtr[i]=F((i*17+seed*13) mod 97-48)/F(512)

proc elapsed(start:MonoTime):float64 = float64((getMonoTime()-start).inNanoseconds)/1e6

proc assertSame[F:SomeFloat](x,y:TensorOf[F]) =
  doAssert x.shape==y.shape
  for i in 0..<x.numel:
    when defined(arm64) or defined(aarch64):
      let a=float64(x.basePtr[i]);let b=float64(y.basePtr[i])
      let tol=(when F is float64:2e-13 else:4e-6)
      doAssert abs(a-b)<=tol*max(1.0,abs(b))
    elif F is float64:doAssert cast[uint64](x.basePtr[i])==cast[uint64](y.basePtr[i])
    else:doAssert cast[uint32](x.basePtr[i])==cast[uint32](y.basePtr[i])

proc pair[F:SomeFloat](width,groups,n,threads:int;backend:BackendKind;
    phase:string; policies:openArray[TypedAttentionKernel];_:typedesc[F]) =
  let q=patterned([1,4,1,width],3,F)
  let k=patterned([1,groups,n,width],1,F)
  let v=patterned([1,groups,n,width],2,F)
  let cache=newTypedKvCache(1,groups,width,width,n,F,pageSize=64)
  cache.appendKv(k,v)
  let ctx=newExecutionContext(threads=threads,backend=backend,memoryLimit=256*1024*1024)
  withContext(ctx):
    let scalar=typedAttentionConfig(causal=true,queryStart=n-1,kernel=takScalar)
    let expected=typedAttentionCached(q,cache,scalar)
    let iters=if n>=2048:4 else:8
    for p in policies:
      let cfg=typedAttentionConfig(causal=true,queryStart=n-1,kernel=p)
      assertSame(typedAttentionCached(q,cache,cfg),expected)
      for i in 0..<iters:discard typedAttentionCached(q,cache,cfg)
    for rep in 0..<5:
      for j in 0..<policies.len:
        let idx=if rep mod 2==0:j else:policies.high-j
        let p=policies[idx]
        let cfg=typedAttentionConfig(causal=true,queryStart=n-1,kernel=p)
        let start=getMonoTime()
        for i in 0..<iters:discard typedAttentionCached(q,cache,cfg)
        let ms=elapsed(start)/float64(iters)
        let st=lastTypedAttentionStats()
        doAssert st.scoreVectorKeys+st.scoreScalarKeys==4*n and st.scoreReplayKeys==0
        if p==takScalar: doAssert st.isa==isaScalar
        echo phase,",",(when F is float64:"f64" else:"f32"),",",threads,",",n,",",
          width,",4,",groups,",",backend,",",p,",",st.isa,",",rep,",",ms,",",
          st.scoreVectorKeys,",",st.scoreScalarKeys,",",st.scoreReplayKeys,",",
          st.valueVectorTiles,",",st.valueScalarTiles,",",st.workerChunks,",",st.estimatedWork,",",cache.kvStats.allocatedBytes,",",ctx.memoryPeakUsed
    doAssert cache.kvStats.tokens==n
  ctx.shutdown()

proc bench[F:SomeFloat](_:typedesc[F]) =
  for threads in [1,2,4,8]:
    for geom in [(64,1),(64,2),(64,4),(128,2)]:
      for n in [128,512,2048,8192]:
        pair(geom[0],geom[1],n,threads,backendAuto,"paired",[takScalar,takAuto],F)
  # Independently disable the two optimizations. This gives end-to-end
  # ablations, not additive phase timing estimates.
  for threads in [1,4]:
    for width in [64,128]:
      pair(width,2,8192,threads,backendAuto,"ablation",
        [takScalar,takAuto,takScoreOnly,takValuesOnly],F)
  for backend in [backendAvx2,backendAvx512,backendNeon]:
    let want=case backend
      of backendAvx2:isaAvx2Fma
      of backendAvx512:isaAvx512Fma
      of backendNeon:isaNeon
      else:isaScalar
    if resolveBackend(backend)!=want:continue
    for threads in [1,4]:
      for width in [64,128]:
        pair(width,2,8192,threads,backend,"isa",[takScalar,takAuto],F)

proc backwardPair[F:SomeFloat](width,groups,n,threads:int;backend:BackendKind;
    phase:string;_:typedesc[F]) =
  let q=patterned([1,4,n,width],3,F)
  let k=patterned([1,groups,n,width],1,F)
  let v=patterned([1,groups,n,width],2,F)
  let dy=patterned([1,4,n,width],4,F)
  let ctx=newExecutionContext(threads=threads,backend=backend,memoryLimit=256*1024*1024)
  withContext(ctx):
    const modes=[(takScalar,tgaNative),(takAuto,tgaNative),
                 (takScalar,tgaCompensated),(takAuto,tgaCompensated)]
    var caches:array[4,TypedAttentionCache[F]]
    var refs:array[2,TypedAttentionGradients[F]]
    for i,mode in modes:
      let cfg=typedAttentionConfig(causal=true,kernel=mode[0],gradientAccumulation=mode[1])
      caches[i]=typedAttentionForward(q,k,v,cfg).cache
      let g=typedAttentionBackward(caches[i],dy)
      if i mod 2==0:refs[i div 2]=g
      else:
        let refg=refs[i div 2]
        assertSame(g.dq,refg.dq);assertSame(g.dk,refg.dk);assertSame(g.dv,refg.dv)
    let iters=if n<=32:3 else:1
    for rep in 0..<5:
      for j in 0..<modes.len:
        let i=if rep mod 2==0:j else:modes.high-j
        let mode=modes[i]
        let start=getMonoTime()
        for t in 0..<iters:discard typedAttentionBackward(caches[i],dy)
        let ms=elapsed(start)/float64(iters)
        let st=lastTypedAttentionBackwardStats()
        let visible=4*n*(n+1) div 2
        doAssert st.scoreVectorKeys+st.scoreScalarKeys==visible
        doAssert st.dpVectorKeys+st.dpScalarKeys==visible
        doAssert st.scoreReplayKeys==0 and st.dpReplayKeys==0
        if mode[0]==takScalar:doAssert st.isa==isaScalar
        echo phase,",",(when F is float64:"f64" else:"f32"),",",threads,",",n,",",
          width,",4,",groups,",",backend,",",mode[0],",",mode[1],",",st.isa,",",rep,",",ms,",",
          st.scoreVectorKeys,",",st.scoreScalarKeys,",",st.scoreReplayKeys,",",
          st.dpVectorKeys,",",st.dpScalarKeys,",",st.dpReplayKeys,",",
          st.updateVectorTiles,",",st.updateScalarTiles,",",st.workerChunks,",",
          st.correctionBytes,",",st.deltaBytes
  ctx.shutdown()

proc backwardBench[F:SomeFloat](_:typedesc[F]) =
  for threads in [1,4]:
    for geom in [(64,1),(64,2),(64,4),(128,2)]:
      for n in [32,128,256]:
        backwardPair(geom[0],geom[1],n,threads,backendAuto,"backward",F)
  for backend in [backendAvx2,backendAvx512,backendNeon]:
    let want=case backend
      of backendAvx2:isaAvx2Fma
      of backendAvx512:isaAvx512Fma
      of backendNeon:isaNeon
      else:isaScalar
    if resolveBackend(backend)!=want:continue
    for width in [64,128]:
      backwardPair(width,2,128,1,backend,"backward_isa",F)

if paramCount()==1 and paramStr(1)=="--backward":
  echo "phase,dtype,threads,context,head_width,heads,kv_heads,backend,policy,accumulation,isa,rep,ms,score_vector_keys,score_scalar_keys,score_replay_keys,dp_vector_keys,dp_scalar_keys,dp_replay_keys,update_vector_tiles,update_scalar_tiles,worker_chunks,correction_bytes,delta_bytes"
  backwardBench(float32)
  backwardBench(float64)
else:
  echo "phase,dtype,threads,context,head_width,heads,kv_heads,backend,policy,isa,rep,ms,score_vector_keys,score_scalar_keys,score_replay_keys,value_vector_tiles,value_scalar_tiles,worker_chunks,estimated_work,kv_bytes,context_peak_bytes"
  bench(float32)
  bench(float64)
