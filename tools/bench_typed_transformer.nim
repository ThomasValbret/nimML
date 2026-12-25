## Host measurements only; no compilation, initialization or input construction
## in timed regions. Single-sequence prefill and cached decode; no speed gate.
import std/[monotimes, times, os]
import nimml/core/[tensor, dtype]
import nimml/nn/typed_transformer
import nimml/optim/typed_optimizer
import nimml/ops/typed_attention
import nimml/runtime/execution_context

proc elapsed(start:MonoTime):float64 = float64((getMonoTime()-start).inNanoseconds)/1e6

proc patterned[F:SomeFloat](shape:openArray[int]; seed:int;_:typedesc[F]):TensorOf[F] =
  result=emptyOf[F](shape)
  for i in 0..<result.numel:result.basePtr[i]=F(((i*17+seed*13) mod 97)-48)/F(512)

proc model[F:SomeFloat](d,h,g,hidden,vocab,layers,capacity:int;_:typedesc[F]):TypedLanguageModel[F] =
  let dt=dtypeOf(F);let pp=parameterPrecision(dt,dt,dt,dt,dt)
  var n=0
  proc p(shape:openArray[int];identity=false):TypedParameter =
    inc n
    newTypedParameter("p." & $n,(if identity:onesOf[F](shape) else:patterned(shape,n,F)),pp)
  proc a(ni,no:int):TypedAffineSpec = typedAffine(p([ni,no]))
  proc norm():TypedNormSpec=typedNorm(p([d],true),p([d]))
  var bs:seq[TypedTransformerBlockSpec]
  for i in 0..<layers:
    let kv=g*(d div h)
    bs.add(TypedTransformerBlockSpec(norm1:norm(),norm2:norm(),q:a(d,d),k:a(d,kv),v:a(d,kv),
      outProj:a(d,d),ffIn:a(d,hidden),ffOut:a(hidden,d)))
  newTypedLanguageModel(typedTransformerConfig(d,h,hidden,kvHeads=g),capacity,p([vocab,d]),
    bs,norm(),typedAffine(nil),F,tieEmbeddings=true)

proc bench[F:SomeFloat](_:typedesc[F]) =
  const dtype=(when F is float64:"f64" else:"f32")
  for threads in [1,4]:
    # Separate long-context decode kernel measurement; cache setup excluded.
    for geom in [(64,1),(64,2),(64,4),(128,2)]:
      let (width,groups)=geom
      for n in [128,512,2048,8192]:
        let k=patterned([1,groups,n,width],1,F);let v=patterned([1,groups,n,width],2,F)
        let q=patterned([1,4,1,width],3,F)
        let cfg=typedAttentionConfig(causal=true,queryStart=n-1)
        let cache=newTypedKvCache(1,groups,width,width,n,F,pageSize=64)
        cache.appendKv(k,v)
        let ctx=newExecutionContext(threads=threads,memoryLimit=256*1024*1024)
        withContext(ctx):
          discard typedAttentionCached(q,cache,cfg)
          for rep in 0..<3:
            let iters=if n>=2048:4 else:8
            let start=getMonoTime()
            for i in 0..<iters:discard typedAttentionCached(q,cache,cfg)
            let ms=elapsed(start)/float64(iters)
            echo "attention_decode,",dtype,",",threads,",",n,",",width,",4,",groups,",1,",rep,",",ms,",",
              cache.kvStats.allocatedBytes,",",ctx.memoryPeakUsed
        ctx.shutdown()
    # Entire stack, including embeddings, projections, RoPE, norm and output
    # logits. Last-only prefill avoids calculating a vocabulary projection for
    # every token. Decode appends provided tokens, excluding sampling.
    let m=model(128,2,1,256,256,2,528,F)
    for n in [128,512]:
      var prompt=newSeq[int](n)
      for i in 0..<n:prompt[i]=i mod 256
      for rep in -1..<3:
        let ctx=newExecutionContext(threads=threads,memoryLimit=256*1024*1024)
        block:
          let s=newTypedGenerationSession(m,n+16,pageSize=64)
          withContext(ctx):
            let start=getMonoTime()
            discard s.appendTypedTokens(prompt)
            let prefill=elapsed(start)
            let prePeak=ctx.memoryPeakUsed
            let preBytes=s.sessionStats.allocatedBytes
            let decodeStart=getMonoTime()
            for i in 0..<16:discard s.appendTypedTokens([i])
            let decode=elapsed(decodeStart)/16
            doAssert s.sessionStats.tokens==n+16
            if rep>=0:
              echo "lm_prefill,",dtype,",",threads,",",n,",64,2,1,2,",rep,",",prefill,",",preBytes,",",prePeak
              echo "lm_decode,",dtype,",",threads,",",n,",64,2,1,2,",rep,",",decode,",",
                s.sessionStats.allocatedBytes,",",ctx.memoryPeakUsed
        ctx.shutdown()

echo "phase,dtype,threads,context,head_width,heads,kv_heads,layers,rep,ms,kv_bytes,context_peak_bytes"
bench(float32)
bench(float64)
