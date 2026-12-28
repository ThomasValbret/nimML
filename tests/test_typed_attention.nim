import std/[json, math, os]
import nimml/core/[tensor, autograd, alloc]
import nimml/ops/typed_attention
import nimml/runtime/execution_context
import nimml/backend/dispatch
import nimml/parallel/pool
import nimml/backend/precision/[ordered_attention,ordered_contract]

let cases=parseFile("tests/fixtures/typed_attention.json")
var obs=newJArray()
var counts:array[2,int]
var maxima:array[2,float64]
var gradCounts:array[2,int]
var gradAbs,gradNativeAbs,gradMax,gradNativeMax:array[2,float64]

template reject(body:untyped) =
  block:
    var rejected=false
    try: body
    except ValueError: rejected=true
    doAssert rejected

proc load[F:SomeFloat](j:JsonNode; shape:openArray[int]; _:typedesc[F]):TensorOf[F] =
  result=emptyOf[F](shape)
  doAssert j.len==result.numel
  for i in 0..<j.len: result.basePtr[i]=F(j[i].getFloat())

proc asJson[F:SomeFloat](t:TensorOf[F]):JsonNode =
  result=newJArray()
  var cur=newTensorReadCursor(t)
  for i in 0..<t.numel: result.add(%float64(nextTensorValue(cur)))

proc check[F:SomeFloat](t:TensorOf[F]; oracle:JsonNode; name:string) =
  let actual=asJson(t)
  doAssert actual.len==oracle.len,name
  const idx=(when F is float64: 1 else: 0)
  const tol=(when F is float64: 1e-11 else: 4e-5)
  for i in 0..<actual.len:
    let a=actual[i].getFloat(); let e=oracle[i].getFloat()
    let err=abs(a-e)
    doAssert classify(a) notin {fcNan,fcInf,fcNegInf} and err<=tol*max(1.0,abs(e)),
      name & " @" & $i & ": " & $a & " != " & $e
    inc counts[idx]; maxima[idx]=max(maxima[idx],err)

proc strided[F:SomeFloat](x:TensorOf[F]):TensorOf[F] =
  let b=x.shape[0]; let h=x.shape[1]; let t=x.shape[2]; let d=x.shape[3]
  let backing=emptyOf[F]([b,h,d,t+1])
  for i in 0..<b*h:
    for j in 0..<t:
      for z in 0..<d: backing.basePtr[(i*d+z)*(t+1)+j+1]=x.basePtr[(i*t+j)*d+z]
  unsafeTensorOf(backing.unsafeStorage,x.shape,[h*d*(t+1),d*(t+1),1,t+1],1)

proc grads[F:SomeFloat](d:TypedAttentionGradients[F]; r:JsonNode; name:string) =
  check(d.dq,r["dq"],name & " dq")
  check(d.dk,r["dk"],name & " dk")
  check(d.dv,r["dv"],name & " dv")

proc qualify[F:SomeFloat](_:typedesc[F]) =
  for c in cases:
    let b=c["b"].getInt(); let h=c["h"].getInt(); let g=c["g"].getInt()
    let nq=c["q"].getInt(); let nk=c["k"].getInt()
    let dk=c["dk"].getInt(); let dv=c["dv"].getInt()
    let q=load(c["query"],[b,h,nq,dk],F); let k=load(c["key"],[b,g,nk,dk],F)
    let v=load(c["value"],[b,g,nk,dv],F); let dy=load(c["dy"],[b,h,nq,dv],F)
    let cfg=typedAttentionConfig(c["causal"].getBool(),c["start"].getInt(),
      c["window"].getInt(),c["scale"].getFloat())
    let r=c["oracle"]; let name=c["name"].getStr()
    for views in [false,true]:
      let x=if views: strided(q) else: q
      let w=if views: strided(k) else: k
      let z=if views: strided(v) else: v
      let fw=typedAttentionForward(x,w,z,cfg)
      check(fw.output,r["output"],name & " output")
      let d=typedAttentionBackward(fw.cache,strided(dy))
      grads(d,r,name)
      resetTensorAllocationCount()
      let inference=typedAttentionForward(x,w,z,cfg,false)
      doAssert inference.cache==nil and tensorAllocationCount()==1
      doAssert asJson(inference.output)==asJson(fw.output)
      if not views:
        # Same inputs, dtype and binary: retain both policies in the proof
        # and compare each coefficient against the unchanged Decimal oracle.
        var nativeCfg=cfg;nativeCfg.gradientAccumulation=tgaNative
        let native=typedAttentionBackward(typedAttentionForward(q,k,v,nativeCfg).cache,strided(dy))
        let ndq=asJson(native.dq);let ndk=asJson(native.dk);let ndv=asJson(native.dv)
        const idx=(when F is float64:1 else:0)
        const tol=(when F is float64:1e-11 else:4e-5)
        for (quantity,a,b) in [("dq",asJson(d.dq),ndq),("dk",asJson(d.dk),ndk),("dv",asJson(d.dv),ndv)]:
          for i in 0..<a.len:
            let e=r[quantity][i].getFloat()
            let ea=abs(a[i].getFloat()-e);let eb=abs(b[i].getFloat()-e)
            doAssert eb<=tol*max(1.0,abs(e))
            inc gradCounts[idx];gradAbs[idx]+=ea;gradNativeAbs[idx]+=eb
            gradMax[idx]=max(gradMax[idx],ea);gradNativeMax[idx]=max(gradNativeMax[idx],eb)
        obs.add(%*{"name":name,"dtype":(when F is float64: "f64" else: "f32"),
          "output":asJson(fw.output),"dq":asJson(d.dq),"dk":asJson(d.dk),"dv":asJson(d.dv),
          "nativeGradients":{"dq":ndq,"dk":ndk,"dv":ndv}})
    let x=q.to(F); let w=k.to(F); let z=v.to(F)
    x.requiresGrad=true; w.requiresGrad=true; z.requiresGrad=true
    let outp=typedAttention(x,w,z,cfg)
    x.basePtr[0]=F(-11); w.basePtr[0]=F(3); z.basePtr[0]=F(9); outp.basePtr[0]=F(12)
    backward(outp,dy)
    grads(TypedAttentionGradients[F](dq:x.grad,dk:w.grad,dv:z.grad),r,name & " autograd")
    reject: discard typedAttentionForward(x,w,z,cfg)
    # Lazy pages, independent payload, direct inference with exact mask/offset.
    for pageSize in [1,min(3,nk),nk]:
      let cache=newTypedKvCache(b,g,dk,dv,nk,F,pageSize=pageSize)
      doAssert cache.kvStats.pages==0 and cache.kvStats.allocatedBytes==0
      let split=max(1,nk div 2)
      let ks=strided(k); let vs=strided(v)
      cache.appendKv(unsafeSlice(ks,2,0,split),unsafeSlice(vs,2,0,split))
      if split<nk: cache.appendKv(unsafeSlice(ks,2,split,nk),unsafeSlice(vs,2,split,nk))
      ks.basePtr[0]=F(99); vs.basePtr[0]=F(77)
      let stats=cache.kvStats
      doAssert stats.tokens==nk and stats.pages==(nk+pageSize-1) div pageSize
      doAssert stats.allocatedBytes==stats.pages*b*g*pageSize*(dk+dv)*sizeof(F)
      resetTensorAllocationCount()
      let cached=typedAttentionCached(q,cache,cfg)
      doAssert tensorAllocationCount()==1
      check(cached,r["output"],name & " paged")
      reject: cache.appendKv(k,v)
      doAssert cache.kvStats==stats
      cache.truncateKv(nk-1)
      cache.appendKv(unsafeSlice(k,2,nk-1,nk),unsafeSlice(v,2,nk-1,nk))
      doAssert asJson(typedAttentionCached(q,cache,cfg))==asJson(cached)
      cache.truncateKv(0)
      doAssert cache.kvStats.pages==0 and cache.kvStats.allocatedBytes==0
      reject: discard typedAttentionCached(q,cache,cfg)
  let q=onesOf[F]([1,2,2,2]); let k=onesOf[F]([1,1,2,2]); let v=onesOf[F]([1,1,2,3])
  reject: discard typedAttentionForward(q,k,v,typedAttentionConfig(window=1))
  reject: discard typedAttentionForward(q,k,v,typedAttentionConfig(causal=true,queryStart=1))
  reject: discard typedAttentionForward(q,k,v,typedAttentionConfig(scale= -1))
  reject: discard typedAttentionForward(q,k,v,typedAttentionConfig(scale=NaN))
  reject: discard typedAttentionForward(q,k,v,typedAttentionConfig(backwardScratchBytes= -1))
  reject: discard typedAttentionForward(q,k,onesOf[F]([1,1,3,3]))
  reject: discard typedAttentionBackward(TypedAttentionCache[F](nil),q)
  reject: discard newTypedKvCache(1,1,2,3,3,F,pageSize=2,maxPayloadBytes=1)
  reject: discard newTypedKvCache(high(int),2,2,3,4,F,pageSize=2)
  let cache=newTypedKvCache(1,1,2,3,4,F,pageSize=2)
  cache.appendKv(unsafeSlice(k,2,0,1),unsafeSlice(v,2,0,1))
  let before=cache.kvStats
  v.basePtr[5]=F(NaN)
  reject: cache.appendKv(k,v)
  doAssert cache.kvStats==before
  reject: discard typedAttentionForward(q,k,v)
  v.basePtr[5]=F(1)
  let first=typedAttentionCached(unsafeSlice(q,2,0,1),cache)
  # Force allocation failure after allocating K but before V, while old tail exists.
  let pageK=2*2*sizeof(F)+DefaultAlign+sizeof(pointer)
  let ctx=newExecutionContext(threads=1,memoryLimit=pageK)
  var failed=false
  withContext(ctx):
    try: cache.appendKv(k,v)
    except MemoryLimitError: failed=true
  doAssert failed and ctx.memoryUsed==0 and cache.kvStats==before
  doAssert asJson(typedAttentionCached(unsafeSlice(q,2,0,1),cache))==asJson(first)
  ctx.shutdown()
  # Single/four-worker exact repeatability including shared GQA K/V gradients.
  let bigQ=emptyOf[F]([2,4,16,8]); let bigK=emptyOf[F]([2,2,80,8])
  let bigV=emptyOf[F]([2,2,80,9]); let bigDy=onesOf[F]([2,4,16,9])
  for i in 0..<bigQ.numel: bigQ.basePtr[i]=F(i mod 31-15)/F(16)
  for i in 0..<bigK.numel: bigK.basePtr[i]=F(i mod 23-11)/F(16)
  for i in 0..<bigV.numel: bigV.basePtr[i]=F(i mod 17-8)/F(16)
  var outputs:seq[JsonNode]
  for threads in [1,4]:
    let context=newExecutionContext(threads=threads,deterministic=true)
    withContext(context):
      let fw=typedAttentionForward(bigQ,bigK,bigV,typedAttentionConfig(causal=true))
      let d=typedAttentionBackward(fw.cache,bigDy)
      let row= %*[asJson(fw.output),asJson(d.dq),asJson(d.dk),asJson(d.dv)]
      outputs.add(row)
    context.shutdown()
  doAssert outputs[0]==outputs[1]

# Wide ISA-specific qualification. Existing small Decimal fixture and its
# published counts are kept intact; independently generated wide reference
# checks all output values plus sampled VJP coefficients.
proc patterned[F:SomeFloat](shape:openArray[int]; salt:int;_:typedesc[F]):TensorOf[F] =
  result=emptyOf[F](shape)
  for i in 0..<result.numel:result.basePtr[i]=F((i*13+salt*7) mod 29-14)/F(16)

proc sampled[F:SomeFloat](t:TensorOf[F]; oracle:JsonNode; name:string) =
  doAssert t.numel==oracle["length"].getInt()
  let a=emptyOf[F]([oracle["indices"].len])
  for i in 0..<oracle["indices"].len:a.basePtr[i]=t.basePtr[oracle["indices"][i].getInt()]
  check(a,oracle["values"],name)

proc sameOrdered[F:SomeFloat](a,b:TensorOf[F];name:string) =
  doAssert a.shape==b.shape,name
  var x=newTensorReadCursor(a);var y=newTensorReadCursor(b)
  for i in 0..<a.numel:
    let av=nextTensorValue(x);let bv=nextTensorValue(y)
    when defined(arm64) or defined(aarch64):
      # Keep the existing ARM tolerance until strict compilation has been
      # qualified there. On x86 even the global-FMA stress profile must
      # now compare bitwise; neither attention translation unit contracts.
      let tol=(when F is float64:2e-13 else:4e-6)
      doAssert abs(float64(av)-float64(bv))<=tol*max(1.0,abs(float64(bv))),name & " stress drift"
    else:
      when F is float64:
        doAssert cast[uint64](av)==cast[uint64](bv),name & " ordered FP64 drift @" & $i & ": " & $av & " != " & $bv
      else:
        doAssert cast[uint32](av)==cast[uint32](bv),name & " ordered FP32 drift @" & $i & ": " & $av & " != " & $bv

proc sameDecodeBits[F:SomeFloat](a,b:TensorOf[F]) =
  doAssert a.shape==b.shape and a.isContiguous and b.isContiguous
  for j in 0..<a.numel:
    when F is float64:doAssert cast[uint64](a.basePtr[j])==cast[uint64](b.basePtr[j])
    else:doAssert cast[uint32](a.basePtr[j])==cast[uint32](b.basePtr[j])

proc decodeHalfPages[F:SomeFloat](_:typedesc[F]) =
  const half=32 div sizeof(F)
  let q=patterned([1,4,1,128],2,F)
  let k=patterned([1,2,6*half,128],3,F)
  let v=patterned([1,2,6*half,35],4,F)
  for be in [backendScalar,backendAvx512,backendAvx2,backendNeon]:
    let ctx=newExecutionContext(threads=4,backend=be)
    withContext(ctx):
      let primary=orderedAttentionDispatch(F is float64)
      let eligible=primary.isa==isaAvx512Fma and
        orderedAttentionDispatch(F is float64,isaAvx2Fma).scores!=nil
      for size in [half,2*half,3*half]:
        let cache=newTypedKvCache(1,2,128,35,6*half,F,pageSize=size)
        cache.appendKv(k,v)
        let before=cache.kvStats
        let expected=typedAttentionCached(q,cache,typedAttentionConfig(causal=true,kernel=takScalar))
        for mode in [takAuto,takScoreOnly,takValuesOnly]:
          resetTensorAllocationCount()
          let y=typedAttentionCached(q,cache,typedAttentionConfig(causal=true,kernel=mode))
          let st=lastTypedAttentionStats()
          doAssert tensorAllocationCount()==1 and cache.kvStats==before
          sameDecodeBits(y,expected)
          let halves=if eligible and mode!=takValuesOnly and size!=2*half:4*(6*half div size)*half else:0
          doAssert st.scoreHalfKeys==halves and st.scoreVectorKeys+st.scoreScalarKeys==24*half
          doAssert st.scoreReplayKeys==0
        # A two-row prefill must not take the decode-only path.
        discard typedAttentionCached(patterned([1,4,2,128],1,F),cache)
        doAssert lastTypedAttentionStats().scoreHalfKeys==0
    ctx.shutdown()
  echo "PASS cached decode half groups, GQA, offsets, prefill and forced ISAs ",F

decodeHalfPages(float32)
decodeHalfPages(float64)

proc decodeRemainders[F:SomeFloat](_:typedesc[F]) =
  let q=patterned([1,4,1,64],6,F)
  let k=patterned([1,2,257,64],7,F)
  let v=patterned([1,2,257,65],9,F)
  for be in [backendScalar,backendAuto,backendAvx2,backendAvx512,backendNeon]:
    let ctx=newExecutionContext(threads=4,backend=be)
    withContext(ctx):
      let native=orderedAttentionDispatch(F is float64).scores!=nil
      for size in [1,3,7,15,63,64,65]:
        let cache=newTypedKvCache(1,2,64,65,257,F,pageSize=size)
        cache.appendKv(k,v)
        for window in [1,23,0]:
          let n=if window==0:257 else:window
          let expected=typedAttentionCached(q,cache,typedAttentionConfig(true,window=window,kernel=takScalar))
          for budget in [1,2]:
            withThreadBudget(budget):
              let outp=typedAttentionCached(q,cache,typedAttentionConfig(true,window=window))
              let st=lastTypedAttentionStats()
              sameDecodeBits(outp,expected)
              doAssert st.scoreVectorKeys==(if native:n*4 else:0)
              doAssert st.scoreScalarKeys+st.scoreVectorKeys==n*4 and st.scoreReplayKeys==0
              if window==1:doAssert st.scoreTailKeys==(if native:4 else:0)
              doAssert st.workerChunks==(if st.estimatedWork>=65536.0:budget else:1)
          let stridedOut=typedAttentionCached(strided(q),cache,typedAttentionConfig(true,window=window))
          doAssert lastTypedAttentionStats().scoreVectorKeys==0
          sameDecodeBits(stridedOut,expected)
      # Force one nonfinite product at a time in each possible lane.
      # A low scale permits fallback, scale 1 must still reject the input.
      let huge=(when F is float64:F(1e200) else:F(1e20))
      let tiny=(when F is float64:1e-200 else:1e-20)
      let hq=fullOf[F]([1,1,1,64],huge)
      for lane in 0..<31:
        let hk=zerosOf[F]([1,1,31,64])
        hk.basePtr[lane*64+63]=huge
        let cache=newTypedKvCache(1,1,64,9,31,F,pageSize=31)
        cache.appendKv(hk,patterned([1,1,31,9],lane,F))
        let refY=typedAttentionCached(hq,cache,typedAttentionConfig(true,scale=tiny,kernel=takScalar))
        let y=typedAttentionCached(hq,cache,typedAttentionConfig(true,scale=tiny))
        sameDecodeBits(y,refY)
        let st=lastTypedAttentionStats()
        if native:doAssert st.scoreReplayKeys==1 and st.scoreScalarKeys==1 and st.scoreVectorKeys==30
        reject:discard typedAttentionCached(hq,cache,typedAttentionConfig(true,scale=1))
    ctx.shutdown()
  echo "PASS cached decode remainders, windowed pages, exact overflow replay and budgets ",F

decodeRemainders(float32)
decodeRemainders(float64)

proc tokenMajor[F:SomeFloat](x:TensorOf[F]):TensorOf[F] =
  let b=x.shape[0];let h=x.shape[1];let t=x.shape[2];let d=x.shape[3]
  let storage=emptyOf[F]([b*t*h*d+1])
  for bi in 0..<b:
    for hi in 0..<h:
      for ti in 0..<t:
        for z in 0..<d:
          storage.basePtr[1+((bi*t+ti)*h+hi)*d+z]=x.basePtr[((bi*h+hi)*t+ti)*d+z]
  unsafeTensorOf(storage.unsafeStorage,x.shape,[t*h*d,d,h*d,1],1)

proc decodeWidths[F:SomeFloat](_:typedesc[F]) =
  let v=patterned([1,1,37,17],5,F)
  for be in [backendScalar,backendAuto,backendAvx2,backendAvx512,backendNeon]:
    let ctx=newExecutionContext(threads=2,backend=be)
    withContext(ctx):
      let native=orderedAttentionDispatch(F is float64).scores!=nil
      for d in [15,16,17,18,19,20,21,22,23,28,30,32,34,48,63,65,80,96,129,192,255,256,257]:
        let q=tokenMajor(patterned([1,2,1,d],7,F))
        let k=patterned([1,1,37,d],8,F)
        let cache=newTypedKvCache(1,1,d,17,37,F,pageSize=31)
        cache.appendKv(k,v)
        let expected=typedAttentionCached(q,cache,typedAttentionConfig(true,window=35,kernel=takScalar))
        let outp=typedAttentionCached(q,cache,typedAttentionConfig(true,window=35))
        let st=lastTypedAttentionStats()
        sameDecodeBits(outp,expected)
        doAssert st.scoreVectorKeys==(if native and d in 16..256:70 else:0)
        doAssert st.scoreScalarKeys+st.scoreVectorKeys==70 and st.scoreReplayKeys==0
        # Preserve admission and work estimates outside single-token cache reads.
        discard typedAttentionForward(q,k,v,typedAttentionConfig(true),false)
        doAssert lastTypedAttentionStats().scoreVectorKeys==0
        discard typedAttentionCached(patterned([1,2,2,d],1,F),cache)
        doAssert lastTypedAttentionStats().scoreVectorKeys==0
    ctx.shutdown()
  echo "PASS cached decode feature widths, scalar boundaries, strides and prefill ",F

decodeWidths(float32)
decodeWidths(float64)

proc wideQualify[F:SomeFloat](_:typedesc[F]) =
  let wide=parseFile("tests/fixtures/typed_attention_wide.json")
  for c in wide:
    let b=c["b"].getInt();let h=c["h"].getInt();let g=c["g"].getInt()
    let nq=c["q"].getInt();let nk=c["k"].getInt()
    let dk=c["dk"].getInt();let dv=c["dv"].getInt()
    let q=patterned([b,h,nq,dk],1,F);let k=patterned([b,g,nk,dk],2,F)
    let v=patterned([b,g,nk,dv],3,F);let dy=patterned([b,h,nq,dv],4,F)
    let cfg=typedAttentionConfig(c["causal"].getBool(),c["start"].getInt(),
      c["window"].getInt(),c["scale"].getFloat())
    var scalar=cfg;scalar.kernel=takScalar
    let refFw=typedAttentionForward(q,k,v,scalar)
    let refGrad=typedAttentionBackward(refFw.cache,dy)
    let r=c["oracle"];let name=c["name"].getStr()
    check(refFw.output,r["output"],name & " scalar")
    sampled(refGrad.dq,r["dq"],name & " dq scalar")
    sampled(refGrad.dk,r["dk"],name & " dk scalar")
    sampled(refGrad.dv,r["dv"],name & " dv scalar")
    for backend in [backendScalar,backendAuto,backendAvx2,backendAvx512,backendNeon]:
      for threads in [1,4]:
        let ctx=newExecutionContext(threads=threads,backend=backend,deterministic=true)
        withContext(ctx):
          for mode in [takAuto,takScoreOnly,takValuesOnly]:
            var conf=cfg;conf.kernel=mode
            let fw=typedAttentionForward(q,k,v,conf)
            let st=lastTypedAttentionStats()
            let active=orderedAttentionDispatch(F is float64)
            if active.scores!=nil:
              doAssert st.isa==ctx.isa
              if mode!=takValuesOnly:doAssert st.scoreVectorKeys>0
              else:doAssert st.scoreVectorKeys==0
              if mode!=takScoreOnly:doAssert st.valueVectorTiles>0
              else:doAssert st.valueVectorTiles==0
            else:
              doAssert st.isa==isaScalar and st.scoreVectorKeys==0 and st.valueVectorTiles==0
            sameOrdered(fw.output,refFw.output,name & " forward " & $ctx.isa & " " & $mode)
            let d=typedAttentionBackward(fw.cache,dy)
            sameOrdered(d.dq,refGrad.dq,name & " dq")
            sameOrdered(d.dk,refGrad.dk,name & " dk")
            sameOrdered(d.dv,refGrad.dv,name & " dv")
            if mode==takAuto and threads==1:
              check(fw.output,r["output"],name & " auto")
              sampled(d.dq,r["dq"],name & " dq auto")
              sampled(d.dk,r["dk"],name & " dk auto")
              sampled(d.dv,r["dv"],name & " dv auto")
          # Transformer head views have interleaved token strides and may
          # begin at an unaligned offset; contiguous features are eligible.
          let interleaved=typedAttentionForward(tokenMajor(q),tokenMajor(k),tokenMajor(v),cfg,false)
          let interStats=lastTypedAttentionStats()
          if orderedAttentionDispatch(F is float64).scores!=nil:
            doAssert interStats.scoreVectorKeys>0 and interStats.valueVectorTiles>0
          sameOrdered(interleaved.output,refFw.output,name & " token-major offset")
          # Strided feature dimension rejects SIMD score and value access.
          let view=typedAttentionForward(strided(q),strided(k),strided(v),cfg,false)
          let viewStats=lastTypedAttentionStats()
          doAssert viewStats.scoreVectorKeys==0 and viewStats.valueVectorTiles==0
          sameOrdered(view.output,refFw.output,name & " strided")
          # With odd pages and a causal window crossing their boundaries,
          # scalar and native paths must have identical tiling/order.
          for pageSize in [1,17,64]:
            let cache=newTypedKvCache(b,g,dk,dv,nk,F,pageSize=min(pageSize,nk))
            let part=nk div 2
            cache.appendKv(unsafeSlice(k,2,0,part),unsafeSlice(v,2,0,part))
            cache.appendKv(unsafeSlice(k,2,part,nk),unsafeSlice(v,2,part,nk))
            let before=cache.kvStats
            let refPaged=typedAttentionCached(q,cache,scalar)
            resetTensorAllocationCount()
            let outp=typedAttentionCached(q,cache,cfg)
            doAssert tensorAllocationCount()==1 and cache.kvStats==before
            sameOrdered(outp,refPaged,name & " paged " & $pageSize)
            check(outp,r["output"],name & " paged")
        ctx.shutdown()
    echo "wide ",name," ",(when F is float64:"FP64" else:"FP32"),": ordered ISA, full VJP parity, oracle, strides, pages and tails PASS"
  # Products overflow in native dtype, but the original scaled-operand replay
  # must recover finite scores, and reject the unrecoverable unscaled case.
  let huge=(when F is float64:F(1e200) else:F(1e20))
  let tiny=(when F is float64:1e-200 else:1e-20)
  let q=fullOf[F]([1,1,1,64],huge);let k=fullOf[F]([1,1,17,64],huge)
  let v=patterned([1,1,17,67],3,F)
  let scalar=typedAttentionConfig(scale=tiny,kernel=takScalar)
  let fast=typedAttentionConfig(scale=tiny)
  let expected=typedAttentionForward(q,k,v,scalar,false).output
  let ctx=newExecutionContext(threads=1)
  withContext(ctx):
    let y=typedAttentionForward(q,k,v,fast,false).output
    let st=lastTypedAttentionStats()
    if orderedAttentionDispatch(F is float64).scores!=nil:
      doAssert st.scoreReplayKeys>0 and st.scoreVectorKeys==0 and st.scoreScalarKeys==17
    sameOrdered(y,expected,"scaled overflow replay")
    reject:discard typedAttentionForward(q,k,v,typedAttentionConfig(scale=1),false)
    reject:discard typedAttentionForward(q,k,v,typedAttentionConfig(scale=1,kernel=takScalar),false)
  ctx.shutdown()
  echo "score overflow replay/rejection ",(when F is float64:"FP64" else:"FP32")," PASS"

  # Cancellation defeats naive same-dtype sums. Its exact score is known:
  # 21 repetitions of (+big, small, -big) with q == 1.
  let cq=onesOf[F]([1,1,1,64]);let ck=zerosOf[F]([1,1,17,64])
  let big=(when F is float64:F(1e16) else:F(1e8))
  var ws:array[17,float64];var den=0.0
  for i in 0..<17:
    let small=F(i mod 7-3)/F(128)
    for j in 0..<21:
      ck.basePtr[i*64+j*3]=big
      ck.basePtr[i*64+j*3+1]=small
      ck.basePtr[i*64+j*3+2]= -big
    ws[i]=exp(21.0*float64(small));den+=ws[i]
  let cv=patterned([1,1,17,67],7,F)
  let a=typedAttentionForward(cq,ck,cv,typedAttentionConfig(scale=1,kernel=takScalar),false).output
  let z=typedAttentionForward(cq,ck,cv,typedAttentionConfig(scale=1),false).output
  sameOrdered(a,z,"severe cancellation")
  for j in 0..<67:
    var e=0.0
    for i in 0..<17:e+=(ws[i]/den)*float64(cv.basePtr[i*67+j])
    doAssert abs(float64(z.basePtr[j])-e)<(when F is float64:2e-14 else:2e-6)
  # Small accelerated shapes should not wake the worker pool; long contexts
  # can still exploit its configured capacity. Compare both to scalar.
  let sched=newExecutionContext(threads=4)
  withContext(sched):
    if orderedAttentionDispatch(F is float64).scores!=nil:
      for n in [128,2048]:
        let sq=patterned([1,4,1,64],1,F)
        let sk=patterned([1,1,n,64],2,F);let sv=patterned([1,1,n,64],3,F)
        let sy=typedAttentionForward(sq,sk,sv,typedAttentionConfig(),false).output
        let stats=lastTypedAttentionStats()
        if n==128:doAssert stats.workerChunks==1
        else:doAssert stats.workerChunks>1
        sameOrdered(sy,typedAttentionForward(sq,sk,sv,typedAttentionConfig(kernel=takScalar),false).output,
          "adaptive launch")
  sched.shutdown()
  echo "compensated cancellation and adaptive launch ",(when F is float64:"FP64" else:"FP32")," PASS"

proc backwardCancellation[F:SomeFloat](_:typedesc[F]) =
  # Exact dyadic products, exact uniform softmax: isolated cancellation in
  # all three gradients, including dQ across the key-tile boundary.
  let big=(when F is float64:F(18014398509481984.0) else:F(33554432.0))
  let q=zerosOf[F]([1,1,1,64]);let k=zerosOf[F]([1,1,128,64])
  let v=zerosOf[F]([1,1,128,67]);let gy=zerosOf[F]([1,1,1,67])
  k.basePtr[0]=big;k.basePtr[63*64]=F(1);k.basePtr[64*64]= -big
  for j in [0,63,64]:v.basePtr[j*67]=F(1)
  v.basePtr[127*67]=F(-3);gy.basePtr[0]=F(128)
  let ctx=newExecutionContext(threads=4,deterministic=true)
  withContext(ctx):
    for accum in [tgaCompensated,tgaNative]:
      let expected=if accum==tgaCompensated:F(1) else:F(0)
      let refCfg=typedAttentionConfig(scale=1,kernel=takScalar,gradientAccumulation=accum)
      let cfg=typedAttentionConfig(scale=1,gradientAccumulation=accum)
      let fw=typedAttentionForward(q,k,v,cfg)
      let refD=typedAttentionBackward(typedAttentionForward(q,k,v,refCfg).cache,gy)
      let grad=typedAttentionBackward(fw.cache,gy)
      let st=lastTypedAttentionBackwardStats()
      doAssert grad.dq.basePtr[0]==expected and refD.dq.basePtr[0]==expected
      doAssert st.scoreVectorKeys+st.scoreScalarKeys==128
      doAssert st.dpVectorKeys+st.dpScalarKeys==128
      doAssert st.deltaBytes==float64(sizeof(F))
      doAssert st.correctionBytes==(if accum==tgaCompensated:
        float64((64+64*(64+67))*sizeof(F)) else:0.0)
      if orderedAttentionDispatch(F is float64).scores!=nil:
        doAssert st.scoreVectorKeys>0 and st.updateVectorTiles>0 and st.updateScalarTiles>0
      sameOrdered(grad.dq,refD.dq,"cancellation Q");sameOrdered(grad.dk,refD.dk,"cancellation K")
      sameOrdered(grad.dv,refD.dv,"cancellation V")
      var splitCfg=cfg;splitCfg.backwardSchedule=tbsSplit
      splitCfg.backwardScratchBytes=2*TypedAttentionTile*sizeof(F)
      let splitD=typedAttentionBackward(typedAttentionForward(q,k,v,splitCfg).cache,gy)
      doAssert splitD.dq.basePtr[0]==expected
      sameOrdered(splitD.dq,grad.dq,"split cancellation Q")
      sameOrdered(splitD.dk,grad.dk,"split cancellation K")
      sameOrdered(splitD.dv,grad.dv,"split cancellation V")
      splitCfg.backwardLayout=tblPairs
      let pairD=typedAttentionBackward(typedAttentionForward(q,k,v,splitCfg).cache,gy)
      doAssert pairD.dq.basePtr[0]==expected
      sameOrdered(pairD.dq,grad.dq,"pair cancellation Q")
      sameOrdered(pairD.dk,grad.dk,"pair cancellation K")
      sameOrdered(pairD.dv,grad.dv,"pair cancellation V")
      let stridedGrad=typedAttentionBackward(fw.cache,strided(gy))
      doAssert lastTypedAttentionBackwardStats().updateVectorTiles==0
      sameOrdered(stridedGrad.dq,grad.dq,"strided upstream Q")
      sameOrdered(stridedGrad.dk,grad.dk,"strided upstream K")
      sameOrdered(stridedGrad.dv,grad.dv,"strided upstream V")
      # Across shared query heads: dK is (+big, 1, -big) times ±1.
      let q2=zerosOf[F]([1,3,1,64]);let k2=zerosOf[F]([1,1,2,64])
      let v2=zerosOf[F]([1,1,2,64]);let g2=zerosOf[F]([1,3,1,64])
      for i,x in [big,F(1),-big]:q2.basePtr[i*64]=x;g2.basePtr[i*64]=F(2)
      v2.basePtr[0]=F(1);v2.basePtr[64]=F(-1)
      let d2=typedAttentionBackward(typedAttentionForward(q2,k2,v2,cfg).cache,g2)
      doAssert d2.dk.basePtr[0]==expected and d2.dk.basePtr[64] == (-expected)
      let split2=typedAttentionBackward(typedAttentionForward(q2,k2,v2,splitCfg).cache,g2)
      doAssert split2.dk.basePtr[0]==expected and split2.dk.basePtr[64] == (-expected)
      # Single key: p=1 exactly, dV sums across queries and shared heads.
      let q3=zerosOf[F]([1,3,1,64]);let k3=zerosOf[F]([1,1,1,64])
      let v3=zerosOf[F]([1,1,1,64]);let g3=zerosOf[F]([1,3,1,64])
      for i,x in [big,F(1),-big]:
        for z in 0..<64:g3.basePtr[i*64+z]=x
      let d3=typedAttentionBackward(typedAttentionForward(q3,k3,v3,cfg).cache,g3)
      for z in 0..<64:doAssert d3.dv.basePtr[z]==expected
      let split3=typedAttentionBackward(typedAttentionForward(q3,k3,v3,splitCfg).cache,g3)
      for z in 0..<64:doAssert split3.dv.basePtr[z]==expected
      # Two equally weighted keys: both pair-owned dV accumulators must
      # preserve the cancellation across heads, not combine their sums.
      let k4=zerosOf[F]([1,1,2,64])
      let pair4=typedAttentionBackward(typedAttentionForward(q3,k4,k4,splitCfg).cache,g3)
      for z in 0..<128:doAssert pair4.dv.basePtr[z]==expected/F(2)
    # A zero probability must not use a speculative, overflowing dP.
    let zq1=zerosOf[F]([1,1,1,64]);zq1.basePtr[0]=F(1)
    let zk1=zerosOf[F]([1,1,64,64]);let zv1=zerosOf[F]([1,1,64,64])
    let large=(when F is float64:F(1e308) else:F(3e38))
    for j in 1..<64:zk1.basePtr[j*64]=F(-1000);zv1.basePtr[j*64]=large
    let zg=zerosOf[F]([1,1,1,64]);zg.basePtr[0]=large
    let zeroCfg=typedAttentionConfig(scale=1)
    let zeroD=typedAttentionBackward(typedAttentionForward(zq1,zk1,zv1,zeroCfg).cache,zg)
    doAssert zeroD.dv.basePtr[0]==large and zeroD.dv.basePtr[64]==F(0)
    # Backward score overflow recovery must exercise the same strict replay.
    let huge=(when F is float64:F(1e200) else:F(1e20))
    let small=(when F is float64:1e-200 else:1e-20)
    let rq=fullOf[F]([1,1,1,64],huge);let rk=fullOf[F]([1,1,64,64],huge)
    let rv=patterned([1,1,64,64],7,F);let rg=patterned([1,1,1,64],3,F)
    let fastR=typedAttentionBackward(typedAttentionForward(rq,rk,rv,typedAttentionConfig(scale=small)).cache,rg)
    let replay=lastTypedAttentionBackwardStats()
    if orderedAttentionDispatch(F is float64).scores!=nil:
      doAssert replay.scoreReplayKeys==64 and replay.scoreVectorKeys==0
    let refR=typedAttentionBackward(typedAttentionForward(rq,rk,rv,
      typedAttentionConfig(scale=small,kernel=takScalar)).cache,rg)
    sameOrdered(fastR.dq,refR.dq,"backward score replay dQ")
    sameOrdered(fastR.dk,refR.dk,"backward score replay dK")
    sameOrdered(fastR.dv,refR.dv,"backward score replay dV")
    let splitR=typedAttentionBackward(typedAttentionForward(rq,rk,rv,
      typedAttentionConfig(scale=small,backwardSchedule=tbsSplit,backwardLayout=tblPairs)).cache,rg)
    sameOrdered(splitR.dq,refR.dq,"split score replay dQ")
    sameOrdered(splitR.dk,refR.dk,"split score replay dK")
    sameOrdered(splitR.dv,refR.dv,"split score replay dV")
    # Finite input but an unrepresentable gradient must reject; no
    # published partial output or fallback to a different precision.
    let u=fullOf[F]([1,2,1,64],(when F is float64:F(1e308) else:F(3e38)))
    let zq=zerosOf[F]([1,2,1,64]);let zk=zerosOf[F]([1,1,1,64])
    let fw=typedAttentionForward(zq,zk,zk)
    reject:discard typedAttentionBackward(fw.cache,u)
  ctx.shutdown()
  # VJP allocations obey memory limits, releasing partial scratch on error.
  let fw=typedAttentionForward(q,k,v)
  let probe=newExecutionContext(threads=1,memoryLimit=1_000_000)
  withContext(probe):discard typedAttentionBackward(fw.cache,gy)
  let peak=probe.memoryPeakUsed
  doAssert peak>1 and probe.memoryUsed==0
  probe.shutdown()
  let tight=newExecutionContext(threads=1,memoryLimit=peak-1)
  var failed=false
  withContext(tight):
    try:discard typedAttentionBackward(fw.cache,gy)
    except MemoryLimitError:failed=true
  doAssert failed and tight.memoryUsed==0
  tight.shutdown()
  echo "Exact cancellation dQ/dK/dV, bounded correction, strided fallback, overflow and budget ",
    (when F is float64:"FP64" else:"FP32")," PASS"

qualify(float32)
qualify(float64)
echo "FP32 coefficients checked: ",counts[0]," max abs: ",maxima[0]
echo "FP64 coefficients checked: ",counts[1]," max abs: ",maxima[1]
for i in 0..1:
  echo "Attention gradient policy FP",(if i==0:32 else:64)," n=",gradCounts[i],
    " native MAE=",gradNativeAbs[i]/float64(gradCounts[i])," compensated MAE=",gradAbs[i]/float64(gradCounts[i]),
    " native max=",gradNativeMax[i]," compensated max=",gradMax[i]
echo "Typed attention: Decimal, autograd, views, KV lifecycle, allocation rollback and worker repeatability PASS"
# Keep separate maxima/counts; small immutable fixture is directly comparable
# with the previous campaign and still provides the original Torch observations.
counts=[0,0];maxima=[0.0,0.0]
wideQualify(float32)
wideQualify(float64)
backwardCancellation(float32)
backwardCancellation(float64)
echo "Wide FP32 Decimal coefficients checked: ",counts[0]," max abs: ",maxima[0]
echo "Wide FP64 Decimal coefficients checked: ",counts[1]," max abs: ",maxima[1]
if paramCount()>0: writeFile(paramStr(1),$obs & "\n")

proc realCallTuning[F:SomeFloat](_:typedesc[F]) =
  # Odd causal offset and sliding window; no proxy or second VJP.
  let q=patterned([1,4,19,64],11,F)
  let k=patterned([1,2,47,64],12,F)
  let v=patterned([1,2,47,128],13,F)
  let dy=patterned([1,4,19,128],14,F)
  let ctx=newExecutionContext(threads=2,backend=backendAuto)
  for window in [23,31]:
    let config=typedAttentionConfig(causal=true,queryStart=13,window=window)
    let refc=typedAttentionConfig(causal=true,queryStart=13,window=window,kernel=takScalar)
    let cache=typedAttentionForward(q,k,v,config).cache
    let expected=typedAttentionBackward(typedAttentionForward(q,k,v,refc).cache,dy)
    withContext(ctx):
      var settled:CpuIsa
      for i in 0..OrderedTuneCalls+1:
        let g=typedAttentionBackward(cache,dy)
        let st=lastTypedAttentionBackwardStats()
        sameOrdered(g.dq,expected.dq,"real-call dQ")
        sameOrdered(g.dk,expected.dk,"real-call dK")
        sameOrdered(g.dv,expected.dv,"real-call dV")
        if ctx.isa==isaAvx512Fma and orderedTuningAllowed():
          doAssert st.tuning.completed==min(i+1,OrderedTuneCalls)
          if i<2:doAssert st.tuning.phase==otpWarmup
          elif i<OrderedTuneCalls:doAssert st.tuning.phase==otpSample
          else:
            doAssert st.tuning.phase==otpSettled and st.tuning.avx2Ns>0 and st.tuning.avx512Ns>0
            if i==OrderedTuneCalls:settled=st.isa
            else:doAssert st.isa==settled
        else:doAssert st.tuning.phase==otpBypass
    let fixed=newExecutionContext(threads=2,backend=backendAvx512)
    withContext(fixed):
      discard typedAttentionBackward(cache,dy)
      doAssert lastTypedAttentionBackwardStats().tuning.phase==otpBypass
    fixed.shutdown()
  ctx.shutdown()
  echo "Real backward tuning: isolated window keys, completed trials, stable selection and explicit bypass PASS"

realCallTuning(float32)
realCallTuning(float64)

# Same-ISA schedule parity is bitwise on every architecture, including
# negative zero. Cross-ISA tests above retain their historical ARM tolerance.
proc identicalSchedule[F:SomeFloat](a,b:TypedAttentionGradients[F]) =
  for (x,y) in [(a.dq,b.dq),(a.dk,b.dk),(a.dv,b.dv)]:
    doAssert x.shape==y.shape
    for i in 0..<x.numel:
      when F is float64:
        doAssert cast[uint64](x.basePtr[i])==cast[uint64](y.basePtr[i]),"split FP64 @" & $i
      else:
        doAssert cast[uint32](x.basePtr[i])==cast[uint32](y.basePtr[i]),"split FP32 @" & $i

proc splitSchedule[F:SomeFloat](_:typedesc[F]) =
  # MQA; multi-batch GQA window with an unreachable suffix and uneven widths;
  # noncausal asymmetric attention; entirely scalar feature tails.
  for (b,h,g,n,m,kw,vw,causal,start,window) in [
      (1,4,1,65,129,64,67,true,-1,0),
      (2,4,2,37,137,65,64,true,13,23),
      (1,4,2,33,131,128,64,false,-1,0),
      (1,3,3,7,19,3,5,true,-1,4),(1,2,1,5,7,5,3,true,0,1)]:
    let q=patterned([b,h,n,kw],11,F);let k=patterned([b,g,m,kw],12,F)
    let v=patterned([b,g,m,vw],13,F);let gy=patterned([b,h,n,vw],14,F)
    let tile=min(m,TypedAttentionTile)
    let cap=2*b*h*n*tile*sizeof(F)
    var visible=0
    for i in 0..<n:
      let hi=if causal:(if start == -1:m-n else:start)+i+1 else:m
      visible+=b*h*(if window>0:min(window,hi) else:hi)
    for mode in [tgaNative,tgaCompensated]:
      let cfg=typedAttentionConfig(causal,start,window,gradientAccumulation=mode,backwardSchedule=tbsGroups)
      var scfg=cfg;scfg.backwardSchedule=tbsSplit;scfg.backwardScratchBytes=cap;scfg.backwardStaging=tasRectangular
      let cache=typedAttentionForward(q,k,v,cfg).cache
      scfg.backwardLayout=tblRows
      let rowCache=typedAttentionForward(q,k,v,scfg).cache
      scfg.backwardLayout=tblPairs
      let pairCache=typedAttentionForward(q,k,v,scfg).cache
      for be in [backendScalar,backendAvx2,backendAvx512,backendNeon]:
        let want=case be
          of backendAvx2:isaAvx2Fma
          of backendAvx512:isaAvx512Fma
          of backendNeon:isaNeon
          else:isaScalar
        if be!=backendScalar and (resolveBackend(be)!=want or orderedAttentionDispatch(F is float64,want).queryGrad==nil):continue
        for threads in (if be==backendScalar: @[1,4] else: @[1,4,8]):
          let ctx=newExecutionContext(threads=threads,backend=be,deterministic=true,memoryLimit=32*1024*1024)
          withContext(ctx):
            let refg=typedAttentionBackward(cache,gy)
            let supported=orderedAttentionDispatch(F is float64).queryGrad!=nil
            for (splitCache,layout) in [(rowCache,tblRows),(pairCache,tblPairs)]:
              for dy in [gy,tokenMajor(gy),strided(gy)]:
                let d=typedAttentionBackward(splitCache,dy)
                let st=lastTypedAttentionBackwardStats()
                identicalSchedule(d,refg)
                doAssert st.scoreVectorKeys+st.scoreScalarKeys==visible
                doAssert st.dpVectorKeys+st.dpScalarKeys==visible
                if supported and dy.strides[3]==1:
                  doAssert st.schedule==tbsSplit and st.stagingBytes==cap
                  doAssert st.layout==layout
                  doAssert st.producerEmptyTiles==0 and st.producerTiles>0
                  if layout==tblRows:doAssert st.stagingProbabilityWrites==visible
                  else:doAssert st.stagingProbabilityWrites>=visible and st.stagingProbabilityWrites<=b*h*n*m
                  if vw in [64,128]:doAssert st.deltaNativeRows==b*h*n
                  else:doAssert st.deltaNativeRows==0
                  doAssert st.deltaReplayRows==0
                  doAssert st.kvPairs*2+st.kvSingles==b*g*m
                  if layout==tblRows:doAssert st.kvPairs==0
                  else:
                    doAssert st.kvPairs==b*g*(m div 2)
                    doAssert st.kvSingles==b*g*(m mod 2)
                  doAssert st.waves==(m+tile-1) div tile
                  doAssert st.queryChunks>=st.waves and st.kvChunks>=st.waves
                  doAssert st.workerChunks==st.queryChunks+st.kvChunks
                  doAssert st.correctionBytes==(if mode==tgaCompensated:float64(q.numel*sizeof(F)) else:0.0)
                  if threads>1 and b*h*n*tile*(kw+vw)>=65536:
                    doAssert st.queryChunks>st.waves and st.kvChunks>st.waves
                else:
                  doAssert st.schedule==tbsGroups and st.stagingBytes==0
            # Explicit cap below one tile must preserve the baseline rather
            # than allocating outside the limit. Same cache can retry safely.
            scfg.backwardScratchBytes=1
            let tiny=typedAttentionForward(q,k,v,scfg).cache
            identicalSchedule(typedAttentionBackward(tiny,gy),refg)
            doAssert lastTypedAttentionBackwardStats().schedule==tbsGroups
            scfg.backwardScratchBytes=cap
          ctx.shutdown()
          doAssert ctx.memoryUsed==0
    echo "Split schedule bitwise, multi-wave, both accumulations, masks, KV/head strides, cap: ",b,"/",h,"/",g," ",n,"x",m," ",kw,"/",vw," ",(when F is float64:"FP64" else:"FP32")," PASS"

  # Automatic underfilled MQA and budget fallback. Limit is calibrated on
  # the group VJP payload (not on the setup/cache allocations).
  let q=patterned([1,4,128,64],1,F);let k=patterned([1,1,128,64],2,F)
  let v=patterned([1,1,128,64],3,F);let gy=patterned([1,4,128,64],4,F)
  let groups=typedAttentionForward(q,k,v,typedAttentionConfig(causal=true,backwardSchedule=tbsGroups)).cache
  let auto=typedAttentionForward(q,k,v,typedAttentionConfig(causal=true,backwardTuning=tbtLegacy)).cache
  let ctx=newExecutionContext(threads=4,backend=backendAuto,memoryLimit=32*1024*1024)
  withContext(ctx):
    let refg=typedAttentionBackward(groups,gy)
    let supported=orderedAttentionDispatch(F is float64).queryGrad!=nil
    var settled=tbsGroups
    var settledLayout=tblRows
    const order=[0,1,2,1,2,0,2,0,1,0,1,2]
    func wins(x,y:array[3,int64];ratio:float64):bool =
      var votes=0
      for i in 0..2:
        doAssert min(x[i],y[i])>0
        if float64(x[i])*ratio<float64(y[i]):inc votes
      let mx=max(min(x[0],x[1]),min(max(x[0],x[1]),x[2]))
      let my=max(min(y[0],y[1]),min(max(y[0],y[1]),y[2]))
      votes>=2 and float64(mx)*ratio<float64(my)
    for rep in 0..<15:
      identicalSchedule(typedAttentionBackward(auto,gy),refg)
      let st=lastTypedAttentionBackwardStats()
      if supported:
        doAssert st.scheduleTuning.arms==3
        doAssert st.scheduleTuning.completed==min(rep+1,12)
        if rep<12:
          doAssert st.schedule==(if order[rep]==0:tbsGroups else:tbsSplit)
          doAssert st.layout==(if order[rep]==2:tblPairs else:tblRows)
          doAssert st.tuning.phase==otpBypass
          if rep<3:doAssert st.scheduleTuning.phase==tspWarmup
          else:doAssert st.scheduleTuning.phase==tspSample
          if rep==11:
            let a=st.scheduleTuning.groupsNs;let b=st.scheduleTuning.splitNs;let c=st.scheduleTuning.pairNs
            if wins(b,a,1.10):settled=tbsSplit
            if wins(c,a,1.10) and (settled==tbsGroups or wins(c,b,1.05)):
              settled=tbsSplit;settledLayout=tblPairs
            doAssert st.scheduleTuning.chosen==settled and st.scheduleTuning.chosenLayout==settledLayout
        else:
          doAssert st.scheduleTuning.phase==tspSettled and st.schedule==settled and st.layout==settledLayout
        if st.schedule==tbsSplit:doAssert st.queryChunks>=4 and st.kvChunks>=4
      else:doAssert st.schedule==tbsGroups and st.scheduleTuning.phase==tspBypass
    # Fixed layouts must use independent two-arm calibrations, with no
    # samples inherited from the three-way entry.
    for layout in [tblRows,tblPairs]:
      let fixed=typedAttentionForward(q,k,v,typedAttentionConfig(causal=true,backwardLayout=layout)).cache
      for rep in 0..<9:
        identicalSchedule(typedAttentionBackward(fixed,gy),refg)
        let st=lastTypedAttentionBackwardStats()
        if supported:
          doAssert st.scheduleTuning.arms==2 and st.scheduleTuning.completed==min(rep+1,8)
          doAssert st.scheduleTuning.pairNs==[0'i64,0,0]
          if st.schedule==tbsSplit:doAssert st.layout==layout
          if rep==8:doAssert st.scheduleTuning.phase==tspSettled
  ctx.shutdown()
  doAssert ctx.memoryUsed==0
  let probe=newExecutionContext(threads=4,memoryLimit=32*1024*1024)
  withContext(probe):discard typedAttentionBackward(groups,gy)
  let peak=probe.memoryPeakUsed
  probe.shutdown()
  doAssert probe.memoryUsed==0
  let tight=newExecutionContext(threads=4,memoryLimit=peak)
  withContext(tight):
    discard typedAttentionBackward(auto,gy)
    doAssert lastTypedAttentionBackwardStats().schedule==tbsGroups
  tight.shutdown()
  doAssert tight.memoryUsed==0
  let tooTight=newExecutionContext(threads=4,memoryLimit=peak-1)
  var failedBudget=false
  withContext(tooTight):
    try:discard typedAttentionBackward(auto,gy)
    except MemoryLimitError:failedBudget=true
  doAssert failedBudget and tooTight.memoryUsed==0
  tooTight.shutdown()

  # Nested jobs must not recursively submit split work. The outer job
  # owns the thread budget even if the cached attention requested split.
  let nestedCache=typedAttentionForward(q,k,v,typedAttentionConfig(causal=true,backwardSchedule=tbsSplit)).cache
  let nested=newExecutionContext(threads=4)
  withContext(nested):
    let refg=typedAttentionBackward(groups,gy)
    parallelForWork(2,1_000_000.0,proc(first,last:int) {.gcsafe.} =
      for j in first..<last:
        let d=typedAttentionBackward(nestedCache,gy)
        doAssert lastTypedAttentionBackwardStats().schedule==tbsGroups
        identicalSchedule(d,refg)
    )
  nested.shutdown()

  # A failed real schedule trial is not a timing sample. Two failures
  # abandon the exact key, and a later finite VJP uses groups without
  # retaining staging or the rejected gradient.
  let aq=zerosOf[F]([1,4,64,64]);let ak=zerosOf[F]([1,1,128,64])
  let ac=typedAttentionForward(aq,ak,ak,typedAttentionConfig(backwardTuning=tbtLegacy)).cache
  let hugeGy=fullOf[F]([1,4,64,64],(when F is float64:F(1e308) else:F(3e38)))
  let benign=zerosOf[F]([1,4,64,64])
  let abandoned=newExecutionContext(threads=4,memoryLimit=8*1024*1024)
  withContext(abandoned):
    if orderedAttentionDispatch(F is float64).queryGrad!=nil:
      for i in 0..<2:
        reject:discard typedAttentionBackward(ac,hugeGy)
      discard typedAttentionBackward(ac,benign)
      let st=lastTypedAttentionBackwardStats()
      doAssert st.schedule==tbsGroups and st.scheduleTuning.phase==tspAbandoned
      doAssert st.scheduleTuning.completed==0 and st.scheduleTuning.failures==2
  abandoned.shutdown()
  doAssert abandoned.memoryUsed==0

  # Zero probability suppresses overflowing dP; nonfinite dV rejects the
  # entire unpublished result. Force split even on a tiny geometry.
  let zq=zerosOf[F]([1,2,1,64]);let zk=zerosOf[F]([1,1,64,64])
  let zv=zerosOf[F]([1,1,64,64]);let zg=zerosOf[F]([1,2,1,64])
  let large=(when F is float64:F(1e308) else:F(3e38))
  zq.basePtr[0]=F(1);zq.basePtr[64]=F(1)
  for j in 1..<64:zk.basePtr[j*64]=F(-1000);zv.basePtr[j*64]=large
  zg.basePtr[0]=large
  let good=typedAttentionForward(zq,zk,zv,typedAttentionConfig(scale=1,backwardSchedule=tbsSplit,backwardLayout=tblPairs)).cache
  let bad=typedAttentionForward(zq,zk,zv,typedAttentionConfig(scale=1,backwardSchedule=tbsGroups)).cache
  let edge=newExecutionContext(threads=4,memoryLimit=4*1024*1024)
  withContext(edge):
    let d=typedAttentionBackward(good,zg)
    identicalSchedule(d,typedAttentionBackward(bad,zg))
    doAssert d.dv.basePtr[0]==large and d.dv.basePtr[64]==F(0)
    zg.basePtr[64]=large
    reject:discard typedAttentionBackward(good,zg)
    zg.basePtr[64]=F(0)
    identicalSchedule(typedAttentionBackward(good,zg),d)
  edge.shutdown()
  doAssert edge.memoryUsed==0
  echo "Automatic split, accounted fallback/rollback, zero-probability overflow and retry PASS"

splitSchedule(float32)
splitSchedule(float64)

# Exercise exact schedule/ISA joint calibration, a complete bounded
# challenger epoch and the no-recheck policy, on real gradient calls.
proc jointAndTails[F:SomeFloat](_:typedesc[F]) =
  let n=129
  let q=patterned([1,4,n,64],7,F);let k=patterned([1,1,n,64],9,F)
  let v=patterned([1,1,n,64],11,F);let gy=patterned([1,4,n,64],13,F)
  let legacy=typedAttentionForward(q,k,v,typedAttentionConfig(causal=true,
    backwardSchedule=tbsGroups,backwardScalarTails=true,backwardScalarDelta=true)).cache
  let adaptive=typedAttentionForward(q,k,v,typedAttentionConfig(causal=true,
    backwardRecheckCalls=2)).cache
  let ctx=newExecutionContext(threads=4,backend=backendAuto,memoryLimit=32*1024*1024)
  withContext(ctx):
    let expected=typedAttentionBackward(legacy,gy)
    let native=orderedAttentionDispatch(F is float64).queryGrad!=nil
    var arms=0
    var initialSeen:array[6,int]
    var probes=0
    for i in 0..<50:
      identicalSchedule(typedAttentionBackward(adaptive,gy),expected)
      let st=lastTypedAttentionBackwardStats()
      let j=st.jointTuning
      doAssert st.scoreVectorKeys+st.scoreScalarKeys==4*n*(n+1) div 2
      doAssert st.dpVectorKeys+st.dpScalarKeys==4*n*(n+1) div 2
      doAssert st.scoreReplayKeys==0 and st.dpReplayKeys==0
      doAssert st.stagingBytes<=TypedAttentionScratchLimit
      if native:
        doAssert st.scoreTailKeys>0 and st.dpTailKeys>0
        doAssert st.scoreTailKeys<=st.scoreScalarKeys and st.dpTailKeys<=st.dpScalarKeys
        arms=j.arms
        doAssert arms in [3,6] and j.executedArm in 0..<arms
        doAssert st.schedule==(if j.executedArm mod 3==0:tbsGroups else:tbsSplit)
        doAssert st.layout==(if j.executedArm mod 3==2:tblPairs else:tblRows)
        if j.executedArm>=3:doAssert st.isa==isaAvx2Fma
        doAssert st.tuning.phase==otpBypass and st.scheduleTuning.phase==tspBypass
        if i<6*arms:
          inc initialSeen[j.executedArm]
          doAssert j.completed==i+1
          doAssert j.phase==(if i<arms:jtpWarmup else:jtpSample)
        else:
          doAssert j.completed==6*arms
          if j.phase in [jtpProbeWarmup,jtpProbeSample]:inc probes
          doAssert j.phase in [jtpSettled,jtpProbeWarmup,jtpProbeSample]
          doAssert j.chosenArm in 0..<arms
      else:
        doAssert j.phase==jtpBypass and st.scoreTailKeys==0 and st.dpTailKeys==0
    if native:
      for i in 0..<arms:doAssert initialSeen[i]==6
      doAssert probes>=8 and lastTypedAttentionBackwardStats().jointTuning.rechecks>=1
    if native:
      let replica=typedAttentionForward(q,k,v,typedAttentionConfig(causal=true,
        backwardRecheckCalls=2,backwardTuneReplica=1)).cache
      identicalSchedule(typedAttentionBackward(replica,gy),expected)
      let fresh=lastTypedAttentionBackwardStats().jointTuning
      doAssert fresh.phase==jtpWarmup and fresh.completed==1 and fresh.executedArm==0
      identicalSchedule(typedAttentionBackward(adaptive,gy),expected)
      doAssert lastTypedAttentionBackwardStats().jointTuning.completed==6*arms
    # Two-arm opt-in geometry policy: 12 real warm/sample calls, bounded
    # challengers, identical arithmetic and resolved ISA, no extra VJP.
    let anchor=typedAttentionForward(q,k,v,typedAttentionConfig(causal=true,
      backwardTuning=tbtAnchored,backwardRecheckCalls=2)).cache
    var initial:array[2,int]
    for i in 0..<24:
      identicalSchedule(typedAttentionBackward(anchor,gy),expected)
      let st=lastTypedAttentionBackwardStats()
      let j=st.jointTuning
      if native:
        doAssert j.arms==2 and j.executedArm in 0..1
        doAssert st.schedule==(if j.executedArm==0:tbsGroups else:tbsSplit)
        doAssert st.layout==(if j.executedArm==1:tblPairs else:tblRows)
        doAssert j.completed==min(i+1,12)
        doAssert st.stagingBytes<=TypedAttentionScratchLimit
        if i<12:inc initial[j.executedArm]
      else:doAssert j.phase==jtpBypass
    if native:
      doAssert initial==[6,6]
      doAssert lastTypedAttentionBackwardStats().jointTuning.rechecks>=1
    # Compare every possible last-lane count, including AVX512 width-1.
    # Offset causal windows exercise nonzero starting key pointers.
    for width in [64,128]:
      let x=patterned([1,2,17,width],19,F)
      let y=patterned([1,1,33,width],23,F)
      let z=patterned([1,1,33,width],29,F)
      let u=patterned([1,2,17,width],31,F)
      for window in [0,7,17]:
        let refc=typedAttentionForward(x,y,z,typedAttentionConfig(causal=true,
          queryStart=16,window=window,backwardSchedule=tbsGroups,backwardScalarTails=true)).cache
        let newc=typedAttentionForward(x,y,z,typedAttentionConfig(causal=true,
          queryStart=16,window=window,backwardSchedule=tbsGroups)).cache
        identicalSchedule(typedAttentionBackward(newc,u),typedAttentionBackward(refc,u))
    if native:
      let aq=zerosOf[F]([1,4,64,64]);let ak=zerosOf[F]([1,1,129,64])
      let ac=typedAttentionForward(aq,ak,ak,typedAttentionConfig(backwardRecheckCalls=3)).cache
      let huge=fullOf[F]([1,4,64,64],(when F is float64:F(1e308) else:F(3e38)))
      for i in 0..<2:
        reject:discard typedAttentionBackward(ac,huge)
      discard typedAttentionBackward(ac,zerosOf[F]([1,4,64,64]))
      let j=lastTypedAttentionBackwardStats().jointTuning
      doAssert j.phase==jtpAbandoned and j.completed==0 and j.failures==2
  ctx.shutdown()
  doAssert ctx.memoryUsed==0
  echo "Joint ISA/layout tuning, bounded recheck, native score tails and retry PASS"

jointAndTails(float32)
jointAndTails(float64)

# Deliberately reuse waves across an offset one-key window, odd pair endpoints
# and an unreachable suffix. The bounds profile poisons the entire p/ds
# allocation on each wave; any unintended consumer read becomes nonfinite.
proc sparseStaging[F:SomeFloat](_:typedesc[F]) =
  for (n,m,start,window,causal) in [(17,139,65,1,true),(17,139,63,3,true),
      (17,139,119,7,true),(7,19,3,1,true),(17,139,-1,0,false)]:
    let q=patterned([1,4,n,64],1,F);let k=patterned([1,2,m,64],2,F)
    let v=patterned([1,2,m,64],3,F);let dy=tokenMajor(patterned([1,4,n,64],4,F))
    let cap=2*4*n*min(64,m)*sizeof(F)
    var visible=0
    var packed=0
    for i in 0..<n:
      let hi=if causal:start+i+1 else:m
      let lo=if causal and window>0:max(0,hi-window) else:0
      visible+=4*(hi-lo)
      packed+=4*(min(m,((hi+1) div 2)*2)-(lo div 2)*2)
    for mode in [tgaCompensated,tgaNative]:
      let ctx=newExecutionContext(threads=4,backend=backendAuto,memoryLimit=32*1024*1024)
      withContext(ctx):
        let refc=typedAttentionForward(q,k,v,typedAttentionConfig(causal,start,window,
          gradientAccumulation=mode,backwardSchedule=tbsGroups,backwardScalarDelta=true)).cache
        let expected=typedAttentionBackward(refc,dy)
        let native=orderedAttentionDispatch(F is float64).queryGrad!=nil
        for layout in [tblRows,tblPairs]:
          var cfg=typedAttentionConfig(causal,start,window,gradientAccumulation=mode,
            backwardSchedule=tbsSplit,backwardScratchBytes=cap,backwardLayout=layout,
            backwardDenseStaging=true,backwardScalarDelta=true,backwardStaging=tasRectangular)
          let dense=typedAttentionForward(q,k,v,cfg).cache
          identicalSchedule(typedAttentionBackward(dense,dy),expected)
          let old=lastTypedAttentionBackwardStats()
          cfg.backwardDenseStaging=false;cfg.backwardScalarDelta=false
          let sparse=typedAttentionForward(q,k,v,cfg).cache
          for rep in 0..<2:
            identicalSchedule(typedAttentionBackward(sparse,dy),expected)
            let st=lastTypedAttentionBackwardStats()
            if native:
              doAssert st.schedule==tbsSplit and st.stagingBytes==old.stagingBytes
              doAssert st.producerEmptyTiles==0
              doAssert st.producerTiles<=old.producerTiles
              doAssert st.stagingProbabilityWrites==(if layout==tblRows:visible else:packed)
              doAssert old.stagingProbabilityWrites==(if layout==tblRows:4*n*m+visible else:4*n*m)
              doAssert st.deltaNativeRows==4*n and old.deltaNativeRows==0
            else:
              doAssert st.stagingProbabilityWrites==0 and st.deltaNativeRows==0
      ctx.shutdown()
      doAssert ctx.memoryUsed==0
  echo "Sparse masked staging, dense control, delta native parity and exact writes PASS"

sparseStaging(float32)
sparseStaging(float64)

# Fixed-size compact panels have no offset table; group/head addressing
# must stay exact even when the visible span changes at both endpoints.
# Test early/middle/suffix windows, an odd singleton, multiple batches,
# unequal feature widths, token-major dY, explicit small cap and fallback.
proc compactStaging[F:SomeFloat](_:typedesc[F]) =
  for (b,h,g,n,m,kw,vw,start,window) in [
      (2,4,2,17,257,65,67,65,3),(1,4,1,65,513,64,64,448,1),
      (1,4,2,67,193,128,64,1,17),(1,3,1,7,19,3,5,12,2),
      (2,6,2,11,131,64,128,63,5),(1,4,1,65,129,64,64,64,65)]:
    let q=patterned([b,h,n,kw],5,F);let k=patterned([b,g,m,kw],6,F)
    let v=patterned([b,g,m,vw],7,F);let dy=patterned([b,h,n,vw],8,F)
    let tile=min(m,TypedAttentionTile)
    let panelQueries=min(n,window+1)
    let panelRows=b*h*panelQueries
    let cap=2*panelRows*tile*sizeof(F)
    let alo=max(0,start+1-window);let ahi=start+n
    let wlo=(alo div tile)*tile
    let whi=min(m,((ahi+tile-1) div tile)*tile)
    var visible,packed,live:int
    for i in 0..<n:
      let hi=start+i+1;let lo=max(0,hi-window)
      visible+=b*h*(hi-lo)
      packed+=b*h*(min(m,((hi+1) div 2)*2)-(lo div 2)*2)
      live+=b*h*((hi-1) div tile-lo div tile+1)
    for mode in [tgaCompensated,tgaNative]:
      for be in [backendScalar,backendAvx2,backendAvx512,backendNeon]:
        if be!=backendScalar and (resolveBackend(be)==isaScalar or
            orderedAttentionDispatch(F is float64,resolveBackend(be)).kvCompact==nil):continue
        let ctx=newExecutionContext(threads=4,backend=be,memoryLimit=32*1024*1024,deterministic=true)
        withContext(ctx):
          let native=orderedAttentionDispatch(F is float64).kvCompact!=nil
          let rc=typedAttentionForward(q,k,v,typedAttentionConfig(true,start,window,
            backwardSchedule=tbsGroups,gradientAccumulation=mode)).cache
          let expected=typedAttentionBackward(rc,dy)
          for layout in [tblRows,tblPairs]:
            var cfg=typedAttentionConfig(true,start,window,backwardSchedule=tbsSplit,
              backwardLayout=layout,gradientAccumulation=mode,backwardStaging=tasCompact,
              backwardScratchBytes=cap)
            let cc=typedAttentionForward(q,k,v,cfg).cache
            for gy in [dy,tokenMajor(dy),strided(dy)]:
              identicalSchedule(typedAttentionBackward(cc,gy),expected)
              let st=lastTypedAttentionBackwardStats()
              if native and gy.strides[3]==1:
                doAssert st.schedule==tbsSplit and st.compactStaging and not st.fullSpanStaging
                doAssert st.stagingBytes==2*panelRows*min(tile,whi-wlo)*sizeof(F)
                doAssert st.stagingBytes<=cap and st.waves==(whi-wlo+tile-1) div tile
                doAssert st.producerEmptyTiles==0 and st.producerTiles==live
                doAssert st.stagingProbabilityWrites==(if layout==tblRows:visible else:packed)
                doAssert 2*st.kvPairs+st.kvSingles+st.kvSkippedKeys==b*g*m
                let keys=if layout==tblRows:ahi-alo else:min(m,((ahi+1) div 2)*2)-(alo div 2)*2
                doAssert 2*st.kvPairs+st.kvSingles==b*g*keys
                doAssert st.kvSkippedKeys==b*g*(m-keys)
              else:
                doAssert st.schedule==tbsGroups and not st.compactStaging and st.stagingBytes==0
            cfg.backwardScratchBytes=cap-1
            let tiny=typedAttentionForward(q,k,v,cfg).cache
            identicalSchedule(typedAttentionBackward(tiny,dy),expected)
            doAssert lastTypedAttentionBackwardStats().schedule==tbsGroups
        ctx.shutdown()
        doAssert ctx.memoryUsed==0
    echo "Compact split: ",b,"/",h,"/",g," ",n,"x",m," window=",window," ",(when F is float64:"FP64" else:"FP32")," PASS"

  # Automatic narrow-window admission is isolated from the rectangular
  # control. Its group arm must remain available, and every split sample
  # must really use compact storage. No speed-dependent assertions.
  let q=patterned([1,4,129,64],1,F);let k=patterned([1,1,513,64],2,F)
  let v=patterned([1,1,513,64],3,F);let dy=patterned([1,4,129,64],4,F)
  let ctx=newExecutionContext(threads=4,backend=backendAuto,memoryLimit=32*1024*1024)
  withContext(ctx):
    let refc=typedAttentionForward(q,k,v,typedAttentionConfig(true,window=17,backwardSchedule=tbsGroups)).cache
    let expected=typedAttentionBackward(refc,dy)
    let legacy=typedAttentionForward(q,k,v,typedAttentionConfig(true,window=17,backwardStaging=tasRectangular)).cache
    let auto=typedAttentionForward(q,k,v,typedAttentionConfig(true,window=17,backwardRecheckCalls=9)).cache
    identicalSchedule(typedAttentionBackward(legacy,dy),expected)
    doAssert lastTypedAttentionBackwardStats().jointTuning.phase==jtpBypass
    let native=orderedAttentionDispatch(F is float64).kvCompact!=nil
    for _ in 0..<54:
      identicalSchedule(typedAttentionBackward(auto,dy),expected)
      let st=lastTypedAttentionBackwardStats()
      if native:
        doAssert st.jointTuning.arms in [3,6]
        doAssert st.compactStaging==(st.schedule==tbsSplit)
      else:doAssert st.schedule==tbsGroups
    if native:doAssert lastTypedAttentionBackwardStats().jointTuning.rechecks>=1
  ctx.shutdown()
  doAssert ctx.memoryUsed==0

compactStaging(float32)
compactStaging(float64)

proc fullSpanStaging[F:SomeFloat](_:typedesc[F]) =
  let q=patterned([2,4,19,65],2,F);let k=patterned([2,2,131,65],3,F)
  let v=patterned([2,2,131,67],4,F);let dy=tokenMajor(patterned([2,4,19,67],5,F))
  for mode in [tgaCompensated,tgaNative]:
    let ctx=newExecutionContext(threads=4,backend=backendAuto,memoryLimit=32*1024*1024)
    withContext(ctx):
      for layout in [tblRows,tblPairs]:
        var cfg=typedAttentionConfig(backwardSchedule=tbsSplit,backwardLayout=layout,
          backwardScratchBytes=2*2*4*19*64*sizeof(F),gradientAccumulation=mode,backwardStaging=tasRectangular)
        let old=typedAttentionBackward(typedAttentionForward(q,k,v,cfg).cache,dy)
        let baseline=lastTypedAttentionBackwardStats()
        cfg.backwardStaging=tasAuto
        identicalSchedule(typedAttentionBackward(typedAttentionForward(q,k,v,cfg).cache,dy),old)
        doAssert not lastTypedAttentionBackwardStats().fullSpanStaging
        cfg.backwardStaging=tasFullSpan
        identicalSchedule(typedAttentionBackward(typedAttentionForward(q,k,v,cfg).cache,dy),old)
        let st=lastTypedAttentionBackwardStats()
        doAssert st.fullSpanStaging==(st.schedule==tbsSplit)
        doAssert not st.compactStaging and st.stagingBytes==baseline.stagingBytes
        doAssert st.stagingProbabilityWrites==baseline.stagingProbabilityWrites
        doAssert st.producerTiles==baseline.producerTiles and st.kvSkippedKeys==0
    ctx.shutdown()
    doAssert ctx.memoryUsed==0
  echo "Noncausal full-span producer exact parity PASS"
fullSpanStaging(float32)
fullSpanStaging(float64)
