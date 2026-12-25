import std/[json, math, os]
import nimml/core/[tensor, autograd, alloc]
import nimml/ops/typed_attention
import nimml/runtime/execution_context
import nimml/backend/dispatch
import nimml/backend/precision/ordered_attention

let cases=parseFile("tests/fixtures/typed_attention.json")
var obs=newJArray()
var counts:array[2,int]
var maxima:array[2,float64]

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
        obs.add(%*{"name":name,"dtype":(when F is float64: "f64" else: "f32"),
          "output":asJson(fw.output),"dq":asJson(d.dq),"dk":asJson(d.dk),"dv":asJson(d.dv)})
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

proc tokenMajor[F:SomeFloat](x:TensorOf[F]):TensorOf[F] =
  let b=x.shape[0];let h=x.shape[1];let t=x.shape[2];let d=x.shape[3]
  let storage=emptyOf[F]([b*t*h*d+1])
  for bi in 0..<b:
    for hi in 0..<h:
      for ti in 0..<t:
        for z in 0..<d:
          storage.basePtr[1+((bi*t+ti)*h+hi)*d+z]=x.basePtr[((bi*h+hi)*t+ti)*d+z]
  unsafeTensorOf(storage.unsafeStorage,x.shape,[t*h*d,d,h*d,1],1)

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

qualify(float32)
qualify(float64)
echo "FP32 coefficients checked: ",counts[0]," max abs: ",maxima[0]
echo "FP64 coefficients checked: ",counts[1]," max abs: ",maxima[1]
echo "Typed attention: Decimal, autograd, views, KV lifecycle, allocation rollback and worker repeatability PASS"
# Keep separate maxima/counts; small immutable fixture is directly comparable
# with the previous campaign and still provides the original Torch observations.
counts=[0,0];maxima=[0.0,0.0]
wideQualify(float32)
wideQualify(float64)
echo "Wide FP32 Decimal coefficients checked: ",counts[0]," max abs: ",maxima[0]
echo "Wide FP64 Decimal coefficients checked: ",counts[1]," max abs: ",maxima[1]
if paramCount()>0: writeFile(paramStr(1),$obs & "\n")
