import std/[json, math, os]
import nimml/core/[tensor, autograd, alloc]
import nimml/ops/typed_attention
import nimml/runtime/execution_context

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

qualify(float32)
qualify(float64)
echo "FP32 coefficients checked: ",counts[0]," max abs: ",maxima[0]
echo "FP64 coefficients checked: ",counts[1]," max abs: ",maxima[1]
echo "Typed attention: Decimal, autograd, views, KV lifecycle, allocation rollback and worker repeatability PASS"
if paramCount()>0: writeFile(paramStr(1),$obs & "\n")
