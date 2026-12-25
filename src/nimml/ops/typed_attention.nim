## FP32/FP64 scaled dot-product attention, grouped query and lazy KV pages.
## Layout [batch, head, token, feature]; no dense probability matrix.
## All arithmetic has the tensor dtype. Legacy AttentionLayer is unchanged.
import std/[math, atomics]
import ../core/[tensor, autograd]
import ../parallel/pool
import ../backend/precision/ordered_attention
import ../backend/dispatch
import ./typed_normalization

# The reference and SIMD paths implement separately rounded operations.
# Hosted toolchains can contract generated C by default (or a caller can
# enable FMA globally); isolating this unit keeps scalar, vector and VJP
# arithmetic consistent without changing the application's compiler flags.
when defined(gcc) or defined(clang):
  {.localPassC: "-ffp-contract=off -fno-fast-math".}

const TypedAttentionTile* = 64

type
  TypedAttentionKernel* = enum takAuto, takScalar, takScoreOnly, takValuesOnly
  TypedAttentionStats* = object
    isa*: CpuIsa
    scoreVectorKeys*, scoreScalarKeys*, scoreReplayKeys*: int
    valueVectorTiles*, valueScalarTiles*: int
    workerChunks*:int ## actual closure invocations, not hardware core count
    estimatedWork*:float64 ## heuristic used by parallelForWork
  TypedAttentionConfig* = object
    causal*: bool
    queryStart*: int   ## -1: align causal queries with suffix of the keys
    window*: int       ## 0: unbounded; positive causal window incl. self
    scale*: float64    ## 0: 1/sqrt(key dimension)
    kernel*: TypedAttentionKernel ## auto = ordered ISA tiles; others isolate reference/one phase
  AttentionSum[F] = object
    total, correction: F
  AttentionShape[F] = object
    batch, heads, groups, queries, keys, dk, dv, start, window: int
    causal: bool
    scale: F
    kernel: TypedAttentionKernel
  TypedAttentionCache*[F] = ref object
    q,k,v,y,stats: TensorOf[F]
    shape: AttentionShape[F]
  TypedAttentionForward*[F] = object
    output*: TensorOf[F]
    cache*: TypedAttentionCache[F]
  TypedAttentionGradients*[F] = object
    dq*,dk*,dv*: TensorOf[F]
  KvPage[F] = object
    k,v: TensorOf[F]
  TypedKvCache*[F] = ref object
    batch, groups, keyWidth, valueWidth, capacity, pageSize, used: int
    pageBytes, reserved: int
    pages: seq[KvPage[F]]
  TypedKvStats* = object
    tokens*, capacity*, pages*, pageSize*, allocatedBytes*, reservedBytes*: int

template requireFloat(F: typedesc) =
  when not (F is float32 or F is float64):
    {.error: "typed attention requires FP32 or FP64".}

func finite[F](x: F): bool {.inline.} =
  classify(x) notin {fcNan,fcInf,fcNegInf}

proc fail(msg: string) {.noreturn.} = raise newException(TensorError,msg)
proc failNumber(msg: string) {.noreturn.} = raise newException(TypedNumericalError,msg)

var lastAttentionStats {.threadvar.}: TypedAttentionStats

proc lastTypedAttentionStats*():TypedAttentionStats =
  ## Last completed forward on the calling thread, not backward. Actual
  ## accelerated/replayed score counts (scalar tails included in scalar).
  lastAttentionStats

proc typedAttentionConfig*(causal = false; queryStart = -1; window = 0;
    scale = 0.0; kernel=takAuto): TypedAttentionConfig =
  TypedAttentionConfig(causal:causal,queryStart:queryStart,window:window,scale:scale,kernel:kernel)

proc add[F](s: var AttentionSum[F]; x: F) {.inline.} =
  let t=s.total+x
  if not finite(t) or not finite(x) or not finite(s.total):
    s.total=t; s.correction=F(0)
    return
  if abs(s.total)>=abs(x): s.correction+=(s.total-t)+x
  else: s.correction+=(x-t)+s.total
  s.total=t

func value[F](s: AttentionSum[F]): F {.inline.} = s.total+s.correction

proc layout4[F](t: TensorOf[F]) =
  requireFloat(F)
  checkTensor(t)
  if t.requiresGrad or t.shape.len!=4 or t.shape[0]<=0 or t.shape[1]<=0 or
      t.shape[2]<=0 or t.shape[3]<=0:
    fail("raw typed attention requires detached nonempty [batch,head,token,feature]")

proc checkFinite[F](t: TensorOf[F]) =
  if t.isContiguous:
    let p=t.basePtr
    for i in 0..<t.numel:
      if not finite(p[i]): failNumber("nonfinite typed attention input")
  else:
    var cursor=newTensorReadCursor(t)
    for i in 0..<t.numel:
      if not finite(nextTensorValue(cursor)): failNumber("nonfinite typed attention input")

proc shapeFor[F:SomeFloat](q:TensorOf[F]; batch,groups,keys,dk,dv:int;
    config:TypedAttentionConfig):AttentionShape[F] =
  layout4(q)
  if batch<=0 or groups<=0 or keys<=0 or dk<=0 or dv<=0 or q.shape[0]!=batch or
      q.shape[3]!=dk or q.shape[1] mod groups!=0:
    fail("typed attention Q/K/V shape or grouped heads mismatch")
  if config.window<0 or (not config.causal and config.window!=0):
    fail("typed attention window requires causal attention")
  result=AttentionShape[F](batch:batch,heads:q.shape[1],groups:groups,
    queries:q.shape[2],keys:keys,dk:dk,dv:dv,causal:config.causal,window:config.window,kernel:config.kernel)
  if config.causal:
    result.start=if config.queryStart == -1: keys-result.queries else: config.queryStart
    if result.start<0 or result.start>=keys or result.queries>keys-result.start:
      fail("causal query positions outside available keys")
  elif config.queryStart notin [-1,0]:
    fail("queryStart is only meaningful for causal attention")
  result.scale=if config.scale==0.0: F(1)/sqrt(F(dk)) else: F(config.scale)
  if not finite(result.scale) or result.scale<=F(0):
    fail("typed attention scale must be positive and finite")

proc keyRange[F](s: AttentionShape[F]; i:int):tuple[lo,hi:int] {.inline.} =
  if not s.causal: return (0,s.keys)
  let hi=s.start+i+1
  let lo=if s.window>0: max(0,hi-s.window) else: 0
  (lo,hi)

proc rowBase[F](t:TensorOf[F]; b,h,i:int):int {.inline.} =
  b*t.strides[0]+h*t.strides[1]+i*t.strides[2]

proc rowDot[F:SomeFloat](a,b:ptr UncheckedArray[F]; ai,bi,astride,bstride,width:int;
    scale:F):F {.inline.} =
  # Ordered compensated products. Replay with a scaled operand only when
  # an intermediate overflow would otherwise discard a finite scaled dot.
  var acc:AttentionSum[F]
  if astride==1 and bstride==1:
    for j in 0..<width: acc.add(a[ai+j]*b[bi+j])
  else:
    for j in 0..<width: acc.add(a[ai+j*astride]*b[bi+j*bstride])
  result=acc.value*scale
  if finite(result) or scale>=F(1): return
  acc=AttentionSum[F]()
  for j in 0..<width: acc.add((a[ai+j*astride]*scale)*b[bi+j*bstride])
  result=acc.value

proc forwardRows[F:SomeFloat](q:TensorOf[F]; pages:seq[KvPage[F]];
    pageSize:int; s:AttentionShape[F]; capture:bool):tuple[y,stats:TensorOf[F]] =
  # At most 64 scores per worker, no per-query key-length scratch. Each
  # worker owns complete rows; the user context controls concurrency.
  result.y=zerosOf[F]([s.batch,s.heads,s.queries,s.dv])
  if capture: result.stats=emptyOf[F]([s.batch,s.heads,s.queries,2])
  let y=result.y
  let stats=result.stats
  let rows=numel([s.batch,s.heads,s.queries])
  var failed=newSeq[uint8](rows)
  let fp=cast[ptr UncheckedArray[uint8]](addr failed[0])
  let qp=q.basePtr; let qs=q.strides[3]
  let yp=y.basePtr
  # The worker does not resolve its own TLS dispatch. Choose on the calling
  # thread once; fallback to the original ordered scalar path on unsupported
  # geometry, ISA, compiler, or when explicitly requested.
  var resolved=if s.kernel!=takScalar:orderedAttentionDispatch(F is float64)
               else:OrderedAttentionDispatch(isa:isaScalar)
  if s.kernel==takScoreOnly:resolved.values=nil
  if s.kernel==takValuesOnly:resolved.scores=nil
  let dispatch=resolved
  # Estimate work after dispatch rather than charging accelerated lanes as
  # scalar compensated products. Keep the old budget for takScalar. The
  # window bound is an upper bound on visible keys, not a change to the mask.
  var work=float64(rows)*float64(s.keys)*(float64(s.dk)+float64(s.dv))
  if dispatch.lanes>0:
    let visible=if s.window>0:min(s.window,s.keys) else:s.keys
    let first=pages[0]
    let scoreFast=dispatch.scores!=nil and qs==1 and first.k.strides[3]==1 and
      s.dk in [64,128] and first.k.strides[2]>=s.dk and
      first.k.strides[2]<=int(high(int32)) div (dispatch.lanes-1) and
      min(visible,pageSize)>=dispatch.lanes
    let valueFast=dispatch.values!=nil and first.v.strides[3]==1 and
      first.v.strides[2]>=s.dv and s.dv>=dispatch.lanes
    # Conservative launch estimate, scaled by the actual SIMD width. Smaller
    # FP64/NEON groups receive less optimistic discount; geometry outside
    # the native path retains its full cost. Timing never affects arithmetic.
    let scoreCost=if not scoreFast:1.0 elif dispatch.lanes>=8:0.25
                  elif dispatch.lanes>=4:0.5 else:0.75
    let valueCost=if not valueFast:1.0 elif dispatch.lanes>=8:0.5
                  elif dispatch.lanes>=4:0.75 else:1.0
    if scoreFast or valueFast:
      work=float64(rows)*float64(visible)*(scoreCost*float64(s.dk)+valueCost*float64(s.dv))
  var vectorKeys,scalarKeys,replayKeys,vectorTiles,scalarTiles,chunks:Atomic[int]
  parallelForWork(rows,work,
    proc(first,last:int) {.gcsafe.} =
      var scores:array[TypedAttentionTile,F]
      var nVector,nScalar,nReplay,nValueVector,nValueScalar:int
      for row in first..<last:
        let b=row div (s.heads*s.queries)
        let h=(row div s.queries) mod s.heads
        let i=row mod s.queries
        let kh=h div (s.heads div s.groups)
        let qi=rowBase(q,b,h,i)
        let yi=row*s.dv
        let (lo,hi)=keyRange(s,i)
        var peak=F(-Inf)
        var mass=F(0)
        var j=lo
        while j<hi:
          let page=pages[j div pageSize]
          let off=j mod pageSize
          let count=min(TypedAttentionTile,min(hi-j,pageSize-off))
          let kp=page.k.basePtr; let vp=page.v.basePtr
          var nextPeak=peak
          var scoreMask=0'u64
          var attempted=0
          let kstep=page.k.strides[2]
          if dispatch.scores!=nil and qs==1 and page.k.strides[3]==1 and
              s.dk in [64,128] and kstep>=s.dk and
              kstep<=int(high(int32)) div (dispatch.lanes-1):
            attempted=(count div dispatch.lanes)*dispatch.lanes
            if attempted>0:
              let ki=rowBase(page.k,b,kh,off)
              scoreMask=dispatch.scores(addr scores[0],addr qp[qi],addr kp[ki],
                int64(attempted),int64(s.dk),int64(kstep),float64(s.scale))
          for t in 0..<count:
            var score:F
            if (scoreMask and (1'u64 shl t))!=0:
              score=scores[t]
              inc nVector
            else:
              # Failed SIMD lanes use the original overflow-recovery replay,
              # while incomplete groups and strided rows stay scalar.
              let ki=rowBase(page.k,b,kh,off+t)
              score=rowDot(qp,kp,qi,ki,qs,page.k.strides[3],s.dk,s.scale)
              inc nScalar
              if t<attempted:inc nReplay
            if not finite(score):
              fp[row]=1
              break
            scores[t]=score
            nextPeak=max(nextPeak,score)
          if fp[row]!=0: break
          let oldMass=if mass==F(0): F(0) else: mass*exp(peak-nextPeak)
          var tileMass:AttentionSum[F]
          for t in 0..<count:
            scores[t]=exp(scores[t]-nextPeak)
            tileMass.add(scores[t])
          let nextMass=oldMass+tileMass.value
          let keep=oldMass/nextMass
          # Each key weight is normalized before multiplication (unchanged).
          # Full SIMD feature groups keep the ordered sum in registers. The
          # residual feature tail is processed by the original scalar loop.
          var vectorWidth=0
          if dispatch.values!=nil and page.v.strides[3]==1 and
              page.v.strides[2]>=s.dv and s.dv>=dispatch.lanes:
            vectorWidth=(s.dv div dispatch.lanes)*dispatch.lanes
            for t in 0..<count: scores[t]/=nextMass
            let vi=rowBase(page.v,b,kh,off)
            dispatch.values(addr yp[yi],addr vp[vi],addr scores[0],int64(count),
              int64(vectorWidth),int64(page.v.strides[2]),float64(keep))
            inc nValueVector
          if vectorWidth<s.dv:
            inc nValueScalar
            for z in vectorWidth..<s.dv: yp[yi+z]*=keep
            for t in 0..<count:
              let weight=if vectorWidth>0:scores[t] else:scores[t]/nextMass
              if weight==F(0):continue
              let vi=rowBase(page.v,b,kh,off+t)
              if page.v.strides[3]==1:
                for z in vectorWidth..<s.dv: yp[yi+z]+=weight*vp[vi+z]
              else:
                for z in vectorWidth..<s.dv: yp[yi+z]+=weight*vp[vi+z*page.v.strides[3]]
          peak=nextPeak; mass=nextMass
          j+=count
        if fp[row]==0:
          for z in 0..<s.dv:
            if not finite(yp[yi+z]): fp[row]=1
          if capture:
            stats.basePtr[row*2]=peak; stats.basePtr[row*2+1]=mass
      discard chunks.fetchAdd(1,moRelaxed)
      discard vectorKeys.fetchAdd(nVector,moRelaxed)
      discard scalarKeys.fetchAdd(nScalar,moRelaxed)
      discard replayKeys.fetchAdd(nReplay,moRelaxed)
      discard vectorTiles.fetchAdd(nValueVector,moRelaxed)
      discard scalarTiles.fetchAdd(nValueScalar,moRelaxed)
  )
  let vk=vectorKeys.load(moRelaxed);let vt=vectorTiles.load(moRelaxed)
  lastAttentionStats=TypedAttentionStats(isa:(if vk>0 or vt>0:dispatch.isa else:isaScalar),
    scoreVectorKeys:vk,scoreScalarKeys:scalarKeys.load(moRelaxed),scoreReplayKeys:replayKeys.load(moRelaxed),
    valueVectorTiles:vt,valueScalarTiles:scalarTiles.load(moRelaxed),
    workerChunks:chunks.load(moRelaxed),estimatedWork:work)
  for flag in failed:
    if flag!=0: failNumber("nonfinite typed attention score or output")

proc typedAttentionForward*[F:SomeFloat](q,k,v:TensorOf[F];
    config=typedAttentionConfig(); capture=true):TypedAttentionForward[F] =
  ## Same explicit dtype, batch/head layout, unequal Q/K and Dk/Dv supported.
  layout4(k); layout4(v)
  if k.shape[0]!=v.shape[0] or k.shape[1]!=v.shape[1] or k.shape[2]!=v.shape[2]:
    fail("typed attention K/V geometry mismatch")
  let s=shapeFor(q,k.shape[0],k.shape[1],k.shape[2],k.shape[3],v.shape[3],config)
  checkFinite(q); checkFinite(k); checkFinite(v)
  let fw=forwardRows(q,@[KvPage[F](k:k,v:v)],s.keys,s,capture)
  result.output=fw.y
  if capture:
    # Owned immutable forward snapshots (linear in Q/K/V/output dimensions).
    result.cache=TypedAttentionCache[F](q:q.to(F),k:k.to(F),v:v.to(F),
      y:fw.y.to(F),stats:fw.stats,shape:s)

proc typedAttentionBackward*[F:SomeFloat](cache:TypedAttentionCache[F];
    upstream:TensorOf[F]):TypedAttentionGradients[F] =
  requireFloat(F)
  layout4(upstream)
  if cache==nil or cache.q==nil or cache.k==nil or cache.v==nil or cache.y==nil or
      cache.stats==nil or upstream.shape!=cache.y.shape:
    fail("typed attention backward cache/gradient mismatch")
  checkFinite(upstream)
  let s=cache.shape
  let q=cache.q; let k=cache.k; let v=cache.v; let y=cache.y; let stats=cache.stats
  result.dq=zerosOf[F](q.shape); result.dk=zerosOf[F](k.shape); result.dv=zerosOf[F](v.shape)
  let dq=result.dq; let dk=result.dk; let dv=result.dv
  let qp=q.basePtr; let kp=k.basePtr; let vp=v.basePtr; let yp=y.basePtr
  let gy=upstream.basePtr; let dqp=dq.basePtr; let dkp=dk.basePtr; let dvp=dv.basePtr
  let groups=s.batch*s.groups
  var failed=newSeq[uint8](groups)
  let fp=cast[ptr UncheckedArray[uint8]](addr failed[0])
  # One exclusive (batch, KV head) group per task. Multiple query heads
  # share K/V grads, but no atomics, no worker-private full gradient tensor,
  # deterministic summation order independent of the worker count.
  parallelForWork(groups,float64(s.batch)*float64(s.heads)*float64(s.queries)*
    float64(s.keys)*(float64(s.dk)+float64(s.dv)),proc(first,last:int) {.gcsafe.} =
      for group in first..<last:
        let b=group div s.groups; let kh=group mod s.groups
        let share=s.heads div s.groups
        for h in kh*share..<(kh+1)*share:
          for i in 0..<s.queries:
            let row=(b*s.heads+h)*s.queries+i
            let qi=row*s.dk; let yi=row*s.dv
            let gi=rowBase(upstream,b,h,i)
            let gs=upstream.strides[3]
            let delta=rowDot(gy,yp,gi,yi,gs,1,s.dv,F(1))
            if not finite(delta):
              fp[group]=1
              break
            let peak=stats.basePtr[row*2]
            let mass=stats.basePtr[row*2+1]
            let (lo,hi)=keyRange(s,i)
            for j in lo..<hi:
              let ki=((b*s.groups+kh)*s.keys+j)*s.dk
              let vi=((b*s.groups+kh)*s.keys+j)*s.dv
              let score=rowDot(qp,kp,qi,ki,1,1,s.dk,s.scale)
              let p=exp(score-peak)/mass
              if not finite(p):
                fp[group]=1
                break
              if p==F(0): continue
              let dp=rowDot(gy,vp,gi,vi,gs,1,s.dv,F(1))
              let ds=(p*(dp-delta))*s.scale
              if not finite(ds):
                fp[group]=1
                break
              for z in 0..<s.dk:
                dqp[qi+z]+=ds*kp[ki+z]
                dkp[ki+z]+=ds*qp[qi+z]
              for z in 0..<s.dv: dvp[vi+z]+=p*gy[gi+z*gs]
            if fp[group]!=0: break
          if fp[group]!=0: break
  )
  for flag in failed:
    if flag!=0: failNumber("nonfinite typed attention backward")
  checkFinite(dq); checkFinite(dk); checkFinite(dv)

proc typedAttention*[F:SomeFloat](q,k,v:TensorOf[F];
    config=typedAttentionConfig()):TensorOf[F] =
  checkTensor(q);checkTensor(k);checkTensor(v)
  let track=isGradEnabled() and (q.requiresGrad or k.requiresGrad or v.requiresGrad)
  let fw=typedAttentionForward(q.detach,k.detach,v.detach,config,track)
  result=fw.output
  if track:
    let cache=fw.cache
    makeOp(result,@[q,k,v],proc(g:TensorOf[F]) {.gcsafe.} =
      let d=typedAttentionBackward(cache,g.detach)
      addGrad(q,d.dq);addGrad(k,d.dk);addGrad(v,d.dv))

proc checkedMul(a,b:int):int =
  if a<0 or b<0 or (b!=0 and a>high(int) div b): fail("typed KV size overflow")
  a*b

proc checkedAdd(a,b:int):int =
  if a<0 or b<0 or a>high(int)-b: fail("typed KV size overflow")
  a+b

proc pageCount(n,page:int):int {.inline.} =
  if n==0: 0 else: 1+(n-1) div page

proc newTypedKvCache*[F:SomeFloat](batch,kvHeads,keyWidth,valueWidth,capacity:int;
    _:typedesc[F]; pageSize=16; maxPayloadBytes=0):TypedKvCache[F] =
  requireFloat(F)
  if batch<=0 or kvHeads<=0 or keyWidth<=0 or valueWidth<=0 or capacity<=0 or
      pageSize<=0 or pageSize>capacity or maxPayloadBytes<0:
    fail("invalid typed KV cache dimensions/budget")
  let slots=checkedMul(checkedMul(batch,kvHeads),pageSize)
  let bytes=checkedMul(checkedMul(slots,checkedAdd(keyWidth,valueWidth)),sizeof(F))
  let reserved=checkedMul(pageCount(capacity,pageSize),bytes)
  if maxPayloadBytes>0 and reserved>maxPayloadBytes:
    fail("typed KV cache reserved payload exceeds budget")
  TypedKvCache[F](batch:batch,groups:kvHeads,keyWidth:keyWidth,valueWidth:valueWidth,
    capacity:capacity,pageSize:pageSize,pageBytes:bytes,reserved:reserved)

proc validCache[F](cache:TypedKvCache[F]) =
  if cache==nil or cache.capacity<=0 or cache.pageSize<=0:
    fail("nil or uninitialized typed KV cache")

proc kvStats*[F](cache:TypedKvCache[F]):TypedKvStats =
  validCache(cache)
  TypedKvStats(tokens:cache.used,capacity:cache.capacity,pages:cache.pages.len,
    pageSize:cache.pageSize,allocatedBytes:cache.pages.len*cache.pageBytes,
    reservedBytes:cache.reserved)

proc appendKv*[F:SomeFloat](cache:TypedKvCache[F]; k,v:TensorOf[F]) =
  ## Exclusive synchronous append. Validate every coefficient and allocate
  ## all required page pairs before publishing any visible new tokens.
  validCache(cache); layout4(k); layout4(v)
  if k.shape[0]!=cache.batch or k.shape[1]!=cache.groups or k.shape[3]!=cache.keyWidth or
      v.shape != @[cache.batch,cache.groups,k.shape[2],cache.valueWidth]:
    fail("typed KV append shape mismatch")
  let count=k.shape[2]
  if count>cache.capacity-cache.used: fail("typed KV capacity exceeded")
  checkFinite(k);checkFinite(v)
  let endPos=cache.used+count
  let need=pageCount(endPos,cache.pageSize)
  # A separate metadata sequence, no copy of existing page payloads.
  var next:seq[KvPage[F]]
  if need>cache.pages.len: next= @(cache.pages)
  for p in cache.pages.len..<need:
    let pk=emptyOf[F]([cache.batch,cache.groups,cache.pageSize,cache.keyWidth])
    let pv=emptyOf[F]([cache.batch,cache.groups,cache.pageSize,cache.valueWidth])
    next.add(KvPage[F](k:pk,v:pv))
  for i in 0..<count:
    let pos=cache.used+i; let pageIndex=pos div cache.pageSize
    let p=if pageIndex<cache.pages.len: cache.pages[pageIndex] else: next[pageIndex]
    let off=pos mod cache.pageSize
    for b in 0..<cache.batch:
      for h in 0..<cache.groups:
        let ki=rowBase(k,b,h,i); let vi=rowBase(v,b,h,i)
        let ko=rowBase(p.k,b,h,off); let vo=rowBase(p.v,b,h,off)
        if k.strides[3]==1:
          copyMem(addr p.k.basePtr[ko],addr k.basePtr[ki],cache.keyWidth*sizeof(F))
        else:
          for z in 0..<cache.keyWidth: p.k.basePtr[ko+z]=k.basePtr[ki+z*k.strides[3]]
        if v.strides[3]==1:
          copyMem(addr p.v.basePtr[vo],addr v.basePtr[vi],cache.valueWidth*sizeof(F))
        else:
          for z in 0..<cache.valueWidth: p.v.basePtr[vo+z]=v.basePtr[vi+z*v.strides[3]]
  if need>cache.pages.len: cache.pages=move(next)
  cache.used=endPos

proc truncateKv*[F](cache:TypedKvCache[F]; tokens:int) =
  validCache(cache)
  if tokens<0 or tokens>cache.used: fail("typed KV truncate out of range")
  cache.pages.setLen(pageCount(tokens,cache.pageSize))
  cache.used=tokens

proc typedAttentionCached*[F:SomeFloat](q:TensorOf[F]; cache:TypedKvCache[F];
    config=typedAttentionConfig(causal=true)):TensorOf[F] =
  ## Inference only. Read page payloads in place; no materialized K/V or
  ## probability matrix. Query offset defaults to the appended suffix.
  validCache(cache)
  let s=shapeFor(q,cache.batch,cache.groups,cache.used,cache.keyWidth,cache.valueWidth,config)
  checkFinite(q)
  forwardRows(q,cache.pages,cache.pageSize,s,false).y
