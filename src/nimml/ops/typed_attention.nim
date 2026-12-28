## FP32/FP64 scaled dot-product attention, grouped query and lazy KV pages.
## Layout [batch, head, token, feature]; no unbounded dense probability matrix.
## Intra-group backward stages only a capped wave of probabilities/adjoints.
## All arithmetic has the tensor dtype. Legacy AttentionLayer is unchanged.
import std/[math, atomics, monotimes, times, hashes, bitops]
import ../core/[tensor, autograd, alloc]
import ../parallel/pool
import ../backend/precision/[ordered_attention,ordered_contract]
import ../backend/dispatch
import ./typed_normalization

# The reference and SIMD paths implement separately rounded operations.
# Hosted toolchains can contract generated C by default (or a caller can
# enable FMA globally); isolating this unit keeps scalar, vector and VJP
# arithmetic consistent without changing the application's compiler flags.
when defined(gcc) or defined(clang):
  {.localPassC: "-ffp-contract=off -fno-fast-math".}

const
  TypedAttentionTile* = 64
  TypedAttentionScratchLimit* = 4*1024*1024 ## maximum split-workspace payload

type
  TypedAttentionKernel* = enum takAuto, takScalar, takScoreOnly, takValuesOnly
  TypedGradientAccumulation* = enum tgaCompensated, tgaNative
  TypedAttentionBackwardSchedule* = enum tbsAuto, tbsGroups, tbsSplit
  TypedAttentionBackwardLayout* = enum tblAuto,tblRows,tblPairs
  TypedAttentionStaging* = enum tasAuto,tasRectangular,tasCompact,tasFullSpan
  TypedAttentionBackwardTuning* = enum tbtAdaptive,tbtLegacy,tbtJointCyclic,tbtJointRankedLegacy,tbtAnchored
  TypedAttentionJointPhase* = enum jtpBypass,jtpWarmup,jtpSample,jtpSettled,jtpProbeWarmup,jtpProbeSample,jtpAbandoned,jtpFull
  TypedAttentionJointStats* = object
    phase*:TypedAttentionJointPhase
    arms*,completed*,failures*,stableCalls*,rechecks*,probeCompleted*:int
    chosenArm*,executedArm*,challenger*:int ## 0/1/2 = groups/rows/pairs; +3 = AVX2. tbtAnchored: 0=groups, 1=geometry-selected split
    initialNs*:array[6,array[5,int64]]
    probeNs*:array[2,array[3,int64]]
  TypedAttentionSchedulePhase* = enum tspBypass,tspWarmup,tspSample,tspSettled,tspAbandoned,tspFull
  TypedAttentionScheduleStats* = object
    phase*:TypedAttentionSchedulePhase
    completed*,failures*:int
    chosen*:TypedAttentionBackwardSchedule
    groupsNs*,splitNs*,pairNs*:array[3,int64] ## splitNs is rows in three-arm calibration
    chosenLayout*:TypedAttentionBackwardLayout
    arms*:int ## 2 for fixed layout; 3 for auto layout (one warmup and three measured rounds)
  TypedAttentionBackwardStats* = object
    isa*:CpuIsa
    scoreVectorKeys*,scoreScalarKeys*,scoreReplayKeys*:int
    dpVectorKeys*,dpScalarKeys*,dpReplayKeys*:int
    scoreTailKeys*,dpTailKeys*:int ## successful native remainder lanes (subset of scalar counters)
    updateVectorTiles*,updateScalarTiles*,workerChunks*:int
    tuning*:OrderedTuneStats
    correctionBytes*,deltaBytes*:float64 ## payload, excluding allocator metadata
    schedule*:TypedAttentionBackwardSchedule ## actual schedule (never auto)
    scheduleTuning*:TypedAttentionScheduleStats
    jointTuning*:TypedAttentionJointStats
    stagingBytes*,waves*,queryChunks*,kvChunks*:int
    compactStaging*,fullSpanStaging*:bool ## actual path, not requested
    kvSkippedKeys*:int ## keys whose entire owner interval is masked
    layout*:TypedAttentionBackwardLayout ## actual split layout; rows on group fallback
    kvPairs*,kvSingles*:int ## disjoint key-owner calls (not number of lanes)
    kvVectorKeys*,kvScalarKeys*:int ## keys covered by vector/scalar portions, including masked keys
    stagingProbabilityWrites*,producerTiles*,producerEmptyTiles*:int ## logical p stores (incl. initialization), tile visits
    deltaNativeRows*,deltaReplayRows*:int
    queryNs*,kvNs*:int64 ## split producer/consumer wall time, includes pool barriers
  TypedAttentionStats* = object
    isa*: CpuIsa
    scoreVectorKeys*, scoreScalarKeys*, scoreReplayKeys*: int
    scoreHalfKeys*:int ## successful AVX2 keys after complete AVX-512 groups, included in vector keys
    scoreTailKeys*:int ## successful bounded 128-bit remainder keys, included in vector keys
    valueVectorTiles*, valueScalarTiles*: int
    workerChunks*:int ## actual closure invocations, not hardware core count
    estimatedWork*:float64 ## heuristic used by parallelForWork
  TypedAttentionConfig* = object
    causal*: bool
    queryStart*: int   ## -1: align causal queries with suffix of the keys
    window*: int       ## 0: unbounded; positive causal window incl. self
    scale*: float64    ## 0: 1/sqrt(key dimension)
    gradientAccumulation*:TypedGradientAccumulation ## same-dtype ordered Neumaier by default
    kernel*: TypedAttentionKernel ## auto = ordered ISA tiles; others isolate reference/one phase
    backwardSchedule*:TypedAttentionBackwardSchedule ## auto: split underfilled KV groups
    backwardScratchBytes*:int ## 0 = default; positive lowers payload cap
    backwardLayout*:TypedAttentionBackwardLayout ## pair-packed or historical row-major staging
    backwardTuning*:TypedAttentionBackwardTuning ## joint ISA/layout or historical independent calibration
    backwardRecheckCalls*:int ## 0 = 64 settled calls; -1 disables periodic challengers
    backwardScalarTails*:bool ## diagnostic: use historical scalar score/dP tails
    backwardDenseStaging*:bool ## diagnostic: initialize the entire masked wave
    backwardScalarDelta*:bool ## diagnostic: use historical scalar dY dot Y
    backwardStaging*:TypedAttentionStaging ## auto: compact narrow windows; full span is opt-in
    backwardTuneReplica*:int ## diagnostic: independent joint calibration key (zero in production)
  AttentionSum[F] = object
    total, correction: F
  AttentionShape[F] = object
    batch, heads, groups, queries, keys, dk, dv, start, window: int
    causal: bool
    scale: F
    kernel: TypedAttentionKernel
    gradientAccumulation:TypedGradientAccumulation
    backwardSchedule:TypedAttentionBackwardSchedule
    backwardScratchBytes:int
    backwardLayout:TypedAttentionBackwardLayout
    backwardTuning:TypedAttentionBackwardTuning
    backwardRecheckCalls:int
    backwardScalarTails:bool
    backwardDenseStaging,backwardScalarDelta:bool
    backwardStaging:TypedAttentionStaging
    backwardTuneReplica:int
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
var lastBackwardStats {.threadvar.}:TypedAttentionBackwardStats

proc lastTypedAttentionBackwardStats*():TypedAttentionBackwardStats =
  ## Last successfully completed backward on the calling thread.
  lastBackwardStats

proc lastTypedAttentionStats*():TypedAttentionStats =
  ## Last completed forward on the calling thread, not backward. Actual
  ## accelerated/replayed score counts (scalar tails included in scalar).
  lastAttentionStats

proc typedAttentionConfig*(causal = false; queryStart = -1; window = 0;
    scale = 0.0; kernel=takAuto; gradientAccumulation=tgaCompensated;
    backwardSchedule=tbsAuto; backwardScratchBytes=0; backwardLayout=tblAuto;
    backwardTuning=tbtAdaptive; backwardRecheckCalls=0; backwardScalarTails=false;
    backwardDenseStaging=false; backwardScalarDelta=false; backwardStaging=tasAuto; backwardTuneReplica=0): TypedAttentionConfig =
  TypedAttentionConfig(causal:causal,queryStart:queryStart,window:window,scale:scale,
    kernel:kernel,gradientAccumulation:gradientAccumulation,backwardSchedule:backwardSchedule,
    backwardScratchBytes:backwardScratchBytes,backwardLayout:backwardLayout,
    backwardTuning:backwardTuning,backwardRecheckCalls:backwardRecheckCalls,backwardScalarTails:backwardScalarTails,
    backwardDenseStaging:backwardDenseStaging,backwardScalarDelta:backwardScalarDelta,backwardStaging:backwardStaging,backwardTuneReplica:backwardTuneReplica)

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
  if config.backwardScratchBytes<0:fail("negative typed attention backward scratch cap")
  if config.backwardTuneReplica<0:fail("negative typed attention tuning replica")
  if config.backwardRecheckCalls < -1:fail("invalid typed attention recheck interval")
  result=AttentionShape[F](batch:batch,heads:q.shape[1],groups:groups,
    queries:q.shape[2],keys:keys,dk:dk,dv:dv,causal:config.causal,window:config.window,kernel:config.kernel,gradientAccumulation:config.gradientAccumulation,
    backwardSchedule:config.backwardSchedule,backwardScratchBytes:config.backwardScratchBytes,backwardLayout:config.backwardLayout,backwardTuning:config.backwardTuning,
    backwardRecheckCalls:config.backwardRecheckCalls,backwardScalarTails:config.backwardScalarTails,
    backwardDenseStaging:config.backwardDenseStaging,backwardScalarDelta:config.backwardScalarDelta,backwardStaging:config.backwardStaging,backwardTuneReplica:config.backwardTuneReplica)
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

when defined(nimmlLot72Bench):
  # Read once on the submitting thread. No per-worker or public policy.
  var disableHalf72*,disableTail72*,disableWidths72* {.threadvar.}:bool

proc scoreWidth(dk:int;cachedDecode:bool):bool {.inline.} =
  if dk in [64,128]:return true
  when not defined(nimmlGemvComparison) or defined(nimmlLot72Bench):
    when defined(nimmlLot72Bench):
      if disableWidths72:return false
    return cachedDecode and dk in 16..256

proc decodeTailKernel(primary:OrderedAttentionDispatch;cachedDecode:bool):AttentionScoreKernel =
  when not defined(nimmlGemvComparison) or defined(nimmlLot72Bench):
    when defined(nimmlLot72Bench):
      if disableTail72:return
    if cachedDecode and primary.scores!=nil:return primary.tailScores

proc decodeHalfKernel(primary:OrderedAttentionDispatch;cachedDecode,wide:bool):AttentionScoreKernel =
  # Keep older comparison executables on their original attention path.
  when defined(amd64) and (not defined(nimmlGemvComparison) or defined(nimmlLot72Bench)):
    when defined(nimmlLot72Bench):
      if disableHalf72:return
    if cachedDecode and primary.scores!=nil and primary.isa==isaAvx512Fma:
      let narrow=orderedAttentionDispatch(wide,isaAvx2Fma)
      if narrow.isa==isaAvx2Fma and narrow.lanes*2==primary.lanes:
        return narrow.scores

proc forwardRows[F:SomeFloat](q:TensorOf[F]; pages:seq[KvPage[F]];
    pageSize:int; s:AttentionShape[F]; capture:bool;cachedDecode=false):tuple[y,stats:TensorOf[F]] =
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
  # Narrow score groups change neither the page reduction order nor the
  # scheduling estimate. In particular pageSize=8 keeps the same budget.
  let halfKernel=decodeHalfKernel(dispatch,cachedDecode,F is float64)
  let tailKernel=decodeTailKernel(dispatch,cachedDecode)
  let scoreEligible=dispatch.scores!=nil and qs==1 and scoreWidth(s.dk,cachedDecode)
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
  var vectorKeys,scalarKeys,replayKeys,halfKeys,tailKeys,vectorTiles,scalarTiles,chunks:Atomic[int]
  parallelForWork(rows,work,
    proc(first,last:int) {.gcsafe.} =
      var scores:array[TypedAttentionTile,F]
      var nVector,nScalar,nReplay,nHalf,nTail,nValueVector,nValueScalar:int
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
          if scoreEligible and page.k.strides[3]==1 and kstep>=s.dk and
              kstep<=int(high(int32)) div (dispatch.lanes-1):
            attempted=(count div dispatch.lanes)*dispatch.lanes
            let ki=rowBase(page.k,b,kh,off)
            if attempted>0:
              scoreMask=dispatch.scores(addr scores[0],addr qp[qi],addr kp[ki],
                int64(attempted),int64(s.dk),int64(kstep),float64(s.scale))
            let half=dispatch.lanes div 2
            if halfKernel!=nil and count-attempted>=half:
              let mask=halfKernel(addr scores[attempted],addr qp[qi],addr kp[ki+attempted*kstep],
                int64(half),int64(s.dk),int64(kstep),float64(s.scale))
              scoreMask=scoreMask or (mask shl attempted)
              nHalf+=countSetBits(mask)
              attempted+=half
            if tailKernel!=nil and attempted<count:
              # Only the unattempted suffix. Failed lanes in earlier groups
              # must still replay with the original scaled scalar product.
              let mask=tailKernel(addr scores[attempted],addr qp[qi],addr kp[ki+attempted*kstep],
                int64(count-attempted),int64(s.dk),int64(kstep),float64(s.scale))
              scoreMask=scoreMask or (mask shl attempted)
              nTail+=countSetBits(mask)
              attempted=count
          for t in 0..<count:
            var score:F
            if (scoreMask and (1'u64 shl t))!=0:
              score=scores[t]
              inc nVector
            else:
              # Failed SIMD lanes use the original overflow-recovery replay,
              # as do unsupported layouts and non-accelerated remainders.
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
      if nHalf!=0:discard halfKeys.fetchAdd(nHalf,moRelaxed)
      if nTail!=0:discard tailKeys.fetchAdd(nTail,moRelaxed)
      discard vectorTiles.fetchAdd(nValueVector,moRelaxed)
      discard scalarTiles.fetchAdd(nValueScalar,moRelaxed)
  )
  let vk=vectorKeys.load(moRelaxed);let vt=vectorTiles.load(moRelaxed)
  lastAttentionStats=TypedAttentionStats(isa:(if vk>0 or vt>0:dispatch.isa else:isaScalar),
    scoreVectorKeys:vk,scoreScalarKeys:scalarKeys.load(moRelaxed),scoreReplayKeys:replayKeys.load(moRelaxed),
    scoreHalfKeys:halfKeys.load(moRelaxed),scoreTailKeys:tailKeys.load(moRelaxed),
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

type BackwardCounts = object
  sv,ss,sr,pv,ps,pr,uv,us,st,pt,dn,dr,pwrites,tiles,emptyTiles:int

# Delta is one ordered dot per query row. Reuse the strict native tail
# kernel with one live lane; it reads only the supplied row. Nonfinite
# lanes replay the identical scaled-dot scalar recovery.
proc backwardDelta[F:SomeFloat](dispatch:OrderedAttentionDispatch;
    gy,yp:ptr UncheckedArray[F];gi,yi,gs,width:int;scalar:bool;
    counters:var BackwardCounts):F {.inline.} =
  if not scalar and dispatch.scores!=nil and dispatch.tailScores!=nil and gs==1 and width in [64,128]:
    var outp:F
    if dispatch.tailScores(addr outp,addr gy[gi],addr yp[yi],1,int64(width),int64(width),1.0)==1:
      inc counters.dn
      return outp
    inc counters.dr
  rowDot(gy,yp,gi,yi,gs,1,width,F(1))

proc backwardProbabilities[F:SomeFloat](dispatch:OrderedAttentionDispatch;
    qp,kp,vp,gy:ptr UncheckedArray[F];qi,ki,vi,gi,gs,kw,vw,count:int;
    scale,peak,mass,delta:F;probs,derivs:ptr UncheckedArray[F];
    counters:var BackwardCounts;traceScore:ptr UncheckedArray[F]=nil;traceProduct:ptr UncheckedArray[F]=nil):bool {.inline.} =
  var scores,products {.noinit.}:array[TypedAttentionTile,F]
  var sm,pm:uint64
  var sa,pa,st,pt:int
  if dispatch.scores!=nil:
    if kw in [64,128]:
      sa=(count div dispatch.lanes)*dispatch.lanes
      if sa>0:sm=dispatch.scores(addr scores[0],addr qp[qi],addr kp[ki],
        int64(sa),int64(kw),int64(kw),float64(scale))
      if sa<count and dispatch.tailScores!=nil:
        st=count
        sm=sm or (dispatch.tailScores(addr scores[sa],addr qp[qi],addr kp[ki+sa*kw],
          int64(count-sa),int64(kw),int64(kw),float64(scale)) shl sa)
    if gs==1 and vw in [64,128]:
      pa=(count div dispatch.lanes)*dispatch.lanes
      if pa>0:pm=dispatch.scores(addr products[0],addr gy[gi],addr vp[vi],
        int64(pa),int64(vw),int64(vw),1.0)
      if pa<count and dispatch.tailScores!=nil:
        pt=count
        pm=pm or (dispatch.tailScores(addr products[pa],addr gy[gi],addr vp[vi+pa*vw],
          int64(count-pa),int64(vw),int64(vw),1.0) shl pa)
  for t in 0..<count:
    var score:F
    if (sm and (1'u64 shl t))!=0:
      score=scores[t]
      if t<sa:inc counters.sv
      else:inc counters.ss;inc counters.st
    else:
      score=rowDot(qp,kp,qi,ki+t*kw,1,1,kw,scale);inc counters.ss
      if t<max(sa,st):inc counters.sr
    let p=exp(score-peak)/mass
    if not finite(score) or not finite(p):
      return false
    probs[t]=p
    when defined(nimmlOperatorTrace64):
      if traceScore!=nil:traceScore[t]=score
      if traceProduct!=nil:traceProduct[t]=F(0) # skip when p=0
    if p==F(0):continue
    var prod:F
    if (pm and (1'u64 shl t))!=0:
      prod=products[t]
      if t<pa:inc counters.pv
      else:inc counters.ps;inc counters.pt
    else:
      prod=rowDot(gy,vp,gi,vi+t*vw,gs,1,vw,F(1));inc counters.ps
      if t<max(pa,pt):inc counters.pr
    when defined(nimmlOperatorTrace64):
      if traceProduct!=nil:traceProduct[t]=prod
    let ds=(p*(prod-delta))*scale
    if not finite(ds):
      return false
    derivs[t]=ds
  true

# Bounded per-calling-thread real-call schedule calibration. Keep it
# separate from ISA tuning: during these eight or twelve real calls the resolved ISA is
# held fixed; only after settling may the existing ISA tuner sample.
const ScheduleTuneSlots=128
type
  ScheduleKey=array[21,int]
  ScheduleEntry=object
    used,busy:bool
    key:ScheduleKey
    step,failures:int
    chosen:TypedAttentionBackwardSchedule
    chosenLayout:TypedAttentionBackwardLayout
    groupsNs,splitNs,pairNs:array[3,int64]
  ScheduleTicket=object
    slot,step,arms,arm:int
    selected:TypedAttentionBackwardSchedule
    layout,fixedLayout:TypedAttentionBackwardLayout
    stats:TypedAttentionScheduleStats
    started:MonoTime
var scheduleCache {.threadvar.}:array[ScheduleTuneSlots,ScheduleEntry]

func medianSchedule(a:array[3,int64]):int64 {.inline.} =
  max(min(a[0],a[1]),min(max(a[0],a[1]),a[2]))

proc beginSchedule(key:ScheduleKey;fixedLayout:TypedAttentionBackwardLayout;threeWay:bool):ScheduleTicket =
  result.selected=tbsGroups
  result.layout=tblRows
  result.fixedLayout=fixedLayout
  result.stats.chosen=tbsGroups
  result.stats.chosenLayout=tblRows
  result.arms=if threeWay:3 else:2
  result.stats.arms=result.arms
  let start=int(cast[uint](hash(key)) mod uint(ScheduleTuneSlots))
  for offset in 0..<ScheduleTuneSlots:
    let at=(start+offset) mod ScheduleTuneSlots
    let e=addr scheduleCache[at]
    if not e.used:
      e.used=true;e.key=key;e.chosen=tbsGroups;e.chosenLayout=tblRows
    elif e.key!=key:continue
    if e.busy:return
    result.stats=TypedAttentionScheduleStats(completed:e.step,failures:e.failures,
      chosen:e.chosen,groupsNs:e.groupsNs,splitNs:e.splitNs,pairNs:e.pairNs,
      chosenLayout:e.chosenLayout,arms:result.arms)
    if e.failures>=2:
      result.stats.phase=tspAbandoned;return
    if e.step==4*result.arms:
      result.stats.phase=tspSettled;result.selected=e.chosen;result.layout=e.chosenLayout;return
    # Latin-square measured rounds with one warmup per candidate.
    const order2=[0,1,1,0,0,1,1,0]
    const order3=[0,1,2, 1,2,0, 2,0,1, 0,1,2]
    result.arm=if threeWay:order3[e.step] else:order2[e.step]
    result.selected=if result.arm==0:tbsGroups else:tbsSplit
    result.layout=if result.arm==2:tblPairs elif result.arm==1:fixedLayout else:tblRows
    result.stats.phase=if e.step<result.arms:tspWarmup else:tspSample
    result.slot=at+1;result.step=e.step
    e.busy=true
    result.started=getMonoTime()
    return
  result.stats.phase=tspFull

proc cancelSchedule(t:ScheduleTicket) {.inline.} =
  if t.slot!=0:
    let e=addr scheduleCache[t.slot-1]
    if e.busy and e.step==t.step:
      e.busy=false;inc e.failures

proc finishSchedule(t:var ScheduleTicket;success:bool):TypedAttentionScheduleStats =
  result=t.stats
  if t.slot==0:return
  let e=addr scheduleCache[t.slot-1]
  let ns=(getMonoTime()-t.started).inNanoseconds
  e.busy=false;t.slot=0
  if not success or ns<=0:
    inc e.failures;result.failures=e.failures;return
  if e.step>=t.arms:
    let pair=(e.step-t.arms) div t.arms
    case t.arm
    of 0:e.groupsNs[pair]=ns
    of 1:e.splitNs[pair]=ns
    else:e.pairNs[pair]=ns
  inc e.step
  if e.step==4*t.arms:
    template wins(candidate,baseline:untyped;ratio:float64):bool =
      block:
        var votes=0
        for i in 0..2:
          if float64(candidate[i])*ratio<float64(baseline[i]):inc votes
        votes>=2 and float64(medianSchedule(candidate))*ratio<float64(medianSchedule(baseline))
    if wins(e.splitNs,e.groupsNs,1.10):
      e.chosen=tbsSplit
      # In the two-arm case the split arm may have been explicitly paired.
      e.chosenLayout=t.fixedLayout
    if t.arms==3 and wins(e.pairNs,e.groupsNs,1.10) and
        (e.chosen==tbsGroups or wins(e.pairNs,e.splitNs,1.05)):
      e.chosen=tbsSplit;e.chosenLayout=tblPairs
  result.completed=e.step;result.chosen=e.chosen;result.chosenLayout=e.chosenLayout
  result.groupsNs=e.groupsNs;result.splitNs=e.splitNs;result.pairNs=e.pairNs

# Joint tuning compares complete VJPs rather than settling a layout on
# one ISA and then changing ISA under it. A bounded TLS table is never
# evicted while busy. Every sample is a requested VJP, not another call.
type
  JointKey=array[25,int]
  JointEntry=object
    used,busy:bool
    key:JointKey
    stats:TypedAttentionJointStats
    nextChallenger:int
    visited:uint8
  JointTicket=object
    slot,arm,step,interval:int
    probing,settled,ranked,balanced,densePairs,anchored:bool
    stats:TypedAttentionJointStats
    started:MonoTime
var jointCache {.threadvar.}:array[ScheduleTuneSlots,JointEntry]

func pairedRatio(candidate,baseline:openArray[int64]):float64 =
  # Fixed-size stack storage: 5 initial rounds, 3 challenger rounds.
  doAssert candidate.len==baseline.len and candidate.len in [3,5]
  var r:array[5,float64]
  for i in 0..<candidate.len:
    if candidate[i]<=0 or baseline[i]<=0:return Inf
    var j=i
    let ratio=float64(candidate[i])/float64(baseline[i])
    while j>0 and r[j-1]>ratio:
      r[j]=r[j-1];dec j
    r[j]=ratio
  r[candidate.len div 2]

func credible(candidate,baseline:openArray[int64];margin:float64):bool =
  # Median of within-round ratios: an absolute median can mix load epochs.
  pairedRatio(candidate,baseline)*margin<1.0

static:
  # Load epochs differ by two orders of magnitude; two extreme samples
  # must not overturn three paired wins, nor manufacture a majority.
  doAssert credible([8'i64,800,8,90,9000],[10'i64,1000,10,10,1000],1.10)
  doAssert not credible([1'i64,1,11,110,1100],[10'i64,100,10,100,1000],1.05)

func rankedChallenger(samples:array[6,array[5,int64]];arms,incumbent:int;
    visited:var uint8; relative=false):int =
  # Prioritize the most promising unvisited rival using within-round
  # ratios against the incumbent (legacy: original group baseline).
  # Every other arm still gets one probe per cycle, even if it changes.
  let eligible=((1'u8 shl arms)-1) and not (1'u8 shl incumbent)
  if (eligible and not visited)==0:visited=0
  var best=Inf
  result= -1
  for arm in 0..<arms:
    if (eligible and not visited and (1'u8 shl arm))!=0:
      let ratio=pairedRatio(samples[arm],samples[if relative:incumbent else:0])
      if result<0 or ratio<best:
        result=arm;best=ratio

static:
  var visited=0'u8
  var a:array[6,array[5,int64]]
  for i,t in [100'i64,60,65,120,105,70]:
    a[i]=[t,t,t,t,t]
  doAssert rankedChallenger(a,6,1,visited)==2
  visited=visited or (1'u8 shl 2)
  doAssert rankedChallenger(a,6,1,visited)==5

func balancedOrder(arms,round,atRound:int):int =
  # Measured rounds in adjacent forward/reverse pairs. Shift each pair
  # together so an arm is not always measured at the same position.
  if round==0:return atRound
  let r=round-1
  let position=if r mod 2==0:atRound else:arms-1-atRound
  (position+r div 2) mod arms

func credibleBalanced(candidate,baseline:openArray[int64];margin:float64):bool =
  # In addition to the median margin, demand a win in both temporal
  # directions. One-way frequency/load drift must not elect a challenger.
  if not credible(candidate,baseline,margin):return false
  var wins:array[2,bool]
  for i in 0..<candidate.len:
    if candidate[i]>0 and baseline[i]>0 and float64(candidate[i])*margin<float64(baseline[i]):
      wins[i mod 2]=true
  wins[0] and wins[1]

func chooseJoint(samples:array[6,array[5,int64]];arms:int;balanced,densePairs:bool;anchored=false):int =
  for candidate in 1..<arms:
    let margin=if anchored:1.15 elif candidate mod 3==0:1.05 else:1.10
    template wins(a,b:untyped;m:float64):bool =
      (if balanced:credibleBalanced(a,b,m) else:credible(a,b,m))
    # Dense square pairs may replace rows on a consistent small win, but
    # only if independently clearing the full 10% group safety margin.
    let rivalMargin=if balanced and densePairs and candidate mod 3==2 and result mod 3==1:1.0 else:1.05
    if wins(samples[candidate],samples[0],margin) and
        (result==0 or wins(samples[candidate],samples[result],rivalMargin)):
      result=candidate

static:
  doAssert not credibleBalanced([8'i64,12,8,12,8],[10'i64,10,10,10,10],1.05)
  doAssert credibleBalanced([8'i64,8,80,900,8],[10'i64,10,100,100,10],1.05)
  for arms in [2,3,6]:
    for r in 0..5:
      var seen:array[6,bool]
      for i in 0..<arms:
        let a=balancedOrder(arms,r,i)
        doAssert a in 0..<arms and not seen[a]
        seen[a]=true
    for r in [1,3]:
      for i in 0..<arms:doAssert balancedOrder(arms,r,i)==balancedOrder(arms,r+1,arms-1-i)
  var a:array[6,array[5,int64]]
  a[0]=[100'i64,100,100,100,100];a[1]=[70'i64,70,70,70,70];a[2]=[68'i64,68,68,68,68]
  doAssert chooseJoint(a,3,true,false)==1
  doAssert chooseJoint(a,3,true,true)==2
  a[1]=[90'i64,90,90,90,90]
  doAssert chooseJoint(a,2,true,false,anchored=true)==0
  a[1]=[80'i64,80,80,80,80]
  doAssert chooseJoint(a,2,true,false,anchored=true)==1

proc beginJoint(key:JointKey;arms,interval:int;ranked,balanced,densePairs:bool;anchored=false):JointTicket =
  result.interval=interval;result.ranked=ranked;result.balanced=balanced;result.densePairs=densePairs;result.anchored=anchored
  let start=int(cast[uint](hash(key)) mod uint(ScheduleTuneSlots))
  for offset in 0..<ScheduleTuneSlots:
    let at=(start+offset) mod ScheduleTuneSlots
    let e=addr jointCache[at]
    if not e.used:
      e.used=true;e.key=key;e.stats.arms=arms;e.nextChallenger=1
    elif e.key!=key:continue
    result.stats=e.stats
    result.arm=e.stats.chosenArm
    result.stats.executedArm=result.arm
    if e.busy:return
    if e.stats.failures>=2:
      result.stats.phase=jtpAbandoned;return
    if e.stats.completed<6*arms:
      result.step=e.stats.completed
      let round=result.step div arms
      let atRound=result.step mod arms
      result.arm=if balanced:balancedOrder(arms,round,atRound) else:(atRound+round) mod arms
      result.stats.phase=if round==0:jtpWarmup else:jtpSample
    elif interval>0 and e.stats.stableCalls>=interval:
      result.probing=true
      result.step=e.stats.probeCompleted
      if result.step==0:
        if ranked:
          e.stats.challenger=rankedChallenger(e.stats.initialNs,arms,e.stats.chosenArm,e.visited,balanced)
        else:
          if e.nextChallenger==e.stats.chosenArm:e.nextChallenger=(e.nextChallenger+1) mod arms
          e.stats.challenger=e.nextChallenger
        e.stats.probeNs=default(typeof(e.stats.probeNs))
      result.stats=e.stats
      let round=result.step div 2
      let candidate=(result.step mod 2+round) mod 2==1
      result.arm=if candidate:e.stats.challenger else:e.stats.chosenArm
      result.stats.phase=if round==0:jtpProbeWarmup else:jtpProbeSample
    else:
      result.settled=true
      result.stats.phase=jtpSettled
    result.slot=at+1
    result.stats.executedArm=result.arm
    e.busy=true
    result.started=getMonoTime()
    return
  result.stats.phase=jtpFull

proc cancelJoint(t:JointTicket) {.inline.} =
  if t.slot!=0:
    let e=addr jointCache[t.slot-1]
    if e.busy:e.busy=false;inc e.stats.failures

proc finishJoint(t:var JointTicket;success:bool):TypedAttentionJointStats =
  result=t.stats
  if t.slot==0:return
  let e=addr jointCache[t.slot-1]
  let ns=(getMonoTime()-t.started).inNanoseconds
  e.busy=false;t.slot=0
  if not success or ns<=0:
    inc e.stats.failures;result.failures=e.stats.failures;return
  if t.settled:
    if e.stats.stableCalls<high(int):inc e.stats.stableCalls
  elif t.probing:
    if t.step>=2:
      let arm=ord(t.arm==e.stats.challenger)
      e.stats.probeNs[arm][(t.step-2) div 2]=ns
    inc e.stats.probeCompleted
    if e.stats.probeCompleted==8:
      let margin=if t.anchored:1.15 elif e.stats.chosenArm mod 3==0 and e.stats.challenger mod 3!=0:1.10 else:1.05
      if (if t.balanced:credibleBalanced(e.stats.probeNs[1],e.stats.probeNs[0],margin)
          else:credible(e.stats.probeNs[1],e.stats.probeNs[0],margin)):
        e.stats.chosenArm=e.stats.challenger
      e.nextChallenger=(e.stats.challenger+1) mod e.stats.arms
      if t.ranked:e.visited=e.visited or (1'u8 shl e.stats.challenger)
      e.stats.stableCalls=0;e.stats.probeCompleted=0
      if e.stats.rechecks<high(int):inc e.stats.rechecks
  else:
    let arms=e.stats.arms
    if t.step>=arms:e.stats.initialNs[t.arm][(t.step-arms) div arms]=ns
    inc e.stats.completed
    if e.stats.completed==6*arms:
      e.stats.chosenArm=chooseJoint(e.stats.initialNs,arms,t.balanced,t.densePairs,t.anchored)
  result=e.stats
  result.phase=t.stats.phase
  result.executedArm=t.arm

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
  let gs=upstream.strides[3]
  let groups=s.batch*s.groups
  let rows=numel([s.batch,s.heads,s.queries])
  let tile=min(TypedAttentionTile,s.keys)
  let comp=s.gradientAccumulation==tgaCompensated
  # Corrections K/V are bounded by one key tile per exclusive group, not
  # the full key sequence. Q corrections survive across tiles. Allocate
  # all payload before launching workers, using the active memory budget.
  let qc=if comp:zerosOf[F](q.shape) else:nil
  let cqp=if comp:qc.basePtr else:nil
  let deltas=emptyOf[F]([rows])
  let dp=deltas.basePtr
  # Exact geometry includes causal/window/start, strides and scheduling.
  # Each trial is the actual successful VJP, not an extra proxy invocation.
  let span=if s.window>0:min(s.window,s.keys) else:s.keys
  let work=float64(rows)*float64(span)*(float64(s.dk)+float64(s.dv))
  var resolved=if s.kernel!=takScalar:orderedAttentionDispatch(F is float64)
               else:OrderedAttentionDispatch(isa:isaScalar)
  # Split only when native kernels are available and upstream features are dense.
  # Explicit split is a benchmark/diagnostic request, not permission to exceed
  # the cap, recurse into a pool job, or allocate an unbounded score matrix.
  let capacity=parallelCapacity()
  # A pair's union is at most window+1 query positions. Reserve a
  # bounded constant panel per key, avoiding prefix tables, heap metadata
  # and index loads. A group's active head stride is its exact interval,
  # while the reserved panel stride is the upper bound. Only compact
  # narrow windows are admitted automatically; explicit rectangular mode
  # freezes the historical policy/geometry for reproducible controls.
  let panelQueries=if s.window>0:min(s.queries,min(s.window,s.queries)+ord(s.window<s.queries)) else:s.queries
  let compact=s.causal and s.window>0 and not s.backwardDenseStaging and
    resolved.kvCompact!=nil and resolved.kvCompactPair!=nil and
    (s.backwardStaging==tasCompact or
      (s.backwardStaging==tasAuto and panelQueries<=s.queries div 2))
  let fullSpan=not s.causal and not s.backwardDenseStaging and s.backwardStaging==tasFullSpan
  let activeLo=if compact:max(0,s.start+1-s.window) else:0
  let activeHi=if compact:s.start+s.queries else:s.keys
  # Preserve absolute tile boundaries, including a partial final tile.
  # Skip wholly unreachable waves; dQ delta/final correction use the
  # first/last ACTUAL wave, not key indices 0 and Tk.
  let waveStart=if compact:(activeLo div tile)*tile else:0
  let waveLimit=if compact:activeHi+min(s.keys-activeHi,(tile-activeHi mod tile) mod tile) else:s.keys
  let panelRows=if compact:numel([s.batch,s.heads,panelQueries]) else:rows
  let autoSplit=capacity>=2 and groups<=capacity div 2 and rows>=capacity*4 and
    ((compact and work>=262144.0) or (work>=1_000_000.0 and span>=32 and span>=s.keys div 4))
  # Pair-packed staging has the same payload cap and wave length as rows.
  # Auto calibrates all three real VJPs for the eligible dense geometry.
  # Explicit split without a layout override retains the historical layout.
  let fixedLayout=if s.backwardLayout==tblPairs and resolved.kvPairGrad!=nil:tblPairs else:tblRows
  let threeWay=s.backwardLayout==tblAuto and resolved.kvPairGrad!=nil and
    s.keys>=128 and min(s.dk,s.dv)>=64
  var pairLayout=fixedLayout==tblPairs
  var staging:Storage[F]
  var slots,plane=0
  var scheduleTrial:ScheduleTicket
  var jointTrial:JointTicket
  var jointActive=false
  defer:cancelSchedule(scheduleTrial)
  defer:cancelJoint(jointTrial)
  if s.kernel==takAuto and resolved.queryGrad!=nil and resolved.kvGrad!=nil and
      gs==1 and not insidePoolJob() and
      (s.backwardSchedule==tbsSplit or (s.backwardSchedule==tbsAuto and autoSplit)):
    var cap=if s.backwardScratchBytes==0:TypedAttentionScratchLimit
            else:min(s.backwardScratchBytes,TypedAttentionScratchLimit)
    let mem=threadMemoryState()
    if mem.limit>0 and mem.used!=nil:
      cap=max(0,min(cap,mem.limit-mem.used[].load()-DefaultAlign-sizeof(pointer)))
    # Divide before multiplying: even adversarial shapes cannot overflow.
    let maxSlots=cap div (2*sizeof(F)) div panelRows
    if maxSlots>=tile:
      let tiles=min(1+(waveLimit-waveStart-1) div tile,maxSlots div tile)
      let candidate=tiles*tile
      var wantSplit=s.backwardSchedule==tbsSplit
      if s.backwardSchedule==tbsAuto:
        let key:ScheduleKey=[ord(F is float64),ord(comp),ord(resolved.isa),s.batch,s.heads,s.groups,
          s.queries,s.keys,s.dk,s.dv,s.start,s.window,ord(s.causal),upstream.strides[0],
          upstream.strides[1],upstream.strides[2],capacity,candidate,ord(orderedTuningAllowed()),2*ord(fixedLayout)+ord(threeWay),ord(s.backwardScalarTails)+2*ord(s.backwardDenseStaging)+4*ord(s.backwardScalarDelta)+8*ord(s.backwardStaging)+32*ord(compact)]
        if threeWay and s.backwardTuning!=tbtLegacy:
          jointActive=true
          # Opt-in geometry anchor: one split layout on the resolved ISA
          # competes against groups. No secondary ISA and no third layout.
          # Compact panels favor row producer locality; broad spans use
          # pairs. This is a hypothesis measured against the old tuner,
          # not a replacement of the production default.
          let anchored=s.backwardTuning==tbtAnchored
          let narrow=not anchored and resolved.isa==isaAvx512Fma and orderedTuningAllowed() and
            orderedAttentionDispatch(F is float64,isaAvx2Fma).isa==isaAvx2Fma
          let arms=if anchored:2 elif narrow:6 else:3
          let interval=if s.backwardRecheckCalls==0:64 else:s.backwardRecheckCalls
          var jointKey:JointKey
          for i,x in key:jointKey[i]=x
          jointKey[21]=arms;jointKey[22]=interval;jointKey[23]=ord(s.backwardTuning)
          jointKey[24]=s.backwardTuneReplica
          jointTrial=beginJoint(jointKey,arms,interval,
            s.backwardTuning in {tbtAdaptive,tbtJointRankedLegacy,tbtAnchored},s.backwardTuning in {tbtAdaptive,tbtAnchored},
            s.causal and s.window==0 and s.queries==s.keys and s.start==0,anchored)
          wantSplit=jointTrial.arm mod 3!=0
          pairLayout=if anchored:wantSplit and not compact else:jointTrial.arm mod 3==2
          if jointTrial.arm>=3:resolved=orderedAttentionDispatch(F is float64,isaAvx2Fma)
        else:
          scheduleTrial=beginSchedule(key,fixedLayout,threeWay)
          wantSplit=scheduleTrial.selected==tbsSplit
          pairLayout=scheduleTrial.layout==tblPairs
      if wantSplit:
        slots=candidate
        # The final partial wave has no padding requirement for compact
        # panels (the odd last key uses the singleton kernel).
        plane=panelRows*(if compact:min(slots,waveLimit-waveStart) else:slots)
        try:
          staging=newStorage[F](2*plane,zeroed=false,countAllocation=false)
        except MemoryLimitError:
          # A concurrent context reservation may have consumed the headroom.
          slots=0;plane=0
  let split=slots>0
  let kc=if comp and not split:zerosOf[F]([groups,tile,s.dk]) else:nil
  let vc=if comp and not split:zerosOf[F]([groups,tile,s.dv]) else:nil
  let ckp=if comp and not split:kc.basePtr else:nil
  let cvp=if comp and not split:vc.basePtr else:nil
  var trial:OrderedTuneTicket
  if not jointActive and scheduleTrial.slot==0 and resolved.isa==isaAvx512Fma and s.kernel==takAuto and gs==1 and
      s.dk in [64,128] and s.dv in [64,128] and span>=16 and work>=65536.0:
    let key:OrderedTuneKey=[(if split:3+slots+(if pairLayout:TypedAttentionScratchLimit else:0) else:1)+
      (if s.backwardScalarTails:2*TypedAttentionScratchLimit else:0)+
      (if s.backwardDenseStaging:4*TypedAttentionScratchLimit else:0)+
      (if s.backwardScalarDelta:8*TypedAttentionScratchLimit else:0)+
      ord(s.backwardStaging)*16*TypedAttentionScratchLimit+ord(compact)*64*TypedAttentionScratchLimit,ord(F is float64),ord(comp),s.batch,s.heads,s.groups,
      s.queries,s.keys,s.dk,s.dv,s.start,s.window,ord(s.causal),
      upstream.strides[0],upstream.strides[1],upstream.strides[2],parallelCapacity()]
    trial=beginOrderedTune(key,resolved.isa,orderedTuningAllowed())
    if trial.isa==isaAvx2Fma:resolved=orderedAttentionDispatch(F is float64,isaAvx2Fma)
  defer:cancelOrderedTune(trial)
  if s.kernel==takScoreOnly:resolved.gradients=nil
  if s.kernel==takValuesOnly:resolved.scores=nil
  if s.backwardScalarTails:resolved.tailScores=nil
  let dispatch=resolved
  var failed=newSeq[uint8](groups)
  let fp=cast[ptr UncheckedArray[uint8]](addr failed[0])
  var sv,ss,sr,pv,ps,pr,uv,us,chunks,stail,ptail,dnative,dreplay,pwrites,tiles,emptyTiles:Atomic[int]
  template addGradient(sum,correction,term:untyped) =
    block:
      let x=term
      if comp:
        let prev=sum
        let t=prev+x
        # A nonfinite intermediate ultimately rejects the private gradient.
        if abs(prev)>=abs(x): correction+=(prev-t)+x
        else: correction+=(x-t)+prev
        sum=t
      else: sum+=x
  # Per-element ordering is unchanged: dQ visits increasing key indices,
  # dK/dV increasing query head/position. Groups never share output rows.
  startOrderedTune(trial)
  var waves,queryChunks,kvChunks,kvVectorKeys,kvScalarKeys,kvPairs,kvSingles:int
  var queryNs,kvNs:int64
  if split:
    let pp=staging.data
    let dsp=cast[ptr UncheckedArray[F]](addr pp[plane])
    # Each pair is a compact [rows,2] panel. A sole trailing slot (only
    # possible for a sub-tile odd key count) is [rows,1]. No padding.
    template pairStep(off: int):int = min(2,slots-(off div 2)*2)
    template pairAt(row,off:int):int =
      (off div 2)*2*rows+row*pairStep(off)+off mod 2
    let share=s.heads div s.groups
    let gbs=upstream.strides[0];let ghs=upstream.strides[1];let gis=upstream.strides[2]
    let sp=stats.basePtr
    let groupRows=share*s.queries
    let panelGroupRows=share*panelQueries
    # Inverse of keyRange: queries whose mask can see one or both keys.
    # All bounds are nonnegative and clamped without adding window to Tk.
    template ownerFirst(key:int):int = (if s.causal:clamp(key-s.start,0,s.queries) else:0)
    template ownerLast(lastKey:int):int =
      (if s.causal and s.window>0:
        clamp(lastKey+min(s.window-1,s.keys-1-lastKey)-s.start+1,0,s.queries)
       else:s.queries)
    template panelAt(row,off,step,i,firstI,active:int):int =
      (off div step)*step*panelRows+(row div groupRows)*panelGroupRows*step+
        (((row mod groupRows) div s.queries)*active+i-firstI)*step
    var failures=newSeq[uint8](rows)
    let rp=cast[ptr UncheckedArray[uint8]](addr failures[0])
    var waveBase=waveStart
    while waveBase<waveLimit:
      let base=waveBase
      let length=min(slots,waveLimit-base)
      let finish=base+length
      let waveWork=work*float64(length)/float64(waveLimit-waveStart)
      when defined(nimmlAttentionPoisonStaging):
        for z in 0..<staging.len:pp[z]=F(NaN)
      var phaseChunks:Atomic[int]
      let qStart=getMonoTime()
      # Producer owns a whole dQ row. Mirroring query positions in pairs
      # balances the causal triangle without atomics or reordering a sum.
      parallelForWork(rows,waveWork,proc(first,last:int) {.gcsafe.} =
        var counts:BackwardCounts
        var localP,localDS:array[TypedAttentionTile,F]
        for task in first..<last:
          let local=task mod s.queries
          let i=if local mod 2==0:local div 2 else:s.queries-1-local div 2
          let row=task-local+i
          let group=row div groupRows
          let qi=row*s.dk
          let gi=(row div (s.heads*s.queries))*gbs+((row div s.queries) mod s.heads)*ghs+i*gis
          if base==waveStart:
            dp[row]=backwardDelta(dispatch,gy,yp,gi,row*s.dv,1,s.dv,s.backwardScalarDelta,counts)
            if not finite(dp[row]):rp[row]=1;continue
          let offset=if compact:0 else:row*slots
          if s.backwardDenseStaging and not pairLayout:
            zeroMem(addr pp[offset],length*sizeof(F))
            counts.pwrites+=length
          let (lo,hi)=keyRange(s,i)
          let visibleLo=max(lo,base);let visibleHi=min(hi,finish)
          let peak=sp[row*2];let mass=sp[row*2+1]
          # Row consumers visit only their exact mask interval. Pair
          # consumers visit its union: initialize at most the two partner
          # positions just outside the active interval. No other masked
          # staging cell can be read, even when the wave is reused.
          # Unmasked attention is a separate producer loop, not a series
          # of dynamic mask tests inside every tile. Row storage writes
          # directly into the wave; pair storage has only the required
          # transpose and preserves the zero-probability ds guard.
          if fullSpan:
            var j=base
            while j<finish:
              let count=min(tile,finish-j)
              let ki=(group*s.keys+j)*s.dk;let vi=(group*s.keys+j)*s.dv
              let prob=if pairLayout:addr localP[0] else:addr pp[offset+j-base]
              let ds=if pairLayout:addr localDS[0] else:addr dsp[offset+j-base]
              if not backwardProbabilities(dispatch,qp,kp,vp,gy,qi,ki,vi,gi,1,s.dk,s.dv,count,
                  s.scale,peak,mass,dp[row],cast[ptr UncheckedArray[F]](prob),
                  cast[ptr UncheckedArray[F]](ds),counts):
                rp[row]=1;break
              dispatch.queryGrad(addr dqp[qi],(if comp:addr cqp[qi] else:nil),addr kp[ki],
                prob,ds,int64(count),int64(s.dk))
              if s.dk>=dispatch.lanes:inc counts.uv
              if s.dk mod dispatch.lanes!=0 or s.dk<dispatch.lanes:inc counts.us
              inc counts.tiles;counts.pwrites+=count
              if pairLayout:
                var t=0
                var at=(j-base)*rows+row*2
                while t+1<count:
                  pp[at]=localP[t];pp[at+1]=localP[t+1]
                  if localP[t]!=F(0):dsp[at]=localDS[t]
                  if localP[t+1]!=F(0):dsp[at+1]=localDS[t+1]
                  at+=2*rows;t+=2
                if t<count:
                  let tail=pairAt(row,j-base+t)
                  pp[tail]=localP[t]
                  if localP[t]!=F(0):dsp[tail]=localDS[t]
              j+=count
          var blockBase=if fullSpan:finish
                        elif s.backwardDenseStaging:base
                        elif visibleLo<visibleHi:base+((visibleLo-base) div tile)*tile
                        else:finish
          let blockLimit=if s.backwardDenseStaging:finish else:visibleHi
          while blockBase<blockLimit:
            inc counts.tiles
            let blockEnd=blockBase+min(tile,finish-blockBase)
            let j=max(lo,blockBase);let count=min(hi,blockEnd)-j
            if count<=0:inc counts.emptyTiles
            if pairLayout and s.backwardDenseStaging:zeroMem(addr localP[0],(blockEnd-blockBase)*sizeof(F))
            if count>0:
              if not pairLayout:counts.pwrites+=count
              let ki=(group*s.keys+j)*s.dk;let vi=(group*s.keys+j)*s.dv
              let at=offset+j-base
              let prob=if pairLayout or compact:addr localP[j-blockBase] else:addr pp[at]
              let ds=if pairLayout or compact:addr localDS[j-blockBase] else:addr dsp[at]
              if not backwardProbabilities(dispatch,qp,kp,vp,gy,qi,ki,vi,gi,1,s.dk,s.dv,count,
                  s.scale,peak,mass,dp[row],cast[ptr UncheckedArray[F]](prob),
                  cast[ptr UncheckedArray[F]](ds),counts):
                rp[row]=1;break
              dispatch.queryGrad(addr dqp[qi],(if comp:addr cqp[qi] else:nil),addr kp[ki],
                prob,ds,int64(count),int64(s.dk))
              if s.dk>=dispatch.lanes:inc counts.uv
              if s.dk mod dispatch.lanes!=0 or s.dk<dispatch.lanes:inc counts.us
            if compact and not pairLayout:
              for t in j-blockBase..<j-blockBase+count:
                let off=blockBase-base+t
                let firstI=ownerFirst(base+off)
                let active=ownerLast(base+off)-firstI
                let at=panelAt(row,off,1,i,firstI,active)
                pp[at]=localP[t]
                if localP[t]!=F(0):dsp[at]=localDS[t]
            if pairLayout:
              # A complete pair is two adjacent weights; compute its
              # panel address once and walk panels at a constant stride.
              let blockLen=blockEnd-blockBase
              var t=if s.backwardDenseStaging:0 else:((j-blockBase) div 2)*2
              let stop=if s.backwardDenseStaging:blockLen
                       else:min(blockLen,((j-blockBase+count+1) div 2)*2)
              if not s.backwardDenseStaging:
                if t<j-blockBase:localP[t]=F(0)
                if stop>j-blockBase+count:localP[stop-1]=F(0)
              counts.pwrites+=stop-t
              if compact:
                while t<stop:
                  let off=blockBase-base+t
                  let step=min(2,length-off)
                  let firstI=ownerFirst(base+off)
                  let active=ownerLast(base+off+step-1)-firstI
                  let at=panelAt(row,off,step,i,firstI,active)
                  pp[at]=localP[t]
                  if localP[t]!=F(0):dsp[at]=localDS[t]
                  if step==2:
                    pp[at+1]=localP[t+1]
                    if localP[t+1]!=F(0):dsp[at+1]=localDS[t+1]
                  t+=step
              else:
                var at=(blockBase-base+t)*rows+row*2
                while t+1<stop:
                  pp[at]=localP[t];pp[at+1]=localP[t+1]
                  # Masked / underflowed probabilities never read ds.
                  if localP[t]!=F(0):dsp[at]=localDS[t]
                  if localP[t+1]!=F(0):dsp[at+1]=localDS[t+1]
                  at+=2*rows;t+=2
                if t<stop:
                  let tail=pairAt(row,blockBase-base+t)
                  pp[tail]=localP[t]
                  if localP[t]!=F(0):dsp[tail]=localDS[t]
            blockBase=blockEnd
          if comp and finish==waveLimit and rp[row]==0:
            for z in qi..<qi+s.dk:dqp[z]+=cqp[z]
        discard sv.fetchAdd(counts.sv,moRelaxed);discard ss.fetchAdd(counts.ss,moRelaxed)
        discard sr.fetchAdd(counts.sr,moRelaxed);discard pv.fetchAdd(counts.pv,moRelaxed)
        discard ps.fetchAdd(counts.ps,moRelaxed);discard pr.fetchAdd(counts.pr,moRelaxed)
        discard uv.fetchAdd(counts.uv,moRelaxed);discard us.fetchAdd(counts.us,moRelaxed)
        discard stail.fetchAdd(counts.st,moRelaxed);discard ptail.fetchAdd(counts.pt,moRelaxed)
        discard dnative.fetchAdd(counts.dn,moRelaxed);discard dreplay.fetchAdd(counts.dr,moRelaxed)
        discard pwrites.fetchAdd(counts.pwrites,moRelaxed);discard tiles.fetchAdd(counts.tiles,moRelaxed)
        discard emptyTiles.fetchAdd(counts.emptyTiles,moRelaxed)
        discard phaseChunks.fetchAdd(1,moRelaxed)
      )
      queryNs+=(getMonoTime()-qStart).inNanoseconds
      queryChunks+=phaseChunks.load(moRelaxed)
      for flag in failures:
        if flag!=0:failNumber("nonfinite typed attention backward")
      phaseChunks.store(0,moRelaxed)
      let kStart=getMonoTime()
      # Consumers own disjoint keys, visit original head/query order, and
      # finalize corrections in registers. Barrier above publishes staging;
      # barrier below permits reuse. No additional score/dP/exp evaluations.
      let ownerWidth=if pairLayout:2 else:1
      let ownerLo=if compact:max(0,activeLo-base) div ownerWidth else:0
      let ownerHi=if compact:1+(min(length,activeHi-base)-1) div ownerWidth else:1+(length-1) div ownerWidth
      let owners=max(0,ownerHi-ownerLo)
      if owners>0:
        parallelForWork(groups*owners,waveWork,proc(first,last:int) {.gcsafe.} =
          for task in first..<last:
            let local=task mod owners
            let owner=ownerLo+(if local mod 2==0:local div 2 else:owners-1-local div 2)
            let off=owner*ownerWidth
            let paired=pairLayout and off+1<length
            let group=task div owners
            let key=base+off
            let row=group*groupRows
            let ki=(group*s.keys+key)*s.dk;let vi=(group*s.keys+key)*s.dv
            let firstI=ownerFirst(key)
            let lastI=ownerLast(key+ord(paired))
            let gOffset=(group div s.groups)*gbs+(group mod s.groups)*share*ghs
            if compact:
              # Owners are clipped to the union of visible keys; no empty
              # panel is submitted. The exact head stride of Q/dY differs
              # from the compact probability panel stride.
              let active=lastI-firstI
              doAssert active>0 and active<=panelQueries
              let step=1+ord(paired)
              let at=panelAt(row,off,step,firstI,firstI,active)
              let kernel=if paired:dispatch.kvCompactPair else:dispatch.kvCompact
              kernel(addr dkp[ki],addr dvp[vi],addr qp[(row+firstI)*s.dk],addr gy[gOffset+firstI*gis],
                addr pp[at],addr dsp[at],int64(share*active),int64(s.dk),int64(s.dv),int64(step),
                int64(active),int64(s.queries*s.dk),int64(ghs),int64(gis),cint(comp))
            else:
              let at=if pairLayout:pairAt(row,off) else:row*slots+off
              let step=if pairLayout:pairStep(off) else:slots
              let kernel=if paired:dispatch.kvPairGrad else:dispatch.kvGrad
              kernel(addr dkp[ki],addr dvp[vi],addr qp[row*s.dk],addr gy[gOffset],
                addr pp[at],addr dsp[at],int64(groupRows),int64(s.dk),
                int64(s.dv),int64(step),int64(s.queries),int64(firstI),int64(lastI),
                int64(ghs),int64(gis),cint(comp))
          discard phaseChunks.fetchAdd(1,moRelaxed)
        )
      kvNs+=(getMonoTime()-kStart).inNanoseconds
      kvChunks+=phaseChunks.load(moRelaxed)
      if pairLayout:
        let singleton=ord(owners>0 and length mod 2==1 and ownerHi==(length+1) div 2)
        kvPairs+=groups*(owners-singleton)
        kvSingles+=groups*singleton
      else:kvSingles+=groups*owners
      inc waves
      waveBase=finish
    let covered=2*kvPairs+kvSingles
    if max(s.dk,s.dv)>=dispatch.lanes:kvVectorKeys=covered
    if min(s.dk,s.dv)<dispatch.lanes or s.dk mod dispatch.lanes!=0 or s.dv mod dispatch.lanes!=0:kvScalarKeys=covered
    doAssert staging.len==2*plane
    discard chunks.fetchAdd(queryChunks+kvChunks,moRelaxed)
  else:
    parallelForWork(groups,work,proc(first,last:int) {.gcsafe.} =
      var probs,derivs:array[TypedAttentionTile,F]
      var counts:BackwardCounts
      for group in first..<last:
        let b=group div s.groups; let kh=group mod s.groups
        let share=s.heads div s.groups
        for h in kh*share..<(kh+1)*share:
          for i in 0..<s.queries:
            let row=(b*s.heads+h)*s.queries+i
            dp[row]=backwardDelta(dispatch,gy,yp,rowBase(upstream,b,h,i),row*s.dv,gs,s.dv,s.backwardScalarDelta,counts)
            if not finite(dp[row]):fp[group]=1
        if fp[group]!=0:continue
        var base=0
        while base<s.keys:
          let stop=base+min(tile,s.keys-base)
          let ck0=group*tile*s.dk; let cv0=group*tile*s.dv
          if comp:
            zeroMem(addr ckp[ck0],(stop-base)*s.dk*sizeof(F))
            zeroMem(addr cvp[cv0],(stop-base)*s.dv*sizeof(F))
          # Skip queries that cannot intersect this tile, including windows.
          let firstI=if s.causal:clamp(base-s.start,0,s.queries) else:0
          let lastI=if s.causal and s.window>0:
            let lastKey=stop-1
            let lastVisible=lastKey+min(s.window-1,s.keys-1-lastKey)
            clamp(lastVisible-s.start+1,0,s.queries)
            else:s.queries
          for h in kh*share..<(kh+1)*share:
            for i in firstI..<lastI:
              let row=(b*s.heads+h)*s.queries+i
              let qi=row*s.dk; let gi=rowBase(upstream,b,h,i)
              let (lo,hi)=keyRange(s,i)
              let j=max(lo,base); let count=min(hi,stop)-j
              if count<=0:continue
              let ki=(group*s.keys+j)*s.dk; let vi=(group*s.keys+j)*s.dv
              let cki=ck0+(j-base)*s.dk; let cvi=cv0+(j-base)*s.dv
              let peak=stats.basePtr[row*2]; let mass=stats.basePtr[row*2+1]
              if not backwardProbabilities(dispatch,qp,kp,vp,gy,qi,ki,vi,gi,gs,s.dk,s.dv,count,
                  s.scale,peak,mass,dp[row],cast[ptr UncheckedArray[F]](addr probs[0]),
                  cast[ptr UncheckedArray[F]](addr derivs[0]),counts):
                fp[group]=1;break
              var kw,vw:int
              if dispatch.gradients!=nil and gs==1 and max(s.dk,s.dv)>=dispatch.lanes:
                kw=(s.dk div dispatch.lanes)*dispatch.lanes
                vw=(s.dv div dispatch.lanes)*dispatch.lanes
                dispatch.gradients(addr dqp[qi],addr dkp[ki],addr dvp[vi],
                  (if comp:addr cqp[qi] else:nil),(if comp:addr ckp[cki] else:nil),
                  (if comp:addr cvp[cvi] else:nil),addr qp[qi],addr kp[ki],addr gy[gi],
                  addr probs[0],addr derivs[0],int64(count),int64(s.dk),int64(s.dv))
                inc counts.uv
              if kw<s.dk or vw<s.dv:
                inc counts.us
                for t in 0..<count:
                  let p=probs[t]
                  if p==F(0):continue
                  let ds=derivs[t]
                  for z in kw..<s.dk:
                    addGradient(dqp[qi+z],cqp[qi+z],ds*kp[ki+t*s.dk+z])
                    addGradient(dkp[ki+t*s.dk+z],ckp[cki+t*s.dk+z],ds*qp[qi+z])
                  for z in vw..<s.dv:
                    addGradient(dvp[vi+t*s.dv+z],cvp[cvi+t*s.dv+z],p*gy[gi+z*gs])
            if fp[group]!=0:break
          if fp[group]!=0:break
          if comp:
            let k0=(group*s.keys+base)*s.dk; let v0=(group*s.keys+base)*s.dv
            for z in 0..<(stop-base)*s.dk:dkp[k0+z]+=ckp[ck0+z]
            for z in 0..<(stop-base)*s.dv:dvp[v0+z]+=cvp[cv0+z]
          base=stop
        if comp and fp[group]==0:
          let a=(b*s.heads+kh*share)*s.queries*s.dk
          for z in a..<a+share*s.queries*s.dk:dqp[z]+=cqp[z]
      discard sv.fetchAdd(counts.sv,moRelaxed);discard ss.fetchAdd(counts.ss,moRelaxed)
      discard sr.fetchAdd(counts.sr,moRelaxed);discard pv.fetchAdd(counts.pv,moRelaxed)
      discard ps.fetchAdd(counts.ps,moRelaxed);discard pr.fetchAdd(counts.pr,moRelaxed)
      discard uv.fetchAdd(counts.uv,moRelaxed);discard us.fetchAdd(counts.us,moRelaxed)
      discard stail.fetchAdd(counts.st,moRelaxed);discard ptail.fetchAdd(counts.pt,moRelaxed)
      discard dnative.fetchAdd(counts.dn,moRelaxed);discard dreplay.fetchAdd(counts.dr,moRelaxed)
      discard chunks.fetchAdd(1,moRelaxed)
    )
  for flag in failed:
    if flag!=0: failNumber("nonfinite typed attention backward")
  checkFinite(dq); checkFinite(dk); checkFinite(dv)
  let nsv=sv.load(moRelaxed);let npv=pv.load(moRelaxed);let nuv=uv.load(moRelaxed)
  let noReplay=sr.load(moRelaxed)==0 and pr.load(moRelaxed)==0 and dreplay.load(moRelaxed)==0
  lastBackwardStats=TypedAttentionBackwardStats(
    isa:(if nsv>0 or npv>0 or nuv>0 or kvVectorKeys>0 or stail.load(moRelaxed)>0 or ptail.load(moRelaxed)>0 or dnative.load(moRelaxed)>0:dispatch.isa else:isaScalar),
    scoreVectorKeys:nsv,scoreScalarKeys:ss.load(moRelaxed),scoreReplayKeys:sr.load(moRelaxed),
    dpVectorKeys:npv,dpScalarKeys:ps.load(moRelaxed),dpReplayKeys:pr.load(moRelaxed),
    scoreTailKeys:stail.load(moRelaxed),dpTailKeys:ptail.load(moRelaxed),
    updateVectorTiles:nuv,updateScalarTiles:us.load(moRelaxed),workerChunks:chunks.load(moRelaxed),
    tuning:finishOrderedTune(trial, successful=noReplay),
    correctionBytes:(if comp:(float64(q.numel)+(if split:0.0 else:float64(kc.numel)+float64(vc.numel)))*float64(sizeof(F)) else:0.0),
    deltaBytes:float64(rows)*float64(sizeof(F)),
    schedule:(if split:tbsSplit else:tbsGroups),
    scheduleTuning:finishSchedule(scheduleTrial,
      split==(scheduleTrial.selected==tbsSplit) and noReplay),
    jointTuning:finishJoint(jointTrial,split==(jointTrial.arm mod 3!=0) and noReplay),
    stagingProbabilityWrites:pwrites.load(moRelaxed),producerTiles:tiles.load(moRelaxed),
    producerEmptyTiles:emptyTiles.load(moRelaxed),deltaNativeRows:dnative.load(moRelaxed),deltaReplayRows:dreplay.load(moRelaxed),
    stagingBytes:2*plane*sizeof(F),compactStaging:split and compact,fullSpanStaging:split and fullSpan,
    kvSkippedKeys:(if split:groups*s.keys-2*kvPairs-kvSingles else:0),layout:(if split and pairLayout:tblPairs else:tblRows),
    kvPairs:kvPairs,kvSingles:kvSingles,
    waves:waves,queryChunks:queryChunks,kvChunks:kvChunks,kvVectorKeys:kvVectorKeys,
    kvScalarKeys:kvScalarKeys,queryNs:queryNs,kvNs:kvNs)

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
  forwardRows(q,cache.pages,cache.pageSize,s,false,cachedDecode=s.queries==1).y


when defined(nimmlOperatorTrace):
  proc attentionTraceInputs*[F:SomeFloat](cache:TypedAttentionCache[F]):seq[TensorOf[F]] =
    ## Owned snapshots of the actual saved forward values, not recomputed
    ## forward intermediates. Diagnostic-only, absent in production builds.
    @[cache.q.to(F),cache.k.to(F),cache.v.to(F),cache.y.to(F),cache.stats.to(F),
      fullOf[F]([1],cache.shape.scale)]

when defined(nimmlOperatorTrace64):
  proc attentionBackwardStageReplay*[F:SomeFloat](cache:TypedAttentionCache[F];
      upstream:TensorOf[F]):TensorOf[F] =
    ## Diagnostic-only replay of the exact probability/delta helpers on
    ## frozen inputs, using the last VJP's resolved ISA. No production
    ## scratch or instrumentation, no claim of recording the timed VJP.
    ## Cap visible cells before allocating a [cell,7] trace.
    let s=cache.shape
    let rows=numel([s.batch,s.heads,s.queries])
    if rows>4096 or s.keys>4096 or rows>4096 div s.keys:
      fail("attention stage replay exceeds diagnostic limit")
    var visible=0
    for i in 0..<s.queries:
      let (lo,hi)=keyRange(s,i)
      visible+=(hi-lo)*s.batch*s.heads
    result=emptyOf[F]([visible,7])
    let dispatch=orderedAttentionDispatch(F is float64,lastTypedAttentionBackwardStats().isa)
    let qp=cache.q.basePtr;let kp=cache.k.basePtr;let vp=cache.v.basePtr
    let gy=upstream.basePtr;let yp=cache.y.basePtr;let stats=cache.stats.basePtr
    let gs=upstream.strides[3]
    var pos=0
    var counts:BackwardCounts
    var score,prod,prob,ds:array[TypedAttentionTile,F]
    for b in 0..<s.batch:
      for h in 0..<s.heads:
        let group=b*s.groups+h div (s.heads div s.groups)
        for i in 0..<s.queries:
          let row=(b*s.heads+h)*s.queries+i
          let gi=rowBase(upstream,b,h,i)
          let delta=backwardDelta(dispatch,gy,yp,gi,row*s.dv,gs,s.dv,s.backwardScalarDelta,counts)
          let (lo,hi)=keyRange(s,i)
          var j=lo
          while j<hi:
            let count=min(TypedAttentionTile,hi-j)
            zeroMem(addr ds[0],count*sizeof(F))
            if not backwardProbabilities(dispatch,qp,kp,vp,gy,row*s.dk,
                (group*s.keys+j)*s.dk,(group*s.keys+j)*s.dv,gi,gs,s.dk,s.dv,count,
                s.scale,stats[row*2],stats[row*2+1],delta,
                cast[ptr UncheckedArray[F]](addr prob[0]),cast[ptr UncheckedArray[F]](addr ds[0]),counts,
                cast[ptr UncheckedArray[F]](addr score[0]),cast[ptr UncheckedArray[F]](addr prod[0])):
              failNumber("nonfinite attention stage replay")
            for k in 0..<count:
              for z,value in [F(row),F(j+k),score[k],prod[k],prob[k],delta,ds[k]]:
                result.basePtr[pos*7+z]=value
              inc pos
            j+=count
    doAssert pos==visible
