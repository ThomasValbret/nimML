## Isolated ISA-specific ordered contraction kernels. No global ISA flags.
## Contract: validated complete groups or bounded masked tails; writes finite lanes only; return
## successful lane bitset so caller can replay exceptional lanes exactly.
import ../dispatch
import std/[monotimes,times,hashes]
import ../../runtime/[execution_context,thread_state]

# Kernel-side verification cache, separate from the public uncached probe.
# Bounded slots per requested ISA per calling thread. Override changes
# select a verified slot; raw TLS values are never trusted as capabilities.
# As for process dispatch, assume stable CPU/OS feature support across
# the process's allowed execution domain. No allocation or locks.
var kernelIsaKnown {.threadvar.}: array[CpuIsa,bool]
var kernelIsaResolved {.threadvar.}: array[CpuIsa,CpuIsa]

proc cachedKernelIsa*(requested: CpuIsa): CpuIsa =
  if not kernelIsaKnown[requested]:
    kernelIsaResolved[requested] = resolveForcedIsa(requested)
    kernelIsaKnown[requested] = true
  kernelIsaResolved[requested]

type
  OrderedKernel* = proc(dst, broadcast, lanes: pointer;
      k, broadcastStep, kStep, laneStep, dstStep: int64;
      add: cint): uint32 {.cdecl, gcsafe, raises: [].}
  OrderedMode* = enum orderedF64, orderedF32Product, orderedF64Product
  OrderedDispatch* = object
    kernel*: OrderedKernel
    isa*: CpuIsa
    lanes*: int

when (defined(amd64) or defined(arm64) or defined(aarch64)) and
    (defined(gcc) or defined(clang)):
  import std/os
  const path = currentSourcePath().parentDir / "ordered_contract.c"
  const tailFlags = when defined(nimmlLot71Bench): " -DNML_COMPARE_TAIL71"
                    elif defined(nimmlLot70Bench): " -DNML_FREEZE_TAIL70"
                    else: ""
  # Earlier paired experiments must retain their original CPU kernels.
  const contractFlags = when defined(nimmlGemvComparison) and not defined(nimmlLot73Bench):
                          " -DNML_FREEZE_72"
                        else: ""
  {.compile(path, "-ffp-contract=off -fno-fast-math" & tailFlags & contractFlags).}
  template declaration(name: untyped) =
    proc name(dst, broadcast, lanes: pointer;
        k, broadcastStep, kStep, laneStep, dstStep: int64;
        add: cint): uint32 {.importc, cdecl, gcsafe, raises: [].}
  when defined(amd64):
    declaration(nml_ordered_avx2_f64)
    declaration(nml_ordered_avx2_f32)
    declaration(nml_ordered_avx2_wide)
    declaration(nml_ordered_avx512_f64)
    declaration(nml_ordered_avx512_f32)
    declaration(nml_ordered_avx512_wide)
  else:
    declaration(nml_ordered_neon_f64)
    declaration(nml_ordered_neon_f32)
    declaration(nml_ordered_neon_wide)

proc orderedDispatch*(mode: OrderedMode): OrderedDispatch =
  # Contexts normally resolve hardware before installing their TLS override.
  # Reuse a verified slot for each requested ISA, including raw TLS overrides.
  # Never probe or dispatch inside K. Unsupported compilers remain scalar.
  when not defined(nimmlForceScalar):
    let isa = cachedKernelIsa(activeIsa())
    when defined(amd64) and (defined(gcc) or defined(clang)):
      if isa == isaAvx512Fma:
        return OrderedDispatch(isa:isa,lanes:8,kernel:
          (case mode
           of orderedF64: nml_ordered_avx512_f64
           of orderedF32Product: nml_ordered_avx512_f32
           of orderedF64Product: nml_ordered_avx512_wide))
      if isa == isaAvx2Fma:
        return OrderedDispatch(isa:isa,lanes:4,kernel:
          (case mode
           of orderedF64: nml_ordered_avx2_f64
           of orderedF32Product: nml_ordered_avx2_f32
           of orderedF64Product: nml_ordered_avx2_wide))
    when (defined(arm64) or defined(aarch64)) and (defined(gcc) or defined(clang)):
      if isa == isaNeon:
        return OrderedDispatch(isa:isa,lanes:2,kernel:
          (case mode
           of orderedF64: nml_ordered_neon_f64
           of orderedF32Product: nml_ordered_neon_f32
           of orderedF64Product: nml_ordered_neon_wide))
  OrderedDispatch(isa:isaScalar)

type
  StrictTileKernel* = proc(dst,broadcast,lanes: pointer;
      k,rs,bs,ks,ls,os,ol: int64; rows,add: cint): uint64 {.cdecl,gcsafe,raises: [].}
  StrictTileDispatch* = object
    kernel*: StrictTileKernel
    lanes*: int
    isa*: CpuIsa
  StrictGemvKernel* = proc(dst,x,w:pointer; k,xs,ws:int64; add:cint):uint64
    {.cdecl,gcsafe,raises:[].}
  StrictGemvDispatch* = object
    kernel*: StrictGemvKernel
    vectors*: int

when (defined(amd64) or defined(arm64) or defined(aarch64)) and
    (defined(gcc) or defined(clang)):
  template tileDeclaration(name: untyped) =
    proc name(dst,broadcast,lanes: pointer;
      k,rs,bs,ks,ls,os,ol: int64; rows,add: cint): uint64 {.importc,cdecl,gcsafe,raises: [].}
  template gemvDeclaration(name:untyped) =
    proc name(dst,x,w:pointer; k,xs,ws:int64; add:cint):uint64
      {.importc,cdecl,gcsafe,raises:[].}
  when defined(amd64):
    gemvDeclaration(nml_gemv_avx2_f32)
    gemvDeclaration(nml_gemv_avx2_f64)
    gemvDeclaration(nml_gemv_avx2_wide)
    gemvDeclaration(nml_gemv_avx2_residual)
    gemvDeclaration(nml_gemv_avx512_f32)
    gemvDeclaration(nml_gemv_avx512_f64)
    gemvDeclaration(nml_gemv_avx512_wide)
    gemvDeclaration(nml_gemv_avx512_residual)
    tileDeclaration(nml_strict_avx2_f32)
    tileDeclaration(nml_strict_avx2_f64)
    tileDeclaration(nml_accurate_avx2_f32)
    tileDeclaration(nml_accurate_avx2_f64)
    tileDeclaration(nml_strict_avx512_f32)
    tileDeclaration(nml_strict_avx512_f64)
    tileDeclaration(nml_accurate_avx512_f32)
    tileDeclaration(nml_accurate_avx512_f64)
  else:
    gemvDeclaration(nml_gemv_neon_f32)
    gemvDeclaration(nml_gemv_neon_f64)
    gemvDeclaration(nml_gemv_neon_wide)
    gemvDeclaration(nml_gemv_neon_residual)
    tileDeclaration(nml_strict_neon_f32)
    tileDeclaration(nml_strict_neon_f64)
    tileDeclaration(nml_accurate_neon_f32)
    tileDeclaration(nml_accurate_neon_f64)

proc strictTileDispatch*(wide: bool; accurate=false; requested=activeIsa()): StrictTileDispatch =
  when not defined(nimmlForceScalar):
    let isa = cachedKernelIsa(requested)
    when defined(amd64) and (defined(gcc) or defined(clang)):
      if isa == isaAvx512Fma:
        return StrictTileDispatch(isa:isa,lanes:(if wide or accurate: 8 else: 16),
          kernel:(if accurate:
                     (if wide:nml_accurate_avx512_f64 else:nml_accurate_avx512_f32)
                  else:
                     (if wide:nml_strict_avx512_f64 else:nml_strict_avx512_f32)))
      if isa == isaAvx2Fma:
        return StrictTileDispatch(isa:isa,lanes:(if wide or accurate: 4 else: 8),
          kernel:(if accurate:
                     (if wide:nml_accurate_avx2_f64 else:nml_accurate_avx2_f32)
                  else:
                     (if wide:nml_strict_avx2_f64 else:nml_strict_avx2_f32)))
    when (defined(arm64) or defined(aarch64)) and (defined(gcc) or defined(clang)):
      if isa == isaNeon:
        return StrictTileDispatch(isa:isa,lanes:(if wide or accurate: 2 else: 4),
          kernel:(if accurate:
                     (if wide:nml_accurate_neon_f64 else:nml_accurate_neon_f32)
                  else:
                     (if wide:nml_strict_neon_f64 else:nml_strict_neon_f32)))
  StrictTileDispatch(isa:isaScalar)

proc strictGemvDispatch*(wide,accurate:bool; requested:CpuIsa):StrictGemvDispatch =
  ## Match the selected tile ISA, including any verified tuner override.
  when not defined(nimmlForceScalar) and (defined(gcc) or defined(clang)):
    template choose(n:int; f32,f64,widen,residual:untyped):untyped =
      StrictGemvDispatch(vectors:n,kernel:
        (if accurate: (if wide:residual else:widen)
         else: (if wide:f64 else:f32)))
    when defined(amd64):
      case cachedKernelIsa(requested)
      of isaAvx512Fma:
        return choose(4,nml_gemv_avx512_f32,nml_gemv_avx512_f64,
          nml_gemv_avx512_wide,nml_gemv_avx512_residual)
      of isaAvx2Fma:
        return choose(2,nml_gemv_avx2_f32,nml_gemv_avx2_f64,
          nml_gemv_avx2_wide,nml_gemv_avx2_residual)
      else: discard
    elif defined(arm64) or defined(aarch64):
      if cachedKernelIsa(requested)==isaNeon:
        return choose(4,nml_gemv_neon_f32,nml_gemv_neon_f64,
          nml_gemv_neon_wide,nml_gemv_neon_residual)
  StrictGemvDispatch(vectors:1)

type Kv64Kernel* = proc(dst,x,w:pointer):uint64 {.cdecl,gcsafe,raises:[].}

when (defined(amd64) or defined(arm64) or defined(aarch64)) and (defined(gcc) or defined(clang)):
  template kvDeclaration(name:untyped) =
    proc name(dst,x,w:pointer):uint64 {.importc,cdecl,gcsafe,raises:[].}
  when defined(amd64):
    kvDeclaration(nml_kv_avx2_wide)
    kvDeclaration(nml_kv_avx2_residual)
    kvDeclaration(nml_kv_avx512_wide)
    kvDeclaration(nml_kv_avx512_residual)
  else:
    kvDeclaration(nml_kv_neon_wide)
    kvDeclaration(nml_kv_neon_residual)

proc kv64Dispatch*(wide:bool; requested:CpuIsa):Kv64Kernel =
  ## Precise dense [1,128] x [128,64]. Caller guarantees contiguous storage.
  when not defined(nimmlForceScalar) and (defined(gcc) or defined(clang)):
    when defined(amd64):
      case cachedKernelIsa(requested)
      of isaAvx512Fma: return (if wide:nml_kv_avx512_residual else:nml_kv_avx512_wide)
      of isaAvx2Fma: return (if wide:nml_kv_avx2_residual else:nml_kv_avx2_wide)
      else: discard
    elif defined(arm64) or defined(aarch64):
      if cachedKernelIsa(requested)==isaNeon:
        return (if wide:nml_kv_neon_residual else:nml_kv_neon_wide)
  nil

type SmallGemvKernel* = proc(dst,x,w:pointer;depth,pitch,count:cint):uint64 {.cdecl,gcsafe,raises:[].}

when defined(nimmlLot71Bench):
  var singleVectorTail71* {.threadvar.}:bool

when (defined(amd64) or defined(arm64) or defined(aarch64)) and (defined(gcc) or defined(clang)):
  template smallDeclaration(name:untyped) =
    proc name(dst,x,w:pointer;depth,pitch,count:cint):uint64 {.importc,cdecl,gcsafe,raises:[].}
  when defined(amd64):
    smallDeclaration(nml_small_avx2_wide)
    smallDeclaration(nml_small_avx2_residual)
    smallDeclaration(nml_small_avx512_wide)
    smallDeclaration(nml_small_avx512_residual)
    when defined(nimmlLot71Bench):
      smallDeclaration(nml_small_avx512_wide_lot70)
      smallDeclaration(nml_small_avx512_residual_lot70)
  else:
    smallDeclaration(nml_small_neon_wide)
    smallDeclaration(nml_small_neon_residual)
    when defined(nimmlLot71Bench):
      smallDeclaration(nml_small_neon_wide_lot70)
      smallDeclaration(nml_small_neon_residual_lot70)

proc smallGemvDispatch*(wide:bool; requested:CpuIsa):SmallGemvKernel =
  ## One dense strip of 1..64 outputs. Caller bounds depth * pitch below 16,384.
  when not defined(nimmlForceScalar) and (defined(gcc) or defined(clang)):
    when defined(amd64):
      case cachedKernelIsa(requested)
      of isaAvx512Fma:
        when defined(nimmlLot71Bench):
          if singleVectorTail71:
            return (if wide:nml_small_avx512_residual_lot70 else:nml_small_avx512_wide_lot70)
        return (if wide:nml_small_avx512_residual else:nml_small_avx512_wide)
      of isaAvx2Fma: return (if wide:nml_small_avx2_residual else:nml_small_avx2_wide)
      else: discard
    elif defined(arm64) or defined(aarch64):
      if cachedKernelIsa(requested)==isaNeon:
        when defined(nimmlLot71Bench):
          if singleVectorTail71:
            return (if wide:nml_small_neon_residual_lot70 else:nml_small_neon_wide_lot70)
        return (if wide:nml_small_neon_residual else:nml_small_neon_wide)
  nil

# Online tuning of real calls. Each initiating thread owns a bounded cache;
# no allocation, locks, synthetic work, user-data inspection or extra VJP.
# Exact keys avoid conflating different tails, masks or scheduling policies.
type
  OrderedTunePhase* = enum otpBypass, otpWarmup, otpSample, otpSettled, otpFull, otpAbandoned
  OrderedTuneKey* = array[17,int]
  OrderedTuneStats* = object
    phase*:OrderedTunePhase
    completed*:int ## 2 warm + 6 measured successful calls
    failures*:int ## two rejected/replayed trials abandon this key
    avx2Ns*,avx512Ns*:int64 ## median real-call samples once settled
    avx2SamplesNs*,avx512SamplesNs*:array[3,int64] ## alternating paired timings
  OrderedTuneTicket* = object
    isa*:CpuIsa
    stats*:OrderedTuneStats
    slot,step:int
    started:MonoTime
  OrderedTuneEntry = object
    used,busy:bool
    key:OrderedTuneKey
    step,failures:int
    chosen:CpuIsa
    narrow,wide:array[3,int64]

const OrderedTuneCalls* = 8
const OrderedTuneSlots = 256
when defined(amd64) and (defined(gcc) or defined(clang)):
  var orderedTuneCache {.threadvar.}:array[OrderedTuneSlots,OrderedTuneEntry]

proc orderedTuningAllowed*():bool {.inline.} =
  when defined(amd64) and (defined(gcc) or defined(clang)) and
      not (defined(nimmlForceScalar) or defined(nimmlForceAvx2) or
           defined(nimmlForceAvx512) or defined(nimmlForceNeon)):
    let o=threadIsaOverride()
    if runtimeThreadState.context!=nil:
      let ctx=currentExecutionContext()
      return ctx.backend==backendAuto and o.enabled and o.isa==ctx.isa
    return not o.enabled
  else:false

func median3(a:array[3,int64]):int64 {.inline.} =
  max(min(a[0],a[1]),min(max(a[0],a[1]),a[2]))

proc beginOrderedTune*(key:OrderedTuneKey;baseline:CpuIsa;allowed:bool):OrderedTuneTicket =
  result.isa=baseline
  when defined(amd64) and (defined(gcc) or defined(clang)):
    if not allowed or baseline!=isaAvx512Fma:return
    let start=int(cast[uint](hash(key)) mod uint(OrderedTuneSlots))
    # No eviction: when saturated, keep the baseline for unseen shapes.
    # This prevents adversarial shape churn from causing endless sampling.
    for offset in 0..<OrderedTuneSlots:
      let i=(start+offset) mod OrderedTuneSlots
      let e=addr orderedTuneCache[i]
      if not e.used:
        e.used=true;e.key=key;e.chosen=baseline
      elif e.key!=key:continue
      if e.busy:return # same-thread nested invocation, no sample
      result.stats.completed=e.step
      result.stats.failures=e.failures
      if e.failures>=2:
        result.stats.phase=otpAbandoned
        return
      if e.step==OrderedTuneCalls:
        result.isa=e.chosen
        result.stats.phase=otpSettled
        result.stats.avx2Ns=median3(e.narrow)
        result.stats.avx512Ns=median3(e.wide)
        result.stats.avx2SamplesNs=e.narrow
        result.stats.avx512SamplesNs=e.wide
        return
      # Warm each ISA once; then three alternating AB/BA/AB pairs.
      const narrowSchedule=[false,true,true,false,false,true,true,false]
      result.isa=if narrowSchedule[e.step]:isaAvx2Fma else:baseline
      result.stats.phase=if e.step<2:otpWarmup else:otpSample
      result.slot=i+1;result.step=e.step
      e.busy=true
      return
    result.stats.phase=otpFull

proc startOrderedTune*(t:var OrderedTuneTicket) {.inline.} =
  if t.slot!=0:t.started=getMonoTime()

proc cancelOrderedTune*(t:OrderedTuneTicket) {.inline.} =
  when defined(amd64) and (defined(gcc) or defined(clang)):
    if t.slot!=0:
      let e=addr orderedTuneCache[t.slot-1]
      if e.step==t.step and e.busy:
        e.busy=false
        inc e.failures

func preferNarrowIsa*(narrow,wide:array[3,int64];unanimous:bool):bool =
  ## Some decode geometries would also switch the task incumbent with
  ## the ISA. Keep the wide baseline there on a contradictory pair.
  var votes=0
  for i in 0..<3:
    if narrow[i]<=0 or wide[i]<=0:return false
    if float64(narrow[i])*1.05<float64(wide[i]):inc votes
  votes>=(if unanimous:3 else:2) and
    float64(median3(narrow))*1.05<float64(median3(wide))

proc finishOrderedTune*(t:var OrderedTuneTicket;successful=true;unanimous=false):OrderedTuneStats =
  result=t.stats
  when defined(amd64) and (defined(gcc) or defined(clang)):
    if t.slot==0:return
    let e=addr orderedTuneCache[t.slot-1]
    let ns=(getMonoTime()-t.started).inNanoseconds
    e.busy=false
    t.slot=0
    if not successful or ns<=0:
      inc e.failures
      result.failures=e.failures
      return
    if e.step>=2:
      let pair=(e.step-2) div 2
      if t.isa==isaAvx2Fma:e.narrow[pair]=ns
      else:e.wide[pair]=ns
    inc e.step
    result.completed=e.step
    if e.step==OrderedTuneCalls:
      result.avx2Ns=median3(e.narrow)
      result.avx512Ns=median3(e.wide)
      result.avx2SamplesNs=e.narrow
      result.avx512SamplesNs=e.wide
      if preferNarrowIsa(e.narrow,e.wide,unanimous):
        e.chosen=isaAvx2Fma

# Tune only the partition of complete outputs, after ISA selection. One
# real call per step. No candidate can exceed the geometric or pool budget.
# Each calling thread owns bounded state and never retains tensor pointers.
type
  GemvTaskStats* = object
    phase*: OrderedTunePhase
    unanimous*:bool ## All six paired calls must clear the margin.
    limit*, completed*, chosen*: int
    initial*:int ## incumbent before voting, zero if tuning is bypassed
    elapsedNs*:int64 ## warmup/sample round trip only
  TaskEntry = object
    used,busy:bool
    key:OrderedTuneKey
    step,failures,chosen:int
    samples:array[4,array[6,int64]]
  GemvTaskTrial* = object
    tasks*:int
    stats*:GemvTaskStats
    slot,index,count,initial:int
    stable:bool
    started:MonoTime

const taskSlots=256
var taskCache {.threadvar.}:array[taskSlots,TaskEntry]

func candidate(index,limit:int):int {.inline.} =
  # Always try the actual cap, including non-power-of-two budgets.
  if index==3:limit else:min(1 shl index,limit)

func sustainedTaskGain*(challenger,incumbent:array[6,int64]; unanimous=false):bool =
  ## Two independent time windows must agree. A single descheduled call
  ## cannot move the choice, nor can a burst of three fast calls.
  var votes=0
  for start in [0,3]:
    let test=median3([challenger[start],challenger[start+1],challenger[start+2]])
    let base=median3([incumbent[start],incumbent[start+1],incumbent[start+2]])
    if float64(test)*1.07>=float64(base):return false
    for i in start..start+2:
      if challenger[i]<=0 or incumbent[i]<=0:return false
      if float64(challenger[i])*1.07<float64(incumbent[i]):inc votes
  votes >= (if unanimous:6 else:5)

proc beginGemvTasks*(key:OrderedTuneKey; limit,initial:int; stable=true;
                     unanimous=false):GemvTaskTrial =
  # Caller separates the policy and workload in the cache key.
  result.stable=stable
  result.initial=initial
  result.tasks=initial
  result.stats.limit=limit
  if limit<=1:return
  result.stats.unanimous=unanimous
  result.stats.initial=initial
  let h=cast[uint](hash(key))
  let start=int(h mod uint(taskSlots))
  # A key-specific odd stride visits distinct slots in the power-of-two
  # table. Limit misses to 16 probes, even under sustained shape churn.
  let stride=int((h shr 8) mod uint(taskSlots)) or 1
  for offset in 0..<16:
    let i=(start+offset*stride) mod taskSlots
    let e=addr taskCache[i]
    if not e.used:
      e.used=true
      e.key=key
    elif e.key!=key:continue
    if e.busy:return
    result.stats.completed=e.step
    if e.failures>=2:
      result.stats.phase=otpAbandoned
      return
    if e.chosen!=0:
      result.tasks=e.chosen
      result.stats.chosen=e.chosen
      result.stats.phase=otpSettled
      return
    let count=if limit<=2:2 elif limit<=4:3 else:4
    # Six measured rounds in forward / reverse pairs. Each candidate
    # sees both orders three times, even for an odd number of candidates.
    let turn=e.step div count
    let pos=e.step mod count
    result.index=if turn mod 2==0:pos else:count-1-pos
    result.tasks=candidate(result.index,limit)
    result.count=count
    result.stats.phase=if turn==0:otpWarmup else:otpSample
    result.slot=i+1
    e.busy=true
    result.started=getMonoTime()
    return
  result.stats.phase=otpFull

proc cancelGemvTasks*(t:var GemvTaskTrial) {.inline.} =
  if t.slot!=0:
    let e=addr taskCache[t.slot-1]
    e.busy=false
    inc e.failures
    t.slot=0

proc finishGemvTasks*(t:var GemvTaskTrial; successful:bool):GemvTaskStats =
  result=t.stats
  if t.slot==0:return
  let ns=(getMonoTime()-t.started).inNanoseconds
  result.elapsedNs=ns
  if not successful or ns<=0:
    cancelGemvTasks(t)
    return
  let e=addr taskCache[t.slot-1]
  e.busy=false
  t.slot=0
  let turn=e.step div t.count
  if turn>0:e.samples[t.index][turn-1]=ns
  inc e.step
  result.completed=e.step
  if e.step==(if t.stable:7 else:4)*t.count:
    var best=0
    if t.stable:
      # Start with the same prior used during ISA selection. Both a
      # downshift and an upshift must justify replacing it.
      for i in 0..<t.count:
        if candidate(i,t.stats.limit)==t.initial:best=i
      for i in 0..<t.count:
        if i!=best and sustainedTaskGain(e.samples[i],e.samples[best],t.stats.unanimous):
          best=i
    else:
      # Historical three-round vote, for paired benchmark builds only.
      template med(i:int):int64 =
        median3([e.samples[i][0],e.samples[i][1],e.samples[i][2]])
      for i in 1..<t.count:
        var votes=0
        for j in 0..2:
          if float64(e.samples[i][j])*1.07<float64(e.samples[best][j]):inc votes
        if votes>=2 and float64(med(i))*1.07<float64(med(best)):best=i
    e.chosen=candidate(best,t.stats.limit)
    result.chosen=e.chosen

## Runtime-dispatched row-local precise LayerNorm (no activation scratch).
type AccurateNormKernel* = proc(x,g,b,y,hat,inv:pointer;
    n,xs,gs,bs:int64;eps:float64):cint {.cdecl,gcsafe,raises:[].}
type NormWeightKernel* = proc(g,b:pointer;n:int64):cint {.cdecl,gcsafe,raises:[].}

when (defined(amd64) or defined(arm64) or defined(aarch64)) and (defined(gcc) or defined(clang)):
  template declare(name:untyped) =
    proc name(x,g,b,y,hat,inv:pointer;n,xs,gs,bs:int64;eps:float64):cint {.importc,cdecl,gcsafe,raises:[].}
  template declareCheck(name:untyped) =
    proc name(g,b:pointer;n:int64):cint {.importc,cdecl,gcsafe,raises:[].}
  declare(nml_norm_precise_f32)
  declare(nml_norm_precise_f64)
  when defined(amd64):
    declare(nml_norm_fma_f32)
    declare(nml_norm_fma_f64)
    declare(nml_ns2_f32)
    declare(nml_ns2_f64)
    declare(nml_ns5_f32)
    declare(nml_ns5_f64)
    declareCheck(nml_ns2_check_f32)
    declareCheck(nml_ns2_check_f64)
    declareCheck(nml_ns5_check_f32)
    declareCheck(nml_ns5_check_f64)
  else:
    declare(nml_nsn_f32)
    declare(nml_nsn_f64)
    declareCheck(nml_nsn_check_f32)
    declareCheck(nml_nsn_check_f64)

# Shared verification cache; the explicit legacy normalization comparison
# retains its uncached probe. Cache admission is independent of geometry.
proc normIsa(cache:bool):CpuIsa =
  let requested=activeIsa()
  if cache: cachedKernelIsa(requested) else: resolveForcedIsa(requested)

proc accurateNormKernel*(wide:bool; smallWidth=0; cachedSmall=false;
    preferNarrowFp32=false):AccurateNormKernel =
  when (defined(amd64) or defined(arm64) or defined(aarch64)) and (defined(gcc) or defined(clang)):
    when defined(amd64) and not defined(nimmlForceScalar):
      let isa=normIsa(cachedSmall or smallWidth>0)
      # Narrow FP32 is opt-in, not a universal CPU ranking. AVX512
      # verification also proves AVX2/FMA/YMM support. Forced backends and
      # forced-ISA builds keep their established selection.
      if isa==isaAvx512Fma and smallWidth>=16 and
          (wide or not preferNarrowFp32 or not orderedTuningAllowed()):
        return (if wide:nml_ns5_f64 else:nml_ns5_f32)
      if isa in {isaAvx2Fma,isaAvx512Fma}:
        if smallWidth>=4:
          return (if wide:nml_ns2_f64 else:nml_ns2_f32)
        return (if wide:nml_norm_fma_f64 else:nml_norm_fma_f32)
    when (defined(arm64) or defined(aarch64)) and not defined(nimmlForceScalar):
      if smallWidth>=2 and normIsa(cachedSmall or smallWidth>0)==isaNeon:
        return (if wide:nml_nsn_f64 else:nml_nsn_f32)
    return (if wide:nml_norm_precise_f64 else:nml_norm_precise_f32)
  else:
    # Unsupported C backend: caller replays the established implementation.
    return nil


proc accurateNormWeightKernel*(kernel:AccurateNormKernel):NormWeightKernel =
  ## The row selector has already verified the hardware. Do not query
  ## CPUID again or choose an unrelated ISA for the validation pass.
  when (defined(gcc) or defined(clang)) and not defined(nimmlForceScalar):
    when defined(amd64):
      if kernel==nml_ns2_f32:return nml_ns2_check_f32
      if kernel==nml_ns2_f64:return nml_ns2_check_f64
      if kernel==nml_ns5_f32:return nml_ns5_check_f32
      if kernel==nml_ns5_f64:return nml_ns5_check_f64
    elif defined(arm64) or defined(aarch64):
      if kernel==nml_nsn_f32:return nml_nsn_check_f32
      if kernel==nml_nsn_f64:return nml_nsn_check_f64
  nil
