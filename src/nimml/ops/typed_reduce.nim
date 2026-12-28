## Ordered precision-aware forward reductions/contractions. No full-size copies;
## contiguous pointer loop, O(rank) strided cursor, disjoint complete-K tiles.
## CPU contraction microkernels preserve the scalar ordered contract.
import std/math
import ../core/[dtype, tensor]
import ../backend/cpu_features
import ../parallel/pool
import ../backend/precision/[ordered_contract, compact_contract]

when defined(gcc) or defined(clang):
  {.localPassC: "-ffp-contract=off -fno-fast-math".}

type
  TypedGemvPolicy* = enum
    ## Execution only, for homogeneous (1,K) x (K,N) contractions.
    ## The middle two policies isolate each change for qualification.
    tgvLegacy, tgvBlocked, tgvParallel, tgvAdaptive
  TypedMoments*[F] = object
    count*: int
    mean*, variance*: F # population variance (ddof=0)
  TypedContractionStats* = object
    ## Thread-local observation of the last raw typed contraction, not a plan
    ## promise. Native cells = finite SIMD results; replayed cells = fallback.
    isa*: CpuIsa
    nativeCells*, scalarCells*, replayedCells*: int
    blockedCells*: int ## cells attempted by multi-vector GEMV, including replay
    nativeF16Conversion*: bool
    tileTasks*: int ## logical independent tile ranges; 1 = serial
    tuning*:OrderedTuneStats
    scheduling*:GemvTaskStats
    kv64Cells*:int ## precise dense 128x64, including replay
    smallCells*:int ## variable-width dense SIMD, including masked lanes in range
  Compensated[F] = object
    total, correction: F

var lastContraction {.threadvar.}: TypedContractionStats

proc lastTypedContractionStats*(): TypedContractionStats =
  lastContraction

template requireArithmetic(F: typedesc) =
  when not (F is float32 or F is float64):
    {.error: "arithmetic and accumulator require float32 or float64".}

func finite[F](x: F): bool {.inline.} =
  classify(x) notin {fcNan,fcInf,fcNegInf}

proc addTerm[F](s: var Compensated[F]; x: F) {.inline.} =
  # Keep IEEE special values out of the compensation formula. The callers
  # may replay finite terms with scaling if accumulation alone overflowed.
  let t = s.total + x
  if not finite(t) or not finite(s.total) or not finite(x):
    s.total = t
    s.correction = F(0)
    return
  if abs(s.total) >= abs(x):
    s.correction += (s.total - t) + x
  else:
    s.correction += (x - t) + s.total
  s.total = t

func value[F](s: Compensated[F]): F {.inline.} = s.total + s.correction

template visitValues(t, v, body: untyped) =
  block:
    let count = t.numel
    if t.isContiguous:
      let data = t.basePtr
      for i in 0..<count:
        let v {.inject.} = data[i]
        body
    else:
      var cursor = newTensorReadCursor(t)
      for i in 0..<count:
        let v {.inject.} = nextTensorValue(cursor)
        body

template visitPairs(a,b,x,y,body: untyped) =
  block:
    let count = a.numel
    if a.isContiguous and b.isContiguous:
      let pa = a.basePtr
      let pb = b.basePtr
      for i in 0..<count:
        let x {.inject.} = pa[i]
        let y {.inject.} = pb[i]
        body
    else:
      var ca = newTensorReadCursor(a)
      var cb = newTensorReadCursor(b)
      for i in 0..<count:
        let x {.inject.} = nextTensorValue(ca)
        let y {.inject.} = nextTensorValue(cb)
        body

proc sumAs*[A,C,F](a: TensorOf[A]; compute: typedesc[C];
                  accumulate: typedesc[F]): F =
  ## Neumaier summation in F; input conversion to C is explicit.
  ## Empty => +0; NaN propagates; opposite infinities => NaN.
  requireArithmetic(C)
  requireArithmetic(F)
  checkTensor(a)
  if a.requiresGrad: raise newException(TensorError,"sumAs is raw forward only")
  var acc: Compensated[F]
  visitValues(a,x):
    acc.addTerm(F(floatingCast(x,C)))
  result = acc.value
  if finite(result): return
  # Rare path: if *all converted terms* are finite, an overflowed running
  # sum can sometimes be recovered without a larger temporary buffer.
  var scale = F(0)
  visitValues(a,x):
    let term = F(floatingCast(x,C))
    if not finite(term): return
    scale = max(scale,abs(term))
  if scale > F(0):
    var scaled: Compensated[F]
    visitValues(a,x):
      scaled.addTerm(F(floatingCast(x,C))/scale)
    result = scaled.value * scale

proc sumAs*[A,F](a: TensorOf[A]; accumulate: typedesc[F]): F =
  sumAs(a,F,F)

proc separateProduct[F](a,b: F): F {.inline.} =
  ## A volatile correctly typed temporary is the scalar rounding barrier.
  ## No FMA contraction even if the native compiler enables contraction.
  ## Optimized vector implementations belong in later ISA-specific lots.
  var rounded {.volatile.}: F = a*b
  rounded

proc dotAs*[A,B,C,F](a: TensorOf[A]; b: TensorOf[B]; compute: typedesc[C];
                     accumulate: typedesc[F]): F =
  requireArithmetic(C)
  requireArithmetic(F)
  checkTensor(a)
  checkTensor(b)
  if a.requiresGrad or b.requiresGrad or a.numel != b.numel:
    raise newException(TensorError,"incompatible raw dot operands")
  var acc: Compensated[F]
  visitPairs(a,b,x,y):
    let p = separateProduct(floatingCast(x,C),floatingCast(y,C))
    acc.addTerm(F(p))
  result = acc.value
  if finite(result): return
  # Product rounding/overflow is part of the specified compute contract:
  # only replay when every already-rounded accumulator term is finite.
  var scale = F(0)
  visitPairs(a,b,x,y):
    let term = F(separateProduct(floatingCast(x,C),floatingCast(y,C)))
    if not finite(term): return
    scale = max(scale,abs(term))
  if scale > F(0):
    var scaled: Compensated[F]
    visitPairs(a,b,x,y):
      let term = F(separateProduct(floatingCast(x,C),floatingCast(y,C)))
      scaled.addTerm(term/scale)
    result = scaled.value * scale

proc dotAs*[A,B,F](a: TensorOf[A]; b: TensorOf[B]; accumulate: typedesc[F]): F =
  dotAs(a,b,F,F)

proc momentsAs*[A,F](a: TensorOf[A]; arithmetic: typedesc[F]): TypedMoments[F] =
  ## Stable two-pass centered variance with scaled deviations to avoid
  ## premature square overflow. For finite inputs whose sum overflows,
  ## recompute mean using a max-magnitude scale. Empty is undefined.
  requireArithmetic(F)
  checkTensor(a)
  if a.requiresGrad: raise newException(TensorError,"momentsAs is raw forward only")
  let n = a.numel
  if n == 0: raise newException(TensorError,"momentsAs requires nonempty input")
  result.count = n
  var acc: Compensated[F]
  var scale = F(0)
  visitValues(a,x):
    let z = floatingCast(x,F)
    if not finite(z):
      result.mean = F(NaN)
      result.variance = F(NaN)
      return
    scale = max(scale,abs(z))
    acc.addTerm(z)
  if scale == F(0): return
  let total = acc.value
  if finite(total):
    result.mean = total / F(n)
  else:
    var scaled: Compensated[F]
    visitValues(a,x):
      scaled.addTerm(floatingCast(x,F) / scale)
    result.mean = (scaled.value / F(n)) * scale
  var spread = F(0)
  visitValues(a,x):
    spread = max(spread, abs(floatingCast(x,F)-result.mean))
  if spread == F(0): return
  if not finite(spread):
    result.variance = F(Inf)
    return
  var squares: Compensated[F]
  visitValues(a,x):
    let z = (floatingCast(x,F)-result.mean)/spread
    squares.addTerm(separateProduct(z,z))
  let sigma = spread * sqrt(max(F(0),squares.value / F(n)))
  result.variance = separateProduct(sigma,sigma)

proc logSumExpAs*[A,F](a: TensorOf[A]; arithmetic: typedesc[F]): F =
  ## Two-pass shift by maximum, with explicit NaN / Inf / empty semantics.
  requireArithmetic(F)
  checkTensor(a)
  if a.requiresGrad: raise newException(TensorError,"logSumExpAs is raw forward only")
  var peak = F(-Inf)
  visitValues(a,x):
    let z = floatingCast(x,F)
    if classify(z) == fcNan: return F(NaN)
    peak = max(peak,z)
  if not finite(peak): return peak
  var acc: Compensated[F]
  visitValues(a,x):
    acc.addTerm(F(exp(floatingCast(x,F)-peak)))
  peak + F(ln(acc.value))

# Matrix contractions share the exact same product barrier and compensated
# accumulator as dotAs. No per-cell tensor/view allocation or validation.
proc contractCell[A,B,C,F](ap: ptr UncheckedArray[A]; bp: ptr UncheckedArray[B];
    ai, bi, astep, bstep, k: int; initial: F; compute: typedesc[C]): F {.inline.} =
  var acc: Compensated[F]
  acc.addTerm(initial)
  template termAt(p: int): F =
    F(separateProduct(floatingCast(ap[ai+p*astep],C),
                      floatingCast(bp[bi+p*bstep],C)))
  for p in 0..<k:
    acc.addTerm(termAt(p))
  result = acc.value
  if finite(result) or not finite(initial): return
  var scale = abs(initial)
  for p in 0..<k:
    let term = termAt(p)
    if not finite(term): return
    scale = max(scale,abs(term))
  if scale > F(0):
    var scaled: Compensated[F]
    scaled.addTerm(initial/scale)
    for p in 0..<k:
      scaled.addTerm(termAt(p)/scale)
    result = scaled.value * scale

proc fusedResidual(a,b,c:float64):float64 {.importc:"fma",header:"<math.h>",raises:[],gcsafe.}

proc accurateCell[F:SomeFloat](ap,bp:ptr UncheckedArray[F];
    ai,bi,astep,bstep,k:int):F {.inline.} =
  when F is float32:
    # Each binary32 product is exactly representable in binary64.
    result=F(contractCell[F,F,float64,float64](ap,bp,ai,bi,astep,bstep,k,0.0,float64))
  else:
    var acc:Compensated[float64]
    for p in 0..<k:
      let a=ap[ai+p*astep];let b=bp[bi+p*bstep]
      let product=separateProduct(a,b)
      acc.addTerm(product)
      acc.correction+=fusedResidual(a,b,-product)
    result=acc.value
    if not finite(result):
      # Preserve the established overflow replay/nonfinite contract;
      # no claim of recovering products already overflowing binary64.
      result=contractCell[F,F,F,F](ap,bp,ai,bi,astep,bstep,k,F(0),F)

const maxStrictTasks = 32
const strictTileWork = 16384.0 # avoid dispatch/closure overhead for tiny contractions
const strictParallelWork = 1048576.0 # complete-cell work, never split K
const strictWorkPerTask = 262144.0

# The benchmark build can reproduce lot 68 alongside the current policy.
# Neither the switch nor its branch is present in library builds.
when defined(nimmlGemvComparison):
  var benchmarkLot68* {.threadvar.}:bool
else:
  const benchmarkLot68=false

# Decode reuses the same shapes across layers and tokens, with different
# cache locality from an isolated matmul. Never train one with the other.
var decodingGemv {.threadvar.}:bool
template withGemvDecode*(enabled:bool;body:untyped) =
  block:
    let previous=decodingGemv
    decodingGemv=enabled
    try:body
    finally:decodingGemv=previous

when defined(nimmlLot70Bench):
  type
    GemvExperiment* = enum
      geStable,geLot69,geLocalFixed,geSplitFixed,geSplitTuned
    GemvDecision* = object
      isa*:CpuIsa
      tasks*,steps*:int
      phase*,isaPhase*:OrderedTunePhase
  var gemvExperiment* {.threadvar.}:GemvExperiment
  var gemvDecisions* {.threadvar.}:array[13,GemvDecision]
  var gemvDecisionCount* {.threadvar.}:int
  template oldRules:bool = gemvExperiment!=geStable
  # Warm comparisons must change *only* the K/V split within each pair.
  # Prime the two shared policies using the local variants before the split.
  template variant:int =
    (case gemvExperiment
     of geSplitFixed:ord(geLocalFixed)
     of geSplitTuned:ord(geLot69)
     else:ord(gemvExperiment))
else:
  # tools/bench_ordered_attention.nim preserves the lot 68/69 grid.
  const oldRules=defined(nimmlGemvComparison) and not defined(nimmlLot71Bench)
  const variant=ord(oldRules)

proc scheduleFamily():int {.inline.} =
  if benchmarkLot68:1
  elif oldRules:2+variant
  elif decodingGemv:8
  else:0

when defined(nimmlLot73Bench):
  # One configuration per fresh process, before any tuning.
  var skipUp73*,skipDown73* {.threadvar.}:bool

when defined(nimmlLot74Bench):
  var priorTaskVote74* {.threadvar.}:bool

proc decodeLocalPrior(k,n,ac,br,bc,budget:int;accurate,add:bool;gemv:TypedGemvPolicy):bool {.inline.} =
  # Dense FP32 geometries where a change of ISA also changes the
  # two-participant incumbent. The ISA vote and task vote share this gate.
  if not decodingGemv or gemv!=tgvAdaptive or budget!=2 or add or
      ac!=1 or bc!=1 or br!=n:return false
  if accurate:return k==512 and n==256
  if k==512 and n==512:return true
  when not defined(nimmlGemvComparison) or defined(nimmlLot73Bench):
    # Native d512 FFN only. Two tasks can still win on both projections
    # independently. Preserve the earlier paired experiment definitions.
    if k==512 and n==768:
      when defined(nimmlLot73Bench):return not skipUp73
      else:return true
    if k==768 and n==512:
      when defined(nimmlLot73Bench):return not skipDown73
      else:return true
  false

when defined(nimmlLot72Bench):
  var previousVote72* {.threadvar.}:bool
  var isaEvidence72* {.threadvar.}:array[13,OrderedTuneStats]

when defined(nimmlLot71Bench):
  # Instrument complete contractions (including the scalar fallback).
  # Keep the overrides and their branches out of library builds.
  type Projection71* = object
    k*,n*,tasks*,initial*,small*,kv64*:int
    isa*:CpuIsa
    phase*,isaPhase*:OrderedTunePhase
    trialNs*:int64
  var probes71* {.threadvar.}:array[13,Projection71]
  var projectionCount71* {.threadvar.}:int
  var forceTasks71* {.threadvar.}:array[13,int]
  var disableSmall71* {.threadvar.}:bool
  proc record71(k,n:int) =
    doAssert projectionCount71<probes71.len
    let s=lastContraction
    when defined(nimmlLot72Bench):
      isaEvidence72[projectionCount71]=s.tuning
    doAssert s.replayedCells==0 and s.nativeCells+s.scalarCells==n
    probes71[projectionCount71]=Projection71(k:k,n:n,tasks:s.tileTasks,isa:s.isa,
      phase:s.scheduling.phase,isaPhase:s.tuning.phase,initial:s.scheduling.initial,
      trialNs:s.scheduling.elapsedNs,small:s.smallCells,kv64:s.kv64Cells)
    inc projectionCount71

proc denseSmall(k,n,ac,br,bc:int):bool {.inline.} =
  when defined(nimmlLot71Bench):
    if decodingGemv and disableSmall71:return false
  # Avoid a size product in integer arithmetic before proving its bound.
  not oldRules and not benchmarkLot68 and ac==1 and bc==1 and br==n and
    n>=8 and k>=8 and k<=16383 div n

proc smallGemv(m,k,n,bc:int; gemv:TypedGemvPolicy):bool {.inline.} =
  # Full groups only. For neighbouring widths reuse the multi-vector loop
  # and its single-vector and scalar tails. Do not admit transposed heads.
  not benchmarkLot68 and gemv in {tgvBlocked,tgvAdaptive} and
    m==1 and bc==1 and n>=32 and float64(k)*float64(n)>=8192.0

proc gemvTaskCap68(work:float64; lanes,n,elementBytes:int; strided:bool):int =
  # Estimate cost in vector iterations (ISA and product mode determine lanes).
  # A strided head gathers its lanes. Bound submission overhead even for
  # narrow vectors. A pool needs two grains and a cache line per task.
  let iterations = if strided: 4096 else: 8192
  let grain = float64(max(65536,lanes*iterations))
  let byWidth = n div max(lanes,64 div elementBytes)
  if work < 2.0*grain or byWidth<2: return 1
  min(min(parallelCapacity(),byWidth),int(min(float64(maxStrictTasks),work/grain)))

proc gemvTaskLimit(work:float64; lanes,n,elementBytes,units,budget:int;
    strided,accurate,decodePair:bool):int =
  # A single reused 512x256 matrix favors one task. Between large decode
  # projections two active participants may already be available. Admit
  # a measured pair only for that workload; preserve both width guards.
  if budget<=1:return 1
  let grain=if decodePair:65536
            elif strided:81920
            elif elementBytes==4 and not accurate:max(114688,8192*lanes)
            elif accurate and elementBytes==8:81920
            else:98304
  let byWidth=n div max(lanes,64 div elementBytes)
  let byWork=int(min(float64(maxStrictTasks),work/float64(grain)))
  max(1,min(min(units,byWidth),min(budget,byWork)))

proc strictTiles[F: SomeFloat](ap,bp,cp: ptr UncheckedArray[F];
    ao,bo,m,k,n,ar,ac,br,bc: int; add: bool;
    dispatch: StrictTileDispatch; accurate:bool; gemv:TypedGemvPolicy; isaSampling:bool): TypedContractionStats =
  ## Raw validated pointers only in the worker closure, no owner mutation
  ## or tensor allocation. One worker owns a complete output cell and all
  ## its K terms; exceptional cells replay against the unchanged initial C.
  let lanes = dispatch.lanes
  let alongN = n >= lanes and (bc == 1 or ar != 1 or m < lanes)
  let outer = if alongN: m else: n
  let inner = if alongN: n else: m
  let rowTile = if accurate:2 else:4
  let outerBlocks = (outer-1) div rowTile+1
  let innerBlocks = (inner-1) div lanes+1
  let work = float64(m)*float64(n)*float64(k)
  let multi = if gemv in {tgvBlocked,tgvAdaptive} and bc==1:
                strictGemvDispatch(F is float64,accurate,dispatch.isa)
              else: StrictGemvDispatch(vectors:1)
  # Partition only full multi-vector groups. The last worker also owns
  # any remaining complete vectors and the single scalar tail.
  let groups = if multi.kernel!=nil: inner div (lanes*multi.vectors) else: 0
  let units = if groups>0: groups else: innerBlocks
  var cap=1
  var trial:GemvTaskTrial
  if gemv in {tgvParallel,tgvAdaptive}:
    var fixed=benchmarkLot68
    when defined(nimmlLot70Bench):
      # For d512 decode the 512x256 products are precisely K and V.
      # Cross their placement with the large-projection policy.
      if decodingGemv and k==512 and n==256:
        if gemvExperiment in {geSplitFixed,geSplitTuned}:
          cap=min(2,min(parallelCapacity(),units))
      elif decodingGemv and gemvExperiment in {geLocalFixed,geSplitFixed}:
        fixed=true
    if fixed:
      cap=gemvTaskCap68(work,lanes,n,sizeof(F),bc!=1)
    elif work>131072.0 or (work==131072.0 and decodingGemv and not oldRules):
      let budget=parallelCapacity()
      let decodePair=decodingGemv and not oldRules and budget==2 and
        gemv==tgvAdaptive and bc==1 and ac==1 and br==n and (accurate or sizeof(F)==8)
      let limit=gemvTaskLimit(work,lanes,n,sizeof(F),units,budget,bc!=1,accurate,decodePair)
      if limit>1:
        # Keep the scheduling policy constant during ISA trials. Sample
        # only the selected ISA afterwards, with the full pool round trip.
        let firstPair=if decodePair:131072.0
                      elif decodingGemv and not oldRules:262144.0
                      else:393216.0
        cap=min(limit,if work<firstPair:1 elif work<786432.0:2 else:4)
        if not isaSampling:
          # Only change the incumbent after ISA selection. Both candidates
          # still get the same real calls and can win the two-window vote.
          # Preserve the frozen lot 68-70 comparisons in the benchmark tool.
          when F is float32 and (not defined(nimmlGemvComparison) or defined(nimmlLot71Bench)):
            # Only the selected AVX-512 path changes incumbent. Neither
            # the task limit nor the number of real-call samples changes.
            if dispatch.isa==isaAvx512Fma and decodeLocalPrior(k,n,ac,br,bc,budget,accurate,add,gemv):
              cap=1
          # Q/output in either product mode and both native FFN directions
          # oscillated on fresh starts. Keep both candidates and the sample count.
          var unanimous=false
          when F is float32 and (not defined(nimmlGemvComparison) or defined(nimmlLot74Bench)):
            unanimous=decodingGemv and gemv==tgvAdaptive and budget==2 and
              dispatch.isa==isaAvx512Fma and not add and ac==1 and bc==1 and
              br==n and ((k==512 and n==512) or (not accurate and
                ((k==512 and n==768) or (k==768 and n==512))))
            when defined(nimmlLot74Bench):
              if priorTaskVote74:unanimous=false
          let key:OrderedTuneKey=[3+scheduleFamily()+16*ord(unanimous),ord(F is float64),ord(accurate),m,k,n,ar,ac,br,bc,
            ord(add),budget,ord(gemv),ord(dispatch.isa),limit,units,lanes]
          trial=beginGemvTasks(key,limit,cap,stable=not oldRules,unanimous=unanimous)
          cap=trial.tasks
          when defined(nimmlLot71Bench):
            if decodingGemv and forceTasks71[projectionCount71]!=0:
              doAssert trial.stats.phase==otpSettled
              cap=forceTasks71[projectionCount71]
              doAssert cap in 1..limit
  elif work>=strictParallelWork:
    cap=min(parallelCapacity(),int(min(float64(maxStrictTasks),work/strictWorkPerTask)))
  defer:cancelGemvTasks(trial)
  let outerTasks = min(outerBlocks,cap)
  let innerTasks = min(units,max(1,cap div outerTasks))
  let tasks = outerTasks*innerTasks
  let addFlag = cint(ord(add))
  let kernel = dispatch.kernel
  # Per-task storage contains only the counters written once by the worker.
  # ISA and scheduler observations belong to the submitting thread.
  type TileCounts = object
    nativeCells, scalarCells, replayedCells, blockedCells:int
  var counts: array[maxStrictTasks,TileCounts]
  let results = cast[ptr UncheckedArray[TileCounts]](addr counts[0])
  proc boundary(i,n,t: int): int {.inline.} =
    i*(n div t)+min(i,n mod t)
  proc run(lo,hi: int) {.gcsafe.} =
    for task in lo..<hi:
      let ot = task div innerTasks
      let it = task mod innerTasks
      let o0 = boundary(ot,outerBlocks,outerTasks)
      let oEnd = boundary(ot+1,outerBlocks,outerTasks)
      let i0 = boundary(it,units,innerTasks)
      let iEnd = boundary(it+1,units,innerTasks)
      var stat: TileCounts
      template scalar(i,j: int) =
        block:
          let ci = i*n+j
          if accurate:
            cp[ci]=accurateCell(ap,bp,ao+i*ar,bo+j*bc,ac,br,k)
          else:
            cp[ci] = contractCell[F,F,F,F](ap,bp,ao+i*ar,bo+j*bc,ac,br,k,
              (if add: cp[ci] else:F(0)),F)
          inc stat.scalarCells
      var firstVector = i0
      if groups>0:
        # m=1, contiguous lanes, validated homogeneous storage. No K split.
        let width = lanes*multi.vectors
        let full = if width==64: high(uint64) else: (1'u64 shl width)-1
        for g in i0..<iEnd:
          let j = g*width
          let mask = multi.kernel(offsetPtr(cp,j),offsetPtr(ap,ao),offsetPtr(bp,bo+j),
            k.int64,ac.int64,br.int64,addFlag)
          stat.blockedCells += width
          if mask==full:
            stat.nativeCells += width
          else:
            for l in 0..<width:
              if (mask and (1'u64 shl l))!=0:
                inc stat.nativeCells
              else:
                inc stat.replayedCells
                scalar(0,j+l)
        firstVector = iEnd*multi.vectors
      let endVector = if groups==0: iEnd
                      elif it+1==innerTasks: innerBlocks
                      else: firstVector
      for ob in o0..<oEnd:
        let o = ob*rowTile
        let rows = min(rowTile,outer-o)
        for ib in firstVector..<endVector:
          let j = ib*lanes
          let count = min(lanes,inner-j)
          if count < lanes:
            for r in 0..<rows:
              for l in 0..<count:
                if alongN: scalar(o+r,j+l)
                else: scalar(j+l,o+r)
          else:
            let mask = if alongN:
              kernel(offsetPtr(cp,o*n+j),offsetPtr(ap,ao+o*ar),
                offsetPtr(bp,bo+j*bc),k.int64,ar.int64,ac.int64,
                br.int64,bc.int64,n.int64,1'i64,rows.cint,addFlag)
              else:
                kernel(offsetPtr(cp,j*n+o),offsetPtr(bp,bo+o*bc),
                  offsetPtr(ap,ao+j*ar),k.int64,bc.int64,br.int64,
                  ac.int64,ar.int64,1'i64,n.int64,rows.cint,addFlag)
            let cells = rows*lanes
            let full = if cells==64: high(uint64) else: (1'u64 shl cells)-1
            if mask == full:
              stat.nativeCells += cells
            else:
              for r in 0..<rows:
                for l in 0..<lanes:
                  if (mask and (1'u64 shl (r*lanes+l))) != 0:
                    inc stat.nativeCells
                  else:
                    inc stat.replayedCells
                    if alongN: scalar(o+r,j+l)
                    else: scalar(j+l,o+r)
      results[task] = stat
  if tasks == 1: run(0,1)
  else: parallelForChunks(tasks,run)
  result = TypedContractionStats(isa:dispatch.isa,tileTasks:tasks)
  for t in 0..<tasks:
    result.nativeCells += counts[t].nativeCells
    result.scalarCells += counts[t].scalarCells
    result.replayedCells += counts[t].replayedCells
    result.blockedCells += counts[t].blockedCells
  result.scheduling=finishGemvTasks(trial,result.replayedCells==0)

proc tunedStrictTiles[F:SomeFloat](ap,bp,cp:ptr UncheckedArray[F];
    ao,bo,m,k,n,ar,ac,br,bc:int;add,accurate:bool;gemv:TypedGemvPolicy):TypedContractionStats =
  var dispatch=strictTileDispatch(F is float64,accurate)
  let policy=if m==1:gemv else:tgvLegacy
  when defined(nimmlLot70Bench):
    defer:
      if decodingGemv and m==1 and gemvDecisionCount<gemvDecisions.len:
        gemvDecisions[gemvDecisionCount]=GemvDecision(isa:result.isa,
          tasks:result.tileTasks,steps:result.scheduling.completed,
          phase:result.scheduling.phase,isaPhase:result.tuning.phase)
        inc gemvDecisionCount
  if dispatch.kernel==nil or (m<dispatch.lanes and n<dispatch.lanes):return
  if accurate and not benchmarkLot68 and policy in {tgvBlocked,tgvAdaptive} and
      k==128 and n==64 and ac==1 and br==64 and bc==1 and not add:
    let kernel=kv64Dispatch(F is float64,dispatch.isa)
    if kernel!=nil:
      # No closure, task array, panel or tail for the dense K/V case.
      let mask=kernel(cp,offsetPtr(ap,ao),offsetPtr(bp,bo))
      result=TypedContractionStats(isa:dispatch.isa,tileTasks:1,
        blockedCells:64,kv64Cells:64,nativeCells:64)
      if mask!=high(uint64):
        for j in 0..<64:
          if (mask and (1'u64 shl j))==0:
            cp[j]=accurateCell(ap,bp,ao,bo+j,1,64,128)
            dec result.nativeCells
            inc result.scalarCells
            inc result.replayedCells
      return
  if accurate and policy in {tgvBlocked,tgvAdaptive} and denseSmall(k,n,ac,br,bc) and not add:
    let kernel=smallGemvDispatch(F is float64,dispatch.isa)
    if kernel!=nil:
      result=TypedContractionStats(isa:dispatch.isa,tileTasks:1,
        smallCells:n,nativeCells:n,blockedCells:n)
      var col=0
      while col<n:
        let count=min(64,n-col)
        let mask=kernel(offsetPtr(cp,col),offsetPtr(ap,ao),offsetPtr(bp,bo+col),
          cint(k),cint(n),cint(count))
        let full=if count==64:high(uint64) else:(1'u64 shl count)-1
        if mask!=full:
          for lane in 0..<count:
            if (mask and (1'u64 shl lane))==0:
              cp[col+lane]=accurateCell(ap,bp,ao,bo+col+lane,1,n,k)
              dec result.nativeCells
              inc result.scalarCells
              inc result.replayedCells
        col+=count
      return
  var trial:OrderedTuneTicket
  var unanimous=false
  if dispatch.isa==isaAvx512Fma and float64(m)*float64(k)*float64(n)>=65536.0:
    let budget=parallelCapacity()
    when F is float32 and (not defined(nimmlGemvComparison) or defined(nimmlLot72Bench)):
      unanimous=decodeLocalPrior(k,n,ac,br,bc,budget,accurate,add,policy)
      when defined(nimmlLot72Bench):
        if previousVote72:unanimous=false
    let key:OrderedTuneKey=[2,ord(F is float64),ord(accurate),m,k,n,ar,ac,br,bc,
      ord(add),budget,ord(policy),(if policy==tgvLegacy:0 else:scheduleFamily()),ord(unanimous),0,0]
    trial=beginOrderedTune(key,dispatch.isa,orderedTuningAllowed())
    if trial.isa==isaAvx2Fma:dispatch=strictTileDispatch(F is float64,accurate,isaAvx2Fma)
  defer:cancelOrderedTune(trial)
  startOrderedTune(trial)
  result=strictTiles(ap,bp,cp,ao,bo,m,k,n,ar,ac,br,bc,add,dispatch,accurate,policy,
    trial.stats.phase in {otpWarmup,otpSample})
  result.tuning=finishOrderedTune(trial,successful=result.replayedCells==0,unanimous=unanimous)

proc contractionShape[A,B](a: TensorOf[A]; b: TensorOf[B]; vector: static bool): seq[int] =
  checkTensor(a)
  checkTensor(b)
  if a.requiresGrad or b.requiresGrad:
    raise newException(TensorError,"matrix contraction is raw forward only")
  if a.shape.len != 2 or b.shape.len != (if vector: 1 else: 2) or
      a.shape[1] != b.shape[0]:
    raise newException(TensorError,"incompatible matrix contraction operands")
  when vector: @[a.shape[0]]
  else: @[a.shape[0],b.shape[1]]

proc validateDestination[A,B,R](dst: TensorOf[R]; a: TensorOf[A]; b: TensorOf[B];
    expected: openArray[int]) =
  checkTensor(dst)
  if dst.requiresGrad or dst.shape != expected or not dst.isContiguous:
    raise newException(TensorError,"contraction destination must be untracked, contiguous and correctly shaped")
  # Conservative storage-level alias rejection: disjoint views of a shared
  # allocation are also refused. No partial writes before validation.
  when R is A:
    if sameBuffer(dst,a): raise newException(TensorError,"destination aliases lhs")
  when R is B:
    if sameBuffer(dst,b): raise newException(TensorError,"destination aliases rhs")

proc contractInto[A,B,C,F,R](dst: TensorOf[R]; a: TensorOf[A]; b: TensorOf[B];
    compute: typedesc[C]; accumulate: typedesc[F]; add: bool; vector: static bool;
    gemv:TypedGemvPolicy=tgvLegacy) =
  requireArithmetic(C)
  requireArithmetic(F)
  requireArithmetic(R)
  let m = a.shape[0]
  let k = a.shape[1]
  let n = (when vector: 1 else: b.shape[1])
  when defined(nimmlLot71Bench):
    defer:
      if decodingGemv and m==1:record71(k,n)
  lastContraction = TypedContractionStats(isa:isaScalar)
  if m == 0 or n == 0: return
  if k == 0:
    if not add:
      for i in 0..<dst.numel: dst.basePtr[i] = R(0)
    return
  let ap = a.unsafeStorage.data
  let bp = b.unsafeStorage.data
  let cp = dst.basePtr
  let ar = a.strides[0]
  let ac = a.strides[1]
  let br = b.strides[0]
  let bc = (when vector: 0 else: b.strides[1])
  template scalarCell(i,j: int) =
    block:
      let ci = i*n+j
      let initial = if add: F(cp[ci]) else: F(0)
      cp[ci] = R(contractCell[A,B,C,F](ap,bp,a.offset+i*ar,b.offset+j*bc,ac,br,k,initial,C))

  # Homogeneous FP32/64 gets a register-tiled strict path. Keep compact and
  # widened products on their already-qualified kernels. Scalar and small
  # shapes retain the reference path and never create a pool submission.
  when A is F and B is F and C is F and R is F:
    if k >= 8 and (float64(m)*float64(n)*float64(k)>=strictTileWork or
        smallGemv(m,k,n,bc,gemv)):
      let stats=tunedStrictTiles(ap,bp,cp,a.offset,b.offset,m,k,n,ar,ac,br,bc,add,false,gemv)
      if stats.nativeCells+stats.scalarCells>0:
        lastContraction=stats
        return
  # Compact (or F32) storage, FP32 products and compensated accumulation.
  when C is float32 and F is float32 and R is float32 and
      (A is Float16 or A is BFloat16 or A is float32) and
      (B is Float16 or B is BFloat16 or B is float32):
    var stats: CompactStats
    compactContraction(stats,dst,a,b,m,k,n,ar,ac,br,bc,add,true,scalarCell)
    lastContraction = TypedContractionStats(isa:stats.isa,nativeCells:stats.nativeCells,
      scalarCells:stats.scalarCells,replayedCells:stats.replayedCells,
      nativeF16Conversion:stats.nativeF16Conversion)
  else:
    template countedScalar(i,j: int) =
      scalarCell(i,j)
      inc lastContraction.scalarCells

    # FP64 accum/output, F64 storage or matching F32 storage. Other contracts
    # retain the scalar reference (including mixed storage and compact half).
    # Complete SIMD lanes compute independent cells, never horizontal K sums.
    when F is float64 and R is float64 and
         ((A is float64 and B is float64 and C is float64) or
          (A is float32 and B is float32)):
      if k >= 8 and (m >= 2 or n >= 2):
        let mode = (when A is float64: orderedF64
                    elif C is float32: orderedF32Product
                    else: orderedF64Product)
        let dispatch = orderedDispatch(mode)
        if dispatch.kernel != nil:
          let lanes = dispatch.lanes
          # Prefer contiguous rows of B, otherwise contiguous rows of A
          # (transposed inputs / GEMV), then strided independent lanes.
          let alongN = n >= lanes and (bc == 1 or ar != 1 or m < lanes)
          if alongN or m >= lanes:
            lastContraction.isa = dispatch.isa
            let addFlag = cint(ord(add))
            if alongN:
              # Small N/M tiles preserve nearby cache lines across adjacent
              # rows, keeping the complete ordered K state in vector registers.
              const rowTile = 8
              const colTile = 64
              var i0 = 0
              while i0 < m:
                let iEnd = i0+min(rowTile,m-i0)
                var j0 = 0
                while j0 < n:
                  let jEnd = j0+min(colTile,n-j0)
                  for i in i0..<iEnd:
                    var j = j0
                    while jEnd-j >= lanes:
                      let mask = dispatch.kernel(offsetPtr(cp,i*n+j),
                        offsetPtr(ap,a.offset+i*ar), offsetPtr(bp,b.offset+j*bc),
                        int64(k),int64(ac),int64(br),int64(bc),1'i64,addFlag)
                      if mask == (1'u32 shl lanes)-1:
                        lastContraction.nativeCells += lanes
                      else:
                        for l in 0..<lanes:
                          if (mask and (1'u32 shl l)) != 0:
                            inc lastContraction.nativeCells
                          else:
                            inc lastContraction.replayedCells
                            countedScalar(i,j+l)
                      j += lanes
                    while j < jEnd:
                      countedScalar(i,j)
                      inc j
                  j0 = jEnd
                i0 = iEnd
            else:
              var i = 0
              while m-i >= lanes:
                for j in 0..<n:
                  let mask = dispatch.kernel(offsetPtr(cp,i*n+j),
                    offsetPtr(bp,b.offset+j*bc),offsetPtr(ap,a.offset+i*ar),
                    int64(k),int64(br),int64(ac),int64(ar),int64(n),addFlag)
                  if mask == (1'u32 shl lanes)-1:
                    lastContraction.nativeCells += lanes
                  else:
                    for l in 0..<lanes:
                      if (mask and (1'u32 shl l)) != 0:
                        inc lastContraction.nativeCells
                      else:
                        inc lastContraction.replayedCells
                        countedScalar(i+l,j)
                i += lanes
              while i < m:
                for j in 0..<n: countedScalar(i,j)
                inc i
            return
    for i in 0..<m:
      for j in 0..<n: countedScalar(i,j)

proc matmulAs*[A,B,C,F,R](a: TensorOf[A]; b: TensorOf[B];
    compute: typedesc[C]; accumulate: typedesc[F]; output: typedesc[R];
    gemv:TypedGemvPolicy=tgvLegacy): TensorOf[R] =
  ## Ordered, separate rounded products and compensated accumulation.
  ## Output is allocated exactly once, with no scratch storage.
  let sh = contractionShape(a,b,false)
  result = emptyOf[R](sh)
  contractInto(result,a,b,C,F,false,false,gemv)

proc matmulProductAccurate*[F:SomeFloat](a,b:TensorOf[F];gemv:TypedGemvPolicy=tgvLegacy):TensorOf[F] =
  ## Same storage/output dtype, explicit higher precision of each product:
  ## FP32 widens operands to FP64, FP64 recovers rounded product residual.
  ## No widened tensor or extra output allocation. Existing matmulAs is
  ## unchanged; this is a distinct opt-in numerical contract.
  requireArithmetic(F)
  let sh=contractionShape(a,b,false)
  result=emptyOf[F](sh)
  let m=sh[0];let n=sh[1];let k=a.shape[1]
  when defined(nimmlLot71Bench):
    defer:
      if decodingGemv and m==1:record71(k,n)
  lastContraction=TypedContractionStats(isa:isaScalar)
  if m==0 or n==0:return
  if k==0:
    for i in 0..<result.numel:result.basePtr[i]=F(0)
    return
  let ap=a.unsafeStorage.data;let bp=b.unsafeStorage.data;let cp=result.basePtr
  let ar=a.strides[0];let ac=a.strides[1];let br=b.strides[0];let bc=b.strides[1]
  if k>=8 and (float64(m)*float64(n)*float64(k)>=strictTileWork or
      smallGemv(m,k,n,bc,gemv) or
      (m==1 and gemv in {tgvBlocked,tgvAdaptive} and denseSmall(k,n,ac,br,bc))):
    let stats=tunedStrictTiles(ap,bp,cp,a.offset,b.offset,m,k,n,ar,ac,br,bc,false,true,gemv)
    if stats.nativeCells+stats.scalarCells>0:
      lastContraction=stats
      return
  for i in 0..<m:
    for j in 0..<n:
      cp[i*n+j]=accurateCell(ap,bp,a.offset+i*ar,b.offset+j*bc,ac,br,k)
  lastContraction.scalarCells=m*n

proc matvecAs*[A,B,C,F,R](a: TensorOf[A]; b: TensorOf[B];
    compute: typedesc[C]; accumulate: typedesc[F]; output: typedesc[R]): TensorOf[R] =
  let sh = contractionShape(a,b,true)
  result = emptyOf[R](sh)
  contractInto(result,a,b,C,F,false,true)

proc matmulIntoAs*[A,B,C,F,R](dst: TensorOf[R]; a: TensorOf[A]; b: TensorOf[B];
    compute: typedesc[C]; accumulate: typedesc[F]; add = false;
    gemv:TypedGemvPolicy=tgvLegacy) =
  ## add=true includes the old destination, converted to accumulator type,
  ## as the first compensated term; K=0 is a no-op in add mode.
  let sh = contractionShape(a,b,false)
  validateDestination(dst,a,b,sh)
  contractInto(dst,a,b,C,F,add,false,gemv)

proc matvecIntoAs*[A,B,C,F,R](dst: TensorOf[R]; a: TensorOf[A]; b: TensorOf[B];
    compute: typedesc[C]; accumulate: typedesc[F]; add = false) =
  let sh = contractionShape(a,b,true)
  validateDestination(dst,a,b,sh)
  contractInto(dst,a,b,C,F,add,true)
