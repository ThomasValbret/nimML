## Calibration invariants and whole-model numerical parity (no timing asserts).
import std/[atomics, math, json]
import nimml

template rejects(body: untyped) =
  block:
    var rejected = false
    try: body
    except ValueError: rejected = true
    doAssert rejected

block selection:
  let data = @[CpuThreadTiming(threads: 8, medianMs: 1.0),
    CpuThreadTiming(threads: 2, medianMs: 1.06),
    CpuThreadTiming(threads: 4, medianMs: 1.04),
    CpuThreadTiming(threads: 1, medianMs: 2.0)]
  doAssert chooseCpuThreads(data) == 4
  doAssert chooseCpuThreads(data,0) == 8
  doAssert chooseCpuThreads(data,0.07) == 2
  rejects: discard chooseCpuThreads([])
  rejects: discard chooseCpuThreads(data,NaN)
  rejects: discard chooseCpuThreads([CpuThreadTiming(threads: 1,medianMs: Inf)])
  rejects: discard cpuThreadCandidates(-1)
  let c = cpuThreadCandidates()
  doAssert c[0] == 1 and c[^1] == cpuProfileBudget()
  for i in 1..<c.len: doAssert c[i] > c[i-1]
  doAssert cpuThreadCandidates(1) == @[1]

let budget = min(4,cpuProfileBudget())
let candidates = if budget > 1: @[1,budget] else: @[1]

block trials:
  var order: seq[int]
  var firstDraws: seq[uint32]
  var checks = 0
  var usedWorker: Atomic[bool]
  let caller = getThreadId()
  let factory: CpuProbeFactory = proc(): CpuProbe =
    let ctx = currentExecutionContext()
    order.add(parallelCapacity())
    firstDraws.add(globalRng().nextU32())
    doAssert ctx.deterministic and activeIsa() == isaScalar
    var state = 0
    var prepared = false
    result.prepare = proc() =
      doAssert not prepared
      prepared = true
    result.run = proc() =
      doAssert prepared
      inc state
      let n = parallelCapacity()
      parallelForChunks(n,proc(lo,hi:int) {.gcsafe.} =
        if getThreadId() != caller: usedWorker.store(true))
    result.check = proc() =
      doAssert state > 0 and prepared
      prepared = false
      inc checks
  let old = newExecutionContext(threads=1, backend=backendScalar, seed=111,
    memoryLimit=100000)
  withContext(old):
    setGlobalSeed(998)
    discard globalRng().normal()
    let oldRng = globalRng()
    let oldJson = rngToJson(oldRng)
    let oldCtxRng = saveRngState(old)
    let oldMem = memoryUsed(old)
    let p = profileCpuThreads(factory,candidates,warmup=1,repetitions=2,rounds=2,
      backend=backendScalar,seed=555,poolThreads=budget)
    doAssert currentExecutionContext() == old and parallelCapacity() == 1
    doAssert activeIsa() == isaScalar and memoryUsed(old) == oldMem
    doAssert globalRng() == oldRng and rngToJson(oldRng) == oldJson
    doAssert saveRngState(old) == oldCtxRng
    doAssert checks == candidates.len * 2 * 3
    doAssert order.len == candidates.len * 2
    if budget > 1:
      doAssert order == @[1,budget,budget,1]
      doAssert usedWorker.load()
    for draw in firstDraws: doAssert draw == firstDraws[0]
    for timing in p.timings:
      doAssert timing.samplesMs.len == 4 and timing.medianMs >= 0
      doAssert timing.p95Ms >= timing.medianMs
    doAssert p.recommendedThreads in candidates
    let tuned = newProfiledExecutionContext(p)
    doAssert tuned.threads == p.recommendedThreads and tuned.seed == 555
    doAssert tuned.isa == isaScalar and tuned != old and tuned.pool != old.pool
    shutdown(tuned)
    rejects: discard profileCpuThreads(factory,[1,1])
    rejects: discard profileCpuThreads(factory,[0])
    rejects: discard profileCpuThreads(factory,[budget],maxThreads=0,warmup=0)
    rejects: discard profileCpuThreads(factory,[1],seed=0)
    rejects:
      discard profileCpuThreads(proc():CpuProbe = CpuProbe(),[1])
    doAssert currentExecutionContext() == old and globalRng() == oldRng
  shutdown(old)

block exceptionRestoration:
  let rawPool = newThreadPool(0)
  setThreadPoolOverride(rawPool)
  setThreadIsaOverride(isaScalar)
  setGlobalSeed(719)
  let oldRng = globalRng()
  let oldState = rngToJson(oldRng)
  var failed = false
  try:
    discard profileCpuThreads(proc():CpuProbe =
      discard globalRng().nextU32()
      CpuProbe(run: proc() = discard zeros([1024])),
      [1],warmup=1,repetitions=1,rounds=1,memoryLimit=64)
  except MemoryLimitError: failed = true
  doAssert failed
  doAssert globalRng() == oldRng and rngToJson(oldRng) == oldState
  doAssert threadPoolOverride() == rawPool and activeIsa() == isaScalar
  doAssert threadIsaOverride().enabled
  # The same guard also prevents accidental calibration within a pool task.
  parallelForChunks(rawPool,1,proc(lo,hi:int) {.gcsafe.} =
    {.cast(gcsafe).}:
      rejects:
        discard profileCpuThreads(proc():CpuProbe = CpuProbe(run: proc() = discard),[1]))
  clearThreadPoolOverride()
  clearThreadIsaOverride()
  shutdown(rawPool)

block scopedBudgets:
  let ctx = newExecutionContext(threads=budget,seed=81,deterministic=true,
    backend=backendScalar, memoryLimit=100000)
  let caller = getThreadId()
  var count: Atomic[int]
  withContext(ctx):
    let rngBefore = ctx.rng
    let x = ones([16])
    let memoryBefore = memoryUsed(ctx)
    let selected = CpuThreadProfile(recommendedThreads: 1, backend: backendScalar,
      isa: isaScalar, deterministic: true, memoryLimit: 100000)
    withProfiledThreads(selected):
      doAssert parallelCapacity() == 1 and currentExecutionContext() == ctx
      doAssert ctx.rng == rngBefore and memoryUsed(ctx) == memoryBefore
      parallelForChunks(17,proc(lo,hi:int) {.gcsafe.} =
        doAssert getThreadId() == caller and lo == 0 and hi == 17
        discard count.fetchAdd(hi-lo))
      withThreadBudget(budget):
        doAssert parallelCapacity() == 1
      doAssert cpuThreadCandidates() == @[1]
      rejects:
        discard profileCpuThreads(proc():CpuProbe = CpuProbe(run: proc() = discard),[2])
    doAssert count.load() == 17 and parallelCapacity() == budget
    if budget > 1:
      var workers: Atomic[int]
      withThreadBudget(2):
        doAssert parallelCapacity() == 2
        parallelForChunks(16,proc(lo,hi:int) {.gcsafe.} =
          if getThreadId() != caller: discard workers.fetchAdd(1))
      doAssert workers.load() == 1 and parallelCapacity() == budget
    rejects:
      withThreadBudget(1):
        raise newException(ValueError,"deliberate")
    doAssert parallelCapacity() == budget and threadBudgetLimit() == 0
    rejects:
      withThreadBudget(0): discard
    var incompatible = selected
    incompatible.memoryLimit = 0
    rejects:
      withProfiledThreads(incompatible): discard
    doAssert x.basePtr[0] == 1'f32
  shutdown(ctx)

type BudgetArg = object
  p: ThreadPool
  cap: int
  seen: ptr Atomic[int]

proc concurrentBudget(arg: BudgetArg) {.thread.} =
  setThreadPoolOverride(arg.p)
  let caller = getThreadId()
  let counter = arg.seen
  withThreadBudget(arg.cap):
    doAssert parallelCapacity() == arg.cap
    for _ in 0..<12:
      parallelForChunks(arg.p,16,proc(lo,hi:int) {.gcsafe.} =
        doAssert parallelCapacity() == 1
        if getThreadId() != caller: discard counter[].fetchAdd(1))
  doAssert threadBudgetLimit() == 0
  clearThreadPoolOverride()

if budget > 1:
  let shared = newThreadPool(budget-1)
  var one, two: Atomic[int]
  var a,b: Thread[BudgetArg]
  createThread(a,concurrentBudget,BudgetArg(p:shared,cap:1,seen:addr one))
  createThread(b,concurrentBudget,BudgetArg(p:shared,cap:2,seen:addr two))
  joinThread(a); joinThread(b)
  doAssert one.load() == 0 and two.load() == 12
  shutdown(shared)

proc compare(a,b: Tensor; tol=0.0007'f32) =
  doAssert a.shape == b.shape
  let ac = a.contiguous
  let bc = b.contiguous
  for i in 0..<a.numel:
    let x = ac.basePtr[i]; let y = bc.basePtr[i]
    doAssert abs(x-y) <= tol + tol * max(abs(x),abs(y)),
      "numerical parity: " & $i & " " & $x & " vs " & $y

proc compareAll(a,b: seq[Tensor]) =
  doAssert a.len == b.len
  for i in 0..<a.len: compare(a[i],b[i])

type ModelResult = object
  loss: float64
  values, weights, gradients: seq[Tensor]

proc runLm(n:int; moe:bool): ModelResult =
  let ctx = newExecutionContext(threads=n,seed=122,deterministic=true)
  try:
    withContext(ctx):
      withIsolatedGlobalRng(122):
        var cfg = transformerConfig(32,4,64,true)
        cfg.kvHeads = 2
        cfg.ropeBase = 10000
        if moe: enableMoe(cfg, nExperts=3,topK=2)
        let m = languageModel(64,40,2,cfg,pkNone)
        let ids = empty([2,33])
        for i in 0..<ids.numel: ids.basePtr[i] = Scalar((7*i+3) mod 64)
        let opt = adamw(lr=0.0001'f32,wd=0.01'f32)
        result.loss = trainLanguageBatch(m,opt,ids)
        m.training = false
        let prefix = slice(ids,1,0,32).contiguous
        let cache = newLanguageCache(m,2,40)
        let z = m.cachedPrefill(prefix,cache)
        let tail = slice(ids,1,32,33).contiguous
        var z1: Tensor
        withThreadBudget(1):
          z1 = m.cachedStep(tail,cache)
        doAssert parallelCapacity() == n and cache.used == 33
        result.values = @[z,z1,forward(m,ids)]
        result.weights = m.params
        result.gradients = m.grads
  finally: shutdown(ctx)

proc runSsm(n:int): ModelResult =
  let ctx = newExecutionContext(threads=n,seed=123,deterministic=true)
  try:
    withContext(ctx):
      withIsolatedGlobalRng(123):
        let cfg = ssmConfig(16,nState=8,scan=sskParallel)
        let m = sequential(ssmBlock(cfg),ssmBlock(cfg))
        let x = empty([2,67,16])
        x.randomUniformInPlace(-0.2,0.2)
        let target = zeros(x.shape)
        let opt = adamw(lr=0.0001'f32)
        zeroModelGrads(m)
        let y = forward(m,x)
        result.loss = float64(mseLoss(y,target).basePtr[0])
        let dx = backward(m,mseGrad(y,target))
        step(opt,params(m),grads(m))
        result.values = @[y,dx]
        result.weights = params(m)
        result.gradients = grads(m)
  finally: shutdown(ctx)

proc runVae(n:int): ModelResult =
  let ctx = newExecutionContext(threads=n,seed=124,deterministic=true)
  try:
    withContext(ctx):
      withIsolatedGlobalRng(124):
        let m = mlpVae(64,latent=8,hidden=[64,32],beta=0.1'f32)
        let x = empty([64,64])
        x.randomUniformInPlace(0,1)
        result.loss = float64(trainVaeStep(m,x,lr=0.0005'f32,rng=ctx.rng))
        m.training = false
        let (mu,logvar) = encode(m,x)
        result.values = @[mu,logvar,decode(m,mu)]
        result.weights = m.params
        result.gradients = m.grads
  finally: shutdown(ctx)

proc sameModel(a,b: ModelResult) =
  doAssert abs(a.loss-b.loss) <= 0.0007 + 0.0007*max(abs(a.loss),abs(b.loss))
  compareAll(a.values,b.values)
  compareAll(a.weights,b.weights)
  compareAll(a.gradients,b.gradients)

if budget > 1:
  sameModel(runLm(1,false),runLm(budget,false))
  sameModel(runLm(1,true),runLm(budget,true))
  sameModel(runSsm(1),runSsm(budget))
  sameModel(runVae(1),runVae(budget))
else:
  echo "Only one allowed CPU; multicore parity not executed"
shutdownPool()
echo "test_cpu_profile: OK"
