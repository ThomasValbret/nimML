## Opt-in, workload-specific CPU calibration. No implicit benchmark, global
## tuning cache, or change to the default execution policy.
import std/[algorithm, cpuinfo, math, monotimes, times]
import ../backend/dispatch
when defined(linux):
  from ../backend/os/linux import availableLogicalCpus
import ../core/alloc
import ../data/rng
import ../parallel/pool
import ./[execution_context, thread_state]

type
  CpuProbe* = object
    ## Factory builds PRIVATE workload state in the trial context.
    ## prepare/check are optional and excluded from wall time; run is required.
    prepare*, run*, check*: proc() {.closure.}
  CpuProbeFactory* = proc(): CpuProbe {.closure.}
  CpuThreadTiming* = object
    threads*: int
    medianMs*, p95Ms*: float64
    samplesMs*: seq[float64]
  CpuThreadProfile* = object
    timings*: seq[CpuThreadTiming]
    recommendedThreads*, availableThreads*: int
    warmup*, repetitions*, rounds*, memoryLimit*, poolThreads*: int
    tolerance*: float64
    backend*: BackendKind
    isa*: CpuIsa
    deterministic*: bool
    seed*: uint64

var profiling {.threadvar.}: bool

proc cpuProfileBudget*(): int =
  ## Affinity-aware on Linux, logical CPU count elsewhere. Quotas, competing
  ## processes and heterogeneous CPU speed are not inferred from that count.
  when defined(linux):
    min(availableLogicalCpus(), MaxWorkers + 1)
  else:
    min(max(1, countProcessors()), MaxWorkers + 1)

proc cpuThreadCandidates*(maxThreads = 0): seq[int] =
  if maxThreads < 0:
    raise newException(ValueError, "CPU profile maxThreads must be >= 0")
  let available = if threadBudgetLimit() > 0: min(cpuProfileBudget(),threadBudgetLimit())
                  else: cpuProfileBudget()
  let limit = if maxThreads == 0: available else: min(maxThreads,available)
  var n = 1
  while n < limit:
    result.add(n)
    n *= 2
  result.add(limit)

proc chooseCpuThreads*(timings: openArray[CpuThreadTiming]; tolerance = 0.05): int =
  ## Lowest thread budget within tolerance of the best observed median.
  ## This is an empirical choice, NOT a global optimum or a performance SLA.
  if timings.len == 0 or classify(tolerance) in {fcNan, fcInf, fcNegInf} or
      tolerance < 0 or tolerance > 1:
    raise newException(ValueError, "CPU profile: timings and tolerance in [0,1] required")
  var best = Inf
  for t in timings:
    if t.threads < 1 or t.threads > MaxWorkers + 1 or
        classify(t.medianMs) in {fcNan, fcInf, fcNegInf} or t.medianMs < 0:
      raise newException(ValueError, "CPU profile: invalid timing")
    best = min(best, t.medianMs)
  result = high(int)
  for t in timings:
    if t.medianMs <= best * (1 + tolerance):
      result = min(result, t.threads)

proc runTrial(factory: CpuProbeFactory; ctx: ExecutionContext;
              budget, warmup, repetitions: int): seq[float64] =
  ## Explicit state snapshot also handles callers using raw TLS overrides
  ## rather than withContext. Isolate the older globalRng-based initializers.
  let savedRuntime = runtimeThreadState
  let savedPool = threadPoolOverride()
  let savedIsa = threadIsaOverride()
  let savedMemory = threadMemoryState()
  try:
    runtimeThreadState = RuntimeThreadState()
    discard enterContext(ctx)
    withThreadBudget(budget):
      withIsolatedGlobalRng(ctx.seed):
        let probe = factory()
        if probe.run == nil:
          raise newException(ValueError, "CPU profile: factory returned no run callback")
        for i in 0..<warmup + repetitions:
          if probe.prepare != nil: probe.prepare()
          let start = getMonoTime()
          probe.run()
          let ms = float64(inNanoseconds(getMonoTime() - start)) / 1e6
          if probe.check != nil: probe.check()
          if i >= warmup: result.add(ms)
  finally:
    runtimeThreadState = savedRuntime
    setThreadPoolOverride(savedPool)
    if savedIsa.enabled: setThreadIsaOverride(savedIsa.isa)
    else: clearThreadIsaOverride()
    installThreadMemoryState(savedMemory)
    shutdown(ctx)

proc profileCpuThreads*(factory: CpuProbeFactory;
                        candidates: openArray[int] = [];
                        maxThreads = 0; poolThreads = 0; warmup = 2; repetitions = 7; rounds = 3;
                        tolerance = 0.05; backend = backendAuto;
                        deterministic = true; memoryLimit = 0;
                        seed = 42'u64): CpuThreadProfile =
  ## Each candidate/round uses a fresh context and a fresh probe, identical
  ## seed and number of calls. Rotate the first candidate each round. Only
  ## run is timed; setup, optional prepare/check and pool teardown are not.
  ## poolThreads=0 sizes each pool to its candidate; a positive value
  ## provisions the same pool size for each candidate and measures scoped caps.
  ## Caller must keep trial data/model/cache/optimizer private, and not
  ## capture mutable production state. This does not rewind external effects.
  ## Trials are sequential, and cannot be invoked in a pool job.
  if factory == nil or insidePoolJob() or profiling or maxThreads < 0 or poolThreads < 0 or warmup < 1 or
      repetitions < 1 or rounds < 1 or warmup > high(int) - repetitions or
      repetitions > high(int) div rounds or memoryLimit < 0 or seed == 0 or
      classify(tolerance) in {fcNan, fcInf, fcNegInf} or tolerance < 0 or tolerance > 1:
    raise newException(ValueError, "CPU profile: invalid calibration options or nested pool job")
  profiling = true
  defer: profiling = false
  let available = cpuProfileBudget()
  let ceiling = if threadBudgetLimit() > 0: min(available,threadBudgetLimit())
                else: available
  let limit = if maxThreads == 0: ceiling else: min(maxThreads, ceiling)
  var budgets = if candidates.len == 0: cpuThreadCandidates(limit) else: @candidates
  budgets.sort()
  for i, n in budgets:
    if n < 1 or n > limit or (i > 0 and n == budgets[i-1]):
      raise newException(ValueError, "CPU profile: invalid or duplicate thread budget")
  if poolThreads != 0 and (poolThreads < budgets[^1] or poolThreads > ceiling):
    raise newException(ValueError, "CPU profile: provisioned pool must contain all candidates")
  result = CpuThreadProfile(poolThreads: poolThreads, availableThreads: available, warmup: warmup,
    repetitions: repetitions, rounds: rounds, memoryLimit: memoryLimit,
    tolerance: tolerance, backend: backend, isa: resolveBackend(backend),
    deterministic: deterministic, seed: seed)
  for n in budgets: result.timings.add(CpuThreadTiming(threads: n))
  for round in 0..<rounds:
    for pos in 0..<budgets.len:
      let index = (round mod budgets.len + pos) mod budgets.len
      let n = if poolThreads == 0: budgets[index] else: poolThreads
      let ctx = newExecutionContext(threads = n, backend = backend,
        deterministic = deterministic, memoryLimit = memoryLimit, seed = seed)
      result.timings[index].samplesMs.add(runTrial(factory, ctx, budgets[index], warmup, repetitions))
  for t in result.timings.mitems:
    var sorted = t.samplesMs
    sorted.sort()
    let mid = sorted.len div 2
    t.medianMs = if sorted.len mod 2 == 0:
      (sorted[mid-1] + sorted[mid]) * 0.5
      else: sorted[mid]
    t.p95Ms = sorted[clamp(int(ceil(float64(sorted.len) * 0.95)) - 1, 0, sorted.high)]
  result.recommendedThreads = chooseCpuThreads(result.timings, tolerance)

proc newProfiledExecutionContext*(profile: CpuThreadProfile): ExecutionContext =
  ## Explicit adoption with fresh runtime state; no change to default context
  ## and no sharing of benchmark state. Recalibrate after changing hardware,
  ## affinity, memory limit, ISA or workload shape/mode.
  if profile.recommendedThreads < 1 or profile.recommendedThreads > cpuProfileBudget() or
      resolveBackend(profile.backend) != profile.isa:
    raise newException(ValueError, "CPU profile: budget or ISA no longer available")
  newExecutionContext(threads = profile.recommendedThreads, backend = profile.backend,
    deterministic = profile.deterministic, memoryLimit = profile.memoryLimit,
    seed = profile.seed)

proc checkCpuProfile*(profile: CpuThreadProfile) =
  ## Validate adoption inside an already active execution context; no hidden
  ## change of ISA, determinism, memory accounting or provisioned pool size.
  if profile.recommendedThreads < 1 or profile.recommendedThreads > cpuProfileBudget() or
      profile.recommendedThreads > parallelCapacity() or activeIsa() != profile.isa or
      isDeterministicExecution() != profile.deterministic or
      threadMemoryState().limit != profile.memoryLimit:
    raise newException(ValueError, "CPU profile: current execution policy does not match")

template withProfiledThreads*(profile: CpuThreadProfile; body: untyped): untyped =
  ## Apply the measured budget on the existing context. Useful for alternating
  ## prefill and decode without replacing the KV cache or context RNG.
  block:
    let selected = profile
    checkCpuProfile(selected)
    withThreadBudget(selected.recommendedThreads):
      body
