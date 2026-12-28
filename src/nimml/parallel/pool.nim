## Pools de threads persistants.
##
## N1: les échecs worker reportent un message tronqué au soumissionnaire.
## N2: chaque `ThreadPool` a ses propres submitLock / workers. Les appelants
## concurrents qui ont besoin de travail parallèle chevauché doivent utiliser
## des pools distincts (`newThreadPool`) ; le pool défaut process sérialise
## encore ses propres soumissionnaires.
## N3: `addQuitProc` arrête le pool défaut à la sortie du process (les locks
## POSIX n'exigent pas de deinit strict ; on évite surtout des threads orphelins).
## Nested `parallelFor*` depuis un worker s'exécute toujours en série.
import std/[locks, cpuinfo, exitprocs]
import ../backend/dispatch
import ../core/alloc
import ../runtime/thread_state

const
  MaxWorkers* = 63
  MaxWorkerMsg* = 512

type
  JobFn* = proc(t0, t1: int) {.gcsafe, closure.}
  WorkerJobError* = object of CatchableError
  ThreadPool* = ref object
    submitLock, jobLock: Lock
    workReady: array[MaxWorkers,Cond]
    jobDone: Cond
    generation: uint64
    workerGeneration: array[MaxWorkers,uint64]
    pending, gN: int
    ## -1 = auto (`countProcessors()-1`) ; sinon nombre exact de workers (hors thread appelant).
    targetWorkers: int
    initialized, stopping, workerFailed: bool
    workerMsg: string
    job: JobFn
    jobIsa: CpuIsa
    jobMemory: ThreadMemoryState
    jobRuntime: RuntimeThreadState
    memoryFailed: bool
    ranges: array[MaxWorkers, tuple[a, b: int]]
    workers: array[MaxWorkers, Thread[WorkerArg]]
  WorkerArg = object
    pool: pointer
    id: int

var inWorker {.threadvar.}: bool
var tlBudget {.threadvar.}: int ## 0 = full configured pool, otherwise a ceiling.

when defined(nimmlLot71Bench):
  # Bench-only A/B. The caller still owns submitLock until all workers
  # return. Job state and each generation are published under jobLock.
  var unlockBeforeWake71* {.threadvar.}: bool
else:
  const unlockBeforeWake71 = false

proc threadBudgetLimit*(): int {.inline.} =
  ## Scoped ceiling on total participating threads; 0 means no extra limit.
  tlBudget

proc enterThreadBudget(threads: int): int =
  ## A scope may narrow, never widen, an enclosing scope. Returns previous cap.
  if threads < 1:
    raise newException(ValueError, "thread budget must be positive")
  result = tlBudget
  tlBudget = if tlBudget == 0: threads else: min(tlBudget, threads)

proc leaveThreadBudget(previous: int) =
  ## Restore only the value returned by enterThreadBudget.
  tlBudget = previous

template withThreadBudget*(threads: int; body: untyped): untyped =
  ## Limit participants on this caller without replacing its pool, context,
  ## RNG or memory account. Other callers are unaffected.
  block:
    let previous = enterThreadBudget(threads)
    try: body
    finally: leaveThreadBudget(previous)

## Override TLS : `ExecutionContext` / `withContext` (évite le pool défaut process).
var tlPoolOverride {.threadvar.}: ThreadPool
var
  defaultPoolLock: Lock
  defaultPoolInst: ThreadPool
  defaultPoolReady: bool

initLock(defaultPoolLock)

proc initPoolLocks(p: ThreadPool) =
  initLock(p.submitLock)
  initLock(p.jobLock)
  for i in 0..<MaxWorkers: initCond(p.workReady[i])
  initCond(p.jobDone)

proc newThreadPool*(workers = -1): ThreadPool =
  ## Independent pool for overlapping parallel work (N2).
  ## `workers` : nombre de threads worker (-1 = auto, 0 = sérialisé côté appelant seul).
  result = ThreadPool(targetWorkers: workers)
  initPoolLocks(result)

proc setThreadPoolOverride*(p: ThreadPool) {.inline.} =
  tlPoolOverride = p

proc clearThreadPoolOverride*() {.inline.} =
  tlPoolOverride = nil

proc threadPoolOverride*(): ThreadPool {.inline.} =
  tlPoolOverride

proc captureMsg(dst: var string, msg: string) =
  if msg.len == 0: return
  if dst.len == 0:
    dst = if msg.len <= MaxWorkerMsg: msg else: msg[0 ..< MaxWorkerMsg]
  elif dst.len < MaxWorkerMsg:
    let room = MaxWorkerMsg - dst.len
    let piece = if msg.len + 2 <= room: "; " & msg
                else: "; " & msg[0 ..< max(0, room - 2)]
    dst.add(piece)

proc workerMain(arg: WorkerArg) {.thread.} =
  inWorker = true
  let p = cast[ThreadPool](arg.pool)
  var seen = 0'u64
  {.cast(gcsafe).}:
    while true:
      acquire(p.jobLock)
      while not p.stopping and seen == p.workerGeneration[arg.id]:
        wait(p.workReady[arg.id], p.jobLock)
      if p.stopping:
        release(p.jobLock)
        break
      seen = p.workerGeneration[arg.id]
      let fn = p.job
      let isa = p.jobIsa
      let mem = p.jobMemory
      let rt = p.jobRuntime
      let (a, b) = p.ranges[arg.id]
      release(p.jobLock)
      var failed = false
      var localMsg = ""
      var memoryFailed = false
      try:
        if fn != nil and a < b:
          setThreadIsaOverride(isa)
          installThreadMemoryState(mem)
          runtimeThreadState = rt
          try:
            fn(a, b)
          finally:
            runtimeThreadState = RuntimeThreadState()
            clearThreadMemoryAccount()
            clearThreadIsaOverride()
      except MemoryLimitError as e:
        failed = true
        memoryFailed = true
        localMsg = e.msg
      except CatchableError as e:
        # Copy the message before leaving this thread; do not move the exception.
        failed = true
        localMsg = e.msg
      finally:
        acquire(p.jobLock)
        if failed:
          p.workerFailed = true
          p.memoryFailed = p.memoryFailed or memoryFailed
          captureMsg(p.workerMsg, localMsg)
        dec p.pending
        if p.pending == 0: signal(p.jobDone)
        release(p.jobLock)

proc stopLocked(p: ThreadPool) {.gcsafe.} =
  ## Caller owns submitLock; no job is outstanding.
  {.cast(gcsafe).}:
    acquire(p.jobLock)
    p.stopping = true
    for i in 0..<p.gN: signal(p.workReady[i])
    release(p.jobLock)
    for i in 0..<p.gN: joinThread(p.workers[i])
    acquire(p.jobLock)
    p.gN = 0
    p.generation = 0
    for i in 0..<MaxWorkers: p.workerGeneration[i]=0
    p.pending = 0
    p.job = nil
    p.jobMemory = ThreadMemoryState()
    p.jobRuntime = RuntimeThreadState()
    p.initialized = false
    p.stopping = false
    p.workerFailed = false
    p.workerMsg = ""
    release(p.jobLock)

proc ensureLocked(p: ThreadPool) {.gcsafe.} =
  {.cast(gcsafe).}:
    if p.initialized: return
    let n =
      if p.targetWorkers >= 0: min(max(0, p.targetWorkers), MaxWorkers)
      else: min(max(0, countProcessors() - 1), MaxWorkers)
    try:
      for i in 0..<n:
        createThread(p.workers[i], workerMain, WorkerArg(pool: cast[pointer](p), id: i))
        inc p.gN
      p.initialized = true
    except Exception:
      stopLocked(p)
      raise

proc workerCount*(p: ThreadPool): int {.gcsafe.} =
  ## Nombre de workers démarrés (0 si pas encore initialisé / sérialisé).
  {.cast(gcsafe).}:
    acquire(p.submitLock)
    try:
      if not p.initialized: ensureLocked(p)
      result = p.gN
    finally:
      release(p.submitLock)

proc parallelForChunks*(p: ThreadPool, nTasks: int, fn: JobFn) {.gcsafe.} =
  if nTasks <= 0 or fn == nil: return
  if inWorker:
    fn(0,nTasks)
    return
  if nTasks == 1 or tlBudget == 1:
    # Explicit pool submissions remain serialized with shutdown/other callers.
    acquire(p.submitLock)
    inWorker=true
    try: fn(0,nTasks)
    finally:
      inWorker=false
      release(p.submitLock)
    return
  acquire(p.submitLock)
  try:
    ensureLocked(p)
    if p.gN == 0:
      # Serial pool still marks the caller inside the job to prevent reentry.
      inWorker = true
      try: fn(0, nTasks)
      finally: inWorker = false
      return
    {.cast(gcsafe).}:
      let activeWorkers =
        if tlBudget > 0: min(min(p.gN,nTasks-1),tlBudget-1)
        else: min(p.gN,nTasks-1)
      let total = activeWorkers + 1
      let q = nTasks div total
      let r = nTasks mod total
      acquire(p.jobLock)
      inc p.generation
      for i in 0..<activeWorkers:
        let k = i + 1
        p.workerGeneration[i]=p.generation
        p.ranges[i] = (k * q + min(k, r), (k + 1) * q + min(k + 1, r))
      p.pending = activeWorkers
      p.workerFailed = false
      p.memoryFailed = false
      p.workerMsg = ""
      p.job = fn
      p.jobIsa = activeIsa()
      p.jobMemory = threadMemoryState()
      p.jobRuntime = runtimeThreadState
      if unlockBeforeWake71: release(p.jobLock)
      for i in 0..<activeWorkers: signal(p.workReady[i])
      if not unlockBeforeWake71: release(p.jobLock)
      inWorker = true
      var failed = false
      var failMsg = ""
      var memoryFailed = false
      try:
        let n = q + min(1, r)
        if n > 0: fn(0, n)
      finally:
        inWorker = false
        acquire(p.jobLock)
        while p.pending > 0: wait(p.jobDone, p.jobLock)
        failed = p.workerFailed
        failMsg = p.workerMsg
        memoryFailed = p.memoryFailed
        p.job = nil
        p.jobMemory = ThreadMemoryState()
        p.jobRuntime = RuntimeThreadState()
        p.workerMsg = ""
        release(p.jobLock)
      if failed:
        let detail = if failMsg.len > 0: failMsg else: "(no message)"
        if memoryFailed: raise newException(MemoryLimitError, detail)
        raise newException(WorkerJobError, "parallel worker raised: " & detail)
  finally:
    release(p.submitLock)

proc parallelFor*(p: ThreadPool, n: int, fn: JobFn) {.gcsafe.} =
  if n <= 0 or fn == nil: return
  if inWorker or n < 32768:
    fn(0, n)
  else:
    parallelForChunks(p, n, fn)

proc shutdown*(p: ThreadPool) {.gcsafe.} =
  if inWorker:
    raise newException(ValueError, "shutdown cannot run inside a pool job")
  acquire(p.submitLock)
  try:
    {.cast(gcsafe).}:
      if p.initialized: stopLocked(p)
  finally:
    release(p.submitLock)

proc getDefaultPool*(): ThreadPool {.gcsafe.} =
  ## Process-wide pool used by the parameter-free overloads.
  {.cast(gcsafe).}:
    acquire(defaultPoolLock)
    try:
      if not defaultPoolReady:
        defaultPoolInst = newThreadPool()
        defaultPoolReady = true
      result = defaultPoolInst
    finally:
      release(defaultPoolLock)

proc resolvePool(): ThreadPool {.gcsafe.} =
  if tlPoolOverride != nil: tlPoolOverride
  else: getDefaultPool()

proc parallelForChunks*(nTasks: int, fn: JobFn) {.gcsafe.} =
  parallelForChunks(resolvePool(), nTasks, fn)

proc parallelFor*(n: int, fn: JobFn) {.gcsafe.} =
  parallelFor(resolvePool(), n, fn)

proc insidePoolJob*(): bool {.inline.} =
  ## True for workers and for the caller while it executes a pool job.
  inWorker

proc parallelCapacity*(): int {.gcsafe.} =
  ## Configured budget without starting worker threads. Nested calls serialize.
  if inWorker: return 1
  let p = resolvePool()
  let configured = if p.targetWorkers >= 0: 1 + min(p.targetWorkers, MaxWorkers)
                   else: min(max(1,countProcessors()), MaxWorkers + 1)
  if tlBudget > 0: min(configured,tlBudget) else: configured

proc parallelForWork*(nTasks: int, estimatedWork: float64, fn: JobFn) {.gcsafe.} =
  ## Independent tasks with an estimate of scalar work, not just task count.
  ## Small jobs and nested jobs retain the serial path; no new pool is created.
  if nTasks <= 0 or fn == nil: return
  if inWorker or nTasks == 1 or estimatedWork < 65536.0 or parallelCapacity() <= 1:
    fn(0, nTasks)
  else:
    parallelForChunks(nTasks, fn)

proc shutdownPool*() {.gcsafe.} =
  ## Arrête le pool défaut process (recréé paresseusement au prochain usage).
  shutdown(getDefaultPool())

proc cleanupDefaultPoolAtExit() {.noconv.} =
  ## N3: arrêt best-effort du pool défaut à la sortie du processus.
  {.cast(gcsafe).}:
    if not defaultPoolReady: return
    try:
      shutdown(defaultPoolInst)
    except CatchableError:
      discard

addExitProc(cleanupDefaultPoolAtExit)
