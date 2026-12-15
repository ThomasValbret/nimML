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

const
  MaxWorkers* = 63
  MaxWorkerMsg* = 512

type
  JobFn* = proc(t0, t1: int) {.gcsafe, closure.}
  WorkerJobError* = object of CatchableError
  ThreadPool* = ref object
    submitLock, jobLock: Lock
    workReady, jobDone: Cond
    generation: uint64
    pending, gN: int
    ## -1 = auto (`countProcessors()-1`) ; sinon nombre exact de workers (hors thread appelant).
    targetWorkers: int
    initialized, stopping, workerFailed: bool
    workerMsg: string
    job: JobFn
    jobIsa: CpuIsa
    ranges: array[MaxWorkers, tuple[a, b: int]]
    workers: array[MaxWorkers, Thread[WorkerArg]]
  WorkerArg = object
    pool: pointer
    id: int

var inWorker {.threadvar.}: bool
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
  initCond(p.workReady)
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
      while not p.stopping and seen == p.generation:
        wait(p.workReady, p.jobLock)
      if p.stopping:
        release(p.jobLock)
        break
      seen = p.generation
      let fn = p.job
      let isa = p.jobIsa
      let (a, b) = p.ranges[arg.id]
      release(p.jobLock)
      var failed = false
      var localMsg = ""
      try:
        if fn != nil and a < b:
          setThreadIsaOverride(isa)
          try:
            fn(a, b)
          finally:
            clearThreadIsaOverride()
      except CatchableError as e:
        # Copy the message before leaving this thread; do not move the exception.
        failed = true
        localMsg = e.msg
      finally:
        acquire(p.jobLock)
        if failed:
          p.workerFailed = true
          captureMsg(p.workerMsg, localMsg)
        dec p.pending
        if p.pending == 0: signal(p.jobDone)
        release(p.jobLock)

proc stopLocked(p: ThreadPool) {.gcsafe.} =
  ## Caller owns submitLock; no job is outstanding.
  {.cast(gcsafe).}:
    acquire(p.jobLock)
    p.stopping = true
    broadcast(p.workReady)
    release(p.jobLock)
    for i in 0..<p.gN: joinThread(p.workers[i])
    acquire(p.jobLock)
    p.gN = 0
    p.generation = 0
    p.pending = 0
    p.job = nil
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
    fn(0, nTasks)
    return
  acquire(p.submitLock)
  try:
    ensureLocked(p)
    {.cast(gcsafe).}:
      let total = p.gN + 1
      let q = nTasks div total
      let r = nTasks mod total
      acquire(p.jobLock)
      for i in 0..<p.gN:
        let k = i + 1
        p.ranges[i] = (k * q + min(k, r), (k + 1) * q + min(k + 1, r))
      p.pending = p.gN
      p.workerFailed = false
      p.workerMsg = ""
      p.job = fn
      p.jobIsa = activeIsa()
      inc p.generation
      broadcast(p.workReady)
      release(p.jobLock)
      inWorker = true
      var failed = false
      var failMsg = ""
      try:
        let n = q + min(1, r)
        if n > 0: fn(0, n)
      finally:
        inWorker = false
        acquire(p.jobLock)
        while p.pending > 0: wait(p.jobDone, p.jobLock)
        failed = p.workerFailed
        failMsg = p.workerMsg
        p.job = nil
        p.workerMsg = ""
        release(p.jobLock)
      if failed:
        let detail = if failMsg.len > 0: failMsg else: "(no message)"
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

proc parallelForWork*(nTasks: int, estimatedWork: float64, fn: JobFn) {.gcsafe.} =
  ## Independent tasks with an estimate of scalar work, not just task count.
  ## Small jobs and nested jobs retain the serial path; no new pool is created.
  if nTasks <= 0 or fn == nil: return
  if inWorker or nTasks == 1 or estimatedWork < 65536.0:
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
