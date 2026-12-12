## Persistent pool. submitLock serializes submission, initialization and shutdown.
## jobLock protects publication, generation, completion and failures.
import std/[locks, cpuinfo]

const MaxWorkers* = 63
type
  JobFn* = proc(t0, t1: int) {.gcsafe, closure.}
  WorkerJobError* = object of CatchableError

var
  submitLock, jobLock: Lock
  workReady, jobDone: Cond
  generation: uint64
  pending, gN: int
  initialized, stopping, workerFailed: bool
  job: JobFn
  ranges: array[MaxWorkers, tuple[a,b:int]]
  workers: array[MaxWorkers, Thread[int]]
var inWorker {.threadvar.}: bool

initLock(submitLock)
initLock(jobLock)
initCond(workReady)
initCond(jobDone)

proc workerMain(id: int) {.thread.} =
  inWorker = true
  var seen = 0'u64
  {.cast(gcsafe).}:
    while true:
      acquire(jobLock)
      while not stopping and seen == generation:
        wait(workReady, jobLock)
      if stopping:
        release(jobLock)
        break
      seen = generation
      let fn = job
      let (a,b) = ranges[id]
      release(jobLock)
      var failed = false
      try:
        if fn != nil and a < b: fn(a,b)
      except Exception:
        # Do not transfer exception objects across threads.
        failed = true
      finally:
        acquire(jobLock)
        if failed: workerFailed = true
        dec pending
        if pending == 0: signal(jobDone)
        release(jobLock)

proc stopLocked() {.gcsafe.} =
  ## Caller owns submitLock; no job is outstanding.
  {.cast(gcsafe).}:
    acquire(jobLock)
    stopping = true
    broadcast(workReady)
    release(jobLock)
    for i in 0..<gN: joinThread(workers[i])
    acquire(jobLock)
    gN = 0
    generation = 0
    pending = 0
    job = nil
    initialized = false
    stopping = false
    workerFailed = false
    release(jobLock)

proc ensureLocked() {.gcsafe.} =
  {.cast(gcsafe).}:
    if initialized: return
    let n = min(max(0,countProcessors()-1),MaxWorkers)
    try:
      for i in 0..<n:
        createThread(workers[i],workerMain,i)
        inc gN
      initialized = true
    except Exception:
      stopLocked()
      raise

proc parallelForChunks*(nTasks: int, fn: JobFn) {.gcsafe.} =
  if nTasks <= 0 or fn == nil: return
  if inWorker:
    fn(0,nTasks)
    return
  acquire(submitLock)
  try:
    ensureLocked()
    {.cast(gcsafe).}:
      let total = gN+1
      # quotient/remainder partition avoids arithmetic overflow and empty gaps.
      let q = nTasks div total
      let r = nTasks mod total
      acquire(jobLock)
      for i in 0..<gN:
        let k = i+1
        ranges[i] = (k*q+min(k,r),(k+1)*q+min(k+1,r))
      pending = gN
      workerFailed = false
      job = fn
      inc generation
      broadcast(workReady)
      release(jobLock)
      inWorker = true
      var failed = false
      try:
        let n = q+min(1,r)
        if n > 0: fn(0,n)
      finally:
        inWorker = false
        acquire(jobLock)
        while pending > 0: wait(jobDone,jobLock)
        failed = workerFailed
        job = nil
        release(jobLock)
      if failed:
        raise newException(WorkerJobError,"parallel worker raised an exception")
  finally:
    release(submitLock)

proc parallelFor*(n: int, fn: JobFn) {.gcsafe.} =
  if n <= 0 or fn == nil: return
  if inWorker or n < 32768:
    fn(0,n)
  else:
    parallelForChunks(n,fn)

proc shutdownPool*() {.gcsafe.} =
  if inWorker:
    raise newException(ValueError,"shutdownPool cannot run inside a pool job")
  acquire(submitLock)
  try:
    {.cast(gcsafe).}:
      if initialized: stopLocked()
  finally:
    release(submitLock)
