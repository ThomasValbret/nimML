## Pool statique avec barrière générationnelle (Cond+Lock).
## Correctifs déc. 2026 : tranches i+1, finally maître, inWorker anti-récursion.
import std/[locks, cpuinfo]

const MaxWorkers* = 63
type JobFn* = proc(t0, t1: int) {.gcsafe, closure.}

var
  barrierLock: Lock
  barrierCond: Cond
  barrierGen, barrierCnt, barrierTarget: int
  gInit: bool
  gN: int
  gTerminate: bool
  gFn: JobFn
  gRanges: array[MaxWorkers, tuple[a, b: int]]
  gThreads: array[MaxWorkers, Thread[int]]

var inWorker {.threadvar.}: bool

proc barrierWait() {.inline, gcsafe.} =
  {.cast(gcsafe).}:
    acquire(barrierLock)
    inc barrierCnt
    if barrierCnt == barrierTarget:
      barrierCnt = 0; inc barrierGen; broadcast(barrierCond)
    else:
      let g = barrierGen
      while barrierGen == g: wait(barrierCond, barrierLock)
    release(barrierLock)

proc workerMain(id: int) {.thread.} =
  inWorker = true
  while true:
    barrierWait()                       # (A)
    var stop = false
    var fn: JobFn = nil
    var a, b: int
    {.cast(gcsafe).}:
      stop = gTerminate
      fn = gFn
      (a, b) = gRanges[id]
    if stop: break
    if fn != nil and a < b: fn(a, b)
    barrierWait()                       # (B)

proc ensurePool() {.gcsafe.} =
  {.cast(gcsafe).}:
    if gInit: return
    initLock(barrierLock); initCond(barrierCond)
    let n = max(1, countProcessors())
    gN = min(n - 1, MaxWorkers)
    barrierTarget = gN + 1
    for i in 0..<gN: createThread(gThreads[i], workerMain, i)
    gInit = true

proc parallelForChunks*(nTasks: int, fn: JobFn) {.gcsafe.} =
  ## Découpe [0, nTasks) en (gN+1) tranches. Pas de seuil.
  if nTasks <= 0 or fn == nil: return
  if inWorker:
    fn(0, nTasks)
    return
  ensurePool()
  var workers = 0
  {.cast(gcsafe).}:
    workers = gN
  if workers <= 0:
    fn(0, nTasks)
    return
  let total = workers + 1
  let chunk = (nTasks + total - 1) div total
  {.cast(gcsafe).}:
    for i in 0..<workers:
      let a = min((i + 1) * chunk, nTasks)
      let b = min(a + chunk, nTasks)
      gRanges[i] = (a, b)
    gFn = fn
  barrierWait()                          # (A) libère les workers
  inWorker = true
  try:
    let b0 = min(chunk, nTasks)
    if b0 > 0: fn(0, b0)
  finally:
    inWorker = false
    barrierWait()                        # (B) même si le maître lève
    {.cast(gcsafe).}:
      gFn = nil

proc parallelFor*(n: int, fn: JobFn) {.gcsafe.} =
  ## Parcourt [0, n) ; seuil pour amortir le coût des barrières.
  const SerialThreshold = 32768
  if n <= 0 or fn == nil: return
  if inWorker:
    fn(0, n)
    return
  if n < SerialThreshold:
    fn(0, n)
    return
  parallelForChunks(n, fn)

proc shutdownPool*() {.gcsafe.} =
  var active = false
  var nJoin = 0
  {.cast(gcsafe).}:
    active = gInit
    nJoin = gN
  if not active: return
  {.cast(gcsafe).}:
    gTerminate = true
    gFn = nil
  barrierWait()                          # (A) : les workers voient gTerminate
  {.cast(gcsafe).}:
    for i in 0..<nJoin: joinThread(gThreads[i])
    deinitCond(barrierCond); deinitLock(barrierLock)
    gInit = false
    gTerminate = false
