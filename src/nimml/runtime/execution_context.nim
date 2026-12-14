## ExecutionContext — budget d'exécution process (pool, ISA, RNG, mémoire).
## Distinct de `LayerCtx` (état par forward sur une couche).
##
## API simple : le contexte défaut global (init thread-safe) alimente
## `parallelFor*` / ops via override TLS quand `withContext` est actif.
## API granulaire : `newExecutionContext` + `withContext`.
##
## `deterministic = true` : RNG seedé, réductions sérialisées (indépendantes
## du nombre de threads ; possible perte de perf sur grands tenseurs).
import std/[atomics, locks, cpuinfo, times]
import ../core/alloc
import ../backend/dispatch
import ../data/rng
import ../parallel/pool

export alloc.MemoryLimitError

type
  BackendKind* = enum
    backendAuto
    backendScalar
    backendAvx2
    backendAvx512
    backendNeon

  ## Arène temporaire réutilisable — propriété du ctx (pas un LayerCtx).
  ContextArena* = ref object
    work*: seq[Buffer]

  ExecutionContext* = ref object
    threads*: int
    backend*: BackendKind
    deterministic*: bool
    memoryLimit*: int ## 0 = illimité
    seed*: uint64
    pool*: ThreadPool
    isa*: CpuIsa
    rng*: Rng
    arena*: ContextArena
    memUsed: Atomic[int]
    shut: bool

var
  defaultCtxLock: Lock
  defaultCtxInst: ExecutionContext
  defaultCtxReady: bool
  tlCtx {.threadvar.}: ExecutionContext
  tlDeterministic {.threadvar.}: bool

initLock(defaultCtxLock)

proc resolveBackend*(backend: BackendKind): CpuIsa =
  case backend
  of backendAuto:
    detectCpuIsa()
  of backendScalar:
    isaScalar
  of backendAvx2:
    resolveForcedIsa(isaAvx2Fma)
  of backendAvx512:
    resolveForcedIsa(isaAvx512Fma)
  of backendNeon:
    resolveForcedIsa(isaNeon)

proc newExecutionContext*(threads = 0, backend = backendAuto,
                          deterministic = false, memoryLimit = 0,
                          seed = 0'u64): ExecutionContext =
  ## `threads` : degré de parallélisme total (1 = séquentiel, N = 1 appelant + N-1 workers).
  ## 0 → `countProcessors()`.
  let nThreads =
    if threads <= 0: max(1, countProcessors())
    else: max(1, threads)
  let workers = max(0, nThreads - 1)
  let isa = resolveBackend(backend)
  let s =
    if seed != 0: seed
    elif deterministic: 0xC0FFEE'u64
    else:
      let t = getTime()
      uint64(t.toUnix) * 1_000_000_000'u64 + uint64(t.nanosecond)
  result = ExecutionContext(
    threads: nThreads,
    backend: backend,
    deterministic: deterministic,
    memoryLimit: max(0, memoryLimit),
    seed: s,
    pool: newThreadPool(workers),
    isa: isa,
    rng: newRng(s),
    arena: ContextArena(work: @[]),
    shut: false)
  result.memUsed.store(0)

proc memoryUsed*(ctx: ExecutionContext): int =
  ctx.memUsed.load()

proc installThreadLocals(ctx: ExecutionContext) {.inline.} =
  tlCtx = ctx
  tlDeterministic = ctx.deterministic
  setThreadPoolOverride(ctx.pool)
  setThreadIsaOverride(ctx.isa)
  if ctx.memoryLimit > 0:
    setThreadMemoryAccount(addr ctx.memUsed, ctx.memoryLimit)
  else:
    clearThreadMemoryAccount()

proc clearThreadLocals() {.inline.} =
  tlCtx = nil
  tlDeterministic = false
  clearThreadPoolOverride()
  clearThreadIsaOverride()
  clearThreadMemoryAccount()

proc getDefaultExecutionContext*(): ExecutionContext {.gcsafe.} =
  ## Singleton process, init thread-safe (DCL + lock).
  {.cast(gcsafe).}:
    if defaultCtxReady: return defaultCtxInst
    acquire(defaultCtxLock)
    try:
      if not defaultCtxReady:
        defaultCtxInst = newExecutionContext(
          threads = 0, backend = backendAuto, deterministic = false)
        defaultCtxReady = true
      result = defaultCtxInst
    finally:
      release(defaultCtxLock)

proc currentExecutionContext*(): ExecutionContext {.inline.} =
  ## Contexte TLS (`withContext`) ou défaut process.
  if tlCtx != nil: tlCtx
  else: getDefaultExecutionContext()

proc isDeterministicExecution*(): bool {.inline.} =
  ## Consulté par les réductions (chemin chaud : un bool TLS).
  tlDeterministic

proc enterContext*(ctx: ExecutionContext): ExecutionContext =
  ## Empile `ctx` ; retourne le précédent (nil = défaut process).
  result = tlCtx
  installThreadLocals(ctx)

proc leaveContext*(prev: ExecutionContext) =
  if prev != nil: installThreadLocals(prev)
  else: clearThreadLocals()

template withContext*(ctx: ExecutionContext, body: untyped): untyped =
  ## Installe `ctx` pour le thread courant le temps de `body` (restauration ensuite).
  let prevCtx = enterContext(ctx)
  try:
    body
  finally:
    leaveContext(prevCtx)

proc shutdown*(ctx: ExecutionContext) {.gcsafe.} =
  ## Arrête le pool du contexte ; pas de fuite de threads.
  if ctx.shut: return
  shutdown(ctx.pool)
  ctx.shut = true
  ctx.arena = nil

proc rngStream*(ctx: ExecutionContext, streamId: uint64): Rng =
  ## Flux RNG indépendant dérivé de la graine du contexte.
  newRng(ctx.seed xor (streamId * 0x9E3779B97F4A7C15'u64))
