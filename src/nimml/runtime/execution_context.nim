## ExecutionContext — budget d'exécution process (pool, ISA, RNG, mémoire).
## Distinct de `LayerCtx` (état par forward sur une couche).
##
## API simple : le contexte défaut global (init thread-safe) alimente
## `parallelFor*` / ops via override TLS quand `withContext` est actif.
## API granulaire : `newExecutionContext` + `withContext`.
##
## `deterministic = true` : RNG seedé, réductions sérialisées (indépendantes
## du nombre de threads ; possible perte de perf sur grands tenseurs).
## RNG : `ctx.rng` + flux `rngStream` mis en cache ; `saveRngState`/`loadRngState`
## (format `nimml-rng-v1`, accord checkpoints bc-986d36fb).
import std/[atomics, locks, cpuinfo, times, tables, json, strutils]
import ../core/alloc
import ../backend/dispatch
import ../data/rng
import ../parallel/pool
import ./thread_state

export alloc.MemoryLimitError
export rng.rngToJson, rng.rngFromJson

const RngStateFormat* = "nimml-rng-v1"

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

  ExecutionContext* = ref object of RootObj
    threads*: int
    backend*: BackendKind
    deterministic*: bool
    memoryLimit*: int ## 0 = illimité
    seed*: uint64
    pool*: ThreadPool
    isa*: CpuIsa
    rng*: Rng
    arena*: ContextArena
    ## Flux nommés persistants (reprise bit à bit / checkpoints).
    streams: Table[uint64, Rng]
    streamsLock: Lock
    memoryAccount: MemoryAccount
    shut: bool

var
  defaultCtxLock: Lock
  defaultCtxInst: ExecutionContext
  defaultCtxReady: bool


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
    streams: initTable[uint64, Rng](),
    memoryAccount: MemoryAccount(), shut: false)
  initLock(result.streamsLock)
  result.memoryAccount.used.store(0)

proc streamSeed(ctx: ExecutionContext, streamId: uint64): uint64 {.inline.} =
  ctx.seed xor (streamId * 0x9E3779B97F4A7C15'u64)

proc memoryUsed*(ctx: ExecutionContext): int =
  ctx.memoryAccount.used.load()

proc memoryPeakUsed*(ctx: ExecutionContext): int =
  ## Lifetime peak allocator-accounted bytes (positive memoryLimit only).
  ## Includes alignment overhead and scratch; not process RSS.
  ctx.memoryAccount.peak.load()

proc installThreadLocals(ctx: ExecutionContext) {.inline.} =
  runtimeThreadState.context = RootRef(ctx)
  runtimeThreadState.deterministic = ctx.deterministic
  setThreadPoolOverride(ctx.pool)
  setThreadIsaOverride(ctx.isa)
  if ctx.memoryLimit > 0:
    setThreadMemoryAccount(ctx.memoryAccount, ctx.memoryLimit)
  else:
    clearThreadMemoryAccount()

proc clearThreadLocals() {.inline.} =
  runtimeThreadState.context = nil
  runtimeThreadState.deterministic = false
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
  if runtimeThreadState.context != nil:
    ExecutionContext(runtimeThreadState.context)
  else: getDefaultExecutionContext()

proc isDeterministicExecution*(): bool {.inline.} =
  ## Consulté par les réductions (chemin chaud : un bool TLS).
  runtimeThreadState.deterministic

proc enterContext*(ctx: ExecutionContext): ExecutionContext =
  ## Empile `ctx` ; retourne le précédent (nil = défaut process).
  result = if runtimeThreadState.context != nil:
    ExecutionContext(runtimeThreadState.context) else: nil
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
  acquire(ctx.streamsLock)
  try:
    ctx.streams.clear()
  finally:
    release(ctx.streamsLock)

proc rngStream*(ctx: ExecutionContext, streamId: uint64): Rng =
  ## Flux RNG indépendant **mis en cache** sur le contexte (état mutable partagé).
  ## Même `streamId` → même instance ; sérialisable via `saveRngState`.
  acquire(ctx.streamsLock)
  try:
    if ctx.streams.hasKey(streamId):
      return ctx.streams[streamId]
    result = newRng(streamSeed(ctx, streamId))
    ctx.streams[streamId] = result
  finally:
    release(ctx.streamsLock)

proc rngForTask*(ctx: ExecutionContext; streamId, taskId: uint64;
                 epoch=0'u64): Rng =
  ## Independent deterministic stream for a logical task, not a worker ID.
  ## Fresh instance; checkpoints keep persistent rngStream state separately.
  proc mix(x:uint64):uint64 =
    var z=x+0x9E3779B97F4A7C15'u64
    z=(z xor (z shr 30))*0xBF58476D1CE4E5B9'u64
    z=(z xor (z shr 27))*0x94D049BB133111EB'u64
    z xor (z shr 31)
  newRng(mix(ctx.seed xor mix(streamId) xor mix(taskId+0xD1B54A32D192ED03'u64) xor
    mix(epoch+0x94D049BB133111EB'u64)))

proc saveRngState*(ctx: ExecutionContext): JsonNode =
  ## Snapshot JSON `nimml-rng-v1` : `default` (`ctx.rng`) + `streams` cachés.
  ## Consommé par checkpoints (`components/rngs.json`, id `rng.ctx`).
  var streamsObj = newJObject()
  acquire(ctx.streamsLock)
  try:
    for id, r in ctx.streams.pairs:
      streamsObj[$id] = rngToJson(r)
  finally:
    release(ctx.streamsLock)
  result = %*{
    "format": RngStateFormat,
    "seed": $ctx.seed,
    "default": rngToJson(ctx.rng),
    "streams": streamsObj
  }

proc loadRngState*(ctx: ExecutionContext, node: JsonNode) =
  ## Restaure `ctx.rng` + table de flux ; entrées absentes de `streams` sont purgées.
  if node.isNil or node.kind != JObject:
    raise newException(ValueError, "loadRngState: objet JSON requis")
  if not node.hasKey("format") or node["format"].getStr() != RngStateFormat:
    raise newException(ValueError, "loadRngState: format attendu " & RngStateFormat)
  if not node.hasKey("default"):
    raise newException(ValueError, "loadRngState: champ default requis")
  if ctx == nil or ctx.rng == nil:
    raise newException(ValueError, "loadRngState: contexte invalide")
  var restoredSeed = ctx.seed
  if node.hasKey("seed"):
    if node["seed"].kind != JString:
      raise newException(ValueError, "loadRngState: seed invalide")
    restoredSeed = uint64(parseBiggestUInt(node["seed"].getStr()))
  let restoredDefault = newRng(0)
  rngFromJson(restoredDefault, node["default"])
  var rebuilt = initTable[uint64, Rng]()
  if node.hasKey("streams"):
    let snode = node["streams"]
    if snode.kind != JObject:
      raise newException(ValueError, "loadRngState: streams doit être un objet")
    for key, val in snode.pairs:
      let id = uint64(parseBiggestUInt(key))
      if rebuilt.hasKey(id):
        raise newException(ValueError, "loadRngState: identifiant de flux dupliqué")
      let r = newRng(0)
      rngFromJson(r, val)
      rebuilt[id] = r
  acquire(ctx.streamsLock)
  try:
    ctx.seed = restoredSeed
    ctx.rng.st = restoredDefault.st
    ctx.rng.spareGauss = restoredDefault.spareGauss
    ctx.rng.hasSpareGauss = restoredDefault.hasSpareGauss
    ctx.streams = rebuilt
  finally:
    release(ctx.streamsLock)
