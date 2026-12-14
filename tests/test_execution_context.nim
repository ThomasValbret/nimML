## ExecutionContext — budgets concurrents, déterminisme, limite mémoire, shutdown.
import std/[atomics, json]
import nimml

block defaultContext:
  let a = getDefaultExecutionContext()
  let b = getDefaultExecutionContext()
  doAssert a == b
  doAssert currentExecutionContext() == a
  doAssert a.threads >= 1
  echo "✔ default ExecutionContext singleton"

block twoContextsConcurrentPools:
  ## Deux budgets de threads distincts dans le même process.
  let ctxA = newExecutionContext(threads = 2, backend = backendAuto, seed = 1)
  let ctxB = newExecutionContext(threads = 4, backend = backendScalar, seed = 2)
  doAssert workerCount(ctxA.pool) == 1
  doAssert workerCount(ctxB.pool) == 3
  doAssert ctxB.isa == isaScalar
  var hitsA: Atomic[int]
  var hitsB: Atomic[int]
  hitsA.store(0)
  hitsB.store(0)
  withContext(ctxA):
    parallelForChunks(32, proc(t0, t1: int) {.gcsafe.} =
      for i in t0..<t1: discard hitsA.fetchAdd(1))
  withContext(ctxB):
    parallelForChunks(32, proc(t0, t1: int) {.gcsafe.} =
      for i in t0..<t1: discard hitsB.fetchAdd(1))
  doAssert hitsA.load() == 32
  doAssert hitsB.load() == 32
  # Contexte A et B en parallèle (threads OS + pools dédiés).
  type Arg = object
    ctx: ExecutionContext
    counter: ptr Atomic[int]
  proc run(a: Arg) {.thread.} =
    withContext(a.ctx):
      for _ in 0..<20:
        parallelForChunks(16, proc(t0, t1: int) {.gcsafe.} =
          for i in t0..<t1: discard a.counter[].fetchAdd(1))
  var ca, cb: Atomic[int]
  ca.store(0); cb.store(0)
  var ta, tb: Thread[Arg]
  createThread(ta, run, Arg(ctx: ctxA, counter: addr ca))
  createThread(tb, run, Arg(ctx: ctxB, counter: addr cb))
  joinThread(ta)
  joinThread(tb)
  doAssert ca.load() == 20 * 16
  doAssert cb.load() == 20 * 16
  shutdown(ctxA)
  shutdown(ctxB)
  echo "✔ concurrent ExecutionContexts (2 vs 4 threads)"

block deterministicSums:
  ## Même résultat sur répétitions ; indépendant du nombre de threads.
  let n = 200_000
  var data = newSeq[Scalar](n)
  for i in 0..<n: data[i] = Scalar((i mod 97) - 48) * 0.001'f32
  proc sumWith(threads: int): Scalar =
    let ctx = newExecutionContext(threads = threads, deterministic = true, seed = 42)
    var outv: Scalar
    withContext(ctx):
      let t = zeros([n])
      for i in 0..<n: t.basePtr[i] = data[i]
      outv = sum(t)
    shutdown(ctx)
    outv
  let s1 = sumWith(1)
  let s2 = sumWith(2)
  let s8 = sumWith(8)
  doAssert abs(s1 - s2) < 1e-5
  doAssert abs(s1 - s8) < 1e-5
  # Répétition
  doAssert abs(sumWith(4) - s1) < 1e-5
  echo "✔ deterministic sums across thread budgets"

block memoryLimit:
  let ctx = newExecutionContext(threads = 1, memoryLimit = 4096)
  withContext(ctx):
    var raised = false
    try:
      # Plusieurs buffers pour dépasser 4 KiB (overhead alignement inclus).
      var bufs: seq[Buffer]
      for _ in 0..<64:
        bufs.add(newBuffer(256))
      discard bufs
    except MemoryLimitError:
      raised = true
    doAssert raised, "expected MemoryLimitError"
  shutdown(ctx)
  echo "✔ memoryLimit raises MemoryLimitError"

block noThreadLeakOnShutdown:
  for _ in 0..<5:
    let ctx = newExecutionContext(threads = 3)
    withContext(ctx):
      parallelForChunks(8, proc(t0, t1: int) {.gcsafe.} =
        for i in t0..<t1: discard)
    shutdown(ctx)
    # Second shutdown idempotent.
    shutdown(ctx)
  echo "✔ shutdown joins workers (no leak)"

block rngStreamsCached:
  let ctx = newExecutionContext(seed = 99, deterministic = true)
  let r0 = rngStream(ctx, 0)
  let r1 = rngStream(ctx, 1)
  doAssert r0.nextU32() != r1.nextU32() or r0.nextU32() != r1.nextU32()
  let a = rngStream(ctx, 7)
  let b = rngStream(ctx, 7)
  doAssert a == b, "rngStream must return the cached instance"
  discard a.nextU32()
  # Même instance : l'état avancé est visible via b.
  let mid = b.st.state
  discard a.nextU32()
  doAssert b.st.state != mid
  shutdown(ctx)
  echo "✔ cached independent RNG streams"

block rngStateRoundtrip:
  ## Reprise bit à bit : save → avance → load → même suite.
  let ctx = newExecutionContext(seed = 12345, deterministic = true)
  discard ctx.rng.nextU32()
  discard ctx.rng.normal()
  let s0 = rngStream(ctx, 3)
  discard s0.nextU32()
  discard s0.normal()
  let snap = saveRngState(ctx)
  doAssert snap["format"].getStr() == RngStateFormat
  doAssert snap.hasKey("default") and snap.hasKey("streams")
  doAssert snap["streams"].hasKey("3")
  let expectDefault = ctx.rng.nextU32()
  let expectStream = s0.nextU32()
  # Noise after snapshot.
  discard ctx.rng.nextU32()
  discard rngStream(ctx, 3).nextU32()
  discard rngStream(ctx, 99).nextU32()
  loadRngState(ctx, snap)
  doAssert ctx.rng.nextU32() == expectDefault
  doAssert rngStream(ctx, 3).nextU32() == expectStream
  doAssert not (saveRngState(ctx)["streams"].hasKey("99"))
  # Stream manquant après load : re-dérivé de seed (fresh).
  let fresh = rngStream(ctx, 99)
  let refFresh = newRng(ctx.seed xor (99'u64 * 0x9E3779B97F4A7C15'u64))
  doAssert fresh.nextU32() == refFresh.nextU32()
  shutdown(ctx)
  echo "✔ saveRngState/loadRngState bit-exact"

echo "execution context OK"
