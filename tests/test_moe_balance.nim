## M3 — MoE load balance, capacity dropping, reproducible routing.
import std/math
import nimml
import nimml/nn/moe

setGlobalSeed(11)

proc close(a, b: float64; atol = 1e-5; rtol = 1e-4): bool =
  abs(a - b) <= atol + rtol * max(abs(a), abs(b))

proc values(shape: openArray[int]; scale = 0.2): Tensor =
  result = empty(shape)
  for i in 0..<result.numel:
    result.basePtr[i] = Scalar(scale * sin(float64(i + 1) * 1.17))

proc entropy(f: openArray[float64]): float64 =
  for p in f:
    if p > 0: result -= p * ln(p)

block capacity_formula:
  doAssert expertCapacity(100, 2, 4, 0.0) == 200
  doAssert expertCapacity(100, 2, 4, 1.0) == 50
  doAssert expertCapacity(100, 2, 4, 1.25) == 63  # ceil(62.5)
  doAssert expertCapacity(8, 1, 4, 0.1) == 1
  echo "✔ expertCapacity"

block capacity_drops_biased_router:
  ## All mass on expert 0 → capacity binds → drops > 0.
  var cfg = moeConfig(4, 6, 4, topK = 1)
  cfg.capacityFactor = 0.25  # cap = ceil(0.25*N*1/4); N=16 → ceil(1)=1
  let moe = moeFfn(cfg)
  moe.router.params[0].fill(0.0)
  moe.router.params[1].fill(-30.0)
  moe.router.params[1].basePtr[0] = 30.0'f32
  let x = values([4, 4, 4])  # N = 16
  let pair = forwardCtx(moe, x)
  let ctx = MoeCtx(pair.ctx)
  doAssert ctx.disp.capacity == 1
  doAssert ctx.disp.expertCount[0] == 1
  doAssert ctx.disp.nDropped == 15
  var dropCount = 0
  for d in ctx.disp.dropped:
    if d: inc dropCount
  doAssert dropCount == 15
  # Dropped tokens keep y≈0 from routed path (shared off); first accepted may be nonzero.
  discard backwardCtx(moe, pair.ctx, ones(pair.y.shape))
  echo "✔ capacity dropping under collapsed routing"

block unlimited_no_drops:
  var cfg = moeConfig(4, 5, 3, topK = 2)
  cfg.capacityFactor = 0.0
  let moe = moeFfn(cfg)
  let pair = forwardCtx(moe, values([2, 3, 4]))
  let ctx = MoeCtx(pair.ctx)
  doAssert ctx.disp.nDropped == 0
  echo "✔ capacityFactor<=0 never drops"

block assignment_fractions_sum:
  var cfg = moeConfig(4, 5, 4, topK = 2)
  let moe = moeFfn(cfg)
  let pair = forwardCtx(moe, values([3, 4, 4]))
  let ctx = MoeCtx(pair.ctx)
  let f = assignmentFractions(ctx.disp)
  var s = 0.0
  for v in f: s += v
  # Accepted slots / (N*k); with no drops, sum == 1.
  doAssert close(s, 1.0)
  echo "✔ assignmentFractions sum to 1 without drops"

block aux_positive_when_collapsed:
  var cfg = moeConfig(4, 5, 4, topK = 1)
  cfg.auxCoef = 0.05
  cfg.zLossCoef = 0.0
  let moe = moeFfn(cfg)
  moe.router.params[0].fill(0.0)
  moe.router.params[1].fill(-20.0)
  moe.router.params[1].basePtr[0] = 20.0'f32
  let pair = forwardCtx(moe, values([2, 4, 4]))
  let ctx = MoeCtx(pair.ctx)
  let f = assignmentFractions(ctx.disp)
  doAssert f[0] > 0.9
  doAssert ctx.auxLoss > 0.0
  doAssert lastAuxLoss(ctx) == ctx.auxLoss
  echo "✔ aux loss > 0 under collapsed load"

block aux_grad_changes_router:
  var cfg = moeConfig(4, 5, 3, topK = 1)
  cfg.auxCoef = 0.1
  let moe = moeFfn(cfg)
  let x = values([2, 3, 4])
  let pair = forwardCtx(moe, x)
  zeroLayerGrads(moe)
  discard backwardCtx(moe, pair.ctx, zeros(pair.y.shape))
  ## Task grad is zero; aux alone should still move router grads.
  var n = 0.0
  for i in 0..<moe.router.grads[0].numel:
    n += abs(float64(moe.router.grads[0].basePtr[i]))
  for i in 0..<moe.router.grads[1].numel:
    n += abs(float64(moe.router.grads[1].basePtr[i]))
  doAssert n > 0.0
  echo "✔ aux alone accumulates router grads"

block entropy_more_uniform_random_router:
  ## Random (near-init) router → higher assignment entropy than one-hot collapse.
  var cfg = moeConfig(8, 8, 4, topK = 1)
  let moe = moeFfn(cfg)
  let pair = forwardCtx(moe, values([4, 8, 8], 0.3))
  let f = assignmentFractions(MoeCtx(pair.ctx).disp)
  let h = entropy(f)
  doAssert h > 0.5  # not fully collapsed on tiny random batch
  echo "✔ assignment entropy (smoke)"

block noise_seed_repro_through_layer:
  var cfg = moeConfig(4, 5, 3, topK = 1)
  cfg.routerNoise = 0.75
  let moe = moeFfn(cfg)
  let x = values([2, 2, 4])
  let ctxA = newExecutionContext(threads = 1, deterministic = true, seed = 123)
  let ctxB = newExecutionContext(threads = 1, deterministic = true, seed = 123)
  var idxA, idxB: seq[int32]
  withContext(ctxA):
    moe.training = true
    idxA = MoeCtx(forwardCtx(moe, x).ctx).route.topIdx
  withContext(ctxB):
    moe.training = true
    idxB = MoeCtx(forwardCtx(moe, x).ctx).route.topIdx
  doAssert idxA == idxB
  shutdown(ctxA)
  shutdown(ctxB)
  echo "✔ noisy routing reproducible through MoeFfnLayer"

echo "OK test_moe_balance"
