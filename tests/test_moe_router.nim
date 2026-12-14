## M1 — MoE router: config validation, top-k, noise via ExecutionContext RNG.
import std/math
import nimml
import nimml/nn/moe

proc close(a, b: float64; atol = 1e-5; rtol = 1e-4): bool =
  abs(a - b) <= atol + rtol * max(abs(a), abs(b))

block config_defaults:
  let cfg = moeConfig(32, 64, 4, topK = 2)
  doAssert cfg.d == 32 and cfg.hidden == 64 and cfg.nExperts == 4
  doAssert cfg.topK == 2 and cfg.ffn == ffGelu
  doAssert cfg.capacityFactor == 0.0
  doAssert cfg.auxCoef == 0.0 and cfg.zLossCoef == 0.0
  doAssert cfg.routerNoise == 0.0
  doAssert not cfg.sharedExpert and cfg.normalizeTopK
  echo "✔ moeConfig defaults"

block config_rejects:
  var raised = false
  try: discard moeConfig(0, 8, 2)
  except ValueError: raised = true
  doAssert raised
  raised = false
  try: discard moeConfig(8, 8, 2, topK = 3)
  except ValueError: raised = true
  doAssert raised
  raised = false
  try:
    var cfg = moeConfig(8, 8, 2)
    cfg.routerNoise = -1.0
    validateMoeConfig(cfg)
  except ValueError: raised = true
  doAssert raised
  echo "✔ moeConfig validation"

block topk_one_hot_row:
  ## Row 0 prefers expert 2; top-k=1 → index 2, weight 1 after normalize.
  var logits = zeros([1, 4])
  logits.basePtr[0] = 0.1'f32
  logits.basePtr[1] = -0.5'f32
  logits.basePtr[2] = 2.0'f32
  logits.basePtr[3] = 0.0'f32
  let r = routeFromLogits(logits, topK = 1, normalizeTopK = true)
  doAssert r.topIdx.len == 1 and r.topIdx[0] == 2
  doAssert close(float64(r.topW.basePtr[0]), 1.0)
  doAssert r.probs.shape == @[1, 4]
  var s = 0.0
  for e in 0..<4: s += float64(r.probs.basePtr[e])
  doAssert close(s, 1.0)
  echo "✔ top-k=1 selects argmax"

block topk_two_renorm:
  var logits = zeros([1, 3])
  logits.basePtr[0] = 1.0'f32
  logits.basePtr[1] = 0.5'f32
  logits.basePtr[2] = -1.0'f32
  let r = routeFromLogits(logits, topK = 2, normalizeTopK = true)
  doAssert r.topIdx[0] == 0 and r.topIdx[1] == 1
  let w0 = float64(r.topW.basePtr[0])
  let w1 = float64(r.topW.basePtr[1])
  doAssert close(w0 + w1, 1.0)
  doAssert w0 > w1
  let raw = routeFromLogits(logits, topK = 2, normalizeTopK = false)
  let p0 = float64(raw.probs.basePtr[0])
  let p1 = float64(raw.probs.basePtr[1])
  doAssert close(float64(raw.topW.basePtr[0]), p0)
  doAssert close(float64(raw.topW.basePtr[1]), p1)
  echo "✔ top-k=2 renorm vs raw probs"

block tie_break_lower_index:
  var probs = zeros([1, 3])
  # Bypass softmax: feed equal probs into selectTopK.
  probs.basePtr[0] = 0.4'f32
  probs.basePtr[1] = 0.4'f32
  probs.basePtr[2] = 0.2'f32
  let pair = selectTopK(probs, topK = 2, normalize = false)
  doAssert pair.idx[0] == 0 and pair.idx[1] == 1
  echo "✔ tie-break prefers lower expert index"

block mean_expert_probs:
  var probs = zeros([2, 2])
  probs.basePtr[0] = 1.0'f32; probs.basePtr[1] = 0.0'f32
  probs.basePtr[2] = 0.0'f32; probs.basePtr[3] = 1.0'f32
  let p = meanExpertProbs(probs)
  doAssert close(p[0], 0.5) and close(p[1], 0.5)
  echo "✔ meanExpertProbs"

block noise_reproducible:
  let ctx = newExecutionContext(threads = 1, deterministic = true, seed = 99)
  var logits = zeros([4, 3])
  for i in 0..<logits.numel:
    logits.basePtr[i] = Scalar((i mod 5) - 2) * 0.1'f32
  var cfg = moeConfig(8, 8, 3, topK = 1)
  cfg.routerNoise = 0.5
  var a, b: MoeRouterResult
  withContext(ctx):
    a = routeTokens(logits, cfg, training = true)
  # Restore stream by loading a fresh identical context seed path:
  let ctx2 = newExecutionContext(threads = 1, deterministic = true, seed = 99)
  withContext(ctx2):
    b = routeTokens(logits, cfg, training = true)
  doAssert a.topIdx == b.topIdx
  for i in 0..<a.logits.numel:
    doAssert a.logits.basePtr[i] == b.logits.basePtr[i]
  # Without noise, logits unchanged vs input copy.
  cfg.routerNoise = 0.0
  let quiet = routeTokens(logits, cfg, training = true)
  for i in 0..<logits.numel:
    doAssert quiet.logits.basePtr[i] == logits.basePtr[i]
  shutdown(ctx)
  shutdown(ctx2)
  echo "✔ router noise reproducible via ExecutionContext seed"

block noise_changes_logits:
  let ctx = newExecutionContext(threads = 1, deterministic = true, seed = 7)
  var logits = zeros([2, 4])
  for i in 0..<logits.numel: logits.basePtr[i] = 0.25'f32
  withContext(ctx):
    let r = routeTokens(logits, topK = 2, noiseSigma = 1.0, training = true)
    var same = true
    for i in 0..<logits.numel:
      if r.logits.basePtr[i] != logits.basePtr[i]: same = false
    doAssert not same
    doAssert r.topIdx.len == 4
  shutdown(ctx)
  echo "✔ train noise mutates logits copy"

block eval_ignores_noise:
  let ctx = newExecutionContext(threads = 1, deterministic = true, seed = 3)
  var logits = zeros([2, 3])
  for i in 0..<logits.numel: logits.basePtr[i] = Scalar(i) * 0.1'f32
  withContext(ctx):
    let r = routeTokens(logits, topK = 1, noiseSigma = 5.0, training = false)
    for i in 0..<logits.numel:
      doAssert r.logits.basePtr[i] == logits.basePtr[i]
  shutdown(ctx)
  echo "✔ eval ignores routerNoise"

echo "OK test_moe_router"
