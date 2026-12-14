## freezeForInference : mémoire ~4×, parité, refus train, Dense compact.
import std/[math, strutils, tables]
import nimml

proc tinyLm(): LanguageModelLayer =
  let cfg = transformerConfig(8, 2, 16, true)
  result = languageModel(32, 16, 1, cfg)
  result.training = false
  for p in result.params:
    if p != nil: p.randomUniformInPlace(-0.2, 0.2)

proc tokenIds(n: int): Tensor =
  result = empty([1, n])
  for i in 0..<n: result.basePtr[i] = Scalar((i * 3 + 1) mod 31 + 1)

block freeze_memory_and_parity:
  let m = tinyLm()
  let x = tokenIds(4)
  let yFloat = forward(m, x)
  let floatW = languageModelFloatLinearStorageBytes(m)
  let floatG = languageModelFloatLinearGradStorageBytes(m)
  doAssert floatW > 0 and floatG > 0

  quantizeReversible(m, 8)
  let yQuant = forward(m, x)
  var maxErr = 0.0
  for i in 0..<yFloat.numel:
    maxErr = max(maxErr, abs(float64(yFloat.basePtr[i] - yQuant.basePtr[i])))
  doAssert maxErr < 2.0

  let opt = adam(1e-3)
  warmState(opt, m.params)
  doAssert len(opt.stateM) > 0 and len(opt.stateV) > 0

  freezeForInference(m, 8, opt)
  doAssert languageModelIsCompact(m)
  doAssert languageModelFloatLinearStorageBytes(m) == 0
  doAssert languageModelFloatLinearGradStorageBytes(m) == 0
  doAssert len(opt.stateM) == 0 and len(opt.stateV) == 0
  let quantB = languageModelQuantStorageBytes(m)
  doAssert quantB > 0
  ## Tiny (d=8) : scales/biais pèsent ; gain F32→INT8 toujours strict.
  doAssert quantB < floatW
  echo "  tiny freeze quant=", quantB, " floatW=", floatW

  let yFreeze = forward(m, x)
  ## Même codes/scales que l'overlay → sortie identique.
  for i in 0..<yQuant.numel:
    doAssert abs(float64(yQuant.basePtr[i] - yFreeze.basePtr[i])) < 1e-6

  var rejected = false
  try:
    dequantizeRestore(m)
  except ValueError:
    rejected = true
  doAssert rejected

  rejected = false
  try:
    m.training = true
    discard forward(m, x)
  except ValueError:
    rejected = true
  doAssert rejected
  m.training = false

  rejected = false
  try:
    discard backward(m, ones(yFreeze.shape))
  except ValueError:
    rejected = true
  doAssert rejected

  ## Alias
  let m2 = tinyLm()
  toCompactInference(m2, 8)
  doAssert languageModelIsCompact(m2)
  echo "✔ freezeForInference: F32/grads/opt=0, parity, train rejected"

block freeze_ratio_large_projections:
  ## ~4× sur poids INT8 quand inF est grand (scales négligeables).
  ## ratio = (in+8)/(4*in+4) → in=256 ⇒ ≈0.258.
  let cfg = transformerConfig(64, 4, 256, true)
  let m = languageModel(128, 32, 2, cfg)
  m.training = false
  for p in m.params:
    if p != nil: p.randomUniformInPlace(-0.1, 0.1)
  let floatW = languageModelFloatLinearStorageBytes(m)
  freezeForInference(m, 8)
  let ratio = compactInferenceWeightRatio(m, floatW)
  doAssert languageModelFloatLinearStorageBytes(m) == 0
  doAssert languageModelFloatLinearGradStorageBytes(m) == 0
  doAssert ratio <= 0.30
  echo "  large freeze ratio=", formatFloat(ratio, ffDecimal, 3),
       " floatW=", floatW, " quant=", languageModelQuantStorageBytes(m)
  echo "✔ compactInferenceWeightRatio ≲ 0.30 on large projections"

block dense_compact_replace:
  let m = sequential(dense(32, 16), dense(16, 8))
  for l in m.layers:
    if l of DenseLayer:
      let d = DenseLayer(l)
      d.W.randomUniformInPlace(-0.4, 0.4)
      d.b.randomUniformInPlace(-0.05, 0.05)
  eval(m)
  var x = empty([4, 32]); x.randomUniformInPlace(-1.0, 1.0)
  let before = forward(m, x)
  freezeModelDensesForInference(m, 8)
  doAssert m.layers[0] of QuantLinearLayer
  doAssert m.layers[1] of QuantLinearLayer
  let after = forward(m, x)
  doAssert before.shape == after.shape
  var maxErr2 = 0.0
  for i in 0..<before.numel:
    maxErr2 = max(maxErr2, abs(float64(before.basePtr[i] - after.basePtr[i])))
  doAssert maxErr2 < 1.0
  var rejectedDense = false
  let q0 = QuantLinearLayer(m.layers[0])
  var gy = ones([4, q0.outF])
  try: discard backward(q0, gy)
  except ValueError: rejectedDense = true
  doAssert rejectedDense
  echo "✔ freezeModelDensesForInference replaces Dense → QuantLinear"

echo "Quant compact inference qualification: OK"
