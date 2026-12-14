## Quantification réversible : alias, surcoût mémoire, restore.
import std/math
import nimml

proc tinyLm(): LanguageModelLayer =
  let cfg = transformerConfig(8, 2, 16, true)
  result = languageModel(32, 16, 1, cfg)
  result.training = false
  for p in result.params:
    if p != nil: p.randomUniformInPlace(-0.2, 0.2)

block reversible_api_and_overhead:
  let m = tinyLm()
  let x = empty([1, 4])
  for i in 0..<4: x.basePtr[i] = Scalar((i + 1) mod 31 + 1)
  let before = forward(m, x)
  let floatB = languageModelFloatLinearStorageBytes(m)
  doAssert floatB > 0
  doAssert languageModelQuantStorageBytes(m) == 0
  doAssert not languageModelUsesQuant(m)

  quantizeReversible(m, 8)
  doAssert languageModelUsesQuant(m)
  let quantB = languageModelQuantStorageBytes(m)
  let totalB = languageModelProjectionStorageBytes(m)
  doAssert quantB > 0
  doAssert totalB == floatB + quantB
  let ratio = reversibleQuantMemoryOverheadRatio(m)
  ## Surcoût : F32 conservé + overlays → ratio > 1.
  doAssert ratio > 1.0
  doAssert languageModelFloatLinearGradStorageBytes(m) > 0

  let after = forward(m, x)
  doAssert before.shape == after.shape
  var maxErr = 0.0
  for i in 0..<before.numel:
    maxErr = max(maxErr, abs(float64(before.basePtr[i] - after.basePtr[i])))
  doAssert maxErr < 2.0

  ## Alias historiques restent équivalents.
  dequantizeRestore(m)
  doAssert not languageModelUsesQuant(m)
  enableLanguageModelQuant(m, 8)
  doAssert languageModelUsesQuant(m)
  disableLanguageModelQuant(m)
  let restored = forward(m, x)
  for i in 0..<before.numel:
    doAssert abs(float64(before.basePtr[i] - restored.basePtr[i])) < 1e-6
  echo "✔ quantizeReversible / dequantizeRestore + overhead ratio>1 + aliases"

block quantized_dense_parity:
  let d = dense(16, 8)
  d.W.randomUniformInPlace(-0.5, 0.5)
  d.b.randomUniformInPlace(-0.1, 0.1)
  d.training = false
  var x = empty([3, 16]); x.randomUniformInPlace(-1.0, 1.0)
  let y = forward(d, x)
  let q = quantizedDense(d, bits = 8)
  let z = forward(q, x)
  doAssert y.shape == z.shape
  let qmax = 127.0
  for r in 0..<3:
    for j in 0..<8:
      var mx, sumAbs: float64
      for i in 0..<16:
        mx = max(mx, abs(float64(d.W.basePtr[i*8+j])))
        sumAbs += abs(float64(x.basePtr[r*16+i]))
      let bound = 0.5*mx/qmax*sumAbs+1e-5
      doAssert abs(float64(y.basePtr[r*8+j])-float64(z.basePtr[r*8+j])) <= bound
  echo "✔ quantizedDense INT8 within analytic bound"

echo "Quant reversible qualification: OK"
