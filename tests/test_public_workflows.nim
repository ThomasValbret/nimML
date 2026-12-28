## Public API lifecycle qualification. No internal NimML imports or network.
## Hold out evaluation rows/sequences; use real files in a private temp directory.
import std/[math, os, tempfiles]
import nimml

proc matrix(shape: openArray[int]; values: openArray[float32]): Tensor =
  result = empty(shape)
  doAssert result.numel == values.len
  for i, v in values: result.basePtr[i] = v

proc exact(a, b: Tensor) =
  doAssert a != nil and b != nil and a.shape == b.shape
  let ac = a.contiguous
  let bc = b.contiguous
  for i in 0..<a.numel:
    doAssert cast[uint32](ac.basePtr[i]) == cast[uint32](bc.basePtr[i]), $i

proc classicWorkflow(dir: string) =
  # Independent affine oracle. The held-out inputs are never fitted.
  let x = matrix([6,1], [-3'f32,-2,-1,0,1,2])
  let y = matrix([6,1], [-5'f32,-3,-1,1,3,5])
  let testX = matrix([3,1], [-2.5'f32,0.5,3])
  let testY = matrix([3,1], [-4'f32,2,7])
  let spec = persistentPipeline([standardizeStep()], persistentLinearEstimator())
  let cv = crossValidatePipeline(spec, x, y, 3, meanSquaredError, seed = 12)
  doAssert cv.foldScores.len == 3 and cv.mean < 1e-8
  let fitted = fitPipeline(spec, x, y, newRng(12))
  let predicted = fitted.predict(testX)
  doAssert predicted.shape == testY.shape
  doAssert meanSquaredError(predicted, testY) < 1e-8
  let path = dir / "classic.nimml"
  saveClassicModel(fitted, path)
  let restored = loadClassicModel(path, FittedPipeline)
  exact(restored.predict(testX), predicted)
  echo "PASS classic: train-only preprocessing, cross-validation, holdout, persisted inference"

proc neuralWorkflow(dir: string; mode: DiffMode) =
  setGlobalSeed(17)
  let x = matrix([5,1], [-1'f32,1,-1,1,0])
  let y = matrix([5,1], [-1'f32,3,-1,3,1])
  let testX = matrix([3,1], [-0.5'f32,0.25,0.75])
  let testY = matrix([3,1], [0'f32,1.5,2.5])
  let ds = tensorDataset(x, y)
  let dl = dataLoader(ds, 2, shuffle = false)
  let holdout = dataLoader(tensorDataset(testX, testY), 2, shuffle = false)
  let m = sequential(dense(1,1))
  for p in m.params: p.fill(0)
  let opt = sgd(lr = 0.1'f32)
  let loss = lossMSE()
  configure(m, opt, loss, metrics = [Metric(metricRMSE())],
            diffMode = mode, prepareOptimizations = true)
  let baseline = evaluate(m, holdout, loss, [Metric(metricRMSE())]).loss
  let hist = fit(m, dl, epochs = 20, valDl = holdout, verbose = false)
  doAssert hist.trainLoss.len == 20 and hist.valLoss.len == 20
  doAssert hist.trainLoss[^1] < hist.trainLoss[0] * 0.01
  doAssert opt.t == 20 * dl.numBatches
  let prediction = predict(m, testX)
  let score = meanSquaredError(prediction, testY)
  let ev = evaluate(m, holdout, loss, [Metric(metricRMSE())])
  doAssert score < 1e-4 and ev.loss < baseline * 0.01
  doAssert abs(float64(ev.loss) - score) < 1e-6
  doAssert ev.metrics.len == 1 and ev.metrics[0][0] == "rmse"
  doAssert abs(float64(ev.metrics[0][1]) - sqrt(score)) < 1e-6
  doAssert m.isTraining
  # Restore an inference-only model without reconstructing the architecture.
  let modelPath = dir / ("neural-" & $mode & ".safetensors")
  saveModel(m, modelPath)
  let rebuilt = loadModel(modelPath)
  doAssert not isConfigured(rebuilt)
  exact(predict(rebuilt, testX), prediction)
  # Resume at an epoch boundary. SGD has an empty moment file: it is still
  # a required part of the v2 training artifact.
  let statePath = dir / ("state-" & $mode & ".safetensors")
  saveTrainState(m, opt, statePath, epoch = 20)
  let resumedOpt = sgd(lr = 0.5'f32)
  configure(rebuilt, resumedOpt, loss, diffMode = mode, prepareOptimizations = true)
  doAssert loadTrainState(rebuilt, resumedOpt, statePath) == 20
  doAssert resumedOpt.t == opt.t and resumedOpt.lr == opt.lr
  discard fit(m, dl, epochs = 1, verbose = false)
  discard fit(rebuilt, dataLoader(ds, 2, shuffle = false), epochs = 1, verbose = false)
  doAssert resumedOpt.t == opt.t
  for i, p in m.params: exact(p, rebuilt.params[i])
  exact(predict(m, testX), predict(rebuilt, testX))
  echo "PASS neural ", mode, ": fit, odd final batch, held-out metrics, rebuild, resume"

proc tokenRows(tokenizer: WordPiece; texts: openArray[string]): Tensor =
  doAssert texts.len > 0
  let width = tokenizer.encode(texts[0]).len
  result = empty([texts.len,width])
  for i, sentence in texts:
    let ids = tokenizer.encode(sentence)
    doAssert ids.len == width
    for j, id in ids: result.basePtr[i*width+j] = Scalar(id)

proc languageWorkflow(dir: string) =
  let vocab = ["[UNK]", "one", "two", "three", "four", "five"]
  let tokenizer = wordPiece(vocab)
  let trainTokens = tokenRows(tokenizer, [
    "one two three four one two", "two three four one two three",
    "three four one two three four", "one two three four one two"])
  let heldoutText = "four one two three four one"
  let testTokens = tokenRows(tokenizer, [heldoutText])
  doAssert tokenizer.decode(tokenizer.encode(heldoutText)) == heldoutText
  setGlobalSeed(7)
  let lm = languageModel(vocab.len, 8, 1, transformerConfig(8,2,16,true))
  let m = configureLanguageModel(lm, adamw(lr = 0.05'f32, wd = 0.0'f32))
  let dl = dataLoader(tokenLmDataset(trainTokens), 2, shuffle = false)
  let hist = fit(m, dl, epochs = 60, verbose = false)
  doAssert hist.trainLoss.len == 60 and hist.trainLoss[^1] < hist.trainLoss[0] * 0.5
  doAssert lm.revision > 0
  let before = evaluateLanguageModel(lm, testTokens)
  doAssert before.tokens == 5 and before.batches == 1
  doAssert classify(before.loss) notin {fcNan,fcInf,fcNegInf}
  doAssert before.loss >= 0 and before.accuracy >= 0 and before.accuracy <= 1
  doAssert abs(before.perplexity - exp(before.loss)) < 1e-12
  lm.training = false
  let prompt = tokenizer.encode("one two")
  let generated = generate(lm, prompt, 3, temperature = 0, seed = 12)
  doAssert generated.len == 5 and generated[0..<prompt.len] == prompt
  for id in generated: doAssert id >= 0 and id < vocab.len
  let path = dir / "language.safetensors"
  saveModel(m, path)
  let rebuilt = loadModel(path)
  doAssert rebuilt.layers.len == 1 and rebuilt.layers[0] of LanguageModelLayer
  let restored = LanguageModelLayer(rebuilt.layers[0])
  let after = evaluateLanguageModel(restored, testTokens)
  doAssert after.tokens == before.tokens
  doAssert abs(after.loss - before.loss) < 1e-6
  doAssert abs(after.accuracy - before.accuracy) < 1e-6
  restored.training = false
  let regenerated = generate(restored, prompt, 3, temperature = 0, seed = 12)
  doAssert regenerated == generated
  doAssert tokenizer.decode(regenerated) == tokenizer.decode(generated)
  echo "PASS language: text, token training, held-out NLL/perplexity, rebuild, greedy generation"

let dir = createTempDir("nimml-public-workflows-", "")
let ctx = newExecutionContext(threads = 1, deterministic = true, seed = 17)
try:
  withContext(ctx):
    classicWorkflow(dir)
    neuralWorkflow(dir, dmManual)
    neuralWorkflow(dir, dmAutograd)
    languageWorkflow(dir)
finally:
  shutdown(ctx)
  removeDir(dir)
shutdownPool()
echo "test_public_workflows: OK"
