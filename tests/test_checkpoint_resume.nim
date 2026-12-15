## PR D — reprise déterministe bit-à-bit (continu vs checkpoint+resume).
## Profil : seed fixe, ExecutionContext.deterministic, prefetch=0, 1 thread.
import std/[os, math, tables]
import nimml

proc exactT(a, b: Tensor) =
  doAssert a.shape == b.shape, $a.shape & " vs " & $b.shape
  let ac = a.contiguous
  let bc = b.contiguous
  for i in 0..<a.numel:
    doAssert cast[uint32](ac.basePtr[i]) == cast[uint32](bc.basePtr[i]),
             "mismatch @" & $i

proc exactModel(a, b: Model) =
  doAssert a.params.len == b.params.len
  for i in 0..<a.params.len:
    exactT(a.params[i], b.params[i])
  let ba = modelBufferDict(a)
  let bb = modelBufferDict(b)
  doAssert ba.len == bb.len
  for k, t in ba.pairs:
    doAssert bb.hasKey(k), "buffer manquant " & k
    exactT(t, bb[k])

proc exactOpt(a, b: Optimizer) =
  doAssert a.t == b.t, "opt.t " & $a.t & " vs " & $b.t
  doAssert a.lr == b.lr
  let sa = snapshotState(a)
  let sb = snapshotState(b)
  doAssert sa.stateM.len == sb.stateM.len
  for k, t in sa.stateM.pairs:
    doAssert sb.stateM.hasKey(k)
    if t != nil and sb.stateM[k] != nil: exactT(t, sb.stateM[k])
  for k, t in sa.stateV.pairs:
    doAssert sb.stateV.hasKey(k)
    if t != nil and sb.stateV[k] != nil: exactT(t, sb.stateV[k])

proc fillSin(t: Tensor, phase = 1) =
  for i in 0..<t.numel:
    t.basePtr[i] = Scalar(sin(float64(i + phase) * 0.17))

proc trainBatches(m: Model; opt: Optimizer; dl: DataLoader; loss: Loss;
                  mode: DiffMode; fromBatch, toBatch: int; clipMax = 0.0'f32) =
  let accumN = max(1, (if getSetup(m) != nil: getSetup(m).accumSteps else: 1))
  var accumIdx = 0
  if accumN > 1:
    accumIdx = fromBatch mod accumN
  for k in fromBatch..<toBatch:
    let (xb, yb) = makeBatch(dl, k)
    let isLast = k + 1 == dl.numBatches
    let doOpt = (accumIdx + 1 >= accumN) or isLast
    let sc =
      if doOpt and accumN > 1: 1.0'f32 / Scalar(accumIdx + 1)
      else: 0.0'f32
    discard trainStep(m, xb, yb, loss, opt, mode, clipMax, accumIdx, doOpt, sc)
    if doOpt: accumIdx = 0
    else: inc accumIdx
    dl.cursor = k + 1

proc runFullEpochs(m: Model; opt: Optimizer; sch: Scheduler; dl: DataLoader;
                   loss: Loss; mode: DiffMode; nEpochs: int;
                   clipMax = 0.0'f32) =
  for _ in 0..<nEpochs:
    prepareEpoch(dl)
    trainBatches(m, opt, dl, loss, mode, 0, dl.numBatches, clipMax)
    if sch != nil: step(sch, opt)

proc buildMlp(): Model =
  let m = sequential(
    dense(4, 8),
    batchNorm1d(8),
    dropoutLayer(0.1),
    dense(8, 1))
  m.train()
  m

# --------------------------------------------------------------------------- MLP + BN + dropout + shuffle + Adam + sched + accum + mid-epoch
block mlp_bn_dropout_mid_epoch:
  var x = empty([24, 4]); fillSin(x)
  var y = empty([24, 1]); fillSin(y, 9)
  let ds = tensorDataset(x, y)
  let dir = getTempDir() / "nimml_ckpt_resume_mlp"
  if dirExists(dir): removeDir(dir)
  createDir(dir)
  let path = dir / "mlp.safetensors"

  # --- chemin continu ---
  setGlobalSeed(55)
  let ctxC = newExecutionContext(threads = 1, deterministic = true, seed = 7)
  var mCont: Model
  var optCont: Optimizer
  var schCont: Scheduler
  withContext(ctxC):
    setGlobalSeed(101)
    mCont = buildMlp()
    optCont = adam(lr = 0.02'f32)
    schCont = stepLR(optCont, stepSize = 2, gamma = 0.5'f32)
    configure(mCont, optCont, lossMSE(), accumSteps = 2)
    setGlobalSeed(55)
    let dlC = dataLoader(ds, 4, shuffle = true, rng = newRng(42), prefetchDepth = 0)
    runFullEpochs(mCont, optCont, schCont, dlC, lossMSE(), dmManual, 2)
    prepareEpoch(dlC)
    # Frontière d'accumulation (accumSteps=2) : grads non persistés dans le ckpt.
    trainBatches(mCont, optCont, dlC, lossMSE(), dmManual, 0, 4)
    trainBatches(mCont, optCont, dlC, lossMSE(), dmManual, 4, dlC.numBatches)
    step(schCont, optCont)
    runFullEpochs(mCont, optCont, schCont, dlC, lossMSE(), dmManual, 1)

  # --- chemin checkpoint + reprise ---
  setGlobalSeed(55)
  let ctxP = newExecutionContext(threads = 1, deterministic = true, seed = 7)
  var mLoad: Model
  var optLoad: Optimizer
  var schLoad: Scheduler
  withContext(ctxP):
    setGlobalSeed(101)
    let mPart = buildMlp()
    let optPart = adam(lr = 0.02'f32)
    let schPart = stepLR(optPart, stepSize = 2, gamma = 0.5'f32)
    configure(mPart, optPart, lossMSE(), accumSteps = 2)
    setGlobalSeed(55)
    let dlP = dataLoader(ds, 4, shuffle = true, rng = newRng(42), prefetchDepth = 0)
    runFullEpochs(mPart, optPart, schPart, dlP, lossMSE(), dmManual, 2)
    prepareEpoch(dlP)
    trainBatches(mPart, optPart, dlP, lossMSE(), dmManual, 0, 4)
    saveTrainState(mPart, optPart, path, epoch = 2, sched = schPart,
                   rng = globalRng(), execCtx = ctxP, dl = dlP, batchIndex = 4)

  setGlobalSeed(0)  # polluer volontairement avant load
  let ctxL = newExecutionContext(threads = 1, deterministic = true, seed = 99)
  withContext(ctxL):
    mLoad = buildMlp()
    optLoad = adam(lr = 0.02'f32)
    schLoad = stepLR(optLoad, stepSize = 2, gamma = 0.5'f32)
    configure(mLoad, optLoad, lossMSE(), accumSteps = 2)
    mLoad.train()
    let dlL = dataLoader(ds, 4, shuffle = true, rng = newRng(0), prefetchDepth = 0)
    let ep = loadTrainState(mLoad, optLoad, path, sched = schLoad,
                            rng = globalRng(), execCtx = ctxL, dl = dlL)
    doAssert ep == 2
    doAssert dlL.cursor == 4
    trainBatches(mLoad, optLoad, dlL, lossMSE(), dmManual, 4, dlL.numBatches)
    step(schLoad, optLoad)
    runFullEpochs(mLoad, optLoad, schLoad, dlL, lossMSE(), dmManual, 1)

  exactModel(mCont, mLoad)
  exactOpt(optCont, optLoad)
  doAssert schCont.lastStep == schLoad.lastStep
  doAssert schCont.currentLr == schLoad.currentLr
  shutdown(ctxC); shutdown(ctxP); shutdown(ctxL)
  echo "OK mlp BN/dropout mid-epoch bit-exact"

# --------------------------------------------------------------------------- tinyVisionCnn
block tiny_vision_resume:
  var x = empty([12, 1, 8, 8]); fillSin(x, 2)
  var y = zeros([12, 1])
  for i in 0..<12: y.basePtr[i] = Scalar(float32(i mod 3))
  let ds = tensorDataset(x, y)
  let dir = getTempDir() / "nimml_ckpt_resume_cnn"
  if dirExists(dir): removeDir(dir)
  createDir(dir)
  let path = dir / "cnn.safetensors"

  proc build(): Model =
    sequential(Layer(tinyVisionCnn(1, 3, inH = 8, inW = 8, kernel = ckDirect)))

  setGlobalSeed(11)
  let ctxC = newExecutionContext(threads = 1, deterministic = true, seed = 11)
  var mCont: Model
  var optC: Optimizer
  withContext(ctxC):
    setGlobalSeed(101)
    mCont = build()
    mCont.train()
    optC = adam(lr = 0.05'f32)
    let dlC = dataLoader(ds, 4, shuffle = true, rng = newRng(3), prefetchDepth = 0)
    runFullEpochs(mCont, optC, nil, dlC, lossCCE(), dmManual, 2)

  setGlobalSeed(11)
  let ctxP = newExecutionContext(threads = 1, deterministic = true, seed = 11)
  withContext(ctxP):
    setGlobalSeed(101)
    let mPart = build()
    mPart.train()
    let optP = adam(lr = 0.05'f32)
    let dlP = dataLoader(ds, 4, shuffle = true, rng = newRng(3), prefetchDepth = 0)
    runFullEpochs(mPart, optP, nil, dlP, lossCCE(), dmManual, 1)
    saveTrainState(mPart, optP, path, epoch = 1, execCtx = ctxP, dl = dlP)

  let ctxL = newExecutionContext(threads = 1, deterministic = true, seed = 1)
  var mLoad: Model
  var optL: Optimizer
  withContext(ctxL):
    mLoad = build()
    mLoad.train()
    optL = adam(lr = 0.05'f32)
    let dlL = dataLoader(ds, 4, shuffle = true, rng = newRng(0), prefetchDepth = 0)
    discard loadTrainState(mLoad, optL, path, execCtx = ctxL, dl = dlL)
    runFullEpochs(mLoad, optL, nil, dlL, lossCCE(), dmManual, 1)

  exactModel(mCont, mLoad)
  exactOpt(optC, optL)
  shutdown(ctxC); shutdown(ctxP); shutdown(ctxL)
  echo "OK tinyVision resume bit-exact"

# --------------------------------------------------------------------------- GRU sequenceClassifier
block gru_resume:
  var x = empty([16, 5, 3]); fillSin(x, 4)
  var y = empty([16, 1])
  for i in 0..<16:
    var s = 0.0'f32
    for t in 0..<5:
      for j in 0..<3: s += x.basePtr[(i * 5 + t) * 3 + j]
    y.basePtr[i] = if s > 0: 1.0'f32 else: 0.0'f32
  let ds = tensorDataset(x, y)
  let dir = getTempDir() / "nimml_ckpt_resume_gru"
  if dirExists(dir): removeDir(dir)
  createDir(dir)
  let path = dir / "gru.safetensors"

  setGlobalSeed(19)
  let ctxC = newExecutionContext(threads = 1, deterministic = true, seed = 19)
  var mCont: Model
  var optC: Optimizer
  var schC: Scheduler
  withContext(ctxC):
    setGlobalSeed(101)
    mCont = sequenceClassifier(3, 6, 1, rkGru)
    optC = adam(lr = 0.03'f32)
    schC = stepLR(optC, stepSize = 1, gamma = 0.9'f32)
    let dlC = dataLoader(ds, 4, shuffle = true, rng = newRng(8), prefetchDepth = 0)
    runFullEpochs(mCont, optC, schC, dlC, lossBCE(), dmManual, 3)

  setGlobalSeed(19)
  let ctxP = newExecutionContext(threads = 1, deterministic = true, seed = 19)
  withContext(ctxP):
    setGlobalSeed(101)
    let mPart = sequenceClassifier(3, 6, 1, rkGru)
    let optP = adam(lr = 0.03'f32)
    let schP = stepLR(optP, stepSize = 1, gamma = 0.9'f32)
    let dlP = dataLoader(ds, 4, shuffle = true, rng = newRng(8), prefetchDepth = 0)
    runFullEpochs(mPart, optP, schP, dlP, lossBCE(), dmManual, 2)
    saveTrainState(mPart, optP, path, epoch = 2, sched = schP, dl = dlP)

  var mLoad: Model
  var optL: Optimizer
  var schL: Scheduler
  let ctxL = newExecutionContext(threads = 1, deterministic = true, seed = 1)
  withContext(ctxL):
    mLoad = sequenceClassifier(3, 6, 1, rkGru)
    optL = adam(lr = 0.03'f32)
    schL = stepLR(optL, stepSize = 1, gamma = 0.9'f32)
    let dlL = dataLoader(ds, 4, shuffle = true, rng = newRng(0), prefetchDepth = 0)
    discard loadTrainState(mLoad, optL, path, sched = schL, dl = dlL)
    runFullEpochs(mLoad, optL, schL, dlL, lossBCE(), dmManual, 1)

  exactModel(mCont, mLoad)
  exactOpt(optC, optL)
  doAssert schC.lastStep == schL.lastStep
  shutdown(ctxC); shutdown(ctxP); shutdown(ctxL)
  echo "OK GRU resume bit-exact"

# --------------------------------------------------------------------------- petit languageModel
block lm_resume:
  let tokens = empty([8, 6])
  for i in 0..<tokens.numel:
    tokens.basePtr[i] = Scalar(float32(1 + (i mod 5)))
  let ds = tokenLmDataset(tokens)
  let dir = getTempDir() / "nimml_ckpt_resume_lm"
  if dirExists(dir): removeDir(dir)
  createDir(dir)
  let path = dir / "lm.safetensors"
  let loss = lossMaskedToken()

  proc buildLm(): LanguageModelLayer =
    languageModel(6, 8, 1, transformerConfig(8, 2, 16, true))

  setGlobalSeed(33)
  let ctxC = newExecutionContext(threads = 1, deterministic = true, seed = 23)
  var mCont: Model
  var optC: Optimizer
  withContext(ctxC):
    setGlobalSeed(33)
    let lm = buildLm()
    mCont = configureLanguageModel(lm, adamw(lr = 0.05'f32, wd = 0.0'f32),
                                   prepareOptimizations = false)
    optC = getSetup(mCont).opt
    let dlC = dataLoader(ds, 2, shuffle = false, prefetchDepth = 0)
    runFullEpochs(mCont, optC, nil, dlC, loss, dmManual, 3)

  setGlobalSeed(33)
  let ctxP = newExecutionContext(threads = 1, deterministic = true, seed = 23)
  withContext(ctxP):
    setGlobalSeed(33)
    let lm = buildLm()
    let mPart = configureLanguageModel(lm, adamw(lr = 0.05'f32, wd = 0.0'f32),
                                       prepareOptimizations = false)
    let optP = getSetup(mPart).opt
    let dlP = dataLoader(ds, 2, shuffle = false, prefetchDepth = 0)
    runFullEpochs(mPart, optP, nil, dlP, loss, dmManual, 2)
    saveTrainState(mPart, optP, path, epoch = 2, dl = dlP)

  let ctxL = newExecutionContext(threads = 1, deterministic = true, seed = 1)
  var mLoad: Model
  var optL: Optimizer
  withContext(ctxL):
    let lm = buildLm()
    mLoad = configureLanguageModel(lm, adamw(lr = 0.05'f32, wd = 0.0'f32),
                                   prepareOptimizations = false)
    optL = getSetup(mLoad).opt
    let dlL = dataLoader(ds, 2, shuffle = false, prefetchDepth = 0)
    discard loadTrainState(mLoad, optL, path, dl = dlL)
    runFullEpochs(mLoad, optL, nil, dlL, loss, dmManual, 1)

  exactModel(mCont, mLoad)
  exactOpt(optC, optL)
  shutdown(ctxC); shutdown(ctxP); shutdown(ctxL)
  echo "OK LM resume bit-exact"

shutdownPool()
echo "test_checkpoint_resume: OK"
