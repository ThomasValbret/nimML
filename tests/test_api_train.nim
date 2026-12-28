## Qualification: configure, callbacks, Metric, save/load, DiffMode, prepare, reprise.
import std/[os, math, tables]
import nimml

proc close(a, b: float32, tol = 1e-4'f32) =
  doAssert abs(a - b) <= tol + 1e-4'f32 * max(abs(a), abs(b)), $a & " != " & $b

proc closeT(a, b: Tensor, tol = 1e-5'f32) =
  doAssert a.shape == b.shape, $a.shape & " vs " & $b.shape
  for i in 0..<a.numel:
    close(a.basePtr[i], b.basePtr[i], tol)

proc makeBinaryData(n: int, seed: int): (Tensor, Tensor) =
  setGlobalSeed(uint64(seed))
  var X = empty([n, 2])
  var Y = empty([n, 1])
  for i in 0..<n:
    let c = i mod 2
    let sgn = if c == 0: 1.0 else: -1.0
    X.basePtr[i*2] = Scalar(sgn * 1.0 + 0.45 * float64(globalRng().normal()))
    X.basePtr[i*2+1] = Scalar(sgn * 1.0 + 0.45 * float64(globalRng().normal()))
    Y.basePtr[i] = Scalar(c)
  (X, Y)

block configure_and_fit:
  let (X, Y) = makeBinaryData(300, 21)
  let ds = tensorDataset(X, Y)
  let (tr, te) = trainTestSplit(ds, 0.2'f32, newRng(21))
  let dlTr = dataLoader(tr, 32, true, rng = newRng(21))
  let dlTe = dataLoader(te, 32, false)
  let m = sequential(dense(2, 16), activationLayer("relu"),
                     dense(16, 1), activationLayer("sigmoid"))
  configure(m, adam(lr = 0.05'f32), lossBCE(),
            metrics = [Metric(metricAccuracy())],
            diffMode = dmManual,
            prepareOptimizations = true)
  doAssert isConfigured(m)
  doAssert getSetup(m).scratch.len == m.params.len
  let hist = fit(m, dlTr, epochs = 20, valDl = dlTe, verbose = false)
  doAssert hist.valAcc[^1] > 0.85

block metric_objects:
  var pred = zeros([4, 1])
  pred.basePtr[0] = 0.9; pred.basePtr[1] = 0.1
  pred.basePtr[2] = 0.8; pred.basePtr[3] = 0.3
  var y = zeros([4, 1])
  y.basePtr[0] = 1; y.basePtr[1] = 1; y.basePtr[2] = 1; y.basePtr[3] = 0
  let m = metricAccuracy()
  reset(m)
  update(m, pred, y, 4)
  close(result(m), 0.75'f32)

block save_load_roundtrip:
  setGlobalSeed(9)
  let m = sequential(dense(3, 5, "fc1"), activationLayer("relu", "r"),
                     dense(5, 2, "fc2"))
  for p in m.params:
    p.randomNormalInPlace()
  let dir = getTempDir() / "nimml_ckpt_test"
  createDir(dir)
  let path = dir / "seq.safetensors"
  saveModel(m, path)
  doAssert fileExists(path)
  doAssert fileExists(path & ".meta.json")
  let m2 = sequential(dense(3, 5, "fc1"), activationLayer("relu", "r"),
                      dense(5, 2, "fc2"))
  for p in m2.params: p.fill(0.0)
  loadModel(m2, path)
  for i in 0..<m.params.len:
    for j in 0..<m.params[i].numel:
      close(m.params[i].basePtr[j], m2.params[i].basePtr[j])

block callbacks_early_stop:
  let (X, Y) = makeBinaryData(220, 3)
  let ds = tensorDataset(X, Y)
  let (tr, te) = trainTestSplit(ds, 0.25'f32, newRng(5))
  let dlTr = dataLoader(tr, 16, true, rng = newRng(5))
  let dlTe = dataLoader(te, 16, false)
  let m = sequential(dense(2, 8), activationLayer("relu"),
                     dense(8, 1), activationLayer("sigmoid"))
  let opt = adam(lr = 0.08'f32)
  let dir = getTempDir() / "nimml_cb_ckpt"
  createDir(dir)
  let cbs = @[
    Callback(earlyStopping(3, 0.0'f32)),
    Callback(checkpointCallback(dir, every = 0, saveBest = true)),
    Callback(logCallback(false)),
  ]
  let hist = fit(m, dlTr, lossBCE(), opt, 40, valDl = dlTe,
                 verbose = false, callbacks = cbs)
  doAssert hist.trainLoss.len <= 40
  doAssert fileExists(dir / "model_best.safetensors")

block fit_autograd_mode:
  setGlobalSeed(42)
  let (X, Y) = makeBinaryData(280, 42)
  let ds = tensorDataset(X, Y)
  let (tr, te) = trainTestSplit(ds, 0.2'f32, newRng(42))
  let dlTr = dataLoader(tr, 32, true, rng = newRng(42))
  let dlTe = dataLoader(te, 32, false)
  let m = sequential(dense(2, 12), activationLayer("relu"),
                     dense(12, 1), activationLayer("sigmoid"))
  configure(m, adam(lr = 0.05'f32), lossBCE(),
            metrics = [Metric(metricAccuracy())],
            diffMode = dmAutograd)
  doAssert m.hasAutogradBound
  let hist = fit(m, dlTr, epochs = 18, valDl = dlTe, verbose = false)
  doAssert hist.valAcc[^1] > 0.8

block anti_mix_configure:
  let m = sequential(dense(2, 2))
  bindAutograd(m.layers[0])
  var rejected = false
  try:
    configure(m, adam(), lossMSE(), diffMode = dmManual)
  except ValueError:
    rejected = true
  doAssert rejected

block granular_access:
  ## configure haut niveau laisse l'accès bas niveau params/grads.
  let m = sequential(dense(2, 3), dense(3, 1))
  configure(m, sgd(0.1'f32), lossMSE())
  let x = ones([4, 2])
  let y = ones([4, 1])
  zeroModelGrads(m)
  let pred = forward(m, x)
  let lg = computeGrad(lossMSE(), pred, y)
  discard backward(m, lg)
  doAssert m.grads.len == m.params.len
  doAssert m.grads[0].numel > 0
  step(getSetup(m).opt, m.params, m.grads)

# ---- Correctifs audit v3 API train ----

block e_api2_no_duplicate_early_stop:
  ## kwargs earlyStopPatience n'ajoute pas un second EarlyStopping si déjà présent.
  var X = zeros([16, 1])
  var Y = zeros([16, 1])
  for i in 0..<16:
    X.basePtr[i] = Scalar(i)
    Y.basePtr[i] = Scalar(1)
  let ds = tensorDataset(X, Y)
  let (tr, va) = trainTestSplit(ds, 0.25'f32, newRng(1))
  let dlTr = dataLoader(tr, 4, shuffle = false, rng = newRng(2))
  let dlVa = dataLoader(va, 4, shuffle = false)
  let m = sequential(dense(1, 1, "fc"))
  m.layers[0].params[0].fill(0.0)
  m.layers[0].params[1].fill(1.0)
  let opt = sgd(lr = 2.0'f32) # LR élevé → val se dégrade après la 1re époque
  let cbs = @[Callback(earlyStopping(50, 0.0'f32))]
  let hist = fit(m, dlTr, lossMSE(), opt, epochs = 4, valDl = dlVa,
                 earlyStopPatience = 1, verbose = false, callbacks = cbs)
  # Sans garde, patience kwargs=1 arrêterait à ~2 époques ; avec garde, patience=50.
  doAssert hist.trainLoss.len == 4

block e_api1_prepare_reuse_and_allocs:
  ## prepareOptimizations : mêmes poids qu'avec prepare=false ; scratch réutilisé ;
  ## moins d'allocations buffer pendant les trainStep (moments préchauffés).
  setGlobalSeed(11)
  let mA = sequential(dense(2, 4), activationLayer("relu"), dense(4, 1))
  setGlobalSeed(11)
  let mB = sequential(dense(2, 4), activationLayer("relu"), dense(4, 1))
  let x = ones([8, 2])
  for i in 0..<x.numel: x.basePtr[i] = Scalar(0.1 * float32(i + 1))
  let y = ones([8, 1])
  let optA = adam(lr = 0.01'f32)
  let optB = adam(lr = 0.01'f32)
  configure(mA, optA, lossMSE(), prepareOptimizations = false)
  configure(mB, optB, lossMSE(), prepareOptimizations = true)
  doAssert getSetup(mB).scratch.len == mB.params.len
  for i, g in mB.grads:
    doAssert g == getSetup(mB).scratch[i]
  var scratchPtrs = newSeq[pointer](getSetup(mB).scratch.len)
  for i, t in getSetup(mB).scratch:
    if t != nil: scratchPtrs[i] = cast[pointer](unsafeBuf(t))

  resetBufferAllocCount()
  for _ in 0..<5:
    discard trainStep(mA, x, y, lossMSE(), optA, dmManual, 0.0'f32)
  let allocsNoPrep = bufferAllocCount()

  resetBufferAllocCount()
  for _ in 0..<5:
    discard trainStep(mB, x, y, lossMSE(), optB, dmManual, 0.0'f32)
  let allocsPrep = bufferAllocCount()
  doAssert allocsPrep < allocsNoPrep,
    "prepare devrait allouer moins pendant trainStep: " & $allocsPrep &
    " vs " & $allocsNoPrep

  for i, t in getSetup(mB).scratch:
    if t != nil:
      doAssert cast[pointer](unsafeBuf(t)) == scratchPtrs[i], "scratch réalloué"
      doAssert mB.grads[i] == t

  for i in 0..<mA.params.len:
    closeT(mA.params[i], mB.params[i], 1e-5'f32)

block m_api2_fit_vs_configure:
  let m = sequential(dense(2, 1), activationLayer("sigmoid"))
  let opt = adam(lr = 0.01'f32)
  configure(m, opt, lossBCE())
  var rejected = false
  try:
    discard fit(m, dataLoader(tensorDataset(ones([4, 2]), ones([4, 1])), 2),
                lossMSE(), sgd(0.1'f32), 1, verbose = false)
  except ValueError:
    rejected = true
  doAssert rejected
  # Même loss/opt que configure : accepté.
  let dl = dataLoader(tensorDataset(ones([4, 2]), ones([4, 1])), 2, shuffle = false)
  discard fit(m, dl, lossBCE(), opt, 1, verbose = false)

block m_api1_reset_opt_on_restore:
  var X = zeros([12, 1])
  var Y = zeros([12, 1])
  for i in 0..<12:
    X.basePtr[i] = Scalar(i)
    Y.basePtr[i] = Scalar(2)
  let ds = tensorDataset(X, Y)
  let (tr, va) = trainTestSplit(ds, 0.25'f32, newRng(3))
  let dlTr = dataLoader(tr, 3, shuffle = false, rng = newRng(4))
  let dlVa = dataLoader(va, 3, shuffle = false)
  let m = sequential(dense(1, 1, "fc"))
  m.layers[0].params[0].fill(0.0)
  m.layers[0].params[1].fill(2.0)
  let opt = adam(lr = 0.5'f32)
  let cbs = @[Callback(earlyStopping(2, 0.0'f32, restoreBest = true,
                                     resetOptOnRestore = true))]
  discard fit(m, dlTr, lossMSE(), opt, epochs = 8, valDl = dlVa,
              verbose = false, callbacks = cbs)
  doAssert opt.t == 0
  doAssert opt.stateM.len == 0
  doAssert opt.stateV.len == 0

block m_api1_snapshot_opt_on_restore:
  var X = zeros([12, 1])
  var Y = zeros([12, 1])
  for i in 0..<12:
    X.basePtr[i] = Scalar(i)
    Y.basePtr[i] = Scalar(2)
  let ds = tensorDataset(X, Y)
  let (tr, va) = trainTestSplit(ds, 0.25'f32, newRng(7))
  let dlTr = dataLoader(tr, 3, shuffle = false, rng = newRng(8))
  let dlVa = dataLoader(va, 3, shuffle = false)
  let m = sequential(dense(1, 1, "fc"))
  m.layers[0].params[0].fill(0.0)
  m.layers[0].params[1].fill(2.0)
  let opt = adam(lr = 0.5'f32)
  let cbs = @[Callback(earlyStopping(2, 0.0'f32, restoreBest = true,
                                     resetOptOnRestore = false))]
  discard fit(m, dlTr, lossMSE(), opt, epochs = 8, valDl = dlVa,
              verbose = false, callbacks = cbs)
  # État Adam restauré au meilleur — t > 0 et moments présents.
  doAssert opt.t > 0
  doAssert opt.stateM.len > 0

block f3_stable_opt_keys:
  ## Remplacer le tenseur paramètre ne laisse pas l'état indexé par pointeur.
  let opt = adam(lr = 0.01'f32)
  var p0 = ones([2, 2])
  var g0 = ones([2, 2])
  step(opt, [p0], [g0])
  doAssert opt.stateM.hasKey(0)
  let oldM = opt.stateM[0]
  # Nouveau tenseur même forme / même index → réutilise la clé 0 (pas de fuite pointeur).
  var p1 = zeros([2, 2])
  var g1 = ones([2, 2])
  step(opt, [p1], [g1])
  doAssert opt.stateM.len == 1
  doAssert opt.stateM[0] == oldM

block m_api3_train_state_resume:
  ## Reprise save/load ≡ entraînement continu (poids + opt + RNG + époque + sched).
  proc runEpochs(m: Model, opt: Optimizer, sch: Scheduler, dl: DataLoader,
                 epochStart, epochEnd: int) =
    for epoch in epochStart..<epochEnd:
      opt.lr = lrAt(sch, epoch)
      sch.lastStep = epoch + 1
      prepareEpoch(dl)
      for k in 0..<dl.numBatches:
        let (xb, yb) = makeBatch(dl, k)
        discard trainStep(m, xb, yb, lossMSE(), opt, dmManual, 0.0'f32)

  setGlobalSeed(99)
  let mCont = sequential(dense(2, 3), dense(3, 1))
  setGlobalSeed(99)
  let mPart = sequential(dense(2, 3), dense(3, 1))
  let x = ones([16, 2])
  for i in 0..<x.numel: x.basePtr[i] = Scalar(sin(float64(i + 1)))
  let y = ones([16, 1])
  let ds = tensorDataset(x, y)
  let dlCont = dataLoader(ds, 4, shuffle = false)
  let dlPart = dataLoader(ds, 4, shuffle = false)
  let optCont = adam(lr = 0.02'f32)
  let optPart = adam(lr = 0.02'f32)
  let schCont = stepLR(optCont, stepSize = 2, gamma = 0.5'f32)
  let schPart = stepLR(optPart, stepSize = 2, gamma = 0.5'f32)
  setGlobalSeed(77)
  let rngMark = newRng(4242)
  runEpochs(mCont, optCont, schCont, dlCont, 0, 6)
  setGlobalSeed(77)
  runEpochs(mPart, optPart, schPart, dlPart, 0, 3)
  let dir = getTempDir() / "nimml_train_state"
  createDir(dir)
  let path = dir / "resume.safetensors"
  saveTrainState(mPart, optPart, path, epoch = 3, sched = schPart, rng = rngMark)

  let mLoad = sequential(dense(2, 3), dense(3, 1))
  let optLoad = adam(lr = 0.02'f32)
  let schLoad = stepLR(optLoad, stepSize = 2, gamma = 0.5'f32)
  let rngLoad = newRng(0)
  let ep = loadTrainState(mLoad, optLoad, path, sched = schLoad, rng = rngLoad)
  doAssert ep == 3
  doAssert optLoad.t == optPart.t
  doAssert schLoad.lastStep == schPart.lastStep
  doAssert rngLoad.st.state == rngMark.st.state
  doAssert rngLoad.st.inc == rngMark.st.inc
  let dlResume = dataLoader(ds, 4, shuffle = false)
  runEpochs(mLoad, optLoad, schLoad, dlResume, 3, 6)
  for i in 0..<mCont.params.len:
    closeT(mCont.params[i], mLoad.params[i], 1e-5'f32)
  doAssert optCont.t == optLoad.t
  doAssert schCont.lastStep == schLoad.lastStep

block f_api1_clear_configuration_loss:
  let m = sequential(dense(2, 2))
  configure(m, adam(), lossBCE())
  doAssert getSetup(m).loss.kind == lBCE
  clearConfiguration(m)
  doAssert not isConfigured(m)
  doAssert getSetup(m).loss.kind == lMSE # default(Loss)
  doAssert getSetup(m).opt == nil
  doAssert getSetup(m).scratch.len == 0

block f_api2_checkpoint_nan_guard:
  setGlobalSeed(1)
  let m = sequential(dense(2, 2))
  for p in m.params: p.randomNormalInPlace()
  let dir = getTempDir() / "nimml_nan_ckpt"
  createDir(dir)
  let bestPath = dir / "model_best.safetensors"
  if fileExists(bestPath): removeFile(bestPath)
  let cb = checkpointCallback(dir, every = 0, saveBest = true)
  var ctx = TrainContext(model: m, opt: nil, epoch: 0, epochs: 1,
                         valLoss: NaN.float32, bestVal: Inf)
  onTrainBegin(cb, ctx)
  onEpochEnd(cb, ctx)
  doAssert not fileExists(bestPath)
  ctx.valLoss = Inf
  onEpochEnd(cb, ctx)
  doAssert not fileExists(bestPath)
  ctx.valLoss = 0.5'f32
  onEpochEnd(cb, ctx)
  doAssert fileExists(bestPath)

block grads_manual_vs_autograd:
  ## Équivalence des gradients fit dmManual vs dmAutograd (même poids / batch).
  setGlobalSeed(55)
  let mMan = sequential(dense(3, 5), activationLayer("relu"), dense(5, 2))
  setGlobalSeed(55)
  let mAg = sequential(dense(3, 5), activationLayer("relu"), dense(5, 2))
  let x = ones([6, 3])
  for i in 0..<x.numel: x.basePtr[i] = Scalar(0.07 * float32(i + 3))
  let y = ones([6, 2])
  for i in 0..<y.numel: y.basePtr[i] = Scalar(float32((i mod 2)))
  zeroModelGrads(mMan)
  let predM = forward(mMan, x)
  let lg = computeGrad(lossMSE(), predM, y)
  discard backward(mMan, lg)
  bindAutograd(mAg)
  zeroModelGrads(mAg)
  let predA = forward(mAg, x)
  let lossT = computeLossTensor(lossMSE(), predA, y)
  backward(lossT)
  doAssert mMan.grads.len == mAg.grads.len
  for i in 0..<mMan.grads.len:
    if mMan.grads[i] == nil: continue
    closeT(mMan.grads[i], mAg.grads[i], 1e-5'f32)
    if mAg.params[i].grad != nil:
      closeT(mMan.grads[i], mAg.params[i].grad, 1e-5'f32)

template rejectsConvenience(body: untyped) =
  block:
    var rejected = false
    try: body
    except ValueError: rejected = true
    doAssert rejected

block tensorConvenienceParity:
  let x = zeros([7,1])
  let y = zeros([7,1])
  for i in 0..<7:
    x[i,0] = Scalar(i-3) * 0.25'f32
    y[i,0] = 2*x[i,0]+1
  let vx = zeros([3,1])
  let vy = ones([3,1])
  let loss = lossMSE()
  for mode in [dmManual, dmAutograd]:
    let a = sequential(dense(1,1))
    let b = sequential(dense(1,1))
    for p in a.params: p.fill(0)
    for p in b.params: p.fill(0)
    let oa = sgd(lr = 0.1'f32)
    let ob = sgd(lr = 0.1'f32)
    configure(a, oa, loss, [Metric(metricRMSE())], diffMode = mode)
    configure(b, ob, loss, [Metric(metricRMSE())], diffMode = mode)
    let ha = fit(a, x, y, epochs = 4, batchSize = 3, seed = 9'u64,
                 valX = vx, valY = vy, verbose = false)
    let trainDl = dataLoader(tensorDataset(x,y), 3, shuffle = true, rng = newRng(9))
    let valDl = dataLoader(tensorDataset(vx,vy), 3, shuffle = false)
    let hb = fit(b, trainDl, epochs = 4, valDl = valDl, verbose = false)
    doAssert ha.trainLoss == hb.trainLoss and ha.valLoss == hb.valLoss
    doAssert ha.metricHistory == hb.metricHistory and oa.t == ob.t and oa.t == 12
    for i, p in a.params: closeT(p, b.params[i], 0)
    let direct = evaluate(a, vx, vy, batchSize = 2)
    let configured = evaluate(a, dataLoader(tensorDataset(vx,vy), 2, shuffle = false))
    let explicit = evaluate(a, vx, vy, loss, batchSize = 2, metrics = [Metric(metricRMSE())])
    doAssert direct == configured and direct == explicit
    doAssert direct.metrics.len == 1 and direct.metrics[0][0] == "rmse"
    doAssert a.isTraining and oa.t == 12
    a.eval()
    discard evaluate(a, vx, vy)
    doAssert not a.isTraining
    # Batch size greater than the sample count keeps a single partial batch.
    let small = evaluate(a, vx, vy, batchSize = 128)
    close(small.loss, direct.loss)
    doAssert oa.t == 12

block tensorConvenienceValidation:
  let x = ones([3,1])
  let y = ones([3,1])
  let m = sequential(dense(1,1))
  let loss = lossMSE()
  rejectsConvenience: discard fit(m, x, y, epochs = 1, verbose = false)
  rejectsConvenience: discard evaluate(m, x, y)
  let missing: Model = nil
  doAssert not isConfigured(missing)
  rejectsConvenience: discard evaluate(missing, x, y, loss)
  rejectsConvenience: discard fit(missing, x, y, epochs = 1, verbose = false)
  discard evaluate(m, x, y, loss)
  let opt = sgd()
  configure(m, opt, loss)
  rejectsConvenience: discard fit(m, x, y, epochs = 0, verbose = false)
  rejectsConvenience: discard fit(m, x, y, epochs = 1, batchSize = 0, verbose = false)
  rejectsConvenience: discard fit(m, x, y, epochs = 1, valX = x, verbose = false)
  rejectsConvenience: discard fit(m, x, y, epochs = 1, valX = x,
                                  valY = ones([2,1]), verbose = false)
  rejectsConvenience: discard fit(m, x, ones([2,1]), epochs = 1, verbose = false)
  rejectsConvenience: discard evaluate(m, zeros([0,1]), zeros([0,1]))
  rejectsConvenience: discard evaluate(m, x, y, batchSize = -1)
  rejectsConvenience: discard evaluate(m, x, Tensor(nil))
  rejectsConvenience: discard evaluate(m, zeros(newSeq[int]()), y)
  doAssert opt.t == 0

echo "API train qualification: all tests passed"
