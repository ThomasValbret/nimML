## Checkpoint v2 : atomicité, validation avant mutation, hostiles, reprise.
import std/[os, json, tables, strutils, math]
import nimml
import nimml/io/hash_sha256
import nimml/io/atomic_fs

proc closeT(a, b: Tensor, tol = 1e-5'f32) =
  doAssert a.shape == b.shape
  let ac = a.contiguous
  let bc = b.contiguous
  for i in 0..<a.numel:
    doAssert abs(ac.basePtr[i] - bc.basePtr[i]) <=
      tol + 1e-5'f32 * max(abs(ac.basePtr[i]), abs(bc.basePtr[i]))

proc fingerprint(m: Model): seq[float64] =
  for p in m.params:
    var s = 0.0
    let c = p.contiguous
    for i in 0..<c.numel: s += float64(c.basePtr[i]) * float64(i + 1)
    result.add(s)

proc optTensors(o: Optimizer): Table[string, Tensor] =
  result = initTable[string, Tensor]()
  let snap = snapshotState(o)
  for k, t in snap.stateM.pairs:
    if t != nil: result["m." & $k] = t
  for k, t in snap.stateV.pairs:
    if t != nil: result["v." & $k] = t

block sha256_known:
  doAssert sha256("abc") ==
    "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
  echo "OK sha256"

block save_load_v2_roundtrip:
  setGlobalSeed(11)
  let m = sequential(dense(3, 4), dense(4, 1))
  for p in m.params: p.randomNormalInPlace()
  let opt = adam(lr = 0.01'f32)
  let x = ones([8, 3])
  let y = ones([8, 1])
  for i in 0..<3:
    discard trainStep(m, x, y, lossMSE(), opt, dmManual, 0.0'f32)
  let sch = stepLR(opt, stepSize = 2, gamma = 0.5'f32)
  let rng = newRng(99)
  discard rng.nextU32()
  let dir = getTempDir() / "nimml_ckpt_v2_rt"
  if dirExists(dir): removeDir(dir)
  createDir(dir)
  let path = dir / "resume.safetensors"
  saveTrainState(m, opt, path, epoch = 2, sched = sch, rng = rng)
  doAssert isCheckpointV2(path)
  let ckpt = checkpointDirFor(path)
  doAssert fileExists(ckpt / "MANIFEST.json")
  doAssert fileExists(ckpt / "weights.safetensors")
  doAssert fileExists(ckpt / "optimizer.safetensors")

  setGlobalSeed(0)
  let m2 = sequential(dense(3, 4), dense(4, 1))
  let opt2 = adam(lr = 0.01'f32)
  let sch2 = stepLR(opt2, stepSize = 2, gamma = 0.5'f32)
  let rng2 = newRng(0)
  let ep = loadTrainState(m2, opt2, path, sched = sch2, rng = rng2)
  doAssert ep == 2
  doAssert opt2.t == opt.t
  doAssert sch2.lastStep == sch.lastStep
  doAssert rng2.st.state == rng.st.state
  for i in 0..<m.params.len:
    closeT(m.params[i], m2.params[i])
  echo "OK v2 roundtrip"

block hostile_corrupt_hash_no_mutate:
  setGlobalSeed(3)
  let m = sequential(dense(2, 2))
  for p in m.params: p.randomNormalInPlace()
  let before = fingerprint(m)
  let opt = adam()
  let dir = getTempDir() / "nimml_ckpt_v2_badhash"
  if dirExists(dir): removeDir(dir)
  createDir(dir)
  let path = dir / "m.safetensors"
  saveTrainState(m, opt, path, epoch = 1)
  let wpath = checkpointDirFor(path) / "weights.safetensors"
  var raw = readFile(wpath)
  raw[raw.len - 1] = char(ord(raw[^1]) xor 0x7f)
  writeFile(wpath, raw)
  var raised = false
  try:
    discard loadTrainState(m, adam(), path)
  except CatchableError:
    raised = true
  doAssert raised
  doAssert fingerprint(m) == before
  echo "OK corrupt hash no mutate"

block hostile_truncated_manifest_no_mutate:
  setGlobalSeed(4)
  let m = sequential(dense(2, 2))
  for p in m.params: p.randomNormalInPlace()
  let before = fingerprint(m)
  let opt = adam()
  let dir = getTempDir() / "nimml_ckpt_v2_trunc"
  if dirExists(dir): removeDir(dir)
  createDir(dir)
  let path = dir / "m.safetensors"
  saveTrainState(m, opt, path, epoch = 1)
  let mpath = checkpointDirFor(path) / "MANIFEST.json"
  let body = readFile(mpath)
  writeFile(mpath, body[0 ..< max(1, body.len div 2)])
  var raised = false
  try:
    discard loadTrainState(m, adam(), path)
  except CatchableError:
    raised = true
  doAssert raised
  doAssert fingerprint(m) == before
  echo "OK truncated manifest no mutate"

block hostile_incompatible_opt_no_mutate:
  setGlobalSeed(5)
  let m = sequential(dense(2, 2))
  for p in m.params: p.randomNormalInPlace()
  let before = fingerprint(m)
  let dir = getTempDir() / "nimml_ckpt_v2_badopt"
  if dirExists(dir): removeDir(dir)
  createDir(dir)
  let path = dir / "m.safetensors"
  saveTrainState(m, adam(), path, epoch = 1)
  var raised = false
  try:
    discard loadTrainState(m, sgd(), path)
  except CatchableError:
    raised = true
  doAssert raised
  doAssert fingerprint(m) == before
  echo "OK incompatible opt no mutate"

block hostile_interrupt_mid_write_keeps_old:
  setGlobalSeed(6)
  let m = sequential(dense(2, 3), dense(3, 1))
  for p in m.params: p.randomNormalInPlace()
  let opt = adam(lr = 0.02'f32)
  let dir = getTempDir() / "nimml_ckpt_v2_interrupt"
  if dirExists(dir): removeDir(dir)
  createDir(dir)
  let path = dir / "m.safetensors"
  saveTrainState(m, opt, path, epoch = 1)
  let ckpt = checkpointDirFor(path)
  for p in m.params:
    for i in 0..<p.numel: p.basePtr[i] = p.basePtr[i] + 1.0'f32
  gAtomicFailHook = proc(step: string) =
    if step == "publish.afterMoveAside":
      raise newException(IOError, "injected fail")
  var failed = false
  try:
    saveTrainState(m, opt, path, epoch = 2)
  except CatchableError:
    failed = true
  gAtomicFailHook = nil
  doAssert failed
  let m2 = sequential(dense(2, 3), dense(3, 1))
  let opt2 = adam(lr = 0.02'f32)
  let ep = loadTrainState(m2, opt2, path)
  doAssert ep == 1
  let resolved = resolveCheckpointDir(ckpt)
  let man = parseJson(readFile(resolved / "MANIFEST.json"))
  doAssert man["train"]["epoch"].getInt() == 1
  echo "OK interrupt mid-write keeps old"

block resume_equals_continuous:
  proc runEpochs(m: Model, opt: Optimizer, sch: Scheduler, dl: DataLoader,
                 fromEp, toEp: int) =
    discard sch
    for ep in fromEp..<toEp:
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
  let dir = getTempDir() / "nimml_ckpt_v2_resume"
  if dirExists(dir): removeDir(dir)
  createDir(dir)
  let path = dir / "resume.safetensors"
  saveTrainState(mPart, optPart, path, epoch = 3, sched = schPart, rng = rngMark)

  let mLoad = sequential(dense(2, 3), dense(3, 1))
  let optLoad = adam(lr = 0.02'f32)
  let schLoad = stepLR(optLoad, stepSize = 2, gamma = 0.5'f32)
  let rngLoad = newRng(0)
  let ep = loadTrainState(mLoad, optLoad, path, sched = schLoad, rng = rngLoad)
  doAssert ep == 3
  let dlResume = dataLoader(ds, 4, shuffle = false)
  runEpochs(mLoad, optLoad, schLoad, dlResume, 3, 6)
  for i in 0..<mCont.params.len:
    closeT(mCont.params[i], mLoad.params[i])
  doAssert optCont.t == optLoad.t
  doAssert schCont.lastStep == schLoad.lastStep
  echo "OK resume == continuous"

block v1_migration_still_loads:
  setGlobalSeed(8)
  let m = sequential(dense(2, 1))
  for p in m.params: p.randomNormalInPlace()
  let opt = adam(lr = 0.01'f32)
  let x = ones([4, 2])
  let y = ones([4, 1])
  discard trainStep(m, x, y, lossMSE(), opt, dmManual, 0.0'f32)
  let dir = getTempDir() / "nimml_ckpt_v1_mig"
  if dirExists(dir): removeDir(dir)
  createDir(dir)
  let path = dir / "legacy.safetensors"
  saveF32(path, modelStateDict(m))
  writeFile(path & ".meta.json", modelMetaJson(m))
  saveF32(path & ".opt.safetensors", optTensors(opt))
  writeFile(path & ".train.json", $(%*{
    "format": "nimml-train-v1",
    "epoch": 4,
    "opt": {
      "kind": "adam", "lr": opt.lr, "momentum": opt.momentum,
      "beta1": opt.beta1, "beta2": opt.beta2, "eps": opt.eps,
      "wd": opt.wd, "t": opt.t
    }
  }))
  let v2 = checkpointDirFor(path)
  if dirExists(v2): removeDir(v2)
  let m2 = sequential(dense(2, 1))
  let opt2 = adam(lr = 0.01'f32)
  let ep = loadTrainState(m2, opt2, path)
  doAssert ep == 4
  doAssert opt2.t == opt.t
  for i in 0..<m.params.len:
    closeT(m.params[i], m2.params[i])
  echo "OK v1 migration"

block rejectMalformedOptimizerState:
  let m = sequential(dense(2, 1))
  let opt = adam()
  let dir = getTempDir() / "nimml_ckpt_bad_moments"
  if dirExists(dir): removeDir(dir)
  createDir(dir)
  let path = dir / "m.safetensors"
  let target = sequential(dense(2, 1))
  let before = fingerprint(target)
  let targetOpt = adam(lr = 0.03'f32)
  for mode in 0..3:
    opt.stateM.clear()
    opt.stateV.clear()
    case mode
    of 0: opt.stateM[0] = zeros([1]); opt.stateV[0] = zeros([1])
    of 1: opt.stateM[9] = zeros([1]); opt.stateV[9] = zeros([1])
    of 2: opt.stateM[0] = zeros(m.params[0].shape)
    else: discard
    saveTrainState(m, opt, path)
    if mode == 3:
      removeFile(checkpointDirFor(path) / "optimizer.safetensors")
    var rejected = false
    try: discard loadTrainState(target, targetOpt, path)
    except CatchableError: rejected = true
    doAssert rejected
    doAssert fingerprint(target) == before
    doAssert targetOpt.lr == 0.03'f32 and targetOpt.t == 0
    doAssert targetOpt.stateM.len == 0 and targetOpt.stateV.len == 0
  removeDir(dir)

block lateFailureRestoresOptimizerHyperparameters:
  let source = sequential(dense(2, 1))
  let sourceOpt = adam(lr = 0.04'f32, beta1 = 0.7'f32, beta2 = 0.8'f32,
                       eps = 0.01'f32, wd = 0.02'f32)
  let badRng = newRng(99)
  badRng.st.inc = 2'u64
  let dir = getTempDir() / "nimml_ckpt_late_rollback"
  if dirExists(dir): removeDir(dir)
  createDir(dir)
  let path = dir / "m.safetensors"
  saveTrainState(source, sourceOpt, path, rng = badRng)
  let target = sequential(dense(2, 1))
  let opt = adam(lr = 0.02'f32, beta1 = 0.91'f32, beta2 = 0.98'f32,
                 eps = 1e-6'f32, wd = 0.001'f32)
  discard trainStep(target, ones([4,2]), zeros([4,1]), lossMSE(), opt, dmManual, 0.0'f32)
  let before = fingerprint(target)
  let moments = optTensors(opt)
  let t = opt.t
  let hyper = (opt.lr, opt.momentum, opt.beta1, opt.beta2, opt.eps, opt.wd)
  let rng = newRng(17)
  let rngBefore = rngToJson(rng)
  var rejected = false
  try: discard loadTrainState(target, opt, path, rng = rng)
  except ValueError: rejected = true
  doAssert rejected
  doAssert fingerprint(target) == before and opt.t == t
  doAssert (opt.lr, opt.momentum, opt.beta1, opt.beta2, opt.eps, opt.wd) == hyper
  doAssert rngToJson(rng) == rngBefore
  let after = optTensors(opt)
  doAssert after.len == moments.len
  for key, tensor in moments.pairs:
    let restored = after[key]
    doAssert restored.shape == tensor.shape
    for i in 0..<tensor.numel:
      doAssert cast[uint32](tensor.basePtr[i]) == cast[uint32](restored.basePtr[i])
  removeDir(dir)

shutdownPool()
echo "test_checkpoint_v2: OK"
