## Checkpoint PR C : buffers BN, ExecutionContext RNG, DataLoader.
import std/[os, json, math, tables]
import nimml
import nimml/io/checkpoint_components

proc closeT(a, b: Tensor, tol = 1e-5'f32) =
  doAssert a.shape == b.shape
  let ac = a.contiguous
  let bc = b.contiguous
  for i in 0..<a.numel:
    doAssert abs(ac.basePtr[i] - bc.basePtr[i]) <=
      tol + 1e-5'f32 * max(abs(ac.basePtr[i]), abs(bc.basePtr[i]))

block bn_buffers_roundtrip:
  setGlobalSeed(17)
  let bn = batchNorm1d(4)
  let m = sequential(dense(4, 4), bn, dense(4, 1))
  for p in m.params: p.randomNormalInPlace()
  m.train()
  let x = ones([8, 4])
  for i in 0..<x.numel:
    x.basePtr[i] = Scalar(sin(float64(i + 3)))
  discard forward(m, x)
  discard forward(m, x)
  doAssert modelBufferDict(m).hasKey("layer1.runningMean")
  doAssert modelBufferDict(m).hasKey("layer1.runningVar")
  var meanSnap = empty(bn.runningMean.shape)
  meanSnap.copyInto(bn.runningMean)
  var varSnap = empty(bn.runningVar.shape)
  varSnap.copyInto(bn.runningVar)

  let opt = adam(lr = 0.01'f32)
  let dir = getTempDir() / "nimml_ckpt_bn"
  if dirExists(dir): removeDir(dir)
  createDir(dir)
  let path = dir / "bn.safetensors"
  saveTrainState(m, opt, path, epoch = 1)

  let weights = loadF32(checkpointDirFor(path) / "weights.safetensors")
  doAssert weights.hasKey("layer1.runningMean")
  doAssert weights.hasKey("layer1.runningVar")

  let m2 = sequential(dense(4, 4), batchNorm1d(4), dense(4, 1))
  let opt2 = adam(lr = 0.01'f32)
  discard loadTrainState(m2, opt2, path)
  let bn2 = BatchNorm1DLayer(m2.layers[1])
  closeT(bn2.runningMean, meanSnap)
  closeT(bn2.runningVar, varSnap)
  echo "OK bn buffers"

block exec_ctx_rng_roundtrip:
  let ctx = newExecutionContext(threads = 1, seed = 12345'u64)
  discard ctx.rng.nextU32()
  discard rngStream(ctx, 7).nextU32()
  discard rngStream(ctx, 7).nextU32()
  let before = saveRngState(ctx)

  let m = sequential(dense(2, 1))
  for p in m.params: p.randomNormalInPlace()
  let opt = adam()
  let dir = getTempDir() / "nimml_ckpt_rngctx"
  if dirExists(dir): removeDir(dir)
  createDir(dir)
  let path = dir / "ctx.safetensors"
  saveTrainState(m, opt, path, epoch = 0, execCtx = ctx)
  let rngsPath = checkpointDirFor(path) / "components" / "rngs.json"
  doAssert fileExists(rngsPath)
  let onDisk = parseJson(readFile(rngsPath))
  doAssert onDisk["format"].getStr() == "nimml-rng-v1"
  doAssert onDisk["streams"].hasKey("7")

  discard ctx.rng.nextU32()
  discard rngStream(ctx, 7).nextU32()
  let ctx2 = newExecutionContext(threads = 1, seed = 1'u64)
  discard rngStream(ctx2, 99).nextU32()
  let m2 = sequential(dense(2, 1))
  discard loadTrainState(m2, adam(), path, execCtx = ctx2)
  let after = saveRngState(ctx2)
  doAssert after["default"]["state"] == before["default"]["state"]
  doAssert after["streams"].hasKey("7")
  doAssert not after["streams"].hasKey("99")
  doAssert after["streams"]["7"]["state"] == before["streams"]["7"]["state"]
  shutdown(ctx)
  shutdown(ctx2)
  echo "OK execCtx rng"

block dataloader_roundtrip:
  let x = ones([12, 3])
  let y = ones([12, 1])
  for i in 0..<x.numel: x.basePtr[i] = Scalar(float32(i))
  let ds = tensorDataset(x, y)
  let dl = dataLoader(ds, 4, shuffle = true, rng = newRng(42))
  prepareEpoch(dl)
  discard takeBatch(dl, 0)
  discard takeBatch(dl, 1)
  dl.cursor = 2
  let idxSnap = dl.indices
  let epochSnap = dl.epoch
  let rngState = dl.rng.st.state

  let m = sequential(dense(3, 1))
  for p in m.params: p.randomNormalInPlace()
  let opt = adam()
  let dir = getTempDir() / "nimml_ckpt_dl"
  if dirExists(dir): removeDir(dir)
  createDir(dir)
  let path = dir / "dl.safetensors"
  saveTrainState(m, opt, path, epoch = epochSnap, dl = dl, batchIndex = 2)
  doAssert fileExists(checkpointDirFor(path) / "components" / "dataloader.json")

  let dl2 = dataLoader(ds, 4, shuffle = true, rng = newRng(0))
  prepareEpoch(dl2)  # pollute
  let m2 = sequential(dense(3, 1))
  let ep = loadTrainState(m2, adam(), path, dl = dl2)
  doAssert ep == epochSnap
  doAssert dl2.epoch == epochSnap
  doAssert dl2.cursor == 2
  doAssert dl2.indices == idxSnap
  doAssert dl2.rng.st.state == rngState
  echo "OK dataloader"

template rejectsState(body: untyped) =
  block:
    var rejected = false
    try: body
    except ValueError: rejected = true
    doAssert rejected

block rngDecodeAtomic:
  let r = newRng(42)
  discard r.normal()
  let before = rngToJson(r)
  for key in ["inc", "spareGauss", "hasSpareGauss"]:
    let bad = rngToJson(newRng(99))
    case key
    of "inc": bad[key] = %"2"
    of "spareGauss": bad[key] = %"not a number"
    else: bad[key] = %1
    rejectsState: rngFromJson(r, bad)
    doAssert rngToJson(r) == before
  let restored = newRng(0)
  rngFromJson(restored, before)
  doAssert restored.normal() == r.normal()
  doAssert restored.nextU32() == r.nextU32()

block contextDecodeAtomic:
  let ctx = newExecutionContext(threads = 1, seed = 123'u64)
  let stream = rngStream(ctx, 7)
  discard stream.nextU32()
  let before = saveRngState(ctx)
  let bad = saveRngState(ctx)
  bad["seed"] = %"999"
  bad["default"] = rngToJson(newRng(987))
  bad["streams"]["7"]["inc"] = %"broken"
  rejectsState: loadRngState(ctx, bad)
  doAssert saveRngState(ctx) == before
  doAssert rngStream(ctx, 7) == stream
  shutdown(ctx)

block dataLoaderDecodeAtomic:
  let dl = dataLoader(tensorDataset(ones([5,2]), ones([5,1])), 2,
                      shuffle = true, rng = newRng(73))
  prepareEpoch(dl)
  dl.cursor = 1
  dl.fillSlot = 1
  let before = dataLoaderToJson(dl, dl.cursor)
  for mode in 0..6:
    let bad = dataLoaderToJson(dl, 0)
    bad["epoch"] = %9
    case mode
    of 0, 1, 2:
      let malformed = newJArray()
      for i, idx in dl.indices:
        let value = if i != 0: idx
                    elif mode == 0: -1
                    elif mode == 1: 5
                    else: dl.indices[1]
        malformed.add(%value)
      bad["indices"] = malformed
    of 3: bad["batchIndex"] = %4
    of 4: bad["fillSlot"] = %2
    of 5: bad["rng"]["inc"] = %"0"
    else: bad["epoch"] = %(-1)
    rejectsState: discard applyDataLoaderJson(dl, bad)
    doAssert dataLoaderToJson(dl, dl.cursor) == before
  let finished = dataLoaderToJson(dl, dl.numBatches)
  doAssert applyDataLoaderJson(dl, finished) == dl.numBatches

shutdownPool()
echo "test_checkpoint_stateful: OK"
