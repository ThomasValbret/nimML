## Checkpoints d'entraînement — format versionné `nimml-ckpt-v2`.
##
## Garanties v2 :
## - écriture atomique (staging + fsync + rename) ;
## - validation intégrale (manifeste, empreintes SHA-256, formes) **avant**
##   toute mutation du modèle / optimiseur / RNG ;
## - rollback mémoire si échec mid-apply ;
## - lecture des anciens sidecars `nimml-model-v1` / `nimml-train-v1`.
##
## API haut niveau inchangée : `saveModel` / `loadModel` / `saveTrainState` /
## `loadTrainState`. Les chemins fichier (`*.safetensors`) publient un
## répertoire voisin `*.nimmlckpt/`.
import std/[tables, json, os, strutils, sequtils, times, algorithm]
import ../core/[alloc, tensor]
import ../nn/model
import ../nn/layers/linear
import ../optim/[optimizer, schedulers]
import ../data/[rng, dataloader]
import ../runtime/execution_context
import ./safetensors
import ./hash_sha256
import ./atomic_fs
import ./arch_desc
import ./checkpoint_components

export atomic_fs.gAtomicFailHook, atomic_fs.AtomicFailHook
export atomic_fs.checkpointDirFor, atomic_fs.resolveCheckpointDir
export arch_desc.architectureDesc, arch_desc.rebuildFromDesc, arch_desc.describeLayer,
       arch_desc.rebuildLayer
export checkpoint_components.modelBufferDict, checkpoint_components.isBufferKey

const
  CkptFormatV2* = "nimml-ckpt-v2"
  CkptLibVersion* = "0.1.0"
  ManifestName = "MANIFEST.json"
  WeightsName = "weights.safetensors"
  OptName = "optimizer.safetensors"

type
  SaveOpts* = object
    weightsOnly*: bool
    includeOptimizer*: bool
    includeRng*: bool
    includeScheduler*: bool
    atomic*: bool
    ## Empreintes SHA-256 (désactivable seulement pour debug).
    hashes*: bool

  LoadOpts* = object
    strictHashes*: bool
    allowV1*: bool

proc defaultSaveOpts*(): SaveOpts =
  SaveOpts(weightsOnly: false, includeOptimizer: true, includeRng: true,
           includeScheduler: true, atomic: true, hashes: true)

proc defaultLoadOpts*(): LoadOpts =
  LoadOpts(strictHashes: true, allowV1: true)

proc check*(ok: bool, msg: string) =
  if not ok: raise newException(ValueError, msg)

# --------------------------------------------------------------------------- params snapshot (rollback)
proc snapshotModelParams*(m: Model): seq[Tensor] =
  result = newSeq[Tensor](m.params.len)
  for i, p in m.params:
    result[i] = empty(p.shape)
    result[i].copyInto(p)

proc restoreModelParams*(m: Model, snap: openArray[Tensor]) =
  doAssert snap.len == m.params.len
  for i, p in m.params:
    doAssert snap[i].shape == p.shape
    p.copyInto(snap[i])

# --------------------------------------------------------------------------- state dict helpers
proc modelParamDict(m: Model): Table[string, Tensor] =
  result = initTable[string, Tensor]()
  for li, l in m.layers:
    for pi, p in l.params:
      if p != nil:
        result["layer" & $li & ".p" & $pi] = p

proc modelStateDict*(m: Model): Table[string, Tensor] =
  ## Paramètres + buffers durables (BN runningMean/Var). Clés legacy `layer{i}…`
  ## jusqu'à `Parameter.stableKey` (#40).
  result = modelParamDict(m)
  for k, t in modelBufferDict(m).pairs:
    result[k] = t

proc modelMetaJson*(m: Model): string =
  var layers = newJArray()
  for l in m.layers:
    var shapes = newJArray()
    for p in l.params:
      var sh = newJArray()
      if p != nil:
        for d in p.shape: sh.add(%d)
      shapes.add(sh)
    layers.add(%*{
      "name": l.name,
      "nParams": l.params.len,
      "shapes": shapes
    })
  $(%*{
    "format": "nimml-model-v1",
    "name": m.name,
    "nLayers": m.layers.len,
    "layers": layers
  })

proc optKindName(k: OptKind): string =
  case k
  of oSGD: "sgd"
  of oRMSProp: "rmsprop"
  of oAdam: "adam"
  of oAdamW: "adamw"

proc parseOptKind(s: string): OptKind =
  case s.toLowerAscii
  of "sgd": oSGD
  of "rmsprop": oRMSProp
  of "adam": oAdam
  of "adamw": oAdamW
  else:
    raise newException(ValueError, "kind d'optimiseur inconnu: " & s)

proc schedKindName(k: SchedKind): string =
  case k
  of schedStep: "step"
  of schedCosine: "cosine"
  of schedWarmupCosine: "warmup_cosine"

proc parseSchedKind(s: string): SchedKind =
  case s.toLowerAscii
  of "step": schedStep
  of "cosine": schedCosine
  of "warmup_cosine": schedWarmupCosine
  else:
    raise newException(ValueError, "kind d'ordonnanceur inconnu: " & s)

proc optStateDict(o: Optimizer): Table[string, Tensor] =
  result = initTable[string, Tensor]()
  for k, t in o.stateM.pairs:
    if t != nil: result["m." & $k] = t
  for k, t in o.stateV.pairs:
    if t != nil: result["v." & $k] = t

proc loadOptStateDict(o: Optimizer, tensors: Table[string, Tensor]) =
  o.stateM.clear()
  o.stateV.clear()
  for name, t in tensors.pairs:
    if name.startsWith("m."):
      let idx = parseInt(name[2..^1])
      var c = empty(t.shape)
      c.copyInto(t)
      o.stateM[idx] = c
    elif name.startsWith("v."):
      let idx = parseInt(name[2..^1])
      var c = empty(t.shape)
      c.copyInto(t)
      o.stateV[idx] = c

type CheckpointOptSnap = object
  moments: OptStateSnap
  lr, momentum, beta1, beta2, eps, wd: Scalar

proc snapshotCheckpointOpt(o: Optimizer): CheckpointOptSnap =
  CheckpointOptSnap(moments: snapshotState(o), lr: o.lr, momentum: o.momentum,
                    beta1: o.beta1, beta2: o.beta2, eps: o.eps, wd: o.wd)

proc restoreCheckpointOpt(o: Optimizer, snap: CheckpointOptSnap) =
  restoreState(o, snap.moments)
  o.lr = snap.lr
  o.momentum = snap.momentum
  o.beta1 = snap.beta1
  o.beta2 = snap.beta2
  o.eps = snap.eps
  o.wd = snap.wd

proc applyRngJson(r: Rng, rj: JsonNode) =
  rngFromJson(r, rj)

proc snapshotRng(r: Rng): JsonNode =
  if r == nil: newJNull() else: rngToJson(r)

# --------------------------------------------------------------------------- validate model shapes (no mutate)
proc validateModelAgainstMeta(m: Model, meta: JsonNode) =
  ## Accepte un bloc `nimml-model-v1` ou le sous-objet `architecture` v2.
  if meta.hasKey("format"):
    check(meta["format"].getStr() in ["nimml-model-v1", CkptFormatV2],
          "format de checkpoint")
  # Descripteur typé (PR B) : pas de table shapes ; validation tenseurs ensuite.
  let typed =
    meta.hasKey("type") or
    (meta.hasKey("kind") and meta["kind"].getStr() in
      ["mlp", "tinyVisionCnn", "languageModel", "graph", "sequential",
       "sequenceClassifier"])
  if typed:
    if meta.hasKey("nLayers"):
      check(meta["nLayers"].getInt() == m.layers.len,
            "nombre de couches incompatible")
    elif meta.hasKey("layers") and meta["layers"].kind == JArray and
         meta["layers"].len > 0 and meta["layers"][0].hasKey("type"):
      check(meta["layers"].len == m.layers.len,
            "nombre de couches incompatible")
    # Precision changes the computation, not the physical FP32 weight shape.
    # Reject mismatch before restoring any tensors or optimizer state.
    if meta.hasKey("layers") and meta["layers"].kind == JArray and
        meta["layers"].len == m.layers.len:
      for i,l in m.layers:
        let node=meta["layers"][i]
        let expected=if node.hasKey("precision"): node["precision"].getStr() else: "dpFloat32"
        if l of DenseLayer:
          check($DenseLayer(l).densePrecision == expected,"Dense precision mismatch at layer " & $i)
        else:
          check(expected == "dpFloat32","Dense precision on incompatible layer " & $i)
    return
  check(meta.hasKey("nLayers") or meta.hasKey("layers"),
        "métadonnée d'architecture incomplète")
  let nLayers =
    if meta.hasKey("nLayers"): meta["nLayers"].getInt()
    else: m.layers.len
  check(nLayers == m.layers.len, "nombre de couches incompatible")
  if not meta.hasKey("layers"): return
  let layersMeta = meta["layers"]
  for li, l in m.layers:
    let expected = layersMeta[li]["nParams"].getInt()
    check(expected == l.params.len, "nombre de paramètres incompatible à la couche " & $li)
    for pi, p in l.params:
      if p == nil: continue
      let shNode = layersMeta[li]["shapes"][pi]
      check(shNode.len == p.shape.len, "rang incompatible")
      for d in 0..<p.shape.len:
        check(shNode[d].getInt() == p.shape[d], "forme incompatible")

proc checkpointOwners(m:Model):JsonNode =
  ## Portable alias topology, not process-local identity or pointer values.
  result=newJArray()
  var seen=initTable[pointer,int]()
  for i,w in m.params:
    var owner=i
    if w!=nil:
      let key=cast[pointer](w)
      if seen.hasKey(key): owner=seen[key]
      else: seen[key]=i
    result.add(%owner)

proc validateOptStateDict(m: Model, opt: Optimizer, tensors: Table[string, Tensor]) =
  let params = m.params
  let owners = checkpointOwners(m)
  for name, t in tensors.pairs:
    check(name.startsWith("m.") or name.startsWith("v."), "unknown optimizer state: " & name)
    check(name.len > 2, "missing optimizer state index")
    let idx = parseInt(name[2..^1])
    check(name[2..^1] == $idx, "noncanonical optimizer state index")
    check(idx >= 0 and idx < params.len, "optimizer state index out of bounds")
    check(params[idx] != nil and owners[idx].getInt() == idx, "optimizer state without canonical owner")
    check(t != nil and t.shape == params[idx].shape, "optimizer state shape mismatch: " & name)
    if name.startsWith("m."):
      check(opt.kind != oRMSProp, "unexpected first moment")
      if opt.kind in {oAdam, oAdamW}:
        check(tensors.hasKey("v." & $idx), "incomplete Adam state")
    else:
      check(opt.kind != oSGD, "unexpected second moment")
      if opt.kind in {oAdam, oAdamW}:
        check(tensors.hasKey("m." & $idx), "incomplete Adam state")

proc checkpointTrainable(m:Model):JsonNode =
  result=newJArray()
  for l in m.layers:
    for i,w in l.params:
      let active=w!=nil and (l.parameters.len==0 or
        (i<l.parameters.len and l.parameters[i]!=nil and l.parameters[i].trainable))
      result.add(%active)

proc validateTensorsAgainstModel(m: Model, tensors: Table[string, Tensor]) =
  var seen=initTable[pointer,string]()
  for li, l in m.layers:
    for pi, p in l.params:
      if p == nil: continue
      let key = "layer" & $li & ".p" & $pi
      check(tensors.hasKey(key), "tenseur manquant " & key)
      check(tensors[key].shape == p.shape, "forme incompatible " & key)
      let identity=cast[pointer](p)
      if seen.hasKey(identity):
        let a=tensors[seen[identity]].contiguous
        let b=tensors[key].contiguous
        for i in 0..<a.numel:
          check(cast[uint32](a.basePtr[i])==cast[uint32](b.basePtr[i]),
            "conflicting checkpoint values for tied parameter " & key)
      else: seen[identity]=key
  validateBuffersAgainstModel(m, tensors)

proc applyTensorsToModel(m: Model, tensors: Table[string, Tensor]) =
  for li, l in m.layers:
    for pi, p in l.params:
      if p == nil: continue
      p.copyInto(tensors["layer" & $li & ".p" & $pi])
  applyBuffersToModel(m, tensors)

proc layersMetaNode(m: Model): JsonNode =
  ## Fallback shapes-only (compat) si `architectureDesc` échoue.
  result = newJArray()
  for l in m.layers:
    var shapes = newJArray()
    for p in l.params:
      var sh = newJArray()
      if p != nil:
        for d in p.shape: sh.add(%d)
      shapes.add(sh)
    result.add(%*{
      "name": l.name,
      "nParams": l.params.len,
      "shapes": shapes
    })

proc architectureNode(m: Model): JsonNode =
  try:
    result = architectureDesc(m)
  except CatchableError:
    result = %*{
      "kind": "sequential",
      "name": m.name,
      "nLayers": m.layers.len,
      "layers": layersMetaNode(m)
    }

proc tensorManifestEntries(tensors: Table[string, Tensor], file: string;
                           role: string; doHash: bool;
                           autoBufferRole = false): JsonNode =
  result = newJArray()
  var names = toSeq(tensors.keys)
  sort(names)
  for name in names:
    let t = tensors[name].contiguous
    var sh = newJArray()
    for d in t.shape: sh.add(%d)
    let resolvedRole =
      if autoBufferRole and isBufferKey(name): "buffer"
      else: role
    var entry = %*{
      "key": name,
      "role": resolvedRole,
      "dtype": "F32",
      "shape": sh,
      "nbytes": t.numel * 4,
      "file": file
    }
    if doHash:
      var bytes = newSeq[byte](t.numel * 4)
      for i in 0..<t.numel:
        let u = cast[uint32](t.basePtr[i])
        bytes[i*4] = byte(u and 255)
        bytes[i*4+1] = byte((u shr 8) and 255)
        bytes[i*4+2] = byte((u shr 16) and 255)
        bytes[i*4+3] = byte((u shr 24) and 255)
      entry["sha256"] = %sha256(bytes)
    result.add(entry)

proc verifyTensorHashes(tensors: Table[string, Tensor], entries: JsonNode,
                        fileName: string) =
  for e in entries.items:
    if e["file"].getStr() != fileName: continue
    if not e.hasKey("sha256"): continue
    let key = e["key"].getStr()
    check(tensors.hasKey(key), "tenseur manquant pour hash " & key)
    let t = tensors[key].contiguous
    var bytes = newSeq[byte](t.numel * 4)
    for i in 0..<t.numel:
      let u = cast[uint32](t.basePtr[i])
      bytes[i*4] = byte(u and 255)
      bytes[i*4+1] = byte((u shr 8) and 255)
      bytes[i*4+2] = byte((u shr 16) and 255)
      bytes[i*4+3] = byte((u shr 24) and 255)
    check(sha256(bytes) == e["sha256"].getStr(),
          "empreinte tenseur invalide: " & key)

proc maybeFailAtomic(step: string) =
  maybeFail(step)

# --------------------------------------------------------------------------- v2 save
proc buildManifest(m: Model; opt: Optimizer; epoch: int; sched: Scheduler;
                   rng: Rng; opts: SaveOpts;
                   weightEntries, optEntries: JsonNode;
                   fileHashes: JsonNode; components: JsonNode;
                   batchIndex: int): JsonNode =
  result = %*{
    "format": CkptFormatV2,
    "libVersion": CkptLibVersion,
    "createdAt": $getTime().utc,
    "kind": if opts.weightsOnly: "weights" else: "train",
    "hashAlgo": "sha256",
    "architecture": architectureNode(m),
    "tensors": weightEntries,
    "files": fileHashes
  }
  if not opts.weightsOnly:
    var train = %*{
      "epoch": epoch,
      "batchIndex": batchIndex,
      "opt": {
        "kind": optKindName(opt.kind),
        "lr": opt.lr,
        "momentum": opt.momentum,
        "beta1": opt.beta1,
        "beta2": opt.beta2,
        "eps": opt.eps,
        "wd": opt.wd,
        "t": opt.t
      }
    }
    if opts.includeScheduler and sched != nil:
      train["sched"] = %*{
        "kind": schedKindName(sched.kind),
        "baseLr": sched.baseLr,
        "stepSize": sched.stepSize,
        "gamma": sched.gamma,
        "tMax": sched.tMax,
        "warmup": sched.warmup,
        "etaMin": sched.etaMin,
        "lastStep": sched.lastStep
      }
    if opts.includeRng:
      let r = if rng != nil: rng else: globalRng()
      train["rng"] = rngToJson(r)
    result["train"] = train
    var comps = newJArray()
    if optEntries != nil:
      comps.add(%*{"id": "optimizer", "file": OptName})
      for e in optEntries.items:
        result["tensors"].add(e)
    if components != nil:
      for c in components.items:
        comps.add(c)
    if comps.len > 0:
      result["components"] = comps

proc writeCheckpointV2(m: Model; opt: Optimizer; path: string; epoch: int;
                       sched: Scheduler; rng: Rng; opts: SaveOpts;
                       execCtx: ExecutionContext = nil;
                       dl: DataLoader = nil; batchIndex = 0) =
  let finalDir = checkpointDirFor(path)
  let staging = stagingDirName(finalDir)
  if dirExists(staging): removeDir(staging)
  createDir(staging)
  try:
    let weights = modelStateDict(m)
    let wPath = staging / WeightsName
    saveF32(wPath, weights)
    maybeFailAtomic("v2.afterWeights")
    fsyncPath(wPath)

    var optEntries: JsonNode = nil
    var optTensors = initTable[string, Tensor]()
    if not opts.weightsOnly and opts.includeOptimizer and opt != nil:
      optTensors = optStateDict(opt)
      let oPath = staging / OptName
      saveF32(oPath, optTensors)
      maybeFailAtomic("v2.afterOpt")
      fsyncPath(oPath)
      optEntries = tensorManifestEntries(optTensors, OptName, "opt", opts.hashes)

    var compsMeta = newJArray()
    if not opts.weightsOnly:
      let needCompDir = execCtx != nil or dl != nil
      if needCompDir:
        createDir(staging / ComponentsDir)
      if execCtx != nil and opts.includeRng:
        let rngsPath = rngsComponentPath(staging)
        writeFile(rngsPath, $saveRngState(execCtx))
        maybeFailAtomic("v2.afterRngCtx")
        fsyncPath(rngsPath)
        compsMeta.add(%*{
          "id": "rng.ctx",
          "file": ComponentsDir & "/" & RngsFile
        })
      if dl != nil:
        stopPrefetch(dl)
        let bi = if batchIndex >= 0: batchIndex else: dl.cursor
        let dlPath = dataLoaderComponentPath(staging)
        writeFile(dlPath, $dataLoaderToJson(dl, bi))
        maybeFailAtomic("v2.afterDataLoader")
        fsyncPath(dlPath)
        compsMeta.add(%*{
          "id": "dataloader",
          "file": ComponentsDir & "/" & DataLoaderFile
        })

    let weightEntries = tensorManifestEntries(weights, WeightsName, "param",
                                              opts.hashes, autoBufferRole = true)
    var fileHashes = newJObject()
    if opts.hashes:
      fileHashes[WeightsName] = %*{"sha256": sha256File(wPath),
                                   "size": getFileSize(wPath)}
      if fileExists(staging / OptName):
        fileHashes[OptName] = %*{"sha256": sha256File(staging / OptName),
                                "size": getFileSize(staging / OptName)}
      if execCtx != nil and opts.includeRng and not opts.weightsOnly:
        let rel = ComponentsDir & "/" & RngsFile
        fileHashes[rel] = %*{"sha256": sha256File(rngsComponentPath(staging)),
                             "size": getFileSize(rngsComponentPath(staging))}
      if dl != nil and not opts.weightsOnly:
        let rel = ComponentsDir & "/" & DataLoaderFile
        fileHashes[rel] = %*{
          "sha256": sha256File(dataLoaderComponentPath(staging)),
          "size": getFileSize(dataLoaderComponentPath(staging))
        }

    let biSave = if dl != nil and batchIndex < 0: dl.cursor else: batchIndex
    var manifest = buildManifest(m, opt, epoch, sched, rng, opts,
                                 weightEntries, optEntries, fileHashes,
                                 compsMeta, biSave)
    # Additive v2 metadata; historic weight and moment names are unchanged.
    manifest["parameterOwners"]=checkpointOwners(m)
    if not opts.weightsOnly and opt!=nil:
      manifest["parameterTrainable"]=checkpointTrainable(m)
    let manifestBody = $manifest
    if opts.hashes:
      fileHashes[ManifestName] = %*{"sha256": sha256(manifestBody)}
      manifest["files"] = fileHashes
    let mPath = staging / ManifestName
    writeFile(mPath, $manifest)
    maybeFailAtomic("v2.afterManifest")
    fsyncPath(mPath)
    publishDirectoryAtomic(staging, finalDir)
  except CatchableError:
    if dirExists(staging):
      try: removeDir(staging)
      except CatchableError: discard
    raise

# --------------------------------------------------------------------------- v2 load (validate then commit)
proc loadCheckpointV2(m: Model; opt: Optimizer; dir: string;
                      sched: Scheduler; rng: Rng; opts: LoadOpts;
                      execCtx: ExecutionContext = nil;
                      dl: DataLoader = nil): int =
  let manifestPath = dir / ManifestName
  check(fileExists(manifestPath), "MANIFEST.json manquant")
  let raw = readFile(manifestPath)
  let meta = parseJson(raw)
  check(meta["format"].getStr() == CkptFormatV2, "format ckpt v2 attendu")

  # 1) Empreintes fichiers
  if opts.strictHashes and meta.hasKey("files"):
    let files = meta["files"]
    for name, info in files.pairs:
      if name == ManifestName:
        let expected = info["sha256"].getStr()
        var pre = parseJson(raw)
        if pre.hasKey("files") and pre["files"].hasKey(ManifestName):
          pre["files"].delete(ManifestName)
        check(sha256($pre) == expected, "empreinte manifeste invalide")
        continue
      let fp = dir / name
      check(fileExists(fp), "fichier manquant: " & name)
      check(sha256File(fp) == info["sha256"].getStr(),
            "empreinte fichier invalide: " & name)

  # 2) Charger tenseurs + composants en scratch
  let weights = loadF32(dir / WeightsName)
  if opts.strictHashes and meta.hasKey("tensors"):
    verifyTensorHashes(weights, meta["tensors"], WeightsName)

  var optTensors = initTable[string, Tensor]()
  let optPath = dir / OptName
  if fileExists(optPath):
    optTensors = loadF32(optPath)
    if opts.strictHashes and meta.hasKey("tensors"):
      verifyTensorHashes(optTensors, meta["tensors"], OptName)

  var rngCtxNode: JsonNode = nil
  let rngsPath = rngsComponentPath(dir)
  if fileExists(rngsPath):
    rngCtxNode = parseJson(readFile(rngsPath))

  var dlNode: JsonNode = nil
  let dlPath = dataLoaderComponentPath(dir)
  if fileExists(dlPath):
    dlNode = parseJson(readFile(dlPath))

  # 3) Compat architecture / formes (sans mutation)
  if meta.hasKey("architecture"):
    validateModelAgainstMeta(m, meta["architecture"])
  if meta.hasKey("parameterOwners"):
    check(meta["parameterOwners"]==checkpointOwners(m),"checkpoint parameter ownership mismatch")
  if opt!=nil and meta.hasKey("parameterTrainable"):
    check(meta["parameterTrainable"]==checkpointTrainable(m),"checkpoint trainable mask mismatch")
  validateTensorsAgainstModel(m, weights)

  var epoch = 0
  var trainNode: JsonNode = nil
  if meta.hasKey("train"):
    trainNode = meta["train"]
    epoch = trainNode["epoch"].getInt()
    if opt != nil and trainNode.hasKey("opt"):
      let oj = trainNode["opt"]
      check(parseOptKind(oj["kind"].getStr()) == opt.kind,
            "kind d'optimiseur incompatible")

  if opt != nil:
    check(trainNode != nil and trainNode.hasKey("opt"), "training optimizer metadata missing")
    check(fileExists(optPath), "optimizer.safetensors missing")
    validateOptStateDict(m, opt, optTensors)

  if sched != nil and trainNode != nil and trainNode.hasKey("sched"):
    let sj = trainNode["sched"]
    check(parseSchedKind(sj["kind"].getStr()) == sched.kind,
          "kind d'ordonnanceur incompatible")

  if execCtx != nil and rngCtxNode != nil:
    check(rngCtxNode.hasKey("format"), "rng.ctx: format manquant")
  if dl != nil and dlNode != nil:
    validateDataLoaderJson(dl, dlNode)
  elif dl != nil and trainNode != nil and trainNode.hasKey("batchIndex"):
    let bi = trainNode["batchIndex"]
    check(bi.kind == JInt and bi.getBiggestInt() >= 0 and
          bi.getBiggestInt() <= BiggestInt(dl.numBatches), "invalid batchIndex")

  # 4) Snapshots pour rollback
  let paramSnap = snapshotModelParams(m)
  let bufSnap = snapshotModelBuffers(m)
  var optSnap: CheckpointOptSnap
  var hadOptSnap = false
  if opt != nil:
    optSnap = snapshotCheckpointOpt(opt)
    hadOptSnap = true
  var schedSnap: JsonNode = nil
  if sched != nil:
    schedSnap = %*{
      "baseLr": sched.baseLr, "stepSize": sched.stepSize, "gamma": sched.gamma,
      "tMax": sched.tMax, "warmup": sched.warmup, "etaMin": sched.etaMin,
      "lastStep": sched.lastStep
    }
  let rngTarget = if rng != nil: rng else: globalRng()
  let rngSnap = snapshotRng(rngTarget)
  var ctxRngSnap: JsonNode = nil
  if execCtx != nil:
    ctxRngSnap = saveRngState(execCtx)
  var dlSnap: JsonNode = nil
  if dl != nil:
    dlSnap = dataLoaderToJson(dl, dl.cursor)

  # 5) Apply — rollback on failure. Transactional component decoders do not
  # need to be restored if they never committed.
  var ctxApplied = false
  var dlApplied = false
  try:
    applyTensorsToModel(m, weights)
    if opt != nil and trainNode != nil and trainNode.hasKey("opt"):
      let oj = trainNode["opt"]
      opt.lr = Scalar(oj["lr"].getFloat())
      opt.momentum = Scalar(oj["momentum"].getFloat())
      opt.beta1 = Scalar(oj["beta1"].getFloat())
      opt.beta2 = Scalar(oj["beta2"].getFloat())
      opt.eps = Scalar(oj["eps"].getFloat())
      opt.wd = Scalar(oj["wd"].getFloat())
      opt.t = oj["t"].getInt()
      if fileExists(optPath):
        loadOptStateDict(opt, optTensors)
    if sched != nil and trainNode != nil and trainNode.hasKey("sched"):
      let sj = trainNode["sched"]
      sched.baseLr = Scalar(sj["baseLr"].getFloat())
      sched.stepSize = sj["stepSize"].getInt()
      sched.gamma = Scalar(sj["gamma"].getFloat())
      sched.tMax = sj["tMax"].getInt()
      sched.warmup = sj["warmup"].getInt()
      sched.etaMin = Scalar(sj["etaMin"].getFloat())
      sched.lastStep = sj["lastStep"].getInt()
    if trainNode != nil and trainNode.hasKey("rng"):
      applyRngJson(rngTarget, trainNode["rng"])
    if execCtx != nil and rngCtxNode != nil:
      loadRngState(execCtx, rngCtxNode)
      ctxApplied = true
    if dl != nil and dlNode != nil:
      discard applyDataLoaderJson(dl, dlNode)
      dlApplied = true
    elif dl != nil and trainNode != nil and trainNode.hasKey("batchIndex"):
      dl.cursor = trainNode["batchIndex"].getInt()
      dlApplied = true
  except CatchableError:
    restoreModelParams(m, paramSnap)
    restoreModelBuffers(m, bufSnap)
    if hadOptSnap: restoreCheckpointOpt(opt, optSnap)
    if sched != nil and schedSnap != nil:
      sched.baseLr = Scalar(schedSnap["baseLr"].getFloat())
      sched.stepSize = schedSnap["stepSize"].getInt()
      sched.gamma = Scalar(schedSnap["gamma"].getFloat())
      sched.tMax = schedSnap["tMax"].getInt()
      sched.warmup = schedSnap["warmup"].getInt()
      sched.etaMin = Scalar(schedSnap["etaMin"].getFloat())
      sched.lastStep = schedSnap["lastStep"].getInt()
    if rngSnap != nil and rngSnap.kind != JNull:
      applyRngJson(rngTarget, rngSnap)
    if ctxApplied and ctxRngSnap != nil:
      loadRngState(execCtx, ctxRngSnap)
    if dlApplied and dlSnap != nil:
      discard applyDataLoaderJson(dl, dlSnap)
    raise

  result = epoch

# --------------------------------------------------------------------------- v1 legacy (migration lecture)
proc loadModelV1(m: Model, path: string) =
  ## Charge v1 : valide meta + tenseurs **puis** mute.
  let tensors = loadF32(path)
  let metaPath = path & ".meta.json"
  if fileExists(metaPath):
    let meta = parseJson(readFile(metaPath))
    check(meta["format"].getStr() == "nimml-model-v1", "format de checkpoint")
    validateModelAgainstMeta(m, meta)
  validateTensorsAgainstModel(m, tensors)
  let snap = snapshotModelParams(m)
  try:
    applyTensorsToModel(m, tensors)
  except CatchableError:
    restoreModelParams(m, snap)
    raise

proc loadTrainStateV1(m: Model, opt: Optimizer, path: string,
                      sched: Scheduler, rng: Rng): int =
  ## Valide tout le bundle v1 avant toute mutation (corrige l'ancien ordre).
  check(opt != nil, "optimiseur requis")
  let metaPath = path & ".train.json"
  check(fileExists(metaPath), "métadonnée d'entraînement manquante")
  let meta = parseJson(readFile(metaPath))
  check(meta["format"].getStr() == "nimml-train-v1", "format train state")
  let oj = meta["opt"]
  check(parseOptKind(oj["kind"].getStr()) == opt.kind, "kind d'optimiseur incompatible")
  let optPath = path & ".opt.safetensors"
  check(fileExists(optPath), "sidecar optimiseur manquant")
  let optTensors = loadF32(optPath)
  let weightTensors = loadF32(path)
  let modelMetaPath = path & ".meta.json"
  if fileExists(modelMetaPath):
    validateModelAgainstMeta(m, parseJson(readFile(modelMetaPath)))
  validateTensorsAgainstModel(m, weightTensors)
  validateOptStateDict(m, opt, optTensors)
  if sched != nil and meta.hasKey("sched"):
    check(parseSchedKind(meta["sched"]["kind"].getStr()) == sched.kind,
          "kind d'ordonnanceur incompatible")

  let paramSnap = snapshotModelParams(m)
  let bufSnap = snapshotModelBuffers(m)
  let optSnap = snapshotCheckpointOpt(opt)
  var schedSnap: JsonNode = nil
  if sched != nil:
    schedSnap = %*{
      "baseLr": sched.baseLr, "stepSize": sched.stepSize, "gamma": sched.gamma,
      "tMax": sched.tMax, "warmup": sched.warmup, "etaMin": sched.etaMin,
      "lastStep": sched.lastStep
    }
  let rngTarget = if rng != nil: rng else: globalRng()
  let rngSnap = snapshotRng(rngTarget)
  result = meta["epoch"].getInt()
  try:
    applyTensorsToModel(m, weightTensors)
    opt.lr = Scalar(oj["lr"].getFloat())
    opt.momentum = Scalar(oj["momentum"].getFloat())
    opt.beta1 = Scalar(oj["beta1"].getFloat())
    opt.beta2 = Scalar(oj["beta2"].getFloat())
    opt.eps = Scalar(oj["eps"].getFloat())
    opt.wd = Scalar(oj["wd"].getFloat())
    opt.t = oj["t"].getInt()
    loadOptStateDict(opt, optTensors)
    if sched != nil and meta.hasKey("sched"):
      let sj = meta["sched"]
      sched.baseLr = Scalar(sj["baseLr"].getFloat())
      sched.stepSize = sj["stepSize"].getInt()
      sched.gamma = Scalar(sj["gamma"].getFloat())
      sched.tMax = sj["tMax"].getInt()
      sched.warmup = sj["warmup"].getInt()
      sched.etaMin = Scalar(sj["etaMin"].getFloat())
      sched.lastStep = sj["lastStep"].getInt()
    if meta.hasKey("rng"):
      applyRngJson(rngTarget, meta["rng"])
  except CatchableError:
    restoreModelParams(m, paramSnap)
    restoreModelBuffers(m, bufSnap)
    restoreCheckpointOpt(opt, optSnap)
    if sched != nil and schedSnap != nil:
      sched.baseLr = Scalar(schedSnap["baseLr"].getFloat())
      sched.stepSize = schedSnap["stepSize"].getInt()
      sched.gamma = Scalar(schedSnap["gamma"].getFloat())
      sched.tMax = schedSnap["tMax"].getInt()
      sched.warmup = schedSnap["warmup"].getInt()
      sched.etaMin = Scalar(schedSnap["etaMin"].getFloat())
      sched.lastStep = schedSnap["lastStep"].getInt()
    if rngSnap != nil and rngSnap.kind != JNull:
      applyRngJson(rngTarget, rngSnap)
    raise

# --------------------------------------------------------------------------- public API
proc saveModel*(m: Model, path: string) =
  ## Poids seuls. Écrit aussi un checkpoint v2 atomique voisin (`*.nimmlckpt`).
  ## Conserve `path` + `path.meta.json` pour interop SafeTensors / tests legacy.
  let tensors = modelStateDict(m)
  let parent = parentDir(path)
  if parent.len > 0: createDir(parent)
  let tmp = path & ".tmp-" & $getTime().toUnix
  saveF32(tmp, tensors)
  fsyncPath(tmp)
  moveFile(tmp, path)
  writeFileAtomic(path & ".meta.json", modelMetaJson(m))
  var opts = defaultSaveOpts()
  opts.weightsOnly = true
  opts.includeOptimizer = false
  opts.includeRng = false
  opts.includeScheduler = false
  writeCheckpointV2(m, nil, path, 0, nil, nil, opts)

proc loadModel*(m: Model, path: string) =
  ## Charge les poids dans un modèle **déjà construit** de structure compatible.
  ## Préfère v2 (`*.nimmlckpt`) si présent ; sinon migration v1.
  let v2 = checkpointDirFor(path)
  if dirExists(v2) or dirExists(v2 & ".old"):
    let dir = resolveCheckpointDir(v2)
    discard loadCheckpointV2(m, nil, dir, nil, nil, defaultLoadOpts())
  else:
    loadModelV1(m, path)

proc loadModel*(path: string): Model =
  ## Rebuild automatique depuis le descripteur d'architecture + charge les poids.
  ## Échoue proprement si le kind est inconnu / non reconstructible.
  let v2 = checkpointDirFor(path)
  check(dirExists(v2) or dirExists(v2 & ".old"),
        "loadModel(path) exige un checkpoint v2 avec descripteur")
  let dir = resolveCheckpointDir(v2)
  let meta = parseJson(readFile(dir / ManifestName))
  check(meta.hasKey("architecture"), "descripteur d'architecture manquant")
  result = rebuildFromDesc(meta["architecture"])
  discard loadCheckpointV2(result, nil, dir, nil, nil, defaultLoadOpts())

proc saveTrainState*(m: Model, opt: Optimizer, path: string,
                     epoch = 0, sched: Scheduler = nil, rng: Rng = nil,
                     execCtx: ExecutionContext = nil,
                     dl: DataLoader = nil, batchIndex = 0) =
  ## Sauvegarde poids (+ buffers BN) + optimiseur + époque + ordonnanceur +
  ## RNG process (+ `execCtx` → `components/rngs.json`, `dl` → dataloader).
  doAssert opt != nil
  writeCheckpointV2(m, opt, path, epoch, sched, rng, defaultSaveOpts(),
                    execCtx, dl, batchIndex)

proc loadTrainState*(m: Model, opt: Optimizer, path: string,
                     sched: Scheduler = nil, rng: Rng = nil,
                     execCtx: ExecutionContext = nil,
                     dl: DataLoader = nil): int =
  ## Restaure poids (+ buffers) + optimiseur (+ ordonnanceur / RNG / ctx / DL).
  ## Retourne l'époque. Aucune mutation avant validation complète (v1 et v2).
  doAssert opt != nil
  let v2 = checkpointDirFor(path)
  if dirExists(v2) or dirExists(v2 & ".old"):
    let dir = resolveCheckpointDir(v2)
    result = loadCheckpointV2(m, opt, dir, sched, rng, defaultLoadOpts(),
                              execCtx, dl)
  else:
    result = loadTrainStateV1(m, opt, path, sched, rng)

proc isCheckpointV2*(path: string): bool =
  let d = checkpointDirFor(path)
  dirExists(d) and fileExists(d / ManifestName)
