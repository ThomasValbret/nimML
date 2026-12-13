## Sauvegarde / chargement générique d'un Sequential (poids + état d'entraînement).
## Format modèle : SafeTensors F32 + métadonnée de structure (`nimml-model-v1`).
## Format reprise : sidecars optimiseur / RNG / époque / ordonnanceur (`nimml-train-v1`).
import std/[tables, json, os, strutils]
import ../core/[alloc, tensor]
import ../nn/model
import ../optim/[optimizer, schedulers]
import ../data/rng
import ./safetensors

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

proc modelStateDict*(m: Model): Table[string, Tensor] =
  result = initTable[string, Tensor]()
  for li, l in m.layers:
    for pi, p in l.params:
      if p != nil:
        result["layer" & $li & ".p" & $pi] = p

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

proc check*(ok: bool, msg: string) =
  if not ok: raise newException(ValueError, msg)

proc saveModel*(m: Model, path: string) =
  ## Écrit `path` (poids SafeTensors F32) et `path.meta.json`.
  let tensors = modelStateDict(m)
  saveF32(path, tensors)
  writeFile(path & ".meta.json", modelMetaJson(m))

proc loadModel*(m: Model, path: string) =
  ## Charge les poids dans un modèle **déjà construit** de structure compatible.
  let tensors = loadF32(path)
  let metaPath = path & ".meta.json"
  if fileExists(metaPath):
    let meta = parseJson(readFile(metaPath))
    check(meta["format"].getStr() == "nimml-model-v1", "format de checkpoint")
    check(meta["nLayers"].getInt() == m.layers.len, "nombre de couches incompatible")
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
  for li, l in m.layers:
    for pi, p in l.params:
      if p == nil: continue
      let key = "layer" & $li & ".p" & $pi
      check(tensors.hasKey(key), "tenseur manquant " & key)
      check(tensors[key].shape == p.shape, "forme incompatible " & key)
  for li, l in m.layers:
    for pi, p in l.params:
      if p == nil: continue
      p.copyInto(tensors["layer" & $li & ".p" & $pi])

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

proc saveTrainState*(m: Model, opt: Optimizer, path: string,
                     epoch = 0, sched: Scheduler = nil, rng: Rng = nil) =
  ## Sauvegarde poids + état optimiseur + époque + ordonnanceur + RNG pour reprise.
  doAssert opt != nil
  saveModel(m, path)
  let optPath = path & ".opt.safetensors"
  saveF32(optPath, optStateDict(opt))
  var meta = %*{
    "format": "nimml-train-v1",
    "epoch": epoch,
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
  if sched != nil:
    meta["sched"] = %*{
      "kind": schedKindName(sched.kind),
      "baseLr": sched.baseLr,
      "stepSize": sched.stepSize,
      "gamma": sched.gamma,
      "tMax": sched.tMax,
      "warmup": sched.warmup,
      "etaMin": sched.etaMin,
      "lastStep": sched.lastStep
    }
  let r = if rng != nil: rng else: globalRng()
  meta["rng"] = %*{
    "state": $r.st.state,
    "inc": $r.st.inc,
    "spareGauss": r.spareGauss,
    "hasSpareGauss": r.hasSpareGauss
  }
  writeFile(path & ".train.json", $meta)

proc loadTrainState*(m: Model, opt: Optimizer, path: string,
                     sched: Scheduler = nil, rng: Rng = nil): int =
  ## Restaure poids + optimiseur (+ ordonnanceur / RNG si fournis). Retourne l'époque.
  doAssert opt != nil
  loadModel(m, path)
  let metaPath = path & ".train.json"
  check(fileExists(metaPath), "métadonnée d'entraînement manquante")
  let meta = parseJson(readFile(metaPath))
  check(meta["format"].getStr() == "nimml-train-v1", "format train state")
  result = meta["epoch"].getInt()
  let oj = meta["opt"]
  check(parseOptKind(oj["kind"].getStr()) == opt.kind, "kind d'optimiseur incompatible")
  opt.lr = Scalar(oj["lr"].getFloat())
  opt.momentum = Scalar(oj["momentum"].getFloat())
  opt.beta1 = Scalar(oj["beta1"].getFloat())
  opt.beta2 = Scalar(oj["beta2"].getFloat())
  opt.eps = Scalar(oj["eps"].getFloat())
  opt.wd = Scalar(oj["wd"].getFloat())
  opt.t = oj["t"].getInt()
  let optPath = path & ".opt.safetensors"
  check(fileExists(optPath), "sidecar optimiseur manquant")
  loadOptStateDict(opt, loadF32(optPath))
  if sched != nil and meta.hasKey("sched"):
    let sj = meta["sched"]
    check(parseSchedKind(sj["kind"].getStr()) == sched.kind, "kind d'ordonnanceur incompatible")
    sched.baseLr = Scalar(sj["baseLr"].getFloat())
    sched.stepSize = sj["stepSize"].getInt()
    sched.gamma = Scalar(sj["gamma"].getFloat())
    sched.tMax = sj["tMax"].getInt()
    sched.warmup = sj["warmup"].getInt()
    sched.etaMin = Scalar(sj["etaMin"].getFloat())
    sched.lastStep = sj["lastStep"].getInt()
  if meta.hasKey("rng"):
    let rj = meta["rng"]
    let r = if rng != nil: rng else: globalRng()
    r.st.state = uint64(parseBiggestUInt(rj["state"].getStr()))
    r.st.inc = uint64(parseBiggestUInt(rj["inc"].getStr()))
    r.spareGauss = Scalar(rj["spareGauss"].getFloat())
    r.hasSpareGauss = rj["hasSpareGauss"].getBool()
