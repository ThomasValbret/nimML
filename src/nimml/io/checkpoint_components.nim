## Composants stateful des checkpoints v2 (buffers BN, RNG ctx, DataLoader).
## Clés tenseurs legacy `layer{i}…` jusqu'à merge Parameter.stableKey (#40).
## Accès Tensor via API publique (`basePtr` / `copyInto`) — pas de `.buf`.
import std/[tables, json, strutils, os]
import ../core/[alloc, tensor]
import ../nn/model
import ../nn/layer
import ../nn/layers/batch_norm
import ../nn/layers/fusions
import ../nn/architectures/cnn/blocks
import ../data/[rng, dataloader]
import ../runtime/execution_context

const
  ComponentsDir* = "components"
  RngsFile* = "rngs.json"
  DataLoaderFile* = "dataloader.json"
  DataLoaderFormat* = "nimml-dataloader-v1"

proc checkComp*(ok: bool, msg: string) =
  if not ok: raise newException(ValueError, msg)

# --------------------------------------------------------------------------- BN buffers
proc putBnBuffers(into: var Table[string, Tensor]; prefix: string;
                  mean, variance: Tensor) =
  if mean != nil:
    into[prefix & ".runningMean"] = mean
  if variance != nil:
    into[prefix & ".runningVar"] = variance

proc collectBuffersFromLayer*(l: Layer; prefix: string;
                              into: var Table[string, Tensor]) =
  if l of BatchNorm1DLayer:
    let b = BatchNorm1DLayer(l)
    putBnBuffers(into, prefix, b.runningMean, b.runningVar)
  elif l of BatchNorm2DLayer:
    let b = BatchNorm2DLayer(l)
    putBnBuffers(into, prefix, b.runningMean, b.runningVar)
  elif l of NormActLayer:
    collectBuffersFromLayer(NormActLayer(l).bn, prefix & ".bn", into)
  elif l of ResidualConvBlock:
    collectBuffersFromLayer(ResidualConvBlock(l).bn2, prefix & ".bn2", into)
  elif l of TinyVisionCnn:
    let t = TinyVisionCnn(l)
    collectBuffersFromLayer(t.block1, prefix & ".block1", into)
    collectBuffersFromLayer(t.block2, prefix & ".block2", into)

proc modelBufferDict*(m: Model): Table[string, Tensor] =
  result = initTable[string, Tensor]()
  for li, l in m.layers:
    collectBuffersFromLayer(l, "layer" & $li, result)

proc isBufferKey*(key: string): bool =
  key.endsWith(".runningMean") or key.endsWith(".runningVar")

proc applyBufferKey(l: Layer; suffix: string; t: Tensor) =
  ## `suffix` = chemin relatif sous le préfixe layer (ex. `runningMean`, `bn.runningMean`).
  if suffix == "runningMean" or suffix == "runningVar":
    if l of BatchNorm1DLayer:
      let b = BatchNorm1DLayer(l)
      if suffix == "runningMean": b.runningMean.copyInto(t)
      else: b.runningVar.copyInto(t)
      return
    if l of BatchNorm2DLayer:
      let b = BatchNorm2DLayer(l)
      if suffix == "runningMean": b.runningMean.copyInto(t)
      else: b.runningVar.copyInto(t)
      return
  if suffix.startsWith("bn.") and l of NormActLayer:
    applyBufferKey(NormActLayer(l).bn, suffix[3..^1], t)
    return
  if suffix.startsWith("bn2.") and l of ResidualConvBlock:
    applyBufferKey(ResidualConvBlock(l).bn2, suffix[4..^1], t)
    return
  if suffix.startsWith("block1.") and l of TinyVisionCnn:
    applyBufferKey(TinyVisionCnn(l).block1, suffix[7..^1], t)
    return
  if suffix.startsWith("block2.") and l of TinyVisionCnn:
    applyBufferKey(TinyVisionCnn(l).block2, suffix[7..^1], t)
    return
  raise newException(ValueError, "buffer inconnu: " & suffix)

proc validateBuffersAgainstModel*(m: Model; tensors: Table[string, Tensor]) =
  let expected = modelBufferDict(m)
  for key, t in expected.pairs:
    if not tensors.hasKey(key): continue  # compat anciens ckpt
    checkComp(tensors[key].shape == t.shape, "forme buffer incompatible " & key)

proc applyBuffersToModel*(m: Model; tensors: Table[string, Tensor]) =
  let expected = modelBufferDict(m)
  for key in expected.keys:
    if not tensors.hasKey(key): continue
    let prefix = "layer"
    checkComp(key.startsWith(prefix), "clé buffer invalide " & key)
    let rest = key[prefix.len..^1]
    let dot = rest.find('.')
    checkComp(dot > 0, "clé buffer invalide " & key)
    let li = parseInt(rest[0..<dot])
    checkComp(li >= 0 and li < m.layers.len, "index couche buffer hors bornes")
    let suffix = rest[(dot+1)..^1]
    checkComp(tensors[key].shape == expected[key].shape,
              "forme buffer incompatible " & key)
    applyBufferKey(m.layers[li], suffix, tensors[key])

proc snapshotModelBuffers*(m: Model): Table[string, Tensor] =
  result = initTable[string, Tensor]()
  for k, t in modelBufferDict(m).pairs:
    var c = empty(t.shape)
    c.copyInto(t)
    result[k] = c

proc restoreModelBuffers*(m: Model; snap: Table[string, Tensor]) =
  applyBuffersToModel(m, snap)

# --------------------------------------------------------------------------- DataLoader
proc dataLoaderToJson*(dl: DataLoader; batchIndex: int): JsonNode =
  var idx = newJArray()
  for i in dl.indices: idx.add(%i)
  result = %*{
    "format": DataLoaderFormat,
    "epoch": dl.epoch,
    "batchIndex": batchIndex,
    "shuffle": dl.shuffle,
    "dropLast": dl.dropLast,
    "batchSize": dl.batchSize,
    "indices": idx,
    "rng": rngToJson(dl.rng),
    "fillSlot": dl.fillSlot
  }

proc applyDataLoaderJson*(dl: DataLoader; node: JsonNode): int =
  ## Restaure indices / RNG / epoch ; retourne batchIndex pour reprise.
  checkComp(node != nil and node.kind == JObject, "dataloader JSON invalide")
  checkComp(node.hasKey("format") and node["format"].getStr() == DataLoaderFormat,
            "format dataloader attendu " & DataLoaderFormat)
  checkComp(node["batchSize"].getInt() == dl.batchSize, "batchSize DataLoader incompatible")
  checkComp(node["shuffle"].getBool() == dl.shuffle, "shuffle DataLoader incompatible")
  checkComp(node["dropLast"].getBool() == dl.dropLast, "dropLast DataLoader incompatible")
  let idxNode = node["indices"]
  checkComp(idxNode.kind == JArray and idxNode.len == dl.ds.n,
            "indices DataLoader incompatibles")
  stopPrefetch(dl)
  dl.epoch = node["epoch"].getInt()
  dl.fillSlot = if node.hasKey("fillSlot"): node["fillSlot"].getInt() else: 0
  dl.indices.setLen(idxNode.len)
  for i in 0..<idxNode.len:
    dl.indices[i] = idxNode[i].getInt()
  if node.hasKey("rng"):
    rngFromJson(dl.rng, node["rng"])
  dl.cursor = node["batchIndex"].getInt()
  result = dl.cursor

# --------------------------------------------------------------------------- ExecutionContext RNG
proc rngsComponentPath*(stagingOrDir: string): string =
  stagingOrDir / ComponentsDir / RngsFile

proc dataLoaderComponentPath*(stagingOrDir: string): string =
  stagingOrDir / ComponentsDir / DataLoaderFile

export execution_context.saveRngState, execution_context.loadRngState
export rng.rngToJson, rng.rngFromJson
