## Generic Sequential model save/load (SafeTensors F32 + light structure metadata).
import std/[tables, json, os]
import ../core/tensor
import ../nn/model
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
  ## Writes `path` (SafeTensors F32 weights) and `path.meta.json` sidecar.
  let tensors = modelStateDict(m)
  saveF32(path, tensors)
  writeFile(path & ".meta.json", modelMetaJson(m))

proc loadModel*(m: Model, path: string) =
  ## Loads weights into an **already built** model of matching structure.
  let tensors = loadF32(path)
  let metaPath = path & ".meta.json"
  if fileExists(metaPath):
    let meta = parseJson(readFile(metaPath))
    check(meta["format"].getStr() == "nimml-model-v1", "checkpoint format")
    check(meta["nLayers"].getInt() == m.layers.len, "layer count mismatch")
    let layersMeta = meta["layers"]
    for li, l in m.layers:
      let expected = layersMeta[li]["nParams"].getInt()
      check(expected == l.params.len, "param count mismatch at layer " & $li)
      for pi, p in l.params:
        if p == nil: continue
        let shNode = layersMeta[li]["shapes"][pi]
        check(shNode.len == p.shape.len, "rank mismatch")
        for d in 0..<p.shape.len:
          check(shNode[d].getInt() == p.shape[d], "shape mismatch")
  for li, l in m.layers:
    for pi, p in l.params:
      if p == nil: continue
      let key = "layer" & $li & ".p" & $pi
      check(tensors.hasKey(key), "missing tensor " & key)
      check(tensors[key].shape == p.shape, "shape mismatch " & key)
  for li, l in m.layers:
    for pi, p in l.params:
      if p == nil: continue
      p.copyInto(tensors["layer" & $li & ".p" & $pi])
