## Descripteur d'architecture sérialisable → rebuild automatique.
## Kinds supportés : sequential (couches lib), mlp, sequenceClassifier,
## tinyVisionCnn, languageModel, graph (model-graph G4).
import std/[json, strutils, sequtils, tables]
import ../core/tensor
import ../nn/[model, layer, graph]
import ../nn/layers/[linear, dense_fused, activation, dropout, batch_norm,
                     recurrent]
import ../nn/architectures/mlp
import ../nn/architectures/rnn
import ../nn/architectures/cnn
import ../nn/architectures/transformer/[blocks, models]
import ../nn/layers/[position, feedforward, sequence_norm, rope, convolution, flatten, sequence_linear, pooling]

proc checkArch(ok: bool, msg: string) =
  if not ok: raise newException(ValueError, msg)

proc poolDesc(kind,name: string; kh,kw,sh,sw: int): JsonNode =
  for d in [kh,kw,sh,sw]:
    checkArch(d > 0 and d <= int(high(cint)), "invalid pooling descriptor geometry")
  %*{"type":kind,"kH":kh,"kW":kw,"sH":sh,"sW":sw,"name":name}

proc poolGeometry(node: JsonNode): array[4,int] =
  for i,key in ["kH","kW","sH","sW"]:
    checkArch(node.hasKey(key) and node[key].kind == JInt,
              "pooling descriptor requires integer " & key)
    let value = node[key].getBiggestInt()
    checkArch(value > 0 and value <= int64(high(cint)), "invalid pooling " & key)
    result[i] = int(value)

proc denseActName(a: DenseAct): string =
  case a
  of daNone: "none"
  of daRelu: "relu"
  of daSigmoid: "sigmoid"
  of daTanh: "tanh"

proc parseDenseAct(s: string): DenseAct =
  case s.toLowerAscii
  of "none", "": daNone
  of "relu": daRelu
  of "sigmoid": daSigmoid
  of "tanh": daTanh
  else: raise newException(ValueError, "DenseAct inconnu: " & s)

proc rnnKindName(k: RnnKind): string =
  case k
  of rkRnn: "rnn"
  of rkGru: "gru"
  of rkLstm: "lstm"

proc parseRnnKind(s: string): RnnKind =
  case s.toLowerAscii
  of "rnn": rkRnn
  of "gru": rkGru
  of "lstm": rkLstm
  else: raise newException(ValueError, "RnnKind inconnu: " & s)

proc posKindName(k: PositionKind): string =
  case k
  of pkSinusoidal: "sinusoidal"
  of pkLearned: "learned"
  of pkNone: "none"

proc parsePosKind(s: string): PositionKind =
  case s.toLowerAscii
  of "sinusoidal": pkSinusoidal
  of "learned": pkLearned
  of "none": pkNone
  else: raise newException(ValueError, "PositionKind inconnu: " & s)

proc normKindName(k: SeqNormKind): string =
  case k
  of snLayer: "layer"
  of snRms: "rms"

proc parseNormKind(s: string): SeqNormKind =
  case s.toLowerAscii
  of "layer": snLayer
  of "rms": snRms
  else: raise newException(ValueError, "SeqNormKind inconnu: " & s)

proc ffnKindName(k: FfnKind): string =
  case k
  of ffGelu: "gelu"
  of ffRelu: "relu"
  of ffSwiGlu: "swiglu"
  of ffGeGlu: "geglu"

proc parseFfnKind(s: string): FfnKind =
  case s.toLowerAscii
  of "gelu": ffGelu
  of "relu": ffRelu
  of "swiglu": ffSwiGlu
  of "geglu": ffGeGlu
  else: raise newException(ValueError, "FfnKind inconnu: " & s)

proc cfgToJson(cfg: TransformerConfig): JsonNode =
  if cfg.ffnBackend != fbDense:
    raise newException(ValueError, "MoE architecture serialization is not supported yet")
  %*{
    "d": cfg.d,
    "heads": cfg.heads,
    "kvHeads": cfg.kvHeads,
    "hidden": cfg.hidden,
    "causal": cfg.causal,
    "preNorm": cfg.preNorm,
    "norm": normKindName(cfg.norm),
    "ffn": ffnKindName(cfg.ffn),
    "dropout": cfg.dropout,
    "eps": cfg.eps,
    "ropeBase": cfg.ropeBase,
    "rope": {"base": cfg.rope.base, "layout": $cfg.rope.layout,
              "scaling": $cfg.rope.scaling, "scale": cfg.rope.scale,
              "originalLen": cfg.rope.originalLen,
              "yarnBetaFast": cfg.rope.yarnBetaFast, "yarnBetaSlow": cfg.rope.yarnBetaSlow},
    "window": cfg.window
  }

proc cfgFromJson(n: JsonNode): TransformerConfig =
  result = transformerConfig(
    n["d"].getInt(), n["heads"].getInt(), n["hidden"].getInt(),
    causal = n["causal"].getBool())
  if n.hasKey("kvHeads"): result.kvHeads = n["kvHeads"].getInt()
  if n.hasKey("preNorm"): result.preNorm = n["preNorm"].getBool()
  if n.hasKey("norm"): result.norm = parseNormKind(n["norm"].getStr())
  if n.hasKey("ffn"): result.ffn = parseFfnKind(n["ffn"].getStr())
  if n.hasKey("dropout"): result.dropout = n["dropout"].getFloat()
  if n.hasKey("eps"): result.eps = n["eps"].getFloat()
  if n.hasKey("ropeBase"): result.ropeBase = n["ropeBase"].getFloat()
  if n.hasKey("window"): result.window = n["window"].getInt()
  if n.hasKey("rope"):
    let r = n["rope"]
    let base = r["base"].getFloat()
    if base != 0.0:
      result.rope = ropeConfig(base,
        scaling = parseEnum[RopeScalingKind](r["scaling"].getStr()),
        scale = r["scale"].getFloat(), originalLen = r["originalLen"].getInt(),
        yarnBetaFast = r["yarnBetaFast"].getFloat(), yarnBetaSlow = r["yarnBetaSlow"].getFloat(),
        layout = parseEnum[RopeLayout](r["layout"].getStr()))

proc describeLayer*(l: Layer): JsonNode =
  ## Sérialise une couche connue ; lève si type non supporté.
  if l of DenseLayer:
    let d = DenseLayer(l)
    result = %*{
      "type": "dense",
      "in": d.W.shape[0],
      "out": d.W.shape[1],
      "name": d.name
    }
    if d.densePrecision != dpFloat32: result["precision"] = %($d.densePrecision)
    return
  if l of DenseFusedLayer:
    let d = DenseFusedLayer(l)
    return %*{
      "type": "denseFused",
      "in": d.W.shape[0],
      "out": d.W.shape[1],
      "act": denseActName(d.act),
      "name": d.name
    }
  if l of ConvLayer:
    let c=ConvLayer(l)
    return %*{"type":"convolution","inC":c.inC,"outC":c.outC,
      "kH":c.kH,"kW":c.kW,"sH":c.sH,"sW":c.sW,"pH":c.pH,"pW":c.pW,
      "is1d":c.is1d,"kernel": $c.kernel,"name":c.name}
  if l of FlattenLayer:
    return %*{"type":"flatten","name":l.name}
  if l of MaxPoolLayer:
    let p = MaxPoolLayer(l)
    return poolDesc("maxPool2d",p.name,p.kH,p.kW,p.sH,p.sW)
  if l of AvgPoolLayer:
    let p = AvgPoolLayer(l)
    return poolDesc("avgPool2d",p.name,p.kH,p.kW,p.sH,p.sW)
  if l of SeqLinearLayer and not (l of TiedLmHeadLayer):
    let s=SeqLinearLayer(l)
    return %*{"type":"seqLinear","in":s.inF,"out":s.outF,"name":s.name}
  if l of ActivationLayer:
    let a = ActivationLayer(l)
    checkArch(a.actName.len > 0, "ActivationLayer sans actName")
    return %*{"type": "activation", "act": a.actName, "name": a.name}
  if l of DropoutLayer:
    let d = DropoutLayer(l)
    return %*{"type": "dropout", "p": d.p, "name": d.name}
  if l of BatchNorm1DLayer:
    let b = BatchNorm1DLayer(l)
    return %*{
      "type": "batchNorm1d",
      "numFeatures": b.numFeatures,
      "eps": b.eps,
      "momentum": b.momentum,
      "name": b.name
    }
  if l of BatchNorm2DLayer:
    let b = BatchNorm2DLayer(l)
    return %*{
      "type": "batchNorm2d",
      "numFeatures": b.numFeatures,
      "eps": b.eps,
      "momentum": b.momentum,
      "name": b.name
    }
  if l of RecurrentLayer:
    let r = RecurrentLayer(l)
    return %*{
      "type": "recurrent",
      "kind": rnnKindName(r.kind),
      "in": r.inF,
      "hidden": r.hidden,
      "name": r.name
    }
  if l of TinyVisionCnn:
    let t = TinyVisionCnn(l)
    let inC =
      if t.stem != nil and t.stem.params.len > 0 and t.stem.params[0] != nil:
        # Conv weights [outC, inC, kH, kW]
        t.stem.params[0].shape[1]
      else: 3
    return %*{
      "type": "tinyVisionCnn",
      "inC": inC,
      "nClasses": t.nClasses,
      "inH": t.inH,
      "inW": t.inW,
      "name": t.name
    }
  if l of LanguageModelLayer:
    let lm = LanguageModelLayer(l)
    let bb = lm.backbone
    checkArch(bb != nil, "LanguageModel sans backbone")
    return %*{
      "type": "languageModel",
      "vocab": bb.embedding.vocab,
      "maxLen": bb.position.maxLen,
      "depth": bb.blocks.len,
      "cfg": cfgToJson(bb.cfg),
      "pos": posKindName(bb.position.kind),
      "padId": bb.embedding.padId,
      "tieEmbeddings": lm.tiedEmbeddings,
      "name": lm.name
    }
  raise newException(ValueError,
    "architecture inconnue / couche non sérialisable: " & l.name &
    " (type runtime non supporté par arch_desc)")

proc rebuildLayer*(node: JsonNode): Layer =
  checkArch(node != nil and node.kind == JObject and node.hasKey("type") and
    node["type"].kind == JString, "layer descriptor requires a string type")
  let t = node["type"].getStr()
  let name = if node.hasKey("name"): node["name"].getStr() else: ""
  case t
  of "dense":
    let precision = if node.hasKey("precision"):
      node["precision"].getStr() else: "dpFloat32"
    case precision
    of "dpFloat32": Layer(dense(node["in"].getInt(),node["out"].getInt(),name))
    of "dpFloat16": Layer(denseMixed(node["in"].getInt(),node["out"].getInt(),dpFloat16,name))
    of "dpBFloat16": Layer(denseMixed(node["in"].getInt(),node["out"].getInt(),dpBFloat16,name))
    else: raise newException(ValueError,"unknown Dense precision: " & precision)
  of "denseFused":
    let act = if node.hasKey("act"): parseDenseAct(node["act"].getStr()) else: daRelu
    Layer(denseFused(node["in"].getInt(), node["out"].getInt(), act, name))
  of "convolution":
    var kernel=ckAuto
    var found=false
    for k in ConvKernel:
      if $k==node["kernel"].getStr(): kernel=k; found=true
    checkArch(found,"unknown convolution kernel")
    if node["is1d"].getBool():
      checkArch(node["kH"].getInt()==1 and node["sH"].getInt()==1 and node["pH"].getInt()==0,
        "invalid Conv1D descriptor")
      Layer(conv1d(node["inC"].getInt(),node["outC"].getInt(),node["kW"].getInt(),
        node["sW"].getInt(),node["pW"].getInt(),name,kernel))
    else:
      Layer(conv2d(node["inC"].getInt(),node["outC"].getInt(),node["kH"].getInt(),
        node["kW"].getInt(),node["sH"].getInt(),node["sW"].getInt(),
        node["pH"].getInt(),node["pW"].getInt(),name,kernel))
  of "flatten": Layer(flatten(name))
  of "maxPool2d", "avgPool2d":
    let p = poolGeometry(node)
    if t == "maxPool2d": Layer(maxPool2d(p[0],p[1],p[2],p[3],name))
    else: Layer(avgPool2d(p[0],p[1],p[2],p[3],name))
  of "seqLinear": Layer(seqLinear(node["in"].getInt(),node["out"].getInt(),name))
  of "activation":
    Layer(activationLayer(node["act"].getStr(), name))
  of "dropout":
    Layer(dropoutLayer(float32(node["p"].getFloat()), name))
  of "batchNorm1d":
    Layer(batchNorm1d(node["numFeatures"].getInt(),
                      node["eps"].getFloat(), node["momentum"].getFloat(), name))
  of "batchNorm2d":
    Layer(batchNorm2d(node["numFeatures"].getInt(),
                      node["eps"].getFloat(), node["momentum"].getFloat(), name))
  of "recurrent":
    let k = parseRnnKind(node["kind"].getStr())
    let inF = node["in"].getInt()
    let h = node["hidden"].getInt()
    case k
    of rkRnn: Layer(rnnLayer(inF, h, if name.len > 0: name else: "rnn"))
    of rkGru: Layer(gruLayer(inF, h, if name.len > 0: name else: "gru"))
    of rkLstm: Layer(lstmLayer(inF, h, if name.len > 0: name else: "lstm"))
  of "tinyVisionCnn":
    Layer(tinyVisionCnn(node["inC"].getInt(), node["nClasses"].getInt(),
                        node["inH"].getInt(), node["inW"].getInt(),
                        name = if name.len > 0: name else: "tinyVision"))
  of "languageModel":
    let cfg = cfgFromJson(node["cfg"])
    let pos = if node.hasKey("pos"): parsePosKind(node["pos"].getStr()) else: pkLearned
    let pad = if node.hasKey("padId"): node["padId"].getInt() else: -1
    let tie = node.hasKey("tieEmbeddings") and node["tieEmbeddings"].getBool()
    Layer(languageModel(node["vocab"].getInt(), node["maxLen"].getInt(),
                        node["depth"].getInt(), cfg, pos, pad, tie))
  else:
    raise newException(ValueError, "type de couche inconnu: " & t)

proc graphLayerDescId(m: Model; layer: Layer): string =
  ## Id référencé par `nodes[].layer` — aligné sur le layerPath ACK.
  graphLayerStablePath(m, layer)

proc describeGraph(m: Model): JsonNode =
  let g = m.graph
  checkArch(g != nil, "describeGraph: pas de graphe")
  var layerIdByIndex = newSeq[string](g.uniqueLayers.len)
  var layers = newJArray()
  var denseOwners=initTable[ParameterId,string]()
  for i, layer in g.uniqueLayers:
    let id = graphLayerDescId(m, layer)
    layerIdByIndex[i] = id
    var node = describeLayer(layer)
    node["id"] = %id
    node["name"] = %id ## align rebuild Layer.name with stable path id
    if layer of DenseLayer:
      let d=DenseLayer(layer)
      if d.pW!=nil and d.pB!=nil:
        if denseOwners.hasKey(d.pW.id):
          node["denseWeightOwner"] = %denseOwners[d.pW.id]
        else: denseOwners[d.pW.id]=id
        if not d.pW.trainable or not d.pB.trainable:
          node["denseTrainable"] = %*[d.pW.trainable,d.pB.trainable]
    layers.add(node)

  proc layerIdOf(layer: Layer): string =
    for i, u in g.uniqueLayers:
      if u == layer: return layerIdByIndex[i]
    raise newException(ValueError, "couche absente de uniqueLayers")

  var inputs = newJArray()
  for id in g.inputs:
    var j = %*{"name":g.nodes[id].name}
    if g.nodes[id].shapeHint.len>0: j["shape"] = %g.nodes[id].shapeHint
    inputs.add(j)

  var nodes = newJArray()
  for id in g.order:
    let n = g.nodes[id]
    if n.kind in {nkInput, nkOutput}: continue
    var preds = newJArray()
    for p in n.preds:
      preds.add(%*[g.nodes[p.node].name, p.port])
    var j = newJObject()
    j["id"] = %n.name
    case n.kind
    of nkLayer:
      j["op"] = %"layer"
      j["layer"] = %layerIdOf(n.layer)
      j["inputs"] = preds
    of nkAdd:
      j["op"] = %"add"
      j["inputs"] = preds
    of nkMul:
      j["op"] = %"mul"
      j["inputs"] = preds
    of nkConcat:
      j["op"] = %"concat"
      j["axis"] = %n.axis
      j["inputs"] = preds
    else:
      discard
    if n.shapeHint.len>0: j["shape"] = %n.shapeHint
    nodes.add(j)

  var outputs = newJArray()
  for id in g.outputs:
    let n = g.nodes[id]
    let src = n.preds[0]
    outputs.add(%*{
      "name": n.name,
      "from": [g.nodes[src.node].name, src.port]
    })

  result = %*{
    "kind": "graph",
    "graphSchema": 1,
    "name": m.name,
    "inputs": inputs,
    "outputs": outputs,
    "layers": layers,
    "nodes": nodes
  }

proc rebuildGraph(arch: JsonNode): Model =
  checkArch(arch.hasKey("inputs") and arch.hasKey("outputs") and
            arch.hasKey("layers") and arch.hasKey("nodes"),
            "graph: champs inputs/outputs/layers/nodes requis")
  let schema =
    if arch.hasKey("graphSchema"): arch["graphSchema"].getInt() else: 1
  checkArch(schema == 1, "graph: graphSchema non supporté (" & $schema & ")")

  var layersById = initTable[string, Layer]()
  for node in arch["layers"]:
    checkArch(node.hasKey("id"), "graph layers[]: id manquant")
    let id = node["id"].getStr()
    checkArch(not layersById.hasKey(id), "graph: layer id dupliqué '" & id & "'")
    layersById[id] = rebuildLayer(node)
    if node.hasKey("denseWeightOwner"):
      let owner=node["denseWeightOwner"].getStr()
      checkArch(owner!=id and layersById.hasKey(owner),"graph: invalid Dense weight owner")
      checkArch(layersById[id] of DenseLayer and layersById[owner] of DenseLayer,
        "graph: Dense tie requires Dense layers")
      tieDenseWeight(DenseLayer(layersById[id]),DenseLayer(layersById[owner]))
    if node.hasKey("denseTrainable"):
      let mask=node["denseTrainable"]
      checkArch(layersById[id] of DenseLayer and mask.kind==JArray and mask.len==2 and
        mask[0].kind==JBool and mask[1].kind==JBool,"graph: invalid Dense trainable mask")
      let d=DenseLayer(layersById[id])
      if node.hasKey("denseWeightOwner"):
        checkArch(d.pW.trainable==mask[0].getBool(),"graph: conflicting tied freeze mask")
      else: setParameterTrainable(d.pW,mask[0].getBool())
      setParameterTrainable(d.pB,mask[1].getBool())

  proc shapeHint(j:JsonNode):seq[int] =
    if j.hasKey("shape"):
      checkArch(j["shape"].kind==JArray,"graph: invalid shape hint")
      for dim in j["shape"]:
        checkArch(dim.kind==JInt and dim.getInt()>=0,"graph: invalid shape dimension")
        result.add(dim.getInt())

  let gname = if arch.hasKey("name"): arch["name"].getStr() else: "Graph"
  let g = graph(gname)
  var ports = initTable[string, PortRef]()
  for inp in arch["inputs"]:
    let name = inp["name"].getStr()
    ports[name] = g.input(name,shapeHint(inp))

  proc readPreds(node: JsonNode): seq[PortRef] =
    checkArch(node.hasKey("inputs"), "graph node: inputs manquant")
    for edge in node["inputs"]:
      checkArch(edge.kind == JArray and edge.len == 2,
                "graph: edge attend [nodeId, port]")
      let src = edge[0].getStr()
      checkArch(ports.hasKey(src), "graph: port source inconnu '" & src & "'")
      checkArch(edge[1].getStr()==ports[src].port,"graph: unknown source port")
      result.add(ports[src])

  for node in arch["nodes"]:
    let id = node["id"].getStr()
    let op = node["op"].getStr()
    case op
    of "layer":
      let lid = node["layer"].getStr()
      checkArch(layersById.hasKey(lid), "graph: layer id inconnu '" & lid & "'")
      let preds = readPreds(node)
      checkArch(preds.len == 1, "graph layer: 1 entrée attendue")
      ports[id] = g.node(layersById[lid], preds[0], name = id)
    of "add":
      let preds = readPreds(node)
      checkArch(preds.len == 2, "graph add: 2 entrées")
      ports[id] = g.add(preds[0], preds[1], name = id)
    of "mul":
      let preds = readPreds(node)
      checkArch(preds.len == 2, "graph mul: 2 entrées")
      ports[id] = g.mul(preds[0], preds[1], name = id)
    of "concat":
      let preds = readPreds(node)
      let axis = if node.hasKey("axis"): node["axis"].getInt() else: 0
      ports[id] = g.concat(preds, axis, name = id)
    else:
      raise newException(ValueError, "graph op inconnu: " & op)
    setGraphShapeHint(g,ports[id],shapeHint(node))

  for o in arch["outputs"]:
    let name = o["name"].getStr()
    checkArch(o.hasKey("from") and o["from"].kind == JArray and o["from"].len == 2,
              "graph output: from [nodeId, port] requis")
    let src = o["from"][0].getStr()
    checkArch(ports.hasKey(src), "graph output: source inconnue '" & src & "'")
    checkArch(o["from"][1].getStr()==ports[src].port,"graph output: unknown source port")
    discard g.output(ports[src], name = name)

  result = build(g)
  # Preserve checkpoint flat slot order even when topological node order differs.
  checkArch(result.layers.len==layersById.len,"graph: unused layer declaration")
  var ordered:seq[Layer]
  for node in arch["layers"]:
    let l=layersById[node["id"].getStr()]
    checkArch(l in result.layers,"graph: unused layer declaration")
    ordered.add(l)
  result.layers=ordered
  result.graph.uniqueLayers=ordered

proc architectureDesc*(m: Model): JsonNode =
  ## Descripteur suffisant pour `rebuildFromDesc`.
  checkArch(m != nil, "model nil")
  if m.graph != nil:
    return describeGraph(m)
  # High-level : un seul composite connu
  if m.layers.len == 1 and m.layers[0] of TinyVisionCnn:
    var d = describeLayer(m.layers[0])
    d["kind"] = %"tinyVisionCnn"
    return d
  if m.layers.len == 1 and m.layers[0] of LanguageModelLayer:
    var d = describeLayer(m.layers[0])
    d["kind"] = %"languageModel"
    return d
  if m.name == "mlp" and not m.layers.anyIt(it of DenseLayer and DenseLayer(it).densePrecision != dpFloat32):
    var sizes = newJArray()
    # Infer sizes from dense/denseFused chain
    var first = true
    for l in m.layers:
      if l of DenseLayer:
        let d = DenseLayer(l)
        if first: sizes.add(%d.W.shape[0]); first = false
        sizes.add(%d.W.shape[1])
      elif l of DenseFusedLayer:
        let d = DenseFusedLayer(l)
        if first: sizes.add(%d.W.shape[0]); first = false
        sizes.add(%d.W.shape[1])
    var hiddenAct = "relu"
    var outAct = "none"
    for l in m.layers:
      if l of DenseFusedLayer:
        let a = denseActName(DenseFusedLayer(l).act)
        if l == m.layers[^1]: outAct = a
        else: hiddenAct = a
    return %*{
      "kind": "mlp",
      "name": m.name,
      "sizes": sizes,
      "hiddenAct": hiddenAct,
      "outAct": outAct,
      "nLayers": m.layers.len,
      "layers": m.layers.mapIt(describeLayer(it))
    }
  # Séquence générique (RNN classifier, etc.)
  var layers = newJArray()
  for l in m.layers:
    layers.add(describeLayer(l))
  %*{
    "kind": "sequential",
    "name": m.name,
    "nLayers": m.layers.len,
    "layers": layers
  }

proc rebuildFromDesc*(arch: JsonNode): Model =
  ## Reconstruit un modèle depuis un descripteur. Kind inconnu → ValueError.
  checkArch(arch != nil and arch.kind == JObject, "descripteur invalide")
  let kind =
    if arch.hasKey("kind"): arch["kind"].getStr()
    elif arch.hasKey("type"): arch["type"].getStr()
    else: "sequential"
  case kind
  of "graph":
    result = rebuildGraph(arch)
  of "mlp":
    checkArch(arch.hasKey("sizes"), "mlp: sizes manquant")
    var sizes: seq[int]
    for s in arch["sizes"]: sizes.add(s.getInt())
    let hAct = if arch.hasKey("hiddenAct"): parseDenseAct(arch["hiddenAct"].getStr())
               else: daRelu
    let oAct = if arch.hasKey("outAct"): parseDenseAct(arch["outAct"].getStr())
               else: daNone
    result = mlp(sizes, hAct, oAct)
  of "tinyVisionCnn":
    result = sequential(rebuildLayer(arch))
    result.name = if arch.hasKey("name"): arch["name"].getStr() else: "tinyVision"
  of "languageModel":
    result = sequential(rebuildLayer(arch))
    result.name = if arch.hasKey("name"): arch["name"].getStr() else: "LanguageModel"
  of "sequential", "sequenceClassifier":
    checkArch(arch.hasKey("layers"), "sequential: layers manquant")
    result = sequential(if arch.hasKey("name"): arch["name"].getStr() else: "Sequential")
    for node in arch["layers"]:
      result.add(rebuildLayer(node))
  else:
    raise newException(ValueError, "architecture kind inconnu: " & kind)
