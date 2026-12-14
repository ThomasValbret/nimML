## Descripteur d'architecture sérialisable → rebuild automatique.
## Kinds supportés : sequential (couches lib), mlp, sequenceClassifier,
## tinyVisionCnn, languageModel. `graph` : échec propre jusqu'à model-graph G4.
import std/[json, strutils, sequtils]
import ../core/tensor
import ../nn/[model, layer]
import ../nn/layers/[linear, dense_fused, activation, dropout, batch_norm,
                     recurrent]
import ../nn/architectures/mlp
import ../nn/architectures/rnn
import ../nn/architectures/cnn
import ../nn/architectures/transformer/[blocks, models]
import ../nn/layers/[position, feedforward, sequence_norm]

proc checkArch(ok: bool, msg: string) =
  if not ok: raise newException(ValueError, msg)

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

proc describeLayer*(l: Layer): JsonNode =
  ## Sérialise une couche connue ; lève si type non supporté.
  if l of DenseLayer:
    let d = DenseLayer(l)
    return %*{
      "type": "dense",
      "in": d.W.shape[0],
      "out": d.W.shape[1],
      "name": d.name
    }
  if l of DenseFusedLayer:
    let d = DenseFusedLayer(l)
    return %*{
      "type": "denseFused",
      "in": d.W.shape[0],
      "out": d.W.shape[1],
      "act": denseActName(d.act),
      "name": d.name
    }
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
  let t = node["type"].getStr()
  let name = if node.hasKey("name"): node["name"].getStr() else: ""
  case t
  of "dense":
    Layer(dense(node["in"].getInt(), node["out"].getInt(), name))
  of "denseFused":
    let act = if node.hasKey("act"): parseDenseAct(node["act"].getStr()) else: daRelu
    Layer(denseFused(node["in"].getInt(), node["out"].getInt(), act, name))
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

proc architectureDesc*(m: Model): JsonNode =
  ## Descripteur suffisant pour `rebuildFromDesc`.
  checkArch(m != nil, "model nil")
  # High-level : un seul composite connu
  if m.layers.len == 1 and m.layers[0] of TinyVisionCnn:
    var d = describeLayer(m.layers[0])
    d["kind"] = %"tinyVisionCnn"
    return d
  if m.layers.len == 1 and m.layers[0] of LanguageModelLayer:
    var d = describeLayer(m.layers[0])
    d["kind"] = %"languageModel"
    return d
  if m.name == "mlp":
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
    raise newException(ValueError,
      "architecture kind 'graph' : rebuild nécessite model-graph (pas encore sur main)")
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
