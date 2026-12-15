## Import ONNX (sous-ensemble) → Model NimML (graphe G2/G3 mono I/O).
## Poids via API publique Tensor (`basePtr` / `copyInto`) — jamais `.buf`.
import std/[tables, strutils, os]
import ../../core/tensor
import ../../nn/model
import ../../nn/graph
import ../../ops/nn_layers
import ./[error, proto_types, ops_support]

type
  OnnxImportOptions* = object
    maxBytes*: int
    asSequential*: bool ## si vraie et chaîne pure de layers → Sequential

proc defaultOnnxImportOptions*(): OnnxImportOptions =
  OnnxImportOptions(maxBytes: OnnxMaxFileBytes, asSequential: false)

proc attrI(n: NodeProto; name: string; default: int64): int64 =
  for a in n.attribute:
    if a.name == name: return a.i
  default

proc attrF(n: NodeProto; name: string; default: float32): float32 =
  for a in n.attribute:
    if a.name == name: return a.f
  default

proc attrS(n: NodeProto; name, default: string): string =
  for a in n.attribute:
    if a.name == name: return a.s
  default

proc attrInts(n: NodeProto; name: string): seq[int64] =
  for a in n.attribute:
    if a.name == name: return a.ints
  @[]

proc attrTensor(n: NodeProto; name: string): TensorProto =
  for a in n.attribute:
    if a.name == name:
      if a.hasT: return a.t
      onnxError("attribute '" & name & "' on '" & n.name & "' is not a tensor")
  onnxError("missing tensor attribute '" & name & "' on node '" & n.opType & "'")

proc copyFloatsToTensor(dst: Tensor; data: openArray[float32]) =
  if dst.numel != data.len:
    onnxError("weight size mismatch: tensor " & $dst.shape & " needs " &
              $dst.numel & " floats, got " & $data.len)
  let c = dst.contiguous
  let p = c.basePtr
  for i in 0..<data.len:
    p[i] = data[i]
  if not sameBuffer(dst, c):
    dst.copyInto(c)

proc floatsFromInit(inits: Table[string, TensorProto]; name: string): seq[float32] =
  if not inits.hasKey(name):
    onnxError("missing initializer '" & name & "'")
  tensorToFloats(inits[name])

proc shapeFromInit(inits: Table[string, TensorProto]; name: string): seq[int] =
  if not inits.hasKey(name):
    onnxError("missing initializer '" & name & "'")
  for d in inits[name].dims:
    result.add(int(d))

proc loadInto(dst: Tensor; inits: Table[string, TensorProto]; name: string) =
  copyFloatsToTensor(dst, floatsFromInit(inits, name))

proc transpose2dFloats(data: seq[float32]; rows, cols: int): seq[float32] =
  ## data is row-major [rows, cols] → [cols, rows]
  if data.len != rows * cols:
    onnxError("transpose2d: size mismatch")
  result = newSeq[float32](data.len)
  for r in 0..<rows:
    for c in 0..<cols:
      result[c * rows + r] = data[r * cols + c]

proc checkOpset(m: ModelProto; needLn, needGelu: bool) =
  var saw = false
  var ver = 0'i64
  for o in m.opsetImport:
    if o.domain.len == 0 or o.domain == "ai.onnx":
      saw = true
      ver = o.version
    else:
      onnxError("unsupported opset domain '" & o.domain & "'")
  if not saw:
    onnxError("missing ai.onnx opset_import")
  if needLn and ver < OnnxLayerNormOpset:
    onnxError("LayerNormalization requires opset >= " & $OnnxLayerNormOpset &
              ", got " & $ver)
  if needGelu and ver < 20: onnxError("Gelu requires opset >= 20")
  if ver < 13 or ver > 20: onnxError("supported opsets: 13..20; got " & $ver)

proc valueInfoShape(v: ValueInfoProto): seq[int] =
  if not v.hasType or not v.typ.hasTensorType: return @[]
  for d in v.typ.tensorType.shape.dims:
    if d.hasDimValue:
      result.add(int(d.dimValue))
    else:
      result.add(-1) # symbolic → ignore as concrete hint

proc isPureLayerChain(nodes: seq[NodeProto]; inputName, outputName: string): bool =
  var previous = inputName
  for n in nodes:
    if n.opType in ["Add", "Mul", "Concat"] or n.inputs.len == 0 or
       n.inputs[0] != previous or n.outputs.len != 1: return false
    previous = n.outputs[0]
  previous == outputName

proc importOnnxModel*(data: openArray[byte];
                      opts = defaultOnnxImportOptions()): Model =
  if data.len > opts.maxBytes:
    onnxError("file too large (" & $data.len & " > " & $opts.maxBytes & " bytes)")
  let proto = parseModelProto(data)
  if not proto.hasGraph:
    onnxError("model has no graph")
  let gproto = proto.graph

  var needLn = false
  var needGelu = false
  for n in gproto.node:
    requireSupportedOp(n.opType)
    if n.domain notin ["", "ai.onnx"]: onnxError("unsupported node domain " & n.domain)
    if n.opType == "LayerNormalization": needLn = true
    if n.opType == "Gelu": needGelu = true
  checkOpset(proto, needLn, needGelu)

  var inits = initTable[string, TensorProto]()
  for t in gproto.initializer:
    if t.name.len == 0:
      onnxError("initializer without name")
    if inits.hasKey(t.name): onnxError("duplicate initializer " & t.name)
    inits[t.name] = t

  # User inputs = graph.input minus initializers
  var userIns: seq[ValueInfoProto]
  for v in gproto.input:
    if not inits.hasKey(v.name):
      userIns.add(v)
  if userIns.len != 1:
    onnxError("expected exactly 1 graph input (got " & $userIns.len &
              "); multi-input import not in v1")
  if gproto.output.len != 1:
    onnxError("expected exactly 1 graph output (got " & $gproto.output.len & ")")

  let inName = userIns[0].name
  let outName = gproto.output[0].name
  let inHint = valueInfoShape(userIns[0])
  var concreteHint: seq[int]
  for d in inHint:
    if d > 0: concreteHint.add(d)
    else:
      concreteHint = @[]
      break

  # tensor name → PortRef for live values
  var ports = initTable[string, PortRef]()
  let gb = graph(if gproto.name.len > 0: gproto.name else: "onnx")
  let xin = if concreteHint.len > 0: gb.input(inName, concreteHint)
            else: gb.input(inName)
  ports[inName] = xin

  proc live(name: string; ctx: string): PortRef =
    if not ports.hasKey(name):
      onnxError(ctx & ": unknown tensor '" & name &
                "' (not produced yet and not an initializer)")
    ports[name]

  proc isInit(name: string): bool = inits.hasKey(name)

  for n in gproto.node:
    if n.inputs.len < 1 or n.outputs.len != 1 or n.outputs[0].len == 0:
      onnxError("node " & n.opType & ": requires inputs and exactly one output")
    let yName = n.outputs[0]
    if ports.hasKey(yName) or inits.hasKey(yName): onnxError("duplicate tensor " & yName)
    let nodeName = if n.name.len > 0: n.name else: n.opType & "_" & yName

    case n.opType
    of "Gemm":
      if n.inputs.len < 2:
        onnxError("Gemm needs ≥2 inputs")
      let alpha = attrF(n, "alpha", 1'f32)
      let beta = attrF(n, "beta", 1'f32)
      let transA = attrI(n, "transA", 0)
      let transB = attrI(n, "transB", 0)
      if alpha != 1'f32 or beta != 1'f32:
        onnxError("Gemm: only alpha=1 beta=1 supported")
      if transA != 0:
        onnxError("Gemm: transA!=0 not supported")
      if not isInit(n.inputs[1]):
        onnxError("Gemm: weight must be an initializer")
      var wShape = shapeFromInit(inits, n.inputs[1])
      if wShape.len != 2:
        onnxError("Gemm: weight must be rank 2")
      var wData = floatsFromInit(inits, n.inputs[1])
      var inF, outF: int
      if transB == 0:
        # B is [in, out] matching Dense W
        inF = wShape[0]; outF = wShape[1]
      elif transB == 1:
        # B is [out, in] → transpose to [in, out]
        inF = wShape[1]; outF = wShape[0]
        wData = transpose2dFloats(wData, wShape[0], wShape[1])
      else:
        onnxError("Gemm: invalid transB")
      let layer = dense(inF, outF, nodeName)
      copyFloatsToTensor(layer.W, wData)
      if n.inputs.len >= 3 and n.inputs[2].len > 0:
        loadInto(layer.b, inits, n.inputs[2])
      else:
        layer.b.fill(0.0)
      let p = gb.node(layer, live(n.inputs[0], "Gemm"), name = nodeName)
      ports[yName] = p

    of "MatMul":
      if n.inputs.len != 2:
        onnxError("MatMul: expected 2 inputs")
      if not isInit(n.inputs[1]):
        onnxError("MatMul: B must be an initializer in v1")
      let wShape = shapeFromInit(inits, n.inputs[1])
      if wShape.len != 2:
        onnxError("MatMul: only 2D supported")
      let layer = dense(wShape[0], wShape[1], nodeName)
      loadInto(layer.W, inits, n.inputs[1])
      layer.b.fill(0.0)
      ports[yName] = gb.node(layer, live(n.inputs[0], "MatMul"), name = nodeName)

    of "Relu", "Sigmoid", "Tanh", "Gelu":
      if n.inputs.len != 1: onnxError(n.opType & ": expected 1 input")
      var act = toLowerAscii(n.opType)
      if n.opType == "Gelu":
        let approx = attrS(n, "approximate", "none")
        if approx == "tanh": act = "gelu_tanh"
        elif approx != "none": onnxError("unsupported Gelu approximate")
      let layer = activationLayer(act, nodeName)
      ports[yName] = gb.node(layer, live(n.inputs[0], n.opType), name = nodeName)

    of "Softmax":
      if n.inputs.len != 1: onnxError("Softmax: expected 1 input")
      let axis = attrI(n, "axis", -1)
      if axis != -1 and axis != 1:
        onnxError("Softmax: only axis=-1 or 1 (rank-2 last dim) supported")
      ports[yName] = gb.node(softmaxLayer(nodeName), live(n.inputs[0], "Softmax"),
                             name = nodeName)

    of "Add":
      if n.inputs.len != 2: onnxError("Add: expected 2 inputs")
      if isInit(n.inputs[0]) or isInit(n.inputs[1]):
        onnxError("Add: initializer operand not supported (use Gemm bias)")
      ports[yName] = gb.add(live(n.inputs[0], "Add"), live(n.inputs[1], "Add"),
                            name = nodeName)

    of "Mul":
      if n.inputs.len != 2: onnxError("Mul: expected 2 inputs")
      if isInit(n.inputs[0]) or isInit(n.inputs[1]):
        onnxError("Mul: initializer operand not supported in v1")
      ports[yName] = gb.mul(live(n.inputs[0], "Mul"), live(n.inputs[1], "Mul"),
                            name = nodeName)

    of "Concat":
      if n.inputs.len < 2: onnxError("Concat: need ≥2 inputs")
      let axis = int(attrI(n, "axis", 0))
      if axis < 0: onnxError("Concat: negative axis not supported")
      var ps: seq[PortRef]
      for inp in n.inputs:
        if isInit(inp): onnxError("Concat: initializer input not supported")
        ps.add(live(inp, "Concat"))
      ports[yName] = gb.concat(ps, axis, name = nodeName)

    of "Flatten":
      let axis = attrI(n, "axis", 1)
      if axis != 1:
        onnxError("Flatten: only axis=1 supported")
      ports[yName] = gb.node(flatten(nodeName), live(n.inputs[0], "Flatten"),
                             name = nodeName)

    of "Reshape":
      if n.inputs.len < 1: onnxError("Reshape: missing data")
      var shapeVals: seq[int]
      if n.inputs.len >= 2 and isInit(n.inputs[1]):
        for x in tensorToInt64s(inits[n.inputs[1]]):
          shapeVals.add(int(x))
      else:
        let ai = attrInts(n, "shape")
        if ai.len == 0:
          onnxError("Reshape: shape must be INT64 initializer (2nd input)")
        for x in ai: shapeVals.add(int(x))
      if 0 in shapeVals: onnxError("Reshape: zero dimensions/copy-axis not supported in v1")
      ports[yName] = gb.node(reshapeLayer(shapeVals, nodeName),
                             live(n.inputs[0], "Reshape"), name = nodeName)

    of "Transpose":
      var permInts = attrInts(n, "perm")
      var perm: seq[int]
      for x in permInts: perm.add(int(x))
      let layer = if perm.len == 0: transposeLayer(nodeName)
                  else: transposeLayer(perm, nodeName)
      ports[yName] = gb.node(layer, live(n.inputs[0], "Transpose"), name = nodeName)

    of "Conv":
      if n.inputs.len < 2: onnxError("Conv: need X and W")
      if not isInit(n.inputs[1]): onnxError("Conv: W must be initializer")
      let wShape = shapeFromInit(inits, n.inputs[1])
      if wShape.len != 4:
        onnxError("Conv: only 4D NCHW weights [out,in,kH,kW]")
      let group = attrI(n, "group", 1)
      if group != 1: onnxError("Conv: group!=1 not supported")
      let dil = attrInts(n, "dilations")
      if dil.len > 0 and (dil[0] != 1 or (dil.len > 1 and dil[1] != 1)):
        onnxError("Conv: dilations!=1 not supported")
      let strides = attrInts(n, "strides")
      let sH = if strides.len >= 1: int(strides[0]) else: 1
      let sW = if strides.len >= 2: int(strides[1]) else: sH
      let pads = attrInts(n, "pads")
      # pads = [x0_begin, x1_begin, x0_end, x1_end]
      var pH, pW: int
      if pads.len == 0:
        pH = 0; pW = 0
      elif pads.len == 4:
        if pads[0] != pads[2] or pads[1] != pads[3]:
          onnxError("Conv: asymmetric pads not supported")
        pH = int(pads[0]); pW = int(pads[1])
      else:
        onnxError("Conv: pads must have 0 or 4 ints")
      let autoPad = block:
        var s = ""
        for a in n.attribute:
          if a.name == "auto_pad": s = a.s
        s
      if autoPad.len > 0 and autoPad != "NOTSET":
        onnxError("Conv: auto_pad='" & autoPad & "' not supported")
      let outC = wShape[0]; let inC = wShape[1]
      let kH = wShape[2]; let kW = wShape[3]
      let layer = conv2d(inC, outC, kH, kW, sH, sW, pH, pW, nodeName)
      loadInto(layer.W, inits, n.inputs[1])
      if n.inputs.len >= 3 and n.inputs[2].len > 0:
        loadInto(layer.b, inits, n.inputs[2])
      else:
        layer.b.fill(0.0)
      ports[yName] = gb.node(layer, live(n.inputs[0], "Conv"), name = nodeName)

    of "MaxPool", "AveragePool":
      let kernel = attrInts(n, "kernel_shape")
      if kernel.len != 2:
        onnxError(n.opType & ": only 2D kernel_shape supported")
      let strides = attrInts(n, "strides")
      if strides.len notin [0, 2]: onnxError(n.opType & ": invalid strides")
      let sH = if strides.len == 2: int(strides[0]) else: 1
      let sW = if strides.len == 2: int(strides[1]) else: 1
      if attrS(n, "auto_pad", "NOTSET") != "NOTSET": onnxError(n.opType & ": auto_pad unsupported")
      for d in attrInts(n, "dilations"):
        if d != 1: onnxError(n.opType & ": dilations unsupported")
      let pads = attrInts(n, "pads")
      if pads.len > 0:
        for p in pads:
          if p != 0: onnxError(n.opType & ": non-zero pads not supported")
      if attrI(n, "ceil_mode", 0) != 0:
        onnxError(n.opType & ": ceil_mode!=0 not supported")
      let layer: Layer =
        if n.opType == "MaxPool":
          maxPool2d(int(kernel[0]), int(kernel[1]), sH, sW, nodeName)
        else:
          avgPool2d(int(kernel[0]), int(kernel[1]), sH, sW, nodeName)
      ports[yName] = gb.node(layer, live(n.inputs[0], n.opType),
                             name = nodeName)

    of "BatchNormalization":
      # Inputs: X, scale, B, mean, var
      if n.inputs.len < 5:
        onnxError("BatchNormalization: need 5 inputs")
      if attrI(n, "training_mode", 0) != 0:
        onnxError("BatchNormalization: training_mode!=0 not supported")
      let eps = attrF(n, "epsilon", 1e-5'f32)
      let mom = attrF(n, "momentum", 0.9'f32)
      let scaleSh = shapeFromInit(inits, n.inputs[1])
      if scaleSh.len != 1:
        onnxError("BatchNormalization: scale must be 1D")
      let C = scaleSh[0]
      # Infer 1d vs 2d from optional value_info — default 2d if unknown; use input hint
      # Prefer BatchNorm1d when user input rank hint is 2.
      let use1d = concreteHint.len == 2
      if use1d:
        let layer = batchNorm1d(C, float64(eps), float64(mom), nodeName)
        loadInto(layer.gamma, inits, n.inputs[1])
        loadInto(layer.beta, inits, n.inputs[2])
        loadInto(layer.runningMean, inits, n.inputs[3])
        loadInto(layer.runningVar, inits, n.inputs[4])
        layer.training = false
        ports[yName] = gb.node(layer, live(n.inputs[0], "BN"), name = nodeName)
      else:
        let layer = batchNorm2d(C, float64(eps), float64(mom), nodeName)
        loadInto(layer.gamma, inits, n.inputs[1])
        loadInto(layer.beta, inits, n.inputs[2])
        loadInto(layer.runningMean, inits, n.inputs[3])
        loadInto(layer.runningVar, inits, n.inputs[4])
        layer.training = false
        ports[yName] = gb.node(layer, live(n.inputs[0], "BN"), name = nodeName)

    of "LayerNormalization":
      if n.inputs.len < 1: onnxError("LayerNormalization: missing X")
      let axis = attrI(n, "axis", -1)
      if axis != -1:
        onnxError("LayerNormalization: only axis=-1 supported")
      let eps = attrF(n, "epsilon", 1e-5'f32)
      if n.inputs.len < 2 or not isInit(n.inputs[1]):
        onnxError("LayerNormalization: scale initializer required")
      let d = shapeFromInit(inits, n.inputs[1])[0]
      let layer = layerNorm(d, float64(eps), nodeName)
      loadInto(layer.gamma, inits, n.inputs[1])
      if n.inputs.len >= 3 and n.inputs[2].len > 0:
        loadInto(layer.beta, inits, n.inputs[2])
      ports[yName] = gb.node(layer, live(n.inputs[0], "LN"), name = nodeName)

    else:
      requireSupportedOp(n.opType) # should be unreachable

  if not ports.hasKey(outName):
    onnxError("graph output '" & outName & "' was never produced")
  discard gb.output(ports[outName], outName)
  result = build(gb)
  eval(result)

  if opts.asSequential and isPureLayerChain(gproto.node, inName, outName) and result.graph != nil:
    # Rebuild as Sequential from unique layer order in graph topo
    var layers: seq[Layer]
    for id in result.graph.order:
      let node = result.graph.nodes[id]
      if node.kind == nkLayer and node.layer != nil:
        layers.add(node.layer)
    result = sequential(layers)
    result.name = gproto.name
    eval(result)

proc importOnnxFile*(path: string; opts = defaultOnnxImportOptions()): Model =
  if not fileExists(path):
    onnxError("file not found: " & path)
  if getFileSize(path) > opts.maxBytes: onnxError("file too large")
  let raw = readFile(path)
  var bytes = newSeq[byte](raw.len)
  if raw.len > 0:
    copyMem(addr bytes[0], unsafeAddr raw[0], raw.len)
  importOnnxModel(bytes, opts)
