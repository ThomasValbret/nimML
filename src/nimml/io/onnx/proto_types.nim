## Structures ONNX (sous-ensemble) + parse/serialize protobuf.
## Numéros de champs alignés sur onnx.proto (Model / Graph / Node / Tensor / …).
import ./[error, protobuf]

const
  OnnxFloat* = 1   ## TensorProto.DataType.FLOAT
  OnnxInt64* = 7

  AttrUndefined* = 0
  AttrFloat* = 1
  AttrInt* = 2
  AttrString* = 3
  AttrTensor* = 4
  AttrFloats* = 6
  AttrInts* = 7

type
  TensorShapeDim* = object
    dimValue*: int64
    hasDimValue*: bool
    dimParam*: string

  TensorShapeProto* = object
    dims*: seq[TensorShapeDim]

  TypeTensor* = object
    elemType*: int32
    shape*: TensorShapeProto

  TypeProto* = object
    tensorType*: TypeTensor
    hasTensorType*: bool

  ValueInfoProto* = object
    name*: string
    typ*: TypeProto
    hasType*: bool

  TensorProto* = object
    dims*: seq[int64]
    dataType*: int32
    floatData*: seq[float32]
    int64Data*: seq[int64]
    rawData*: seq[byte]
    name*: string

  AttributeProto* = object
    name*: string
    attrType*: int32
    f*: float32
    i*: int64
    s*: string
    t*: TensorProto
    hasT*: bool
    floats*: seq[float32]
    ints*: seq[int64]

  NodeProto* = object
    inputs*: seq[string]
    outputs*: seq[string]
    name*: string
    opType*: string
    domain*: string
    attribute*: seq[AttributeProto]

  GraphProto* = object
    node*: seq[NodeProto]
    name*: string
    initializer*: seq[TensorProto]
    input*: seq[ValueInfoProto]
    output*: seq[ValueInfoProto]

  OperatorSetIdProto* = object
    domain*: string
    version*: int64

  ModelProto* = object
    irVersion*: int64
    opsetImport*: seq[OperatorSetIdProto]
    producerName*: string
    producerVersion*: string
    graph*: GraphProto
    hasGraph*: bool

# ---- helpers ----

proc parsePackedFloats(data: openArray[byte]): seq[float32] =
  if data.len mod 4 != 0:
    onnxError("protobuf: packed floats length not multiple of 4")
  result = newSeq[float32](data.len div 4)
  var pos = 0
  for i in 0..<result.len:
    result[i] = readFloat32(data, pos)

proc parsePackedInt64s(data: openArray[byte]): seq[int64] =
  var pos = 0
  while pos < data.len:
    result.add(cast[int64](readVarint(data, pos)))

proc writePackedFloats(buf: var seq[byte]; xs: openArray[float32]) =
  var payload: seq[byte]
  for x in xs:
    writeFloat32(payload, x)
  writeLenBytes(buf, payload)

proc writePackedInt64s(buf: var seq[byte]; xs: openArray[int64]) =
  var payload: seq[byte]
  for x in xs:
    writeVarint(payload, cast[uint64](x))
  writeLenBytes(buf, payload)

# ---- TensorShape ----

proc parseTensorShapeDim(data: openArray[byte]): TensorShapeDim =
  var pos = 0
  while pos < data.len:
    let (field, wire) = readTag(data, pos)
    case field
    of 1:
      if wire != WireVarint: onnxError("TensorShape.Dimension.dim_value wire")
      result.dimValue = cast[int64](readVarint(data, pos))
      result.hasDimValue = true
    of 2:
      if wire != WireLen: onnxError("TensorShape.Dimension.dim_param wire")
      result.dimParam = readString(data, pos)
    else:
      skipField(data, pos, wire)

proc writeTensorShapeDim(d: TensorShapeDim): seq[byte] =
  if d.hasDimValue:
    writeInt64Field(result, 1, d.dimValue)
  if d.dimParam.len > 0:
    writeStringField(result, 2, d.dimParam)

proc parseTensorShape(data: openArray[byte]): TensorShapeProto =
  var pos = 0
  while pos < data.len:
    let (field, wire) = readTag(data, pos)
    case field
    of 1:
      if wire != WireLen: onnxError("TensorShape.dim wire")
      result.dims.add(parseTensorShapeDim(readLenBytes(data, pos)))
    else:
      skipField(data, pos, wire)

proc writeTensorShape(s: TensorShapeProto): seq[byte] =
  for d in s.dims:
    writeMessageField(result, 1, writeTensorShapeDim(d))

# ---- TypeProto ----

proc parseTypeTensor(data: openArray[byte]): TypeTensor =
  var pos = 0
  while pos < data.len:
    let (field, wire) = readTag(data, pos)
    case field
    of 1:
      if wire != WireVarint: onnxError("TypeProto.Tensor.elem_type wire")
      result.elemType = int32(readVarint(data, pos))
    of 2:
      if wire != WireLen: onnxError("TypeProto.Tensor.shape wire")
      result.shape = parseTensorShape(readLenBytes(data, pos))
    else:
      skipField(data, pos, wire)

proc writeTypeTensor(t: TypeTensor): seq[byte] =
  if t.elemType != 0:
    writeInt64Field(result, 1, int64(t.elemType))
  writeMessageField(result, 2, writeTensorShape(t.shape))

proc parseTypeProto(data: openArray[byte]): TypeProto =
  var pos = 0
  while pos < data.len:
    let (field, wire) = readTag(data, pos)
    case field
    of 1:
      if wire != WireLen: onnxError("TypeProto.tensor_type wire")
      result.tensorType = parseTypeTensor(readLenBytes(data, pos))
      result.hasTensorType = true
    else:
      skipField(data, pos, wire)

proc writeTypeProto(t: TypeProto): seq[byte] =
  if t.hasTensorType:
    writeMessageField(result, 1, writeTypeTensor(t.tensorType))

# ---- ValueInfo ----

proc parseValueInfo*(data: openArray[byte]): ValueInfoProto =
  var pos = 0
  while pos < data.len:
    let (field, wire) = readTag(data, pos)
    case field
    of 1:
      if wire != WireLen: onnxError("ValueInfo.name wire")
      result.name = readString(data, pos)
    of 2:
      if wire != WireLen: onnxError("ValueInfo.type wire")
      result.typ = parseTypeProto(readLenBytes(data, pos))
      result.hasType = true
    else:
      skipField(data, pos, wire)

proc writeValueInfo*(v: ValueInfoProto): seq[byte] =
  writeStringField(result, 1, v.name)
  if v.hasType:
    writeMessageField(result, 2, writeTypeProto(v.typ))

# ---- TensorProto ----

proc parseTensorProto*(data: openArray[byte]): TensorProto =
  var pos = 0
  while pos < data.len:
    let (field, wire) = readTag(data, pos)
    case field
    of 1:
      if wire == WireVarint:
        result.dims.add(cast[int64](readVarint(data, pos)))
      elif wire == WireLen:
        for x in parsePackedInt64s(readLenBytes(data, pos)):
          result.dims.add(x)
      else:
        onnxError("TensorProto.dims wire")
    of 2:
      if wire != WireVarint: onnxError("TensorProto.data_type wire")
      result.dataType = int32(readVarint(data, pos))
    of 4:
      if wire == WireFixed32:
        result.floatData.add(readFloat32(data, pos))
      elif wire == WireLen:
        for x in parsePackedFloats(readLenBytes(data, pos)):
          result.floatData.add(x)
      else:
        onnxError("TensorProto.float_data wire")
    of 7:
      if wire == WireVarint:
        result.int64Data.add(cast[int64](readVarint(data, pos)))
      elif wire == WireLen:
        for x in parsePackedInt64s(readLenBytes(data, pos)):
          result.int64Data.add(x)
      else:
        onnxError("TensorProto.int64_data wire")
    of 8:
      if wire != WireLen: onnxError("TensorProto.name wire")
      result.name = readString(data, pos)
    of 9:
      if wire != WireLen: onnxError("TensorProto.raw_data wire")
      result.rawData = readLenBytes(data, pos)
    else:
      skipField(data, pos, wire)

proc writeTensorProto*(t: TensorProto): seq[byte] =
  for d in t.dims:
    writeInt64Field(result, 1, d)
  if t.dataType != 0:
    writeInt64Field(result, 2, int64(t.dataType))
  if t.floatData.len > 0:
    writeVarint(result, uint64((4 shl 3) or WireLen))
    writePackedFloats(result, t.floatData)
  if t.int64Data.len > 0:
    writeVarint(result, uint64((7 shl 3) or WireLen))
    writePackedInt64s(result, t.int64Data)
  writeStringField(result, 8, t.name)
  if t.rawData.len > 0:
    writeBytesField(result, 9, t.rawData)

proc tensorFloatCount*(t: TensorProto): int =
  if t.rawData.len > 0:
    if t.rawData.len mod 4 != 0:
      onnxError("TensorProto.raw_data length not multiple of 4")
    return t.rawData.len div 4
  t.floatData.len

proc tensorToFloats*(t: TensorProto): seq[float32] =
  ## Extrait les F32 (raw_data little-endian prioritaire si présent).
  if t.dataType != 0 and t.dataType != OnnxFloat:
    onnxError("TensorProto: only FLOAT (1) supported, got data_type=" & $t.dataType)
  if t.rawData.len > 0:
    return parsePackedFloats(t.rawData)
  result = t.floatData

proc tensorToInt64s*(t: TensorProto): seq[int64] =
  ## Extrait INT64 (shape tensors Reshape, etc.).
  if t.dataType != 0 and t.dataType != OnnxInt64:
    onnxError("TensorProto: expected INT64 (7), got data_type=" & $t.dataType)
  if t.int64Data.len > 0:
    return t.int64Data
  if t.rawData.len > 0:
    if t.rawData.len mod 8 != 0:
      onnxError("TensorProto.raw_data length not multiple of 8 for INT64")
    var pos = 0
    while pos < t.rawData.len:
      result.add(cast[int64](readFixed64(t.rawData, pos)))
    return
  onnxError("TensorProto: empty INT64 payload")

proc makeInt64Tensor*(name: string; shape: openArray[int64];
                      data: openArray[int64]): TensorProto =
  result.name = name
  result.dataType = OnnxInt64
  result.dims = @shape
  result.int64Data = @data

# ---- Attribute ----

proc parseAttributeProto*(data: openArray[byte]): AttributeProto =
  var pos = 0
  while pos < data.len:
    let (field, wire) = readTag(data, pos)
    case field
    of 1:
      if wire != WireLen: onnxError("Attribute.name wire")
      result.name = readString(data, pos)
    of 2:
      if wire != WireFixed32: onnxError("Attribute.f wire")
      result.f = readFloat32(data, pos)
    of 3:
      if wire != WireVarint: onnxError("Attribute.i wire")
      result.i = cast[int64](readVarint(data, pos))
    of 4:
      if wire != WireLen: onnxError("Attribute.s wire")
      result.s = readString(data, pos)
    of 5:
      if wire != WireLen: onnxError("Attribute.t wire")
      result.t = parseTensorProto(readLenBytes(data, pos))
      result.hasT = true
    of 7:
      if wire == WireFixed32:
        result.floats.add(readFloat32(data, pos))
      elif wire == WireLen:
        for x in parsePackedFloats(readLenBytes(data, pos)):
          result.floats.add(x)
      else:
        onnxError("Attribute.floats wire")
    of 8:
      if wire == WireVarint:
        result.ints.add(cast[int64](readVarint(data, pos)))
      elif wire == WireLen:
        for x in parsePackedInt64s(readLenBytes(data, pos)):
          result.ints.add(x)
      else:
        onnxError("Attribute.ints wire")
    of 20:
      if wire != WireVarint: onnxError("Attribute.type wire")
      result.attrType = int32(readVarint(data, pos))
    else:
      skipField(data, pos, wire)

proc writeAttributeProto*(a: AttributeProto): seq[byte] =
  writeStringField(result, 1, a.name)
  if a.attrType == AttrFloat or (a.attrType == 0 and a.f != 0):
    writeFloatField(result, 2, a.f)
  if a.attrType == AttrInt or (a.attrType == 0 and a.i != 0):
    writeInt64Field(result, 3, a.i)
  if a.s.len > 0:
    writeStringField(result, 4, a.s)
  if a.hasT:
    writeMessageField(result, 5, writeTensorProto(a.t))
  if a.floats.len > 0:
    writeVarint(result, uint64((7 shl 3) or WireLen))
    writePackedFloats(result, a.floats)
  if a.ints.len > 0:
    writeVarint(result, uint64((8 shl 3) or WireLen))
    writePackedInt64s(result, a.ints)
  if a.attrType != 0:
    writeInt64Field(result, 20, int64(a.attrType))

# ---- Node ----

proc parseNodeProto*(data: openArray[byte]): NodeProto =
  var pos = 0
  while pos < data.len:
    let (field, wire) = readTag(data, pos)
    case field
    of 1:
      if wire != WireLen: onnxError("Node.input wire")
      result.inputs.add(readString(data, pos))
    of 2:
      if wire != WireLen: onnxError("Node.output wire")
      result.outputs.add(readString(data, pos))
    of 3:
      if wire != WireLen: onnxError("Node.name wire")
      result.name = readString(data, pos)
    of 4:
      if wire != WireLen: onnxError("Node.op_type wire")
      result.opType = readString(data, pos)
    of 5:
      if wire != WireLen: onnxError("Node.attribute wire")
      result.attribute.add(parseAttributeProto(readLenBytes(data, pos)))
    of 7:
      if wire != WireLen: onnxError("Node.domain wire")
      result.domain = readString(data, pos)
    else:
      skipField(data, pos, wire)

proc writeNodeProto*(n: NodeProto): seq[byte] =
  for s in n.inputs: writeStringField(result, 1, s)
  for s in n.outputs: writeStringField(result, 2, s)
  writeStringField(result, 3, n.name)
  writeStringField(result, 4, n.opType)
  for a in n.attribute:
    writeMessageField(result, 5, writeAttributeProto(a))
  writeStringField(result, 7, n.domain)

# ---- Graph ----

proc parseGraphProto*(data: openArray[byte]): GraphProto =
  var pos = 0
  while pos < data.len:
    let (field, wire) = readTag(data, pos)
    case field
    of 1:
      if wire != WireLen: onnxError("Graph.node wire")
      result.node.add(parseNodeProto(readLenBytes(data, pos)))
    of 2:
      if wire != WireLen: onnxError("Graph.name wire")
      result.name = readString(data, pos)
    of 5:
      if wire != WireLen: onnxError("Graph.initializer wire")
      result.initializer.add(parseTensorProto(readLenBytes(data, pos)))
    of 11:
      if wire != WireLen: onnxError("Graph.input wire")
      result.input.add(parseValueInfo(readLenBytes(data, pos)))
    of 12:
      if wire != WireLen: onnxError("Graph.output wire")
      result.output.add(parseValueInfo(readLenBytes(data, pos)))
    else:
      skipField(data, pos, wire)

proc writeGraphProto*(g: GraphProto): seq[byte] =
  for n in g.node:
    writeMessageField(result, 1, writeNodeProto(n))
  writeStringField(result, 2, g.name)
  for t in g.initializer:
    writeMessageField(result, 5, writeTensorProto(t))
  for v in g.input:
    writeMessageField(result, 11, writeValueInfo(v))
  for v in g.output:
    writeMessageField(result, 12, writeValueInfo(v))

# ---- Model ----

proc parseOperatorSetId(data: openArray[byte]): OperatorSetIdProto =
  var pos = 0
  while pos < data.len:
    let (field, wire) = readTag(data, pos)
    case field
    of 1:
      if wire != WireLen: onnxError("OperatorSetId.domain wire")
      result.domain = readString(data, pos)
    of 2:
      if wire != WireVarint: onnxError("OperatorSetId.version wire")
      result.version = cast[int64](readVarint(data, pos))
    else:
      skipField(data, pos, wire)

proc writeOperatorSetId(o: OperatorSetIdProto): seq[byte] =
  writeStringField(result, 1, o.domain)
  writeInt64Field(result, 2, o.version)

proc parseModelProto*(data: openArray[byte]): ModelProto =
  ## Parse un ModelProto ONNX (sous-ensemble de champs).
  var pos = 0
  while pos < data.len:
    let (field, wire) = readTag(data, pos)
    case field
    of 1:
      if wire != WireVarint: onnxError("Model.ir_version wire")
      result.irVersion = cast[int64](readVarint(data, pos))
    of 2:
      if wire != WireLen: onnxError("Model.producer_name wire")
      result.producerName = readString(data, pos)
    of 3:
      if wire != WireLen: onnxError("Model.producer_version wire")
      result.producerVersion = readString(data, pos)
    of 7:
      if wire != WireLen: onnxError("Model.graph wire")
      result.graph = parseGraphProto(readLenBytes(data, pos))
      result.hasGraph = true
    of 8:
      if wire != WireLen: onnxError("Model.opset_import wire")
      result.opsetImport.add(parseOperatorSetId(readLenBytes(data, pos)))
    else:
      skipField(data, pos, wire)
  if not result.hasGraph:
    onnxError("ModelProto missing graph")

proc writeModelProto*(m: ModelProto): seq[byte] =
  writeInt64Field(result, 1, m.irVersion)
  writeStringField(result, 2, m.producerName)
  writeStringField(result, 3, m.producerVersion)
  if m.hasGraph:
    writeMessageField(result, 7, writeGraphProto(m.graph))
  for o in m.opsetImport:
    writeMessageField(result, 8, writeOperatorSetId(o))

proc makeValueInfo*(name: string; shape: openArray[int64];
                    elemType = int32(OnnxFloat)): ValueInfoProto =
  result.name = name
  result.hasType = true
  result.typ.hasTensorType = true
  result.typ.tensorType.elemType = elemType
  for d in shape:
    result.typ.tensorType.shape.dims.add(
      TensorShapeDim(dimValue: d, hasDimValue: true))

proc makeFloatTensor*(name: string; shape: openArray[int64];
                      data: openArray[float32]): TensorProto =
  result.name = name
  result.dataType = OnnxFloat
  result.dims = @shape
  result.floatData = @data

proc `$`*(m: ModelProto): string =
  "ModelProto(ir=" & $m.irVersion & ", nodes=" &
    $(if m.hasGraph: m.graph.node.len else: 0) & ")"
