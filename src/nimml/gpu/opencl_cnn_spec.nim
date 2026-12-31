## Value-only CNN prefix. Optional pooling follows each Conv/ReLU stage.
include ./opencl_pooling

type
  OpenClConvStage* = object
    weightShape*: array[4,int]
    config*: OpenClConv2dConfig
    pooling*: bool
    pool*: OpenClPool2dConfig
  OpenClCnnSpec* = object
    inputShape*: array[3,int]
    layers*: seq[OpenClConvStage]

proc copyCnnSpec*(spec: OpenClCnnSpec): OpenClCnnSpec =
  result.inputShape = spec.inputShape
  result.layers = newSeq[OpenClConvStage](spec.layers.len)
  for i,stage in spec.layers: result.layers[i] = stage

proc cnnPoolCount*(spec: OpenClCnnSpec): int =
  for stage in spec.layers:
    if stage.pooling: inc result

proc validateCnnSpec*(spec: OpenClCnnSpec; flattenedWidth: int) =
  if spec.layers.len == 0:
    if spec.inputShape != [0,0,0]:
      raise newException(OpenClError,"Dense-only topology must not carry image geometry")
    return
  if spec.layers.len > 128:
    raise newException(OpenClError,"Too many OpenCL convolution stages")
  var shape = @[1,spec.inputShape[0],spec.inputShape[1],spec.inputShape[2]]
  for d in spec.inputShape:
    if d <= 0 or d > int(high(cint)):
      raise newException(OpenClError,"CNN input must be positive CHW int32 geometry")
  for stage in spec.layers:
    if stage.config.groups != 1 or stage.config.dilationH != 1 or stage.config.dilationW != 1:
      raise newException(OpenClError,"CNN model bridge requires groups=1 and unit dilation")
    shape = conv2dOutputShape(shape,stage.weightShape,stage.config)
    if stage.pooling:
      shape = pool2dOutputShape(shape,stage.pool)
    elif stage.pool != OpenClPool2dConfig():
      raise newException(OpenClError,"Inactive pooling must have canonical empty metadata")
  let width = checkedCount(shape)
  if width > int(high(cint)) or width != flattenedWidth:
    raise newException(OpenClError,"CNN Flatten width does not match the first Dense layer")

proc validateNetworkParameters(weights,biases: openArray[Tensor]; spec: OpenClCnnSpec) =
  let count = spec.layers.len
  if weights.len <= count or weights.len != biases.len:
    raise newException(OpenClError,"Expected Conv/ReLU prefix and at least one Dense output")
  for i,w in weights:
    checkTensor(w)
    checkTensor(biases[i])
    let ws = w.shape
    if i < count:
      if ws != @(spec.layers[i].weightShape) or biases[i].shape != @[ws[0]]:
        raise newException(OpenClError,"CNN parameter geometry differs from its topology")
    else:
      if ws.len != 2 or ws[0] <= 0 or ws[1] <= 0 or biases[i].shape != @[ws[1]]:
        raise newException(OpenClError,"Invalid OpenCL Dense parameter shape")
      if i > count and weights[i-1].shape[1] != ws[0]:
        raise newException(OpenClError,"OpenCL Dense layers do not compose")
    discard checkedCount(ws)
  validateCnnSpec(spec,weights[count].shape[0])
