## Included by opencl.nim. Explicit resident NCHW cross-correlation and VJP.
## Pure primitives: no hidden cache, autograd registration or optimizer update.
const convHeader = currentSourcePath().parentDir / "../backend/opencl/convolution.h"

type
  NativeConvSpec {.importc:"nml_cl_conv2d_spec",bycopy,header:convHeader.} = object
    n,ci,h,w,co,kh,kw,sh,sw,ph,pw,dh,dw,groups: cint
  OpenClConv2dConfig* = object
    strideH*,strideW*,paddingH*,paddingW*,dilationH*,dilationW*,groups*: int
  OpenClConv2dGrads* = object
    input*,weight*,bias*: OpenClTensor

proc nativeConv(x,w,b: ptr NativeBuffer; spec: ptr NativeConvSpec;
                output: ptr ptr NativeBuffer; err: ptr char; cap: csize_t): cint
  {.cdecl,importc:"nml_cl_conv2d",header:convHeader,raises:[].}
proc nativeConvBackward(x,w,g: ptr NativeBuffer; spec: ptr NativeConvSpec;
                dx,dw,db: ptr ptr NativeBuffer; err: ptr char; cap: csize_t): cint
  {.cdecl,importc:"nml_cl_conv2d_backward",header:convHeader,raises:[].}

proc checkConvConfig(c: OpenClConv2dConfig) =
  for value in [c.strideH,c.strideW,c.dilationH,c.dilationW,c.groups]:
    if value <= 0 or value > int(high(cint)):
      raise newException(OpenClError,"Convolution strides, dilations and groups must fit positive int32")
  for value in [c.paddingH,c.paddingW]:
    if value < 0 or value > int(high(cint)):
      raise newException(OpenClError,"Convolution padding must fit nonnegative int32")

proc openClConv2dConfig*(strideH=1; strideW=1; paddingH=0; paddingW=0;
                        dilationH=1; dilationW=1; groups=1): OpenClConv2dConfig =
  result = OpenClConv2dConfig(strideH:strideH,strideW:strideW,
    paddingH:paddingH,paddingW:paddingW,dilationH:dilationH,dilationW:dilationW,groups:groups)
  checkConvConfig(result)

proc convExtent(size,kernel,pad,stride,dilation: int): int =
  # All inputs fit int32; the effective kernel and padded extent fit int64.
  let effective = (int64(kernel)-1)*int64(dilation)+1
  let available = int64(size)+2*int64(pad)
  if effective > available:
    raise newException(OpenClError,"Convolution effective kernel exceeds padded input")
  let count = (available-effective) div int64(stride)+1
  if count > int64(high(cint)):
    raise newException(OpenClError,"Convolution output dimension exceeds int32")
  int(count)

proc conv2dOutputShape*(inputShape,weightShape: openArray[int];
                       config=openClConv2dConfig()): seq[int] =
  ## Shape-only check; does not allocate device storage. Empty N is supported,
  ## but channels, spatial dimensions and kernel dimensions must be positive.
  checkConvConfig(config)
  if inputShape.len != 4 or weightShape.len != 4:
    raise newException(OpenClError,"Convolution requires NCHW input and OIHW weights")
  discard checkedCount(inputShape)
  discard checkedCount(weightShape)
  for i in 1..3:
    if inputShape[i] <= 0:
      raise newException(OpenClError,"Convolution channels and spatial sizes must be positive")
  for value in weightShape:
    if value <= 0: raise newException(OpenClError,"Convolution weights must be nonempty")
  if inputShape[1] mod config.groups != 0 or weightShape[0] mod config.groups != 0 or
      weightShape[1] != inputShape[1] div config.groups:
    raise newException(OpenClError,"Convolution channel/group mismatch")
  result = @[inputShape[0],weightShape[0],
    convExtent(inputShape[2],weightShape[2],config.paddingH,config.strideH,config.dilationH),
    convExtent(inputShape[3],weightShape[3],config.paddingW,config.strideW,config.dilationW)]
  discard checkedCount(result)

proc convSpec(x,w: OpenClTensor; c: OpenClConv2dConfig): NativeConvSpec =
  NativeConvSpec(n:cint(x.dims[0]),ci:cint(x.dims[1]),h:cint(x.dims[2]),w:cint(x.dims[3]),
    co:cint(w.dims[0]),kh:cint(w.dims[2]),kw:cint(w.dims[3]),sh:cint(c.strideH),sw:cint(c.strideW),
    ph:cint(c.paddingH),pw:cint(c.paddingW),dh:cint(c.dilationH),dw:cint(c.dilationW),groups:cint(c.groups))

proc conv2d*(x,weight: OpenClTensor; bias: OpenClTensor=nil;
             config=openClConv2dConfig(); useRelu=false): OpenClTensor =
  ## Owns a fresh output. IEEE nonfinite values are not silently sanitized;
  ## training callers can require allFinite before committing candidates.
  requirePair(x,weight)
  let dims = conv2dOutputShape(x.dims,weight.dims,config)
  if bias != nil:
    requirePair(x,bias)
    if bias.dims != @[weight.dims[0]]:
      raise newException(OpenClError,"Convolution bias must have shape [outChannels]")
  var spec = convSpec(x,weight,config)
  let biasHandle = if bias == nil: nil else: bias.native
  var error: ErrorBuffer
  result = outputTensor(x.owner,dims)
  try:
    checked(nativeConv(x.native,weight.native,biasHandle,addr spec,addr result.native,
                       addr error[0],csize_t(error.len)),error)
    if useRelu:
      let linear = result
      result = nil
      try: result = relu(linear)
      finally: close(linear)
  except:
    close(result)
    raise

proc close*(g: OpenClConv2dGrads) =
  close(g.input)
  close(g.weight)
  close(g.bias)

proc conv2dBackward*(x,weight,upstream: OpenClTensor;
    config=openClConv2dConfig(); activation: OpenClTensor=nil): OpenClConv2dGrads =
  ## VJP with caller-supplied forward inputs and upstream gradient.
  ## Optional activation is the matching post-ReLU output; derivative at 0 is 0.
  ## Returns input/weight/bias gradients, including bias gradient for bias-free
  ## forwards. No mutation or accumulation; all allocations clean up on error.
  requirePair(x,weight)
  requirePair(x,upstream)
  let dims = conv2dOutputShape(x.dims,weight.dims,config)
  if upstream.dims != dims:
    raise newException(OpenClError,"Convolution upstream shape mismatch")
  if activation != nil: sameShape(activation,upstream)
  var spec = convSpec(x,weight,config)
  var grad = upstream
  var error: ErrorBuffer
  try:
    if activation != nil: grad = reluBackward(activation,upstream)
    result.input = outputTensor(x.owner,x.dims)
    result.weight = outputTensor(x.owner,weight.dims)
    result.bias = outputTensor(x.owner,[weight.dims[0]])
    checked(nativeConvBackward(x.native,weight.native,grad.native,addr spec,
      addr result.input.native,addr result.weight.native,addr result.bias.native,
      addr error[0],csize_t(error.len)),error)
  except:
    close(result)
    raise
  finally:
    if activation != nil: close(grad)
