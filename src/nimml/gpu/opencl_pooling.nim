## Included after training/convolution primitives. Finite-only NCHW pooling.
## Pure owned outputs; max backward uses unchanged forward input, not FP32 indices.
const poolHeader = currentSourcePath().parentDir / "../backend/opencl/pooling.h"
type
  OpenClPoolKind* = enum oclMaxPool,oclAvgPool
  OpenClPool2dConfig* = object
    kernelH*,kernelW*,strideH*,strideW*: int
    kind*: OpenClPoolKind
  NativePoolSpec {.importc:"nml_cl_pool2d_spec",bycopy,header:poolHeader.} = object
    n,c,h,w,kh,kw,sh,sw,mode: cint

proc nativePool(x,g: ptr NativeBuffer; spec: ptr NativePoolSpec; backward: cint;
    output: ptr ptr NativeBuffer; err: ptr char; cap: csize_t): cint
  {.cdecl,importc:"nml_cl_pool2d",header:poolHeader,raises:[].}

proc checkPoolConfig(config: OpenClPool2dConfig) =
  for d in [config.kernelH,config.kernelW,config.strideH,config.strideW]:
    if d <= 0 or d > int(high(cint)):
      raise newException(OpenClError,"Pooling windows/strides must fit positive int32")
  if ord(config.kind) notin 0..1:
    raise newException(OpenClError,"Unknown pooling kind")

proc openClPool2dConfig*(kernelH,kernelW: int; strideH = -1; strideW = -1;
                        kind=oclMaxPool): OpenClPool2dConfig =
  ## -1 means the corresponding window extent; other nonpositive strides fail.
  result = OpenClPool2dConfig(kernelH:kernelH,kernelW:kernelW,
    strideH:(if strideH == -1: kernelH else: strideH),
    strideW:(if strideW == -1: kernelW else: strideW),kind:kind)
  checkPoolConfig(result)

proc pool2dOutputShape*(inputShape: openArray[int]; config: OpenClPool2dConfig): seq[int] =
  checkPoolConfig(config)
  if inputShape.len != 4:
    raise newException(OpenClError,"Pooling requires rank-4 NCHW input")
  discard checkedCount(inputShape)
  for i in 1..3:
    if inputShape[i] <= 0:
      raise newException(OpenClError,"Pooling channels and spatial dimensions must be positive")
  if config.kernelH > inputShape[2] or config.kernelW > inputShape[3]:
    raise newException(OpenClError,"Pooling window exceeds input")
  result = @[inputShape[0],inputShape[1],
    (inputShape[2]-config.kernelH) div config.strideH+1,
    (inputShape[3]-config.kernelW) div config.strideW+1]
  discard checkedCount(result)

proc poolOperation(x,upstream: OpenClTensor; config: OpenClPool2dConfig;
                   backward: bool; inputsValidated=false): OpenClTensor =
  requireTensor(x)
  let outputShape = pool2dOutputShape(x.dims,config)
  if backward:
    requirePair(x,upstream)
    if upstream.dims != outputShape:
      raise newException(OpenClError,"Pooling upstream shape mismatch")
  # Only the private training engine may reuse its immediately preceding
  # finite proof for unchanged inputs. Public calls always validate.
  if not inputsValidated:
    if backward: requireFiniteGroup([x,upstream])
    else: requireFinite(x)
  var spec = NativePoolSpec(n:cint(x.dims[0]),c:cint(x.dims[1]),h:cint(x.dims[2]),
    w:cint(x.dims[3]),kh:cint(config.kernelH),kw:cint(config.kernelW),
    sh:cint(config.strideH),sw:cint(config.strideW),mode:cint(ord(config.kind)))
  let grad = if backward: upstream.native else: nil
  result = outputTensor(x.owner,if backward: x.dims else: outputShape)
  var error: ErrorBuffer
  try:
    checked(nativePool(x.native,grad,addr spec,cint(ord(backward)),addr result.native,
      addr error[0],csize_t(error.len)),error)
    requireFinite(result)
  except:
    close(result)
    raise

proc pool2d*(x: OpenClTensor; config: OpenClPool2dConfig): OpenClTensor =
  ## Floor output geometry, no padding/dilation/ceil mode. Max ties select the
  ## first row-major entry, including signed zero; averaging divides by area.
  poolOperation(x,nil,config,false)

proc pool2dBackward*(x,upstream: OpenClTensor; config: OpenClPool2dConfig): OpenClTensor =
  ## x must be the unchanged forward input. Overlapping windows accumulate
  ## in output row-major order, without atomics or host tensor readback.
  poolOperation(x,upstream,config,true)
