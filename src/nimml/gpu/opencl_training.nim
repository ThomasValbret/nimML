## Included by opencl.nim: uses its private ownership/validation helpers.
## Manual device primitives and a shared transactional network engine.
import std/math

proc nativeTrain(a,b: ptr NativeBuffer; op,rows,cols: cint; rate: float32;
                 output: ptr ptr NativeBuffer; err: ptr char; cap: csize_t): cint
  {.cdecl, header: bridgeHeader, importc: "nml_cl_train", raises: [].}

type OpenClNumericalError* = object of OpenClError

proc trainOp(a,b: OpenClTensor; op: cint; dims: openArray[int];
             rows=0; cols=0; rate=0'f32): OpenClTensor =
  requirePair(a,b)
  result = outputTensor(a.owner,dims)
  var error: ErrorBuffer
  checked(nativeTrain(a.native,b.native,op,cint(rows),cint(cols),rate,
                       addr result.native,addr error[0],csize_t(error.len)),error)

proc sameShape(a,b: OpenClTensor) =
  requirePair(a,b)
  if a.dims != b.dims:
    raise newException(OpenClError,"OpenCL training shapes must match exactly")

proc reshapeCopy*(x: OpenClTensor; dims: openArray[int]): OpenClTensor =
  ## Fresh device allocation, no host readback or alias. No -1 inference.
  requireTensor(x)
  if checkedCount(dims) != x.count:
    raise newException(OpenClError,"OpenCL reshape must preserve element count")
  trainOp(x,x,7,dims)

proc transpose*(x: OpenClTensor): OpenClTensor =
  ## Owned device-side transpose, not a view and not a host transfer.
  requireTensor(x)
  if x.dims.len != 2:
    raise newException(OpenClError,"OpenCL transpose requires rank 2")
  trainOp(x,x,0,[x.dims[1],x.dims[0]],x.dims[0],x.dims[1])

proc sumRows*(x: OpenClTensor): OpenClTensor =
  requireTensor(x)
  if x.dims.len != 2:
    raise newException(OpenClError,"OpenCL sumRows requires rank 2")
  trainOp(x,x,1,[x.dims[1]],x.dims[0],x.dims[1])

proc reluBackward*(activation,upstream: OpenClTensor): OpenClTensor =
  ## Derivative zero at zero. Nonfinite inputs propagate to finite checks.
  sameShape(activation,upstream)
  trainOp(activation,upstream,2,activation.dims)

proc mseGradient*(prediction,target: OpenClTensor): OpenClTensor =
  ## Mean over ALL coefficients, not only the sample axis.
  sameShape(prediction,target)
  if prediction.count == 0:
    raise newException(OpenClError,"Mean MSE requires nonempty tensors")
  trainOp(prediction,target,3,prediction.dims)

proc partials(a,b: OpenClTensor; op: cint): OpenClTensor =
  let blocks = (a.count-1) div 256+1
  trainOp(a,b,op,[blocks,1])

proc mseLoss*(prediction,target: OpenClTensor): OpenClTensor =
  ## Device scalar [1]. Two-stage ordered FP32 reduction, no float atomics.
  sameShape(prediction,target)
  if prediction.count == 0:
    raise newException(OpenClError,"Mean MSE requires nonempty tensors")
  let chunks = partials(prediction,target,5)
  try: result = sumRows(chunks)
  finally: close(chunks)

proc readScalar(x: OpenClTensor): float32 =
  requireTensor(x)
  if x.count != 1:
    raise newException(OpenClError,"Expected a device scalar")
  var error: ErrorBuffer
  checked(nativeDownload(x.native,addr result,1,addr error[0],csize_t(error.len)),error)

proc allFinite*(x: OpenClTensor): bool =
  ## Device-side checks, with ONE FP32 flag downloaded (no tensor readback).
  requireTensor(x)
  if x.count == 0: return true
  let chunks = partials(x,x,6)
  var flag: OpenClTensor
  try:
    flag = sumRows(chunks)
    result = readScalar(flag) == 0'f32
  finally:
    close(flag)
    close(chunks)

const finiteGroupHeader = currentSourcePath().parentDir / "../backend/opencl/finite_group.h"
proc nativeFiniteGroup(a,b,d: ptr NativeBuffer; output: ptr ptr NativeBuffer;
                       err: ptr char; cap: csize_t): cint
  {.cdecl,header:finiteGroupHeader,importc:"nml_cl_finite_group",raises:[].}

proc allFiniteGroup*(values: openArray[OpenClTensor]): bool =
  ## One device scan and one reduction, one scalar readback for 2–3 tensors.
  ## Shapes may differ. All handles (including empty ones) must be live and
  ## belong to the same context. No host tensor copy, no skipped invalid slot.
  if values.len notin 1..3:
    raise newException(OpenClError,"Finite group requires 1..3 tensors")
  var maximum=0
  for value in values:
    requirePair(values[0],value)
    maximum=max(maximum,value.count)
  if maximum == 0: return true
  if values.len == 1: return allFinite(values[0])
  let blocks=(maximum-1) div 256+1
  let chunks=outputTensor(values[0].owner,[blocks,1])
  var flag: OpenClTensor
  var error: ErrorBuffer
  let third=if values.len==3: values[2].native else: nil
  try:
    checked(nativeFiniteGroup(values[0].native,values[1].native,third,
                              addr chunks.native,addr error[0],csize_t(error.len)),error)
    flag=sumRows(chunks)
    result=readScalar(flag)==0'f32
  finally:
    close(flag)
    close(chunks)

proc requireFinite(x: OpenClTensor) =
  if not allFinite(x):
    raise newException(OpenClNumericalError,"Nonfinite OpenCL training value")

proc requireFiniteGroup(values: openArray[OpenClTensor]) =
  if not allFiniteGroup(values):
    raise newException(OpenClNumericalError,"Nonfinite OpenCL training value")

const decoderFiniteLimit=4096
proc nativeFiniteDirectRead(a,b,d: ptr NativeBuffer; value: ptr float32;
                            err: ptr char; cap: csize_t): cint
  {.cdecl,header:finiteGroupHeader,importc:"nml_cl_finite_direct_read",raises:[].}

proc decoderFiniteGroup(values: openArray[OpenClTensor]) =
  ## Private decoder-only path. Every validation boundary is retained.
  ## On CPU OpenCL, small groups need only one flag buffer and one dispatch.
  ## Larger groups and physical GPUs keep the parallel public reduction.
  if values.len notin 1..3:
    raise newException(OpenClError,"Finite group requires 1..3 tensors")
  var remaining=decoderFiniteLimit
  var eligible=true
  var nonempty=false
  for value in values:
    requirePair(values[0],value)
    nonempty=nonempty or value.count!=0
    if value.count>remaining: eligible=false
    else: remaining-=value.count
  if not nonempty: return
  if values[0].owner.info.isGpu or not eligible:
    requireFiniteGroup(values)
    return
  let second=if values.len>=2: values[1].native else: nil
  let third=if values.len==3: values[2].native else: nil
  var flag= -1'f32
  var error: ErrorBuffer
  # The native call owns the temporary flag until the dependent blocking
  # read completes. No device handle escapes, no separate clFinish.
  checked(nativeFiniteDirectRead(values[0].native,second,third,
    addr flag,addr error[0],csize_t(error.len)),error)
  if flag!=0'f32:
    raise newException(OpenClNumericalError,"Nonfinite OpenCL training value")

proc decoderFinite(x: OpenClTensor) =
  decoderFiniteGroup([x])

include ./opencl_classification

proc checkRate(rate: float32) =
  if classify(rate) in {fcNan,fcInf,fcNegInf} or rate <= 0:
    raise newException(OpenClError,"Learning rate must be finite and positive")

include ./opencl_optimizer

proc sgdCandidate*(value,gradient: OpenClTensor; learningRate: float32): OpenClTensor =
  ## Pure operation: value - learningRate*gradient, no in-place mutation.
  sameShape(value,gradient)
  checkRate(learningRate)
  trainOp(value,gradient,4,value.dims,rate=learningRate)

type OpenClDenseGrads* = object
  input*, weight*, bias*: OpenClTensor

proc close*(g: OpenClDenseGrads) =
  close(g.input)
  close(g.weight)
  close(g.bias)

proc denseBackward*(x,weight,upstream: OpenClTensor;
                    activation: OpenClTensor=nil): OpenClDenseGrads =
  requirePair(x,weight)
  requirePair(x,upstream)
  if x.dims.len != 2 or weight.dims.len != 2 or x.dims[1] != weight.dims[0] or
      upstream.dims != @[x.dims[0],weight.dims[1]]:
    raise newException(OpenClError,"OpenCL Dense backward shape mismatch")
  if activation != nil: sameShape(activation,upstream)
  var grad=upstream
  var leftTranspose,rightTranspose: OpenClTensor
  try:
    if activation != nil: grad=reluBackward(activation,upstream)
    leftTranspose=transpose(x)
    rightTranspose=transpose(weight)
    result.weight=matmul(leftTranspose,grad)
    result.input=matmul(grad,rightTranspose)
    result.bias=sumRows(grad)
  except:
    close(result)
    raise
  finally:
    close(leftTranspose)
    close(rightTranspose)
    if activation != nil: close(grad)

include ./opencl_convolution
include ./opencl_cnn_spec
include ./opencl_network
include ./opencl_profiling
include ./opencl_buffer_cache
include ./opencl_normalization
include ./opencl_attention
include ./opencl_decode
include ./opencl_decoder
