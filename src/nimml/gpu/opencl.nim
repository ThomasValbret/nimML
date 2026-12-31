## Optional, explicit OpenCL FP32 tensors. Linux only in this first backend.
## Ordinary Tensor/Model/autograd remain CPU-only; no silent host fallback.
## Device buffers do not expose basePtr and cannot enter CPU kernels.
import std/os
import ../core/tensor

when not defined(linux):
  {.error: "NimML OpenCL currently supports Linux; the CPU API remains portable".}

const bridgeHeader = currentSourcePath().parentDir / "../backend/opencl/bridge.h"
const bridgeSource = currentSourcePath().parentDir / "../backend/opencl/bridge.c"
{.compile: bridgeSource.}
{.passL: "-ldl -pthread".}

type
  NativeContext {.importc: "nml_cl_context", incompleteStruct, header: bridgeHeader.} = object
  NativeBuffer {.importc: "nml_cl_buffer", incompleteStruct, header: bridgeHeader.} = object
  NativeInfo {.importc: "nml_cl_info", bycopy, header: bridgeHeader.} = object
    name, vendor, platform, version: array[256,char]
    global_bytes, max_alloc_bytes: uint64
    is_gpu: cint
  ErrorBuffer = array[2048,char]

{.push cdecl, header: bridgeHeader, raises: [].}
proc nativeProbe(lib: cstring; cpuTest, index: cint; info: ptr NativeInfo;
                 count: ptr cint; err: ptr char; cap: csize_t): cint {.importc: "nml_cl_probe".}
proc nativeOpen(lib: cstring; cpuTest, index: cint; limit: csize_t;
                output: ptr ptr NativeContext; info: ptr NativeInfo;
                err: ptr char; cap: csize_t): cint {.importc: "nml_cl_open".}
proc nativeClose(ctx: ptr NativeContext; err: ptr char; cap: csize_t): cint {.importc: "nml_cl_close".}
proc nativeRelease(ctx: ptr NativeContext) {.importc: "nml_cl_release".}
proc nativeSync(ctx: ptr NativeContext; err: ptr char; cap: csize_t): cint {.importc: "nml_cl_sync".}
proc nativeUsed(ctx: ptr NativeContext): csize_t {.importc: "nml_cl_used".}
proc nativeUpload(ctx: ptr NativeContext; data: pointer; count: csize_t;
                  output: ptr ptr NativeBuffer; err: ptr char; cap: csize_t): cint {.importc: "nml_cl_upload".}
proc nativeDownload(buf: ptr NativeBuffer; data: pointer; count: csize_t;
                    err: ptr char; cap: csize_t): cint {.importc: "nml_cl_download".}
proc nativeBufferRelease(buf: ptr NativeBuffer) {.importc: "nml_cl_buffer_release".}
proc nativeElementwise(a,b: ptr NativeBuffer; op: cint; output: ptr ptr NativeBuffer;
                       err: ptr char; cap: csize_t): cint {.importc: "nml_cl_elementwise".}
proc nativeMatmul(a,b: ptr NativeBuffer; m,k,n: cint; output: ptr ptr NativeBuffer;
                  err: ptr char; cap: csize_t): cint {.importc: "nml_cl_matmul".}
proc nativeBias(a,b: ptr NativeBuffer; width,useRelu: cint;
                err: ptr char; cap: csize_t): cint {.importc: "nml_cl_bias".}
{.pop.}

type
  OpenClError* = object of ValueError
  OpenClUnavailableError* = object of OpenClError
  OpenClMemoryError* = object of OpenClError
  OpenClDeviceKind* = enum
    oclGpu, oclCpuTest ## CPU test must be requested explicitly; never automatic.
  OpenClDevice* = object
    index*: int
    name*, vendor*, platform*, version*: string
    isGpu*: bool
    globalMemoryBytes*, maxAllocationBytes*: uint64
  OpenClContextObj = object
    native: ptr NativeContext
    info: OpenClDevice
    closed: bool
  OpenClContext* = ref OpenClContextObj

proc `=destroy`(value: var OpenClContextObj) =
  if value.native != nil:
    nativeRelease(value.native)
    value.native = nil
  `=destroy`(value.info)
proc `=copy`(dest: var OpenClContextObj; source: OpenClContextObj) {.error.}

type
  OpenClTensorObj = object
    native: ptr NativeBuffer
    owner: OpenClContext
    dims: seq[int]
    count: int
  OpenClTensor* = ref OpenClTensorObj

proc `=destroy`(value: var OpenClTensorObj) =
  if value.native != nil:
    nativeBufferRelease(value.native)
    value.native = nil
  `=destroy`(value.dims)
  `=destroy`(value.owner)
proc `=copy`(dest: var OpenClTensorObj; source: OpenClTensorObj) {.error.}

proc checked(status: cint; error: var ErrorBuffer) =
  if status == 0: return
  let message = $cast[cstring](addr error[0])
  case status
  of 1: raise newException(OpenClUnavailableError,message)
  of 3: raise newException(OpenClMemoryError,message)
  else: raise newException(OpenClError,message)

proc describe(info: var NativeInfo; index: int): OpenClDevice =
  OpenClDevice(index:index, name: $cast[cstring](addr info.name[0]),
    vendor: $cast[cstring](addr info.vendor[0]),
    platform: $cast[cstring](addr info.platform[0]),
    version: $cast[cstring](addr info.version[0]), isGpu: info.is_gpu != 0,
    globalMemoryBytes:info.global_bytes, maxAllocationBytes:info.max_alloc_bytes)

proc openClDevices*(deviceKind=oclGpu; libraryPath=""): seq[OpenClDevice] =
  ## Missing loader/platform/device returns an empty list. Other driver
  ## failures raise OpenClError. An explicit libraryPath never falls back.
  var error: ErrorBuffer
  var count: cint
  let status = nativeProbe(libraryPath.cstring,cint(ord(deviceKind)),-1,nil,
                           addr count,addr error[0],csize_t(error.len))
  if status == 1: return @[]
  checked(status,error)
  for i in 0..<int(count):
    var info: NativeInfo
    checked(nativeProbe(libraryPath.cstring,cint(ord(deviceKind)),cint(i),
                         addr info,addr count,addr error[0],csize_t(error.len)),error)
    result.add(describe(info,i))

proc openClAvailable*(deviceKind=oclGpu; libraryPath=""): bool =
  ## Discovery, not a guarantee of successful allocation/kernel build.
  openClDevices(deviceKind,libraryPath).len > 0

proc newOpenClContext*(deviceIndex=0; deviceKind=oclGpu; memoryLimit=0;
                       libraryPath=""): OpenClContext =
  ## Default selection requires an actual GPU. All commands are synchronous.
  ## memoryLimit bounds live plus idle cached device-buffer payload, not driver overhead.
  if deviceIndex < 0 or deviceIndex > int(high(cint)) or memoryLimit < 0:
    raise newException(OpenClError,"Invalid OpenCL device index or memory limit")
  new(result)
  var error: ErrorBuffer
  var info: NativeInfo
  checked(nativeOpen(libraryPath.cstring,cint(ord(deviceKind)),cint(deviceIndex),
                      csize_t(memoryLimit),addr result.native,addr info,
                      addr error[0],csize_t(error.len)),error)
  result.info = describe(info,deviceIndex)

proc requireContext(ctx: OpenClContext) =
  if ctx == nil or ctx.native == nil or ctx.closed:
    raise newException(OpenClError,"OpenCL context is nil or closed")

proc requireTensor(t: OpenClTensor) =
  if t == nil or t.native == nil:
    raise newException(OpenClError,"OpenCL tensor is nil or closed")
  requireContext(t.owner)

proc deviceInfo*(ctx: OpenClContext): OpenClDevice =
  requireContext(ctx)
  ctx.info

proc isClosed*(ctx: OpenClContext): bool =
  ctx == nil or ctx.native == nil or ctx.closed

proc deviceBytes*(ctx: OpenClContext): int =
  ## Live logical payload only (excludes optional idle cache). Remains readable
  ## after close; outstanding buffers release their allocations separately.
  if ctx == nil or ctx.native == nil: return 0
  int(nativeUsed(ctx.native))

proc close*(ctx: OpenClContext) =
  ## Idempotent. Invalidate operations, but retain native ownership until
  ## outstanding tensors are released. No dangling buffers after close.
  if ctx == nil or ctx.native == nil or ctx.closed: return
  ctx.closed = true
  var error: ErrorBuffer
  checked(nativeClose(ctx.native,addr error[0],csize_t(error.len)),error)

proc close*(t: OpenClTensor) =
  if t == nil or t.native == nil: return
  nativeBufferRelease(t.native)
  t.native = nil
  t.owner = nil

proc synchronize*(ctx: OpenClContext) =
  requireContext(ctx)
  var error: ErrorBuffer
  checked(nativeSync(ctx.native,addr error[0],csize_t(error.len)),error)

proc checkedCount(dims: openArray[int]): int =
  var hasZero = false
  for d in dims:
    if d < 0 or d > int(high(cint)):
      raise newException(OpenClError,"OpenCL dimensions must fit nonnegative int32")
    if d == 0: hasZero = true
  if hasZero: return 0
  result = 1
  for d in dims:
    if result > (high(int) div sizeof(float32)) div d:
      raise newException(OpenClError,"OpenCL tensor byte size overflow")
    result *= d

proc outputTensor(ctx: OpenClContext; dims: openArray[int]): OpenClTensor =
  requireContext(ctx)
  let count = checkedCount(dims)
  new(result)
  result.owner = ctx
  result.dims = @dims
  result.count = count

proc shape*(t: OpenClTensor): seq[int] =
  requireTensor(t)
  result = newSeq[int](t.dims.len)
  for i,d in t.dims: result[i] = d

proc numel*(t: OpenClTensor): int =
  requireTensor(t)
  t.count

proc toDevice*(ctx: OpenClContext; x: Tensor): OpenClTensor =
  ## Pack a CPU view and make an owned, blocking copy. Requires detached input:
  ## this first backend cannot propagate gradients across device transfers.
  requireContext(ctx)
  checkTensor(x)
  if x.requiresGrad:
    raise newException(OpenClError,"OpenCL autograd is not implemented; detach the CPU input explicitly")
  result = outputTensor(ctx,x.shape)
  let contiguous = x.contiguous
  var error: ErrorBuffer
  checked(nativeUpload(ctx.native,contiguous.basePtr,csize_t(result.count),
                        addr result.native,addr error[0],csize_t(error.len)),error)

proc toCpu*(x: OpenClTensor): Tensor =
  requireTensor(x)
  result = empty(x.dims)
  var error: ErrorBuffer
  checked(nativeDownload(x.native,result.basePtr,csize_t(x.count),
                          addr error[0],csize_t(error.len)),error)

proc requirePair(a,b: OpenClTensor) =
  requireTensor(a)
  requireTensor(b)
  if a.owner != b.owner:
    raise newException(OpenClError,"OpenCL operands must belong to the same context")

proc elementwise(a,b: OpenClTensor; op: cint): OpenClTensor =
  requirePair(a,b)
  if a.dims != b.dims:
    raise newException(OpenClError,"OpenCL elementwise shapes must match (no broadcasting yet)")
  result = outputTensor(a.owner,a.dims)
  var error: ErrorBuffer
  checked(nativeElementwise(a.native,b.native,op,addr result.native,
                             addr error[0],csize_t(error.len)),error)

proc add*(a,b: OpenClTensor): OpenClTensor = elementwise(a,b,0)
proc multiply*(a,b: OpenClTensor): OpenClTensor = elementwise(a,b,1)
proc relu*(x: OpenClTensor): OpenClTensor = elementwise(x,x,2)

proc matmul*(a,b: OpenClTensor): OpenClTensor =
  requirePair(a,b)
  if a.dims.len != 2 or b.dims.len != 2 or a.dims[1] != b.dims[0]:
    raise newException(OpenClError,"OpenCL matmul requires compatible rank-2 operands")
  result = outputTensor(a.owner,[a.dims[0],b.dims[1]])
  var error: ErrorBuffer
  checked(nativeMatmul(a.native,b.native,cint(a.dims[0]),cint(a.dims[1]),
                        cint(b.dims[1]),addr result.native,addr error[0],csize_t(error.len)),error)

proc dense*(x,weight,bias: OpenClTensor; useRelu=false): OpenClTensor =
  ## Forward x @ weight + bias, optionally ReLU. Intermediates stay
  ## on the selected device; no cached weights or CPU operations.
  requirePair(x,weight)
  requirePair(x,bias)
  if x.dims.len != 2 or weight.dims.len != 2 or x.dims[1] != weight.dims[0] or
      bias.dims != @[weight.dims[1]]:
    raise newException(OpenClError,"OpenCL dense shape mismatch")
  result = matmul(x,weight)
  var error: ErrorBuffer
  try:
    checked(nativeBias(result.native,bias.native,cint(weight.dims[1]),
                        cint(ord(useRelu)),addr error[0],csize_t(error.len)),error)
  except:
    close(result)
    raise

# Training includes the convolution primitives before the common network engine.
include ./opencl_training
include ./opencl_state
