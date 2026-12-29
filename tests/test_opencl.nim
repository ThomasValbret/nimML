## Executes actual OpenCL C kernels. Required device absence is a FAILURE.
## NIMML_OPENCL_TEST_DEVICE=cpu selects PoCL for CI, not a physical GPU claim.
import std/[math,os,json]
import nimml/core/[tensor,autograd]
import nimml/gpu

template rejected(body: untyped) =
  block:
    var failed = false
    try: body
    except OpenClError: failed = true
    doAssert failed

proc closeEnough(value: float32; expected: float64) =
  doAssert classify(float64(value)) notin {fcNan,fcInf,fcNegInf}
  doAssert abs(float64(value)-expected) <= 3e-5 + 2e-5*abs(expected),
    $value & " != " & $expected

proc patterned(dims: openArray[int]): Tensor =
  result = empty(dims)
  for i in 0..<result.numel:
    result.basePtr[i] = float32((i*17+3) mod 29-14)/32'f32

let selection = getEnv("NIMML_OPENCL_TEST_DEVICE","gpu")
doAssert selection in ["cpu","gpu"], "select cpu or gpu explicitly"
let kind = if selection == "cpu": oclCpuTest else: oclGpu
let devices = openClDevices(kind)
doAssert devices.len > 0, "Required OpenCL device unavailable: " & selection
let ctx = newOpenClContext(deviceKind=kind,memoryLimit=32*1024*1024)
let info = ctx.deviceInfo
doAssert info.isGpu == (kind == oclGpu)
echo "OpenCL device=",info.name," platform=",info.platform," isGpu=",info.isGpu
var cases = 0

block transferAndElementwise:
  let x = patterned([31])
  let y = patterned([31])
  let dx = toDevice(ctx,x)
  let dy = toDevice(ctx,y)
  let added = add(dx,dy)
  let multiplied = multiply(dx,dy)
  let activated = relu(dx)
  let a = toCpu(added)
  let m = toCpu(multiplied)
  let r = toCpu(activated)
  for i in 0..<31:
    closeEnough(a[i],float64(x[i])+float64(y[i]))
    closeEnough(m[i],float64(x[i])*float64(y[i]))
    closeEnough(r[i],max(0.0,float64(x[i])))
  let original = x[0]
  x[0] = 100
  doAssert toCpu(dx)[0] == original
  var changedShape = dx.shape
  changedShape[0] = 1
  doAssert dx.shape == @[31]
  let wrongShape = toDevice(ctx,zeros([1,31]))
  rejected: discard add(dx,wrongShape)
  for t in [dx,dy,added,multiplied,activated,wrongShape]: close(t)
  close(dx)
  rejected: discard toCpu(dx)
  inc cases

block viewsAndEmpty:
  for x in [patterned([4,7]).transpose,
            patterned([6,9]).slice(0,1,5).slice(1,2,7),
            zeros([0,5]),full(newSeq[int](),2'f32)]:
    let device = toDevice(ctx,x)
    let actual = toCpu(device)
    let reference = x.contiguous
    doAssert actual.shape == x.shape
    for i in 0..<x.numel: doAssert actual.basePtr[i] == reference.basePtr[i]
    close(device)
    inc cases
  let tracked = ones([2,3])
  tracked.requiresGrad = true
  rejected: discard toDevice(ctx,tracked)
  let detached = toDevice(ctx,tracked.detach)
  close(detached)

block multiplication:
  for (m,k,n) in [(1,3,7),(9,17,11),(16,16,16),(33,0,17),
                  (0,7,5),(65,63,129)]:
    let a = patterned([m,k])
    let b = patterned([n,k]).transpose
    let da = toDevice(ctx,a)
    let db = toDevice(ctx,b)
    let dc = matmul(da,db)
    let c = toCpu(dc)
    doAssert c.shape == @[m,n]
    for i in 0..<m:
      for j in 0..<n:
        var expected = 0.0
        for z in 0..<k: expected += float64(a[i,z])*float64(b[z,j])
        closeEnough(c[i,j],expected)
    for t in [da,db,dc]: close(t)
    inc cases

block denseInference:
  let x = patterned([9,17])
  let weight = patterned([17,11])
  let bias = patterned([11])
  let dx = toDevice(ctx,x)
  let dw = toDevice(ctx,weight)
  let db = toDevice(ctx,bias)
  for activation in [false,true]:
    let prediction = dense(dx,dw,db,useRelu=activation)
    let actual = toCpu(prediction)
    for i in 0..<9:
      for j in 0..<11:
        var expected = float64(bias[j])
        for k in 0..<17: expected += float64(x[i,k])*float64(weight[k,j])
        if activation: expected = max(0.0,expected)
        closeEnough(actual[i,j],expected)
    close(prediction)
    inc cases
  rejected: discard matmul(dw,dx)
  rejected: discard dense(dx,dw,dx)
  for t in [dx,dw,db]: close(t)

doAssert ctx.deviceBytes == 0
block crossContext:
  let other = newOpenClContext(deviceKind=kind)
  let a = toDevice(ctx,ones([2,2]))
  let b = toDevice(other,ones([2,2]))
  rejected: discard add(a,b)
  rejected: discard matmul(a,b)
  close(a)
  close(other)
  rejected: discard toCpu(b)
  close(b)
  doAssert other.deviceBytes == 0
  inc cases

block budget:
  let small = newOpenClContext(deviceKind=kind,memoryLimit=16)
  let a = toDevice(small,ones([4]))
  doAssert small.deviceBytes == 16
  var limited = false
  try: discard relu(a)
  except OpenClMemoryError: limited = true
  doAssert limited and small.deviceBytes == 16
  close(a)
  doAssert small.deviceBytes == 0
  close(small)
  inc cases

proc retainedContext(deviceKind: OpenClDeviceKind): OpenClTensor =
  let local = newOpenClContext(deviceKind=deviceKind)
  toDevice(local,ones([3]))
block lifetime:
  let surviving = retainedContext(kind)
  doAssert toCpu(surviving)[2] == 1'f32
  close(surviving)
  let held = toDevice(ctx,ones([3]))
  close(ctx)
  close(ctx)
  rejected: synchronize(ctx)
  rejected: discard toCpu(held)
  rejected: discard toDevice(ctx,ones([3]))
  doAssert ctx.deviceBytes == 12
  close(held)
  doAssert ctx.deviceBytes == 0
  inc cases

if kind == oclCpuTest and openClDevices(oclGpu).len == 0:
  # The CPU ICD used above must not become an implicit GPU substitute.
  var unavailable = false
  try: discard newOpenClContext()
  except OpenClUnavailableError: unavailable = true
  doAssert unavailable

let report = %*{"schema":"nimml-opencl-qualification/v1","cases":cases,
  "device":info.name,"vendor":info.vendor,"platform":info.platform,
  "version":info.version,"is_gpu":info.isGpu,"selection":selection,
  "global_memory_bytes":info.globalMemoryBytes,"max_allocation_bytes":info.maxAllocationBytes,
  "nim_version":NimVersion,"commit":getEnv("GITHUB_SHA"),"passed":true}
let path = getEnv("NIMML_OPENCL_REPORT")
if path.len > 0: writeFile(path,$report & "\n")
echo "PASS OpenCL numeric/ownership qualification: ", cases," cases, isGpu=",info.isGpu
