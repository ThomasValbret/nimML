## Must pass on ordinary Linux without a GPU, SDK or OpenCL ICD.
import nimml/gpu

template rejected(body: untyped) =
  block:
    var failed = false
    try: body
    except OpenClError: failed = true
    doAssert failed

const absent = "/nimml-nonexistent-runtime/libOpenCL.so"
doAssert openClDevices(libraryPath=absent).len == 0
doAssert not openClAvailable(libraryPath=absent)
block:
  var missing = false
  try: discard newOpenClContext(libraryPath=absent)
  except OpenClUnavailableError: missing = true
  doAssert missing
rejected: discard newOpenClContext(deviceIndex= -1)
rejected: discard newOpenClContext(memoryLimit= -1)
let noContext: OpenClContext = nil
let noTensor: OpenClTensor = nil
rejected: synchronize(noContext)
rejected: discard toCpu(noTensor)
rejected: discard relu(noTensor)
close(noContext)
close(noTensor)
doAssert noContext.isClosed
# Probing the actual loader is permitted; it must not allocate a context.
for info in openClDevices(): doAssert info.isGpu
for info in openClDevices(oclCpuTest): doAssert not info.isGpu
echo "PASS optional OpenCL import, absence and invalid-handle contracts"
