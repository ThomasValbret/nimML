## Compact CPU contraction: read compact operands directly, multiply/accumulate in FP32.
## No temporary full-size FP32 expansion. Supports strided matrices.
import ../core/[tensor, float16]
import ../backend/precision/compact_contract
import ../backend/cpu_features

var lastReduced {.threadvar.}: CompactStats

proc lastReducedContractionStats*(): CompactStats = lastReduced

proc matmulReduced*[A,B](a: TensorOf[A]; b: TensorOf[B]): Tensor =
  when not ((A is Float16 or A is BFloat16 or A is float32) and
            (B is Float16 or B is BFloat16 or B is float32) and
            (A is Float16 or A is BFloat16 or B is Float16 or B is BFloat16)):
    {.error: "matmulReduced requires a 16-bit float operand and floating types".}
  checkTensor(a)
  checkTensor(b)
  if a.shape.len != 2 or b.shape.len != 2 or a.shape[1] != b.shape[0]:
    raise newException(TensorError,"matmulReduced: incompatible matrices")
  let m = a.shape[0]
  let k = a.shape[1]
  let n = b.shape[1]
  lastReduced = CompactStats(isa:isaScalar)
  result = empty([m,n])
  if m == 0 or n == 0: return
  if k == 0:
    for i in 0..<result.numel: result.basePtr[i] = 0
    return
  let ap = a.unsafeStorage.data
  let bp = b.unsafeStorage.data
  let cp = result.basePtr
  let ar = a.strides[0]
  let ac = a.strides[1]
  let br = b.strides[0]
  let bc = b.strides[1]
  template scalarCell(i,j: int) =
    block:
      var acc = 0.0'f32
      for p in 0..<k:
        var product {.volatile.}: float32 =
          toFloat32(ap[a.offset+i*ar+p*ac]) * toFloat32(bp[b.offset+p*br+j*bc])
        acc += product
      cp[i*n+j] = acc
  compactContraction(lastReduced,result,a,b,m,k,n,ar,ac,br,bc,false,false,scalarCell)
