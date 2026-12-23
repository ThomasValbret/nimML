## Scalar CPU oracle: read compact operands directly, multiply/accumulate in FP32.
## No temporary full-size FP32 expansion. Supports strided matrices.
import ../core/[tensor, float16]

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
  result = zeros([m,n])
  if m == 0 or n == 0 or k == 0: return
  let ap = a.basePtr
  let bp = b.basePtr
  let cp = result.basePtr
  let ar = a.strides[0]
  let ac = a.strides[1]
  let br = b.strides[0]
  let bc = b.strides[1]
  for i in 0..<m:
    for j in 0..<n:
      var acc = 0.0'f32
      for p in 0..<k:
        acc += toFloat32(ap[i*ar+p*ac]) * toFloat32(bp[p*br+j*bc])
      cp[i*n+j] = acc
