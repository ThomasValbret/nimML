## Explicit precision-aware forward entry points. Existing APIs are untouched.
## Call once per operation; compile-time type specialization in the hot kernel.
import std/options
import ../core/[dtype, tensor]
import ../runtime/precision_policy
import ./[gemm, reduce, mixed_matmul]

export precision_policy

proc matmulPrecision*[A, B](a: TensorOf[A]; b: TensorOf[B];
    policy: PrecisionPolicy; layerSpec = none(PrecisionSpec)): Tensor =
  let plan = resolvePrecision(policy, precisionMatmul, dtypeOf(A), dtypeOf(B),
                              layerSpec = layerSpec)
  # Raw math functions cannot silently detach a training graph.
  checkTensor(a)
  checkTensor(b)
  if a.requiresGrad or b.requiresGrad:
    raise newException(PrecisionError, "precisionMatmul is raw forward only")
  if a.shape.len != 2 or b.shape.len != 2 or a.shape[1] != b.shape[0]:
    raise newException(PrecisionError, "incompatible matrices")
  when A is float32 and B is float32:
    if plan.route != precisionLegacyDispatch:
      raise newException(PrecisionError, "invalid F32 route")
    # Existing matmul initializes every output element, including K == 0.
    result = empty([a.shape[0], b.shape[1]])
    matmul(result, a, b)
  elif (A is Float16 or A is BFloat16 or A is float32) and
       (B is Float16 or B is BFloat16 or B is float32):
    if plan.route != precisionCompactScalar:
      raise newException(PrecisionError, "invalid compact route")
    result = matmulReduced(a, b)
  else:
    raise newException(PrecisionError, "unsupported tensor dtype for matmul")

proc sumPrecision*[A](a: TensorOf[A]; policy: PrecisionPolicy;
                      layerSpec = none(PrecisionSpec)): float32 =
  discard resolvePrecision(policy, precisionSum, dtypeOf(A), dtypeOf(A),
                           layerSpec = layerSpec)
  checkTensor(a)
  if a.requiresGrad:
    raise newException(PrecisionError, "precisionSum is raw forward only")
  when A is float32:
    result = sum(a)
  else:
    raise newException(PrecisionError, "unsupported tensor dtype for sum")

proc dotPrecision*[A, B](a: TensorOf[A]; b: TensorOf[B];
    policy: PrecisionPolicy; layerSpec = none(PrecisionSpec)): float32 =
  discard resolvePrecision(policy, precisionDot, dtypeOf(A), dtypeOf(B),
                           layerSpec = layerSpec)
  checkTensor(a)
  checkTensor(b)
  if a.requiresGrad or b.requiresGrad or a.numel != b.numel:
    raise newException(PrecisionError, "incompatible raw dot operands")
  when A is float32 and B is float32:
    result = dot(a,b)
  else:
    raise newException(PrecisionError, "unsupported tensor dtype for dot")
