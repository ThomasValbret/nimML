## Explicit precision-aware forward entry points. Existing APIs are untouched.
## Call once per operation; compile-time type specialization in the hot kernel.
import std/options
import ../core/[dtype, tensor]
import ../runtime/precision_policy
import ./[gemm, reduce, mixed_matmul, typed_reduce]

export precision_policy, typed_reduce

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

template requireOutput(R: typedesc; plan: PrecisionPlan) =
  when not (R is float32 or R is float64):
    {.error: "precision reduction output requires float32 or float64".}
  if resultType(plan.spec) != dtypeOf(R):
    raise newException(PrecisionError,"requested result type differs from precision spec")

template requireFloating(T: typedesc) =
  when not (T is Float16 or T is BFloat16 or T is float32 or T is float64):
    {.error: "precision reduction requires floating storage".}

proc sumPrecisionAs*[A,R](a: TensorOf[A]; policy: PrecisionPolicy;
    output: typedesc[R]; layerSpec = none(PrecisionSpec)): R =
  requireFloating(A)
  let plan = resolvePrecision(policy, precisionSum, dtypeOf(A), dtypeOf(A),
                              layerSpec=layerSpec)
  requireOutput(R,plan)
  checkTensor(a)
  if a.requiresGrad: raise newException(PrecisionError,"precisionSum is raw forward only")
  if plan.route == precisionLegacyDispatch:
    when A is float32: return R(sum(a))
    else: raise newException(PrecisionError,"invalid legacy sum route")
  if arithmeticType(plan.spec) == dtFloat32:
    if accumulationType(plan.spec) == dtFloat32: return R(sumAs(a,float32,float32))
    return R(sumAs(a,float32,float64))
  if accumulationType(plan.spec) == dtFloat32: return R(sumAs(a,float64,float32))
  R(sumAs(a,float64,float64))

proc dotPrecisionAs*[A,B,R](a: TensorOf[A]; b: TensorOf[B];
    policy: PrecisionPolicy; output: typedesc[R]; layerSpec = none(PrecisionSpec)): R =
  requireFloating(A)
  requireFloating(B)
  let plan = resolvePrecision(policy, precisionDot, dtypeOf(A), dtypeOf(B),
                              layerSpec=layerSpec)
  requireOutput(R,plan)
  checkTensor(a)
  checkTensor(b)
  if a.requiresGrad or b.requiresGrad or a.numel != b.numel:
    raise newException(PrecisionError,"incompatible raw dot operands")
  if plan.route == precisionLegacyDispatch:
    when A is float32 and B is float32: return R(dot(a,b))
    else: raise newException(PrecisionError,"invalid legacy dot route")
  if arithmeticType(plan.spec) == dtFloat32:
    if accumulationType(plan.spec) == dtFloat32: return R(dotAs(a,b,float32,float32))
    return R(dotAs(a,b,float32,float64))
  if accumulationType(plan.spec) == dtFloat32: return R(dotAs(a,b,float64,float32))
  R(dotAs(a,b,float64,float64))

proc sumPrecision*[A](a: TensorOf[A]; policy: PrecisionPolicy;
                      layerSpec = none(PrecisionSpec)): float32 =
  sumPrecisionAs(a,policy,float32,layerSpec)

proc dotPrecision*[A,B](a: TensorOf[A]; b: TensorOf[B];
    policy: PrecisionPolicy; layerSpec = none(PrecisionSpec)): float32 =
  dotPrecisionAs(a,b,policy,float32,layerSpec)

proc momentsPrecisionAs*[A,R](a: TensorOf[A]; policy: PrecisionPolicy;
    output: typedesc[R]; layerSpec = none(PrecisionSpec)): TypedMoments[R] =
  requireFloating(A)
  let plan = resolvePrecision(policy, precisionMoments, dtypeOf(A), dtypeOf(A),
                              layerSpec=layerSpec)
  requireOutput(R,plan)
  checkTensor(a)
  if a.requiresGrad: raise newException(PrecisionError,"precisionMoments is raw forward only")
  if arithmeticType(plan.spec) == dtFloat32:
    let m = momentsAs(a,float32)
    return TypedMoments[R](count:m.count,mean:R(m.mean),variance:R(m.variance))
  let m = momentsAs(a,float64)
  TypedMoments[R](count:m.count,mean:R(m.mean),variance:R(m.variance))

proc logSumExpPrecisionAs*[A,R](a: TensorOf[A]; policy: PrecisionPolicy;
    output: typedesc[R]; layerSpec = none(PrecisionSpec)): R =
  requireFloating(A)
  let plan = resolvePrecision(policy, precisionLogSumExp, dtypeOf(A), dtypeOf(A),
                              layerSpec=layerSpec)
  requireOutput(R,plan)
  checkTensor(a)
  if a.requiresGrad: raise newException(PrecisionError,"precisionLogSumExp is raw forward only")
  if arithmeticType(plan.spec) == dtFloat32: return R(logSumExpAs(a,float32))
  R(logSumExpAs(a,float64))
