## Value-only precision contracts at the operation boundary.
## No global dtype switch, heap allocation, hardware probe or per-element dispatch.
## Registry exposes only implemented raw forward kernels. Unsupported
## requests fail closed; adaptive selection and backward are not implemented yet.
import std/options
import ../core/[dtype, alloc]

type
  PrecisionError* = object of ValueError
  PrecisionOperation* = enum
    precisionMatmul, precisionSum, precisionDot, precisionDense,
    precisionNormalization, precisionAttention, precisionOptimizer,
    precisionMoments, precisionLogSumExp, precisionMatvec
  PrecisionPhase* = enum
    precisionForward, precisionBackward
  PrecisionRoute* = enum
    precisionUnavailable, precisionLegacyDispatch, precisionCompactScalar, precisionTypedScalar, precisionTypedCpu, precisionCompactCpu
  PrecisionSource* = enum
    precisionDefault, precisionLayerOverride, precisionOperationOverride
  PrecisionSpec* = object
    initialized: bool
    lhsType, rhsType, outputType, computeType, accumulatorType: DType
    separateProduct: bool
  PrecisionPolicy* = object
    initialized: bool
    defaults: PrecisionSpec
    allowed: set[DType]
    overrides: array[PrecisionOperation, PrecisionSpec]
    overridden: set[PrecisionOperation]
  PrecisionPlan* = object
    spec*: PrecisionSpec
    route*: PrecisionRoute
    source*: PrecisionSource
    operation*: PrecisionOperation
    phase*: PrecisionPhase

const
  FloatingPrecisions* = {dtFloat16, dtBFloat16, dtFloat32, dtFloat64}

func precisionSpec*(lhs, rhs, output, compute, accumulate: DType;
                    separateProduct = false): PrecisionSpec =
  ## Storage types are exact, not conversion instructions. Compute specifies
  ## arithmetic type, accumulate the reduction type. By default the legacy
  ## backend may fuse multiply-add. An explicit separate product is stricter.
  if not ({lhs, rhs, output, compute, accumulate} <= FloatingPrecisions):
    raise newException(PrecisionError, "precision requires floating dtypes")
  PrecisionSpec(initialized: true, lhsType: lhs, rhsType: rhs,
    outputType: output, computeType: compute, accumulatorType: accumulate,
    separateProduct: separateProduct)

func inputType*(spec: PrecisionSpec): DType = spec.lhsType
func rightInputType*(spec: PrecisionSpec): DType = spec.rhsType
func resultType*(spec: PrecisionSpec): DType = spec.outputType
func arithmeticType*(spec: PrecisionSpec): DType = spec.computeType
func accumulationType*(spec: PrecisionSpec): DType = spec.accumulatorType
func requiresSeparateProduct*(spec: PrecisionSpec): bool = spec.separateProduct

func uniformPrecision*(kind: DType): PrecisionSpec =
  precisionSpec(kind, kind, kind, kind, kind)

func validateSpec(spec: PrecisionSpec; allowed: set[DType]) =
  if not spec.initialized:
    raise newException(PrecisionError, "uninitialized precision spec")
  if not ({spec.lhsType, spec.rhsType, spec.outputType, spec.computeType,
           spec.accumulatorType} <= allowed):
    raise newException(PrecisionError, "precision excluded by policy")

func newPrecisionPolicy*(defaultSpec = uniformPrecision(dtFloat32);
                         allowed = FloatingPrecisions): PrecisionPolicy =
  if allowed == {} or not (allowed <= FloatingPrecisions):
    raise newException(PrecisionError, "invalid allowed precision set")
  validateSpec(defaultSpec, allowed)
  PrecisionPolicy(initialized: true, defaults: defaultSpec, allowed: allowed)

func withPrecisionOverride*(policy: PrecisionPolicy; op: PrecisionOperation;
                            spec: PrecisionSpec): PrecisionPolicy =
  ## Return a copy. Existing policy and plans remain unchanged across contexts.
  if not policy.initialized:
    raise newException(PrecisionError, "uninitialized precision policy")
  validateSpec(spec, policy.allowed)
  result = policy
  result.overrides[op] = spec
  incl(result.overridden, op)

func precisionCapability*(op: PrecisionOperation; spec: PrecisionSpec;
                         phase = precisionForward): PrecisionRoute =
  ## Reports registered kernel families, not proof of AVX/NEON availability,
  ## actual tile dispatch, full-stack dtype training, or numerical error bound.
  validateSpec(spec, FloatingPrecisions)
  if phase != precisionForward:
    return precisionUnavailable
  if op in {precisionSum, precisionDot, precisionMoments, precisionLogSumExp}:
    let wide = {dtFloat32,dtFloat64}
    # Unary operations use identical storage fields. Output and accumulation
    # are explicit independent F32/F64; moments/logsumexp use one arithmetic
    # precision internally, not a fictional separately widened compute path.
    if op != precisionDot and (spec.lhsType != spec.rhsType or spec.separateProduct):
      return precisionUnavailable
    if not ({spec.outputType,spec.computeType,spec.accumulatorType} <= wide):
      return precisionUnavailable
    if op in {precisionMoments,precisionLogSumExp} and spec.computeType != spec.accumulatorType:
      return precisionUnavailable
    if op in {precisionSum, precisionDot} and not spec.separateProduct and
        spec == uniformPrecision(dtFloat32):
      return precisionLegacyDispatch
    return precisionTypedScalar
  if op in {precisionMatmul, precisionMatvec}:
    let wide = {dtFloat32,dtFloat64}
    if not ({spec.outputType,spec.computeType,spec.accumulatorType} <= wide):
      return precisionUnavailable
    # Retain exactly the existing F32/compact GEMM routes. All other
    # supported contractions use a separately rounded, compensated arithmetic (CPU SIMD when eligible).
    if op == precisionMatmul and not spec.separateProduct and
        spec.outputType == dtFloat32 and spec.computeType == dtFloat32 and
        spec.accumulatorType == dtFloat32:
      if spec.lhsType == dtFloat32 and spec.rhsType == dtFloat32:
        return precisionLegacyDispatch
      if spec.lhsType in {dtFloat32,dtFloat16,dtBFloat16} and
          spec.rhsType in {dtFloat32,dtFloat16,dtBFloat16}:
        return precisionCompactCpu
    if spec.outputType == dtFloat32 and spec.computeType == dtFloat32 and
        spec.accumulatorType == dtFloat32 and
        spec.lhsType in {dtFloat32,dtFloat16,dtBFloat16} and
        spec.rhsType in {dtFloat32,dtFloat16,dtBFloat16}:
      return precisionTypedCpu
    if spec.outputType == dtFloat64 and spec.accumulatorType == dtFloat64 and
        ((spec.lhsType == dtFloat64 and spec.rhsType == dtFloat64 and spec.computeType == dtFloat64) or
         (spec.lhsType == dtFloat32 and spec.rhsType == dtFloat32)):
      return precisionTypedCpu
    return precisionTypedScalar
  precisionUnavailable

func resolvePrecision*(policy: PrecisionPolicy; op: PrecisionOperation;
                       lhs, rhs: DType; phase = precisionForward;
                       layerSpec = none(PrecisionSpec)): PrecisionPlan =
  ## Explicit operation override > caller-supplied layer spec > policy default.
  ## Nothing is promoted, narrowed or allocated by this procedure.
  if not policy.initialized:
    raise newException(PrecisionError, "uninitialized precision policy")
  result.operation = op
  result.phase = phase
  if op in policy.overridden:
    result.spec = policy.overrides[op]
    result.source = precisionOperationOverride
  elif layerSpec.isSome:
    result.spec = layerSpec.get
    result.source = precisionLayerOverride
  else:
    result.spec = policy.defaults
    result.source = precisionDefault
  validateSpec(result.spec, policy.allowed)
  if lhs != result.spec.lhsType or rhs != result.spec.rhsType:
    raise newException(PrecisionError, "operand storage differs from precision spec")
  if op in {precisionSum,precisionMoments,precisionLogSumExp} and lhs != rhs:
    raise newException(PrecisionError, "unary precision requires identical storage fields")
  result.route = precisionCapability(op, result.spec, phase)
  if result.route == precisionUnavailable:
    raise newException(PrecisionError, "no registered kernel for requested precision/phase")

func precisionStorageBytes*(kind: DType; elements: int;
                            alignment = DefaultAlign): int =
  ## Exact raw reservation for newStorage[T], excluding ref/metadata and RSS.
  ## Match allocator validation, including zero-sized storage.
  let size = elemSize(kind)
  if elements < 0 or alignment < size or (alignment and (alignment - 1)) != 0:
    raise newException(PrecisionError, "invalid storage size or alignment")
  if elements > (high(int) - alignment - sizeof(pointer)) div size:
    raise newException(PrecisionError, "storage reservation overflow")
  if elements == 0: return 0
  elements * size + alignment + sizeof(pointer)

func precisionStorageTotal*(reservations: openArray[int]; budget = 0): int =
  ## A checked sum of known reservations, not a prediction of all kernel memory.
  ## Use ExecutionContext.memoryLimit for actual allocator accounting.
  if budget < 0:
    raise newException(PrecisionError, "negative storage budget")
  for bytes in reservations:
    if bytes < 0 or bytes > high(int) - result:
      raise newException(PrecisionError, "invalid or overflowing reservation")
    result += bytes
  if budget > 0 and result > budget:
    raise newException(PrecisionError, "planned storage exceeds budget")
