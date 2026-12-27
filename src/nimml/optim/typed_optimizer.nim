## Independent floating storage, master, gradient, arithmetic and moment types.
## The legacy Parameter/Optimizer path is intentionally unchanged.
import std/[math, tables, json, strutils]
import ../core/[tensor, dtype, token_ids]
import ../ops/typed_reduce
import ../backend/dispatch
import ../backend/precision/strict_optimizer

# This reference defines separately rounded operations, just like the C SIMD
# kernels. Some hosted GCC targets enable FMA contraction by default (including
# ARM64); without a translation-unit-local flag, the scalar fallback can fuse
# weight decay/Adam updates and disagree by an ULP with the strict kernels.
# Do not change flags for the application, legacy optimizer or other modules.
when defined(gcc) or defined(clang):
  {.localPassC: "-ffp-contract=off".}

type
  TypedBuffer = object
    case dtype: DType
    of dtFloat32: f32: TensorF32
    of dtFloat64: f64: TensorF64
    of dtFloat16: f16: TensorF16
    of dtBFloat16: bf16: TensorBF16
    else: discard

  ParameterPrecision* = object
    storage*, master*, gradient*, state*, compute*: DType

  TypedParameter* = ref object
    key: string
    dims: seq[int]
    count: int
    precision: ParameterPrecision
    trainable: bool
    value, master, gradient: TypedBuffer
    pending: bool
    generation: uint64
    readPins: int ## synchronous scoped readers; no concurrent owner mutation

  TypedOptKind* = enum typedSGD, typedAdamW
  TypedOptimizerConfig* = object
    kind*: TypedOptKind
    lr*, momentum*, beta1*, beta2*, eps*, weightDecay*: float64

  TypedSlot = object
    owner: TypedParameter
    m, v: TypedBuffer
    steps: uint64

  TypedOptimizer* = ref object
    config: TypedOptimizerConfig
    slots: seq[TypedSlot]

  TypedStepStats* = object
    ## Counts coefficients on successfully preflighted owners (not both passes).
    isa*: CpuIsa
    nativeCoefficients*, scalarCoefficients*: int ## dispatched kernel (including tail) vs Nim reference

  TypedStepStatus* = enum typedApplied, typedNoGradient, typedSkippedNonFinite
  TypedStepResult* = object
    status*: TypedStepStatus
    updated*: int
    failedKey*: string

  TypedRead*[F] = ref object
    owner: TypedParameter
    generation: uint64
    active, committed: bool

  TypedLeaf*[F] = ref object
    owner: TypedParameter
    generation: uint64
    consumed: bool
    value: TensorOf[F]

var lastStepStats {.threadvar.}: TypedStepStats
proc lastTypedStepStats*(): TypedStepStats = lastStepStats

const
  wide = {dtFloat32, dtFloat64}
  floating = {dtFloat32, dtFloat64, dtFloat16, dtBFloat16}

proc fail(message: string) {.noreturn.} =
  raise newException(ValueError, message)

proc finite[F: SomeFloat](x: F): bool {.inline.} =
  classify(x) notin {fcNan, fcInf, fcNegInf}

proc parameterPrecision*(storage = dtFloat32; master = dtFloat32;
                         gradient = dtFloat32; state = dtFloat32;
                         compute = dtFloat32): ParameterPrecision =
  if storage notin floating or master notin wide or gradient notin wide or
     state notin wide or compute notin wide:
    fail("typed parameter: storage must be floating; master/gradient/state/compute FP32 or FP64")
  ParameterPrecision(storage: storage, master: master, gradient: gradient,
                     state: state, compute: compute)

proc checked(p: ParameterPrecision) =
  discard parameterPrecision(p.storage, p.master, p.gradient, p.state, p.compute)

proc makeBuffer(d: DType; shape: openArray[int]): TypedBuffer =
  case d
  of dtFloat32: TypedBuffer(dtype:d, f32:zerosOf[float32](shape))
  of dtFloat64: TypedBuffer(dtype:d, f64:zerosOf[float64](shape))
  of dtFloat16: TypedBuffer(dtype:d, f16:zerosOf[Float16](shape))
  of dtBFloat16: TypedBuffer(dtype:d, bf16:zerosOf[BFloat16](shape))
  else: fail("invalid typed buffer")

proc read(b: TypedBuffer; i: int): float64 {.inline.} =
  case b.dtype
  of dtFloat32: float64(b.f32.basePtr[i])
  of dtFloat64: b.f64.basePtr[i]
  of dtFloat16: toFloat64(b.f16.basePtr[i])
  of dtBFloat16: toFloat64(b.bf16.basePtr[i])
  else: fail("invalid typed buffer")

proc rounded(x: float64; d: DType): float64 {.inline.} =
  case d
  of dtFloat64: x
  of dtFloat32: float64(float32(x))
  of dtFloat16: toFloat64(toFloat16(x))
  of dtBFloat16: toFloat64(toBFloat16(x))
  else: fail("invalid typed buffer")

proc write(b: TypedBuffer; i: int; x: float64) {.inline.} =
  case b.dtype
  of dtFloat32: b.f32.basePtr[i] = float32(x)
  of dtFloat64: b.f64.basePtr[i] = x
  of dtFloat16: b.f16.basePtr[i] = toFloat16(x)
  of dtBFloat16: b.bf16.basePtr[i] = toBFloat16(x)
  else: fail("invalid typed buffer")

proc zero(b: TypedBuffer) =
  case b.dtype
  of dtFloat32: b.f32.fill(0'f32)
  of dtFloat64: b.f64.fill(0'f64)
  else: fail("invalid gradient")

proc copyAs[F](b: TypedBuffer; shape: openArray[int]; n: int;
               _: typedesc[F]; exact: bool): TensorOf[F] =
  if exact and b.dtype != dtypeOf(F): fail("typed parameter: dtype mismatch")
  if b.dtype == dtypeOf(F):
    when F is float32: return b.f32.to(F)
    elif F is float64: return b.f64.to(F)
    elif F is Float16: return b.f16.to(F)
    elif F is BFloat16: return b.bf16.to(F)
  result = emptyOf[F](shape)
  for i in 0..<n:
    result.basePtr[i] = floatingCast(b.read(i), F)

proc validKey(key: string): bool =
  if key.len == 0: return false
  for c in key:
    if c notin {'a'..'z','A'..'Z','0'..'9','_','-','.'}: return false
  true

proc newTypedParameter*[F: SomeFloat](key: string; initial: TensorOf[F];
    precision: ParameterPrecision; trainable = true): TypedParameter =
  checked(precision)
  if not validKey(key) or initial == nil or dtypeOf(F) != precision.master:
    fail("typed parameter: invalid key or initial must match master dtype")
  initial.checkTensor()
  result = TypedParameter(key:key, dims: @(initial.shape), count:initial.numel,
    precision:precision, trainable:trainable)
  result.master = makeBuffer(precision.master, initial.shape)
  result.value = if precision.master == precision.storage: result.master
                 else: makeBuffer(precision.storage, initial.shape)
  if trainable: result.gradient = makeBuffer(precision.gradient, initial.shape)
  var cursor = newTensorReadCursor(initial)
  for i in 0..<result.count:
    let x = float64(nextTensorValue(cursor))
    if not finite(x) or not finite(rounded(x,precision.storage)):
      fail("typed parameter: nonfinite initial value or storage overflow")
    result.master.write(i,x)
    if precision.master != precision.storage: result.value.write(i,x)

proc stableKey*(p: TypedParameter): string = p.key
proc parameterTypes*(p: TypedParameter): ParameterPrecision = p.precision
proc parameterShape*(p: TypedParameter): seq[int] = @(p.dims)
proc isTrainable*(p: TypedParameter): bool = p.trainable
proc hasGradient*(p: TypedParameter): bool = p.pending
proc parameterGeneration*(p: TypedParameter): uint64 = p.generation
  ## Monotonic revision of this owner; changes on accepted optimizer updates.
proc masterAs*[F](p: TypedParameter; _: typedesc[F]): TensorOf[F] =
  copyAs(p.master,p.dims,p.count,F,true)
proc valueAs*[F](p: TypedParameter; _: typedesc[F]): TensorOf[F] =
  copyAs(p.value,p.dims,p.count,F,true)
proc gradientAs*[F](p: TypedParameter; _: typedesc[F]): TensorOf[F] =
  if not p.trainable: fail("frozen parameter has no gradient buffer")
  copyAs(p.gradient,p.dims,p.count,F,true)

proc zeroGrad*(p: TypedParameter) =
  if p.readPins != 0: fail("typed parameter gradient is read-pinned")
  if p.trainable: p.gradient.zero()
  p.pending = false

proc accumulateGrad*[F: SomeFloat](p: TypedParameter; g: TensorOf[F]) =
  ## Sum in the declared gradient dtype; scale/normalization is applied once
  ## at step. Nonfinite values are deliberately retained for global detection.
  if p.readPins != 0: fail("use staged gradient commit during scoped read")
  if not p.trainable: fail("cannot accumulate a frozen parameter")
  if g == nil or g.shape != p.dims: fail("gradient shape mismatch")
  g.checkTensor()
  var cursor = newTensorReadCursor(g)
  for i in 0..<p.count:
    let x = nextTensorValue(cursor)
    if p.precision.gradient == dtFloat32:
      p.gradient.f32.basePtr[i] += float32(x)
    else:
      p.gradient.f64.basePtr[i] += float64(x)
  p.pending = true

proc trackedValue*[F: SomeFloat](p: TypedParameter; _: typedesc[F]): TypedLeaf[F] =
  ## Explicit training leaf, isolated from optimizer mutation. Compact values
  ## are widened before tracing. This is not a differentiable half cast.
  let t = copyAs(p.value,p.dims,p.count,F,false)
  for i in 0..<p.count:
    if not finite(t.basePtr[i]): fail("tracked value overflow")
  t.requiresGrad = p.trainable
  TypedLeaf[F](owner:p,generation:p.generation,value:t)

proc tensor*[F](leaf: TypedLeaf[F]): TensorOf[F] = leaf.value

proc accumulateTracked*[F: SomeFloat](p: TypedParameter; leaf: TypedLeaf[F]) =
  if leaf == nil or leaf.owner != p or leaf.consumed or
      leaf.generation != p.generation or leaf.value == nil or leaf.value.grad == nil:
    fail("foreign, stale, consumed or unbackpropagated training leaf")
  p.accumulateGrad(leaf.value.grad)
  leaf.consumed = true

# Scoped immutable parameter access. No Tensor or raw pointer to the owner
# escapes this module; readers can only dispatch specific read operations.
proc strictParameter*[F: SomeFloat](p: TypedParameter; _: typedesc[F]): bool =
  if p == nil: return false
  let d = dtypeOf(F)
  let t = p.precision
  t.storage == d and t.master == d and t.gradient == d and
    t.state == d and t.compute == d

proc checkedRead[F: SomeFloat](r: TypedRead[F]): TypedParameter =
  if r == nil or not r.active or r.owner == nil or
      r.generation != r.owner.generation or r.owner.readPins <= 0:
    fail("expired typed parameter reader")
  r.owner

proc withTypedReads*[F: SomeFloat](parameters: openArray[TypedParameter];
    _: typedesc[F]; body: proc(reads: seq[TypedRead[F]]) {.closure.}) =
  ## Synchronous, exclusive owner protocol. Validate and allocate all handles
  ## before pinning; finally invalidates even a retained handle on exceptions.
  if body == nil: fail("nil typed reader callback")
  var seen = initTable[string, bool]()
  var reads: seq[TypedRead[F]]
  for p in parameters:
    if not strictParameter(p,F) or seen.hasKey(p.key):
      fail("scoped read requires distinct strict-dtype owners")
    if p.readPins != 0: fail("typed owner already read-pinned")
    seen[p.key] = true
    reads.add(TypedRead[F](owner:p,generation:p.generation))
  for r in reads:
    inc r.owner.readPins
    r.active = true
  try:
    body(reads)
  finally:
    for r in reads:
      r.active = false
      dec r.owner.readPins
      r.owner = nil

proc readParameterMatmul*[F: SomeFloat](r: TypedRead[F]; x: TensorOf[F];
    transposeWeight = false; accurateProducts=false; gemv:TypedGemvPolicy=tgvLegacy): TensorOf[F] =
  ## Existing ordered SIMD/strided contraction, no full weight copy.
  let p = checkedRead(r)
  if p.dims.len != 2: fail("typed matmul: parameter must be a matrix")
  let w = (when F is float64: p.value.f64 else: p.value.f32)
  let weights=if transposeWeight:unsafeTranspose(w) else:w
  if accurateProducts:matmulProductAccurate(x,weights,gemv)
  else:matmulAs(x,weights,F,F,F,gemv)

proc readParameterRows*[F: SomeFloat](r: TypedRead[F];
    ids: openArray[TokenId]): TensorOf[F] =
  ## Scoped embedding gather: validate the entire index set before allocation,
  ## only copy requested rows; the canonical vocabulary matrix never escapes.
  let p = checkedRead(r)
  if p.dims.len != 2 or p.dims[0] <= 0 or p.dims[1] <= 0 or ids.len == 0:
    fail("typed gather requires nonempty matrix and ids")
  let width = p.dims[1]
  for id in ids: discard checkedTokenId(id,p.dims[0])
  let w = (when F is float64: p.value.f64 else: p.value.f32)
  result = emptyOf[F]([ids.len,width])
  for i,id in ids:
    copyMem(addr result.basePtr[i*width],addr w.basePtr[int(id)*width],width*sizeof(F))

proc addParameterBias*[F: SomeFloat](r: TypedRead[F]; dst: TensorOf[F]) =
  ## Writes only caller-owned output, never a canonical buffer.
  let p = checkedRead(r)
  let b = (when F is float64: p.value.f64 else: p.value.f32)
  checkTensor(dst)
  if p.dims.len != 1 or dst.shape.len != 2 or dst.shape[1] != p.dims[0] or
      not dst.isContiguous or dst.requiresGrad or sameBuffer(dst,b):
    fail("typed bias: incompatible output")
  let n = p.dims[0]
  let pb = b.basePtr
  let pd = dst.basePtr
  for i in 0..<dst.shape[0]:
    for j in 0..<n: pd[i*n+j] += pb[j]

proc commitReadGradients*[F: SomeFloat](reads: openArray[TypedRead[F]];
    grads: openArray[TensorOf[F]]): bool =
  ## Distinct pinned owners, one staged contribution each. Full preflight
  ## validates accumulated values, including existing microbatch gradients;
  ## no partial write if a late owner would overflow.
  if reads.len != grads.len: fail("typed gradient slot mismatch")
  var seen = initTable[string,bool]()
  for k,r in reads:
    let p = checkedRead(r)
    if r.committed or seen.hasKey(p.key): fail("duplicate or already committed typed gradient owner")
    seen[p.key] = true
    let g = grads[k]
    if g == nil: continue
    checkTensor(g)
    if not p.trainable or g.shape != p.dims or not g.isContiguous or g.requiresGrad:
      fail("invalid staged typed gradient")
    let pg = (when F is float64: p.gradient.f64.basePtr else: p.gradient.f32.basePtr)
    let src = g.basePtr
    for i in 0..<p.count:
      if not finite(src[i]) or not finite(pg[i]+src[i]): return false
  for k,r in reads:
    let p = checkedRead(r)
    let g = grads[k]
    if g == nil: continue
    let pg = (when F is float64: p.gradient.f64.basePtr else: p.gradient.f32.basePtr)
    let src = g.basePtr
    for i in 0..<p.count: pg[i] += src[i]
    p.pending = true
  for r in reads: r.committed = true
  true

proc typedSgdConfig*(lr = 0.01; momentum = 0.0; weightDecay = 0.0): TypedOptimizerConfig =
  TypedOptimizerConfig(kind:typedSGD,lr:lr,momentum:momentum,weightDecay:weightDecay)
proc typedAdamWConfig*(lr = 0.001; beta1 = 0.9; beta2 = 0.999;
                       eps = 1e-8; weightDecay = 0.01): TypedOptimizerConfig =
  TypedOptimizerConfig(kind:typedAdamW,lr:lr,beta1:beta1,beta2:beta2,eps:eps,weightDecay:weightDecay)

proc validateConfig[F: SomeFloat](cfg: TypedOptimizerConfig; _: typedesc[F]) =
  for x in [cfg.lr,cfg.momentum,cfg.beta1,cfg.beta2,cfg.eps,cfg.weightDecay]:
    if not finite(x) or not finite(F(x)): fail("nonfinite optimizer config")
  if cfg.lr < 0 or cfg.weightDecay < 0 or cfg.momentum < 0 or F(cfg.momentum) >= F(1):
    fail("invalid optimizer rates")
  if cfg.kind == typedAdamW and (cfg.beta1 < 0 or F(cfg.beta1) >= F(1) or
      cfg.beta2 < 0 or F(cfg.beta2) >= F(1) or F(cfg.eps) <= F(0)):
    fail("invalid AdamW beta/epsilon in compute dtype")

proc needsM(c: TypedOptimizerConfig): bool = c.kind == typedAdamW or c.momentum != 0
proc needsV(c: TypedOptimizerConfig): bool = c.kind == typedAdamW

proc newTypedOptimizer*(config: TypedOptimizerConfig;
                        parameters: openArray[TypedParameter]): TypedOptimizer =
  validateConfig(config,float64)
  result = TypedOptimizer(config:config)
  var seen = initTable[string,TypedParameter]()
  for p in parameters:
    if p == nil: fail("nil typed parameter")
    if seen.hasKey(p.key):
      if seen[p.key] != p: fail("duplicate typed parameter key")
      continue
    seen[p.key] = p
    if p.precision.compute == dtFloat32: validateConfig(config,float32)
    var s = TypedSlot(owner:p)
    if p.trainable:
      if needsM(config): s.m = makeBuffer(p.precision.state,p.dims)
      if needsV(config): s.v = makeBuffer(p.precision.state,p.dims)
    result.slots.add(s)

proc parameters*(o: TypedOptimizer): seq[TypedParameter] =
  for s in o.slots: result.add(s.owner)
proc stepCount*(o: TypedOptimizer; p: TypedParameter): uint64 =
  for s in o.slots:
    if s.owner == p: return s.steps
  fail("unbound typed parameter")

proc momentAs*[F](o: TypedOptimizer; p: TypedParameter; second: bool;
                  _: typedesc[F]): TensorOf[F] =
  for s in o.slots:
    if s.owner == p:
      if not p.trainable or (if second: not needsV(o.config) else: not needsM(o.config)):
        fail("moment unavailable")
      return copyAs(if second: s.v else: s.m,p.dims,p.count,F,true)
  fail("unbound typed parameter")

proc passOwner[F: SomeFloat](s: var TypedSlot; c: TypedOptimizerConfig;
    lossScale, divisor: float64; commit: bool; dispatch: StrictOptDispatch; _: typedesc[F]): bool =
  let p = s.owner
  let scale = F(lossScale)
  let divv = F(divisor)
  if not finite(scale) or not finite(divv) or scale <= F(0) or divv <= F(0): return false
  let lr = F(c.lr)
  let wd = F(c.weightDecay)
  let mom = F(c.momentum)
  let b1 = F(c.beta1)
  let b2 = F(c.beta2)
  let eps = F(c.eps)
  let hasM = needsM(c)
  let hasV = needsV(c)
  let t = F(s.steps + 1'u64)
  let bc1 = if hasV: F(1)-pow(b1,t) else: F(1)
  let bc2 = if hasV: F(1)-pow(b2,t) else: F(1)
  # All five types must match, even storage: otherwise the reference path
  # must validate the declared intermediate roundings and compact overflow.
  let kernel = (when F is float32: dispatch.f32 else: dispatch.f64)
  if p.count >= 32 and strictParameter(p,F) and kernel != nil:
    template ptrOf(b: TypedBuffer): pointer =
      (when F is float32: cast[pointer](b.f32.basePtr)
       else: cast[pointer](b.f64.basePtr))
    let mode = if hasV: 2.cint elif hasM: 1.cint else: 0.cint
    let mp = if hasM: ptrOf(s.m) else: nil
    let vp = if hasV: ptrOf(s.v) else: nil
    result = kernel(ptrOf(p.master),ptrOf(p.gradient),mp,vp,p.count.int64,
                    mode,cint(ord(commit)),float64(scale),float64(divv),
                    float64(lr),float64(wd),float64(mom),float64(b1),float64(b2),
                    float64(eps),float64(bc1),float64(bc2)) != 0
    if not commit and result:
      lastStepStats.isa = dispatch.isa
      lastStepStats.nativeCoefficients += p.count
    return
  for i in 0..<p.count:
    let w = F(p.master.read(i))
    var g = (F(p.gradient.read(i))/scale)/divv
    if not finite(w) or not finite(g): return false
    var m,v: float64
    var next: F
    if c.kind == typedSGD:
      g = g + wd*w
      if hasM:
        m = rounded(float64(mom*F(s.m.read(i))+g),p.precision.state)
        g = F(m)
      next = w-lr*g
    else:
      m = rounded(float64(b1*F(s.m.read(i))+(F(1)-b1)*g),p.precision.state)
      v = rounded(float64(b2*F(s.v.read(i))+(F(1)-b2)*g*g),p.precision.state)
      let mm = F(m)/bc1
      let vv = F(v)/bc2
      if not finite(mm) or not finite(vv) or vv < F(0): return false
      next = w*(F(1)-lr*wd)-lr*mm/(sqrt(vv)+eps)
    let master = rounded(float64(next),p.precision.master)
    let value = rounded(master,p.precision.storage)
    if not finite(g) or not finite(m) or not finite(v) or not finite(master) or not finite(value):
      return false
    if commit:
      if hasM: s.m.write(i,m)
      if hasV: s.v.write(i,v)
      p.master.write(i,master)
      if p.precision.master != p.precision.storage: p.value.write(i,value)
  if not commit: lastStepStats.scalarCoefficients += p.count
  true

proc step*(o: TypedOptimizer; lossScale = 1.0; divisor = 1.0;
           zeroAfter = true): TypedStepResult =
  ## Exclusive access required. Two deterministic passes: no tensor-sized
  ## scratch, no allocation or state mutation before global preflight passes.
  if not finite(lossScale) or lossScale <= 0 or not finite(divisor) or divisor <= 0:
    fail("lossScale and divisor must be finite and positive")
  lastStepStats = TypedStepStats(isa:isaScalar)
  var eligible = false
  for s in o.slots:
    let p = s.owner
    if p.readPins != 0: fail("typed optimizer: parameter is read-pinned")
    if p.trainable and p.pending and p.count>=32 and
        (strictParameter(p,float32) or strictParameter(p,float64)):
      eligible = true
  let dispatch = if eligible: strictOptDispatch() else: StrictOptDispatch(isa:isaScalar)
  for s in o.slots.mitems:
    let p = s.owner
    if not p.trainable or not p.pending: continue
    if s.steps == high(uint64) or p.generation == high(uint64): fail("typed step counter overflow")
    let ok = if p.precision.compute == dtFloat32:
      passOwner(s,o.config,lossScale,divisor,false,dispatch,float32)
    else: passOwner(s,o.config,lossScale,divisor,false,dispatch,float64)
    if not ok: return TypedStepResult(status:typedSkippedNonFinite,failedKey:p.key)
    inc result.updated
  if result.updated == 0: return TypedStepResult(status:typedNoGradient)
  for s in o.slots.mitems:
    let p = s.owner
    if not p.trainable or not p.pending: continue
    let committed = if p.precision.compute == dtFloat32:
      passOwner(s,o.config,lossScale,divisor,true,dispatch,float32)
    else: passOwner(s,o.config,lossScale,divisor,true,dispatch,float64)
    doAssert committed
    inc s.steps
    inc p.generation
    if zeroAfter: p.zeroGrad()
  result.status = typedApplied

# Versioned snapshot of exact FP storage bits, not decimal JSON numbers.
# Owner values are deterministically reconstructed from the master.
proc bits(x: float64): string = toHex(cast[uint64](x),16)
proc hexBits(s: string; width: int): uint64 =
  if s.len != width: fail("invalid snapshot float bits")
  for c in s:
    let digit = case c
      of '0'..'9': ord(c)-ord('0')
      of 'A'..'F': ord(c)-ord('A')+10
      of 'a'..'f': ord(c)-ord('a')+10
      else: fail("invalid snapshot hex digit")
    result = (result shl 4) or uint64(digit)
proc unbits(s: string): float64 = cast[float64](hexBits(s,16))
proc encode(b: TypedBuffer; n: int): JsonNode =
  result = newJArray()
  for i in 0..<n:
    case b.dtype
    of dtFloat32: result.add(%toHex(cast[uint32](b.f32.basePtr[i]),8))
    of dtFloat64: result.add(%bits(b.f64.basePtr[i]))
    else: fail("invalid checkpoint buffer")
proc decode(b: TypedBuffer; data: JsonNode; n: int; allowNonfinite: bool) =
  if data.kind != JArray or data.len != n: fail("snapshot buffer length")
  for i in 0..<n:
    let h = data[i].getStr()
    case b.dtype
    of dtFloat32:
      if h.len != 8: fail("invalid FP32 bits")
      b.f32.basePtr[i] = cast[float32](uint32(hexBits(h,8)))
    of dtFloat64: b.f64.basePtr[i] = unbits(h)
    else: fail("invalid checkpoint buffer")
    if not allowNonfinite and not finite(b.read(i)): fail("nonfinite snapshot buffer")

proc typedSnapshot*(o: TypedOptimizer): JsonNode =
  let c = o.config
  result = %*{"schema":"nimml-typed-optimizer/v1", "kind":ord(c.kind),
    "lr":bits(c.lr),"momentum":bits(c.momentum),"beta1":bits(c.beta1),
    "beta2":bits(c.beta2),"eps":bits(c.eps),"weightDecay":bits(c.weightDecay),
    "owners":newJArray()}
  for s in o.slots:
    let p = s.owner
    let d = p.precision
    var item = %*{"key":p.key,"shape":p.dims,"trainable":p.trainable,
      "storage":ord(d.storage),"master":ord(d.master),"gradient":ord(d.gradient),
      "state":ord(d.state),"compute":ord(d.compute),"steps": $s.steps,
      "pending":p.pending,"weights":encode(p.master,p.count)}
    if p.trainable:
      item["grad"] = encode(p.gradient,p.count)
      if needsM(c): item["m"] = encode(s.m,p.count)
      if needsV(c): item["v"] = encode(s.v,p.count)
    result["owners"].add(item)

proc restoreTypedOptimizer*(snapshot: JsonNode): TypedOptimizer =
  ## Constructs a fresh registry, never mutates a live optimizer on failure.
  if snapshot["schema"].getStr() != "nimml-typed-optimizer/v1": fail("snapshot schema")
  let k = snapshot["kind"].getInt(-1)
  if k < ord(low(TypedOptKind)) or k > ord(high(TypedOptKind)): fail("snapshot kind")
  let cfg = TypedOptimizerConfig(kind:TypedOptKind(k),
    lr:unbits(snapshot["lr"].getStr()),momentum:unbits(snapshot["momentum"].getStr()),
    beta1:unbits(snapshot["beta1"].getStr()),beta2:unbits(snapshot["beta2"].getStr()),
    eps:unbits(snapshot["eps"].getStr()),weightDecay:unbits(snapshot["weightDecay"].getStr()))
  validateConfig(cfg,float64)
  var owners: seq[TypedParameter]
  var keys = initTable[string,bool]()
  let items = snapshot["owners"]
  if items.kind != JArray: fail("snapshot owners")
  for item in items:
    template dt(name: string): DType =
      block:
        let x = item[name].getInt(-1)
        if x < ord(low(DType)) or x > ord(high(DType)): fail("snapshot dtype")
        DType(x)
    let d = parameterPrecision(dt("storage"),dt("master"),dt("gradient"),dt("state"),dt("compute"))
    let shapeNode = item["shape"]
    if shapeNode.kind != JArray: fail("snapshot shape")
    var shape: seq[int]
    for x in shapeNode:
      if x.kind != JInt or x.getBiggestInt() < 0 or x.getBiggestInt() > high(int): fail("snapshot dimension")
      shape.add(x.getInt())
    let n = numel(shape)
    if item["weights"].kind != JArray or item["weights"].len != n: fail("snapshot weights length")
    let key = item["key"].getStr()
    if not validKey(key) or keys.hasKey(key): fail("snapshot duplicate or invalid key")
    keys[key] = true
    if item["trainable"].kind != JBool or item["pending"].kind != JBool: fail("snapshot boolean")
    let trainable = item["trainable"].getBool()
    let p = TypedParameter(key:key,dims:shape,count:n,precision:d,trainable:trainable)
    p.master = makeBuffer(d.master,shape)
    decode(p.master,item["weights"],n,false)
    p.value = if d.master == d.storage: p.master else: makeBuffer(d.storage,shape)
    if d.master != d.storage:
      for i in 0..<n:
        let x = p.master.read(i)
        if not finite(rounded(x,d.storage)): fail("snapshot storage overflow")
        p.value.write(i,x)
    p.pending = item["pending"].getBool()
    if trainable:
      p.gradient = makeBuffer(d.gradient,shape)
      decode(p.gradient,item["grad"],n,true)
    elif p.pending: fail("frozen snapshot has gradient")
    owners.add(p)
  result = newTypedOptimizer(cfg,owners)
  for i,s in result.slots.mpairs:
    let item = items[i]
    s.steps = parseBiggestUInt(item["steps"].getStr())
    let p = s.owner
    if not p.trainable and s.steps != 0: fail("frozen snapshot has steps")
    if p.trainable:
      if needsM(cfg): decode(s.m,item["m"],p.count,false)
      if needsV(cfg):
        decode(s.v,item["v"],p.count,false)
        for j in 0..<p.count:
          if s.v.read(j) < 0: fail("negative second moment")
