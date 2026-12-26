## Dispatch ISA : scalaire → NEON (ARM) / AVX2 → AVX-512 (x86).
## Contrat public stable : `dispatch*PS` / `dispatchMicro8x8`.
## API additive : `isaNeon`, `isaSve`, `hardwareNeon`, `hardwareSve`, `hardwareDotProd`.
## Init thread-safe : DCL + Atomic (moAcquire/moRelease) ; chemin chaud = 1 load.
import std/[atomics, locks]
import ../core/alloc
import ./cpu_features
import ./scalar/kernels
when defined(amd64) or defined(i386):
  import ./x86/kernels_avx2
  import ./x86/kernels_avx512
when defined(arm64) or defined(aarch64):
  import ./arm/kernels_neon

export cpu_features

type P = ptr UncheckedArray[Scalar]

var
  gActiveIsaStorage: Atomic[cint]
  gDispatchReady: Atomic[bool]
  gDispatchLock: Lock
  ## Override TLS (ExecutionContext / withContext) — pas de coût si inactif.
  tlIsaOverride {.threadvar.}: cint
  tlIsaOverrideSet {.threadvar.}: bool

initLock(gDispatchLock)
gActiveIsaStorage.store(cint(ord(isaScalar)), moRelaxed)
gDispatchReady.store(false, moRelaxed)

proc publishIsa(isa: CpuIsa) {.inline.} =
  gActiveIsaStorage.store(cint(ord(isa)), moRelaxed)
  gDispatchReady.store(true, moRelease)

proc ensureDispatch*() =
  ## Première publication sous verrou ; ensuite 1× load acquire (pas de lock).
  if gDispatchReady.load(moAcquire): return
  acquire(gDispatchLock)
  try:
    if not gDispatchReady.load(moRelaxed):
      publishIsa(detectCpuIsa())
  finally:
    release(gDispatchLock)

proc setThreadIsaOverride*(isa: CpuIsa) {.inline.} =
  tlIsaOverride = cint(ord(isa))
  tlIsaOverrideSet = true

proc clearThreadIsaOverride*() {.inline.} =
  tlIsaOverrideSet = false

proc threadIsaOverride*(): tuple[enabled: bool, isa: CpuIsa] {.inline.} =
  ## Snapshot the TLS override (not the process-wide selected ISA).
  (tlIsaOverrideSet, CpuIsa(tlIsaOverride))

proc activeIsa*: CpuIsa =
  if tlIsaOverrideSet:
    return CpuIsa(tlIsaOverride)
  ensureDispatch()
  CpuIsa(gActiveIsaStorage.load(moRelaxed))

proc resolveForcedIsa*(isa: CpuIsa): CpuIsa =
  case isa
  of isaAvx512Fma:
    if hardwareAvx512Fma(): isaAvx512Fma
    elif hardwareAvx2Fma(): isaAvx2Fma
    else: isaScalar
  of isaAvx2Fma:
    if hardwareAvx2Fma(): isaAvx2Fma
    else: isaScalar
  of isaNeon, isaSve:
    ## Noyaux runtime = NEON ; isaSve est diagnostique pour l'instant.
    if hardwareNeon(): isaNeon
    else: isaScalar
  of isaScalar:
    isaScalar

# Kernel-side verification cache, separate from the public uncached probe.
# Bounded slots per requested ISA per calling thread. Override changes
# select a verified slot; raw TLS values are never trusted as capabilities.
# As for process dispatch, assume stable CPU/OS feature support across
# the process's allowed execution domain. No allocation or locks.
var kernelIsaKnown {.threadvar.}: array[CpuIsa,bool]
var kernelIsaResolved {.threadvar.}: array[CpuIsa,CpuIsa]

proc cachedKernelIsa*(requested: CpuIsa): CpuIsa =
  if not kernelIsaKnown[requested]:
    kernelIsaResolved[requested] = resolveForcedIsa(requested)
    kernelIsaKnown[requested] = true
  kernelIsaResolved[requested]

proc forceIsaForTests*(isa: CpuIsa) =
  ## Tests : force le chemin (ISA ignorée si matériel incapable). Thread-safe.
  acquire(gDispatchLock)
  try:
    publishIsa(resolveForcedIsa(isa))
  finally:
    release(gDispatchLock)

template useAvx512(): bool =
  when defined(amd64) or defined(i386):
    activeIsa() == isaAvx512Fma
  else:
    false

template useAvx2(): bool =
  when defined(amd64) or defined(i386):
    activeIsa() == isaAvx2Fma
  else:
    false

template useNeon(): bool =
  when defined(arm64) or defined(aarch64):
    activeIsa() == isaNeon
  else:
    false

proc dispatchAddPS*(d, a, b: P; n: int) =
  when defined(amd64) or defined(i386):
    if useAvx512():
      nml_avx512_add_ps(d, a, b, n.int64); return
    if useAvx2():
      nml_avx2_add_ps(d, a, b, n.int64); return
  when defined(arm64) or defined(aarch64):
    if useNeon():
      nml_neon_add_ps(d, a, b, n.int64); return
  scalarAddPS(d, a, b, n)

proc dispatchSubPS*(d, a, b: P; n: int) =
  when defined(amd64) or defined(i386):
    if useAvx512():
      nml_avx512_sub_ps(d, a, b, n.int64); return
    if useAvx2():
      nml_avx2_sub_ps(d, a, b, n.int64); return
  when defined(arm64) or defined(aarch64):
    if useNeon():
      nml_neon_sub_ps(d, a, b, n.int64); return
  scalarSubPS(d, a, b, n)

proc dispatchMulPS*(d, a, b: P; n: int) =
  when defined(amd64) or defined(i386):
    if useAvx512():
      nml_avx512_mul_ps(d, a, b, n.int64); return
    if useAvx2():
      nml_avx2_mul_ps(d, a, b, n.int64); return
  when defined(arm64) or defined(aarch64):
    if useNeon():
      nml_neon_mul_ps(d, a, b, n.int64); return
  scalarMulPS(d, a, b, n)

proc dispatchScalePS*(d, a: P; s: Scalar; n: int) =
  when defined(amd64) or defined(i386):
    if useAvx512():
      nml_avx512_scale_ps(d, a, s, n.int64); return
    if useAvx2():
      nml_avx2_scale_ps(d, a, s, n.int64); return
  when defined(arm64) or defined(aarch64):
    if useNeon():
      nml_neon_scale_ps(d, a, s, n.int64); return
  scalarScalePS(d, a, s, n)

proc dispatchAxpyPS*(y, x: P; a: Scalar; n: int) =
  when defined(amd64) or defined(i386):
    if useAvx512():
      nml_avx512_axpy_ps(y, x, a, n.int64); return
    if useAvx2():
      nml_avx2_axpy_ps(y, x, a, n.int64); return
  when defined(arm64) or defined(aarch64):
    if useNeon():
      nml_neon_axpy_ps(y, x, a, n.int64); return
  scalarAxpyPS(y, x, a, n)

proc dispatchSumRangePS*(p: P; n: int): Scalar =
  when defined(amd64) or defined(i386):
    if useAvx512():
      return nml_avx512_sum_range_ps(p, n.int64)
    if useAvx2():
      return nml_avx2_sum_range_ps(p, n.int64)
  when defined(arm64) or defined(aarch64):
    if useNeon():
      return nml_neon_sum_range_ps(p, n.int64)
  scalarSumRangePS(p, n)

proc dispatchDotRangePS*(a, b: P; n: int): Scalar =
  when defined(amd64) or defined(i386):
    if useAvx512():
      return nml_avx512_dot_range_ps(a, b, n.int64)
    if useAvx2():
      return nml_avx2_dot_range_ps(a, b, n.int64)
  when defined(arm64) or defined(aarch64):
    if useNeon():
      return nml_neon_dot_range_ps(a, b, n.int64)
  scalarDotRangePS(a, b, n)

proc dispatchExpPS*(d, a: P; n: int) =
  when defined(amd64) or defined(i386):
    if useAvx512():
      nml_avx512_exp_ps(d, a, n.int64); return
    if useAvx2():
      nml_avx2_exp_ps(d, a, n.int64); return
  when defined(arm64) or defined(aarch64):
    if useNeon():
      nml_neon_exp_ps(d, a, n.int64); return
  scalarExpPS(d, a, n)

proc dispatchLogPS*(d, a: P; n: int) =
  when defined(amd64) or defined(i386):
    if useAvx512():
      nml_avx512_log_ps(d, a, n.int64); return
    if useAvx2():
      nml_avx2_log_ps(d, a, n.int64); return
  when defined(arm64) or defined(aarch64):
    if useNeon():
      nml_neon_log_ps(d, a, n.int64); return
  scalarLogPS(d, a, n)

proc dispatchSigmoidPS*(d, a: P; n: int) =
  when defined(amd64) or defined(i386):
    if useAvx512():
      nml_avx512_sigmoid_ps(d, a, n.int64); return
    if useAvx2():
      nml_avx2_sigmoid_ps(d, a, n.int64); return
  when defined(arm64) or defined(aarch64):
    if useNeon():
      nml_neon_sigmoid_ps(d, a, n.int64); return
  scalarSigmoidPS(d, a, n)

proc dispatchTanhPS*(d, a: P; n: int) =
  when defined(amd64) or defined(i386):
    if useAvx512():
      nml_avx512_tanh_ps(d, a, n.int64); return
    if useAvx2():
      nml_avx2_tanh_ps(d, a, n.int64); return
  when defined(arm64) or defined(aarch64):
    if useNeon():
      nml_neon_tanh_ps(d, a, n.int64); return
  scalarTanhPS(d, a, n)

proc dispatchReluPS*(d, a: P; n: int) =
  when defined(amd64) or defined(i386):
    if useAvx512():
      nml_avx512_relu_ps(d, a, n.int64); return
    if useAvx2():
      nml_avx2_relu_ps(d, a, n.int64); return
  when defined(arm64) or defined(aarch64):
    if useNeon():
      nml_neon_relu_ps(d, a, n.int64); return
  scalarReluPS(d, a, n)

proc dispatchAddBiasRowsPS*(y, bias: P; rows, cols: int) =
  when defined(amd64) or defined(i386):
    if useAvx512():
      nml_avx512_add_bias_rows_ps(y, bias, rows.int64, cols.int64); return
    if useAvx2():
      nml_avx2_add_bias_rows_ps(y, bias, rows.int64, cols.int64); return
  when defined(arm64) or defined(aarch64):
    if useNeon():
      nml_neon_add_bias_rows_ps(y, bias, rows.int64, cols.int64); return
  scalarAddBiasRowsPS(y, bias, rows, cols)

proc dispatchAddBiasRowsGradPS*(gb, gy: P; rows, cols: int) =
  when defined(amd64) or defined(i386):
    if useAvx512():
      nml_avx512_add_bias_rows_grad_ps(gb, gy, rows.int64, cols.int64); return
    if useAvx2():
      nml_avx2_add_bias_rows_grad_ps(gb, gy, rows.int64, cols.int64); return
  when defined(arm64) or defined(aarch64):
    if useNeon():
      nml_neon_add_bias_rows_grad_ps(gb, gy, rows.int64, cols.int64); return
  scalarAddBiasRowsGradPS(gb, gy, rows, cols)

proc dispatchSgdMomPS*(p, g, buf: P; n: int; lr, momentum, wd: Scalar) =
  when defined(amd64) or defined(i386):
    if useAvx512():
      nml_avx512_sgd_mom_ps(p, g, buf, n.int64, lr, momentum, wd); return
    if useAvx2():
      nml_avx2_sgd_mom_ps(p, g, buf, n.int64, lr, momentum, wd); return
  when defined(arm64) or defined(aarch64):
    if useNeon():
      nml_neon_sgd_mom_ps(p, g, buf, n.int64, lr, momentum, wd); return
  scalarSgdMomPS(p, g, buf, n, lr, momentum, wd)

proc dispatchRmspropPS*(p, g, v: P; n: int; lr, alpha, eps, wd: Scalar) =
  when defined(amd64) or defined(i386):
    if useAvx512():
      nml_avx512_rmsprop_ps(p, g, v, n.int64, lr, alpha, eps, wd); return
    if useAvx2():
      nml_avx2_rmsprop_ps(p, g, v, n.int64, lr, alpha, eps, wd); return
  when defined(arm64) or defined(aarch64):
    if useNeon():
      nml_neon_rmsprop_ps(p, g, v, n.int64, lr, alpha, eps, wd); return
  scalarRmspropPS(p, g, v, n, lr, alpha, eps, wd)

proc dispatchAdamPS*(p, g, m, v: P; n: int; lr, b1, b2, eps, bc1, bc2, wd: Scalar;
                     decoupled: bool) =
  when defined(amd64) or defined(i386):
    if useAvx512():
      nml_avx512_adam_ps(p, g, m, v, n.int64, lr, b1, b2, eps, bc1, bc2, wd,
                         cint(if decoupled: 1 else: 0)); return
    if useAvx2():
      nml_avx2_adam_ps(p, g, m, v, n.int64, lr, b1, b2, eps, bc1, bc2, wd,
                       cint(if decoupled: 1 else: 0)); return
  when defined(arm64) or defined(aarch64):
    if useNeon():
      nml_neon_adam_ps(p, g, m, v, n.int64, lr, b1, b2, eps, bc1, bc2, wd,
                       cint(if decoupled: 1 else: 0)); return
  scalarAdamPS(p, g, m, v, n, lr, b1, b2, eps, bc1, bc2, wd, decoupled)

proc dispatchMicro8x8*(c: P; ldc: int; ap, b: P; ldb, kc: int) =
  when defined(amd64) or defined(i386):
    if useAvx512():
      nml_avx512_micro8x8(c, ldc.int64, ap, b, ldb.int64, kc.int64); return
    if useAvx2():
      nml_avx2_micro8x8(c, ldc.int64, ap, b, ldb.int64, kc.int64); return
  when defined(arm64) or defined(aarch64):
    if useNeon():
      nml_neon_micro8x8(c, ldc.int64, ap, b, ldb.int64, kc.int64); return
  scalarMicro8x8(c, ldc, ap, b, ldb, kc)
