# Backends ISA — contrat et dispatch

Documentation en français. Les signatures publiques `ops/simd` et `ops/gemm`
(`matmul`, `addPS`, `dispatchMicro8x8`, …) restent stables : les autres
workers s’appuient dessus.

## Dispatch runtime

Initialisation thread-safe (`ensureDispatch`) : double-checked locking +
`Atomic[bool]` (`moAcquire` / `moRelease`). Après la première publication,
le chemin chaud ne prend pas de verrou (un load atomique). `forceIsaForTests`
prend le même verrou. Pas de table de pointeurs de fonction : branchement
sur `activeIsa()`.

Ordre de préférence sur x86_64 :

1. `isaAvx512Fma` — si CPUID annonce AVX-512F+DQ+BW+VL, FMA, et XCR0 ZMM/opmask
2. `isaAvx2Fma` — AVX2+FMA + XCR0 YMM
3. `isaScalar` — repli portable (toujours compilé)

Les intrinsèques vivent dans des TU C isolées (`backend/x86/kernels_avx2.c`,
`kernels_avx512.c`) avec `#pragma GCC target(...)`. Le binaire principal n’est
**pas** compilé avec `-mavx2` / `-mavx512` globaux.

Sur aarch64 : `isaNeon` (ASIMD) est le chemin runtime ; `hardwareSve` /
`hardwareDotProd` sont exposés pour diagnostics et futurs noyaux INT8/SVE.
Apple Silicon → NEON (pas de SVE).

## API étendue (additive)

| Symbole | Rôle |
|---------|------|
| `CpuIsa.isaAvx512Fma` | Nouvelle variante d’énum |
| `hardwareAvx512Fma` / `Vnni` / `Bf16` | Détection fine |
| `detectCpuCacheInfo` | L1d/L2/L3 (CPUID leaf 4, 0 si inconnu) |
| `forceIsaForTests` | Accepte aussi `isaAvx512Fma` (repli matériel) |

Aucun retrait de symbole M9.

## Qualification

- `nimble test` — portable, dispatch runtime
- `nimble testSimd` — exige AVX2+ (`-d:nimmlExpectAvx2` ; AVX-512 OK si présent)
- `nimble testSanitize` / `testBounds` — les noyaux doivent rester propres
- `tools/bench_cpu.nim` — GFLOPS GEMM + bande passante

## Matrice prévue (thèmes suivants)

| Thème | Contenu |
|-------|---------|
| NEON/SVE | `backend/arm/`, aarch64 / Apple Silicon |
| OS Linux | `backend/os/linux.nim` : alloc alignée, huge pages, affinité, topologie, timer |
| macOS/Windows | `backend/os/macos.nim`, `windows.nim` + jobs CI |
| INT8 | Packing `[out][in]` + `nml_int8_gemv_f32` (AVX-512) / NEON ; VNNI helper |
