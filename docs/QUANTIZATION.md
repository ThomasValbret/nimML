# Quantification — réversible vs inférence compacte

Documentation en français. Deux opérations distinctes : la quantification
**réversible** (expérimentation) et la conversion **définitive** en modèle
d’inférence compact (économie mémoire réelle). Ne pas confondre les deux.

## 1. Quantification réversible

API :

| Procédure | Rôle |
|-----------|------|
| `quantizeReversible(m, bits=8)` | Overlays QuantLinear sur attn / FFN / tête LM |
| `dequantizeRestore(m)` | Retire les overlays ; poids F32 inchangés |
| `quantizeAttentionReversible` / `dequantizeAttentionRestore` | Idem, une attention |
| `quantizeFeedForwardReversible` / `dequantizeFeedForwardRestore` | Idem, un FFN |
| `quantizedLinear` / `quantizedDense` | Construit un `QuantLinearLayer` depuis SeqLinear / Dense |

Alias historiques (compat) : `enableLanguageModelQuant` /
`disableLanguageModelQuant` (et variantes Attention / FFN).

### Comportement

- Crée des projections INT4/INT8 **par canal de sortie** (scales + biais F32).
- Les poids Float32 d’origine **et** leurs gradients restent alloués.
- Le forward d’évaluation utilise les overlays ; `training = true` est refusé
  tant qu’un overlay est actif.
- `dequantizeRestore` permet de reprendre l’entraînement sur les poids F32.

### Coût mémoire (réversible)

Pour les projections linéaires d’un LM :

```
total ≈ stockage_F32 + stockage_quant
```

avec `stockage_quant ≈ codes (+ packedI8 INT8) + scales + biais`.

Le ratio `reversibleQuantMemoryOverheadRatio(m)` est **> 1** : la voie
réversible **augmente** la mémoire des projections (typiquement ≈ +25 % en
INT8, davantage si `codes` et `packedI8` coexistent). Ce n’est **pas** une
économie. Utiliser `languageModelFloatLinearStorageBytes`,
`languageModelQuantStorageBytes`, `languageModelProjectionStorageBytes`.

## 2. Conversion définitive (`freezeForInference`)

API :

| Procédure | Rôle |
|-----------|------|
| `freezeForInference(m, bits=8, opt=nil)` | Quantifie si besoin, libère F32/grads des projections, `resetState(opt)` |
| `toCompactInference` | Alias |
| `freezeAttentionForInference` / `freezeFeedForwardForInference` | Couches isolées |
| `freezeDenseForInference` / `freezeModelDensesForInference` | Dense → QuantLinear dans un Sequential |
| `languageModelIsCompact` | Flag après freeze |
| `compactInferenceWeightRatio(m, floatBaseline)` | quant / F32 de référence |

### Comportement

- Libère les poids F32 des projections quantifiées, leurs gradients, les
  états d’optimiseur passés en argument, et les caches d’entraînement.
- Ne conserve que packed INT8 (ou codes INT4), scales, biais. Les
  embeddings / normes restent F32.
- Flag `m.compactInference = true` ; pas de retour à l’entraînement :
  backward / `training=true` / `dequantizeRestore` →
  `"compact inference model: training/backward unavailable"`.
- Réduction attendue ≈ **4×** sur le stockage des poids INT8 des projections
  quand `inF` est grand (`compactInferenceWeightRatio` ≲ 0.30 ; ex. d=64
  → ≈0.27). Sur de tout petits modèles les scales/biais pèsent plus. Grads et
  moments d’optimiseur à zéro.
- Sortie d’inférence **identique** à l’overlay réversible (mêmes codes/scales).

## 3. Tolérances numériques

- Couche unique : borne analytique de quantification
  `0.5 * (max|W_j|/qmax) * Σ|x|` (voir `tests/test_transformer_io.nim`).
- LM empilé (tiny) : `maxAbsDiff < 2.0` entre forward F32 et INT8
  (`tests/test_lm_inference.nim`). Après freeze, la sortie doit être
  **identique** à celle de l’overlay réversible (mêmes codes/scales).

## 4. Sérialisation compacte (`nimml-compact-v1`)

Hors bande des checkpoints d’entraînement `nimml-ckpt-v2` (zéro delta
manifeste v2). Pas de moments d’optimiseur ni d’exigence `stableKey`.

| API | Rôle |
|-----|------|
| `saveCompactInference(m, path)` | Publie `path.nimmlcompact/` (atomique) |
| `loadCompactInference(m, path)` | Charge dans un LM déjà construit (arch match) |
| `compactDirFor` / `resolveCompactDir` | Résolution de chemin |

Disposition :

```
<path>.nimmlcompact/
  META.json                 # format, arch, projections, sha256 fichiers
  residual.safetensors      # embeddings / normes / position (F32)
  scales_bias.safetensors   # scales + biais par projection
  codes.bin                 # INT8 packed [out][in] ou codes INT4
```

Écriture via `io/atomic_fs` (`writeFileAtomic`, `publishDirectoryAtomic`) ;
empreintes `io/hash_sha256`. `save` exige `m.compactInference` (après
`freezeForInference`). `load` réinstalle les overlays puis
`sealLanguageModelCompact`.

### CPU projection locality

The INT4 and code-only INT8 forward path now traverses input-major stored
codes in adjacent output-channel tiles (32 at a time), accumulating each
output in the original input order using float64. Odd widths, high-nibble
starts and incomplete tiles are handled explicitly. The serialized layout,
scales, persistent storage, packed INT8 SIMD dispatch and quantization
scheme are unchanged. Only a fixed-size stack accumulator is added per
job; no unpacked persistent copy of INT4 weights is introduced.


The multi-row path also processes pairs of input rows using a single
weight/code traversal. Every row retains its own accumulators and the
same summation order; the odd final row uses the original kernel.
Dispatch requires at least two rows, dimensions >= 64 and enough output
tiles to occupy the current scoped worker capacity. Packed INT8 has
dedicated AVX512 and NEON pairs with the original lane reductions and
scalar tails; for packed SIMD both dimensions must be >= 256 (smaller
projections retain the established GEMV). Scalar packed INT8 and code-only
INT8 use float64 accumulation. The storage and serialization contracts
are unchanged. See [CPU profiling](CPU_PROFILING.md) for measurements and
limitations.

### Packed INT8 AVX2 / AVX-512 locality (lot 9)

A selected AVX2/FMA backend now has its own packed-INT8 kernel instead
of the scalar fallback. It transposes a temporary 4-output x 8-input
byte tile in SIMD registers, accumulating four **independent output
channels** in binary64 input order, for one row or a pair. The product
of a float32 activation and signed byte is representable exactly in
binary64; the scale multiplication and bias addition retain separate
rounding. Scalar parity is bitwise on the qualification fixtures
(including mixed magnitudes and tails). There is no activation
quantization, change of weights, or persistent auxiliary layout.
Dispatch requires AVX2/FMA support, both dimensions >=128 and at least
65536 weight elements. Smaller projections keep the old fallback.
The scalar, code-only INT8 and INT4 kernels and ARM NEON path retain
their established arithmetic.

On selected AVX-512/FMA hardware, four input rows can reuse the same
decoded weight stream, with the established per-row lane reductions.
Measured cache locality restricts this path to an effective single
thread (including a scoped budget of one), at least four rows, input
width 768..1024 and output width >=768. The remaining 1..3 rows use
the existing singleton/pair kernels. Multi-thread workloads and wider
inputs keep the existing pairs; the wider-input pilot was slower.
The AVX-512 F32-activation kernels no longer compile under an implicit
VNNI target; only the separate VNNI function has that target.

See [CPU profiling](CPU_PROFILING.md) for measurements and variance.
