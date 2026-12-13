# Provenance NimML

Source : [nimblue @ 4f9fa3ed29ac1bfbac93616c0211df22ee1e55a4](https://github.com/ThomasValbret/nimblue/tree/4f9fa3ed29ac1bfbac93616c0211df22ee1e55a4/nimml).
Extraction le 2026-12-04 vers le dépôt privé nimML. Sources et tests repris ; configurations adaptées pour ne plus imposer AVX2/FMA, façade ajoutée sous src/nimml.nim pour Nimble. Licence MIT initiale du dépôt cible conservée. Le dépôt source reste inchangé. Les affirmations de preuve ci-dessous sont historiques, non une qualification indépendante du transfert.

# Provenance — NimML (résidu nimblue)

## Motif nimblue

Bibliothèque ML CPU-first en Nim pur : tenseurs `float32`, kernels SIMD (`{.emit.}` AVX2/FMA + fallback scalaire), pool threads, GEMM bloqué, linalg dense. Stdlib + libc/posix + intrinsics compilateur uniquement — **pas** d’import agent/providers.

## Emplacement

Package voisin `nimml/` à la racine (sibling de `src/nimblue`), pour ne pas casser les preuves DEM-13 (`nimble test` / `nimble exercise`).

## Preuve

```bash
nimble nimmlTest   # T2–T9 + test_transformer + test_transformer_io
nimble test        # DEM-13 inchangé
nimble exercise
```

Profil : `-mm:atomicArc -threads:on -O3 -mavx2 -mfma` (pas de fast-math ; pas d’asm fragile par défaut).

## Requalification

Si NAL / Studio / autre produit a besoin d’opérateurs tenseurs ou ML hors SDK : extraire le module concerné après preuve d’exercice isolé (compile + tests dédiés).

## Périmètre livré (T1–T3)

`alloc`, `tensor`, `simd`, `pool`, `elementwise`, `reduce`, `gemm`, `linalg` + tests `nimml/tests/test_t{2,3}.nim`.

## Lot T4–T6

Autograd (define-by-run), broadcast, nn_layers (Dense/Conv2D/MaxPool/Flatten/Dropout/LayerNorm/activations), losses, optimizers + schedulers. Preuve : `nimble nimmlTest` (T2–T6). BatchNorm1D/Embedding omis (source plan manquante).

## Lot T7–T8

`data/` (PCG32 RNG, Dataset/DataLoader, transforms), `nn/model` (Sequential), `train/` (metrics + fit/evaluate/predict, early-stop, clip). `random*InPlace` via `globalRng`. Prefetch-thread non implémenté (décision plan). Preuve : `nimble nimmlTest` (T2–T8).

## Lot T9

`classic/` : LinearRegression (ridge LU), LogisticRegression (Adam), KMeans++, KNN, GaussianNB, CART/RandomForest, PCA (`eigh`). Jacobi `eigh` corrigé (RᵀBR). Tests hold-out + cas limites (colinéarité, variance nulle). Preuve : `nimble nimmlTest` (T2–T9).

## Lot T12–T16

`nn/transformer_ops` (seqLinear, seqNorm Layer/RMS, GELU/SiLU, dropout, tokenEmbedding, positions, meanPool), `nn/attention` (MHA/GQA, causal/window, RoPE, ALiBi, KV cache), `nn/transformer` (FFN + blocks + decoder cross), `nn/transformer_models` (LM, encoder classifier, seq2seq, masked CE, generate). Dispatch `Layer.forward`/`backward` en méthodes `{.base.}` (branches T5 inchangées). Preuve : `nimml/tests/test_transformer.nim` via `nimble nimmlTest`. Hors scope historique (livré ensuite) : FlashAttention / paged KV / LoRA.

## Lot T17–T18

`nlp/tokenizer` (byte BPE entraînable + WordPiece vocab externe), `backend/quantization` (QuantLinear INT8/INT4 per-canal, eval only, stockage), `io/safetensors` (sous-ensemble local de confiance F32/F16/BF16→F32, bornes hostiles, `layerWeights` / `restoreLanguageWeights`). Preuve : `tests/test_transformer_io.nim` + `tests/test_ci_robustesse.nim` via `nimble test`. Hors scope : prétraitement GPT/BERT complet, QAT / SIMD entier, sharding / HF name mapping, mmap.
