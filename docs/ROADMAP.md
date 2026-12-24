# Roadmap — NimML standalone

Status: proposal, 2026-12-04. Keep CPU-first and stdlib-only runtime; optional Python reference tests are development tools only. Preserve existing public names through compatibility shims where reasonable. Do not remove working functionality to simplify tests.

## Architecture policy — independent modules, shared contracts (2026-12-04)

Separate model architectures and hardware implementations structurally rather than using a growing collection of feature flags. This is the intended direction, not a claim that the current tree has already been reorganized.

### Neural architectures
- Organize reusable layers by operation under `nn/layers/` (linear, convolution, normalization, activation, embedding, attention, recurrent, feed-forward). Keep the Layer/Model interface and common parameter, gradient and training-mode contracts in the common layer.
- Organize network families under `nn/architectures/`: start with `mlp.nim`, `cnn.nim`, `rnn.nim`, `transformer/` (blocks, encoder, decoder, language model). Give future `ssm/`, `moe/` and hybrid families their own modules when justified. A small architecture may remain one file; split when its implementation warrants it. Share primitives rather than duplicate them.
- No `-d:enableTransformer`, `-d:disableCNN` or similar model switches. Different families and variants must coexist in one program and be composable. Public imports and exports, ordinary constructors, generic types and configuration values express choices. Optional umbrella imports are convenience, not an obligation to import unrelated modules.
- Separate a generic Transformer engine from model-specific presets and checkpoint adapters. Do not equate architecture presets with exact compatibility until numerical parity has been established.

### Hardware kernels
- Organize `backend/` around an explicit kernel contract and independent implementations: `scalar/`, `x86/avx2/`, future `x86/avx512/`, `arm/neon/`, and optional `gpu/` or `blas/` adapters. Each implementation can begin as one file and grow into operation-specific files. Keep quantization format/storage distinct from hardware-specific kernels.
- Select compatible modules at compile time for the target platform (e.g. Nim target architecture guards); within a compatible platform, select the fastest qualified kernel at runtime through feature detection and a dispatch table. The scalar implementation is always available as the reference and fallback. Do not compile the entire portable executable with AVX2/FMA flags: ISA-specific compilation must be confined to eligible kernel code, with safe detection before invocation. Unsupported targets must not parse/compile incompatible intrinsics.
- Allow explicit backend choice for reproducibility, diagnostics and differential tests. Separate CI profiles are useful for qualification, not a burden on normal library consumers. Optional external backends are separate imports/adapters, without mandatory dependencies on the native baseline.
- Treat kernel contracts, dtype/layout/alias rules and numerical tolerances as shared specifications; compare each implementation against the same scalar oracle and verify the actual dispatch on supported and unsupported targets.

### Metaprogramming
- Prefer ordinary procedures and types first, Nim generics for dtype and static shape/tile specialization when warranted, templates for small repeated kernel/layer patterns and macros only for demonstrably repetitive generation (e.g. dispatch tables or registration). Preserve readable generated code and diagnostics; avoid macros that hide gradient ownership, control flow, allocations or validation.
- A generated variant must have the same externally testable semantics as its reference. Measure compile time, binary size and runtime before adopting a specialization. Do not generate every possible combination indiscriminately.
- Migrate incrementally after baseline qualification, keeping compatibility re-exports from `ops/nn_layers.nim`, `nn/transformer_ops.nim`, `nn/attention.nim` and other current public paths. Move existing implementation before rewriting it; preserve test coverage and demonstrate a program using at least two neural families together.

## P0 / 0.1: qualify the baseline before expanding
- Run every imported test on Nim 2.4.0 with portable scalar and explicit AVX2/FMA profiles; add native ARM64 qualification, debug bounds/overflow checks and sanitizer builds where supported. Publish commit, compiler, ISA, exit codes; never call an unexecuted test passing.
- Audit core/tensor and alloc: shape/stride/product overflow, empty tensors, rank-0, read-only broadcast, offset and aliasing contract, allocation limits; differential tests against NumPy.
- parallel/pool: serialize simultaneous submitters and shutdown, make nested submission safe, ensure worker exception handling never deadlocks, propagate failure to caller; test thread counts 1/2/odd and repeated lifecycle.
- ops/gemm and SIMD: rectangular, multi-KC, tails, transposed/strided input, alias rejection, zero dimensions; scalar oracle and numeric edge cases (NaN/Inf, under/overflow). Require scalar/SIMD parity within documented tolerances. No fast-math default; runtime CPU dispatch only after feature detection tests.
- core/autograd: fresh intermediate gradients each backward, explicit leaf accumulation, shape checking, mutation/version and graph lifetime; independent finite differences with nonuniform upstream gradients. Decide one canonical differentiation contract, bridge manual Layer backward to it without duplicate gradient accumulation.
- Test clean package installation and external consumer import; examples must actually compile and run. Restore omitted demos/benchmarks only if useful and sourced. Finish BatchNorm1D and general Embedding or explicitly mark unsupported.

## P1 / 0.2: numerical and training foundations
- General dtype strategy (F32/F64 first, integer indices, bool masks); keep contiguous fast path. Add safe strided iterator, batched matmul, axis reductions, gather/scatter-add, masks, stable softmax/logsumexp, reductions and loss weighting.
- QR least squares, SVD, robust ridge regression/PCA, sparse CSR/COO with reference implementations; independent holdout validation for classic ML.
- Unify parameter ownership, shared weights, gradients and optimizer state (`docs/PARAMETER.md`); checkpoint config, tokenizer, optimizer/RNG and epoch, atomic persistence. Gradient accumulation/clipping, reproducible resume, early-stop restore best, train/eval exception safety. Separate per-forward execution context (`LayerCtx` / `forwardCtx` / `backwardCtx`, see `docs/LAYER_CTX.md`) so shared weights with deferred Autograd stay correct.
- Split nn_layers and transformer_ops by concern using compatibility exports; retain one Layer/Model API. Add recurrent GRU/LSTM, convolution improvements, normalization and sequence tasks with gradient checks.

## P2 / 0.3: useful Transformer training and inference
- Validate Q/K/V and cross-attention vs PyTorch with identical weights/masks; multiple batch sizes, all-masked rows, repeated IDs, GQA grouping, long contexts and cache invalidation; enforce memory budgets. Add integer token IDs and arbitrary boolean masks.
- Implement exact streaming/blocked online softmax, recomputed backward and parity with dense oracle; genuine sliding-window complexity reduction, batched prefill, paged/ring KV only after baseline.
- Integrate quantized projections into full model inference; distinguish reversible overlays (`quantizeReversible`, keeps F32) from compact inference (`freezeForInference`, frees F32/grads); per-group INT4/INT8, quantized KV optional; measure actual RSS, tokens/s and perplexity rather than advertise compression as acceleration. See `docs/QUANTIZATION.md`.
- SafeTensors reader hardening (duplicate keys, bounds, file mutation, header limits), F16/BF16 import, architecture-specific name/transposition mappings, tokenizer persistence and exact model-specific normalization. Start with one small legally usable checkpoint and logits parity vs reference. No arbitrary remote code execution.
- LoRA, tied embeddings and masked language modeling with gradient tests; QLoRA, MoE (see `docs/MOE.md`), mixed precision and speculative decoding only after the simpler path qualifies.

## P3 / 0.4+: research platform
- Modular attention/FFN/norm/position interfaces, configurable sparse/recurrent/state-space experiments; benchmark against fixed tasks and budgets with seeds and baselines.
- Optional BLAS/NEON/AVX512/GPU backends behind stable kernel contracts, never mandatory. Profiling harness with wall time, peak RSS, GFLOPS, tokens/s and error bars; compare same hardware and numerical precision.
- Small native examples: tabular regression/classification, CNN, sequence classifier, tiny language model, encoder-decoder. Publish documentation and compatibility policy, then stable 1.0 only after reproducible CI, package install and end-to-end proofs.

## Definition of done per change

Source, tests (normal and adversarial), reproducible command, failure behavior, provenance and measured result. No mocks presented as functionality; no benchmark claims without run artifacts. Public training/API modules live in the core tree (`nn/`, `train/`, `io/`, …). The `experimental/` package is reserved for research ML methods and architectures (see `src/nimml/experimental/README.md`), not for parking unfinished general API.

## Audit correction batch (2026-12-12)

Implemented in the audit branch: serialized persistent pool with worker failure reporting; checked stride multiplication; broadcast fill rejection; fresh intermediate adjoints; coupled Adam decay; SGD decay ordering; convolution fan calculation; PCG dropout; split classic layer and sequence layer implementations into modules, with original import facades; transformer blocks/models moved to architecture subdirectory. Tests added for these fixes and simultaneous submit/shutdown. CI must qualify both profiles before merge.

Still open: canonical Layer/Autograd bridge (manual parameter gradients remain), exhaustive tensor metadata and kernel boundary checks, ARM64 qualification, actual ISA dispatch, attention memory optimization, full model quantization and advanced LM features. This batch is deliberately not a claim that every audit recommendation has been completed.

## Approved roadmap — 2026-12-21 (lots 34–50)

Decision recorded in [PR #118](https://github.com/ThomasValbret/nimML/pull/118#issuecomment-7917588820).
Finish classical ML at lot 36, then prioritize neural foundations and native CPU inference.
Lot numbers are indicative, not a statement of delivered capabilities.

| Lot | Scope |
|---|---|
| 34 | Native weighted CSR mini-batch KMeans |
| 35 | Dense/CSR incremental pipelines and resumable training |
| 36 | Classical ML API, correctness and performance audit |
| 37 | Canonical Parameter, gradient and optimizer ownership |
| 38 | Composable neural graphs and hybrid architectures |
| 39 | Native FP16/BF16 and mixed precision |
| 40 | Gradient checkpointing and memory planning |
| 41 | Independent neural validation against PyTorch |
| 42 | Real HF checkpoint import and exact tokenizer parity |
| 43 | Full compact groupwise quantization |
| 44 | CPU training/inference kernel optimization |
| 45 | KV caches and generation scheduler optimization |
| 46 | GGUF and extended ONNX interoperability |
| 47 | Real datasets, examples and high-level API |
| 48 | External performance benchmarks |
| 49 | Documentation and API stability |
| 50 | Public release qualification |

Use separate Omnitest correctness, performance, memory, determinism and real-workload
campaigns. Require exact source provenance, independent references and measured
results; preserve the six CI gates, including ARM64, and merge commit ancestry.

Lot 36 closure evidence: [classical consolidation audit and benchmark](CLASSIC_CONSOLIDATION.md).
Treat the measured qualification separately from the approved roadmap; do not mark
this milestone complete until the candidate CI and oracle campaigns pass.

Lot 37 begins the canonical neural migration with [Parameter ownership](PARAMETER.md)
and [structured Omnitest evidence](INDEPENDENT_ORACLE_CAMPAIGN.md).
This is a bounded first migration of high-level training and Dense ties,
not completion of every architecture's Parameter conversion or a stable-key
optimizer wire-format migration.

Lot 38: [composable neural graphs and named multi-objective training](GRAPH_COMPOSITION.md).

## Priorité actualisée — 24 décembre 2026

Quentin approuve la généralisation des précisions FP16/BF16/FP32/FP64, le choix indépendant du stockage, calcul et accumulateur, et l'adaptation par opération orientée CPU. Voir le [programme multiprécision CPU-first, lots 44–58](PRECISION_ROADMAP.md), qui prend la priorité sur la numérotation prospective 42–50 ci-dessus (objectifs HF, quantification, génération, IO et release conservés, non annulés). Les lots 42 et 43 réellement livrés sont respectivement cache de compilation et comparatif FP32 ; le lot 43 est fusionné (CI verte et 1533 réussie). Le lot 44 livre le [contrat de précision](PRECISION_POLICY.md), puis les lots suivants ajouteront les noyaux effectifs, spécialisés bas niveau par architecture et détectés à l'exécution, ainsi que la gestion fine des buffers et du cache sur preuve de gain.

Lot 45 : [conversions directes et réductions typées FP64/F32/half](PRECISION_PRIMITIVES.md). Le calcul GEMM FP64 reste au lot 46 ; aucune promesse de training F64 ou de politique auto complète.
