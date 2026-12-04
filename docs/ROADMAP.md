# Roadmap — NimML standalone

Status: proposal, 2026-12-04. Keep CPU-first and stdlib-only runtime; optional Python reference tests are development tools only. Preserve existing public names through compatibility shims where reasonable. Do not remove working functionality to simplify tests.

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
- Unify parameter ownership, shared weights, gradients and optimizer state; checkpoint config, tokenizer, optimizer/RNG and epoch, atomic persistence. Gradient accumulation/clipping, reproducible resume, early-stop restore best, train/eval exception safety.
- Split nn_layers and transformer_ops by concern using compatibility exports; retain one Layer/Model API. Add recurrent GRU/LSTM, convolution improvements, normalization and sequence tasks with gradient checks.

## P2 / 0.3: useful Transformer training and inference
- Validate Q/K/V and cross-attention vs PyTorch with identical weights/masks; multiple batch sizes, all-masked rows, repeated IDs, GQA grouping, long contexts and cache invalidation; enforce memory budgets. Add integer token IDs and arbitrary boolean masks.
- Implement exact streaming/blocked online softmax, recomputed backward and parity with dense oracle; genuine sliding-window complexity reduction, batched prefill, paged/ring KV only after baseline.
- Integrate quantized projections into full model inference; per-group INT4/INT8, quantized KV optional; measure actual RSS, tokens/s and perplexity rather than advertise compression as acceleration.
- SafeTensors reader hardening (duplicate keys, bounds, file mutation, header limits), F16/BF16 import, architecture-specific name/transposition mappings, tokenizer persistence and exact model-specific normalization. Start with one small legally usable checkpoint and logits parity vs reference. No arbitrary remote code execution.
- LoRA, tied embeddings and masked language modeling with gradient tests; QLoRA, MoE, mixed precision and speculative decoding only after the simpler path qualifies.

## P3 / 0.4+: research platform
- Modular attention/FFN/norm/position interfaces, configurable sparse/recurrent/state-space experiments; benchmark against fixed tasks and budgets with seeds and baselines.
- Optional BLAS/NEON/AVX512/GPU backends behind stable kernel contracts, never mandatory. Profiling harness with wall time, peak RSS, GFLOPS, tokens/s and error bars; compare same hardware and numerical precision.
- Small native examples: tabular regression/classification, CNN, sequence classifier, tiny language model, encoder-decoder. Publish documentation and compatibility policy, then stable 1.0 only after reproducible CI, package install and end-to-end proofs.

## Definition of done per change

Source, tests (normal and adversarial), reproducible command, failure behavior, provenance and measured result. No mocks presented as functionality; no benchmark claims without run artifacts. New modules default to experimental until contract tests qualify.
