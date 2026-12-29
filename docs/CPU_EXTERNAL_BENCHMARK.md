# CPU comparison with external ML libraries — lots 82–86

The benchmark covers tensor operations, classical learning, MLP/CNN training
and typed causal LM inference, complementing the independent oracle campaigns.

| Workload | Input sizes (rows, inner, columns or train/query/features/k) | Reference |
|---|---|---|
| Preallocated GEMM | 64×128×64; 512×512×512 | NumPy matmul(out=), Torch mm(out=) |
| KNN regression prediction | 1024/64/16/5; 4096/128/32/5 | scikit-learn uniform-weight brute Euclidean |
| MLP training step | batch/in/hidden/out: 32/64/64/16; 64/256/256/64 | PyTorch eager autograd, SGD |
| CNN training step | batch/in/hidden/out/H/W: 2/3/8/4/12/12; 4/8/16/8/24/24 | PyTorch eager conv2d, SGD |
| Full typed LM prefill | prompt/width/heads/KV heads/hidden/vocab/depth: 32/32/4/2/64/128/1; 128/64/4/2/128/256/2 | PyTorch eager causal model, math SDPA |
| Full typed LM decode | Same two models, eight forced tokens appended | PyTorch resident KV, math SDPA |

MLP uses dense → tanh → dense, mean MSE over all outputs, SGD lr=0.01,
no momentum or weight decay; NimML manual differentiation with prepared
buffers. This is a comparison of public eager training paths, not a pure
kernel or matched allocator benchmark. Every step uses the same fixed batch;
warmups update weights and are included in the numerical trajectory, but
not in the timing samples.

## Reproduce

Linux little-endian, Nim 2.4+, Python 3.12, native toolchain, taskset.
Install dependencies in a dedicated Python environment, not the NimML
runtime:

```sh
python -m pip install -r tools/cpu_external_requirements.txt
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python tools/test_cpu_external_bench.py
nim c --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/bench_cpu_external tools/bench_cpu_external.nim
python tools/cpu_external_bench.py --nim build/bench_cpu_external --output build/cpu-external --threads 1,2,4
```

The output path must not exist. Use `--smoke --threads 1 --warmup 2 --repeats 3`
for a quick correctness run. Thread budgets must fit the current process
affinity. On smaller hosts explicitly select available budgets (e.g. 1,2).
Full runs now contain 26 backend/shape groups per budget (78 at 1,2,4);
smoke contains 13 at one budget. Paired source-revision runs add one
baseline per shape (38 groups per budget, 114 at 1,2,4). The separate GitHub Actions workflow runs the
full shape matrix on benchmark changes or workflow_dispatch, selecting
the subset of 1, 2 and 4 threads allowed by runner affinity. The selected
budgets are recorded; a one-CPU host cannot demonstrate multicore scaling.
It is not an additional latency gate in normal CI.

## Measurement protocol

- One immutable fixture per case: little-endian FP32 arrays generated once
  by fixed seed; same bytes are loaded by all implementations. Keep hashes,
  actual arrays, case configuration and independent FP64 oracle.
- Each backend/case/budget executes in a separate process, serially, under
  the same taskset affinity (logical CPU IDs). Environment limits BLAS and
  OpenMP; Python additionally uses threadpoolctl, Torch intra/inter-op
  configuration, and sklearn n_jobs. NimML uses backendAuto and its execution
  context. These are allowed CPU budgets, not proof every worker is active.
- Compilation, initialization, input I/O, model fitting for KNN, numerical
  checking and output serialization are excluded from timed intervals.
  GEMM output is reused; KNN includes output allocation; MLP includes
  zero-grad, forward, loss, backward and SGD update. No GPU or compiled Torch.
- Warmup then repeated monotonic wall-time measurements; raw samples, median,
  p90, GFLOP/s, queries/s or samples/s, same-budget NimML speedup and scaling
  relative to one thread. Report peak process RSS (Linux VmHWM, KiB converted
  to MiB), including runtime/import/setup overhead, not tensor-only memory
  or allocation counts. No arbitrary subtraction between processes.
- FP64 oracle uses NumPy matmul, explicit Euclidean distances with separated
  neighbours, and analytic MLP backward. Full GEMM/KNN output and every MLP
  loss, final parameter and prediction are checked with workload-specific
  absolute/relative thresholds. Nonfinite, incomplete or incorrect values,
  invalid thread budgets and invalid timings fail the run. There is no
  timing-based pass/fail criterion on shared runners.

## Evidence

`host.json` records commit, tracked dirty state, CPU info/affinity, cgroup
limits, selected budgets, compiled worker SHA-256, NumPy version and
platform. `summary.csv` and `report.json` contain paired metrics;
each child directory contains raw values, timings, log and correctness
diagnostics. CI also uploads pinned-reference package versions. The speedup
column means external backend median / NimML median: greater than 1 favours
NimML. Report only completed, oracle-passing runs. For publication repeat
full campaigns on the same dedicated host, controlling frequency, SMT,
thermal state, library versions and background load; CI is a smoke and
observational measurement environment, not an absolute performance ranking.

Scope limitations: synthetic workloads, one numerical dtype, small
causal LM configurations (not pretrained production LLMs), no
packaging/runtime modifications, no proof of real-dataset quality. FP64 oracle arithmetic is independent of NimML but
NumPy is also one timed library; it is not an arbitrary-precision oracle.
No actual performance results are asserted by this document.

## Lot 84: paired source revisions

On benchmark/GEMM PRs, CI compiles the exact same Nim worker against the
PR base and the candidate. Both binaries run on the same host, same
fixtures and same allowed logical CPUs in the shuffled backend order.
The baseline is labelled `nimml-base`; its actual numerical output must
also pass the FP64 oracle. The `candidate_vs_base` column is baseline
median / candidate median, greater than 1 favours the candidate. With
three budgets and six shapes this adds 18 observations (60 groups total).
The host receipt contains the base commit and both binary hashes.
To reproduce against a locally compiled base worker, pass
`--baseline-nim PATH --baseline-commit SHA` to the harness. Manual runs
without this option retain the original external-only comparison.

Lot 84 retains the 8-wide packing contract; full panels avoid per-element
tail tests, and an AVX-512-only 8x16 microkernel combines two existing B
panels for K panels of at least 64. Short K, odd tails and other ISAs
retain the previous microkernel paths. Every coefficient keeps its K
accumulation order. Performance is qualified from paired observations,
not inferred from wider SIMD registers.

## Lot 85: direct packing for transposed operands

For the existing packed GEMM path, a positive column-major view can be
consumed directly via the opposite eight-wide packer. This avoids
materializing the full transposed operand for Dense and sequence-linear
backward. Ordinary row-major inputs, short work, decode and arbitrary
stride fallbacks retain their prior arithmetic paths. A transposed operand
does not alter K order or the microkernel selection. `matmulAccumAT`
exposes C += A^T B; `matmulBA` retains its historical copy when the output
aliases B^T. No persistent weights cache is introduced.

The worker additionally records `mlp_f32_buffer_allocs` for every measured
MLP step, in both base and candidate receipts. This is the legacy F32
tensor-buffer allocation counter; scoped GEMM scratch and general runtime
allocations are excluded. Compare these counts alongside latency, not
instead of process RSS or full numerical trajectory checks.

## Lot 86: CNN and complete typed causal LM

CNN uses two 3x3 same-padded NCHW cross-correlations with tanh between
them, mean MSE and SGD lr=0.01. NimML uses public ckAuto and manual
backward; PyTorch uses eager conv2d/autograd. The independent NumPy FP64
oracle explicitly accumulates spatial kernel offsets and their analytic
adjoints; every loss (including warmup), final weight and output is
verified. Harness tests check the VJP by central finite differences.
The allocation receipt adds `cnn_f32_buffer_allocs`.

The LM uses pre-LayerNorm, GQA, interleaved RoPE (base 10000), ReLU FFN,
final LayerNorm and tied embedding/head, with no bias in affine projections.
All weights and token IDs are fixture files shared by the two runtimes.
NimML uses the strict FP32 typed generation session with 16-token pages;
PyTorch uses an equivalent eager stack with math SDPA and contiguous KV.
No sampling, tokenizer, EOS, external models, downloads or text generation.

- Prefill measures new session/cache creation and prompt ingestion through
  the final vocabulary logits (last-token projection only).
- Decode creates a fresh session and runs prefill outside the timer, then
  measures a block of eight fixed-token appends, retaining every last-token
  logit. Both cases verify all measured repeats. Decode p90 and median
  refer to the eight-token block; throughput is tokens per second.
- Cache policy is part of the measured API path: NimML reserves capacity
  metadata and lazily allocates pages, PyTorch allocates a contiguous
  capacity tensor at session creation. Decode includes any newly allocated
  page; these are not identical cache allocators. Record actual allocated
  and reserved KV payload bytes separately from process peak RSS.
- Dense NumPy FP64 recomputes the whole causal sequence without a cache.
  The harness checks every vocabulary coefficient against this reference
  at the relevant positions, including each of the eight appended tokens.
  It also checks causal isolation under a changed future token.
- Existing GEMM/KNN/MLP tolerances and fixtures are unchanged. CNN and LM
  use explicitly separate thresholds, not a global relaxed tolerance.
  No measured performance claims until actual CI receipts pass.

The paired workflow compiles the new benchmark worker against both the base
and candidate because both already expose the required public APIs. A
benchmark-only lot should not be read as a kernel acceleration.
