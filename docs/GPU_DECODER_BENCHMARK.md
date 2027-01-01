# Paired decoder latency campaign — lot 109

Lots 106–108 reduced the number of commands and temporary allocations.
This campaign measures the actual host-observed latency on one runner
instead of assuming that fewer commands guarantee faster execution.
No library runtime code changes in lot 109.

## Workloads

Two seeded, untrained LlamaForCausalLM models are created by Transformers
4.55.4, written to FP32 SafeTensors and reloaded by every worker. Both
use GQA, classic RoPE, RMSNorm and SwiGLU. The small model has D=128,
2 layers, Hq/Hkv=4/2, FFN=256, vocab=512. The medium model has D=256,
4 layers, Hq/Hkv=8/2, FFN=512, vocab=1024. The four workloads are
B=1/T=16 and B=1/T=128 for small; B=1/T=64 and B=2/T=64 for medium.
After prefill each sequence performs four greedy selection + decode
steps. These are larger controlled fixtures, not production-scale LLMs
or pretrained language models.

## Method

The exact merged engine commits for 106, 107 and 108 are checked out
separately. The same worker source is compiled with Nim 2.4.0, release,
O3 C, atomicArc and isolated nimcache. SHA256 identities are recorded.
Each engine is tested with the optional allocation cache off/on (16 MiB
limit, 128 idle entries), and PyTorch CPU eager FP32 with two threads
provides a reference. Both PoCL and PyTorch workers inherit the same
two allowed logical CPUs. These CPUs are not exclusive physical cores.
For every workload, three interleaved rounds each run all seven
participants sequentially with rotated/reversed order. Each invocation
uses two warmup sequences followed by three measured sequences:
nine prefill samples and 36 greedy+decode samples per participant/workload.
All raw samples, schedules, model hashes and receipts are kept.

The native plain measurements use ordinary, unprofiled synchronous
contexts. Prefill times resident token input -> all logits with a
preallocated, reset fixed KV cache. Greedy+decode includes argmax on
device, release of previous logits, and decode of the selected token
until logits are ready. Explicit observation downloads and final output
cleanup occur outside the timer. PyTorch performs CPU eager forward
with its dynamic KV cache; initial allocation is included in prefill,
so its latency is contextual, not a pure kernel or equivalent cache
policy comparison. Model load, context and session setup are separate.
No tokenizer, input transfer, EOS processing or network overhead.
The two clock implementations measure elapsed host time, not device
event durations. The four measured decode positions are also reported
separately, rather than equating different prefix lengths.

One extra diagnostic invocation per native participant/workload (in the
first process, **after** ordinary timing, using a distinct profiled
context) has two warmups and one sampled sequence. It records kernel
and scalar-transfer event sums, logical allocation counts and peak
live payload. Ordinary timing records native create/reuse/release
counts and live/reserved payload independently. Lifetime reserved peak
includes setup and preceding trials, not only the current step.
Event sums are not host times; neither payload includes driver overhead.
All remaining live/idle storage must be released after trim.

Correctness is a precondition for reporting: every measured sequence
must reproduce its observations bitwise within each worker; each
native lot/cache/profile mode and each round must match the original
lot 106 outputs bitwise. All native prefill and generated-token logits
must match PyTorch with the unchanged atol=5e-5, rtol=5e-4; all greedy
IDs must be equal. No tolerance relaxed. Six contract tests reject
incomplete/duplicate rows, bad timing, invalid profiles and numeric
mismatch. Summary includes median, nearest-rank p90, min/max, token/s,
per-prefix medians and ratios of medians within each paired round.
The sample counts are small: p90 is descriptive, not a service-level
tail estimate. No latency pass threshold. Slower results are retained.

## Run

The PR workflow .github/workflows/opencl-decoder-latency.yml runs on
hosted Ubuntu/PoCL CPU, pinned CPU reference stack from lot 106.
It is intentionally scoped to the benchmark sources, not every code
change: it compares fixed historical engines. Manual dispatch with
hardware=true uses a configured self-hosted Linux OpenCL GPU runner
and requires the same Python stack, clinfo and two available logical
CPUs. Default is CPU; hardware qualification is never implicit.

The report artifact contains summaries and raw JSON/logs, source and
worker hashes, environment and full reference/current representative
observations for each workload. Repeated observation binaries are
compared and hashed before removing duplicates; all hashes retained.
A separate fixture artifact preserves both SafeTensors checkpoints.
All four requests are retained in the report. The fixture request file
is overwritten for each workload of that model; weight/config hashes
must remain unchanged. Models are small untrained fixtures and PoCL
is CPU execution, not a physical GPU performance claim.

```sh
# Compile the same tools/bench_decoder_latency.nim source in each
# exact checkout with the workflow's flags, then:
NIMML_OPENCL_TEST_DEVICE=cpu python tools/bench_decoder_latency.py campaign \
  --lot106 build/bench-106 --lot107 build/bench-107 --lot108 build/bench-108 \
  --output build/decoder-bench-report --fixtures build/decoder-bench-fixtures
```
