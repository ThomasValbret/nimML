# Local HF Llama import and resident greedy decoding — lot 106

Linux OpenCL FP32 inference for the bias-free pre-RMSNorm/SwiGLU decoder
from lot 105. Load a trusted immutable local directory with config.json and
one model.safetensors, or supply both file paths. No network downloads,
remote model code, pickle/.bin, index or shard lookup.

```nim
import nimml
import nimml/gpu

let ctx = newOpenClContext(memoryLimit=512*1024*1024)
defer: close(ctx)
setBufferCacheLimit(ctx, 4*1024*1024)
let model = loadOpenClLlama(ctx, "local-llama", maxPositions=256)
defer: close(model)
let prompt = empty([1,3])
prompt.basePtr[0]=1; prompt.basePtr[1]=7; prompt.basePtr[2]=3
let ids = toDevice(ctx,prompt)
defer: close(ids)
let session = newOpenClDecoderSession(model,1,256)
defer: close(session)
var logits = decode(session,ids)
defer: close(logits)
for i in 0..<8:
  let next = greedyNextTokens(logits)
  try:
    # Only the selected ID need be downloaded for display.
    echo toCpu(next).basePtr[0]
    close(logits)
    logits = decode(session,next)
  finally: close(next)
```

Choose capacity/position limit within the model's declared max positions,
and device/file/host limits for the actual model size. Default factory
requires GPU; tests explicitly request oclCpuTest. This example uses token
IDs, not a tokenizer; generation is fixed-step greedy, without EOS
stopping, temperature, top-k or top-p. Each decode step is transactional as
before, not the entire generation loop.

## Configuration and weights

The supported HF subset has model_type=llama; when architectures is present
it must be exactly LlamaForCausalLM. Positive compatible dimensions,
even head width, GQA/MQA/MHA, standard full-head classic split-half RoPE
and SiLU are required. Strict allowlist of supported config/metadata
fields; unknown fields fail closed. Reject enabled projection biases,
cross attention, sliding window, partial rotary, rope scaling, differing
explicit head_dim, pretraining_tp != 1, quantization and custom auto_map.
Inference ignores training dropout and generation metadata. Files from
other architectures/new config variants may be rejected intentionally.
The CPU config parser and canonical HF name/transpose mapping are reused,
but no CPU LanguageModel is instantiated.

The shared SafeTensors parser has an opt-in loadF32Checked path that
validates exact required/optional tensor keys, shapes, offsets, supported
dtypes and decoded F32 payload budget BEFORE tensor allocations. Unexpected
weights (including biases) or missing required weights are errors.
Existing CPU loader semantics remain unchanged. Supported F32/F16/BF16
storage converts to F32 for compute, not mixed precision. All decoded
weights must be finite. For tied embeddings, lm_head.weight may be absent;
if present it must equal embedding values. The immutable device model
materializes the transposed head separately, so tied weights are not
physically shared. All projections use existing canonical [in,out] layout.

Default limits: file 256 MiB, SafeTensors header 4 MiB, decoded source
payload 512 MiB, config 1 MiB, RoPE table 64 MiB. maxPositions=0 uses
config; a positive override may only reduce it. These are separate
bounds, NOT a total host RSS bound: parser scratch, transposes, tied
head copy and host runtime overhead are additional. Context memoryLimit
bounds tracked resident payload, including allocator cache. Construction
failure releases partially uploaded buffers; no model is published.
Local immutable files only, not a sandbox for malicious or concurrently
modified files. No sharded import, quantization or serialization of the
decoder session in this lot.

## Greedy primitive

greedyNextTokens takes [B,T,V] resident logits and returns [B,1] exact
FP32 integer IDs, V <= 2^24. It scans only each final-token row, selects
the lowest index on ties, rejects any nonfinite in those rows (earlier
rows deliberately ignored), and returns an owned tensor. The vocabulary
never needs to cross to the host to select a token; the finite flag does.
The result can feed decode directly. No kernel changes to prior
decoder arithmetic or KV transactions.

## Qualification

Native non-computing mock adds greedy allocation/argument/dispatch/kernel
creation/geometry/close failure coverage under ASan/UBSan. Nim release and
checked tests verify tied/untied CPU adapter parity, exact schema, budgets,
unsupported flags, late weight rejection, construction rollback and greedy
ties/invalid logits, plus zero remaining live bytes.

The external reference workflow creates three small untrained seeded models
with Transformers 4.55.4: F32 untied GQA, F16 tied MQA and BF16 untied MHA.
It serializes them with save_pretrained(safe_serialization=True), checks
stored dtypes/weight keys, reloads the actual artifacts in PyTorch FP32
eager mode, and invokes a separately compiled native consumer. Two batches,
five prompt tokens, chunks [2,1,2], six greedy steps. Compare all prompt,
chunk and generated-token logits with fixed atol=5e-5, rtol=5e-4; all greedy
IDs must match. HF cache is also compared to its independent full
recomputation. Native allocator cache off/on must produce identical bits.
Readbacks for observation are outside the profiled generation scope.
Receipts include versions, commit, file hashes, actual weights and all
observations, minimum reference argmax margin and max error. No pretrained
quality or speed claim; generated small fixtures are external framework
models, not pretrained language models. PoCL CPU is not GPU qualification.
The manual hardware job requires a configured runner and reference stack.
