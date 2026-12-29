# Llama-like adapter (qualified subset)

Status: weight import + RoPE NeoX layout. Lot 87 adds external
Transformers forward and cached-logit qualification (see
[external interoperability](INTEROP_REFERENCE.md)); actual results depend on CI.

## Supported architecture

Target: Hugging Face **`LlamaForCausalLM`** with `model_type: "llama"`.

| HF field | nimML |
|----------|--------|
| `hidden_size` | `TransformerConfig.d` |
| `num_attention_heads` | `heads` |
| `num_key_value_heads` | `kvHeads` (GQA when &lt; heads) |
| `num_hidden_layers` | backbone depth |
| `intermediate_size` | SwiGLU hidden (`ffSwiGlu`) |
| `max_position_embeddings` | `maxLen` with **`pkNone`** (RoPE only) |
| `vocab_size` | embedding / optional untied head |
| `rms_norm_eps` | `cfg.eps`, **`snRms`** |
| `rope_theta` | `ropeConfig(..., layout = rlRotateHalf)` |
| `hidden_act` | **`silu` only** |
| `tie_word_embeddings` | `tieEmbeddings` (default false on many HF Llamas) |
| structure | causal, **`preNorm = true`**, no HF Linear/attention biases |

Reference small Hub checkpoint for offline qualification:
`hf-internal-testing/tiny-random-LlamaForCausalLM` (`hidden_size=16`, 2 layers, vocab 32000, untied). Runtime loads **SafeTensors** only (single file or HF `*.index.json` shards via `loadF32Path`).

## Name mapping

HF keys → nimML named state (`languageModelNamedWeightViews`). **Linear weights are transposed** (`[out,in]` → `[in,out]`). Embeddings are not.

| Hugging Face | nimML |
|--------------|--------|
| `model.embed_tokens.weight` | `model.embed.weight` |
| `model.layers.{i}.input_layernorm.weight` | `norm1.weight` |
| `model.layers.{i}.post_attention_layernorm.weight` | `norm2.weight` |
| `model.layers.{i}.self_attn.{q,k,v,o}_proj.weight` | `attn.{q,k,v,o}.weight` (+ transpose) |
| `model.layers.{i}.mlp.{gate,up,down}_proj.weight` | `ff.{gate,up,down}.weight` (+ transpose) |
| `model.norm.weight` | `model.norm.weight` |
| `lm_head.weight` | required when untied (+ transpose); optional when tied |

Missing `.bias` tensors expected by SeqLinear / tied head are filled with **zeros** (Llama checkpoints typically omit them).

## RoPE layout

Llama HF uses **rotate_half** (NeoX). nimML exposes `RopeLayout.rlRotateHalf` for this adapter. The historical adjacent-pair layout remains `rlAdjacent` (default).

## SafeTensors API (shared with GPT-2)

```nim
loadF32(path)           # single file
loadF32Index(indexJson) # HF weight_map shards
loadF32Path(path)       # file | *.index.json | directory
```

F32 / F16 / BF16 → F32. No mmap, no pickle.

## API surface

```nim
let c = loadLlamaConfigJson("config.json")
let m = buildLlamaLanguageModel(c)
loadLlamaFromPath(m, "model.safetensors")   # or dir / index
# or: let m = loadLlamaLanguageModel("config.json", "model.safetensors")
```

## Tokenizer (out of scope)

Llama SentencePiece / BPE (`tokenizer.model`, `tokenizer.json`) is **not** wired by this adapter. Logits and generation tests use raw token ids. Existing `nimml/nlp/sentencepiece` is a separate trainable path, not an HF loader.

## Explicit non-goals / restrictions

- Not a claim of general Llama / Llama-2/3 / Mistral / Qwen compatibility.
- Unsupported: `rope_scaling` (any non-null value → clear error), `hidden_act ≠ silu`, `attention_bias=true`, fused QKV, training from HF optim state.
- Large weight files must not be committed. Existing unit fixtures are synthetic;
  the external workflow creates Llama files with Transformers itself and
  supports an optional user-supplied local SafeTensors checkpoint.

## Provenance

Engine: existing `LanguageModelLayer` / `TransformerBlockLayer` + `rlRotateHalf`. Adapter: `src/nimml/io/llama.nim`. Tests: `tests/test_llama_import.nim`.
