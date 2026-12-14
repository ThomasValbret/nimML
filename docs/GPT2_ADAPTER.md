# GPT-2 adapter (qualified subset)

Status: weight import (PR1). Tokenizer / logits / greedy parity land in follow-up PRs.

## Supported architecture

Target: Hugging Face **`GPT2LMHeadModel`** with `model_type: "gpt2"`.

| HF field | nimML |
|----------|--------|
| `n_embd` | `TransformerConfig.d` |
| `n_head` | `heads` (= `kvHeads`, no GQA) |
| `n_layer` | backbone depth |
| `n_positions` / `n_ctx` | learned absolute positions (`pkLearned`), `maxLen` |
| `vocab_size` | embedding / tied head vocab |
| `activation_function` | **`gelu_new` only** (tanh approx = `ffGelu` / `saGelu`) |
| `layer_norm_epsilon` | `cfg.eps` (default `1e-5`) |
| structure | causal attention, **post-norm** (`preNorm = false`), MLP `4·d` |
| embeddings | **`tie_word_embeddings = true`** by default (`wte` shared with LM head; head bias zero if absent) |

Reference small checkpoint for offline qualification: `sshleifer/tiny-gpt2` (`n_embd=2`, `n_layer=2`, `vocab_size=50257`). Runtime loads **SafeTensors** only; convert `pytorch_model.bin` with `tools/hf_bin_to_safetensors.py`.

## Name mapping

HF keys → nimML named state (`languageModelNamedWeightViews`):

| Hugging Face | nimML |
|--------------|--------|
| `transformer.wte.weight` | `model.embed.weight` |
| `transformer.wpe.weight` | `model.pos.weight` |
| `transformer.ln_f.{weight,bias}` | `model.norm.{weight,bias}` |
| `transformer.h.{i}.ln_1.*` | `model.blocks.{i}.norm1.*` |
| `transformer.h.{i}.ln_2.*` | `model.blocks.{i}.norm2.*` |
| `transformer.h.{i}.attn.c_attn.{weight,bias}` | split columns → `attn.{q,k,v}.{weight,bias}` |
| `transformer.h.{i}.attn.c_proj.*` | `attn.o.*` |
| `transformer.h.{i}.mlp.c_fc.*` | `ff.up.*` |
| `transformer.h.{i}.mlp.c_proj.*` | `ff.down.*` |
| `lm_head.weight` | optional when tied (must equal `wte` if present) |
| `lm_head.bias` | `model.lm_head.bias` (zeros if missing) |

Weight layout: HF GPT-2 `Conv1D` is `[in, out]`, matching `SeqLinear` (`y = x @ W + b`). **No transpose** on import.

`c_attn.weight` shape `[d, 3d]` is split as Q=`[:,0:d)`, K=`[:,d:2d)`, V=`[:,2d:3d)` (same for bias).

## SafeTensors API (shared)

```nim
loadF32(path)           # single file
loadF32Index(indexJson) # HF weight_map shards
loadF32Path(path)       # file | *.index.json | directory
```

F32 / F16 / BF16 → F32. No mmap, no pickle. Reused for future Llama shard loads.

## API surface

```nim
let c = loadGpt2ConfigJson("config.json")
let m = buildGpt2LanguageModel(c)
loadGpt2FromPath(m, "model.safetensors")   # or dir / index
# or: let m = loadGpt2LanguageModel("config.json", "model.safetensors")
```

## Explicit non-goals / restrictions

- Not a claim of general GPT-2 / Hugging Face compatibility.
- Unsupported: `activation_function=gelu` (erf), non-`GPT2LMHeadModel`, GQA, cross-attention, scale/reorder attention flags, training from HF optim state.
- `pytorch_model.bin` is **not** read by the Nim runtime (convert first).
- Dropout rates in HF config are ignored at eval (`training = false`).
- Large weight files must not be committed; CI uses a synthetic tiny GPT-2-layout SafeTensors fixture. Optional local HF dirs via env in later PRs.

## Provenance

Engine: existing `LanguageModelLayer` / `TransformerBlockLayer`. Adapter: `src/nimml/io/gpt2.nim`. Tests: `tests/test_gpt2_import.nim`.
