# GPT-2 adapter (qualified subset)

Status: SafeTensors weight import and tokenizer fixtures. Lot 87 adds external
Transformers forward and cached-logit qualification (see
[external interoperability](INTEROP_REFERENCE.md)); actual results depend on CI.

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
| structure | causal attention, **pre-norm** (`preNorm = true`), final LayerNorm, MLP `4·d` |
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

Weight layout: HF GPT-2 `Conv1D` is `[in, out]`, matching `SeqLinear`
(`y = x @ W + b`). No transpose for the attention/MLP projections.
An untied `lm_head.weight` is instead a PyTorch Linear `[vocab,d]`
and is transposed during import. Tied weights are compared directly.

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

let tok = loadGpt2TokenizerDir("path/with/vocab.json+merges.txt")
let ids = encode(tok, "Hello world")   # add_special_tokens=False
let text = decode(tok, ids)
```

## Tokenizer (PR2)

Qualified against Hugging Face `GPT2Tokenizer` / `sshleifer/tiny-gpt2` files:

| Piece | Behaviour |
|-------|-----------|
| Pre-tok | GPT-2 regex (`'s|…| ?\p{L}+| ?\p{N}+|…`) via stdlib + `\p{N}` range table |
| Bytes | OpenAI `bytes_to_unicode` |
| BPE | `merges.txt` ranks, left-to-right pair merge |
| Vocab | `vocab.json` (50257 incl. `<|endoftext|>` = 50256) |

Fixtures: `tests/fixtures/gpt2/` (`encode_fixtures.json`, `pretok_fixtures.json`, `vocab.json`, `merges.txt`). Regenerated with `transformers` (see design notes).

**Restrictions:** not a general HF tokenizer port (no `add_prefix_space` variants beyond GPT-2 defaults, no slow/fast parity claims beyond tested fixtures). `\p{L}` uses Nim `isAlpha` (Unicode Alphabetic); fixtures cover accented Latin / CJK / emoji paths used in tests.

## Explicit non-goals / restrictions

- Not a claim of general GPT-2 / Hugging Face compatibility.
- Unsupported: `activation_function=gelu` (erf), non-`GPT2LMHeadModel`, GQA, cross-attention, scale/reorder attention flags, training from HF optim state.
- `pytorch_model.bin` is **not** read by the Nim runtime (convert first).
- Dropout rates in HF config are ignored at eval (`training = false`).
- Large weight files must not be committed. Existing unit fixtures are synthetic;
  the external workflow creates GPT-2 files with Transformers itself.
  A user-supplied local SafeTensors checkpoint can also be qualified offline.
- Lot 87 fixes the HF factory's previous post-norm construction; existing
  native checkpoint architecture descriptors are not rewritten. Unsupported
  nonstandard attention flags and nonstandard `n_inner` are rejected.

## Provenance

Engine: existing `LanguageModelLayer` / `TransformerBlockLayer`. Adapters: `src/nimml/io/gpt2.nim`, `src/nimml/nlp/gpt2_tokenizer.nim`. Tests: `tests/test_gpt2_import.nim`, `tests/test_gpt2_tokenizer.nim`.
