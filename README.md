# NimML

Native CPU-first machine learning in Nim (2.4+). Standalone extraction from nimblue; no mandatory external runtime or Python dependency. MIT license.

**Naming:** the repository / Nimble package is **`nimml`** (`import nimml`). “nimLM” in project notes refers to the language-model oriented scope of the same library, not a separate package.

## Quick start

```sh
nimble test
# Only on an x86 CPU supporting AVX2 and FMA:
# Compiles the whole test binary with -mavx2/-mfma for CI qualification
# until per-kernel ISA dispatch lands (see roadmap).
nimble testSimd
nimble demos
nimble install
```

```nim
import nimml
let a = ones([2, 3])
let b = ones([3, 4])
let c = zeros([2, 4])
matmul(c, a, b)
```

## Scope

Float32 tensors, strided views, GEMM and linear algebra, dynamic autograd, conventional neural layers (including BatchNorm1D and classic Embedding), optimizers, data loaders, metrics and classical ML. Transformer sequence layers, MHA/GQA/MQA, RoPE/ALiBi, GPT-like, encoder classifier and encoder-decoder, KV caching, BPE/WordPiece, reference INT4/INT8 projections, local F32 SafeTensors subset.

The imported code is not a guarantee of production readiness. See [provenance](docs/PROVENANCE.md), [roadmap](docs/ROADMAP.md) and the Actions tab. Full model quantization, general checkpoint interoperability and full autograd integration remain open. No benchmark or portability claim without measured results.
