# NimML

Native CPU-first machine learning in Nim (2.4+). Standalone extraction from nimblue; no mandatory external runtime or Python dependency. MIT license.

## Quick start

```sh
nimble test
# Only on an x86 CPU supporting AVX2 and FMA:
nimble testSimd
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

Float32 tensors, strided views, GEMM and linear algebra, dynamic autograd, conventional neural layers, optimizers, data loaders, metrics and classical ML. Transformer sequence layers, MHA/GQA/MQA, RoPE/ALiBi, GPT-like, encoder classifier and encoder-decoder, KV caching, BPE/WordPiece, reference INT4/INT8 projections, local F32 SafeTensors subset.

The imported code is not a guarantee of production readiness. See [provenance](docs/PROVENANCE.md), [roadmap](docs/ROADMAP.md) and the Actions tab. BatchNorm1D, full model quantization, general checkpoint interoperability and full autograd integration remain open. No benchmark or portability claim without measured results.
