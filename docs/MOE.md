# Mixture of Experts (MoE)

CPU-first MoE-FFN for NimML: a composable `Layer` that routes tokens to a
sparse set of FFN experts. Lives under `nn/architectures/moe/` (not
`experimental/`).

## Quick start

```nim
import nimml
import nimml/nn/moe

var cfg = moeConfig(d = 64, hidden = 128, nExperts = 4, topK = 2)
cfg.auxCoef = 0.01
cfg.capacityFactor = 1.25   # <= 0 ⇒ no token dropping
let moe = moeFfn(cfg)

let x = zeros([2, 8, 64])   # [B, T, D] or [N, D]
let y = forward(moe, x)
discard backward(moe, ones(y.shape))
```

For aux logging, prefer the LayerCtx path:

```nim
let pair = forwardCtx(moe, x)
echo lastAuxLoss(MoeCtx(pair.ctx))   # aux + z-loss scalars
discard backwardCtx(moe, pair.ctx, ones(pair.y.shape))
```

`auxCoef` / `zLossCoef` also accumulate router gradients inside `backwardCtx`.
V1 does **not** patch `fit` to add aux into the task loss automatically.

## Config

| Field | Role |
|-------|------|
| `d`, `hidden`, `ffn` | Same semantics as dense `FeedForwardLayer` |
| `nExperts`, `topK` | Sparse routing |
| `normalizeTopK` | Renormalize gate weights over the k (default true) |
| `routerNoise` | Gaussian σ on logits in **train** only (`ExecutionContext` RNG stream) |
| `capacityFactor` | Per-expert cap `ceil(cf · N · k / E)`; `<= 0` = unlimited |
| `auxCoef` | Switch-style load-balancing loss `α · E · Σ fᵢ Pᵢ` |
| `zLossCoef` | Optional z-loss on `logsumexp(logits)` |
| `sharedExpert` | Extra always-on FFN added to the routed combination |

## Dispatch

Tokens are grouped per expert (histogram → exclusive scan → permute), each
expert runs as a batched FFN/GEMM on its rows, then outputs are scattered and
weighted-combined. No naive per-token × per-expert GEMM loops.

Dropped slots (capacity) contribute zero to the combine.

## LayerCtx / Autograd

`MoeFfnLayer` is LayerCtx-first (`forwardCtx` / `backwardCtx`). Manual
`forward`/`backward` stash a single ephemeral `runCtx`. Autograd uses
`bindAutograd` + `applyLayer` like other layers.

Child FFN experts still use on-layer train caches; MoE rebuilds those caches
from the captured `MoeCtx` during backward so two deferred forwards stay
correct.

## Sequential and graph

`moeFfn(...)` is an ordinary `Layer`: usable in `sequential(...)` or
`g.node(moe, h)` on the functional model graph.

## Transformer block

`TransformerBlockLayer.ff` keeps its public dense `FeedForwardLayer` type (nil on MoE); `activeFfn` exposes the active polymorphic layer. Opt into MoE without changing dense checkpoints:

```nim
var cfg = transformerConfig(64, 4, 128)
enableMoe(cfg, nExperts = 4, topK = 2)
let block = transformerBlock(cfg)
```

Helpers: `denseFfn(block)`, `asMoeFfn(block)`, `requireDenseFfn(block)`
(HF map / quant / compact stay dense-only and raise on MoE).

## Tests

- `tests/test_moe_router.nim` — config, top-k, RNG noise
- `tests/test_moe.nim` — grads, top-k=1 parity vs dense FFN, Autograd
- `tests/test_moe_balance.nim` — capacity dropping, load fractions, aux

Dense code can still access `block.ff.up` etc. MoE uses the separate `asMoeFfn` view and `activeFfn` for polymorphic execution. Quantization/compact and architecture serialization reject MoE explicitly; no state is mutated by quantization before that rejection.
