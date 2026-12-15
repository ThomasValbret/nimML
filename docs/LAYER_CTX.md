# Layer execution context

## Problem

Layers used to store per-forward caches on the layer object (`cacheX`, dropout
masks, recurrent BPTT buffers, …). The Autograd bridge (`applyLayer`) captured
the layer in the backward closure. Applying the same layer twice (shared
weights) before running backward overwrote those caches; the first backward
saw the wrong inputs.

## Design

| Role | Object | Lifetime |
|------|--------|----------|
| Parameters + accumulated grads | `Layer` / `Parameter` | Shared, durable (`Parameter.grad`) |
| Inputs / activations / masks | `LayerCtx` (per layer subtype) | One per forward |
| Scratch / arena reuse | Layer fields (optional) | Sync path only; never captured by deferred backward |

Migrated layers (Dense) expose `Layer.parameters`; `Layer.grads[i]` aliases
`Parameter.grad`. Autograd and manual paths both accumulate there.

API:

```nim
method forwardCtx*(l: Layer, x: Tensor): tuple[y: Tensor, ctx: LayerCtx]
method backwardCtx*(l: Layer, ctx: LayerCtx, gy: Tensor): Tensor
```

- `applyLayer` calls `forwardCtx` and captures **`ctx`** in the Autograd node.
- High-level `forward` / `backward` still work: they stash / take a single
  ephemeral `Layer.runCtx` (sequential, non-reentrant contract).
- Unmigrated layers keep a legacy shim: `forwardCtx` delegates to `forward`
  (state still on the layer) until each type is moved.

Migration status:
- Done: Dense, DenseFused, Activation, Dropout, Flatten, Pooling, BatchNorm,
  LayerNorm, Embedding, Conv1D/Conv2D, SeqLinear, TiedLmHead, LoRA, QLoRA,
  Recurrent (RNN/GRU/LSTM BPTT in `RecurrentCtx`; GEMM scratch + sync
  `poolCtx` stay on the layer).
- Pending: sequence/transformer blocks, fusions.
