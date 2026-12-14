# Canonical Parameter

Trainable weights are represented by `Parameter` (`nn/parameter.nim`):

```nim
type Parameter = ref object
  id: ParameterId
  value: Tensor
  grad: Tensor
  trainable: bool
  version: uint64
```

## Contract

- **One gradient buffer**: `Parameter.grad`. Manual `backward` and Autograd both
  accumulate into it. Zero only via `zeroGrad` / `zeroLayerGrads` / optimizer.
- Migrated layers keep `params[i] == parameters[i].value` and
  `grads[i] == parameters[i].grad` for compatibility with `configure` / `fit`.
- Autograd bridge: when `Layer.parameters.len > 0`, do not reset grads per
  contribution and do not `addGrad` into a second leaf buffer.
- `Model.uniqueParameters` dedupes by `ParameterId` (weight tying / optimizers).

## Migration

| Layer | Status |
|-------|--------|
| Dense | Done |
| Other layers | Legacy `params`/`grads` until later PRs |

High-level `configure` / `fit` API unchanged.
