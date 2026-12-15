# Canonical Parameter

Trainable weights are represented by `Parameter` (`nn/parameter.nim`):

```nim
type Parameter = ref object
  id: ParameterId      ## process-local runtime handle (optional in manifests)
  stableKey: string    ## architecture path — primary checkpoint key
  value: Tensor
  grad: Tensor
  trainable: bool
  version: uint64
```

## Identity (frozen for checkpoint lot)

| Field | Role |
|-------|------|
| `stableKey` | **Primary** key across processes / manifests |
| `ParameterId` | Optional process-local counter — **not** sole persisted identity |

### Path grammar

```
<layerPath>.<slot>
```

- ASCII, no spaces.
- `layerPath`: unique non-empty `Layer.name`, else `layers.<index>` (Sequential).
- `slot`: role name (`W`, `b`, `gamma`, `A`, …), not a bare ordinal alone.
- Builder: `paramStableKey(layerPath, slot)`.
- Model assign: `assignModelStableKeys(model)` (Dense → `.W` / `.b`).

Weight tying: one shared `Parameter` object ⇒ one `stableKey` (canonical owner path).

Target manifest contract (checkpoint migration pending): bundle `nimml-ckpt-v2` uses
`"key": "<stableKey>"` as primary tensor identity; Adam moments under
`m.<stableKey>` / `v.<stableKey>`. `parameterId` / `version` optional.
v1 read remap: `layer{i}.p{j}` → `layers.{i}.W` / `.b` (Dense).

## Contract

- **One gradient buffer**: `Parameter.grad`. Manual `backward` and Autograd both
  accumulate into it. Zero only via `zeroGrad` / `zeroLayerGrads` / optimizer.
- Migrated layers keep `params[i] == parameters[i].value` and
  `grads[i] == parameters[i].grad` for compatibility with `configure` / `fit`.
- Autograd bridge uses contribution scratch then accumulates into durable
  `Parameter.grad` / `Layer.grads`.
- `Model.uniqueParameters` dedupes by runtime `ParameterId`. `parameterRegistry(model)` returns a model-scoped snapshot; no global registry retains weights. Stable keys are unique within that registry.

## Migration

| Layer | Status |
|-------|--------|
| Dense | Done (`stableKey` + grads) |
| Other layers | Legacy `params`/`grads` until later PRs |

High-level `configure` / `fit` API unchanged. Optimizer-wide migration, freeze semantics for `trainable` and stable-key checkpoint serialization remain future work; the current checkpoint format is unchanged.
