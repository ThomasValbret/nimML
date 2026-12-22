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

High-level `configure` / `fit` API unchanged. The high-level optimizer now uses the owner view described below. Full canonical layer migration and stable-key checkpoint serialization remain future work.

## Lot 37: model optimizer ownership

`trainingSlots(model)` validates physical weight/gradient pairs and canonical
Parameter aliases. `stepModelParameters(model,opt)` is the high-level step:
one owner is updated, scaled and clipped once; tied slots and frozen weights
are masked without compacting the flat indices. A frozen canonical parameter
has no optimizer update (including weight decay), retains its existing moments,
and does not increment its version. Its gradient is cleared. Adam keeps the
historical global step counter, not per-parameter bias correction. If all
weights are frozen, no optimizer step or model revision hook runs.

```nim
let a = dense(4,4)
let b = dense(4,4)
tieDenseWeight(b,a) # before configure / forward
let m = sequential(a,b)
setParameterTrainable(a.pW,false)
configure(m,adamw(),lossMSE(),prepareOptimizations=true)
# Later, between steps:
setParameterTrainable(a.pW,true)
```

Preparation reuses existing gradient buffers instead of replacing them;
the public scratch list mirrors physical slots and shares tied buffers.
High-level training reads the live owner slots, not a stale scratch list.
A runtime optimizer binding rejects reordered/replaced weights or a changed
alias topology until resetState. Explicit shared storage with different
gradient buffers or conflicting Parameter identities is rejected. Legacy
tensor-list optimizer APIs retain their original positional semantics.

Checkpoint v2 adds optional portable owner-index and trainable-mask metadata;
the historical weights and moments file keys remain unchanged. Load into
a model built with the same explicit ties and freeze mask before resuming.
Automatic reconstruction of arbitrary Dense tying is not implemented; such
a mismatch fails before applying weights. Old checkpoints without metadata
remain readable; conflicting duplicate values on a tied destination reject.
ParameterId and version are runtime-only; exact numerical continuation covers
weights and moments, not equality of process-local IDs/version counters.
Stable-key-indexed optimizer moments and canonical migration of composite
architectures remain follow-up work. Only Dense currently has the full
canonical freeze/tie interface; legacy slots are supported by the owner view,
not automatically converted into Parameter objects.

Qualification: `bash tools/run_parameter_ownership.sh release` (or
`bounds` / `sanitize`). The direct test compares analytically calculated
tied SGD updates, frozen weights/moments and exact resumed bit patterns.
Depth 2 deposits explicit numerical observations and the runner's actual exit
status; depth 3 adds public revision/compiler/CPU provenance. Ordinary CI
runs the same direct regression file without requiring Omnitest.
