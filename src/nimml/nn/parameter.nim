## Canonical trainable weight: value + accumulated gradient + identity.
##
## Contract:
## - Manual and Autograd both accumulate into `Parameter.grad`.
## - `Layer.grads[i]` aliases `parameters[i].grad` when the layer is migrated.
## - Zero only via `zeroGrad` / `zeroLayerGrads` / optimizer `zeroAfter`.
## - Optimizers (later) walk a registry of unique Parameters (weight tying).
##
## Identity (checkpoint-facing, frozen):
## - `stableKey` (string) is the **primary** key across processes / manifests.
## - `ParameterId` is an optional process-local runtime handle (counter); do not
##   persist it as the sole identity.
## - Path grammar: `<layerPath>.<slot>` — ASCII, no spaces.
##   `layerPath` = `layers.<index>` (Sequential) or a unique layer `name`.
##   `slot` = role name (`W`, `b`, `gamma`, `A`, …), never a bare ordinal alone.
## - Weight tying: one Parameter object (one `stableKey` = canonical owner path).
import std/[tables, hashes, strutils]
import ../core/tensor
import ./layers/initialization

type
  ParameterId* = distinct uint64

  Parameter* = ref object
    id*: ParameterId ## process-local; optional in checkpoint manifests
    stableKey*: string ## architecture path; primary checkpoint key
    value*: Tensor
    grad*: Tensor
    trainable*: bool
    version*: uint64

  ParameterRegistry* = ref object
    ## Deduped store: by process id and by stableKey (insertion order preserved).
    nextId: uint64
    byId*: Table[ParameterId, Parameter]
    byKey*: Table[string, Parameter]
    order*: seq[Parameter]

proc `==`*(a, b: ParameterId): bool {.borrow.}
proc `$`*(id: ParameterId): string = $uint64(id)
proc hash*(id: ParameterId): Hash =
  hash(uint64(id))

proc newParameterRegistry*(): ParameterRegistry =
  ParameterRegistry(nextId: 1, byId: initTable[ParameterId, Parameter](),
                    byKey: initTable[string, Parameter](), order: @[])

var gDefaultRegistry {.threadvar.}: ParameterRegistry

proc defaultParameterRegistry*(): ParameterRegistry =
  if gDefaultRegistry.isNil:
    gDefaultRegistry = newParameterRegistry()
  gDefaultRegistry

proc paramStableKey*(layerPath, slot: string): string =
  ## Build a canonical architecture path. Both parts must be non-empty.
  doAssert layerPath.len > 0 and slot.len > 0
  doAssert not layerPath.contains(' ') and not slot.contains(' ')
  layerPath & "." & slot

proc stableKey*(p: Parameter): string {.inline.} =
  if p == nil: "" else: p.stableKey

proc setStableKey*(p: Parameter, key: string) =
  ## Set architecture path. Updates default-registry `byKey` when present.
  doAssert p != nil
  doAssert key.len > 0, "stableKey must be non-empty"
  doAssert not key.contains(' '), "stableKey must not contain spaces"
  let old = p.stableKey
  p.stableKey = key
  if not gDefaultRegistry.isNil:
    if old.len > 0 and gDefaultRegistry.byKey.hasKey(old) and
       gDefaultRegistry.byKey[old] == p:
      gDefaultRegistry.byKey.del(old)
    gDefaultRegistry.byKey[key] = p

proc register*(r: ParameterRegistry, p: Parameter): Parameter =
  ## Insert or return existing entry. Prefers match by `stableKey`, then `id`.
  doAssert p != nil and p.value != nil
  if p.stableKey.len > 0 and r.byKey.hasKey(p.stableKey):
    return r.byKey[p.stableKey]
  if uint64(p.id) == 0:
    p.id = ParameterId(r.nextId)
    inc r.nextId
  if r.byId.hasKey(p.id):
    return r.byId[p.id]
  r.byId[p.id] = p
  if p.stableKey.len > 0:
    r.byKey[p.stableKey] = p
  r.order.add(p)
  p

proc lookup*(r: ParameterRegistry, id: ParameterId): Parameter =
  if r.byId.hasKey(id): r.byId[id] else: nil

proc lookup*(r: ParameterRegistry, key: string): Parameter =
  if key.len > 0 and r.byKey.hasKey(key): r.byKey[key] else: nil

proc reindexStableKey*(r: ParameterRegistry, p: Parameter, key: string) =
  ## Update `p.stableKey` and registry `byKey` (after architecture assign).
  doAssert r != nil and p != nil
  if p.stableKey.len > 0 and r.byKey.hasKey(p.stableKey) and r.byKey[p.stableKey] == p:
    r.byKey.del(p.stableKey)
  setStableKey(p, key)
  r.byKey[key] = p

proc bumpVersion*(p: Parameter) {.inline.} =
  if p != nil: inc p.version

proc zeroGrad*(p: Parameter) =
  ## Clear the canonical grad buffer in place (keeps the allocation).
  if p == nil or p.grad == nil: return
  p.grad.fill(0.0)
  if p.value != nil and p.value.grad == p.grad:
    discard ## alias already cleared
  elif p.value != nil:
    p.value.grad = p.grad

proc newParameter*(value: Tensor; trainable = true;
                   registry: ParameterRegistry = nil): Parameter =
  ## Wrap an existing weight tensor with a fresh zero grad buffer.
  doAssert value != nil
  let r = if registry.isNil: defaultParameterRegistry() else: registry
  result = Parameter(
    id: ParameterId(0),
    value: value,
    grad: zeros(value.shape),
    trainable: trainable,
    version: 0)
  discard register(r, result)

proc makeParameter*(shape: openArray[int]; init = "he"; trainable = true;
                    registry: ParameterRegistry = nil): Parameter =
  ## Allocate + init a weight and register it.
  ## Named `makeParameter` to avoid clashing with `autograd.parameter` (Tensor leaf).
  let value = paramInit(shape, init)
  newParameter(value, trainable, registry)

proc makeParameterZeros*(shape: openArray[int]; trainable = true;
                         registry: ParameterRegistry = nil): Parameter =
  newParameter(zeros(@shape), trainable, registry)

proc syncValueGradAlias*(p: Parameter) =
  ## Point Autograd leaf `value.grad` at the canonical buffer.
  if p == nil or p.value == nil or p.grad == nil: return
  p.value.grad = p.grad

proc collectUniqueParameters*(params: openArray[Parameter]): seq[Parameter] =
  ## Preserve first-seen order; skip nil / duplicates by id.
  var seen = initTable[ParameterId, bool]()
  for p in params:
    if p == nil: continue
    if seen.hasKey(p.id): continue
    seen[p.id] = true
    result.add(p)
