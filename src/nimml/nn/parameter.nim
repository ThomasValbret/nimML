## Canonical trainable weight: value + accumulated gradient + stable id.
##
## Contract:
## - Manual and Autograd both accumulate into `Parameter.grad`.
## - `Layer.grads[i]` aliases `parameters[i].grad` when the layer is migrated.
## - Zero only via `zeroGrad` / `zeroLayerGrads` / optimizer `zeroAfter`.
## - Optimizers (later) walk a registry of unique Parameters (weight tying).
import std/[tables, hashes]
import ../core/tensor
import ./layers/initialization

type
  ParameterId* = distinct uint64

  Parameter* = ref object
    id*: ParameterId
    value*: Tensor
    grad*: Tensor
    trainable*: bool
    version*: uint64

  ParameterRegistry* = ref object
    ## Deduped parameter store keyed by stable id (insertion order preserved).
    nextId: uint64
    byId*: Table[ParameterId, Parameter]
    order*: seq[Parameter]

proc `==`*(a, b: ParameterId): bool {.borrow.}
proc `$`*(id: ParameterId): string = $uint64(id)
proc hash*(id: ParameterId): Hash =
  hash(uint64(id))

proc newParameterRegistry*(): ParameterRegistry =
  ParameterRegistry(nextId: 1, byId: initTable[ParameterId, Parameter](),
                    order: @[])

var gDefaultRegistry {.threadvar.}: ParameterRegistry

proc defaultParameterRegistry*(): ParameterRegistry =
  if gDefaultRegistry.isNil:
    gDefaultRegistry = newParameterRegistry()
  gDefaultRegistry

proc register*(r: ParameterRegistry, p: Parameter): Parameter =
  ## Insert or return the existing entry for `p.id`. Assigns an id when zero.
  doAssert p != nil and p.value != nil
  if uint64(p.id) == 0:
    p.id = ParameterId(r.nextId)
    inc r.nextId
  if r.byId.hasKey(p.id):
    return r.byId[p.id]
  r.byId[p.id] = p
  r.order.add(p)
  p

proc lookup*(r: ParameterRegistry, id: ParameterId): Parameter =
  if r.byId.hasKey(id): r.byId[id] else: nil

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
