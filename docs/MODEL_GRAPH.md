# Functional model graph

Compose networks beyond a linear `Sequential` chain: a validated DAG of
named nodes with ports. **G1** covers `input` → `node(layer)` → `output`,
mono-tensor `Model.forward` / `Model.backward`, and construction checks
(cycles, missing ports, duplicate names, reachability).

Merge ops (`add` / `mul` / `concat`), multi-input tables, and checkpoint
descriptors land in follow-up lots.

## Quick start

```nim
import nimml

let d1 = dense(8, 16, "d1")
let d2 = dense(16, 4, "d2")

let g = graph("mlp")
let x = g.input("input")
let h = g.node(d1, x, name = "h")
let y = g.node(d2, h, name = "y")
discard g.output(y)
let m = build(g)

let xb = zeros([2, 8])
let pred = forward(m, xb)
```

`build` validates and seals the builder. The resulting `Model` keeps
`layers` as the **unique** layer objects (shared instances appear once).

## Sequential compatibility

`sequential(...)` sets `model.graph = nil` and keeps the legacy path.
`configure` / `fit` / `evaluate` behave as before for Sequential models.
A graph model with **one** input and **one** output uses the same
`forward(m, x)` entry point, so a linear graph can train like a Sequential.

## Validation errors

Construction raises `ValueError` with a `model graph:` prefix for:

- duplicate node names
- nil layer
- cycles
- missing / invalid ports
- nodes unreachable from inputs or not feeding any output
- zero inputs or outputs

## Execution

- Forward walks a topological order.
- Manual path stores per-node `LayerCtx` in a `GraphRun` (not on the layer),
  then `backward` consumes it.
- Autograd-bound layers use `applyLayer` (LayerCtx captured in the tape).

Reuse the same `Layer` instance in several `node` calls to share weights
(full gradient-check coverage in a later lot; Dense + LayerCtx already safe).

## Checkpoint note

Architecture kind `graph` and `stableKey` assignment are coordinated with
the checkpoint v2 lot; G1 does not yet emit `architectureDesc`.
