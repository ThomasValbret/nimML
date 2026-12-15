# Functional model graph

Compose networks beyond a linear `Sequential` chain: a validated DAG of
named nodes with ports. **G1–G3** cover `input` → `node(layer)` /
`add` / `mul` / `concat` → `output`, mono or **named multi I/O**,
shared layer instances, and construction checks.

## Checkpoints / architecture

`architectureDesc(model)` emits `kind: "graph"` with `graphSchema: 1`,
`inputs`, `outputs` (`from: [nodeId, port]`), unique `layers[]`, and
`nodes[]`. `rebuildFromDesc` rebuilds the DAG (shared layer ids ⇒ shared
weights). Call `assignGraphStableKeys(model)` so each unique layer's
`name` matches its checkpoint layerPath (`<name>` or `nodes.<firstNodeId>`).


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

Residual-style skip:

```nim
let h = g.node(d1, x, name = "trunk")
let y = g.add(h, x, name = "res")   # same shape as x
discard g.output(y)
```

`concat(g, [a, b], axis = 1)` joins along an axis; non-concat dims must match.

Siamese / multi-input (same `Layer` instance ⇒ shared weights):

```nim
let enc = dense(32, 16, "enc")
let g = graph("siam")
let a = g.input("a")
let b = g.input("b")
let za = g.node(enc, a, name = "enc_a")
let zb = g.node(enc, b, name = "enc_b")
discard g.output(g.add(za, zb), "output")
let m = build(g)
var ins = {"a": xa, "b": xb}.toTable
let outs = forward(m, ins)   # Table[string, Tensor]
```

Multi-head: call `output` several times; `forward(m, inputs)` returns every head.

## Sequential compatibility

`sequential(...)` sets `model.graph = nil` and keeps the legacy path.
`configure` / `fit` / `evaluate` behave as before for Sequential models.
A graph model with **one** input and **one** output uses the same
`forward(m, x)` entry point, so a linear graph can train like a Sequential.

## Benchmark

Compare a Dense→ReLU→Dense→ReLU→Dense chain as Sequential vs the same
topology as a graph:

```
nimble benchModelGraph
```

Reports median ms and buffer allocs for `forward`+`backward` and
`trainStep`. On a linear chain the graph path should stay within a few
percent of Sequential.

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

Architecture kind `graph` (`graphSchema: 1`) is emitted by
`architectureDesc`. Use `assignGraphStableKeys` before saving so layer
`name`s match checkpoint layerPaths.
