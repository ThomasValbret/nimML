# Composable neural graphs — lot 38

The existing functional DAG remains the execution engine. A fragment is a
compiled graph; `inlineGraph` binds its named inputs to producer ports in a
parent builder, prefixes internal nodes, and returns named output ports.
It copies topology, not weight tensors. Reusing the same fragment shares
layer instances deliberately. A repeated layer must opt in to the reentrant
graph contract (`parallelGraphSafe`); use distinct instances for legacy
single-cache layers. Fragment insertion is staged: invalid bindings, name
collisions and incompatible shape hints leave the builder unchanged.
All nodes still need to reach a declared parent output.

```nim
import std/tables
import nimml
let f = graph("residual")
let x = f.input("features")
let h = f.node(dense(4,4), x)
discard f.output(f.add(x,h), "embedding")
let fragment = compile(f)
let g = graph("siamese")
let a = g.input("a")
let b = g.input("b")
let left = g.inlineGraph(fragment,toTable([("features",a)]),"left")
let right = g.inlineGraph(fragment,toTable([("features",b)]),"right")
discard g.output(left["embedding"],"left")
discard g.output(right["embedding"],"right")
let model = build(g)
let opt = adam()
let objectives = toTable([("left",graphObjective(lossMSE())),
                         ("right",graphObjective(lossMSE(),0.25'f32))])
# inputs and targets are Table[string,Tensor] aligned with named ports.
let report = trainGraphStep(model,inputs,targets,objectives,opt,dmManual)
```

The objective is sum(weight_i * mean_loss_i), not normalized by the sum of
weights. Every declared output must have one finite positive weight and
target. Supported losses: MSE, BCE, BCE logits, CCE, focal; masked-token
loss is rejected by this entrypoint. Classification requires integral
scalar class labels. Multi-batch accumulation uses existing trainStep
controls. Manual mode stages each output gradient and backpropagates once;
Autograd sums traced scalar losses and calls backward once. Both use the
unique-owner optimizer path from lot 37. The caller still owns batching,
scheduling and metrics for named I/O; no new multi-input DataLoader.

Graph shape hints (exact dimensions, no dynamic wildcard) are propagated
to bound producers and persist in graph descriptors. Invalid gradient
names/shapes fail before accumulation; a failed forward clears stale
manual caches and a started backward consumes its run even on failure.

Graph descriptors preserve declared physical layer order and shared
instances; additionally encode explicit Dense weight ownership and freeze
masks, and support Conv1D/Conv2D, Flatten and SeqLinear reconstruction.
Other previously supported layers remain unchanged. Graph-specific
tie reconstruction does not imply arbitrary Sequential or composite
architecture reconstruction. Legacy v2 weight/moment names stay unchanged.
Standalone TiedLmHead is not serialized as an ordinary SeqLinear.
Custom/non-describable layers still require an explicitly rebuilt model.

## Qualification

`bash tools/run_graph_composition.sh release` (or bounds/sanitize).
Direct tests cover shared residual fragments, analytic weighted gradients,
two microbatches, manual vs Autograd, failed insertion and stale-run
rejection, a CNN + sequence projection + MLP hybrid, and exact prediction
after checkpoint reconstruction, including distinct tied Dense objects.
Omnitest publishes explicit numeric observations at depth 2 and provenance
at depth 3. No external-library equivalence or performance gain claimed.
