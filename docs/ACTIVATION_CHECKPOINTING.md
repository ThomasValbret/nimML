# Sequential activation checkpointing (lot 40)

Opt-in training policy for a sequential model consisting of the audited built-in
Dense (FP32, FP16, BF16), Activation (relu, sigmoid, tanh, gelu, gelu_tanh) and
Flatten layers. The policy works with manual differentiation and the existing
Autograd layer bridge, including canonical shared/frozen parameters.

```nim
let m = sequential(dense(128, 128), activationLayer("gelu"),
                   dense(128, 128), activationLayer("relu"),
                   dense(128, 10))
m.enableActivationCheckpointing(segmentLayers = 2)
let plan = m.activationMemoryPlan([32, 128])
echo plan.boundaryBytes, " retained boundary payload bytes"
echo plan.modeledPeakBytes, " modeled activation bytes"
# Normal configure / trainStep / fit, or forward + backward.
# Opt out: m.disableActivationCheckpointing()
```

With segmentLayers = 0 (default), the planner evaluates uniform spans and
chooses the smallest modeled peak, breaking ties in favor of fewer retained
bytes. A positive maxBoundaryBytes limits the saved FP32 segment-input payload;
an impossible policy raises before forward. The plan is recomputed for the
actual input shape, including smaller final batches. Input dimensions must be
positive. All activation sizes use checked arithmetic.

Forward takes compact copies of the segment inputs and discards transient layer
contexts. Backward replays one segment at a time in reverse order, accumulates
gradients through the existing layer contracts and releases the snapshots.
A manual model has a single pending forward; a traced tensor owns its own
single-use run. The same execution context, configuration, layer identity,
parameter references, IDs, trainability, versions and weight fingerprint must
match before replay. Do not mutate layers/weights during a run. The hash is a
non-cryptographic mutation guard, not a proof of equality against adversarial
mutation. Concurrent modification and overriding built-in layer methods are
outside the replay contract. A runtime exception during replay can leave partial
gradients: clear them before retrying.

## Memory and qualification

The planner estimates logical FP32 activation payload only: saved boundary
copies plus largest segment input and outputs. It is not a bound on total
memory, model parameters, gradient buffers, mixed-precision conversion buffers,
allocator overhead, or GEMM workspaces. Recompute adds work; shorter segments
retain more boundaries, longer ones may require more transient activation memory.

For an ExecutionContext with a positive memoryLimit, memoryUsed is the current
accounted allocation reservation and memoryPeakUsed is the lifetime reservation
high-water mark (not RSS); a fresh context makes comparisons meaningful.
A failed allocation after reservation can still contribute to the peak.
retainedCheckpointBytes reports only the manual pending boundary payload.

Run tools/run_activation_checkpoint.sh with release, bounds or sanitize.
The targeted tests compare manual/Autograd outputs, gradients, tied mixed
weights, frozen gradients, optimizer accumulation, different shapes, deferred
runs, mutation rejection and actual allocator retained/peak counters. Depth 2
exports observations CSV, depth 3 adds provenance. The test verifies a retained
allocation reduction for a particular deep chain; peak reduction is measured,
not universally claimed.

Runtime-only policy, not serialized. Eval/noGrad use the existing ordinary path;
do not call manual backward on such a forward with checkpoint mode enabled.
Mixed training/eval mode is rejected. Stateful/stochastic layers such as
BatchNorm and Dropout, arbitrary custom layers, general graph schedules,
convolutional/recurrent blocks and Transformer replay are outside this first
implementation. Transformer-specific gradientCheckpoint remains unchanged.
