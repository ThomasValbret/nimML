# OpenCL training checkpoints — lot 92

`saveModel` remains an ordinary CPU-compatible inference/weights snapshot.
The new, separate training checkpoint preserves the resident model's weights,
biases, optimizer configuration, committed step and all Adam/AdamW first and
second moments. Loading reconstructs an independent OpenClModel, without
random initialization or importing a CPU optimizer.

## Save and resume

```nim
import nimml
import nimml/gpu

proc checkpointExample(x, y: Tensor; directory: string) =
  # directory must not exist; its parent must exist.
  let ctx = newOpenClContext() # physical GPU required, no CPU fallback
  defer: close(ctx)
  let cpu = sequential(dense(x.shape[1], 8), activationLayer("relu"),
                       dense(8, y.shape[1]))
  let model = toOpenCl(cpu, ctx, optimizer = openClAdamW())
  defer: close(model)
  let dx = toDevice(ctx, x)
  let dy = toDevice(ctx, y)
  defer:
    close(dx)
    close(dy)
  discard trainStep(model, dx, dy, learningRate = 0.001'f32)
  saveTrainingCheckpoint(model, directory)

  let resumed = loadOpenClTrainingCheckpoint(ctx, directory)
  defer: close(resumed)
  doAssert trainingSteps(resumed) == trainingSteps(model)
  discard trainStep(resumed, dx, dy, learningRate = 0.001'f32)
  # Restore an existing model instead (same topology AND optimizer config):
  restoreTrainingCheckpoint(model, directory)
```

The API supports SGD, Adam and AdamW, including step zero (no moments yet).
`loadOpenClTrainingCheckpoint` preserves the stored model/layer names;
`restoreTrainingCheckpoint` preserves the existing object's identity and
names, but rejects a different Dense topology or optimizer configuration.
Use the loading API to deliberately change either configuration.

At low level, `snapshotTraining(OpenClMlp)` returns an independent host
`OpenClTrainingSnapshot`; `newOpenClMlpFromState(ctx, snapshot)` validates and
uploads it into a new owned engine. Mutating a snapshot does not mutate the
model. The snapshot is a synchronous readback of all parameters and moments;
it is not a cheap per-batch operation or a zero-copy transfer.

## File contract

An immutable directory contains exactly:

- `state.json`: schema `nimml-opencl-training/v1`, Dense widths, names,
  optimizer kind/hyperparameters and committed step.
- `tensors.safetensors`: canonical FP32 weight, bias and moment tensors.
- `manifest.json`: schema and SHA-1 integrity checksums for both files.

The existing SafeTensors writer/parser is reused. Before tensor loading,
metadata, expected key set, dtype, ranks, dimensions and payload budget are
checked; the parser also validates offsets and duplicate tensor keys.
Full host-state checks precede any device allocation: finite parameters and
moments, nonnegative second moments, complete paired moment arrays, and
consistency of optimizer kind/step. Step zero forbids saved moments; a
positive Adam/AdamW step requires all of them. SGD always forbids moments.

`maxBytes` (default 256 MiB) bounds the tensor file, not total process RSS.
JSON metadata is separately capped at 1 MiB, SafeTensors header at 4 MiB,
manifest at 4 KiB, and the model at 1,024 Dense stages. These are explicit
format bounds, not a claim that the device has that much available memory.
Links and unexpected directory entries are rejected. Only fixed filenames
are read: metadata cannot redirect reads to arbitrary paths.

Checksums detect accidental corruption, NOT malicious substitution or
origin/authenticity. SHA-1 is used from Nim's bundled standard library
without adding a package dependency. Treat files as trusted local state,
like the existing local SafeTensors subset; do not mutate a directory while
it is being loaded. No adversarial filesystem/TOCTOU guarantee is claimed.

## Publication and restoration transactions

Saving writes a unique sibling staging directory first. Linux
`renameat2(RENAME_NOREPLACE)` publishes it only after all three files close,
and refuses to replace an existing file, directory or symbolic link, including
a concurrently created destination. There is no cross-filesystem copying or
unsafe overwrite fallback. Unsupported filesystem/kernel semantics fail
explicitly. Recoverable errors remove the unpublished staging directory.
The implementation guarantees atomic visibility, NOT power-loss durability
(no fsync protocol) or cleanup after SIGKILL. A killed writer can leave an
unpublished staging directory, never a partial new destination.

Restoration validates the entire checkpoint and uploads a complete candidate
engine while retaining the old engine. Only after every parameter/moment
upload succeeds is the private engine reference swapped. Allocation, shape,
checksum or numerical errors leave existing weights, moments and step intact.
No fallible GPU calls follow the commit; old buffers are then released.
Calls require exclusive access (no concurrent fit/train/close/snapshot).

An initialized Adam state costs about 3P device bytes for P bytes of FP32
parameters. Restoring it into an existing initialized Adam model temporarily
requires about 6P, plus validation scratch and driver overhead. Host state
also contains complete parameter/moment copies. Device/context allocation
budgets remain enforced; do not delete the live model to make a failed
restoration appear successful.

## Exact boundary of resume

This is a MODEL/OPTIMIZER checkpoint at a committed-step boundary, not a
whole experiment or DataLoader checkpoint. It does NOT persist the current
batch, dataset, RNG/shuffle stream, loader cursor, learning-rate schedule,
callbacks, pending gradients or activation graph. The learning rate is a
per-call argument in this API and must be supplied again.

With the same next batches and learning rates on the same implementation,
checkpoint continuation is tested against uninterrupted training, comparing
every weight, moment, scalar loss and step bit-for-bit. Cross-GPU, driver or
compiler bitwise identity is not promised. In particular, calling host-tensor
`fit` again creates a fresh seeded loader; saving the optimizer does not make
that fresh shuffle stream equivalent to continuing an earlier one.

## Qualification

`tests/test_opencl_checkpoints.nim` covers step-zero and 3+4-step trajectories
for SGD/Adam/AdamW, loading and restoring an existing model, detached snapshots,
malformed/incomplete/nonfinite states, dtype rejection, semantic corruption
with recomputed checksums, failed restore followed by a matching next step,
partial upload budget failure, symlinks, existing destinations and staging
cleanup. It runs in release and with bounds/overflow checks alongside all
previous OpenCL suites. `test_opencl_checkpoint_publish.c` tests native
no-replace publication under ASan/UBSan and leak detection.

Qualification receipts distinguish PoCL CPU from actual hardware. A passing
PoCL run is not physical-GPU qualification or a speed claim. The physical-GPU
job remains manually selected on an already configured runner.

Related: [models](GPU_MODELS.md), [optimizers](GPU_OPTIMIZERS.md),
[OpenCL ownership](GPU_OPENCL.md). The separate `saveModel` API remains
weights-only and `loadOpenClModel` still starts a fresh optimizer.
