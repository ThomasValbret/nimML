# Resumable OpenCL minibatch sessions — lot 93

`OpenClTrainingSession` extends the optional Dense/ReLU/linear FP32 engine
with an owned training loop state. It reuses the existing DataLoader batch
construction, PCG shuffle and resident SGD/Adam/AdamW step. No kernel,
optimizer equation, CPU Model API or default CPU import is changed.

## Start, pause and continue

```nim
import nimml
import nimml/gpu

proc example(x,y: Tensor) =
  let ctx = newOpenClContext() # actual GPU required, no fallback
  defer: close(ctx)
  let source = sequential(dense(x.shape[1],16),activationLayer("relu"),
                           dense(16,y.shape[1]))
  let gpu = toOpenCl(source,ctx,optimizer=openClAdamW())
  let session = newOpenClTrainingSession(gpu,x,y,batchSize=32,
    learningRate=0.001'f32,shuffle=true,seed=42'u64)
  close(gpu) # session owns an INDEPENDENT model, including optimizer history
  defer: close(session)
  for i in 0..<5:
    let progress = trainNextBatch(session)
    echo progress.epoch, " / ", progress.batch, " loss=", progress.loss
  # Parent directory must exist and this destination must be new.
  saveTrainingSessionCheckpoint(session,"session-step-5")
```

A later process supplies the same dataset and resumes without reconstructing
the permutation or choosing another seed/rate:

```nim
let resumed = loadOpenClTrainingSession(ctx,"session-step-5",x,y)
let next = trainNextBatch(resumed)
close(resumed)
```

`restoreTrainingSessionCheckpoint(session,path)` instead replaces a live
session atomically, retaining its identity/context. It requires the same
data, architecture and optimizer configuration. `setLearningRate(session,lr)`
changes only the current positive finite rate; its exact FP32 value is saved.
There is no implicit scheduler. `predict`, `evaluate`, `parametersToCpu`,
`optimizerStateToCpu`, `trainingSteps` and `toCpuModel` accept sessions;
snapshots never expose mutable device parameter handles. Export an ordinary
inference snapshot with `saveModel(toCpuModel(session),path)`.

The existing tensor `fit(model,...)` remains a stateless convenience call,
not a resume API. Sessions do not change its shuffle or History semantics.

## Owned state and batch semantics

A new session copies the source model INCLUDING its existing optimizer moments
and committed step. It also makes private contiguous copies of the detached
host input and target tensors. Training/closing the source model or editing
caller tensors cannot alter the session. The context is shared: closing it
invalidates both models. Concurrent session train/save/restore/close is outside
the synchronous exclusive-access contract.

Only rank-2 finite host datasets are supported. Data stays in host memory;
one mini-batch is uploaded per step. Weights, gradients and optimizer moments
remain on the device. Sessions use the existing synchronous `makeBatch` and
`prepareEpoch` paths, without prefetch workers, arbitrary dataset callbacks,
data augmentation, `dropLast` or data streaming. The last incomplete batch
is always included. `batchSize` is capped at the dataset size at construction.

`trainNextBatch` returns the pre-update batch MSE and an `OpenClBatchResult`:
1-based epoch, 0-based batch index, number of samples, epoch-finished flag,
and sample-weighted mean of the committed losses in the current epoch.
The latter is NOT evaluation of one fixed final model. Current partial-epoch
loss sum and sample count are checkpointed; the full history and wall times
are not. At an epoch boundary, the saved cursor equals the batch count;
the next permutation/RNG is prepared only for the next attempted step.

Recoverable allocation/upload/kernel/numerical errors retain parameters,
moments, step, cursor, permutation, RNG and partial-epoch accounting. Even
when the failure is at the start of a new epoch, retry does not skip data or
consume another shuffle. A completed step is not undone by a later failed
step. Fatal host OOM/process termination/device loss are not transactional.

## Checkpoint format and identity

A separate `nimml-opencl-session/v1` folder contains:

- `model/`: the unchanged lot-92 model/optimizer checkpoint.
- `session.json`: shapes, versioned dataset fingerprint, batch/shuffle settings,
  permutation, PCG state, epoch/cursor, initial optimizer step, current rate,
  sample count and weighted loss sum.
- `manifest.json`: SHA-256 integrity hashes covering session metadata and all
  three nested model files. Checksums are NOT signatures/authentication.

Dataset bytes are deliberately not stored. Load requires byte-identical
logical FP32 values in the original row order, including targets. A versioned
SHA-256 block digest covers tensor shapes and canonical little-endian values;
equivalent strided views are accepted, a one-bit data change is not. Keep the
source dataset available independently. Files are trusted local immutable
inputs, not an adversarial archive format. Component links, unexpected files,
invalid permutations/counters/RNG, inconsistent model steps, nonfinite state
and budget violations are rejected before exposing a candidate model.

The outer directory uses the existing Linux atomic no-replace publication:
model and session become visible together; an existing destination is never
overwritten. Temporary output is removed on recoverable failure. This does
not add fsync/power-loss durability, locking against concurrent file edits,
remote storage or automatic checkpoint retention.

Default limits: 256 MiB combined host dataset FP32 payload, 256 MiB model
SafeTensors file, 1,000,000 rows, 16 MiB session metadata. `maxDataBytes` and
`maxBytes` are separate knobs, not a process-RSS cap. Copies, permutations,
JSON/parser data, batch buffers and driver overhead require extra host memory.
Restoring retains old and candidate device state until commit (about 6P for
initialized Adam, excluding inputs/scratch, where P is parameter bytes), and
also makes a new private dataset copy. No transfer or performance improvement
is claimed by this correctness-focused lot.

## Executable qualification

`tests/test_opencl_sessions.nim` compares SGD, Adam and AdamW, with and without
shuffle, across eleven mini-batches of a two-layer model, starting from a
nonzero optimizer step. Five save points exercise initial/mid-epoch/boundary
states and a rate change. Every loss, parameter, moment and session state is
compared after each step; the reference uses the ordinary existing DataLoader.
The test includes incomplete batches, owned-copy isolation, 17 semantically
corrupted metadata variants with recomputed hashes, model/cursor mismatch,
wrong dataset/optimizer, partial uploads, no-overwrite and cleanup checks.

`examples/gpu_session.nim` provides an additional actual two-process check:

```sh
nim c --path:src --threads:on --mm:atomicArc -d:release --passL:-lm -o:build/gpu_session examples/gpu_session.nim
build/gpu_session save build/session-restart --cpu-test
build/gpu_session resume build/session-restart --cpu-test
```

The first process saves at step 5 and produces a continuous step-12 reference;
the second creates a new context, resumes and verifies identical saved model
and session data. Omit `--cpu-test` to require an actual GPU. The destination
must be new. CI runs both release and bounds/overflow-check suites plus this
example and retains every prior OpenCL suite. Reports explicitly distinguish
PoCL CPU from actual hardware. Bitwise continuation on one implementation
is not a cross-vendor, cross-driver, cross-compiler or future-version promise.
Schedulers, callbacks, validation history, general GPU autograd, CNN/attention
and distributed training remain separate work. See [model checkpoints](GPU_CHECKPOINTS.md)
and [resident optimizers](GPU_OPTIMIZERS.md).
