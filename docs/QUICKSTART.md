# Getting started with NimML — lot 81

NimML requires Nim 2.4+ and a native C toolchain. Install a checked-out
revision from the repository root:

```sh
nimble install -y
```

From an independent directory, save the [complete quickstart](../examples/quickstart.nim)
as `main.nim` and compile:

```sh
nim c -r --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm main.nim
```

No `--path:src` is needed for a normal Nimble installation. The compiler
flags make the library's existing threading, memory-management and release
configuration explicit in the consumer project.

## Train directly from tensors

With nonempty `x` and `y` tensors sharing the leading sample dimension:

```nim
import nimml
let model = sequential(dense(1, 1))
configure(model, sgd(lr = 0.1'f32), lossMSE(), [Metric(metricRMSE())])
discard fit(model, x, y, epochs = 60, batchSize = 2, verbose = false)
let result = evaluate(model, testX, testY)
let predictions = predict(model, testX)
```

The example linked above defines all four tensors, trains the model, evaluates
held-out samples, saves it and reconstructs it for inference.

The tensor overload delegates to the existing configured `fit` implementation,
including scheduler, callbacks, early stopping and gradient clipping. It
creates a fresh synchronous DataLoader, retains the final partial batch,
and shuffles from an explicit seed (default 42). Supply `valX` and `valY`
together for validation. A batch size larger than the dataset is clamped
to its sample count. Invalid sample axes, missing validation tensors, and
nonpositive batch sizes or epoch counts raise a catchable error.

For a persistent shuffle stream, prefetch, custom datasets or mid-epoch
checkpoint resume, continue to use `fit(model, trainDl, epochs, ...)`.
Calling the tensor convenience overload again starts a fresh shuffle stream;
it does not resume a saved DataLoader.

## Evaluation and saved models

`evaluate(model, dl)` and `evaluate(model, x, y)` reuse the configured
loss and metrics. For a model rebuilt using `loadModel(path)`, supply
an explicit loss (and metrics if desired):

```nim
let restored = loadModel("model.safetensors")
let score = evaluate(restored, testX, testY, lossMSE(),
                     metrics = [Metric(metricRMSE())])
```

Evaluation uses stable sample order, delegates to the existing inference
path, and preserves the model's training/evaluation mode. It is not a
training step. Model checkpoints do not recreate training configuration.

## Package qualification

`bash tools/ci/package_smoke.sh` installs the local revision with Nimble in
a temporary isolated store, verifies the native C/headers were copied, and
compiles/runs the standalone quickstart outside the repository. The command
requires the bundled Nimble and a compatible system Nim. Since NimML has
no external Nimble dependencies, the disposable store starts with an empty
official package index and uses offline installation; this avoids Nimble's
first-use registry refresh. It runs in the
Linux x86 CI job and is part of the CI gate. It does not publish to a registry
or verify installation on every operating system.

See also the [Nimble installation guide](https://nim-lang.github.io/nimble/use-packages.html)
and [package layout documentation](https://nim-lang.github.io/nimble/folder-structure.html).
