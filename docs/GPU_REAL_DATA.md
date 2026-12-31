# Real-image OpenCL qualification against PyTorch — lot 98

This is an external qualification of the complete public CNN training path,
not another kernel, a speed benchmark, or physical GPU evidence by default.
The ordinary CPU facade and all existing OpenCL kernels/checkpoint formats
are unchanged. Python is a test/reference dependency, not a NimML runtime
requirement.

## Fixed data and model protocol

The campaign uses the 1,797 real 8x8 handwritten digit images bundled with
scikit-learn's `load_digits`, with all ten classes. It makes a single seeded,
stratified 75/25 split: 1,347 training images and 450 held-out images. Pixel
values are divided by the fixed acquisition range 16, not by statistics
computed across train and test. Both row sets, all raw FP32 arrays, class
labels, initial weights, source-data hash and package versions are retained.
This random image holdout is not a writer-disjoint split or the official
UCI train/test protocol. It does not establish performance on production
images or out-of-distribution handwriting.

The declared architecture is:

```
Conv2D(1,8,3x3,pad=1) -> ReLU -> MaxPool(2x2)
Conv2D(8,16,3x3,pad=1) -> ReLU -> AvgPool(2x2)
Flatten(64) -> Dense(64,10) -> logits
```

All weights are initialized once by the fixture generator, serialized as
SafeTensors, and loaded independently by NimML and PyTorch. The output is
linear; sparse cross entropy consumes exact class IDs in `[N,1]` on NimML.
CPU PyTorch uses integer targets and eager autograd. No pretrained download,
image augmentation, dropout, clipping or test-set hyperparameter search.

## Two different external checks

**Numerical audit:** SGD, Adam and AdamW each execute twelve native steps
using real training images and batch sizes 1, 7, 17 and 31. Every pre-update
logit and loss, post-update parameter, bias and both moments are exported.
For each step PyTorch CPU FP64 independently calculates the update from the
observed PRE-step parameters/moments and the same raw batch; no native
gradient is supplied to the reference. This checks every transition without
confusing accumulated FP32/FP64 branching drift with a local derivative bug.
It is not a claim that two independently evolving trajectories are bitwise
identical. Audit epsilon is explicitly 1e-4; beta values and decay are the
same exact FP32 scalars on both sides. Fixed atol=3e-5, rtol=3e-4 apply to
all audited coefficients. A rate change is included after step six.

**Real training:** the native public `OpenClTrainingSession` trains for eight
epochs, 64 images per batch including the last three-image batch: 176 updates.
AdamW uses beta1=0.9, beta2=0.999, epsilon=1e-8, decay=0.001 (also on biases),
rate 0.01 for four epochs then 0.003. The native session's actual PCG-shuffled
row indices are recorded AFTER every committed update. The checker verifies
a complete permutation of training rows in each epoch and independently
replays those exact batches and rates with CPU PyTorch FP32. Final accuracy
must be at least 85% for both, and native accuracy must not fall more than
three percentage points below the reference. These are bounded regression
criteria, not claimed measurements or a statistical superiority test.

Separately, PyTorch FP64 loads the final native parameters and checks ALL
450 held-out logits. This is inference from identical weights, not the
independently trained baseline. The campaign checks softmax probabilities,
native sample-weighted metrics with odd batch size 73, confusion matrices,
and ordinary CPU inference save/reload. Fixed forward tolerances are
atol=2e-4, rtol=5e-4; probabilities use 2e-6 and 2e-5. The quality checks do
not replace the numerical ones.

## Restart, ownership and device evidence

The native worker saves the session at update 5, then reaches 176 normally.
A SECOND process creates a new context and loads that checkpoint with the
same training data, continuing with the caller-supplied rate schedule. All
resumed per-step losses, row indices and rates must exactly equal the
continuous suffix. Final parameters, moments, session/model metadata and
all test predictions must be byte-identical. The checkpoint saves the
current rate; the future schedule here is explicitly supplied by the test.
No cross-driver/compiler reproducibility claim follows from this test.

Explicit diagnostic snapshots transfer tensors for comparison outside the
training step. This instrumented qualification is NOT a resident-performance
benchmark. Native execution reports the device, vendor, OpenCL version,
source checkout, Nim version and zero outstanding buffer bytes at completion.
The Python parent verifies every child success/device receipt. It never
substitutes a reference output for a missing native output and rejects
missing keys, malformed shapes, nonfinite values, invalid permutations,
changed fixtures and incomplete restart files.

## Reproduce

Linux, Nim 2.4+, Python 3.12, an OpenCL driver. Reference versions are pinned
in the requirements plus the CPU Torch wheel; use a separate virtualenv.

```sh
python -m pip install -r tools/opencl_digits_requirements.txt
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python tools/test_opencl_digits_reference.py
nim c --path:src --threads:on --mm:atomicArc -d:release --boundChecks:on --overflowChecks:on --passC:-O3 --passL:-lm -o:build/opencl_digits_reference tools/opencl_digits_reference.nim
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python tools/opencl_digits_reference.py --worker build/opencl_digits_reference --output build/opencl-digits --device gpu
```

The output directory must be new. For explicit PoCL CPU qualification only,
replace `--device gpu` by `--device cpu`; there is no silent fallback. The
worker is a standalone native consumer after fixture generation. The default
workflow executes real OpenCL on PoCL CPU. Its optional manual hardware job
requires an already configured GPU runner and verifies `is_gpu=true` in all
three processes. It must not be reported as executed when skipped.

Artifacts include fixture inputs and SHA-256, native per-step observations,
PyTorch numerical/quality reports, CPU inference snapshots, both completed
session checkpoints, child logs and dependency versions. The checker unit
tests use surrogate PyTorch observations solely to test the checker itself;
they do not qualify OpenCL. Full pass is asserted only when the actual native
worker completes and `report.json` is produced. No prior test is removed or
its tolerances changed by this lot.

Sources: [scikit-learn Digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html),
[PyTorch AdamW](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html).
Related: [CNN models](GPU_CNN_MODELS.md), [pooling](GPU_POOLING.md),
[resumable sessions](GPU_SESSIONS.md).
