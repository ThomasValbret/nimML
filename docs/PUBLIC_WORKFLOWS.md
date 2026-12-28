# Public API workflows (lot 80)

The executable [test_public_workflows.nim](../tests/test_public_workflows.nim)
is both a small consumer example and a regression suite. It imports only
`nimml` and Nim's standard library. Run from a checkout with Nim 2.4+:

```sh
nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_public_workflows tests/test_public_workflows.nim
```

The same source is included in the portable, SIMD, sanitizer and bounds
catalogues; the portable catalogue is also run on ARM by CI. The run is
offline, uses fixed seeds and a single-thread deterministic context, and
cleans up its private temporary directory.

## End-to-end contracts

| Workflow | Public API sequence | Acceptance checks |
|---|---|---|
| Classical regression | persistentPipeline → crossValidatePipeline → fitPipeline → predict → saveClassicModel → loadClassicModel | Train-only preprocessing; known affine function on held-out rows; exact restored predictions |
| Neural regression (manual and autograd) | sequential → configure → fit → evaluate → predict → saveModel → loadModel → saveTrainState → loadTrainState | Decreasing training loss, analytic held-out labels, RMSE consistent with pooled predictions, partial final batch, exact restored predictions and next epoch parameters |
| Language modeling | wordPiece → tokenLmDataset → configureLanguageModel → fit → evaluateLanguageModel → saveModel → loadModel → generate | Training loss decreases on a tiny corpus, separate evaluation sequence, finite token NLL/perplexity, valid generated IDs, equivalent restored greedy sequence |

## Start with the APIs

For a persistent classical regression pipeline, with separate training and
test tensors:

```nim
import nimml
let spec = persistentPipeline([standardizeStep()], persistentLinearEstimator())
let fitted = fitPipeline(spec, trainX, trainY, newRng(12))
let predicted = fitted.predict(testX)
saveClassicModel(fitted, "classic.nimml")
let restored = loadClassicModel("classic.nimml", FittedPipeline)
```

For a neural regression model, with the same tensor convention:

```nim
import nimml
let model = sequential(dense(1, 1))
let optimizer = sgd(lr = 0.1'f32)
configure(model, optimizer, lossMSE(), metrics = [Metric(metricRMSE())])
let dl = dataLoader(tensorDataset(trainX, trainY), 2, shuffle = false)
discard fit(model, dl, epochs = 20, verbose = false)
saveModel(model, "model.safetensors")
let restored = loadModel("model.safetensors")
let predicted = predict(restored, testX)
```

These excerpts assume `trainX`, `trainY` and `testX` have been defined
with the shapes in the executable example. The LM example in that file also
includes the text corpus, vocabulary and token tensor construction.

## Boundaries and next steps

- Fit on the training set only. The validation rows and LM evaluation
  sequence are synthetic and separate, but no real-world generalization
  claim follows from them.
- Use `saveModel` for inference and `saveTrainState` for training resume.
  A rebuilt model is not automatically configured for training. Checkpoint
  resume is tested at an epoch boundary with a synchronous data loader.
- The LM bridge uses manual differentiation; model weights and tokenizer
  vocabulary are separate artifacts. The example uses a fixed vocabulary,
  not a pretrained model, and does not claim stochastic generation parity.
- The test runs against the checkout, not a Nimble installation in a separate
  consumer project. External installation, higher-level API ergonomics,
  real datasets, GPU and comparative CPU benchmarks require distinct evidence.
- Passing thresholds are acceptance criteria, not measured results until CI
  executes this source. See [capabilities](CAPABILITIES.md) for broader coverage.
