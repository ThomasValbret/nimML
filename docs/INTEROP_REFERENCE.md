# Independent real-data and interoperability qualification — lot 87

This campaign uses real public datasets shipped by scikit-learn, actual
external model exporters and independent reference runtimes. It does not
claim a full ONNX or Hugging Face implementation.

| Case | Source | Acceptance |
|---|---|---|
| Iris | scikit-learn, 150 real observations | Train-only feature scaling, 105/45 stratified holdout, native KNN vs sklearn, accuracy on all rows |
| Iris ONNX | PyTorch-trained MLP, exported with torch.onnx.export (opset 17) | Actual logits vs CPU ONNX Runtime and PyTorch, all labels agree |
| Diabetes | scikit-learn, 442 real observations | Train-only scaling, ridge alpha=1 vs sklearn FP64 SVD on held-out rows, native persistence |
| GPT-2 tied and untied | Actual Transformers GPT2LMHeadModel, seeded small models | Imported full logits and both contiguous/paged cache paths vs Transformers eager |
| Llama GQA | Actual Transformers LlamaForCausalLM, seeded small model | Same logit qualification, RMSNorm, SwiGLU, rotate-half RoPE, GQA |

The real datasets are loaded from the pinned sklearn package. Row identities,
scaling statistics, train/test arrays and references are preserved. Iris KNN
tie-boundary ambiguity is reported: the kth-distance margin selects exact
comparison rows, but no row is discarded from accuracy. The Iris network is
trained only on training rows. No tuning on the held-out labels.

The Transformers test models are **untrained**, not pretrained public
checkpoints. Their weights and config are created and saved by Transformers,
then loaded again by Transformers and independently by NimML. All logits are
compared at every position; the cache prefill of five tokens and seven forced
single-token steps exercise page boundaries. Greedy argmax is also compared
when the reference margin exceeds the numerical error allowance. This
does not qualify tokenizer, natural-language quality or arbitrary architectures.

## GPT-2 corrections

GPT-2 uses pre-norm residual blocks and final ln_f. The previous importer
constructed post-norm blocks and could pass NimML-to-NimML round-trip tests
without implementing the real architecture. The untied vocabulary projection
is a Linear [vocab,d], unlike GPT-2's Conv1D attention and MLP projections.
The importer now transposes the untied head, and rejects unsupported attention
flags and nonstandard MLP widths instead of silently ignoring them. Native
checkpoint descriptors are not rewritten; the change applies to HF model
construction/import.

## Run

Use the verified Nim toolchain, Linux and Python 3.12. Dependencies belong
to the qualification environment, not to NimML at runtime.

```sh
python -m pip install -r tools/interop_reference_requirements.txt
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
nim c --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/interop_reference tools/interop_reference.nim
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python tools/interop_reference.py --worker build/interop_reference --output build/interop-reference
```

The output directory must be new. A user with an already downloaded supported
HF model can append `--gpt2-dir /path/to/checkpoint` or
`--llama-dir /path/to/checkpoint`. The optional model must contain
`config.json` and `model.safetensors` (single file, at most 256 MiB,
context at least 12). No pickle or remote code is loaded; no Hub download
is made. The standard adapter's architecture restrictions still apply.
This allows qualification of actual pretrained weights without committing
large checkpoints or making normal CI depend on a model repository.

## Evidence and bounds

The dedicated GitHub Actions workflow uploads exported artifacts, inputs,
reference and observed tensors, per-case numerical/quality reports,
artifact SHA-256, source commit, executable digest and package versions.
Nonfinite outputs, shape mismatches, failed numeric checks or insufficient
held-out quality fail qualification. There is no timing criterion.

The default campaign consists of five cases, including one actual trained
ONNX artifact and three HF library-generated model layouts. It does not
establish accuracy or compatibility of a production pretrained LLM; that
requires an actual supplied checkpoint and tokenizer qualification. Small
synthetic model coverage and two real tabular datasets are a first bounded
interop qualification, not universal support. No performance or pass claim
is made until the workflow has run.
