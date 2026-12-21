# Incremental supervised and unsupervised learning

The classic ML API accepts existing Float32 dense tensors, including strided
views. It keeps FP64 model state, does not retain previous observations, and
supports deterministic CPU multicore work. It is not tied to neural networks
or language models.

## Supervised streaming

```nim
import nimml

# X0/X1: [N,D]; y0/y1: [N] or [N,1].
var model = newOnlineRegressor(D, learningRate=0.01, l2=0.001, decay=0.01)
model.partialFitOnline(X0, y0)
saveClassicModel(model, "model.nimmlclassic")
model = loadClassicModel("model.nimmlclassic", OnlineLinear)
model.partialFitOnline(X1, y1)
let predictions = model.onlinePredict(Xtest) # [N,1]

# Fixed vocabulary, arbitrary exactly representable Float32 integer labels.
var classifier = newOnlineClassifier(D, [42, -7, 19], learningRate=0.1)
classifier.partialFitOnline(X0, labels0)
let probabilities = classifier.onlineProbabilities(Xtest) # [N,3]
let order = classifier.onlineClassOrder # [-7,19,42]
let labels = classifier.onlinePredict(Xtest)
```

Each call performs one simultaneous mean-gradient step, with squared loss
(one-half squared error) or multinomial cross-entropy, plus L2 on weights
only. The intercept is the last row of the FP64 weight matrix. Initial
weights are zero. Class columns follow sorted class IDs; ties resolve to
the smallest ID. New/unknown classes are rejected; declare the vocabulary
at construction, including classes that may be absent from early batches.
The learning rate at update t is rate / sqrt(1 + decay * t), t starting at
zero. decay=0 gives constant-rate SGD. No shuffle, momentum, Adam, early
stopping, or feature normalization is implicit. Use appropriately scaled
features and tune the learning rate on validation data. The optional
`fitOnlineRegressor` and `fitOnlineClassifier` functions process ordered
mini-batches for multiple epochs, including the final short batch. Changing
batch size/boundaries or input order can change the model.

`onlineWeights` returns an owned FP64 snapshot; `onlineUpdates` and
`onlineSampleCount` report the total calls and observations (including
observations processed in multiple epochs). These methods are not thread-safe
for simultaneous updates to one variable. Independent models, and read-only
snapshots, can be used separately.

For train-only preprocessing, cross-validation and model selection, use
`onlineRegressorEstimator`, `onlineClassifierEstimator` or their
`persistentOnline...` variants with `pipeline` / `persistentPipeline`.
Classifier factories can return labels or probabilities. A fitted pipeline
is for inference; use the standalone online model for further incremental
training, and keep preprocessing consistent across batches.

## Mini-batch K-means

```nim
var clusters = newMiniBatchKMeans(initialCenters) # [K,D]
clusters.partialFitMiniBatchKMeans(X0)
clusters.partialFitMiniBatchKMeans(X1)
let assignments = clusters.predictMiniBatchKMeans(Xtest)
let counts = clusters.miniBatchCounts
let inertia = clusters.miniBatchInertia(Xtest)
let centers = clusters.miniBatchCenters # owned FP64
saveClassicModel(clusters, "clusters.nimmlclassic")
```

Assignments use squared Euclidean distance against centers frozen at the
start of each batch; ties select the lowest cluster index. Assigned
observations update cumulative means in original row order. Initial
centers have zero pseudo-count, so the first assigned observation replaces
the initial center. Unassigned centers retain their position and prior count;
there is no automatic reassignment, forgetting, or convergence criterion.
The convenience `fitMiniBatchKMeans(X,k,batchSize,epochs,seed)` initializes
from uniformly sampled distinct row indices (Floyd sampling, O(K) auxiliary
state); duplicate feature values can still produce duplicate centers.
Supply suitable explicit centers when initialization matters. Inertia is
computed on the supplied query, not cached from training.

## Cost, reproducibility, safety

For N rows, D features and C output columns (C=1 for regression), the
supervised update is O(N*D*C) with O(N*C + D*C) FP64 auxiliary space, plus
a possible contiguous input copy. K-means uses O(N*K*D) distance work and
O(N + K*D) auxiliary state, plus a possible input copy. Both retain only
model parameters and counters across calls. Parallel row scores/assignments
and independent parameter reductions use the existing execution context;
each parameter reduction keeps the original row order. The cluster mean
update is serial in fixed order. More threads are not guaranteed faster
for small batches.

The default work and temporary-byte budgets reject oversized requests;
fit helpers additionally check total epoch work. Constructors cap parameters
at one million and classifier vocabulary at 4096. Inputs, parameters and
outputs must be finite; Float32 prediction overflow is rejected. Counters
are restricted to the exact integer range of FP64 and the host integer type.
Failed updates leave the model unchanged. Classic tags 29 and 30 persist
all state needed for exact continuation with the same future batches;
older readers reject unknown tags. No RNG state is needed for partial fit.

The original APIs cover dense Float32 inputs and unweighted observations.
Dedicated additive weighted models are described in [weighted online learning](WEIGHTED_ONLINE_LEARNING.md).
Sparse inputs, adaptive optimizers, forgetting/drift detection and online
preprocessing are not included.
