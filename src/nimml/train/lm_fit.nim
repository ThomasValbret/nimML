## Pont LanguageModelLayer → configure / fit (F-API4).
##
## - `languageModelModel` enveloppe le LM dans un `Model` Sequential.
## - `tokenLmDataset` convertit des séquences de jetons en (entrée, labels)
##   via `shiftTokens`, consommables par `DataLoader` + `fit`.
## - Perte : `lossMaskedToken` ; métrique : `metricTokenAccuracy`.
## - Après chaque pas d'optimiseur, `fit` appelle `afterTrainStep` (révision LM).
import ../core/tensor
import ../data/dataset
import ../nn/model
import ../nn/layer
import ../nn/architectures/transformer/models
import ../optim/optimizer
import ./loss
import ./metrics
import ./configure

export lossMaskedToken, metricTokenAccuracy

proc languageModelModel*(lm: LanguageModelLayer): Model =
  ## Enveloppe un `LanguageModelLayer` pour l'API `configure` / `fit`.
  if lm == nil:
    raise newException(ValueError, "languageModelModel: LM nul")
  result = sequential(Layer(lm))
  result.name = "LanguageModel"

proc tokenLmDataset*(tokens: Tensor; padId = -1; ignoreId = -100): TensorDataset =
  ## `[N, T]` jetons → dataset `(input [N,T-1], labels [N,T-1])` (shift causal).
  let batch = shiftTokens(tokens, padId, ignoreId)
  tensorDataset(batch.input, batch.labels, "tokenLm")

proc configureLanguageModel*(lm: LanguageModelLayer, opt: Optimizer,
                             ignoreId = -100;
                             metrics: openArray[Metric] = [];
                             diffMode = dmManual;
                             prepareOptimizations = false;
                             accumSteps = 1): Model =
  ## `languageModelModel` + `configure` avec `lossMaskedToken` et métrique jetons.
  ## Enchaîner avec `fit(model, dl, epochs, callbacks = …)`.
  if diffMode != dmManual:
    raise newException(ValueError,
      "configureLanguageModel: dmAutograd non supporté pour la perte jetons")
  result = languageModelModel(lm)
  var mets = @metrics
  if mets.len == 0:
    mets = @[Metric(metricTokenAccuracy(ignoreId))]
  configure(result, opt, lossMaskedToken(ignoreId), mets, diffMode,
            prepareOptimizations, accumSteps)
