## Façade NimML — cœur public (tenseurs, NN, train, I/O, NLP, classic).
## `experimental/` n'est pas réexporté ici (ML de recherche : import explicite).
import nimml/core/[alloc, dtype, tensor, autograd, broadcast, token_ids]
import nimml/ops/[simd, elementwise, reduce, gemm, linalg, functional,
                  nn_layers, losses, sparse, mixed_matmul, precision_ops, autograd64, typed_normalization, typed_logits, typed_attention]
import nimml/optim/[optimizer, schedulers, typed_optimizer]
import nimml/data/[rng, dataset, dataloader, transform, validation]
import nimml/nn/model
import nimml/nn/[transformer_ops, attention, transformer, transformer_models, rnn, mlp, moe, typed_mlp, typed_transformer]
import nimml/nn/layers/[lora, rope, qlora]
import nimml/nn/architectures/cnn
import nimml/nn/architectures/ssm
import nimml/nn/architectures/vae
import nimml/train/[metrics, loss, configure, callbacks, fit, mixed_precision, lm_eval, lm_fit, classic_metrics, multiclass_metrics, weighted_metrics, clustering_metrics]
import nimml/classic/[linear, kmeans, knn, weighted_neighbors, naivebayes, tree, pca, multinomial_nb, svm, boosting, calibration, binary_calibration, pipeline, model_selection, clustering, anomaly, feature_selection, projections, nystrom, online_learning, regularized_regression, incremental_statistics, regularized_logistic, sparse_transform, sparse_pipeline, sparse_model_selection, incremental_pipeline]
import nimml/parallel/pool
import nimml/runtime/[execution_context, cpu_profile]
import nimml/nlp/[tokenizer, sampling, pre_tokenizer, sentencepiece, gpt2_tokenizer]
import nimml/backend/[quantization, dispatch, os]
import nimml/io/[safetensors, checkpoint, hf_map, gpt2, llama, compact_inference, onnx, classic_models]
export alloc, dtype, tensor, autograd, broadcast, token_ids, simd, elementwise, reduce,
       gemm, linalg, functional, nn_layers, losses, sparse, mixed_matmul, precision_ops, autograd64, typed_normalization, typed_logits, typed_attention,
       optimizer, schedulers, typed_optimizer, rng, dataset, dataloader, transform, validation,
       model, transformer_ops, attention, transformer, transformer_models, rnn, mlp, moe, typed_mlp, typed_transformer, lora,
       rope, qlora, cnn, ssm, vae, metrics, loss, configure, callbacks, fit, mixed_precision, lm_eval, lm_fit, classic_metrics, multiclass_metrics, weighted_metrics, clustering_metrics,
       linear, kmeans, knn, weighted_neighbors, naivebayes, tree, pca, multinomial_nb, svm, boosting, calibration, binary_calibration, pipeline, model_selection, clustering, anomaly, feature_selection, projections, nystrom, online_learning, regularized_regression, incremental_statistics, regularized_logistic, sparse_transform, sparse_pipeline, sparse_model_selection, incremental_pipeline, pool, execution_context, cpu_profile,
       tokenizer, sampling, pre_tokenizer, sentencepiece, gpt2_tokenizer, quantization,
       dispatch, os, safetensors, checkpoint, hf_map, gpt2, llama, compact_inference, onnx, classic_models
