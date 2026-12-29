version = "0.1.0"
author = "Thomas Valbret"
description = "Native CPU-first machine learning and neural networks in Nim"
license = "MIT"
srcDir = "src"
requires "nim >= 2.4.0"

task test, "Run all NimML tests (portable baseline)":
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_mixed_precision tests/test_mixed_precision.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_precision_policy tests/test_precision_policy.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_precision_primitives tests/test_precision_primitives.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_autograd64 tests/test_autograd64.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_typed_optimizer tests/test_typed_optimizer.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_typed_mlp tests/test_typed_mlp.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_typed_norm_logits tests/test_typed_norm_logits.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_typed_attention tests/test_typed_attention.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_typed_transformer tests/test_typed_transformer.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_activation_checkpoint tests/test_activation_checkpoint.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_neural_reference tests/test_neural_reference.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_multicore tests/test_multicore.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_multicore_phase2 tests/test_multicore_phase2.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_autograd_parallel tests/test_autograd_parallel.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_cpu_profile tests/test_cpu_profile.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_generation_profiles tests/test_generation_profiles.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_generation_batching tests/test_generation_batching.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_generation_scheduler tests/test_generation_scheduler.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_chunked_prefill_quant tests/test_chunked_prefill_quant.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_t2 tests/test_t2.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_t3 tests/test_t3.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_tensor_safety tests/test_tensor_safety.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_tensor_unsafe tests/test_tensor_unsafe.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_t4 tests/test_t4.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_t5 tests/test_t5.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_t6 tests/test_t6.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_t7 tests/test_t7.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_t8 tests/test_t8.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_t9 tests/test_t9.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_transformer tests/test_transformer.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_transformer_io tests/test_transformer_io.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_audit_regressions tests/test_audit_regressions.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_mf_hygiene tests/test_mf_hygiene.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_layer_autograd tests/test_layer_autograd.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_layer_ctx tests/test_layer_ctx.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_model_graph tests/test_model_graph.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_m5_f2_f4 tests/test_m5_f2_f4.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_attention_recompute tests/test_attention_recompute.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_attention_online tests/test_attention_online.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_paged_attention tests/test_paged_attention.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_sampling tests/test_sampling.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_cpu_accel tests/test_cpu_accel.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_isa_dispatch tests/test_isa_dispatch.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_dispatch_race tests/test_dispatch_race.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_execution_context tests/test_execution_context.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_moe_router tests/test_moe_router.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_moe tests/test_moe.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_moe_balance tests/test_moe_balance.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_int8_kernels tests/test_int8_kernels.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_int8_tiled tests/test_int8_tiled.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_general_training_cpu tests/test_general_training_cpu.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_classic_numerics tests/test_classic_numerics.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_classic_workflows tests/test_classic_workflows.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_supervised_ensembles tests/test_supervised_ensembles.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_classic_persistence tests/test_classic_persistence.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_public_workflows tests/test_public_workflows.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_model_evaluation_selection tests/test_model_evaluation_selection.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_sparse_workflows tests/test_sparse_workflows.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_weighted_ensembles tests/test_weighted_ensembles.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_weighted_nb_svm tests/test_weighted_nb_svm.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_weighted_incremental tests/test_weighted_incremental.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_weighted_neighbors tests/test_weighted_neighbors.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_unsupervised_clustering tests/test_unsupervised_clustering.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_anomaly_feature_selection tests/test_anomaly_feature_selection.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_nonlinear_projections tests/test_nonlinear_projections.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_multivariate_selection tests/test_multivariate_selection.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_scalable_projections tests/test_scalable_projections.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_online_learning tests/test_online_learning.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_weighted_online_learning tests/test_weighted_online_learning.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_incremental_pipeline tests/test_incremental_pipeline.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_regularized_regression tests/test_regularized_regression.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_incremental_statistics tests/test_incremental_statistics.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_regularized_logistic tests/test_regularized_logistic.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_quant_reversible tests/test_quant_reversible.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_quant_compact tests/test_quant_compact.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_quant_compact_io tests/test_quant_compact_io.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_os_linux tests/test_os_linux.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_os_host tests/test_os_host.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_sentencepiece tests/test_sentencepiece.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_lm_inference tests/test_lm_inference.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_generation_session tests/test_generation_session.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_lm_extensions tests/test_lm_extensions.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_api_train tests/test_api_train.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_checkpoint_v2 tests/test_checkpoint_v2.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_checkpoint_stateful tests/test_checkpoint_stateful.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_arch_desc tests/test_arch_desc.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_lm_fit tests/test_lm_fit.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_metrics_f1 tests/test_metrics_f1.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_rope tests/test_rope.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_objectives tests/test_objectives.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_qlora tests/test_qlora.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_hf_map tests/test_hf_map.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_gpt2_import tests/test_gpt2_import.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_onnx_protobuf tests/test_onnx_protobuf.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_grad_checkpoint tests/test_grad_checkpoint.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_ci_robustesse tests/test_ci_robustesse.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_cnn_kernels tests/test_cnn_kernels.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_cnn_fusions tests/test_cnn_fusions.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_cnn_arch tests/test_cnn_arch.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_recurrent tests/test_recurrent.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_ssm_scan tests/test_ssm_scan.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_ssm_parallel tests/test_ssm_parallel.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_mlp_fused tests/test_mlp_fused.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_train_fused tests/test_train_fused.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_vae_latent tests/test_vae_latent.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_vae_train tests/test_vae_train.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_vae_conv tests/test_vae_conv.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_dtype_tensorof tests/test_dtype_tensorof.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_checkpoint_resume tests/test_checkpoint_resume.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_parameter_accum tests/test_parameter_accum.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_graph_composition tests/test_graph_composition.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_ssm_block tests/test_ssm_block.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_gpt2_tokenizer tests/test_gpt2_tokenizer.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_llama_import tests/test_llama_import.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_onnx_import tests/test_onnx_import.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_moe_block tests/test_moe_block.nim"

# M9: même compilation portable ; AVX2/FMA via TU isolée + dispatch runtime.
# Exige un CPU AVX2/FMA (le job CI avx2 vérifie /proc/cpuinfo).
task testSimd, "Run all NimML tests (x86 AVX2/FMA CPU; runtime ISA dispatch)":
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_mixed_precision tests/test_mixed_precision.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_precision_policy tests/test_precision_policy.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_precision_primitives tests/test_precision_primitives.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_autograd64 tests/test_autograd64.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_typed_optimizer tests/test_typed_optimizer.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_typed_mlp tests/test_typed_mlp.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_typed_norm_logits tests/test_typed_norm_logits.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_typed_attention tests/test_typed_attention.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_typed_transformer tests/test_typed_transformer.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_activation_checkpoint tests/test_activation_checkpoint.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_neural_reference tests/test_neural_reference.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_multicore tests/test_multicore.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_multicore_phase2 tests/test_multicore_phase2.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_autograd_parallel tests/test_autograd_parallel.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_cpu_profile tests/test_cpu_profile.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_generation_profiles tests/test_generation_profiles.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_generation_batching tests/test_generation_batching.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_generation_scheduler tests/test_generation_scheduler.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_chunked_prefill_quant tests/test_chunked_prefill_quant.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_t2 tests/test_t2.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_t3 tests/test_t3.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_tensor_safety tests/test_tensor_safety.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_tensor_unsafe tests/test_tensor_unsafe.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_t4 tests/test_t4.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_t5 tests/test_t5.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_t6 tests/test_t6.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_t7 tests/test_t7.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_t8 tests/test_t8.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_t9 tests/test_t9.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_transformer tests/test_transformer.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_transformer_io tests/test_transformer_io.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_audit_regressions tests/test_audit_regressions.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_mf_hygiene tests/test_mf_hygiene.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_layer_autograd tests/test_layer_autograd.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_layer_ctx tests/test_layer_ctx.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_model_graph tests/test_model_graph.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_m5_f2_f4 tests/test_m5_f2_f4.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_attention_recompute tests/test_attention_recompute.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_attention_online tests/test_attention_online.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_paged_attention tests/test_paged_attention.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_sampling tests/test_sampling.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_cpu_accel tests/test_cpu_accel.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -d:nimmlExpectAvx2 -o:build/test_isa_dispatch tests/test_isa_dispatch.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_dispatch_race tests/test_dispatch_race.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_execution_context tests/test_execution_context.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_moe_router tests/test_moe_router.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_moe tests/test_moe.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_moe_balance tests/test_moe_balance.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_int8_kernels tests/test_int8_kernels.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_int8_tiled tests/test_int8_tiled.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_general_training_cpu tests/test_general_training_cpu.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_classic_numerics tests/test_classic_numerics.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_classic_workflows tests/test_classic_workflows.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_supervised_ensembles tests/test_supervised_ensembles.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_classic_persistence tests/test_classic_persistence.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_public_workflows tests/test_public_workflows.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_model_evaluation_selection tests/test_model_evaluation_selection.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_sparse_workflows tests/test_sparse_workflows.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_weighted_ensembles tests/test_weighted_ensembles.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_weighted_nb_svm tests/test_weighted_nb_svm.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_weighted_incremental tests/test_weighted_incremental.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_weighted_neighbors tests/test_weighted_neighbors.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_unsupervised_clustering tests/test_unsupervised_clustering.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_anomaly_feature_selection tests/test_anomaly_feature_selection.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_nonlinear_projections tests/test_nonlinear_projections.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_multivariate_selection tests/test_multivariate_selection.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_scalable_projections tests/test_scalable_projections.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_online_learning tests/test_online_learning.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_weighted_online_learning tests/test_weighted_online_learning.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_incremental_pipeline tests/test_incremental_pipeline.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_regularized_regression tests/test_regularized_regression.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_incremental_statistics tests/test_incremental_statistics.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_regularized_logistic tests/test_regularized_logistic.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_quant_reversible tests/test_quant_reversible.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_quant_compact tests/test_quant_compact.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_quant_compact_io tests/test_quant_compact_io.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_os_linux tests/test_os_linux.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_os_host tests/test_os_host.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_sentencepiece tests/test_sentencepiece.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_lm_inference tests/test_lm_inference.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_generation_session tests/test_generation_session.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_lm_extensions tests/test_lm_extensions.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_api_train tests/test_api_train.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_checkpoint_v2 tests/test_checkpoint_v2.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_checkpoint_stateful tests/test_checkpoint_stateful.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_arch_desc tests/test_arch_desc.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_lm_fit tests/test_lm_fit.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_metrics_f1 tests/test_metrics_f1.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_rope tests/test_rope.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_objectives tests/test_objectives.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_qlora tests/test_qlora.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_hf_map tests/test_hf_map.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_gpt2_import tests/test_gpt2_import.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_onnx_protobuf tests/test_onnx_protobuf.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_grad_checkpoint tests/test_grad_checkpoint.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_ci_robustesse tests/test_ci_robustesse.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_cnn_kernels tests/test_cnn_kernels.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_cnn_fusions tests/test_cnn_fusions.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_cnn_arch tests/test_cnn_arch.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_recurrent tests/test_recurrent.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_ssm_scan tests/test_ssm_scan.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_ssm_parallel tests/test_ssm_parallel.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_mlp_fused tests/test_mlp_fused.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_train_fused tests/test_train_fused.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_vae_latent tests/test_vae_latent.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_vae_train tests/test_vae_train.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_vae_conv tests/test_vae_conv.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_dtype_tensorof tests/test_dtype_tensorof.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_checkpoint_resume tests/test_checkpoint_resume.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_parameter_accum tests/test_parameter_accum.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_graph_composition tests/test_graph_composition.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_ssm_block tests/test_ssm_block.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_gpt2_tokenizer tests/test_gpt2_tokenizer.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_llama_import tests/test_llama_import.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_onnx_import tests/test_onnx_import.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/test_moe_block tests/test_moe_block.nim"

# M8r: ASan/UBSan sur un sous-ensemble (pool, prefetch, safetensors, hygiène, ISA).
# gcc (pas clang) : les TU AVX2/AVX-512 s'appuient sur #pragma GCC target.
# -fno-sanitize=null : faux positif UBSan sur le threadvar nimErrorFlag de Nim.
task testSanitize, "Suite ciblée sous AddressSanitizer + UndefinedBehaviorSanitizer":
  let san = "--passC:-fsanitize=address,undefined --passC:-fno-sanitize=null --passL:-fsanitize=address,undefined"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_mixed_precision_asan tests/test_mixed_precision.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_precision_policy_asan tests/test_precision_policy.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_precision_primitives_asan tests/test_precision_primitives.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_autograd64_asan tests/test_autograd64.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_typed_optimizer_asan tests/test_typed_optimizer.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_typed_mlp_asan tests/test_typed_mlp.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_typed_norm_logits_asan tests/test_typed_norm_logits.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm --passC:-O1 " & san &
       " -o:build/test_typed_attention_asan tests/test_typed_attention.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm --passC:-O1 " & san &
       " -o:build/test_typed_transformer_asan tests/test_typed_transformer.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_activation_checkpoint_asan tests/test_activation_checkpoint.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_neural_reference_asan tests/test_neural_reference.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_ci_robustesse_asan tests/test_ci_robustesse.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_tensor_safety_asan tests/test_tensor_safety.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_audit_regressions_asan tests/test_audit_regressions.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_mf_hygiene_asan tests/test_mf_hygiene.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_cnn_kernels_asan tests/test_cnn_kernels.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_recurrent_asan tests/test_recurrent.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_mlp_fused_asan tests/test_mlp_fused.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_cnn_fusions_asan tests/test_cnn_fusions.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_cnn_arch_asan tests/test_cnn_arch.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_train_fused_asan tests/test_train_fused.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_checkpoint_v2_asan tests/test_checkpoint_v2.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_gpt2_import_asan tests/test_gpt2_import.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_isa_dispatch_asan tests/test_isa_dispatch.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_dispatch_race_asan tests/test_dispatch_race.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_execution_context_asan tests/test_execution_context.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_int8_kernels_asan tests/test_int8_kernels.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_int8_tiled_asan tests/test_int8_tiled.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_general_training_cpu_asan tests/test_general_training_cpu.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_classic_numerics_asan tests/test_classic_numerics.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_classic_workflows_asan tests/test_classic_workflows.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_supervised_ensembles_asan tests/test_supervised_ensembles.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_classic_persistence_asan tests/test_classic_persistence.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_public_workflows_asan tests/test_public_workflows.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_model_evaluation_selection_asan tests/test_model_evaluation_selection.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_sparse_workflows_asan tests/test_sparse_workflows.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_weighted_ensembles_asan tests/test_weighted_ensembles.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_weighted_nb_svm_asan tests/test_weighted_nb_svm.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_weighted_incremental_asan tests/test_weighted_incremental.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_weighted_neighbors_asan tests/test_weighted_neighbors.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_unsupervised_clustering_asan tests/test_unsupervised_clustering.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_anomaly_feature_selection_asan tests/test_anomaly_feature_selection.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_nonlinear_projections_asan tests/test_nonlinear_projections.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_multivariate_selection_asan tests/test_multivariate_selection.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_scalable_projections_asan tests/test_scalable_projections.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_online_learning_asan tests/test_online_learning.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_weighted_online_learning_asan tests/test_weighted_online_learning.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_incremental_pipeline_asan tests/test_incremental_pipeline.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_regularized_regression_asan tests/test_regularized_regression.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_incremental_statistics_asan tests/test_incremental_statistics.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_regularized_logistic_asan tests/test_regularized_logistic.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_os_linux_asan tests/test_os_linux.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_parameter_accum_asan tests/test_parameter_accum.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_graph_composition_asan tests/test_graph_composition.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_gpt2_tokenizer_asan tests/test_gpt2_tokenizer.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_llama_import_asan tests/test_llama_import.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_dtype_tensorof_asan tests/test_dtype_tensorof.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_multicore_asan tests/test_multicore.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_multicore_phase2_asan tests/test_multicore_phase2.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_cpu_accel_asan tests/test_cpu_accel.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_autograd_parallel_asan tests/test_autograd_parallel.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_cpu_profile_asan tests/test_cpu_profile.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_generation_profiles_asan tests/test_generation_profiles.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_generation_batching_asan tests/test_generation_batching.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_generation_scheduler_asan tests/test_generation_scheduler.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passL:-lm " & san &
       " -o:build/test_chunked_prefill_quant_asan tests/test_chunked_prefill_quant.nim"

# M8r: bornes runtime (pas de -d:release ni -d:danger).
task testBounds, "Suite ciblée avec contrôles de bornes Nim (debug)":
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_mixed_precision_bounds tests/test_mixed_precision.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_precision_policy_bounds tests/test_precision_policy.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_precision_primitives_bounds tests/test_precision_primitives.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_autograd64_bounds tests/test_autograd64.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_typed_optimizer_bounds tests/test_typed_optimizer.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_typed_mlp_bounds tests/test_typed_mlp.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --boundChecks:on --overflowChecks:on --rangeChecks:on --passL:-lm " &
       "-o:build/test_typed_norm_logits_bounds tests/test_typed_norm_logits.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --boundChecks:on --overflowChecks:on --rangeChecks:on --passL:-lm " &
       "-o:build/test_typed_attention_bounds tests/test_typed_attention.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --boundChecks:on --overflowChecks:on --rangeChecks:on --passL:-lm " &
       "-o:build/test_typed_transformer_bounds tests/test_typed_transformer.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_activation_checkpoint_bounds tests/test_activation_checkpoint.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_neural_reference_bounds tests/test_neural_reference.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_ci_robustesse_bounds tests/test_ci_robustesse.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_tensor_safety_bounds tests/test_tensor_safety.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_audit_regressions_bounds tests/test_audit_regressions.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_mf_hygiene_bounds tests/test_mf_hygiene.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_cnn_kernels_bounds tests/test_cnn_kernels.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_recurrent_bounds tests/test_recurrent.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_mlp_fused_bounds tests/test_mlp_fused.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_cnn_fusions_bounds tests/test_cnn_fusions.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_cnn_arch_bounds tests/test_cnn_arch.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_train_fused_bounds tests/test_train_fused.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_checkpoint_v2_bounds tests/test_checkpoint_v2.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_gpt2_import_bounds tests/test_gpt2_import.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_isa_dispatch_bounds tests/test_isa_dispatch.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_dispatch_race_bounds tests/test_dispatch_race.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_execution_context_bounds tests/test_execution_context.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_int8_kernels_bounds tests/test_int8_kernels.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_int8_tiled_bounds tests/test_int8_tiled.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_general_training_cpu_bounds tests/test_general_training_cpu.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_classic_numerics_bounds tests/test_classic_numerics.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_classic_workflows_bounds tests/test_classic_workflows.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_supervised_ensembles_bounds tests/test_supervised_ensembles.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_classic_persistence_bounds tests/test_classic_persistence.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_public_workflows_bounds tests/test_public_workflows.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_model_evaluation_selection_bounds tests/test_model_evaluation_selection.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_sparse_workflows_bounds tests/test_sparse_workflows.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_weighted_ensembles_bounds tests/test_weighted_ensembles.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_weighted_nb_svm_bounds tests/test_weighted_nb_svm.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_weighted_incremental_bounds tests/test_weighted_incremental.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_weighted_neighbors_bounds tests/test_weighted_neighbors.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_unsupervised_clustering_bounds tests/test_unsupervised_clustering.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_anomaly_feature_selection_bounds tests/test_anomaly_feature_selection.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_nonlinear_projections_bounds tests/test_nonlinear_projections.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_multivariate_selection_bounds tests/test_multivariate_selection.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_scalable_projections_bounds tests/test_scalable_projections.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_online_learning_bounds tests/test_online_learning.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_weighted_online_learning_bounds tests/test_weighted_online_learning.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_incremental_pipeline_bounds tests/test_incremental_pipeline.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_regularized_regression_bounds tests/test_regularized_regression.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_incremental_statistics_bounds tests/test_incremental_statistics.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_regularized_logistic_bounds tests/test_regularized_logistic.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_os_linux_bounds tests/test_os_linux.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_parameter_accum_bounds tests/test_parameter_accum.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_graph_composition_bounds tests/test_graph_composition.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_gpt2_tokenizer_bounds tests/test_gpt2_tokenizer.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_llama_import_bounds tests/test_llama_import.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_dtype_tensorof_bounds tests/test_dtype_tensorof.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_multicore_bounds tests/test_multicore.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_multicore_phase2_bounds tests/test_multicore_phase2.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_cpu_accel_bounds tests/test_cpu_accel.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_autograd_parallel_bounds tests/test_autograd_parallel.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_cpu_profile_bounds tests/test_cpu_profile.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_generation_profiles_bounds tests/test_generation_profiles.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_generation_batching_bounds tests/test_generation_batching.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_generation_scheduler_bounds tests/test_generation_scheduler.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc --passL:-lm " &
       "-o:build/test_chunked_prefill_quant_bounds tests/test_chunked_prefill_quant.nim"

task testPoolStress, "Stress répété du pool de threads (M8r, alternative TSan)":
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm " &
       "-o:build/test_ci_robustesse_stress tests/test_ci_robustesse.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm " &
       "-o:build/test_dispatch_race_stress tests/test_dispatch_race.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm " &
       "-o:build/test_execution_context_stress tests/test_execution_context.nim"

task demos, "Run demo_t7 and demo_t8 smoke demos (M11)":
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/demo_t7 tests/demo_t7.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/demo_t8 tests/demo_t8.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/demo_sampling tests/demo_sampling.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/demo_sentencepiece tests/demo_sentencepiece.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/demo_lm_extensions tests/demo_lm_extensions.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/demo_api_train tests/demo_api_train.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/demo_vae tests/demo_vae.nim"

task benchCpu, "Reproducible CPU bench (GEMM + residual + seqLinear)":
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/bench_cpu tools/bench_cpu.nim"

task benchCpuSimd, "Reproducible CPU bench (runtime AVX2 dispatch, no whole-binary -mavx2)":
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -d:avx2 -o:build/bench_cpu_avx2 tools/bench_cpu.nim"

task benchAttention, "Banc attention dense vs online (ms, tok/s, RSS)":
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/bench_attention tools/bench_attention.nim"

task benchCnn, "Banc CNN (forward/backward/pas, images/s, RSS, allocs)":
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/bench_cnn tools/bench_cnn.nim"
task benchTrain, "Banc entraînement MLP / récurrent (ms/pas, échantillons/s, allocs)":
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/bench_train tools/bench_train.nim"

task benchGeneralTraining, "Benchmark classical ML, CNN, optimizers and MLP":
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/bench_general_training tools/bench_general_training.nim"

task benchTrainSimd, "Banc entraînement (dispatch AVX2 runtime)":
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -d:avx2 -o:build/bench_train_avx2 tools/bench_train.nim"

task benchModelGraph, "Banc Sequential vs graphe linéaire (ms/pas, allocs)":
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/bench_model_graph tools/bench_model_graph.nim"

task nimmlTest, "Compatibility alias for original nimblue task":
  testTask()


task benchMulticore, "Measure multicore decode latency across thread budgets":
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/bench_multicore tools/bench_multicore.nim"

task benchMulticorePhase2, "Benchmark GEMM, SSM, MoE and DAG scaling":
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/bench_multicore_phase2 tools/bench_multicore_phase2.nim"

task benchAutogradParallel, "Benchmark ordered Autograd branch scheduling":
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/bench_autograd_parallel tools/bench_autograd_parallel.nim"

task benchModels, "Profile full CPU workloads and recommend thread budgets":
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/bench_models tools/bench_models.nim"

task benchGenerationProfiles, "Calibrate generation prefill/decode (float, INT8, INT4; contiguous/paged/ring)":
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/bench_generation_profiles tools/bench_generation_profiles.nim"

task benchGenerationBatching, "Compare serial and batch CPU generation throughput":
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/bench_generation_batching tools/bench_generation_batching.nim"

task benchGenerationScheduler, "Compare serial, manual dynamic batching and the bounded scheduler":
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/bench_generation_scheduler tools/bench_generation_scheduler.nim"

task benchQuantPairs, "Compare paired quantized projection kernels":
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/bench_quant_pairs tools/bench_quant_pairs.nim"

task benchChunkedPrefill, "Measure chunked prefill responsiveness and throughput":
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/bench_chunked_prefill tools/bench_chunked_prefill.nim"

task benchQuantInt8Tiled, "Compare packed INT8 projection kernels on realistic dimensions":
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/bench_quant_int8_tiled tools/bench_quant_int8_tiled.nim"

task benchClassicNumerics, "Benchmark classical trees, regression and PCA":
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/bench_classic_numerics tools/bench_classic_numerics.nim"

task benchClassicWorkflows, "Compare dense/CSR multiplication and matrix/dataset transform fitting":
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/bench_classic_workflows tools/bench_classic_workflows.nim"

task benchSupervisedEnsembles, "Benchmark dense/CSR SVM and gradient boosting quality":
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/bench_supervised_ensembles tools/bench_supervised_ensembles.nim"

task benchClassicPersistence, "Measure classic model codec and prediction overhead":
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/bench_classic_persistence tools/bench_classic_persistence.nim"


task benchClassicAudit, "Benchmark weighted online learning and resumable pipelines":
  exec "bash tools/run_classic_audit.sh"
