version = "0.1.0"
author = "Thomas Valbret"
description = "Native CPU-first machine learning and neural networks in Nim"
license = "MIT"
srcDir = "src"
requires "nim >= 2.4.0"

task test, "Run all NimML tests (portable baseline)":
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_t2 tests/test_t2.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_t3 tests/test_t3.nim"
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
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_m5_f2_f4 tests/test_m5_f2_f4.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_attention_recompute tests/test_attention_recompute.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_attention_online tests/test_attention_online.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_paged_attention tests/test_paged_attention.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_sampling tests/test_sampling.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_cpu_accel tests/test_cpu_accel.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_sentencepiece tests/test_sentencepiece.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_lm_inference tests/test_lm_inference.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_lm_extensions tests/test_lm_extensions.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm  -o:build/test_api_train tests/test_api_train.nim"

# M9: whole-binary -mavx2/-mfma remains intentional for this profile until
# backend/ ISA dispatch confines intrinsics to eligible translation units.
task testSimd, "Run all NimML tests (x86 AVX2/FMA CPU required; whole-binary flags)":
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm --passC:-mavx2 --passC:-mfma -o:build/test_t2 tests/test_t2.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm --passC:-mavx2 --passC:-mfma -o:build/test_t3 tests/test_t3.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm --passC:-mavx2 --passC:-mfma -o:build/test_t4 tests/test_t4.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm --passC:-mavx2 --passC:-mfma -o:build/test_t5 tests/test_t5.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm --passC:-mavx2 --passC:-mfma -o:build/test_t6 tests/test_t6.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm --passC:-mavx2 --passC:-mfma -o:build/test_t7 tests/test_t7.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm --passC:-mavx2 --passC:-mfma -o:build/test_t8 tests/test_t8.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm --passC:-mavx2 --passC:-mfma -o:build/test_t9 tests/test_t9.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm --passC:-mavx2 --passC:-mfma -o:build/test_transformer tests/test_transformer.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm --passC:-mavx2 --passC:-mfma -o:build/test_transformer_io tests/test_transformer_io.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm --passC:-mavx2 --passC:-mfma -o:build/test_audit_regressions tests/test_audit_regressions.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm --passC:-mavx2 --passC:-mfma -o:build/test_mf_hygiene tests/test_mf_hygiene.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm --passC:-mavx2 --passC:-mfma -o:build/test_layer_autograd tests/test_layer_autograd.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm --passC:-mavx2 --passC:-mfma -o:build/test_m5_f2_f4 tests/test_m5_f2_f4.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm --passC:-mavx2 --passC:-mfma -o:build/test_attention_recompute tests/test_attention_recompute.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm --passC:-mavx2 --passC:-mfma -o:build/test_attention_online tests/test_attention_online.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm --passC:-mavx2 --passC:-mfma -o:build/test_paged_attention tests/test_paged_attention.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm --passC:-mavx2 --passC:-mfma -o:build/test_sampling tests/test_sampling.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm --passC:-mavx2 --passC:-mfma -o:build/test_cpu_accel tests/test_cpu_accel.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm --passC:-mavx2 --passC:-mfma -o:build/test_sentencepiece tests/test_sentencepiece.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm --passC:-mavx2 --passC:-mfma -o:build/test_lm_inference tests/test_lm_inference.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm --passC:-mavx2 --passC:-mfma -o:build/test_lm_extensions tests/test_lm_extensions.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm --passC:-mavx2 --passC:-mfma -o:build/test_api_train tests/test_api_train.nim"

task demos, "Run demo_t7 and demo_t8 smoke demos (M11)":
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/demo_t7 tests/demo_t7.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/demo_t8 tests/demo_t8.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/demo_sampling tests/demo_sampling.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/demo_sentencepiece tests/demo_sentencepiece.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/demo_lm_extensions tests/demo_lm_extensions.nim"
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/demo_api_train tests/demo_api_train.nim"

task benchCpu, "Reproducible CPU bench (GEMM + residual + seqLinear)":
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/bench_cpu tools/bench_cpu.nim"

task benchCpuSimd, "Reproducible CPU bench with AVX2/FMA":
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm --passC:-mavx2 --passC:-mfma -d:avx2 -o:build/bench_cpu_avx2 tools/bench_cpu.nim"

task benchAttention, "Banc attention dense vs online (ms, tok/s, RSS)":
  exec "nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/bench_attention tools/bench_attention.nim"

task nimmlTest, "Compatibility alias for original nimblue task":
  testTask()
