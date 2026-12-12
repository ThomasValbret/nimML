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

task testSimd, "Run all NimML tests (x86 AVX2/FMA CPU required)":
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

task nimmlTest, "Compatibility alias for original nimblue task":
  testTask()
