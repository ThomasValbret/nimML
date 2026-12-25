#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source tools/compiler_cache.sh
nimml_cache_enable release
source tools/omnitest_proof.sh
nimml_proof_init
out=build/typed-transformer/bench
mkdir -p "$out"
"${NIM:-nim}" c --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm \
  "--parallelBuild:${NIMML_QA_PARALLEL_BUILD:-4}" "--nimcache:$out/cache" "-o:$out/bench" tools/bench_typed_transformer.nim
"$out/bench" | tee "$out/samples.csv"
nimml_proof_copy 3 "$out/samples.csv" typed-transformer-cpu.csv
