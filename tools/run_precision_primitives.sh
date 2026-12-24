#!/usr/bin/env bash
# Exact-source scalar primitive qualification. C object cache shared by profile.
set -euo pipefail
cd "$(dirname "$0")/.."
profile="${1:-release}"
case "$profile" in release|bounds|sanitize|scalar|bench|matrixbench) ;; *) echo "Invalid profile" >&2; exit 2 ;; esac
source tools/compiler_cache.sh
cache_profile="$profile"
case "$profile" in bench|matrixbench) cache_profile=release ;; esac
nimml_cache_enable "$cache_profile"
source tools/omnitest_proof.sh
nimml_proof_init
publish_proof() {
  local status=$?
  trap - EXIT
  if [[ "$NIMML_PROOF_LEVEL" -ge 2 ]]; then
    nimml_proof_status precision_primitives "$status" || echo "proof status failed" >&2
    nimml_proof_provenance || echo "proof provenance failed" >&2
    sha256sum tests/fixtures/precision_primitives.json > "$OMNITEST_PROOF_DIR/2/precision-primitives-fixture.sha256"
  fi
  exit "$status"
}
trap publish_proof EXIT
flags=(--hints:off --path:src --threads:on --mm:atomicArc --passL:-lm)
source_file=tests/test_precision_primitives.nim
case "$profile" in
  release) flags+=(-d:release --passC:-O3) ;;
  scalar) flags+=(-d:release -d:nimmlForceScalar --passC:-O3) ;;
  bounds) ;;
  sanitize)
    flags+=(-d:release --passC:-O1 --passC:-fsanitize=address,undefined
            --passC:-fno-sanitize=null --passL:-fsanitize=address,undefined)
    export ASAN_OPTIONS="${ASAN_OPTIONS:-detect_leaks=0:halt_on_error=1:abort_on_error=1}"
    export UBSAN_OPTIONS="${UBSAN_OPTIONS:-halt_on_error=1:print_stacktrace=1}"
    ;;
  bench) flags+=(-d:release --passC:-O3); source_file=tools/bench_precision_primitives.nim ;;
  matrixbench) flags+=(-d:release --passC:-O3); source_file=tools/bench_precision_matmul.nim ;;
esac
out="build/precision-primitives/$profile"
mkdir -p "$out"
"${NIM:-nim}" c "${flags[@]}" "--parallelBuild:${NIMML_QA_PARALLEL_BUILD:-4}" \
  "--nimcache:$out/cache" "-o:$out/run" "$source_file"
if [[ "$profile" == bench || "$profile" == matrixbench ]]; then
  "$out/run" | tee "$out/samples.csv"
  if [[ "$profile" == matrixbench ]]; then
    nimml_proof_copy 3 "$out/samples.csv" precision-matmul-samples.csv
  else
    nimml_proof_copy 3 "$out/samples.csv" precision-primitives-samples.csv
  fi
else
  "$out/run" | tee "$out/test.txt"
  nimml_proof_copy 3 "$out/test.txt" precision-primitives-test.txt
fi
