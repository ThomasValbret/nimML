#!/usr/bin/env bash
# Focused qualification and separate runtime baseline; reuse individual C objects.
set -euo pipefail
cd "$(dirname "$0")/.."
profile="${1:-release}"
case "$profile" in
  release|scalar|bounds|sanitize|bench|isa) ;;
  *) echo "Invalid precision profile: $profile" >&2; exit 2 ;;
esac
source tools/compiler_cache.sh
cache_profile="$profile"
# Benchmark and ISA sentinel use the exact same compiler flags as release.
if [[ "$profile" == bench || "$profile" == isa ]]; then cache_profile=release; fi
nimml_cache_enable "$cache_profile"
source tools/omnitest_proof.sh
nimml_proof_init
publish_precision_proof() {
  local status=$?
  trap - EXIT
  if [[ "$NIMML_PROOF_LEVEL" -ge 2 ]]; then
    nimml_proof_status precision_policy "$status" || echo "proof status failed" >&2
    nimml_proof_provenance || echo "proof provenance failed" >&2
  fi
  exit "$status"
}
trap publish_precision_proof EXIT
flags=(--hints:off --path:src --threads:on --mm:atomicArc --passL:-lm)
source_file=tests/test_precision_policy.nim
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
  bench) flags+=(-d:release --passC:-O3); source_file=tools/bench_precision_cpu.nim ;;
  isa) flags+=(-d:release --passC:-O3); source_file=tests/test_isa_dispatch.nim ;;
esac
out="build/precision-policy/$profile"
mkdir -p "$out"
"${NIM:-nim}" c "${flags[@]}" "--parallelBuild:${NIMML_QA_PARALLEL_BUILD:-4}" \
  "--nimcache:$out/cache" "-o:$out/run" "$source_file"
if [[ "$profile" == bench ]]; then
  "$out/run" > "$out/samples.csv" 2> "$out/features.txt" || {
    status=$?; cat "$out/features.txt" >&2; exit "$status"
  }
  cat "$out/features.txt" >&2
  cat "$out/samples.csv"
  nimml_proof_copy 3 "$out/samples.csv" precision-cpu-samples.csv
  nimml_proof_copy 3 "$out/features.txt" precision-cpu-features.txt
else
  "$out/run" | tee "$out/test.txt"
  nimml_proof_copy 3 "$out/test.txt" precision-policy-test.txt
fi
