#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
profile="${1:-release}"
source tools/compiler_cache.sh
cache_profile="$profile"
[[ "$profile" == legacy || "$profile" == bench ]] && cache_profile=release
nimml_cache_enable "$cache_profile"
source tools/omnitest_proof.sh
nimml_proof_init
publish_proof() {
  local status=$?
  trap - EXIT
  if [[ "$NIMML_PROOF_LEVEL" -ge 2 ]]; then
    nimml_proof_status typed_mlp "$status" || echo "proof status failed" >&2
    nimml_proof_provenance || echo "proof provenance failed" >&2
    sha256sum tests/fixtures/typed_mlp.json > "$OMNITEST_PROOF_DIR/2/typed-mlp-fixture.sha256"
  fi
  exit "$status"
}
trap publish_proof EXIT
flags=(--hints:off --path:src --threads:on --mm:atomicArc --passL:-lm)
cases=(test_typed_mlp)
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
  legacy)
    flags+=(-d:release --passC:-O3)
    cases=(test_typed_optimizer test_autograd64 test_parameter_accum)
    ;;
  bench) flags+=(-d:release --passC:-O3) ;;
  *) echo "Invalid profile: $profile" >&2; exit 2 ;;
esac
out="build/typed-mlp/$profile"
mkdir -p "$out"
python3 tools/typed_mlp_oracle.py
if [[ "$profile" == bench ]]; then
  "${NIM:-nim}" c "${flags[@]}" "--parallelBuild:${NIMML_QA_PARALLEL_BUILD:-4}" \
    "--nimcache:$out/cache" "-o:$out/bench" tools/bench_typed_mlp.nim
  "$out/bench" | tee "$out/samples.csv"
  nimml_proof_copy 3 "$out/samples.csv" typed-mlp-samples.csv
else
  for case in "${cases[@]}"; do
    "${NIM:-nim}" c "${flags[@]}" "--parallelBuild:${NIMML_QA_PARALLEL_BUILD:-4}" \
      "--nimcache:$out/cache/$case" "-o:$out/$case" "tests/$case.nim"
    if [[ "$case" == test_typed_mlp ]]; then
      "$out/$case" "$out/observations.json" | tee "$out/$case.txt"
      [[ "$profile" != release ]] || nimml_proof_copy 3 "$out/observations.json" typed-mlp-observations.json
    else
      "$out/$case" | tee "$out/$case.txt"
    fi
    nimml_proof_copy 3 "$out/$case.txt" "$case.txt"
  done
fi
