#!/usr/bin/env bash
# Offline qualification against immutable, independently generated neural data.
set -euo pipefail
cd "$(dirname "$0")/.."
profile="${1:-release}"
source tools/compiler_cache.sh
nimml_cache_enable "$profile"
source tools/omnitest_proof.sh
nimml_proof_init
publish_reference_proof() {
  local status=$?
  trap - EXIT
  if [[ "$NIMML_PROOF_LEVEL" -ge 2 ]]; then
    nimml_proof_status neural_reference "$status" || echo "proof status write failed" >&2
    nimml_proof_provenance || echo "proof provenance failed" >&2
    sha256sum tests/fixtures/neural_reference.json > "$OMNITEST_PROOF_DIR/2/neural-reference-fixture.sha256"
  fi
  exit "$status"
}
trap publish_reference_proof EXIT
flags=(--hints:off --path:src --threads:on --mm:atomicArc --passL:-lm)
case "$profile" in
  release) flags+=(-d:release --passC:-O3) ;;
  bounds) ;;
  sanitize)
    flags+=(-d:release --passC:-O1 --passC:-fsanitize=address,undefined
            --passC:-fno-sanitize=null --passL:-fsanitize=address,undefined)
    export ASAN_OPTIONS="${ASAN_OPTIONS:-detect_leaks=0:halt_on_error=1:abort_on_error=1}"
    export UBSAN_OPTIONS="${UBSAN_OPTIONS:-halt_on_error=1:print_stacktrace=1}"
    ;;
  *) echo "Invalid profile: $profile" >&2; exit 2 ;;
esac
mkdir -p "build/neural-reference/$profile"
"${NIM:-nim}" c "${flags[@]}" "--parallelBuild:${NIMML_QA_PARALLEL_BUILD:-4}" \
  "--nimcache:build/neural-reference/$profile/cache" \
  "-o:build/neural-reference/$profile/test" tests/test_neural_reference.nim
"build/neural-reference/$profile/test"
# The existing numeric assertions remain authoritative. Enrich depth-3
# receipts without requiring NumPy/PyTorch or network access on the test host.
if [[ "$NIMML_PROOF_LEVEL" -ge 3 ]]; then
  python3 tools/neural_precision.py \
    --nim "$OMNITEST_PROOF_DIR/3/neural-reference-comparisons.csv" \
    --output "$OMNITEST_PROOF_DIR/2/neural-precision-summary.json"
fi
