#!/usr/bin/env bash
# Exact-source targeted neural qualification with explicit public evidence.
set -euo pipefail
cd "$(dirname "$0")/.."
profile="${1:-release}"
source tools/compiler_cache.sh
nimml_cache_enable "$profile"
source tools/omnitest_proof.sh
nimml_proof_init
publish_mixed_proof() {
  local status=$?
  trap - EXIT
  if [[ "$NIMML_PROOF_LEVEL" -ge 2 ]]; then
    nimml_proof_status mixed_precision "$status" || echo "proof status write failed" >&2
    nimml_proof_provenance || echo "proof provenance failed" >&2
  fi
  exit "$status"
}
trap publish_mixed_proof EXIT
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
if [[ "$NIMML_PROOF_LEVEL" -ge 2 ]]; then
  printf 'profile=%s\n' "$profile" > "$OMNITEST_PROOF_DIR/2/mixed-precision-profile.txt"
fi
sha256sum tests/fixtures/float16_oracle.csv
if [[ "$NIMML_PROOF_LEVEL" -ge 3 ]]; then
  sha256sum tests/fixtures/float16_oracle.csv > "$OMNITEST_PROOF_DIR/3/float16-fixture-sha256.txt"
fi
mkdir -p "build/mixed-precision/$profile"
"${NIM:-nim}" c "${flags[@]}" "--parallelBuild:${NIMML_QA_PARALLEL_BUILD:-4}" \
  "--nimcache:build/mixed-precision/$profile/cache" \
  "-o:build/mixed-precision/$profile/test" tests/test_mixed_precision.nim
"build/mixed-precision/$profile/test"
