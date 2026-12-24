#!/usr/bin/env bash
# Exact-source targeted neural qualification with explicit public evidence.
set -euo pipefail
cd "$(dirname "$0")/.."
profile="${1:-release}"
source tools/compiler_cache.sh
nimml_cache_enable "$profile"
source tools/omnitest_proof.sh
nimml_proof_init
publish_checkpoint_proof() {
  local status=$?
  trap - EXIT
  if [[ "$NIMML_PROOF_LEVEL" -ge 2 ]]; then
    nimml_proof_status activation_checkpoint "$status" || echo "proof status write failed" >&2
    nimml_proof_provenance || echo "proof provenance failed" >&2
  fi
  exit "$status"
}
trap publish_checkpoint_proof EXIT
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
  printf 'profile=%s\n' "$profile" > "$OMNITEST_PROOF_DIR/2/activation-checkpoint-profile.txt"
fi
mkdir -p "build/activation-checkpoint/$profile"
"${NIM:-nim}" c "${flags[@]}" "--parallelBuild:${NIMML_QA_PARALLEL_BUILD:-4}" \
  "--nimcache:build/activation-checkpoint/$profile/cache" \
  "-o:build/activation-checkpoint/$profile/test" tests/test_activation_checkpoint.nim
"build/activation-checkpoint/$profile/test"
