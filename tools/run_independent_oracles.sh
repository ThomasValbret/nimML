#!/usr/bin/env bash
# Standalone offline scientific-oracle campaign. No pip or network required.
set -euo pipefail
cd "$(dirname "$0")/.."
profile="${1:-release}"
category="${2:-all}"
source tools/compiler_cache.sh
nimml_cache_enable "$profile"
source tools/omnitest_proof.sh
nimml_proof_init
publish_oracle_proof() {
  local status=$?
  trap - EXIT
  if [[ "$NIMML_PROOF_LEVEL" -ge 2 ]]; then
    nimml_proof_status independent_oracles "$status" || echo "proof status write failed" >&2
    nimml_proof_provenance || echo "proof provenance failed" >&2
  fi
  exit "$status"
}
trap publish_oracle_proof EXIT
case "$category" in
  all|evaluation|numerics|estimators|neural|clustering|anomaly_selection|projections|multivariate_selection|scalable_projections|online_learning|regularized_regression|incremental_statistics|regularized_logistic|weighted_linear|weighted_evaluation|sparse_workflows|weighted_ensembles|weighted_nb_svm|weighted_incremental|weighted_neighbors|weighted_online_learning) ;;
  *) echo "Invalid category: $category" >&2; exit 2 ;;
esac
flags=(--hints:off --path:src --threads:on --mm:atomicArc --passL:-lm)
case "$profile" in
  release) flags+=(-d:release --passC:-O3) ;;
  bounds) ;;
  sanitize)
    flags+=(-d:release --passC:-O1 --passC:-fsanitize=address,undefined
            --passC:-fno-sanitize=null --passL:-fsanitize=address,undefined)
    # Match the existing repository's supported Nim sanitizer profile.
    export ASAN_OPTIONS="${ASAN_OPTIONS:-detect_leaks=0:halt_on_error=1:abort_on_error=1}"
    export UBSAN_OPTIONS="${UBSAN_OPTIONS:-halt_on_error=1:print_stacktrace=1}"
    ;;
  *) echo "Invalid profile: $profile" >&2; exit 2 ;;
esac
if [[ "$NIMML_PROOF_LEVEL" -ge 2 ]]; then
  printf 'profile=%s\ncategory=%s\n' "$profile" "$category" > "$OMNITEST_PROOF_DIR/2/oracle-profile.txt"
  nimml_proof_copy 3 tests/fixtures/independent_oracles/SHA256SUMS fixture-sha256sums.txt
fi
sha256sum -c tests/fixtures/independent_oracles/SHA256SUMS
mkdir -p "build/independent-oracles/$profile"
echo "profile=$profile category=$category"
"${NIM:-nim}" --version
"${NIM:-nim}" c "${flags[@]}" "--parallelBuild:${NIMML_QA_PARALLEL_BUILD:-4}" \
  "--nimcache:build/independent-oracles/$profile/cache" \
  "-o:build/independent-oracles/$profile/oracles" tests/test_independent_oracles.nim
"build/independent-oracles/$profile/oracles" "$category"
