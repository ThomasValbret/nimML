#!/usr/bin/env bash
# Split the pool stress target into independently replayable test programs.
set -euo pipefail
cd "$(dirname "$0")/../.."
[[ $# == 1 ]] || exit 2
profile=release
flags=(--hints:off --threads:on --mm:atomicArc --path:src -d:release --passL:-lm)
case "$1" in
  ci_robustesse|dispatch_race|execution_context) flags+=(--passC:-O3) ;;
  isa_dispatch)
    profile=sanitize
    flags+=(--passC:-O1 --passC:-fsanitize=address,undefined --passC:-fno-sanitize=null
            --passL:-fsanitize=address,undefined)
    export ASAN_OPTIONS="${ASAN_OPTIONS:-detect_leaks=0:halt_on_error=1}"
    export UBSAN_OPTIONS="${UBSAN_OPTIONS:-halt_on_error=1:print_stacktrace=1}"
    ;;
  *) exit 2 ;;
esac
out="build/ordered-attention/lot75/$1"
name="lot75-${1//_/-}-$profile"
mkdir -p "$out"
source tools/compiler_cache.sh
nimml_cache_enable "$profile"
source tools/omnitest_proof.sh
nimml_proof_init
publish_stress() {
  local status=$?
  trap - EXIT
  nimml_proof_status "$name" "$status"
  nimml_proof_provenance
  exit "$status"
}
trap publish_stress EXIT
"${NIM:-nim}" c "${flags[@]}" "--parallelBuild:${NIMML_QA_PARALLEL_BUILD:-4}" \
  "--nimcache:$out/cache" "-o:$out/run" "tests/test_$1.nim"
"$out/run" | tee "$out/test.txt"
nimml_proof_copy 3 "$out/test.txt" "$name.txt"
