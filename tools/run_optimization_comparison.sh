#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

output_dir=build/optimization-comparison
mkdir -p "$output_dir"
nim_compiler="${NIM:-nim}"
commit="$(git rev-parse HEAD)"
compiler_version="$("$nim_compiler" --version | sed -n '1p')"
printf 'NimML %s | %s\n' "$commit" "$compiler_version"
"$nim_compiler" c -d:release --opt:speed --hints:off --warnings:off \
  "--parallelBuild:${NIMML_QA_PARALLEL_BUILD:-4}" \
  "--nimcache:$output_dir/cache" "-o:$output_dir/compare" \
  tools/bench_optimization_comparison.nim

report="$output_dir/comparison.jsonl"
status=0
NIMML_BENCH_COMMIT="$commit" "$output_dir/compare" "$@" | tee "$report" || status=$?
if [[ -n "${OMNITEST_PROOF_DIR:-}" && "${OMNITEST_PROOF_DEPTH:-1}" -ge 2 ]]; then
  proof_dir="$OMNITEST_PROOF_DIR/2"
  cp "$report" "$proof_dir/nimml-optimization-comparison.jsonl"
  printf '%s\n%s\n' "$commit" "$compiler_version" > "$proof_dir/nimml-build.txt"
fi
exit "$status"
