#!/usr/bin/env bash
# One Omnitest command per effect and seed. All modes share the compiler cache.
set -euo pipefail
cd "$(dirname "$0")/../.."
mode=${1:-}
seed=${2:-}
case "$mode" in
  half|tail|width|current|decode2|decode8|vote2|vote8|controls) ;;
  *) echo "expected half, tail, width, current, decode2, decode8, vote2, vote8 or controls" >&2; exit 2 ;;
esac
[[ "$seed" =~ ^[0-9]{1,6}$ && $# -le 3 ]] || exit 2
name="lot72-$mode-$seed"
opt=()
case "${3:-}" in
  "") ;;
  --smoke) name="$name-smoke"; opt+=(--smoke) ;;
  *) exit 2 ;;
esac
out=build/ordered-attention/lot72
mkdir -p "$out"
source tools/compiler_cache.sh
nimml_cache_enable release
source tools/omnitest_proof.sh
nimml_proof_init
publish72() {
  local status=$?
  trap - EXIT
  if [[ "$NIMML_PROOF_LEVEL" -ge 2 ]]; then
    nimml_proof_status "$name" "$status"
    nimml_proof_provenance
  fi
  exit "$status"
}
trap publish72 EXIT
if [[ "$mode" == width && "$(uname -s)" == Linux ]]; then
  "${CC:-cc}" -O3 -ffp-contract=off -fno-fast-math -DNML_FREEZE_73 \
    tools/lot72/check_scores.c src/nimml/backend/precision/ordered_attention.c \
    -lm -o "$out/check_scores"
  "$out/check_scores" | tee "$out/$name-guard.txt"
  nimml_proof_copy 3 "$out/$name-guard.txt" "$name-guard.txt"
fi
"${NIM:-nim}" c --hints:off --path:src --threads:on --mm:atomicArc -d:release \
  -d:nimmlLot71Bench -d:nimmlLot72Bench --passC:-O3 --passL:-lm "--parallelBuild:${NIMML_QA_PARALLEL_BUILD:-4}" \
  "--nimcache:$out/cache" "-o:$out/bench" tools/bench_ordered_attention.nim
file="$out/$name"
python3 -B tools/lot72/measure.py "$mode" "$seed" "$file.jsonl" "$file-backends.txt" \
  "$file-summary.json" --exe "$out/bench" "${opt[@]}"
python3 -B tools/lot72/test_receipts.py "$mode" "$seed" "$file" "${opt[@]}"
for suffix in .jsonl -backends.txt -summary.json; do
  nimml_proof_copy 3 "$file$suffix" "$name$suffix"
done
