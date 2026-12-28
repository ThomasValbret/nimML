#!/usr/bin/env bash
# One Omnitest command per effect and seed. All modes share the compiler cache.
set -euo pipefail
cd "$(dirname "$0")/../.."
mode=${1:-}
seed=${2:-}
case "$mode" in native|kv|small|tail|pool) ;; *) echo "expected native, kv, small, tail or pool" >&2; exit 2 ;; esac
[[ "$seed" =~ ^[0-9]{1,6}$ && $# -le 3 ]] || exit 2
name="lot71-$mode-$seed"
opt=()
case "${3:-}" in
  "") ;;
  --smoke) name="$name-smoke"; opt+=(--smoke) ;;
  *) exit 2 ;;
esac
out=build/ordered-attention/lot71
mkdir -p "$out"
source tools/compiler_cache.sh
nimml_cache_enable release
source tools/omnitest_proof.sh
nimml_proof_init
publish71() {
  local status=$?
  trap - EXIT
  if [[ "$NIMML_PROOF_LEVEL" -ge 2 ]]; then
    nimml_proof_status "$name" "$status"
    nimml_proof_provenance
  fi
  exit "$status"
}
trap publish71 EXIT
if [[ "$mode" == tail && "$(uname -s)" == Linux ]]; then
  "${CC:-cc}" -O3 -ffp-contract=off -fno-fast-math -DNML_FREEZE_72 -DNML_COMPARE_TAIL71 \
    tools/lot71/check_tails.c src/nimml/backend/precision/ordered_contract.c \
    -lm -o "$out/check_tails"
  "$out/check_tails" | tee "$out/$name-guard.txt"
  nimml_proof_copy 3 "$out/$name-guard.txt" "$name-guard.txt"
fi
"${NIM:-nim}" c --hints:off --path:src --threads:on --mm:atomicArc -d:release \
  -d:nimmlLot71Bench --passC:-O3 --passL:-lm "--parallelBuild:${NIMML_QA_PARALLEL_BUILD:-4}" \
  "--nimcache:$out/cache" "-o:$out/bench" tools/bench_ordered_attention.nim
file="$out/$name"
python3 -B tools/lot71/measure.py "$mode" "$seed" "$file.jsonl" "$file-backends.txt" \
  "$file-summary.json" --exe "$out/bench" "${opt[@]}"
python3 -B tools/lot71/test_receipts.py "$mode" "$seed" "$file" "${opt[@]}"
for suffix in .jsonl -backends.txt -summary.json; do
  nimml_proof_copy 3 "$file$suffix" "$name$suffix"
done
