#!/usr/bin/env bash
# One Omnitest command per effect and seed. All modes share the compiler cache.
set -euo pipefail
cd "$(dirname "$0")/../.."
mode=${1:-}
seed=${2:-}
case "$mode" in
  splat|order|store|all|up|down|decode2|decode8|controls|vote2|vote8) ;;
  *) echo "expected splat, order, store, all, up, down, decode2, decode8, controls, vote2 or vote8" >&2; exit 2 ;;
esac
[[ "$seed" =~ ^[0-9]{1,6}$ && $# -le 3 ]] || exit 2
lot=lot73
extra=()
if [[ "$mode" == vote[28] ]]; then lot=lot74; extra=(-d:nimmlLot74Bench); fi
name="$lot-$mode-$seed"
opt=()
case "${3:-}" in
  "") ;;
  --smoke) name="$name-smoke"; opt+=(--smoke) ;;
  *) exit 2 ;;
esac
out=build/ordered-attention/$lot
mkdir -p "$out"
source tools/compiler_cache.sh
nimml_cache_enable release
source tools/omnitest_proof.sh
nimml_proof_init
publish73() {
  local status=$?
  trap - EXIT
  if [[ "$NIMML_PROOF_LEVEL" -ge 2 ]]; then
    nimml_proof_status "$name" "$status"
    nimml_proof_provenance
  fi
  exit "$status"
}
trap publish73 EXIT
flags=(--hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm
       "--parallelBuild:${NIMML_QA_PARALLEL_BUILD:-4}")
case "$mode" in
  splat|order|store|all)
    # Both sides use identical position-independent code and call boundaries.
    # Compile only the requested control and reuse the candidate object.
    flags_c=(-O3 -ffp-contract=off -fno-fast-math -fPIC)
    disable="-DNML_OLD_${mode^^}"
    if [[ "$mode" == all ]]; then disable=-DNML_FREEZE_72; fi
    for side in "$mode" current; do
      defs=()
      if [[ "$side" == "$mode" ]]; then defs+=("$disable"); fi
      "${CC:-cc}" "${flags_c[@]}" "${defs[@]}" -c src/nimml/backend/precision/ordered_contract.c -o "$out/$side.o"
      "${CC:-cc}" -shared "$out/$side.o" -lm -o "$out/$side.so"
    done
    if [[ "$mode" == order && "$(uname -s)" == Linux ]] && command -v objdump >/dev/null; then
      python3 -B tools/lot73/check_asm.py "$out/current.o" | tee "$out/$name-asm.txt"
      nimml_proof_copy 3 "$out/$name-asm.txt" "$name-asm.txt"
    fi
    exe="$out/kernels"
    "${NIM:-nim}" c "${flags[@]}" "--nimcache:$out/kcache" "-o:$exe" tools/lot73/kernels.nim
    ;;
  *)
    exe="$out/bench"
    "${NIM:-nim}" c "${flags[@]}" -d:nimmlLot71Bench -d:nimmlLot72Bench -d:nimmlLot73Bench \
       "${extra[@]}" "--nimcache:$out/cache" "-o:$exe" tools/bench_ordered_attention.nim
    ;;
esac
file="$out/$name"
python3 -B tools/lot73/measure.py "$mode" "$seed" "$file.jsonl" "$file-backends.txt" \
  "$file-summary.json" --exe "$exe" "${opt[@]}"
python3 -B tools/lot73/test_receipts.py "$mode" "$seed" "$file" "${opt[@]}"
for suffix in .jsonl -backends.txt -summary.json; do
  nimml_proof_copy 3 "$file$suffix" "$name$suffix"
done
