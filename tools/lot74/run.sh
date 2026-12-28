#!/usr/bin/env bash
# Linux/x86-64, no measurements during compilation. Run once per CPU and compiler.
set -euo pipefail
cd "$(dirname "$0")/../.."
[[ "$(uname -sm)" == "Linux x86_64" ]] || { echo "requires Linux x86-64" >&2; exit 77; }
case "${1:-all}" in
  all) unset NML_GUARDS_ONLY ;;
  guards) export NML_GUARDS_ONLY=1 ;;
  *) exit 2 ;;
esac
out=build/ordered-attention/lot74/kernels
if [[ -n "${NML_GUARDS_ONLY:-}" ]]; then out="$out/guards"; fi
mkdir -p "$out"
source tools/compiler_cache.sh
nimml_cache_enable release
source tools/omnitest_proof.sh
nimml_proof_init
publish74() {
  local status=$?
  trap - EXIT
  nimml_proof_status lot74-kernels "$status"
  nimml_proof_provenance
  exit "$status"
}
trap publish74 EXIT
cc="${CC:-cc}"
p=src/nimml/backend/precision
x=src/nimml/backend/x86
build() {
  local lib="$1" file obj
  local objects=()
  shift
  for file in "$p"/{ordered_attention,compact_contract}.c "$x"/kernels_avx{2,512}.c; do
    obj="$out/$lib-${file##*/}.o"
    "$cc" -O3 -ffp-contract=off -fno-fast-math -fPIC -DNML_FREEZE_74 "$@" -c "$file" -o "$obj"
    objects+=("$obj")
  done
  "$cc" -shared "${objects[@]}" -lm -o "$out/$lib.so"
}
for tool in compare rows stride; do
  "$cc" -std=gnu11 -O3 -Wall -Wextra -Werror "tools/lot74/$tool.c" -ldl -lm -o "$out/$tool"
done
build old -DNML_FREEZE_73
build intrinsic -DNML_INTRINSICS74 -DNML_C_BIAS74
build current
if [[ -z "${NML_GUARDS_ONLY:-}" ]]; then build layout -DNML_OLD_ORDER; fi
libs=("$out/old.so" "$out/intrinsic.so" "$out/current.so")
"$out/compare" "${libs[@]}" > "$out/total.csv" 2> >(tee "$out/guards.txt" >&2)
if [[ -n "${NML_GUARDS_ONLY:-}" ]]; then
  nimml_proof_copy 3 "$out/guards.txt" lot74-guards.txt
  exit 0
fi
"$out/rows" "${libs[@]}" > "$out/bias.csv"
"$out/stride" > "$out/stride.csv"
"$out/compare" "$out/layout.so" "$out/intrinsic.so" "$out/current.so" > "$out/order.csv"
python3 -B tools/lot74/check.py "$out" | tee "$out/summary.txt"
for name in total.csv bias.csv order.csv stride.csv guards.txt summary.txt; do
  nimml_proof_copy 3 "$out/$name" "lot74-$name"
done
