#!/usr/bin/env bash
# The large Omnitest campaign runs the two effects as separate units.
set -euo pipefail
cd "$(dirname "$0")/../.."
case "${1:-}" in
  bias) grad=0 ;;
  gradient) grad=1 ;;
  lot74) grad= ;;
  *) exit 2 ;;
esac
mode="$1"
compiler=${2:-gcc}
case "$compiler" in gcc|clang) ;; *) exit 2 ;; esac
case "${3:-}" in
  "") unset NML_GUARDS_ONLY ;;
  guards) export NML_GUARDS_ONLY=1 ;;
  *) exit 2 ;;
esac
[[ $# -le 3 ]] || exit 2
[[ "$(uname -sm)" == "Linux x86_64" ]] || { echo "requires Linux x86-64" >&2; exit 77; }
out="build/ordered-attention/lot75/$compiler"
name="lot75-$mode-$compiler"
if [[ -n "${NML_GUARDS_ONLY:-}" ]]; then name="$name-guards"; fi
mkdir -p "$out"
source tools/compiler_cache.sh
nimml_cache_enable release
source tools/omnitest_proof.sh
nimml_proof_init
publish_rows() {
  local status=$?
  trap - EXIT
  nimml_proof_status "$name" "$status"
  nimml_proof_provenance
  exit "$status"
}
trap publish_rows EXIT
cc=$compiler
if [[ $cc == clang ]] && ! command -v clang >/dev/null; then
  for candidate in clang-{23..16}; do
    if command -v "$candidate" >/dev/null; then cc=$candidate; break; fi
  done
  if [[ $cc == clang ]]; then
    echo "SKIP $mode: optional Clang compiler unavailable" | tee "$out/$name-skip.txt"
    nimml_proof_copy 2 "$out/$name-skip.txt" "$name-skip.txt"
    exit 0
  fi
fi
"$cc" --version | awk 'NR==1 {print}' | tee "$out/$name-compiler.txt"
nimml_proof_copy 3 "$out/$name-compiler.txt" "$name-compiler.txt"
if [[ $mode == lot74 ]]; then
  export CC="$cc"
  exec bash tools/lot74/run.sh "${3:-all}"
fi
x=src/nimml/backend/x86
build() {
  local lib="$1" file obj
  local objects=()
  shift
  for file in "$x"/kernels_avx{2,512}.c; do
    obj="$out/$lib-${file##*/}.o"
    "$cc" -O3 -ffp-contract=off -fno-fast-math -fPIC "$@" -c "$file" -o "$obj"
    objects+=("$obj")
  done
  "$cc" -shared "${objects[@]}" -lm -o "$out/$lib.so"
}
build lot74 -DNML_FREEZE_74
build alternate -DNML_ALTERNATE_75
build production
"$cc" -std=gnu11 -O3 -Wall -Wextra -Werror "-DNML_WIDE75=$grad" tools/lot74/rows.c -ldl -o "$out/$name"
file="$out/$name"
"$file" "$out/lot74.so" "$out/alternate.so" "$out/production.so" > "$file.csv" 2> "$file.txt" || {
  status=$?; cat "$file.txt" >&2; exit "$status"
}
cat "$file.txt"
nimml_proof_copy 3 "$file.txt" "$name.txt"
if [[ -z "${NML_GUARDS_ONLY:-}" ]]; then
  python3 -B tools/lot75/rows.py "$mode" "$file.csv" "$file.txt" | tee "$file-summary.json"
  python3 -B tools/lot75/test_receipts.py "$mode" "$file.csv" "$file.txt"
  nimml_proof_copy 3 "$file.csv" "$name.csv"
  nimml_proof_copy 3 "$file-summary.json" "$name-summary.json"
fi
