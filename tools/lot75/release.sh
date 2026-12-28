#!/usr/bin/env bash
# Real revision comparison. Never switch branches, update submodules or fetch
# from a benchmark. An incomplete history cannot qualify this measurement.
set -euo pipefail
cd "$(dirname "$0")/../.."
threads=${1:-}
seed=${2:-}
[[ "$threads" =~ ^[28]$ && "$seed" =~ ^[0-9]{1,6}$ && $# -le 3 ]] || exit 2
name="lot75-release$threads-$seed"
opt=()
case "${3:-}" in
  "") ;;
  --smoke) name="$name-smoke"; opt+=(--smoke) ;;
  *) exit 2 ;;
esac
out="$PWD/build/ordered-attention/lot75/release"
mkdir -p "$out"
source tools/compiler_cache.sh
nimml_cache_enable release
source tools/omnitest_proof.sh
nimml_proof_init
publish_release() {
  local status=$?
  trap - EXIT
  nimml_proof_status "$name" "$status"
  nimml_proof_provenance
  exit "$status"
}
trap publish_release EXIT
base=034b581048d5ac4de1626b0b7d1cbd757a339eb4
tip="$(git rev-parse --verify HEAD)"
if ! git merge-base --is-ancestor "$base" "$tip"; then
  echo "Missing lot 70 history in this checkout" >&2
  exit 1
fi
# Extract only the sources and project config, with a different Nim cache
# per revision. Reuse unchanged compiler objects across commands.
for rev in "$base" "$tip"; do
  dir="$out/$rev"
  mkdir -p "$dir"
  git archive "$rev" src nim.cfg | tar -xf - -C "$dir"
  cp tools/lot75/model.nim "$dir/model.nim"
  (
    cd "$dir"
    "${NIM:-nim}" c --hints:off --skipUserCfg --skipParentCfg --path:src \
      --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm \
      "--parallelBuild:${NIMML_QA_PARALLEL_BUILD:-4}" --nimcache:cache -o:model model.nim
  )
done
file="$out/$name"
python3 -B tools/lot75/release.py "$threads" "$seed" "$tip" "$file.jsonl" \
  --run "$out" "${opt[@]}" | tee "$file-summary.json"
python3 -B tools/lot75/release.py "$threads" "$seed" "$tip" "$file.jsonl" \
  "${opt[@]}" | cmp - "$file-summary.json"
python3 -B tools/lot75/test_receipts.py release "$file.jsonl"
nimml_proof_copy 3 "$file.jsonl" "$name.jsonl"
nimml_proof_copy 3 "$file-summary.json" "$name-summary.json"
