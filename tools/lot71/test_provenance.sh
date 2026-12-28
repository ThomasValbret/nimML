#!/usr/bin/env bash
# The measurement must keep its status and compiler metadata even if sysfs
# is missing. Mock only lscpu to cover success and partial output on error.
set -euo pipefail
cd "$(dirname "$0")/../.."
source tools/omnitest_proof.sh
work="$(mktemp -d)"
trap 'rm -rf -- "$work"' EXIT
export OMNITEST_PROOF_DIR="$work" OMNITEST_PROOF_DEPTH=3
nimml_proof_init
lscpu() {
  printf 'Model name: synthetic\nCPU(s): 4\nOther field: redacted\n'
  return "$probe_status"
}
file="$work/3/provenance.txt"
for probe_status in 0 1; do
  nimml_proof_provenance
  grep -Fxq "source_sha=$(git rev-parse HEAD)" "$file"
  grep -q '^Nim Compiler Version' "$file"
  if grep -Fq 'redacted' "$file"; then exit 1; fi
  if ((probe_status == 0)); then
    grep -Fxq 'Model name: synthetic' "$file"
    grep -Fxq 'CPU(s): 4' "$file"
  else
    if grep -Fq 'synthetic' "$file"; then exit 1; fi
  fi
done
echo 'PASS proof metadata with valid and unavailable CPU topology'
