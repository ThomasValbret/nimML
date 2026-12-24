#!/usr/bin/env bash
# Real cold/warm object cache and invalidation contract; no stale PASS reuse.
set -euo pipefail
cd "$(dirname "$0")/.."
source tools/compiler_cache.sh
source tools/omnitest_proof.sh
nimml_proof_init
# Resolve the evidence directory before leaving the checkout.
if [[ "$NIMML_PROOF_LEVEL" -ge 2 ]]; then
  OMNITEST_PROOF_DIR="$(cd "$OMNITEST_PROOF_DIR" && pwd)"
fi
scratch="$(mktemp -d)"
trap 'status=$?; rm -rf -- "$scratch"; nimml_proof_status compile_cache "$status"; exit "$status"' EXIT
cd "$scratch"
export CCACHE_DIR="$scratch/ccache" CCACHE_BASEDIR="$scratch" NIMML_CCACHE_MODE=on
nimml_cache_enable contract
ccache --zero-stats >/dev/null
hits() { ccache --print-stats | awk '$1=="direct_cache_hit" || $1=="preprocessed_cache_hit" {n+=$2} END {print n+0}'; }
misses() { ccache --print-stats | awk '$1=="cache_miss" {n+=$2} END {print n+0}'; }
printf '#define DEP_VALUE 7\n' > dependency.h
printf '#include "dependency.h"\nint dependency(void) { return DEP_VALUE + OFFSET; }\n' > dependency.c
printf '#include <stdio.h>\nint dependency(void); int main(void){printf("%%d\\n",dependency());return 0;}\n' > main.c
start=$(date +%s%N)
gcc -O2 -DOFFSET=0 -c dependency.c -o first.o
cold_ns=$(( $(date +%s%N) - start ))
test "$(misses)" -eq 1
before=$(hits)
start=$(date +%s%N)
gcc -O2 -DOFFSET=0 -c dependency.c -o second.o
warm_ns=$(( $(date +%s%N) - start ))
test "$(hits)" -gt "$before"
gcc main.c second.o -o probe
test "$(./probe)" = 7
before=$(misses)
printf '#define DEP_VALUE 9\n' > dependency.h
gcc -O2 -DOFFSET=0 -c dependency.c -o changed-header.o
test "$(misses)" -gt "$before"
gcc main.c changed-header.o -o probe
test "$(./probe)" = 9
before=$(misses)
gcc -O2 -DOFFSET=2 -c dependency.c -o changed-flag.o
test "$(misses)" -gt "$before"
gcc main.c changed-flag.o -o probe
test "$(./probe)" = 11
before=$(misses)
printf '#include "dependency.h"\nint dependency(void) { return DEP_VALUE + OFFSET + 1; }\n' > dependency.c
gcc -O2 -DOFFSET=2 -c dependency.c -o changed-source.o
test "$(misses)" -gt "$before"
gcc main.c changed-source.o -o probe
test "$(./probe)" = 12

# Rebuild from an empty Nim cache at the same path (no reuse of Nim objects).
# Avoid conflating cache validation with different generated source paths.
printf 'proc dependency*(): int {.noinline.} = 41\n' > dependency.nim
printf 'import dependency\necho dependency() + 1\n' > driver.nim
nim_build() { "${NIM:-nim}" c --hints:off -d:release "--nimcache:$scratch/nimcache" "-o:$scratch/app-$1" driver.nim; }
before=$(hits)
start=$(date +%s%N)
nim_build cold
nim_cold_ns=$(( $(date +%s%N) - start ))
test "$(./app-cold)" = 42
nim_cold_hits=$(( $(hits) - before ))
before=$(hits)
start=$(date +%s%N)
mv nimcache nimcache-cold
nim_build warm
nim_warm_ns=$(( $(date +%s%N) - start ))
test "$(./app-warm)" = 42
nim_warm_hits=$(( $(hits) - before ))
# Nim's standard library must actually hit on the second same-source build.
test "$nim_warm_hits" -gt 0
printf 'proc dependency*(): int {.noinline.} = 50\n' > dependency.nim
mv nimcache nimcache-warm
nim_build changed
test "$(./app-changed)" = 51
{
  printf 'cold_c_ns=%s\nwarm_c_ns=%s\nnim_cold_ns=%s\nnim_warm_ns=%s\nnim_cold_hits=%s\nnim_warm_hits=%s\n' "$cold_ns" "$warm_ns" "$nim_cold_ns" "$nim_warm_ns" "$nim_cold_hits" "$nim_warm_hits"
  nimml_cache_stats
} | tee cache-contract.txt
nimml_proof_copy 2 cache-contract.txt cache-contract.txt
