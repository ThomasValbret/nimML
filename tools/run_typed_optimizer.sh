#!/usr/bin/env bash
# Targeted exact-source typed optimizer and legacy sentinels.
set -euo pipefail
cd "$(dirname "$0")/.."
profile="${1:-release}"
source tools/compiler_cache.sh
cache_profile="$profile"
[[ "$profile" == legacy ]] && cache_profile=release
nimml_cache_enable "$cache_profile"
source tools/omnitest_proof.sh
nimml_proof_init
publish_proof() {
  local status=$?
  trap - EXIT
  if [[ "$NIMML_PROOF_LEVEL" -ge 2 ]]; then
    nimml_proof_status typed_optimizer "$status" || echo "proof status failed" >&2
    nimml_proof_provenance || echo "proof provenance failed" >&2
    sha256sum tests/fixtures/typed_optimizer.json > "$OMNITEST_PROOF_DIR/2/typed_optimizer-fixture.sha256"
  fi
  exit "$status"
}
trap publish_proof EXIT
flags=(--hints:off --path:src --threads:on --mm:atomicArc --passL:-lm)
cases=(test_typed_optimizer)
case "$profile" in
  release) flags+=(-d:release --passC:-O3) ;;
  scalar) flags+=(-d:release -d:nimmlForceScalar --passC:-O3) ;;
  fma)
    # Stress compiler contraction without requiring unsupported instructions.
    flags+=(-d:release --passC:-O3 --passC:-ffp-contract=fast)
    case "$(uname -m)" in
      x86_64|amd64)
        if [[ -r /proc/cpuinfo ]] && grep -qw avx2 /proc/cpuinfo && grep -qw fma /proc/cpuinfo; then
          flags+=(--passC:-mavx2 --passC:-mfma)
          echo "FMA stress: AVX2/FMA enabled"
        else
          echo "FMA stress: baseline only (AVX2/FMA capability not verified)"
        fi
        ;;
      aarch64|arm64) echo "FMA stress: AArch64 contraction enabled" ;;
      *) echo "FMA stress: baseline only (architecture not specialized)" ;;
    esac
    ;;
  bounds) flags+=(--boundChecks:on --overflowChecks:on --rangeChecks:on) ;;
  sanitize)
    flags+=(-d:release --passC:-O1 --passC:-fsanitize=address,undefined
            --passC:-fno-sanitize=null --passL:-fsanitize=address,undefined)
    export ASAN_OPTIONS="${ASAN_OPTIONS:-detect_leaks=0:halt_on_error=1:abort_on_error=1}"
    export UBSAN_OPTIONS="${UBSAN_OPTIONS:-halt_on_error=1:print_stacktrace=1}"
    ;;
  legacy)
    flags+=(-d:release --passC:-O3)
    cases=(test_parameter_accum test_checkpoint_resume test_autograd_parallel)
    ;;
  *) echo "Invalid profile: $profile" >&2; exit 2 ;;
esac
out="build/typed_optimizer/$profile"
mkdir -p "$out"
python3 tools/typed_optimizer_oracle.py
for case in "${cases[@]}"; do
  "${NIM:-nim}" c "${flags[@]}" "--parallelBuild:${NIMML_QA_PARALLEL_BUILD:-4}" \
    "--nimcache:$out/cache/$case" "-o:$out/$case" "tests/$case.nim"
  "$out/$case" | tee "$out/$case.txt"
  nimml_proof_copy 3 "$out/$case.txt" "$case.txt"
done
