#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
profile="${1:-release}"
source tools/compiler_cache.sh
nimml_cache_enable "$profile"
source tools/omnitest_proof.sh
nimml_proof_init
publish_proof() {
  local status=$?
  trap - EXIT
  if [[ "$NIMML_PROOF_LEVEL" -ge 2 ]]; then
    nimml_proof_status typed_norm_logits "$status" || echo "proof status failed" >&2
    nimml_proof_provenance || echo "proof provenance failed" >&2
    sha256sum tests/fixtures/typed_norm_logits.json > "$OMNITEST_PROOF_DIR/2/typed-norm-logits-fixture.sha256"
  fi
  exit "$status"
}
trap publish_proof EXIT
flags=(--hints:off --path:src --threads:on --mm:atomicArc --passL:-lm)
case "$profile" in
  release) flags+=(-d:release --passC:-O3) ;;
  bounds) flags+=(--boundChecks:on --overflowChecks:on --rangeChecks:on) ;;
  scalar) flags+=(-d:release -d:nimmlForceScalar --passC:-O3) ;;
  sanitize)
    flags+=(-d:release --passC:-O1 --passC:-fsanitize=address,undefined
            --passC:-fno-sanitize=null --passL:-fsanitize=address,undefined)
    export ASAN_OPTIONS="${ASAN_OPTIONS:-detect_leaks=0:halt_on_error=1:abort_on_error=1}"
    export UBSAN_OPTIONS="${UBSAN_OPTIONS:-halt_on_error=1:print_stacktrace=1}"
    ;;
  fma)
    flags+=(-d:release --passC:-O3 --passC:-ffp-contract=fast)
    case "$(uname -m)" in
      x86_64|amd64)
        if [[ -r /proc/cpuinfo ]] && grep -qw avx2 /proc/cpuinfo && grep -qw fma /proc/cpuinfo; then
          flags+=(--passC:-mavx2 --passC:-mfma)
          echo "FMA stress: AVX2/FMA enabled"
        else
          echo "FMA stress: baseline only (AVX2/FMA capability not verified)"
        fi ;;
      aarch64|arm64) echo "FMA stress: AArch64 contraction enabled" ;;
      *) echo "FMA stress: baseline only (architecture not specialized)" ;;
    esac ;;
  *) echo "Invalid profile: $profile" >&2; exit 2 ;;
esac
out="build/typed-norm-logits/$profile"
mkdir -p "$out"
python3 tools/typed_norm_logits_oracle.py
"${NIM:-nim}" c "${flags[@]}" "--parallelBuild:${NIMML_QA_PARALLEL_BUILD:-4}" \
  "--nimcache:$out/cache" "-o:$out/test" tests/test_typed_norm_logits.nim
"$out/test" "$out/observations.json" | tee "$out/test.txt"
nimml_proof_copy 3 "$out/test.txt" typed-norm-logits-test.txt
if [[ "$profile" == release ]]; then
  nimml_proof_copy 3 "$out/observations.json" typed-norm-logits-observations.json
fi
