#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source tools/compiler_cache.sh
nimml_cache_enable release
source tools/omnitest_proof.sh
nimml_proof_init
out=build/ordered-attention/bench
mkdir -p "$out"
if [[ "${1:-}" == lot60-trace ]]; then
  # Generate fresh observations in the same command; never analyze a
  # stale cache after a failed qualification. This replaces the separate
  # release Transformer campaign command, so no duplicated build.
  bash tools/run_typed_transformer.sh release
  obs=build/typed-transformer/release/observations.json
  test -s "$obs"
  python3 tools/ordered_attention_bench_report.py "$obs" "$out/lot60-stage-trace.json" --stage-trace
  python3 tools/ordered_attention_bench_report.py "$obs" "$out/lot60-bias-trace.json" --bias-trace
  nimml_proof_copy 3 "$out/lot60-stage-trace.json" lot60-stage-trace.json
  nimml_proof_copy 3 "$out/lot60-bias-trace.json" lot60-bias-trace.json
  exit 0
fi
"${NIM:-nim}" c --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm \
  "--parallelBuild:${NIMML_QA_PARALLEL_BUILD:-4}" "--nimcache:$out/cache" "-o:$out/bench" tools/bench_ordered_attention.nim
case "${1:-forward}" in
  forward)
    "$out/bench" | tee "$out/samples.csv"
    python3 tools/ordered_attention_bench_report.py "$out/samples.csv" "$out/summary.json"
    nimml_proof_copy 3 "$out/samples.csv" ordered-attention-cpu.csv
    nimml_proof_copy 3 "$out/summary.json" ordered-attention-summary.json ;;
  backward)
    "$out/bench" --backward | tee "$out/backward.csv"
    python3 tools/ordered_attention_bench_report.py "$out/backward.csv" "$out/backward-summary.json" --backward
    nimml_proof_copy 3 "$out/backward.csv" ordered-attention-backward-cpu.csv
    nimml_proof_copy 3 "$out/backward-summary.json" ordered-attention-backward-summary.json ;;
  lot56)
    "$out/bench" --lot56 | tee "$out/lot56.csv"
    python3 tools/ordered_attention_bench_report.py "$out/lot56.csv" "$out/lot56-summary.json" --lot56
    nimml_proof_copy 3 "$out/lot56.csv" lot56-cpu.csv
    nimml_proof_copy 3 "$out/lot56-summary.json" lot56-cpu-summary.json ;;
  lot57)
    "$out/bench" --lot57 | tee "$out/lot57.csv"
    python3 tools/ordered_attention_bench_report.py "$out/lot57.csv" "$out/lot57-summary.json" --lot57
    nimml_proof_copy 3 "$out/lot57.csv" lot57-cpu.csv
    nimml_proof_copy 3 "$out/lot57-summary.json" lot57-cpu-summary.json
    "$out/bench" --lm57 | tee "$out/lot57-lm.csv"
    python3 tools/ordered_attention_bench_report.py "$out/lot57-lm.csv" "$out/lot57-lm-summary.json" --lm57
    nimml_proof_copy 3 "$out/lot57-lm.csv" lot57-lm.csv
    nimml_proof_copy 3 "$out/lot57-lm-summary.json" lot57-lm-summary.json ;;
  lot58)
    "$out/bench" --lot58 | tee "$out/lot58.csv"
    python3 tools/ordered_attention_bench_report.py "$out/lot58.csv" "$out/lot58-summary.json" --lot58
    nimml_proof_copy 3 "$out/lot58.csv" lot58-cpu.csv
    nimml_proof_copy 3 "$out/lot58-summary.json" lot58-cpu-summary.json ;;
  lot59)
    "$out/bench" --lot59 | tee "$out/lot59.csv"
    python3 tools/ordered_attention_bench_report.py "$out/lot59.csv" "$out/lot59-summary.json" --lot59
    nimml_proof_copy 3 "$out/lot59.csv" lot59-cpu.csv
    nimml_proof_copy 3 "$out/lot59-summary.json" lot59-cpu-summary.json ;;
  lot61)
    "$out/bench" --lot61 | tee "$out/lot61.csv"
    nimml_proof_copy 3 "$out/lot61.csv" lot61-cpu.csv
    python3 tools/ordered_attention_bench_report.py "$out/lot61.csv" "$out/lot61-summary.json" --lot61
    nimml_proof_copy 3 "$out/lot61-summary.json" lot61-cpu-summary.json ;;
  lot60)
    "$out/bench" --lot60 | tee "$out/lot60.csv"
    nimml_proof_copy 3 "$out/lot60.csv" lot60-cpu.csv
    python3 tools/ordered_attention_bench_report.py "$out/lot60.csv" "$out/lot60-summary.json" --lot60
    nimml_proof_copy 3 "$out/lot60-summary.json" lot60-cpu-summary.json ;;
  *) echo "Invalid benchmark mode" >&2; exit 2 ;;
esac
