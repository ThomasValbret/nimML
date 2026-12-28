#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source tools/compiler_cache.sh
nimml_cache_enable release
source tools/omnitest_proof.sh
nimml_proof_init
out=build/ordered-attention/bench
mkdir -p "$out"
case "${1:-}" in
  lot64-raw|lot64-norm|lot64-lm|lot64-tuner|lot65-small|lot65-decode|lot66-norm|lot66-decode|lot67-norm|lot67-lm|lot67-profile|lot68-gemv|lot68-lm|lot68-profile|lot69-gemv|lot69-lm|lot69-profile|lot70-micro|lot70-stability|lot70-long)
    publish_lot64_proof() {
      local status=$?
      trap - EXIT
      if [[ "$NIMML_PROOF_LEVEL" -ge 2 ]]; then
        nimml_proof_status "$1" "$status" || echo "proof status failed" >&2
        nimml_proof_provenance || echo "proof provenance failed" >&2
      fi
      exit "$status"
    }
    trap 'publish_lot64_proof "${1:-lot64}"' EXIT ;;
esac
if [[ "${1:-}" =~ ^lot70-(micro|stability|long)$ ]]; then
  mode="$1"
  seed="${2:-17}"
  [[ "$seed" =~ ^[0-9]{1,6}$ ]]
  file="$out/$mode-$seed"
  exe="$out/gemv70"
  "${NIM:-nim}" c --hints:off --path:src --threads:on --mm:atomicArc -d:release \
    -d:nimmlLot70Bench --passC:-O3 --passL:-lm "--parallelBuild:${NIMML_QA_PARALLEL_BUILD:-4}" \
    "--nimcache:$out/cache70" "-o:$exe" tools/bench_ordered_attention.nim
  "$exe" --lot70-backends > "$file-backends.txt"
  mapfile -t backends < "$file-backends.txt"
  [[ "${backends[0]}" == backendAuto ]]
  nimml_proof_copy 3 "$file-backends.txt" "$mode-$seed-backends.txt"
  if [[ "$mode" == lot70-micro ]]; then
    echo 'seed,dtype,threads,backend,k,n,accurate,arm,rep,position,iters,elapsed_ns,isa,native_cells,scalar_cells,small_cells,kv64_cells,tile_tasks,schedule,limit,completed,trials' > "$file.csv"
    budgets=(1 2 4 8)
    if (( 10#$seed % 4 >= 2 )); then budgets=(8 4 2 1); fi
    for budget in "${budgets[@]}"; do
      "$exe" --lot70-micro "$seed" "$budget" >> "$file.csv"
    done
    "$exe" --lot70-pool "$seed" > "$out/lot70-pool-$seed.csv"
    python3 tools/ordered_attention_bench_report.py "$out/lot70-pool-$seed.csv" "$out/lot70-pool-$seed-summary.json" --lot69-pool
    nimml_proof_copy 3 "$out/lot70-pool-$seed.csv" "lot70-pool-$seed-cpu.csv"
    nimml_proof_copy 3 "$out/lot70-pool-$seed-summary.json" "lot70-pool-$seed-cpu-summary.json"
  else
    echo 'seed,dtype,width,accurate,prefill_threads,decode_threads,prefix,tokens,backend,restart,rep,position,arm,policy,prefill_ns,first_ns,next19_ns,tail_ns,prefill_allocs,decode_allocs,first,twentieth,last' > "$file.csv"
    if [[ "$mode" == lot70-stability ]]; then
      for restart in 0 1 2; do
        for be in "${backends[@]}"; do
          for prefix in 8 32; do
            echo "$mode seed=$seed restart=$restart backend=$be prefix=$prefix"
            "$exe" --lot70-session "$seed" 512 f32 1 2 2 "$prefix" 24 "$be" "$restart" >> "$file.csv"
            "$exe" --lot70-session "$seed" 512 f64 0 2 2 "$prefix" 24 "$be" "$restart" >> "$file.csv"
          done
        done
      done
    else
      # Invert phase-budget order between seeds. Each process owns its pool.
      pairs=(1/1 2/2 4/4 8/2 8/4 8/8)
      if (( 10#$seed % 4 >= 2 )); then pairs=(8/8 8/4 8/2 4/4 2/2 1/1); fi
      for width in 128 256 512 768; do
        for dtype in f32 f64; do
          for accurate in 0 1; do
            echo "$mode seed=$seed d=$width $dtype accurate=$accurate"
            for pair in "${pairs[@]}"; do
              "$exe" --lot70-session "$seed" "$width" "$dtype" "$accurate" \
                "${pair%/*}" "${pair#*/}" 32 96 backendAuto 0 >> "$file.csv"
            done
          done
        done
      done
    fi
  fi
  nimml_proof_copy 3 "$file.csv" "$mode-$seed-cpu.csv"
  python3 tools/ordered_attention_bench_report.py "$file.csv" "$file-summary.json" "--$mode" "$file-backends.txt" "$seed"
  nimml_proof_copy 3 "$file-summary.json" "$mode-$seed-cpu-summary.json"
  echo "$mode seed=$seed rows=$(( $(wc -l < "$file.csv") - 1 ))"
  exit 0
fi
if [[ "${1:-}" == lot64-raw ]]; then
  bash tools/run_typed_norm_logits.sh release
  obs=build/typed-norm-logits/release/observations.json.norm64.json
  python3 tools/ordered_attention_bench_report.py "$obs" "$out/lot64-norm-summary.json" --lot64-raw
  nimml_proof_copy 3 "$obs" lot64-norm-observations.json
  nimml_proof_copy 3 "$out/lot64-norm-summary.json" lot64-norm-summary.json
  exit 0
fi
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
if [[ "${1:-}" == lot62-trace || "${1:-}" == lot63-trace || "${1:-}" == lot64-trace || "${1:-}" == lot69-trace ]]; then
  lot="${1%-trace}"
  precision=lot64-lm
  if [[ "$lot" == lot69 ]]; then lot=lot64; precision=lot69-loss; fi
  trace_flags=(-d:nimmlOperatorTrace)
  operator_mode=--operator-trace
  if [[ "$lot" == lot63 || "$lot" == lot64 ]]; then
    trace_flags+=(-d:nimmlOperatorTrace63)
    operator_mode=--lot63-operator-trace
  fi
  if [[ "$lot" == lot64 ]]; then trace_flags+=(-d:nimmlOperatorTrace64); fi
  # The diagnostic build qualifies the same Transformer suite and produces
  # the historical stage/bias reports plus local operator evidence.
  publish_trace_proof() {
    local status=$?
    trap - EXIT
    if [[ "$NIMML_PROOF_LEVEL" -ge 2 ]]; then
      nimml_proof_status typed_transformer "$status" || echo "proof status failed" >&2
      nimml_proof_provenance || echo "proof provenance failed" >&2
      sha256sum tests/fixtures/typed_transformer.json > "$OMNITEST_PROOF_DIR/2/typed-transformer-fixture.sha256"
    fi
    exit "$status"
  }
  trap publish_trace_proof EXIT
  trace=build/typed-transformer/operator-trace
  if [[ "$lot" == lot63 || "$lot" == lot64 ]]; then trace=build/typed-transformer/operator-trace63; fi
  mkdir -p "$trace"
  python3 tools/typed_transformer_oracle.py
  "${NIM:-nim}" c --hints:off --path:src --threads:on --mm:atomicArc -d:release "${trace_flags[@]}" \
    --passC:-O3 --passL:-lm "--parallelBuild:${NIMML_QA_PARALLEL_BUILD:-4}" \
    "--nimcache:$trace/cache" "-o:$trace/test" tests/test_typed_transformer.nim
  obs="$trace/observations.json"
  "$trace/test" "$obs" | tee "$trace/test.txt"
  test -s "$obs" && test -s "$obs.operators.json"
  python3 tools/ordered_attention_bench_report.py "$obs" "$out/$lot-stage-trace.json" --stage-trace
  python3 tools/ordered_attention_bench_report.py "$obs" "$out/$lot-bias-trace.json" --bias-trace
  python3 tools/ordered_attention_bench_report.py "$obs.operators.json" "$out/$lot-operator-trace.json" "$operator_mode"
  nimml_proof_copy 3 "$trace/test.txt" typed-transformer-test.txt
  nimml_proof_copy 3 "$obs" typed-transformer-observations.json
  nimml_proof_copy 3 "$obs.operators.json" "$lot-operator-observations.json"
  if [[ "$lot" == lot63 || "$lot" == lot64 ]]; then
    test -s "$obs.forward.json"
    python3 tools/ordered_attention_bench_report.py "$obs.forward.json" "$out/lot63-forward-prototype.json" --lot63-forward-prototype
    nimml_proof_copy 3 "$obs.forward.json" lot63-forward-observations.json
    nimml_proof_copy 3 "$out/lot63-forward-prototype.json" lot63-forward-prototype.json
  fi
  if [[ "$lot" == lot64 ]]; then
    python3 tools/ordered_attention_bench_report.py "$obs" "$out/$precision-precision.json" "--$precision"
    python3 tools/ordered_attention_bench_report.py "$obs.stages64.json" "$out/lot64-attention-stages.json" --lot64-stages
    for side in norm64 sites64 stages64; do
      nimml_proof_copy 3 "$obs.$side.json" "lot64-$side-observations.json"
    done
    nimml_proof_copy 3 "$out/$precision-precision.json" "$precision-precision.json"
    nimml_proof_copy 3 "$out/lot64-attention-stages.json" lot64-attention-stages.json
  fi
  for kind in stage bias operator; do
    nimml_proof_copy 3 "$out/$lot-$kind-trace.json" "$lot-$kind-trace.json"
  done
  exit 0
fi
if [[ "${1:-}" =~ ^lot6[89]-(gemv|lm|profile)$ ]]; then
  mode="$1"
  seed="${2:-17}"
  [[ "$seed" =~ ^[0-9]{1,6}$ ]]
  label="$mode-$seed"
  flags=()
  prefix=
  if [[ "$mode" == *-profile ]]; then
    flags=(-d:nimmlForwardProfile)
    prefix=profile-
  fi
  exe="$out/${prefix}bench"
  "${NIM:-nim}" c --hints:off --path:src --threads:on --mm:atomicArc -d:release "${flags[@]}" --passC:-O3 --passL:-lm \
    "--parallelBuild:${NIMML_QA_PARALLEL_BUILD:-4}" "--nimcache:$out/${prefix}cache" "-o:$exe" tools/bench_ordered_attention.nim
  report_gemv() {
    local kind="$1" file="$out/$1-$seed"
    nimml_proof_copy 3 "$file.csv" "$kind-$seed-cpu.csv"
    python3 tools/ordered_attention_bench_report.py "$file.csv" "$file-summary.json" "--$kind"
    nimml_proof_copy 3 "$file-summary.json" "$kind-$seed-cpu-summary.json"
    echo "$kind seed=$seed rows=$(( $(wc -l < "$file.csv") - 1 ))"
  }
  if [[ "$mode" == lot69-gemv ]]; then
    "$exe" --lot68-pool "$seed" > "$out/lot69-pool-$seed.csv"
    report_gemv lot69-pool
    : > "$out/$label.csv"
    budgets=(1 2 4 8)
    if (( 10#$seed % 4 >= 2 )); then budgets=(8 4 2 1); fi
    # Fresh process per budget to keep the workload within the tuning cache.
    for budget in "${budgets[@]}"; do
      "$exe" --lot69-gemv "$seed" "$budget" > "$out/$label-part.csv"
      if [[ ! -s "$out/$label.csv" ]]; then
        head -1 "$out/$label-part.csv" >> "$out/$label.csv"
      fi
      tail -n +2 "$out/$label-part.csv" >> "$out/$label.csv"
    done
  elif [[ "$mode" == lot68-gemv ]]; then
    "$exe" --lot68-pool "$seed" > "$out/lot68-pool-$seed.csv"
    report_gemv lot68-pool
    "$exe" --lot68-gemv "$seed" > "$out/$label.csv"
  else
    # Fresh process per shape/product family bounds tuner occupancy. Compile
    # once, and never append to a previous run's unvalidated CSV.
    : > "$out/$label.csv"
    for width in 128 256 512 768; do
      for accurate in 0 1; do
        echo "$mode seed=$seed d=$width accurate=$accurate"
        "$exe" "--$mode" "$seed" "$width" "$accurate" > "$out/$label-part.csv"
        if [[ ! -s "$out/$label.csv" ]]; then
          head -1 "$out/$label-part.csv" >> "$out/$label.csv"
        fi
        tail -n +2 "$out/$label-part.csv" >> "$out/$label.csv"
      done
    done
  fi
  report_gemv "$mode"
  exit 0
fi
# Keep instrumentation out of the binary used for latency comparisons.
if [[ "${1:-}" == lot67-profile ]]; then
  seed="${2:-17}"
  [[ "$seed" =~ ^[0-9]{1,6}$ ]]
  label="lot67-profile-$seed"
  "${NIM:-nim}" c --hints:off --path:src --threads:on --mm:atomicArc -d:release -d:nimmlForwardProfile --passC:-O3 --passL:-lm \
    "--parallelBuild:${NIMML_QA_PARALLEL_BUILD:-4}" "--nimcache:$out/profile-cache" "-o:$out/profile-bench" tools/bench_ordered_attention.nim
  "$out/profile-bench" --lot67-profile "$seed" | tee "$out/$label.csv"
  nimml_proof_copy 3 "$out/$label.csv" "$label-cpu.csv"
  python3 tools/ordered_attention_bench_report.py "$out/$label.csv" "$out/$label-summary.json" --lot67-profile
  nimml_proof_copy 3 "$out/$label-summary.json" "$label-cpu-summary.json"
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
  lot62-f32|lot62-f64|lot63-f32|lot63-f64|lot63-forward)
    mode="$1"
    "$out/bench" "--$mode" | tee "$out/$mode.csv"
    nimml_proof_copy 3 "$out/$mode.csv" "$mode-cpu.csv"
    python3 tools/ordered_attention_bench_report.py "$out/$mode.csv" "$out/$mode-summary.json" "--$mode"
    nimml_proof_copy 3 "$out/$mode-summary.json" "$mode-cpu-summary.json" ;;
  lot65-small|lot65-decode|lot66-norm|lot66-decode|lot67-norm|lot67-lm)
    mode="$1"
    seed="${2:-17}"
    [[ "$seed" =~ ^[0-9]{1,6}$ ]]
    label="$mode-$seed"
    "$out/bench" "--$mode" "$seed" | tee "$out/$label.csv"
    # Preserve the raw benchmark even if the independent reporter rejects it.
    nimml_proof_copy 3 "$out/$label.csv" "$label-cpu.csv"
    python3 tools/ordered_attention_bench_report.py "$out/$label.csv" "$out/$label-summary.json" "--$mode"
    nimml_proof_copy 3 "$out/$label-summary.json" "$label-cpu-summary.json" ;;
  lot64-norm|lot64-lm|lot64-tuner)
    mode="$1"
    if [[ "$mode" == lot64-tuner ]]; then
      seed="${2:-17}"
      [[ "$seed" =~ ^[0-9]{1,6}$ ]]
      label="$mode-$seed"
      "$out/bench" --lot64-tuner "$seed" | tee "$out/$label.csv"
      report=tuner
    else
      label="$mode"
      "$out/bench" "--$mode" | tee "$out/$label.csv"
      report="${mode#lot64-}-bench"
    fi
    python3 tools/ordered_attention_bench_report.py "$out/$label.csv" "$out/$label-summary.json" "--lot64-$report"
    nimml_proof_copy 3 "$out/$label.csv" "$label-cpu.csv"
    nimml_proof_copy 3 "$out/$label-summary.json" "$label-cpu-summary.json" ;;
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
