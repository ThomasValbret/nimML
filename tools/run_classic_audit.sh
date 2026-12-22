#!/usr/bin/env bash
# Keep raw data and provenance; no hardcoded speed threshold.
set -euo pipefail
cd "$(dirname "$0")/.."
out="${1:-build/classic-audit}"
reps="${NIMML_CLASSIC_BENCH_REPS:-5}"
mkdir -p "$out" build
{
  git rev-parse HEAD
  "${NIM:-nim}" --version
  uname -a
  if command -v lscpu >/dev/null; then lscpu; fi
  if command -v cc >/dev/null; then cc --version; fi
  printf 'repetitions=%s\n' "$reps"
} > "$out/provenance.txt"
"${NIM:-nim}" c --hints:off --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/bench_classic_audit tools/bench_classic_audit.nim
printf '%s\n' 'case,rows,cols,nnz,layout,threads,rep,fit_ms,predict_ms,codec_ms,state_hash,pred_hash' > "$out/samples.csv"
printf '%s\n' 'workload,layout,threads,max_rss_kib' > "$out/rss.csv"
for workload in 0 1; do
  for threads in 1 4; do
    for layout in dense csr; do
      if [[ -x /usr/bin/time ]]; then
        /usr/bin/time -f "$workload,$layout,$threads,%M" -a -o "$out/rss.csv" \
          build/bench_classic_audit "$layout" "$threads" "$reps" "$workload" > "$out/sample.tmp"
      else
        build/bench_classic_audit "$layout" "$threads" "$reps" "$workload" > "$out/sample.tmp"
      fi
      tail -n +2 "$out/sample.tmp" >> "$out/samples.csv"
    done
  done
done
rm -f "$out/sample.tmp"
# Hash comparison is a regression signal; the unit tests compare full state.
awk -F, 'NR>1 { k=$1 FS $2 FS $3 FS $4; h=$11 FS $12; if(k in seen && seen[k]!=h){ print "checksum mismatch: " k > "/dev/stderr"; bad=1 }; seen[k]=h; n++ } END { if(n==0||bad) exit 1 }' "$out/samples.csv"
cat "$out/provenance.txt" "$out/samples.csv" "$out/rss.csv"
