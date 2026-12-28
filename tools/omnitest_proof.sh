#!/usr/bin/env bash
# Explicit public evidence only; never archive the checkout or raw logs.
# Source after cd to the tested repository. With depth 1 this is a no-op.
nimml_proof_init() {
  NIMML_PROOF_LEVEL=0
  if [[ -n ${OMNITEST_PROOF_DIR:-} && ${OMNITEST_PROOF_DEPTH:-} =~ ^[23]$ ]]; then
    NIMML_PROOF_LEVEL="$OMNITEST_PROOF_DEPTH"
    mkdir -p -- "$OMNITEST_PROOF_DIR/2"
    if [[ "$NIMML_PROOF_LEVEL" == 3 ]]; then
      mkdir -p -- "$OMNITEST_PROOF_DIR/3"
    fi
  fi
}
nimml_proof_copy() {
  local level="$1" source="$2" name="$3"
  [[ "$NIMML_PROOF_LEVEL" -ge "$level" ]] || return 0
  [[ "$name" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ && -f "$source" && ! -L "$source" ]] || return 1
  cp -- "$source" "$OMNITEST_PROOF_DIR/$level/$name"
}
nimml_proof_status() {
  local kind="$1" status="$2"
  [[ "$NIMML_PROOF_LEVEL" -ge 2 ]] || return 0
  # The caller supplies fixed kind names and an actual shell exit status.
  printf '{"schema":1,"kind":"%s","exit_code":%d}\n' "$kind" "$status" > "$OMNITEST_PROOF_DIR/2/status.json"
}
nimml_proof_provenance() {
  [[ "$NIMML_PROOF_LEVEL" -ge 3 ]] || return 0
  # Deliberately omit hostname, environment, paths, credentials and raw lscpu.
  {
    if declare -F nimml_cache_stats >/dev/null; then
      nimml_cache_stats || echo "cache stats unavailable" >&2
    fi
    printf 'source_sha='; git rev-parse HEAD
    printf 'architecture='; uname -m
    printf 'os='; uname -s
    # Containers can have the binary but no CPU topology mounted in sysfs.
    # Keep compiler provenance and never infer physical cores from affinity.
    local cpu
    if command -v lscpu >/dev/null && cpu=$(LC_ALL=C lscpu 2>/dev/null); then
      awk -F: '/^(Model name|CPU\(s\)|Thread\(s\) per core|Core\(s\) per socket|Socket\(s\)):/ { print }' <<<"$cpu"
    elif [[ -r /proc/cpuinfo ]]; then
      awk -F: '/^model name[[:space:]]*:/ { print "Model name:" $2; exit }' /proc/cpuinfo
      if command -v nproc >/dev/null; then printf 'Available CPUs: %s\n' "$(nproc)"; fi
    fi
    "${NIM:-nim}" --version | awk '/^Nim Compiler Version |^git hash: |^active boot switches: /'
    if command -v cc >/dev/null; then cc --version | awk 'NR==1 {print}'; fi
  } > "$OMNITEST_PROOF_DIR/3/provenance.txt"
}
