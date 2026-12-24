#!/usr/bin/env bash
# Cache individual compiler outputs only. Never cache linked binaries or test receipts.
# Source from the repository root before invoking Nim.
nimml_cache_enable() {
  local profile="${1:?profile required}" mode="${NIMML_CCACHE_MODE:-auto}" exe wrapper compiler
  [[ "$profile" =~ ^[a-zA-Z0-9_-]+$ ]] || return 2
  case "$mode" in
    off) export CCACHE_DISABLE=1; echo "nimml ccache: off"; return 0 ;;
    auto|on) ;;
    *) echo "Invalid NIMML_CCACHE_MODE: $mode" >&2; return 2 ;;
  esac
  if ! exe="$(command -v ccache)"; then
    echo "nimml ccache: unavailable (install ccache to reuse C objects)" >&2
    [[ "$mode" == auto ]]; return
  fi
  exe="$(readlink -f "$exe")"
  export CCACHE_DIR="${CCACHE_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/nimml/ccache/$(uname -m)/$profile}"
  export CCACHE_BASEDIR="${CCACHE_BASEDIR:-$PWD}"
  export CCACHE_COMPILERCHECK=content
  export CCACHE_MAXSIZE="${CCACHE_MAXSIZE:-512M}"
  # Do not relax source/header/compiler/option validation.
  export CCACHE_SLOPPINESS=
  unset CCACHE_DISABLE
  wrapper="$PWD/build/.nimml-ccache-bin"
  mkdir -p "$wrapper" "$CCACHE_DIR"
  for compiler in gcc g++ cc c++ clang clang++; do
    if command -v "$compiler" >/dev/null; then
      ln -sfn "$exe" "$wrapper/$compiler"
    fi
  done
  case ":$PATH:" in *":$wrapper:"*) ;; *) export PATH="$wrapper:$PATH" ;; esac
  echo "nimml ccache: enabled (profile=$profile)"
}
nimml_cache_stats() {
  # Only machine-readable counters; no host paths or environment in evidence.
  if [[ "${CCACHE_DISABLE:-}" != 1 && -n "${CCACHE_DIR:-}" ]] && command -v ccache >/dev/null; then
    ccache --print-stats | awk '$1 ~ /^(direct_cache_hit|preprocessed_cache_hit|cache_miss|local_storage_hit|local_storage_miss|cache_size_kibibyte)$/ && $2 ~ /^[0-9]+$/'
  fi
}
