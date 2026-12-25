#!/usr/bin/env bash
# The official build at the exact v2.4.0 source commit, not a moving nightly.
# Release asset digests from the nim-lang/nightlies GitHub release API.
set -euo pipefail

readonly version=2.4.0
readonly commit=14991af742d0833503741fd9a0918133d1bcf8a4
readonly primary_digest=23c1c83d9031c498a2b3ad0bce153b8905710d04eb5922cf8ebd8f9d12125743
readonly fallback_digest=fce2aa5b986a8806574b988fdd3ec1dbf19487683989f30af53b60c430f93bcd
readonly release_base=https://github.com/nim-lang/nightlies/releases/download
readonly asset=nim-2.4.0-linux_x64.tar.xz
readonly primary="$release_base/2026-10-28-version-2-4-$commit/$asset"
readonly fallback="$release_base/2026-10-28-devel-$commit/$asset"

fail() { printf 'Nim toolchain: %s\n' "$*" >&2; exit 1; }

[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] ||
  fail 'requires a Linux x86_64 runner'

# Check the bytes, not just the filename or the transport's HTTP status.
verified() {
  local sum
  [[ -f "$1" ]] || return 1
  sum=$(sha256sum -- "$1") || return 1
  sum=${sum%% *}
  [[ "$sum" == "$primary_digest" || "$sum" == "$fallback_digest" ]]
}

fetch() (
  local archive=$1 url digest sum
  if verified "$archive"; then
    echo "Nim toolchain: checked cached archive"
    return 0
  fi
  mkdir -p "$(dirname "$archive")"
  if [[ -e "$archive" ]]; then
    echo "Nim toolchain: rejecting corrupt cached archive" >&2
    rm -f -- "$archive"
  fi
  local tmp
  tmp=$(mktemp "${archive}.partial.XXXXXX")
  trap 'rm -f -- "$tmp"' EXIT
  # Each mirror is pinned to the same source commit; different build bytes
  # have separate immutable digests.
  for url in "$primary" "$fallback"; do
    if [[ "$url" == "$primary" ]]; then digest=$primary_digest
    else digest=$fallback_digest; fi
    if curl --fail --location --silent --show-error --retry 2 --retry-all-errors \
        --connect-timeout 10 --max-time 60 --retry-max-time 90 \
        --proto '=https' --proto-redir '=https' --output "$tmp" "$url"; then
      sum=$(sha256sum -- "$tmp")
      if [[ "${sum%% *}" == "$digest" ]]; then
        mv -f -- "$tmp" "$archive"
        trap - EXIT
        echo "Nim toolchain: verified $url"
        return 0
      fi
      echo "Nim toolchain: checksum mismatch for $url" >&2
    else
      echo "Nim toolchain: download failed for $url" >&2
    fi
    # Discard partial/bad content before switching mirrors.
    : > "$tmp"
  done
  rm -f -- "$tmp"
  trap - EXIT
  fail 'no verified official Nim 2.4.0 archive available'
)

install_archive() (
  local archive=$1 destination=$2 smoke=$3 stage version_output
  verified "$archive" || fail 'archive missing or SHA-256 mismatch'
  [[ ! -e "$destination" && ! -L "$destination" ]] ||
    fail "destination already exists: $destination"
  mkdir -p "$(dirname "$destination")"
  stage=$(mktemp -d "$(dirname "$destination")/.nimml-nim.XXXXXX")
  trap 'rm -rf -- "$stage"' EXIT
  if ! tar --extract --xz --file "$archive" --directory "$stage" \
      --strip-components=1 --no-same-owner --no-same-permissions; then
    rm -rf -- "$stage"; trap - EXIT
    fail 'verified archive could not be extracted'
  fi
  if [[ ! -x "$stage/bin/nim" || ! -f "$stage/lib/system.nim" ||
        ! -f "$stage/config/nim.cfg" ]]; then
    rm -rf -- "$stage"; trap - EXIT
    fail 'compiler, standard library or configuration missing'
  fi
  if ! version_output=$("$stage/bin/nim" --version) ||
      ! grep -Fxq "Nim Compiler Version $version [Linux: amd64]" <<<"$version_output" ||
      ! grep -Fxq "git hash: $commit" <<<"$version_output"; then
    rm -rf -- "$stage"; trap - EXIT
    fail 'unexpected compiler version or source commit'
  fi
  if [[ "$smoke" == smoke ]]; then
    # Compile outside the repository so project/user configuration cannot
    # hide a defective compiler or standard library.
    mkdir "$stage/.smoke"
    printf 'import std/strutils\necho "nimml".toUpperAscii\n' > "$stage/.smoke/smoke.nim"
    if ! "$stage/bin/nim" c --skipUserCfg --skipParentCfg --hints:off \
          --nimcache:"$stage/.smoke/cache" -o:"$stage/.smoke/smoke" "$stage/.smoke/smoke.nim" ||
        [[ "$("$stage/.smoke/smoke")" != NIMML ]]; then
      rm -rf -- "$stage"; trap - EXIT
      fail 'native compiler smoke test failed'
    fi
    rm -rf -- "$stage/.smoke"
  fi
  # Publish only a complete, validated distribution.
  mv -T -- "$stage" "$destination"
  trap - EXIT
  printf '%s\n' "$version_output"
)

case "${1:-}" in
  fetch)
    [[ $# == 2 ]] || fail 'usage: fetch ARCHIVE'
    fetch "$2"
    ;;
  install)
    [[ $# == 3 || ( $# == 4 && "$4" == smoke ) ]] ||
      fail 'usage: install ARCHIVE DESTINATION [smoke]'
    install_archive "$2" "$3" "${4:-}"
    ;;
  *) fail 'expected fetch or install' ;;
esac
