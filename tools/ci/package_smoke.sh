#!/usr/bin/env bash
# Install the checked-out library into a clean Nimble store and compile a
# consumer from a separate directory. Never add the checkout's src to Nim's path.
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
export HOME="$tmp/home"
export XDG_CONFIG_HOME="$tmp/config"
export XDG_CACHE_HOME="$tmp/cache"
export NIMBLE_DIR="$tmp/nimble"
unset NIMBLE_PATH
mkdir -p "$HOME" "$XDG_CONFIG_HOME" "$XDG_CACHE_HOME" "$NIMBLE_DIR" "$tmp/consumer"

nim --version
nimble --version
(
  cd "$root"
  nimble --nimbleDir:"$NIMBLE_DIR" --offline --useSystemNim -y install
)
# Require a physical installed copy, not a nimble develop link into the checkout.
mapfile -t installed < <(find "$NIMBLE_DIR/pkgs2" -type f -name nimml.nim)
[[ "${#installed[@]}" -eq 1 ]]
installed_root=$(dirname "${installed[0]}")
for f in $(cd "$root/src" && find nimml -type f \( -name '*.c' -o -name '*.h' -o -name '*.S' \)); do
  test -f "$installed_root/$f"
  cmp "$root/src/$f" "$installed_root/$f"
done
cp "$root/examples/quickstart.nim" "$tmp/consumer/main.nim"
cd "$tmp/consumer"
nim c -r --skipParentCfg --skipUserCfg --hints:off \
  --nimblePath:"$NIMBLE_DIR/pkgs2" --threads:on --mm:atomicArc \
  -d:release --passC:-O3 --passL:-lm --nimcache:"$tmp/nimcache" \
  -o:"$tmp/consumer/quickstart" main.nim
