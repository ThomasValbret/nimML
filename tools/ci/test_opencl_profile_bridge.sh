#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
flags=(-std=c11 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer)
cc "${flags[@]}" -fPIC -shared "$root/tests/support/opencl_mock.c" -o "$tmp/old.so"
cc "${flags[@]}" -fPIC -shared "$root/tests/support/opencl_profile_mock.c" -o "$tmp/profile.so"
cc "${flags[@]}" "$root/tests/test_opencl_profile_bridge.c" "$root/src/nimml/backend/opencl/bridge.c" -ldl -pthread -lm -o "$tmp/test"
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 "$tmp/test" "$tmp/profile.so" "$tmp/old.so"
