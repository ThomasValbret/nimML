#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
flags=(-std=c11 -O1 -g -Wall -Wextra -Werror -fno-omit-frame-pointer -fsanitize=address,undefined)
cc "${flags[@]}" -fPIC -shared "$root/tests/support/opencl_mock.c" -o "$tmp/mock.so"
cc "${flags[@]}" "$root/tests/test_opencl_bridge.c" \
  "$root/src/nimml/backend/opencl/bridge.c" -ldl -pthread -o "$tmp/test"
ASAN_OPTIONS=detect_leaks=1 "$tmp/test" "$tmp/mock.so"
cc "${flags[@]}" "$root/tests/test_opencl_adam_bridge.c" \
  "$root/src/nimml/backend/opencl/bridge.c" -ldl -pthread -o "$tmp/test_adam"
ASAN_OPTIONS=detect_leaks=1 "$tmp/test_adam" "$tmp/mock.so"
cc "${flags[@]}" "$root/tests/test_opencl_classification_bridge.c" \
  "$root/src/nimml/backend/opencl/bridge.c" -ldl -pthread -o "$tmp/test_classification"
ASAN_OPTIONS=detect_leaks=1 "$tmp/test_classification" "$tmp/mock.so"
