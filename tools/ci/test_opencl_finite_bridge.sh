#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
flags=(-std=c11 -O1 -g -Wall -Wextra -Werror -fno-omit-frame-pointer -fsanitize=address,undefined)
cc "${flags[@]}" -fPIC -shared "$root/tests/support/opencl_finite_mock.c" -o "$tmp/mock.so"
cc "${flags[@]}" "$root/tests/test_opencl_finite_bridge.c" "$root/src/nimml/backend/opencl/bridge.c" -ldl -pthread -o "$tmp/test"
ASAN_OPTIONS=detect_leaks=1 "$tmp/test" "$tmp/mock.so"
cc "${flags[@]}" -fPIC -shared "$root/tests/support/opencl_finite_read_mock.c" -o "$tmp/read-mock.so"
cc "${flags[@]}" "$root/tests/test_opencl_finite_read_bridge.c" "$root/src/nimml/backend/opencl/bridge.c" -ldl -pthread -o "$tmp/read-test"
ASAN_OPTIONS=detect_leaks=1 "$tmp/read-test" "$tmp/read-mock.so"
