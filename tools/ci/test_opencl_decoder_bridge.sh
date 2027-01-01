#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
flags=(-std=c11 -O1 -g -Wall -Wextra -Werror -fno-omit-frame-pointer -fsanitize=address,undefined)
cc "${flags[@]}" -fPIC -shared "$root/tests/support/opencl_decoder_mock.c" -o "$tmp/mock.so"
cc "${flags[@]}" "$root/tests/test_opencl_decoder_bridge.c" "$root/src/nimml/backend/opencl/bridge.c" -ldl -pthread -o "$tmp/test"
ASAN_OPTIONS=detect_leaks=1 "$tmp/test" "$tmp/mock.so"
cc "${flags[@]}" -fPIC -shared "$root/tests/support/opencl_decoder_kernel_cache_mock.c" -o "$tmp/cache-mock.so"
cc "${flags[@]}" "$root/tests/test_opencl_decoder_kernel_cache_bridge.c" "$root/src/nimml/backend/opencl/bridge.c" -ldl -pthread -o "$tmp/cache-test"
ASAN_OPTIONS=detect_leaks=1 "$tmp/cache-test" "$tmp/cache-mock.so"
