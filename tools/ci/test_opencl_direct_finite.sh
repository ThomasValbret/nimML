#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
cd "$root"
mkdir -p build
cc -std=c11 -O3 -Wall -Wextra -Werror \
  tests/test_opencl_direct_finite.c src/nimml/backend/opencl/bridge.c \
  -ldl -pthread -lm -o build/test_opencl_direct_finite
build/test_opencl_direct_finite "${1:-build/opencl-direct-finite.json}"
