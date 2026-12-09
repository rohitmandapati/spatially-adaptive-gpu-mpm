#!/usr/bin/env bash
# Build sa_gimp_water into build/. Runs on the login node; no GPU needed.
#
# Usage: scripts/build.sh            (from any directory)
# Env:   BUILD_TYPE   CMake build type (default Release)
#        CUDA_MODULE  module to load if nvcc is not on PATH (default cuda)
# Rerun under bash if started with `sh script` (dash has no pipefail or arrays).
if [ -z "${BASH_VERSION:-}" ]; then exec bash "$0" "$@"; fi
set -euo pipefail
cd "$(dirname "$0")/.."

BUILD_TYPE="${BUILD_TYPE:-Release}"
CUDA_MODULE="${CUDA_MODULE:-cuda}"

if ! command -v nvcc >/dev/null 2>&1; then
  # `module` is a shell function that non-interactive shells may not have yet.
  if ! type module >/dev/null 2>&1; then
    for init in /etc/profile.d/modules.sh /usr/share/lmod/lmod/init/bash; do
      if [[ -f "$init" ]]; then source "$init"; break; fi
    done
  fi
  if type module >/dev/null 2>&1; then module load "$CUDA_MODULE"; fi
fi

cmake -S . -B build -DCMAKE_BUILD_TYPE="$BUILD_TYPE"
cmake --build build -j
echo "built $(pwd)/build/sa_gimp_water"
