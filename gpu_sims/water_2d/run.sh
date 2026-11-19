#!/bin/sh
set -eu
project_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cmake -S "$project_dir" -B "$project_dir/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$project_dir/build" --config Release --parallel
if [ -x "$project_dir/build/Release/mpm_water" ]; then
    exec "$project_dir/build/Release/mpm_water" "$@"
fi
exec "$project_dir/build/mpm_water" "$@"
