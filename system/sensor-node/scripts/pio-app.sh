#!/usr/bin/env bash

set -euo pipefail

if [ "$#" -lt 2 ]; then
    echo "Usage: $0 <app> <pio args...>" >&2
    echo "Example: $0 audio-wifi-capture run" >&2
    exit 1
fi

app="$1"
shift

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
pio_bin="${PIO_BIN:-$(command -v pio || echo "${HOME}/.platformio/penv/bin/pio")}"
prototypes_dir="${project_dir}/prototypes"

if [ "$app" = "main" ]; then
    app_dir="${project_dir}/src"
elif [ -f "${prototypes_dir}/${app}/main.c" ] || [ -f "${prototypes_dir}/${app}/main.cpp" ]; then
    app_dir="${prototypes_dir}/${app}"
else
    echo "Unsupported app: ${app}" >&2
    echo "Supported apps:" >&2
    echo "  main" >&2
    find "${prototypes_dir}" -mindepth 1 -maxdepth 1 -type d -exec basename {} \; | sort | sed 's/^/  /' >&2
    exit 1
fi

build_dir="${app_dir}/.pio/build"

echo "SENSOR_NODE_APP=${app}"
echo "PLATFORMIO_BUILD_DIR=${build_dir}"

cd "${project_dir}"
SENSOR_NODE_APP="${app}" PLATFORMIO_BUILD_DIR="${build_dir}" "${pio_bin}" "$@"
