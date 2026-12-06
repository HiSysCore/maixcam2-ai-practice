#!/bin/bash
set -euo pipefail
root=$(cd "$1" && pwd)
pulsar=${PULSAR2:-pulsar2}
export pulsar OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
find "$root" -mindepth 1 -maxdepth 1 -type d -name 'h*_d*' -print0 |
    xargs -0 -r -P "${BUILD_JOBS:-5}" -I '{}' bash -euc '
        cd "$1"
        "$pulsar" build --input model.onnx --config config.json --output_dir build >build.log 2>&1 || {
            tail -25 build.log >&2
            echo "Build failed: $1" >&2
            exit 1
        }
        test -s build/compiled.axmodel
    ' bash '{}'
