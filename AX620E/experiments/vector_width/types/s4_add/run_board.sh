#!/bin/bash
set -euo pipefail
export LD_LIBRARY_PATH=/opt/lib
mode=${1:-main}
group() {
    local seed=$1 rows=$2 depth=$3
    shift 3
    local dirs=() suffix n
    for n in "$@"; do
        printf -v suffix '%02d' "$n"
        dirs+=("r${rows}_s2_n${suffix}" "r${rows}_s${depth}_n${suffix}")
    done
    taskset -c 1 ../bench "$seed" "${dirs[@]}"
}
echo 'seed,round,case,repeat,ns'
if [[ "$mode" == main ]]; then
    group 620 128 24 4 8 16 32 64 128
    group 620 1 24 128 256 512 1024 2048 4096 8192
    group 621 1 24 128 256 512 1024 2048 4096 8192
    group 621 128 24 4 8 16 32 64 128
else
    sets=('4 6 8 10 12' '14 16 18 20' '22 24 26 28' '30 32 34' '46 48 50' '62 64 66')
    for list in "${sets[@]}"; do group 620 1 512 $list; done
    for ((i=${#sets[@]}-1; i>=0; --i)); do group 621 1 512 ${sets[i]}; done
fi
