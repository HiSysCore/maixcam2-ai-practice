#!/bin/bash
set -euo pipefail
export LD_LIBRARY_PATH=/opt/lib
# Keep each predicted boundary and both adjacent negatives in the same run group.
run_rows() {
    local seed=$1 start=$2
    local dirs=()
    for ((n=start; n<start+8; ++n)); do
        printf -v suffix '%02d' "$n"
        dirs+=("r128_s2_n${suffix}" "r128_s24_n${suffix}")
    done
    taskset -c 1 ./bench "$seed" "${dirs[@]}"
}
run_flat() {
    local seed=$1
    taskset -c 1 ./bench "$seed" r1_s*_n*
}
echo 'seed,round,case,repeat,ns'
for start in 3 11 19 27; do run_rows 620 "$start"; done
run_flat 620
run_flat 621
for start in 27 19 11 3; do run_rows 621 "$start"; done
