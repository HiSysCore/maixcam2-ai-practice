#!/bin/bash
set -euo pipefail
export LD_LIBRARY_PATH=/opt/lib
run_group() {
    local seed=$1 first=$2 count=$3
    local dirs=() suffix
    for ((n=first; n<first+count; ++n)); do
        printf -v suffix '%02d' "$n"
        dirs+=("r128_s2_n${suffix}" "r128_s24_n${suffix}")
    done
    taskset -c 1 ../bench "$seed" "${dirs[@]}"
}
echo 'seed,round,case,repeat,ns'
if [[ ${1:-mixed} == mixed ]]; then
    starts=(3 11 19 27 47 63 95 127)
    counts=(8 8 8 8 4 4 4 4)
else
    starts=(7 15 31 63)
    counts=(4 4 4 4)
fi
for i in "${!starts[@]}"; do run_group 620 "${starts[i]}" "${counts[i]}"; done
for seed in 620 621; do taskset -c 1 ../bench "$seed" r1_s*_n*; done
for ((i=${#starts[@]}-1; i>=0; --i)); do run_group 621 "${starts[i]}" "${counts[i]}"; done
