#!/bin/bash
set -euo pipefail
export LD_LIBRARY_PATH=/opt/lib
channels=(8 15 16 17 31 32 33 63 64 65)
echo 'seed,round,case,repeat,ns'
for seed in 620 622 623 621; do
    for ((pos=0; pos<10; pos++)); do
        idx=$pos
        if ((seed % 2)); then idx=$((9-pos)); fi
        fixed=${channels[idx]}
        cases=()
        for varying in "${channels[@]}"; do
            if ((seed < 622)); then ci=$fixed; co=$varying; else ci=$varying; co=$fixed; fi
            printf -v name 'i%02d_o%02d' "$ci" "$co"
            cases+=("$name")
        done
        taskset -c 1 ./bench "$seed" "${cases[@]}"
    done
done
