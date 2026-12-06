#!/bin/bash
set -euo pipefail
export LD_LIBRARY_PATH=/opt/lib
echo 'seed,round,case,repeat,ns'
direction_id=0
for direction in out in; do
    for seed in 630 631; do
        for group in '8 9 12 15 16 17 18 20 23 24 25 31 32' '32 33 34 39 40 41 47 48 49 55 56 57 63 64 65'; do
            cases=()
            for n in $group; do
                if [[ $direction == out ]]; then printf -v name 'i64_o%02d' "$n"
                else printf -v name 'i%02d_o64' "$n"; fi
                cases+=("$name")
            done
            taskset -c 1 ./bench "$((seed + (direction_id)))" "${cases[@]}"
        done
    done
    direction_id=2
done
