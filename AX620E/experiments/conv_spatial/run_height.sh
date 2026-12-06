#!/bin/bash
set -euo pipefail
export LD_LIBRARY_PATH=/opt/lib
echo 'family,seed,round,case,repeat,ns'
for seed in 630 631; do
    heights=(16 32 64 128)
    if [[ $seed == 631 ]]; then heights=(128 64 32 16); fi
    for h in "${heights[@]}"; do
        cases=()
        for w in 15 16 17 18; do
            cases+=("c32_h${h}_w${w}_d2" "c32_h${h}_w${w}_d18")
        done
        taskset -c 1 ./bench "$seed" "${cases[@]}" | sed 's/^/height,/'
    done
done
