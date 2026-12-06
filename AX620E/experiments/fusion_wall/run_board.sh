#!/bin/bash
# If a compiled case fails on this runtime, preserve the paired batch for all
# other cases rather than dropping the entire shape/activation group.
set -euo pipefail
export LD_LIBRARY_PATH=/opt/lib
state() { cat /sys/class/devfreq/3800000.ax_npu/cur_freq /proc/ax_proc/npu/vnpu; }
: > failed_cases.txt
echo 'family,seed,round,case,repeat,ns'
for seed in 630 631; do
    state >&2
    list=(cat groups.txt)
    if [[ $seed == 631 ]]; then list=(tac groups.txt); fi
    while read -r family cases; do
        pass=()
        for model in $cases; do
            if [[ $seed == 630 ]]; then
                # A one-model preflight also records the output and ensures
                # a nonexecuting model cannot abort the matched timing group.
                if ! taskset -c 1 ./bench 629 "$model" >/dev/null 2>"$model/preflight.log"; then
                    echo "$model" >> failed_cases.txt
                    continue
                fi
            elif grep -Fxq "$model" failed_cases.txt; then
                continue
            fi
            pass+=("$model")
        done
        if ((${#pass[@]})); then taskset -c 1 ./bench "$seed" "${pass[@]}" | sed "s/^/$family,/"; fi
    done < <("${list[@]}")
done
state >&2
