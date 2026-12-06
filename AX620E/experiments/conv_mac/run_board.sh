#!/bin/bash
set -euo pipefail
export LD_LIBRARY_PATH=/opt/lib
board_state() {
    cat /sys/class/devfreq/3800000.ax_npu/cur_freq /proc/ax_proc/npu/vnpu
}
echo 'family,seed,round,case,repeat,ns'
for seed in 630 631; do
    board_state >&2
    batches=(cat groups.txt)
    if [[ $seed == 631 ]]; then batches=(tac groups.txt); fi
    while read -r family cases; do
        read -ra models <<< "$cases"
        taskset -c 1 ./bench "$seed" "${models[@]}" | sed "s/^/$family,/"
    done < <("${batches[@]}")
done
board_state >&2
