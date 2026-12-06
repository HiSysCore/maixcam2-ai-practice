#!/bin/bash
set -euo pipefail
export LD_LIBRARY_PATH=/opt/lib
group() {
    local seed=$1 label=$2; shift 2
    local cases=() shape
    for shape in "$@"; do cases+=("${shape}_d2" "${shape}_d18"); done
    taskset -c 1 ./bench "$seed" "${cases[@]}" | sed "s/^/$label,/"
}
scan() {
    local seed=$1 h=$2 w list
    local shapes=()
    for list in '1 2 3 4 7 8 9' '15 16 17 31 32 33' '63 64 65'; do
        shapes=(); for w in $list; do shapes+=("c32_h${h}_w${w}"); done
        group "$seed" "scan$h" "${shapes[@]}"
    done
}
geometry() {
    local seed=$1 h
    local shapes=()
    for h in 1 2 4 8 16 32 64 128 256; do shapes+=("c32_h${h}_w$((256/h))"); done
    group "$seed" aspect "${shapes[@]}"
}
throughput() {
    local seed=$1 c
    for c in 32 64 128; do group "$seed" slope c${c}_h16_w{4,16,64,256}; done
}
echo 'family,seed,round,case,repeat,ns'
scan 620 1; scan 620 64; geometry 620; throughput 620
throughput 621; geometry 621; scan 621 64; scan 621 1
