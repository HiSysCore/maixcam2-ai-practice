#!/bin/bash
set -euo pipefail
root=$(cd "$1" && pwd)
bench=$(realpath "$2")
host=${3:?Provide root@BOARD_IP as the third argument}
board_script=$(dirname "$(realpath "$0")")/../conv_mac/run_board.sh

ssh_opts=(-o StrictHostKeyChecking=no -o ConnectTimeout=5)
connect=(ssh "${ssh_opts[@]}")
if [[ -n ${SSHPASS:-} ]]; then
    connect=(sshpass -e "${connect[@]}")
fi

remote=$("${connect[@]}" "$host" 'mktemp -d /root/ax-conv-dualq.XXXXXX')
printf '%s\n' "$remote" > "$root/board_directory.txt"
install -m 755 "$bench" "$root/bench"
install -m 755 "$board_script" "$root/run_board.sh"

cd "$root"
mapfile -t case_dirs < <(tail -n +2 manifest.csv | cut -d, -f1)
tar_items=(bench run_board.sh groups.txt)
for d in "${case_dirs[@]}"; do
    tar_items+=("$d/build/compiled.axmodel" "$d/input/x.bin")
done

tar -cf - "${tar_items[@]}" | "${connect[@]}" "$host" "tar -C '$remote' -xf -"
"${connect[@]}" "$host" "cd '$remote' && ./run_board.sh" > latency.csv 2> board_state.txt
y_items=()
for d in "${case_dirs[@]}"; do
    y_items+=("$d/y.bin")
done
"${connect[@]}" "$host" "cd '$remote' && tar -cf - ${y_items[*]} && rm -rf '$remote'" | tar -xf -
echo "Board run completed! Results saved to $root/latency.csv and board_state.txt"
