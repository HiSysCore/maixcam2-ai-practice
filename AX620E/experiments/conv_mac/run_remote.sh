#!/bin/bash
# Transfer only this experiment to a fresh directory on the board.
set -euo pipefail
root=$(cd "$1" && pwd)
bench=$(realpath "$2")
host=$3
script=$(dirname "$(realpath "$0")")/run_board.sh
ssh_opts=(-o StrictHostKeyChecking=yes -o ConnectTimeout=5)
connect=(ssh "${ssh_opts[@]}")
if [[ -n ${SSHPASS:-} ]]; then connect=(sshpass -e "${connect[@]}"); fi
remote=$("${connect[@]}" "$host" 'mktemp -d /root/ax-conv-mac.XXXXXX')
printf '%s\n' "$remote" > "$root/board_directory.txt"
install -m 755 "$bench" "$root/bench"
install -m 755 "$script" "$root/run_board.sh"
cd "$root"
tar -cf - bench run_board.sh groups.txt h*/build/compiled.axmodel h*/input/x.bin |
    "${connect[@]}" "$host" "tar -C '$remote' -xf -"
"${connect[@]}" "$host" "cd '$remote' && ./run_board.sh" > latency.csv 2> board_state.txt
"${connect[@]}" "$host" "cd '$remote' && tar -cf - h*/y.bin" | tar -xf -
