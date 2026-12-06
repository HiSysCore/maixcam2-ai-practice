#!/bin/bash
set -euo pipefail
r=$(realpath "$1")
bench=$(realpath "$2")
host=$3
src=$(dirname "$(realpath "$0")")
conn=(ssh -o StrictHostKeyChecking=yes -o ConnectTimeout=5)
if [[ -n ${SSHPASS:-} ]]; then conn=(sshpass -e "${conn[@]}"); fi
remote=$("${conn[@]}" "$host" 'mktemp -d /root/ax-fusion-wall.XXXXXX')
printf '%s\n' "$remote" > "$r/board_directory.txt"
install -m 755 "$bench" "$r/bench"
install -m 755 "$src/run_board.sh" "$r/run_board.sh"
cd "$r"
tar -cf - bench run_board.sh groups.txt h*/build/compiled.axmodel h*/input/*.bin h*/check/*.bin |
    "${conn[@]}" "$host" "tar -C '$remote' -xf -"
"${conn[@]}" "$host" "cd '$remote' && ./run_board.sh" > latency.csv 2> board_state.txt
"${conn[@]}" "$host" "cd '$remote' && tar -cf - failed_cases.txt h*/preflight.log h*/*y.bin" | tar -xmf -
