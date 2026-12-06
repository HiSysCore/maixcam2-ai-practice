#!/bin/bash
set -euo pipefail
root=$(cd "$1" && pwd)
bench=$(realpath "$2")
host=$3
shift 3
script=$(dirname "$(realpath "$0")")/../conv_mac/run_board.sh
ssh_opts=(-o StrictHostKeyChecking=yes -o ConnectTimeout=5)
connect=(ssh "${ssh_opts[@]}")
if [[ -n ${SSHPASS:-} ]]; then connect=(sshpass -e "${connect[@]}"); fi
remote=$("${connect[@]}" "$host" 'mktemp -d /root/ax-conv-precision.XXXXXX')
printf '%s\n' "$remote" > "$root/board_directory.txt"
install -m 755 "$bench" "$root/bench"
install -m 755 "$script" "$root/run_board.sh"
cd "$root"
groups=groups.txt
if (($#)); then
    groups=board_groups.txt
    awk -v skips="$*" 'BEGIN{split(skips,s," ")} {for(i in s) if($1 ~ ("_" s[i] "$")) next; print}' groups.txt > "$groups"
fi
files=(bench run_board.sh "$groups")
cases=()
while read -r _ models; do
    for case in $models; do
        files+=("$case/build/compiled.axmodel" "$case/input/x.bin" "$case/check/x.bin")
        cases+=("$case/y.bin" "$case/check_y.bin")
    done
done < "$groups"
tar -cf - "${files[@]}" | "${connect[@]}" "$host" "tar -C '$remote' -xf -"
"${connect[@]}" "$host" "cd '$remote' && if [ '$groups' != groups.txt ]; then mv '$groups' groups.txt; fi && ./run_board.sh" > latency.csv 2> board_state.txt
"${connect[@]}" "$host" "cd '$remote' && tar -cf - ${cases[*]}" | tar -xmf -
