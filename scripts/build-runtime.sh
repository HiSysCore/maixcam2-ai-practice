#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
out=${1:-"$root/build"}
cxx=${CXX:-aarch64-none-linux-gnu-g++}
: "${AX_MSP_DIR:?Set AX_MSP_DIR to the AX630C MSP directory with include/ and lib/}"
mkdir -p "$out"

flags=(
    -std=c++17 -O3 -mtune=cortex-a53 -pthread -static-libstdc++ -static-libgcc
    -I"$root/runtime" -I"$AX_MSP_DIR/include" -L"$AX_MSP_DIR/lib"
    -Wl,-rpath,/opt/lib "-Wl,-rpath-link,$AX_MSP_DIR/lib"
)
libs=(-lax_engine -lax_sys -lax_interpreter)

"$cxx" "${flags[@]}" "$root/runtime/speculative.cpp" "${libs[@]}" -o "$out/qwen_chat_runner"
"$cxx" "${flags[@]}" "$root/app/vision_linear.cpp" "${libs[@]}" -o "$out/qwen_vision_linear"
