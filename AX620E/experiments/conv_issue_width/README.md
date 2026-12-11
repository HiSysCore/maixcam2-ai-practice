# AX620E CONV：单队列 1×1 的 Cin / Cout 发射粒度

2026-12-08，MaixCAM2（AX630C / `axera,ax620e`），Pulsar2 7.0-patch1 (`29f4c81a`)，`AX620E/NPU2`，板端读数 800 MHz、vNPU `disable`。本实验测的是 **任务内归约计费粒度** 和 **每次任务发射覆盖的输出通道数**，不是每个硬件时钟直接发射多少条指令，也不是物理 MAC 阵列的行列数。

来自 [conv_channels](../conv_channels/README.md) 和 [conv_mac](../conv_mac/README.md) 的先验是：W8A8 的 `ICB` 每块 16 个输入槽、`OCB` 每块 8 个输出槽，但计算台阶不一定发生在每次跨过编码边界时。这次借用 [conv_dual_queue](../conv_dual_queue/README.md) 的单队列编译方法，区分**同一任务变长**与**多发一个任务**。

![Cin 和 Cout 的启动次数、编译估算周期及实板 P50](results/sweep.png)

## 1. 单层：分别扫 Cin 和 Cout

固定 batch=1、NHWC、`1×1 Conv`、stride/dilation=1、group=1，无空间 padding、无偏置，`U8 × S8 → U8`、稠密固定权重。只启用 `conv0`，分别固定空间为 `8×32` 和 `8×128`；扫 Cin 时固定 `Cout=32`，扫 Cout 时固定 `Cin=64`。`8×128` 的关键点再独立编译到 `conv1` 复测。每次回放 `.axmodel` 核对活动队列、局部空间块、ICB/OCB、权重加载和部分和路径；本轮没有 Split-K 或 DDR swap。

### Cin：两个 ICB（32 个输入槽）为一个归约计费档

每个模型都只发射一个 CONV 计算任务，W 不切块，`OCB=4`。在 `8×128` 上：

| Cin 边界 | ICB | 单任务编译估算周期 | 实板整层配对增量（µs，95% 区间） |
|---|---:|---:|---:|
| 16→17 | 1→2 | 1097→1087 | +6.35（6.08–6.75） |
| 32→33 | 2→3 | 1087→2111 | +6.96（6.75–7.58） |
| 48→49 | 3→4 | 2111→2111 | +1.75（1.46–2.02） |
| 64→65 | 4→5 | 2111→3135 | +5.06（4.86–5.79） |
| 80→81 | 5→6 | 3135→3135 | +1.65（1.33–2.09） |
| 96→97 | 6→7 | 3135→4159 | +3.15（2.71–3.75） |

跨过 `32/64/96` 时，每次增加 **1024 个估算周期**；`8×32` 同三个边界每次增加 **256**，随局部空间位置数成比例。`ICB=1` 有 10 个估算周期的例外，不把近似式外推到窄输入路径。实板整层时间也包含输入搬运变化：例如 `16→17` 没有计算台阶，但编译报告的 DDR 读取增加 33,280 B，实板延迟明显上升。不能从表中的整层增量反算纯归约周期。

### Cout：每次发射至多四个 OCB（32 个输出槽）

对 `8×128, Cin=64`，局部空间块和 ICB 保持不变。`Cout=8/16/24/32` 的单个任务分别配 1/2/3/4 个 OCB，却都是 **2111 个估算周期**；跨过 `32/64/96` 时多发一个任务，哪怕尾块只配一个 OCB，也仍估算为 2111 周期。`8×32` 切分相同，每次是 575 个估算周期；`conv1` 复测点的微码切分和估算值与 `conv0` 一致。这比把输出轴台阶直接解释成“阵列有 32 列”更符合观测。

整层时间受写回影响很大。例如 `Cout=63→64` 的 CONV 启动数和估算周期不变，但编译报告的 DDR 写入减少 **30,720 B**，配对实测反而快 **34.21 µs**（34.00–37.17）。`32→33` 则既多发一个任务，又增加 32,768 B 编译估算写入，整层慢 **36.04 µs**（34.88–44.71）。不能把后一个数字全部记为额外 CONV 发射成本。

## 2. 固定外部 I/O：同一个 32 输出卷积，发一次还是发两次？

固定 `Cin=Cout=32`。保留完全相同的头尾层，把各内部 `1×1 Conv` 分别写成一个 32 输出任务，或将原权重沿输出轴切成 `16+16` / `8+24` 两个分支再用 `AxConcat` 合并。三种写法在相同深度下使用同一份输入，预期输出逐字节相同，逻辑 MAC 数也不变。每种写法以 **12 层减 4 层**，再与不拆分版本做配对差分；每对长短链的编译 DDR 读、写报表完全相等，没有溢写。拆分版的绝对 DDR 读量比不拆分版高 2,560 B（长短皆然），因此不直接比较两种图的整图 P50。

| 空间 | 内部输出拆分 | 双重差分实板增量（µs，95% 区间） | 多发 CONV 任务 | 新增 CONV / TENG 估算工作量（µs） |
|---|---|---:|---:|---:|
| 8×32 | 16+16 | +6.11（5.88–6.46） | 8 | 3.19 / 5.58 |
| 8×32 | 8+24 | +6.44（6.27–6.58） | 8 | 3.19 / 5.58 |
| 8×128 | 16+16 | +21.50（21.21–21.75） | 8 | 10.87 / 20.94 |
| 8×128 | 8+24 | +21.77（21.33–22.04） | 8 | 10.87 / 20.94 |

每种拆分均多发 8 次计算和 8 次权重加载；权重 RDMA2 计数总增量与不拆分版相同。`AxConcat` 引入片上 TENG 工作，CONV 与 TENG 也可能重叠，因此**固定外部 I/O 验证了“把满输出块拆成两次发射会变慢”，但没有单独量出纯 CONV 发射代价**。不能直接从实板时间中减去编译器估算的 TENG 时间。

## 3. 对成本模型的用法

在本轮 `Wtile=32/128` 的稠密 W8A8 主路径上，可按 **`ceil(ICB/2)` 估算单任务归约档数**，按**每输出任务最多 4 个 OCB**估算发射数，尾块不能按实际 Cout 比例折减估算周期。细化调度时应以微码的局部空间切分、权重加载及写回布局为准。`32 Cin` 是有效归约计费档，`32 Cout` 是该编译路径的有效单任务输出分组；它们不是 `32×32` 物理 MAC 阵列的证据，也不外推到 W4A8/W4A4。下一步若要分辨每周期的物理并行宽度，需要逐任务硬件计数器，或构造保持片上搬运与模式不变、能覆盖更多 OCB 配置的直接对照。

## 复现与数据

单层扫描 102 个模型、25,200 次实板同步计时（3 个锚点分别出现在两条扫描轴中）；固定 I/O 12 个模型、2,880 次。114 个模型的模拟器和实板输出均与独立整数参考逐字节一致。板端每批 24 轮，组内随机切换模型，切换后预热 2 次并记录 5 次，用两个随机种子；只计同步推理时间。配对差以每轮 5 次的中位数为单位，95% 区间在各随机种子内按轮 bootstrap。编译 trace 周期是估算值，不是硬件计数。

- 单层扫描：[逐模型](results/models.csv) · [66 组相邻边界](results/edges.csv) · [逐次 CONV 配置](results/compute.csv) · [原始计时](results/latency.csv) · [板端状态](results/board_state.txt)
- 固定 I/O：[逐模型](results/fixed_io/models.csv) · [长短链](results/fixed_io/chains.csv) · [双重差分](results/fixed_io/contrasts.csv) · [逐次 CONV 配置](results/fixed_io/compute.csv) · [原始计时](results/fixed_io/latency.csv) · [板端状态](results/fixed_io/board_state.txt)

在仓库内执行。需要解压的 Pulsar2 7.0-patch1 Lite、MaixCAM2 SDK 和 AArch64 交叉工具链；分析使用 NumPy，画图可选 Matplotlib。SSH 使用已信任的主机密钥；登录可使用已配置的密钥，或在环境中设置 `SSHPASS`（需要 `sshpass`）。

```bash
repo=$(git rev-parse --show-toplevel)
lab="$repo/AX620E/experiments/conv_issue_width"
py="$repo/maixcam2-qwen35-2b/compiler/pulsar-python"
sdk="$HOME/toolchains/pulsar2/qwen35-maixcam2-runtime"
work=$(mktemp -d)
export QWEN35_PULSAR2_PACKAGE=/path/to/ax_pulsar2_7.0_patch1_lite_package

"$sdk"/arm-gnu-toolchain*/bin/aarch64-none-linux-gnu-g++ -O2 -std=c++17 \
    -I "$sdk/maixcam2-msp/include" -I "$repo/maixcam2-qwen35-2b/runtime" \
    "$lab/../vector_width/bench.cpp" -L "$sdk/maixcam2-msp/lib" \
    -Wl,--allow-shlib-undefined -lax_engine -lax_sys -o "$work/bench"

for run in sweep fixed_io; do
    builder=build_suite.py
    plot=(--plot)
    if [[ $run == fixed_io ]]; then builder=build_fixed_io.py; plot=(); fi
    "$py" "$lab/$builder" "$work/$run"
    "$py" "$lab/audit_trace.py" "$work/$run"
    bash "$lab/../conv_mac/run_remote.sh" "$work/$run" "$work/bench" root@BOARD_IP
    python3 "$lab/analyze.py" "$work/$run" "$work/results/$run" "${plot[@]}"
    cp "$work/$run/"{latency.csv,compute.csv,board_state.txt} "$work/results/$run/"
done
```

无板时可省略 `run_remote.sh`，给 `analyze.py` 加 `--compiler-only`，只生成模拟器核验与编译估算结果。
