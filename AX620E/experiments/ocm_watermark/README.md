# AX630C：双算子中间激活的 OCM 溢写水位

MaixCAM2 / AX630C，Pulsar2 7.0-patch1 (`29f4c81a`)，AX620E / NPU2，vNPU 关闭，板端 NPU 频率节点为 800 MHz。**这是给定图和编译策略的单张量有效水位，不是物理 SRAM 裸容量。** `KiB=1024 B`，`MiB=1024² B`。

## 实验设计

- `expand`：U8 `[1,H,1]` 加一个 `[1,1,256]` 的 256 B 常量，广播产生 `[1,H,256]` 的 `mid`（恰 `H×256 B`），接 `AxTranspose` 得 `[1,256,H]`。这样主输入只有中间激活的 `1/256`，无卷积或大型权重。
- `reduce`：同一个生产者，第二层换成沿 H 的 `AxReduceMax`，结果固定 256 B。它把大输出 DDR 写回这个变量几乎去掉；如果还出现大幅延迟跳变，不能归因于输出变大。
- 主扫描 256 KiB 至 3 MiB、间隔 128 KiB（各 23 点）。随后在边界附近按 8 KiB 粗定位、按 **256 B**（单行）穷举，并在边界两侧的选点重复上板。每个板端模型计 240 次同步推理，按批交替并用独立两组输入逐字节核验。少量边界模型还回放同一份 axmodel，检查两组模拟器输出。主扫、边界与预算对照共 **72 个模型、17,280 次有效板端计时**。
- `stream` 补充对照是 `AxAdd → AxMul`，两个常量合计 2 B，输入/中间/输出同尺寸。粗扫 trace 始终没有 DDR swap（编译器可分块串流）；然而至少两张大形状的 stream 产物在板端同步调用报错，模拟器也复现 TENG 流周期不匹配。保留作**编译对照**，不把错误或缺失的运行列入吞吐；主结论来自通过正确性核验的 `expand`、`reduce`。

## 首次红色溢写与实板悬崖

两条链在粗扫同一个点首次溢写：**2,359,296 B（2304 KiB）**。256 B 加密扫得到下表边界，`mid` 增加一行即触发。`2,330,624 B` 时消费者直接读片上 `mid`；`2,330,880 B` 时 trace 首次出现 `st:mid_wr_ocm_0_0`，`cname=rail_animation`，目的地 `mid - ddr_swap:[0:2330880]`，单次写出 **2,330,880 B**，不是只写多出来的 256 B；随后有 `ld:` 从 `ddr_swap` 回读。编译器对该次完整写回的估时约 364.25 µs。

在转置探针的微码回放里，SDMA 的 `wdmaddr.bytes_max=2330879`（以 0 为起点的计数）也确认整块写出，而非仅凭 trace 分配区间估计。

| 链 | 最后无溢写中间激活 | 第一次溢写中间激活 | 板端 P50，前→后 | 有效吞吐，前→后 | 吞吐变化 |
|---|---:|---:|---:|---:|---:|
| 广播加法 → 转置 | 2,330,624 B | **2,330,880 B** | 801.77 → 1652.11 µs | 2.907 → 1.411 GB/s | **−51.46%** |
| 广播加法 → ReduceMax | 2,330,624 B | **2,330,880 B** | 781.38 → 1518.40 µs | 2.983 → 1.535 GB/s | **−48.53%** |

有效吞吐定义为 `中间激活逻辑字节数 / 板端 P50`，不是 DDR 带宽。相邻两点同轮配对中位增量分别为 **850.75 µs**（95% bootstrap 区间 849.78–851.67）和 **737.05 µs**（736.21–737.59）。第二条链的输出始终 256 B，悬崖仍出现；trace 的中间张量写回与回读解释了主要变化，但实板同步时间不能拆成逐任务实测。首个溢写的大小精确到本实验的 **256 B** 网格；不能确定其中未测试的单字节阈值。

## 水位与 OCM 总量是两回事

- **本实验有效连续驻留：** 无溢写最大观测值 **2,330,624 B（2276 KiB，约 2.223 MiB）**，适用于当前两条链和临界分块。它还受输入、消费者缓冲、对齐和编译器分配策略影响。
- **工具链目标的 OCM 容量：** NPU2 配置与分配表都给出 `_vnpu_base=2,519,040 B（2460 KiB）`；其中 `_runtime=65,536 B（64 KiB）`，剩余 `ocm_base=2,453,504 B（2396 KiB）`。无溢写最大中间张量与该可分配区域相差 **120 KiB**，不能把差额全部归因于某一个缓冲，也不把编译器常量当作硅片面积测量。
- **编译预算对照：** 把 `debug.ocm_size` 改为 2 MiB（不改硬件），分配表的 `ocm_base` 变为 2,031,616 B。两条链的首溢写在 8 KiB 扫描中移到 **1,933,312 B（1888 KiB）**，此前 **1,925,120 B** 无溢写。转置链的板端 P50 从 **681.25 升至 1381.86 µs**；归约链从 **655.44 升至 1280.23 µs**。预算改变，悬崖一起移动，且吞吐仍约减半。这是容量预算控制点，不是另一种物理 SRAM。[预算对照板端数据](results/ocm2board.csv)
- **大张量不一定更慢。** 在默认预算下，广播加法→转置从 `2,441,216 B` 的全量 swap 改到 `2,449,408 B` 时不再写 swap，最大单块 `mid` 仅 306,176 B，板端 P50 从 **1718.05 降至 578.09 µs**。在主扫描的 3 MiB 处两条链都没有 swap；全尺寸张量并非一次驻留。在附近更细的点也观察到局部切块并仍有部分 swap，不能用一个单调阈值做性能预测。

![主扫描和悬崖边界](results/watermark.png)

## 反向扫描：图不变，只改 OCM 编译预算

固定 ONNX、逻辑激活与运行输入，只修改 `debug.ocm_size`。扫描日志核对编译器实际分配的 `_vnpu_base`，扣除同样的 65,536 B `_runtime` 得到可分配区 `A`。在五个固定中间张量尺寸和两种消费者上，先以 16 KiB、2 KiB、256 B 找范围，再验证 **32 B** 相邻预算。两种消费者的结果相同，以下是总预算（含保留区）：

| 固定中间激活 `B` | 较低预算：有 spill | 较高预算：无 spill |
|---:|---:|---:|
| 1,925,120 B | 2,091,968 B | 2,092,000 B |
| 2,101,248 B | 2,277,344 B | 2,277,376 B |
| 2,228,224 B | 2,411,008 B | 2,411,040 B |
| 2,273,280 B | 2,458,432 B | 2,458,464 B |
| 2,330,624 B | 2,518,816 B | 2,518,848 B |

所有相邻边界都符合 `B > 0.95 × A` 时退出整块无溢写路径。在无溢写端，`0.95 × A − B` 只有 0–22.4 B。这个经验式还预测默认 `A=2,453,504 B` 时，理论分界 **2,330,828.8 B**，夹在之前沿张量轴实测的 **2,330,624 / 2,330,880 B** 中间。这里是当前广播生产路径的**编译器决策规则**，不是所有算子的通用 95% 硬上限，也不能确定 5% 预留在实现中分给哪几种缓冲。32 B 是此轮预算扫描分辨率，不表示物理 SRAM 只能按 32 B 增减。

固定 `B=2,330,624 B` 时，把总预算从 **2,518,848 降到 2,518,816 B**，转置链的实板 P50 从 **810.28 升到 1670.06 µs**，ReduceMax 从 **784.37 升到 1543.92 µs**。每一条链的图和输入在两种预算下不变。微码回放确认首次 DDR 写描述符 `wdmaddr.bytes_max=2330623`，实际写 **2,330,624 B**；编译报告的总 DDR 读也相应增加 **2,330,624 B**，因此在这一固定图对照里，额外 DDR 读写合计约 **4.45 MiB**。这把「引发溢写的 32 B 预算变化」「整块写出多少」与「往返搬运量多少」分开了。两个预算对照合计 1,920 次新板端计时，全部输出与独立参考匹配。

[32 B 预算夹逼](results/budget_brackets.csv) · [相邻预算实测](results/board32.csv) · [实际写回描述符](results/dma_32b_budget_spill.csv) · [预算扫描归档](https://github.com/HiSysCore/maixcam2-ai-practice/releases/download/ax620e-evidence-2026-12-06/ocm-watermark-budget-evidence.tar.gz)。用 `budget.py` 的 `--sizes` 与 `--budgets` 参数可复做表中两侧的预算，再沿用下节的编译、上板和审计流程。

## 复现与证据

本目录的 `prepare.py` 生成模型、运行输入和独立参考；`audit.py` 解析 NPU trace、编译分配表并按需回放；`analyze.py` 做逐输出校验、计时统计和归档。板端复用 [bench 交叉编译命令](../conv_mac/README.md#复现)及 `../conv_precision/run_remote.sh`；它通过已有 SSH 信任关系传输，未修改板端频率或 vNPU 设置。

```bash
py="$HOME/toolchains/pulsar2/qwen35-2b-ax620e-local/pulsar-python"
work=$(mktemp -d)
lab=experiments/ocm_watermark
"$py" "$lab/prepare.py" "$work/measured" --kinds expand reduce
"$py" "$lab/prepare.py" "$work/edge" --kinds expand reduce --group-size 9 \
  --bytes 2326528 2330368 2330624 2330880 2331136 2334720 2359296 2441216 2449408
for r in measured edge; do
    bash experiments/conv_mac/build_models.sh "$work/$r"
    "$py" "$lab/audit.py" "$work/$r" --replay-bytes 2228224 2359296 2490368 2330624 2330880 2449408
    bash experiments/conv_precision/run_remote.sh "$work/$r" ./bench root@BOARD_IP
done
"$HOME/base/bin/python" "$lab/analyze.py" "$work/results" "$work/measured" "$work/edge"
```

[主扫描](results/measured.csv) · [256 B 边界编译数据](results/exact_trace_metrics.csv) · [边界实测](results/edge.csv) · [首条溢写事件](results/edge_swap_events.csv) · [配对区间](results/edge_paired.csv) · [trace、模型、编译日志与原始计时](https://github.com/HiSysCore/maixcam2-ai-practice/releases/download/ax620e-evidence-2026-12-06/ocm-watermark-evidence.tar.gz)
