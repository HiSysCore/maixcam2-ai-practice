# AX630C 上 INT8、INT4 和 BF16 的逐元素执行粒度

2026-12-06 在 MaixCAM2 实板验证。BF16 混合加乘的有效粒度为 8 个元素。有符号 INT8 的加法和乘法表现不同，应按算子建模。INT4 单独加法可以执行，Pulsar2 7.0-patch1 的 AX620E 后端拒绝本测试所需的有符号 4 位乘法，已跳过 INT4 混合递推的计时。

## 工作负载与正确性

沿用 FP32 实验的单次同步调用计时、随机分组及长短链配对。每步计算 `s = s*a + b`，每个数据口都是运行时输入。比较 24 步和 2 步，同组同轮相减得到额外 22 次乘与 22 次加的耗时。先做 128 行的按行广播，再做 128、256、512、1024、2048、4096 个连续元素的斜率测试，按 800 MHz 折算元素运算/周期。每组模型开始及结束时频率读数均为 800M。每张模型计时 240 次（2 批 × 24 轮 × 5 次）。[FP32 基线与配对方法](../README.md)

使用 Pulsar2 的 QuantAxModel 中间图，目标 AX620E/NPU2。外部保留 FP32 I/O，在入口和出口各张量上转换一次，长短链含相同的转换。编译后逐个检查 AxMul/AxAdd 的两个输入及其输出类型、算子数和 teng0 任务；单独统计 trace 中这些算术任务的时间。板端整图计时包含 I/O 转换，长短链差分消减其共同开销。

BF16 用浮点输入，实板输出与输入转换、每次乘法和每次加法均截取 FP32 高 16 位的参考计算逐元素相等。INT8 使用有符号整数输入，选择范围使递推中间值留在 S8 可表示区间，实板结果与逐步整数参考精确匹配。纯加、纯乘对照使用每步两次同一种运算，共同保持 44 个额外任务。各模型均验证全部逻辑输出。结论限于这些有类型的逐元素算子，不能直接推广到卷积或矩阵乘的 TOPS、物理寄存器位宽或其他量化算子。

## 长度覆盖

- 混合递推扫描行长 3–34，并在 48、64、96、128 附近分别加测连续四个长度。每种类型 108 个模型。
- INT8 纯加、纯乘各测 7–10、15–18、31–34、63–66，以及相同的 6 个连续向量规模。每个对照 44 个模型。对照中 8 和 16 等短且对齐的乘法形状会额外加速，因此行长小于 32 时亦可能出现局部跳变。
- INT4 首先用 FP32 端口转换测试，又使用无转换的原生 S4 端口单独提交 AxMul、AxAdd。对 [1,1,32] 连续向量和 [1,128,32] 行广播均得到相同的支持性结论。S4 乘法在后端生成指令时抛出 `OpBuildException: op: AxMul, 4`。单独的 S4 加法生成了 axmodel，并经板载 ax_run_model 对正负数验证通过。输出以低半字节在先解包，只比较前 ceil(逻辑元素数/2) 个有效字节。[INT4 核验表](results/S4/checks.csv) · [原生与适配路径的日志及加法输出](https://github.com/HiSysCore/maixcam2-ai-practice/releases/download/ax620e-evidence-2026-12-06/vector-width-types-s4-probes.tar.gz)

## 实板结果

| 工作负载 | 可用于成本模型的有效粒度 | 连续向量实测（元素运算/周期） | 连续向量 trace（元素运算/周期） |
|---|---|---:|---:|
| BF16 混合加乘 | 8 元素一档 | 7.94 | 8.00 |
| INT8 仅加 | 8 元素一档 | 7.80 | 8.00 |
| INT8 仅乘 | 32 元素主粒度，小形状有例外 | 32.73 | 32.00 |
| INT8 等量混合加乘 | 两种粒度叠加 | 12.98 | 12.80 |
| INT4 混合加乘 | S4 乘法探针编译失败 | 跳过 | 跳过 |

有效吞吐基于全长区间的回归斜率。INT8 仅乘，两批分别拟合为 35.05 和 32.39 元素运算/周期；板端估算存在噪声。其行广播实测在 32→33 处的增量为 7.71 µs（95% 区间 6.96–8.75），64→65 为 7.48 µs（6.81–7.98）。两者旁边的 31→32 和 63→64 增量都小于 0.2 µs（绝对值）。小尺寸下，n=8 和 16 均比相邻长度快，单条 ceil(n/32) 曲线不能覆盖这些低点。[纯乘差值](results/S8_mul/contrasts.csv) · [纯乘斜率](results/S8_mul/throughput.csv)

INT8 仅加的 8→9、16→17、32→33、64→65 增量分别为 6.35、6.90、7.25、7.21 µs。BF16 混合链在 8→9、16→17、24→25、32→33 的增量分别为 6.98、8.17、7.69、6.12 µs；按与 FP32 相同的方法扫描宽度，BF16 的单阶梯模型在 w=8 时留一误差最小。[纯加对照](results/S8_add/contrasts.csv) · [BF16 对照](results/BF16/contrasts.csv) · [BF16 宽度拟合](results/BF16/width_fit.csv)

INT8 的混合长链每层等量包含加法与乘法。按每周期 8 次加、32 次乘折算，串行执行这两类任务时的吞吐预期为 2/(1/8+1/32)=12.8。实板测得 12.98；用这个数当作任一单算子的宽度会算错成本。304 张计时模型产生 72,960 条同步耗时记录，全部模型均通过数值校验。[混合递推实板结果](results/S8/summary.csv) · [混合斜率](results/S8/throughput.csv)

## 复现与数据

用本机 `~/toolchains/pulsar2/qwen35-2b-ax620e-local/pulsar-python` 执行以下形式的命令。以 BF16 广播长链为例：

```bash
"$py" prepare.py "$work" BF16 128 24 {3..34} {47..50} {63..66} {95..98} {127..130}
```

短链把 24 改为 2。连续向量把行数改成 1，并给出上列六个长度。S8 混合链只需更换类型。S8 单算子对照用 `--workload add` 或 `--workload mul` 并使用相应的长度。进入各模型目录执行 `pulsar2-local build --config config.json --input typed.onnx --output_dir build`。复用上一级的 bench.cpp，在板端各类型目录中执行本目录的 run_board.sh（单算子对照传参 add 或 mul），该脚本期望 bench 位于板端类型目录的上一级。

将下列证据包单独解压到空目录，用 `~/base/bin/python ../analyze.py <解压目录> <结果目录> --dtype BF16` 或 `--dtype S8` 重新生成统计；S8 单算子对照再指定对应的 `--workload`。每包包含所有该组的 QuantAxModel、配置、编译日志、逐算子 profile、trace、板端输入输出、频率和原始计时。

| 组别 | 曲线 | 明细 | 证据包 |
|---|---|---|---|
| BF16 加乘 | [图](results/BF16/width.png) | [逐次计时](results/BF16/latency.csv) | [归档](https://github.com/HiSysCore/maixcam2-ai-practice/releases/download/ax620e-evidence-2026-12-06/vector-width-types-bf16-evidence.tar.gz) |
| INT8 加乘 | [图](results/S8/width.png) | [逐次计时](results/S8/latency.csv) | [归档](https://github.com/HiSysCore/maixcam2-ai-practice/releases/download/ax620e-evidence-2026-12-06/vector-width-types-s8-evidence.tar.gz) |
| INT8 加法 | [图](results/S8_add/width.png) | [逐次计时](results/S8_add/latency.csv) | [归档](https://github.com/HiSysCore/maixcam2-ai-practice/releases/download/ax620e-evidence-2026-12-06/vector-width-types-s8-add-evidence.tar.gz) |
| INT8 乘法 | [图](results/S8_mul/width.png) | [逐次计时](results/S8_mul/latency.csv) | [归档](https://github.com/HiSysCore/maixcam2-ai-practice/releases/download/ax620e-evidence-2026-12-06/vector-width-types-s8-mul-evidence.tar.gz) |

## INT8 乘法是否调用了卷积单元

读取原测试编译出的 axmodel，从 ONNX 容器提取 `*_neu` 微码，用 Pulsar2 7.0-patch1 自带的 AX620E dispatcher 模拟器回放，打开 `debug_cfg`。三个模型均使用原实板输入，回放输出与各自保存的实板输出逐字节一致。这里计数的是微码回放时的配置启动，区别于前文测得的实板时间。

| 模型 | 回放中实际启用的计算路径 | CONV 的 compute_start 次数 |
|---|---|---:|
| S8 仅乘，4096 元素，24 步 | 48 次 TENG 的 `fma_int_en=1`，另有 4 次端口类型转换 | 0 |
| S8 仅加，同规模 | 48 次 `fma_float_en=1` 且 `fma_float_cfg.adder_en=1`，另有 4 次类型转换 | 0 |
| 固定权重 1×1 Conv，256 个位置、256 输入及输出通道 | 两条卷积队列均出现 `conv_core.start_cfg.compute_start=1`，另有 TENG 任务 | conv0、conv1 各 4 次 |

上表中的 fma_float 是厂商寄存器组名，单凭该名字无法断定加法内部每一级的精度。就可见调度而言，两个 S8 元素的乘法、加法选择了 TENG 内不同的数据通路。对全部 44 个 S8 纯乘模型汇总编译器 `npu-unchunked` 视图，1320 个任务位于 teng0，352 个位于 sdma0，未出现 conv0/conv1 任务。

按编译器 trace，连续向量从 2048 增至 4096 元素时，单个 AxMul 任务从 116.25 ns 增至 196.25 ns，即增加 64 个 800 MHz 周期；单个 AxAdd 从 360 ns 增至 680 ns，即增加 256 周期。增量斜率分别为 32 和 8 个元素/周期，与实板的有效吞吐相符。该结果支持 TENG 中存在面向窄整数乘法的高吞吐路径；物理乘法器数量、寄存器宽度以及底层电路共享情况均未测得。

[乘法配置启动日志](dispatch/mul.log.gz) · [加法配置启动日志](dispatch/add.log.gz) · [卷积阳性对照日志](dispatch/conv.log.gz) · [原始 axmodel 回放脚本](dispatch/replay.py) · [厂商对 Neutron v4 执行单元的说明](https://pulsar2-docs.readthedocs.io/zh-cn/latest/neutron/v4/introduction.html)

INT4 纯加法已另行完成实板宽度扫描：有效处理粒度约 8 个元素，连续向量测得 8.13 个元素加法/周期。[S4 加法实板实验](s4_add/README.md)
