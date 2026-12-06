# MaixCAM2 上的 AX620E NPU 与 ONNX 图重写

2026-12-06 在本机和实板完成首次验证。板卡使用 AX630C，Pulsar2 的编译目标为 `AX620E`。最早的记录从两个可复现实验开始：一个把编译器拒绝的 Softsign 改写到 NPU 上执行，另一个用卷积测量计算与搬运的重叠，并验证一种看似有用的改写实际生成完全相同的机器模型。

## 实验平台

| 项目 | 本次读取或验证的值 |
| --- | --- |
| 板端连接 | SSH，复现命令中的 BOARD_IP 用实际地址替换 |
| 芯片和板型 | `/proc/ax_proc/chip_type` 为 `AX630C_CHIP`，`board_id` 为 `AX630C_MAIXCAM2_SOM_4G`，设备树 compatible 为 `axera,ax620e` |
| 软件 | Ubuntu 22.04，Linux 4.19.125 aarch64，AXEngine 2.10.1s，`/opt/bin/ax_run_model` 2.5.0a |
| 运行条件 | 板端 NPU 时钟节点读数 `800M`，vNPU 为 `disable`；实验按 NPU2 编译，板端显示 Full |
| 主机工具链 | `~/toolchains/pulsar2/7.0-patch1/ax_pulsar2_7.0_patch1_lite_package/bin/pulsar2-local`，实测版本 7.0-patch1，commit `29f4c81a` |
| 另一安装 | `~/toolchains/pulsar2/6.0/ax_pulsar2_6.0_lite_package/bin/pulsar2`，本次只定位，实验均用 7.0-patch1 |

## 算力、执行单元与流水

AX630C 的 Neutron v4 标称峰值为 **3.2 TOPS @ INT8** 和 **12.8 TOPS @ INT4**。计算卷积的有效吞吐可用 `2 × N × Hout × Wout × Cout × (Cin / groups) × Kh × Kw / 板端耗时`，并注明一次乘加计两次操作。与峰值比较时应确认量化精度、是否把 I/O 转换算进时间、以及 padding 位置按稠密卷积还是有效乘加计数。[AX630C 产品简报](https://www.axera-tech.com/sites/default/files/2026-02/20260203120527_765.pdf)

Neutron v4 有一个物理 NPU Core。CONV 执行卷积，TENG 执行张量或向量运算，SDMA 负责搬运。片上存储 OCM 用来暂存输入、权重和中间结果。一个 ONNX 节点可以被拆成多个硬件任务。前一块数据到达 OCM 后可以开始计算，后续数据的搬运能否与计算重叠，取决于数据依赖、可用缓冲和执行单元。两条逻辑 vNPU 也可通过时分复用交错计算和搬运。NPU1 对应单个逻辑 vNPU 的编译资源，NPU2 对应完整资源。两条逻辑 vNPU 共享物理资源，不能据此把峰值乘二。[Neutron v4 结构与工作模式](https://pulsar2-docs.readthedocs.io/zh-cn/latest/neutron/v4/introduction.html)

本课题能直接研究的是**任务级流水**。编译器的 trace 记录 lane、开始时间、持续时间和依赖，能检查哪些加载遮住了哪些计算、哪里发生 DDR 回写。底层指令的发射宽度、流水级数、逐指令延迟在本次核对的资料中没有明确数值。trace 的 lane 数量也不能直接用于推断物理核心数。[Pulsar2 trace 说明](https://pulsar2-docs.readthedocs.io/zh-cn/latest/other_tools/profiling.html)

### 卷积实验与 overlap

输入为 FP32 NCHW `[1,32,64,64]`，卷积有 64 个输出通道、3×3 核、stride 2，后接 ReLU，输出为 `[1,64,32,32]`。两张 opset 13 图共用权重和四个合成校准样本。原图用 `SAME_UPPER`，另一张显式指定 `pads=[0,0,1,1]`。总填充量沿高宽各为 1，所以各自在末端补 1。在八个独立合成输入上，两图的 ORT CPU 输出逐元素相等。

| 指标 | 观测结果 |
| --- | --- |
| 编译分区 | 两者均生成 1 个 NPU 子图 |
| 编译产物 | 两个 axmodel 的 SHA-256 都是 `416ca8a1ce1caca6d0be941daf3ac918653d526df64b843a46444aa7f5459b17`，trace 也逐字节相同 |
| 编译器时间线 | 总跨度 154.068 µs，计算 lane 活跃区间并集 50.565 µs，SDMA 活跃区间并集 127.278 µs |
| 计算与搬运重叠 | 交集 23.775 µs，占 SDMA 活跃时间 18.68% |
| 同一产物板端测速 | 预热 10 次，测量 100 次；中位 0.201 ms，平均 0.206 ms，P95 0.238 ms |

计算公式为 `|C ∩ D| / |D|`。C 是所有 CONV、TENG 区间的并集，D 是 SDMA 区间的并集。脚本只取 `npu-unchunked` 视图，避免把同一任务的其他展示轨重复计数。这里的 C 包括 I/O 量化、反量化等 TENG 工作，D 包括输出写回。若研究权重预取，须再按任务名称和缓冲类型筛选。18.68% 来自离线 cycle model；板端数据提供整图耗时，不能反推出每个任务的真实起止时间。[原始 trace](experiments/evidence/conv-trace.json) · [逐算子 profile](experiments/evidence/conv-op-profile.csv) · [板端计时](experiments/evidence/conv-board.log)

## 从算子支持到图重写

官方 AX620E 表覆盖 AX630C 与 AX620Q，以 ONNX opset 11 起列出算子和属性约束。在线 latest 页面会更新，本机结论绑定到 7.0-patch1。下面是设计规则时最有用的几个边界，完整清单见厂商附录。[AX620E 算子与属性表](https://pulsar2-docs.readthedocs.io/zh-cn/latest/appendix/op_support_list_ax620e.html)

| 算子 | 编写规则时需要检查的条件 |
| --- | --- |
| Conv | 表中列出显式 padding。静态尺寸可预先展开 SAME。本机卷积对照实验说明前端已能处理该组输入的 SAME_UPPER。 |
| Gather | 表中限制 indices 为一维。对静态多维 indices 可尝试先展平，Gather 后依照 ONNX 的 axis 和索引形状恢复输出。 |
| Pow | 表中要求指数为标量 initializer。静态指数 2 可测试 `Mul(x,x)`；其他指数单独验证。 |
| ArgMax / ArgMin | 检查 `select_last_index`；含重复极值的数据可以检出错误的 tie-breaking。 |
| LayerNormalization | 表中 axis 限制为末维。ONNX 对 axis 起的整个后缀归一化，移动单个轴可能改变归一化集合。 |
| Pad / Resize | 检查 Pad 的填充模式，以及 Resize 的插值、坐标和舍入语义。沿边界取样能发现形状一致但值不同的改写。 |

### 已验证的第一条规则

`rewrite_softsign.py` 对默认域、类型可确定为 FP32 的 Softsign 做 `x / (1 + Abs(x))` 分解，保留原输出张量名。原型面向平坦推理图，其他算子交给 Pulsar2 检验。实验使用 opset 13 和固定输入 `[1,32,64,64]`。

| 检查 | 结果 |
| --- | --- |
| 原图编译 | 7.0-patch1 在前端报告 `dont support Softsign opr` |
| 改写后编译 | Abs、Add、Div 组成的图编译为 1 个 NPU 子图并在 MaixCAM2 执行 |
| 浮点等价性 | 八个固定种子测试输入，含零和负数；ORT CPU 对原图与改写图的最大绝对差为 5.96×10⁻⁸ |
| 板端量化误差 | 取第一个独立测试输入的 131,072 个输出，与原图 FP32 参考比较，平均绝对误差 0.006406，P99 为 0.017847，最大值 0.020109 |

这条规则解决了一个真实的编译失败。原图没有可运行的 axmodel，所以没有板端加速比。合成校准集适合验证链路；业务模型的量化可接受性应根据其代表性数据与任务指标判断。[原图编译日志](experiments/evidence/softsign-build.log) · [重写后编译日志](experiments/evidence/lowered-build.log) · [板端输出](experiments/evidence/softsign-output.bin.gz)

## 本机复现

从仓库根目录执行以下命令，输出写入新建的临时目录。标准库脚本使用 `~/base/bin/python`，需要 ONNX、NumPy 和 ORT 的步骤复用本机已有的 Pulsar Python 环境。

```bash
project="$PWD/AX620E"
export QWEN35_PULSAR2_PACKAGE=/path/to/ax_pulsar2_7.0_patch1_lite_package
pulsar="${PULSAR2:-$QWEN35_PULSAR2_PACKAGE/bin/pulsar2}"
py="$PWD/maixcam2-qwen35-2b/qwen-2b-inference/compiler/pulsar-python"
cd "$(mktemp -d)"
"$pulsar" version
"$py" "$project/experiments/prepare.py"
"$py" "$project/rewrite_softsign.py" softsign.onnx lowered.onnx
gzip -dc "$project/experiments/evidence/softsign-output.bin.gz" > board_softsign.bin
"$py" "$project/experiments/check_softsign.py"
for variant in original explicit lowered; do
    "$pulsar" build --input "$variant.onnx" --config build.json --output_dir "$variant" || break
done
sha256sum {original,explicit}/compiled.axmodel
"$HOME/base/bin/python" "$project/experiments/overlap.py" explicit/compiler/debug/subgraph_npu_0/b1/trace.json
```

要复现原始失败，单独运行 `"$pulsar" build --input softsign.onnx --config build.json --output_dir softsign`。配置文件已显式指定 `target_hardware=AX620E`、`npu_mode=NPU2` 和 `compiler.npu_perf=true`。板端测速命令为 `ax_run_model -m compiled.axmodel -v 0 -w 10 -r 100`。重做精度测量时，把 `test_input.bin` 放在板端 `input/0/x.bin`，将单行 `0` 写入 `list.txt`，创建 `output/0`，执行 `ax_run_model -m lowered/compiled.axmodel -i input -o output -l list.txt`。把生成的 `output/0/y.bin` 作为主机的 `board_softsign.bin` 再运行比较脚本。[AX620E 官方编译与运行示例](https://pulsar2-docs.readthedocs.io/zh-cn/latest/user_guides_quick/quick_start_ax620e.html)

## 源码、数据和原始归档

- Softsign 前后图和卷积 padding 对照见 [graphs](graphs/)。
- 各实验的 README、绘图脚本、CSV 和图表直接随仓库提供。
- 大体积原始日志、编译产物及 trace 见 [实验证据发布](https://github.com/HiSysCore/maixcam2-ai-practice/releases/tag/ax620e-evidence-2026-12-06)。[归档清单](evidence-manifest.csv) 给出下载文件与原实验路径的对应关系及 SHA-256。
- 使用自定义的 Pulsar2 启动器时，通过 PULSAR2 指定路径。需使用 SDK Python 的脚本默认复用推理目录中的 pulsar-python，也可以指定 PULSAR_PY。

## 下一阶段的研究设计

[MaixCAM2 ONNX→ONNX 编译器：规则、缺失实验、CPU/NPU overlap 与八周实施计划](docs/onnx_compiler_plan.md)

1. **建立按配置索引的支持矩阵。** 记录 domain、opset、dtype、shape、常量输入、属性、版本、编译分区与板端结果。用“原图失败、改写成功”的样本统计覆盖增量，用“产物相同”的样本识别重复劳动。
2. **按图依赖生成优化候选。** 从相邻 Transpose 的置换复合与抵消开始，再考虑将逐元素激活移过布局变换。逐项检查广播轴、多消费者、图输出和量化节点。单纯交换拓扑独立节点在 ONNX 文件中的顺序，通常不足以约束 Pulsar2 的后端调度。
3. **同时验收精度和速度。** 先做 ONNX checker、形状推断与 ORT 差分，再用完全相同的校准样本编译，检查所有推理分区的实际后端。两方都可运行时，在同一板上交替测试 A/B，多轮报告中位数、P95 和波动。把速度与端到端任务精度都作为采纳候选的条件。
4. **把流水问题变成可测量假设。** 固定精度、模式和 I/O 格式，分别扫描卷积通道数、空间尺寸与分支宽度。比较计算活跃率、搬运覆盖率、DDR swap 和板端延迟；当显式分块增加 overlap 却让延迟上升时，检查附加搬运、边界处理以及 OCM 占用。单模型内部的任务重叠与双 vNPU 的跨任务交错应分开实验。

## MatMul 与 1×1 Conv 实板对照

固定权重时，原生布局下测得 1.27–1.42 倍加速，但保留原二维行主序输入输出后，三个规模均未测得加速。动态权重 Conv 在当前配置下出现可复现的数值异常。工作负载、同步计时范围与逐样本正确性检查见[矩阵乘实验记录](experiments/matmul_conv/README.md)。

## FP32 向量处理粒度

用 30 阶泰勒多项式扫描 n=2…20，每个长度实板计时 20 次。Pulsar2 的 TENG 单任务估算在 n=9、17 处出现台阶；本次板端同步延迟未分辨出该台阶。[原始计时、图表与实验记录](experiments/taylor_vector/README.md)

## 向量宽度的实板验证

将 FP32 加乘的跨档代价放大到 128 行，实板在 8→9、16→17、24→25、32→33 四处都出现约 7 µs 的台阶。连续向量的吞吐斜率为每周期 7.77 个元素运算，支持该路径有效宽度为 8 个 FP32 元素。[方法、原始数据与适用范围](experiments/vector_width/README.md)

## 卷积通道对齐

64×64 空间上的单层 1×1 量化卷积完成 10×10 通道网格实测。输入、输出编码块分别对应 16 和 8 个通道，整层延迟还受输出通道分块和 DDR 写回方式显著影响。[热力图、边界数据与 padding 空槽率](experiments/conv_channels/README.md)

## MAC 阵列空间维度

长短卷积链的差分表明，32 输入、32 输出通道时，宽 16→17 的代价随图像高度增长。相同 MAC 数、不同纵横比的实板延迟可相差数倍。微码进一步区分了分块变化与计算启动次数变化。[空间分块、有效吞吐和后续判别实验](experiments/conv_spatial/README.md)

## MAC 阵列归约与输出并行

等 MAC 数的单层卷积显示：增加归约通道主要拉长单次 CONV 任务，增加输出通道主要改变输出分块与任务数。两种形状在 K=576→577 时都出现片上部分和读回。实板增量吞吐接近 2048 个 INT8 MAC/周期，但尚不能唯一确定物理阵列行列数。[归约阈值、跨卷积核对照和成本模型](experiments/conv_mac/README.md)

## 1×1 卷积的精度与等效 MatMul 吞吐

在所测形状中，INT8/UINT8 的 CONV 达到约 2000 MAC/周期，双 4 位在对齐的大形状上达到约 7700 MAC/周期。原生 BF16 图和 FP32 的 1×1 卷积经当前工具链派发到 TENG，不是 CONV 阵列的浮点吞吐。[分精度实板计时与换算](experiments/conv_precision/README.md)

INT4 权重配 INT16/UINT16 激活可在 CONV 上保留 4 位权重执行；配 FP16/BF16 时，本版工具链在编译时把权重展开为 FP32，再由 TENG 执行。[W4A16 对照与部署产物核验](experiments/conv_precision/W4A16.md)

## 双算子 OCM 有效水位

两条轻量 U8 串联图的中间激活从 2,330,624 B 增至 2,330,880 B 时，编译器开始整块溢写 DDR，实板有效吞吐约减半。更大的形状可以通过重新分块避开溢写。NPU2 分配表的 OCM 区域为 2,519,040 B，其中 65,536 B 为运行时保留。[水位扫描、板端配对差和编译预算对照](experiments/ocm_watermark/README.md)
