# MaixCAM2 上的 AX620E NPU 测试实验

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