# AX630C 实板上的 MatMul 与 1×1 Conv

2026-12-06，MaixCAM2，AX630C，NPU 时钟节点读数 800M，vNPU 关闭。主机用 Pulsar2 7.0-patch1（29f4c81a），目标 AX620E / NPU2。图的输入输出都是 FP32，内部使用 Pulsar2 默认 PTQ；后端 profile 记录了量化乘法和输入输出转换。

## 输入、等价关系与计时

计算 `Y[M,N] = X[M,K] @ W[K,N]`，batch=1，无偏置和激活。将 M 个位置排成 H×W，令 `Xconv[0,k,h,w] = X[h*width+w,k]`，`Wconv[n,k,0,0] = W[k,n]`。1×1 卷积逐位置计算同一长度为 K 的点积。三个规模的空间尺寸分别为 8×8、16×16 和 32×32。

- **原生布局**：MatMul 收发二维行主序张量，Conv 收发 NCHW。输入预先排好；板端计时包括编译进模型的所有转换。两条路径计算相同的数学数据，各自读取的内存排列不同。
- **相同接口**：两者都接收完全相同的二维行主序 X，输出同布局 Y。在固定权重 Conv 图两端加入 Transpose、Reshape，允许 Pulsar2 自由融合或消除，所有保留下来的工作都计时。权重的转置在离线阶段完成。
- **防折叠**：所有图的 X 都是运行时输入。固定 W 用 initializer，动态 W 是独立的第二个运行时输入。两图每对共用相同逻辑输入、权重和四个校准样本。测试另外生成 X、W，先只换 X，再为双输入模型只换 W，逐一核实输出变化并对照 NumPy 的 X @ W。所有编译结果都只有一个 NPU 子图，算子 profile 中保留了乘法内核。
- **实板计时**：同规模两模型同时加载，输入驻留板端。6 轮交替 AB / BA，各模型每轮预热 20 次、记录 100 个同步调用，计时区仅包住 `Layer::run()`（本组单形状调用 AX_ENGINE_RunSync）。计入运行时派发和编译入图的量化、布局处理、计算、反量化。文件读取、模型加载、CMM 分配和写出均在计时区外。P50、P95 从每模型 600 个单次延迟合并计算。属于热态模型延迟，六轮的波动见 CSV。

## 固定权重

单位为 µs，表内为实板 P50。原生加速比为同组 MatMul / Conv；相同接口另行成对复测，使用该组自己的 MatMul 基线。

| M×K×N | 原生 MatMul | 原生 Conv | 原生加速比 | 相同接口 MatMul | 相同接口 Conv | 相同接口 Conv 耗时变化 |
|---|---:|---:|---:|---:|---:|---:|
| 64×64×64 | 65.96 | 52.08 | 1.27× | 69.10 | 71.98 | +4.2% |
| 256×256×256 | 209.29 | 160.96 | 1.30× | 208.08 | 215.31 | +3.5% |
| 1024×256×256 | 664.67 | 468.34 | 1.42× | 646.52 | 676.68 | +4.7% |

后端把固定权重 MatMul 降为 AxQuantizedFullyConnected，把 Conv 降为 AxQuantizedConv。恢复同一逻辑布局后，三个规模、每个规模两组独立激活的三条路径（MatMul、原生 Conv、带适配的 Conv）板端输出全部逐元素相等。相对于 FP32 参考，最大样本相对 L2 误差为 1.23%。相同接口下几微秒到几十微秒的差异应结合轮间波动解读。对于图重写，实际可用的收益取决于上下游能否沿用卷积布局。[原生布局统计](results/summary.csv) · [相同接口统计](results/same_io/summary.csv)

## 动态权重

两个运行时输入均会影响板端输出。MatMul 使用 AxQuantizedMatMul；Conv 使用 AxCalculateQuantizationParams、AxDynamicQuantizeLinear 和 AxDynamicQuantWeightConv。这改变了每次调用包含的量化工作。下表保留动态 Conv 的诊断数据，正确性失败的行不能用来计算等价替换的加速比。

| M×K×N | MatMul P50 / µs | Conv P50 / µs | MatMul 最大样本相对 L2 误差 | Conv 最大样本相对 L2 误差 |
|---|---:|---:|---:|---:|
| 64×64×64 | 73.42 | 115.54 | 1.17% | 103.54% |
| 256×256×256 | 260.91 | 941.61 | 1.20% | 100.82% |
| 1024×256×256 | 722.75 | 1133.79 | 1.24% | 100.87% |

相对 L2 误差为 `norm(Yboard − X@W) / norm(X@W)`，每个规模测了三组输入。针对 64×64×64 第一组随机输入，用官方 ax_run_model 重跑；其输出、自写 SDK 计时程序的输出，以及 Pulsar2 对 compiled.axmodel 的仿真输出，三者 SHA-256 完全相同。该样本在 QuantAxModel 的 Reference 模式下误差为 1.09%，编译后仿真和实板均为 103.54%。板端另测 W=I 和 W=−I，分别与 X、−X 比较，相对 L2 误差均为 101.32%。这些观测将异常范围缩小到本版本此配置的编译后执行路径，具体的后端成因尚未定位。[逐样本校验及输出哈希](results/accuracy.csv) · [原始日志、逐算子 profile 与诊断输出](https://github.com/HiSysCore/maixcam2-ai-practice/releases/download/ax620e-evidence-2026-12-06/matmul-conv-evidence.tar.gz)

## 复现入口

- `prepare.py <工作目录>` 生成模型、配置、校准 tar、运行时输入和 NumPy 参考，也会对原生图运行 ONNX Runtime 等价检查。`wrap_conv.py <工作目录>` 生成相同接口的固定权重 Conv。
- 用本机 `~/toolchains/pulsar2/qwen35-2b-ax620e-local/pulsar-python` 执行以上脚本。进入每个含 `model.onnx` 的模型子目录，执行 `~/toolchains/pulsar2/7.0-patch1/ax_pulsar2_7.0_patch1_lite_package/bin/pulsar2-local build --config config.json --input model.onnx --output_dir build`。
- `bench.cpp` 复用 `edgecompute/maixcam2-qwen35-2b/runtime/board_layer.hpp`。本机交叉编译命令如下。将 bench、各模型的 `build/compiled.axmodel` 和 `sample*/` 拷到板端，保持目录结构。
- 每一对模型在板端运行，例如 `LD_LIBRARY_PATH=/opt/lib ./bench m256_k256_n256_fixed_mm m256_k256_n256_fixed_conv > m256_k256_n256_fixed.log`。程序会在各模型目录生成 `out*.bin`。相同接口实验在 `same_io/` 下运行同名配对，MatMul 目录复用上一级的基线模型。将日志和输出传回对应主机目录。
- `summarize.py <工作目录> <结果目录>` 校验输出、检查后端分区和乘法内核，并生成按次、按样本及汇总三个 CSV。相同接口实验使用 `summarize.py <工作目录>/same_io <结果目录>/same_io --same-io`。

```bash
sdk="$HOME/toolchains/pulsar2/qwen35-maixcam2-runtime"
edge="$HOME/myProject/edgecompute"
"$sdk"/arm-gnu-toolchain*/bin/aarch64-none-linux-gnu-g++ -O2 -std=c++17 \
    -I "$sdk/maixcam2-msp/include" -I "$edge/maixcam2-qwen35-2b/runtime" \
    "$edge/AX620E/experiments/matmul_conv/bench.cpp" -L "$sdk/maixcam2-msp/lib" \
    -Wl,--allow-shlib-undefined -lax_engine -lax_sys -o bench
```

## MatMul 最终下发的微码

对原来三种规模、两种权重来源的六个 MatMul 产物，以 sample0 输入回放 axmodel 中的 AX620E dispatcher 微码。六次输出都与保存的实板 out0.bin 逐字节一致。固定权重走 `AxQuantizedFullyConnected`，运行时右矩阵走 `AxQuantizedMatMul`。六者都向 `conv0.Core` 和 `conv1.Core` 发出 `conv_core.start_cfg.compute_start = 1`。两者是微码回放标出的执行队列；仅凭队列名不能推断物理核心数。

以 M=K=N=256 为例，固定权重的后端矩阵输入为 U8 激活与 S8 常量权重，动态右矩阵的两个量化输入都是 S8，两者的核心输出均为 U8，再转回模型接口要求的 FP32。动态右矩阵的 trace 还显示 teng0 为量化后的 W 做转置，转置结果成为 CONV 加载任务的输入。SDMA 负责数据搬运，TENG 也承担输入量化和输出反量化。

| 来自 CONV Core 轨的解码事件 | 寄存器作用 | 固定 W 次数（conv0 + conv1） | 动态 W 次数（conv0 + conv1） |
|---|---|---:|---:|
| `LDI 002 <= 00000002` | `cfg.conv.conv_core.start_cfg.load_start = 1` | 24 + 24 | 8 + 8 |
| `LDI 002 <= 00000001` | `cfg.conv.conv_core.start_cfg.compute_start = 1` | 12 + 12 | 4 + 4 |

这些是两个 256 案例中观测到的启动指令。微码流还包含层参数、量化与数据搬运配置以及等待操作。一条计算启动会执行已经配置好的分块计算，启动次数不能直接换算成乘加次数或实板延迟。[六模型回放汇总](results/dispatch/starts.csv) · [逐队列解码计数](results/dispatch/instructions.csv) · [固定 W 完整微码轨迹](results/dispatch/m256_k256_n256_fixed_mm.trace.json.gz) · [动态 W 完整微码轨迹](results/dispatch/m256_k256_n256_dynamic_mm.trace.json.gz)

复现时在独立工作目录运行 Pulsar Python，以 `--dump-trace` 调用现有的回放脚本，并提供对应的 `build/compiled.axmodel`、`sample0` 和 `out0.bin`。[微码回放脚本](../vector_width/types/dispatch/replay.py)
