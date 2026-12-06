# AX620E（AX630C）NPU 性能测试与微架构逆向分析

本目录存放面向 **MaixCAM2（板端芯片 `AX630C_CHIP`，设备树 `axera,ax620e`）** 的 NPU 微基准实验程序、微码/Trace 审计脚本与实测数据。所有硬件参数结论均经 **MaixCAM2 实板计时 + 模拟器微码回放 + 独立数值参考逐字节校验** 交叉验证。

> **状态**：持续更新中（Ongoing）。下文汇总截至目前（11 项已完成实验）测得的 NPU 微架构参数与 Pulsar2 编译器特性，后续新增实验将同步补充至本表与 `experiments/`。

---

## 1. 测试平台与统一口径

| 项目 | 参数 |
|---|---|
| 测试设备 | MaixCAM2（`AX630C_CHIP` / `axera,ax620e`，AArch64） |
| NPU 运行模式与频率 | `AX620E / NPU2`，`vnpu=disable`，板端 NPU 参考时钟锁定 **800 MHz**（1 周期 = 1.25 ns） |
| 标称规格 | 1 个物理 NPU Core；标称 **3.2 TOPS @ INT8**、**12.8 TOPS @ INT4** |
| 编译工具链 | Pulsar2 `7.0-patch1`（commit `29f4c81a`） |
| 核心测量方法 | 复用片上权重的**长短链差分法**（消除驱动调用与外部 DDR 固定开销）+ 乱序交替采样（`taskset -c 1`）+ 逐字节输出核验 |

---

## 2. NPU 总体微架构概览

```text
                         ┌────────────────────────────────────────────────────────────┐
                         │                  AX620E / AX630C NPU Core (800 MHz)        │
                         │                                                            │
  ┌───────────┐          │  ┌────────┐      ┌──────────────────────────────────────┐  │
  │           │ ~6.4GB/s │  │        │      │      片上共享内存 OCM (SRAM)          │  │
  │    DDR    │◄────────►│  │  SDMA  │◄────►│  NPU2 分配表: 2,460 KiB (2.40 MiB)    │  │
  │  (实测约  │ 连续带宽  │  │ (支持  │      │  运行时保留:     64 KiB              │  │
  │ 6.0-6.2   │          │  │ 双缓冲) │      │  可分配预算:  2,396 KiB (2.34 MiB)    │  │
  │  GB/s)    │          │  └────────┘      │  整块溢写水位: ~2.223 MiB (约 95%)    │  │
  └───────────┘          │                  └──────────┬────────────────┬──────────┘  │
                         │                             │                │             │
                         │             ┌───────────────▼───────┐  ┌─────▼──────────┐  │
                         │             │    CONV 矩阵/卷积单元   │  │ TENG 向量单元   │  │
                         │             │  两套对称独立硬件流水:  │  │ • fma_float/   │  │
                         │             │  • conv0 (~1024 MAC/c)│  │   adder: 8宽   │  │
                         │             │  • conv1 (~1024 MAC/c)│  │ • fma_int:     │  │
                         │             │  合计: 2048 INT8 MAC/c│  │   32宽(INT8乘) │  │
                         │             │  (W4A4 合计 8192)     │  │                │  │
                         │             └───────────────────────┘  └────────────────┘  │
                         └────────────────────────────────────────────────────────────┘
```

---

## 3. TENG（张量 / 向量计算单元）

微码回放与长短链实板台阶表明，TENG 内部针对**通用浮点/加法**和**整数乘法**存在两条宽度不同的算术通路（详见 [vector_width](experiments/vector_width/README.md)、[types](experiments/vector_width/types/README.md)、[s4_add](experiments/vector_width/types/s4_add/README.md)）：

| 内部通路（微码使能位） | 已测数据类型与算子 | 有效向量宽度 | 连续向量实测吞吐（元素/周期） | 800 MHz 等效算力 | 备注 |
|---|---|---:|---:|---:|---|
| **`fma_float` + `adder`** | FP32 加乘 | **8 元素**（32 B） | **7.77** | ~6.4 GOPS（单算子） | `8→9, 16→17, 24→25, 32→33` 实板复现 ~7.2 µs 台阶 |
| **`fma_float` + `adder`** | BF16 加乘 | **8 元素** | **7.94** | ~6.4 GOPS | 未按 16-bit 打包翻倍 |
| **`fma_float` + `adder`** | INT8（S8）加法 | **8 元素** | **7.80** | ~6.4 GOPS | 经 `fma_float_en + adder_en` 执行 |
| **`fma_float` + `adder`** | INT4（S4）加法 | **8 元素** | **8.13** | ~6.4 GOPS | `[-8, 7]` 饱和；`16→18, 32→34, 48→50` 复现台阶 |
| **`fma_int`** | **INT8（S8）乘法** | **32 元素**（256 bit） | **32.73** | **~25.6 GOPS** | `32→33, 64→65` 实板台阶；0 次 CONV 启动 |
| 未支持 | INT4（S4）逐元素乘法 | — | — | — | Pulsar2 7.0-patch1 后端拒绝编译 |
| **`fma_float`（退化路径）** | FP32 / BF16 `1×1 Conv` | **8 元素** | **7.818 MAC/周期** | **0.0125 TOPS** | 浮点卷积不走 CONV，BF16 权重编译期展开为 FP32 |

- **架构推断**：`fma_float` 无论输入 32/16/8/4-bit 均锁定 8-lane（推测为 8×32-bit 通用标量/浮点向量管线），而 `fma_int` 在 256-bit 通路上实现 32×8-bit 打包整数乘法。

---

## 4. CONV（矩阵 / 卷积计算单元）

固定权重 `Conv`、固定/动态权重 INT8 `MatMul` 均派发至 CONV 执行（[matmul_conv](experiments/matmul_conv/README.md)）。

### 4.1 独立双引擎结构（`conv0` + `conv1`）

通过将同一张 ONNX 卷积链分别编译为 `both`、`conv0_only`（`conv1=0`）与 `conv1_only`（`conv0=0`）并在 MaixCAM2 上隔离实测（[conv_dual_queue](experiments/conv_dual_queue/README.md)）：
- 在单任务分块与启动次数逐个完全一致的 `3×3` 基准（`8×64, C=64`）上，`conv0_only` = **190.27 µs（992.0 MAC/周期）**、`conv1_only` = **190.31 µs（991.8 MAC/周期）**（对称比 **0.9998**），双队列并行 `both` = **95.25 µs（1981.6 MAC/周期）**，实测加速比 **1.998×**。
- 在 W8A8（1×1 / 3×3）、W4A8、W4A4 全部 6 组隔离测试中，双队列加速比稳定在 **1.93×–2.20×**，证实 **`conv0` 和 `conv1` 是两套完全对称、可真正并行执行硬件乘加的独立计算流水**，且每套引擎内部各自具备 4-bit 打包能力。

### 4.2 全精度算力矩阵（800 MHz，1 MAC = 2 Ops）

| 精度组合（W/A） | 实际执行单元 | 单引擎推算（MAC/周期） | 双引擎理论峰值 | 单引擎实板较高值 | 双引擎实板较高值（折合 TOPS） |
|---|---|---:|---:|---:|---:|
| **W4A4**（`S4×S4`） | CONV | 4096 | **8192**（13.11 TOPS） | **3992.6** | **7697**（**12.32 TOPS**，`4096×128×128`） |
| **W4A8**（`U8×S4`） | CONV | 2048 | **4096**（6.55 TOPS） | **1949.9** | **4085**（**6.54 TOPS**，`4096×64×64`） |
| **W8A8**（`S8/U8×S8/U8`） | CONV | 1024 | **2048**（3.28 TOPS） | **992.0** | **2052**（**3.28 TOPS**，`4096×32×32`） |
| **整数 W4A16 / W8A16**（`INT16/U16` 激活） | CONV | ~512 | **~1024**（~1.64 TOPS） | — | **1024 / 1017**（**~1.64 TOPS**） |
| **浮点 W4A16 / BF16 / FP32** | **退化到 TENG** | — | 8（0.0128 TOPS） | — | **7.818**（**0.0125 TOPS**） |
| **INT8 3×3 DWConv**（带宽受限） | CONV | — | 受 6.4 GB/s 墙限制 | — | **31–32**（比 Dense 满块低 63–66×） |

> **关键发现**：整数 W4A16 在微码中确实保留 4-bit 权重，但与 W8A16 吞吐几乎相同（差距 < 2%），其收益主要是**权重存储与搬运减半**；浮点 W4A16（FP16/BF16 激活）会在编译期把 INT4 权重反量化展开成 FP32 并交给 TENG（[W4A16.md](experiments/conv_precision/W4A16.md)）。

### 4.3 排布规模与三维分块粒度（INT8 `U8×S8` 主路径）

| 维度 | 微码配置粒度 | 实测计算台阶 / 特征 | 说明 |
|---|---|---|---|
| **局部空间宽度 $W_{\text{tile}}$** | 按局部块计费 | **8 列一档** | `1×1`（`8+8→8+9`）与 `3×3`（`8→9, 16→17, 24→25` 均增 ~22.9 µs）独立复现 |
| **归约输入通道 $C_{\text{in}}$（$K$）** | `ICB = 16` 通道/块 | **32 通道一档**；$K = 576 \to 577$ 触发 Split-K | 增加 $K$ 拉长单任务累加轮次；Split-K 在 OCM 写回 **4 B/元素**部分和并读回累加 |
| **输出通道 $C_{\text{out}}$（$N$）** | `OCB = 8` 通道/块 | 典型单任务 **32 槽**（`OCB=4`） | 增加 $N$ 主要向 `conv0/conv1` 多发任务；`Cout=63→64` 因写回从跨步变连续整层快 **2.05×** |
| **单任务周期成本模型（`1×1`）** | — | $63 + 8 \cdot H_{\text{tile}} \cdot \lceil W_{\text{tile}}/8 \rceil \cdot \lceil \text{ICB}/2 \rceil \cdot \lceil \text{OCB}/4 \rceil$ | 满槽对应单队列 **1024 MAC/周期**（与 `8(W) × 16(Cin) × 8(Cout)` 等效吞吐一致） |

- **严谨边界**：单引擎 1024 INT8 MAC/800 MHz 参考周期已由实板证实，但其物理实现究竟是“1024 MAC @ 800 MHz”还是“512 MAC @ 1.6 GHz 高频复用”，以及乘法器物理拓扑（脉动阵列 vs 点积树），仍需硬件本地时钟计数器进一步验证。

---

## 5. 片上共享内存（OCM / SRAM）与 DDR 带宽墙

通过两层轻量串联扫描 + 固定图 32 B 预算夹逼实验（[ocm_watermark](experiments/ocm_watermark/README.md)）及带宽对照（[fusion_wall](experiments/fusion_wall/README.md)）：

- **管理属性**：片上高速内存为**编译器静态寻址管理的 OCM（Scratchpad SRAM）**，非硬件透明 Cache。
- **精确容量（AX630C `NPU2` 模式）**：
  - 分配表总区域：**2,519,040 B（2,460 KiB ≈ 2.40 MiB）**（`NPU1` 模式为 `786,432 B = 768 KiB`）；
  - 运行时保留区：**65,536 B（64 KiB）**；
  - 编译器可分配预算：**2,453,504 B（2,396 KiB ≈ 2.34 MiB）**；
  - 整块中间激活无溢写水位线：**2,330,624 B（≈ 2.223 MiB，约可分配预算的 95%）**；多 256 B（或预算少 32 B）即触发整块 `ddr_swap` 写入 DDR 并读回，实板有效吞吐骤降约 **48.5%–51.5%**。
- **外部 DDR 有效带宽墙**：上限约 **6.4 GB/s**，大尺寸连续转置实板测得 **6.04–6.21 GB/s**；单层 INT8 3×3 DWConv 在无溢写情况下仅比同字节纯搬运多花 6%–13%。

---

## 6. Pulsar2 编译器调度与优化特性

### 6.1 片上 OCM 双缓冲 / 多槽环形缓冲（[double_buffer](experiments/double_buffer/README.md)）

Pulsar2 **能自动生成基于 OCM 的 2 槽乒乓与 4–5 槽环形缓冲**，在 MaixCAM2 实板上真实实现 `SDMA` 与 `CONV` 并发流水：

- **直接地址证据**：`4096×1024×1024`（`NPU2`）输出块严格按 `A → B → A → B` 交替复用 2 个 256 KiB OCM 槽；`16384×512×512` 循环复用 4 个 OCM 槽。
- **实板三路分解验证（`16384×512×512`，4.295 GMAC + 16.25 MiB DDR）**：纯 CONV 耗时 **3.07 ms**，连续 DDR 搬运理论下界 **~2.75 ms**（纯转置实测 3.47 ms），实际整层 MatMul 仅 **3.21 ms**，实板隐藏约 **95%** 的连续 DDR 搬运延迟（相对无重叠串行加速 **~1.81–2.04×**）。
- **多层大权重流式预取（6 层独立权重 `256×1024×1024`，+6.09 MiB 权重）**：trace 重叠 **99.5%**，实板差分 **1.28 ms**，把 6 MiB 权重读取几乎完全藏在 1.61 GMAC 计算后面。
- **何时能 / 不能有效双缓冲**：
  - **能**：静态权重的大 `M` 矩阵乘或大权重多层链，只要 OCM 容得下 `常驻权重 + 2×输入块 + 2×输出块`（如 `4096×512×512` 压到 `512 KiB` 仍可维持精确 2 槽乒乓与 93.4% 重叠）。
  - **退化 / 失效**：
    1. **小矩阵单块（`X=1/1, Y=1/1`）**：首尾搬运无法隐藏，重叠降至 **39%–57%**；
    2. **OCM 放不下完整权重 + 双缓冲**（如 `4096×512×512` 压到 `320 KiB`，或 `NPU1` 768 KiB 跑 `4096×1024×1024`）：被迫多维分块反复重读权重 **4–4.7×**，实板慢 **1.87–2.74×**；
    3. **超大 `K` 触发 Split-K（如 `K=2048`）**：4B 部分和挤占 OCM，权重重读 2×，重叠跌至 **67.0%**；
    4. **动态权重 2D `MatMul`**：`TENG` 转置权重引入跨引擎屏障 + 大量 `ddr_swap`，重叠暴跌至 **25.2%–50.0%**。

### 6.2 算子融合、布局与胶水算子代价（[fusion_wall](experiments/fusion_wall/README.md)、[matmul_conv](experiments/matmul_conv/README.md)）

- **ReLU 硬件融合**：普通 ONNX 量化前端下 `Conv + ReLU` 由 CONV 无符号输出饱和直接实现，无独立 TENG 任务。
- **隐蔽的 `Reshape` 杀手**：大张量（`224×224×32`）中间插入 `Reshape` 虽不产生计算任务，却会打断上下游分块导致中间张量整块往返 DDR（额外读/写各 1.6 MB，实板多花 **+508–511 µs**，ReLU 融合被打断后整层慢 **1.70×**）。
- **`Cast` 与等量 `Transpose`**：`S8→S16→S8` 留在片上无 DDR 溢写但有 TENG 计算开销（+60–318 µs）；互逆 `Transpose` 被编译器完全消除。
- **`MatMul` vs `1×1 Conv`**：固定权重且上下游沿用卷积布局时，`1×1 Conv` 比原生 2D `MatMul` 快 **1.27–1.42×**；强制保留二维接口则无加速。

---

## 7. 实验目录索引

| 方向 | 目录 | 核心内容 |
|---|---|---|
| TENG 向量 | [taylor_vector](experiments/taylor_vector/README.md) | 30/80 阶泰勒多项式 FP32 探索 |
| TENG 向量 | [vector_width](experiments/vector_width/README.md) | FP32 / BF16 / S8 加乘 / S4 加法实板宽度台阶与 `fma_int` 微码核验 |
| CONV 映射 | [matmul_conv](experiments/matmul_conv/README.md) | 固定/动态 `MatMul` 与 `1×1 Conv` 实板对比及微码派发验证 |
| CONV 粒度 | [conv_channels](experiments/conv_channels/README.md) | `Cin × Cout` 10×10 扫描、微码 `16/8` 编码与 `63→64` 跨步写回 |
| CONV 粒度 | [conv_spatial](experiments/conv_spatial/README.md) | 空间局部宽 8 列台阶与等计算量形状对照 |
| CONV 粒度 | [conv_mac](experiments/conv_mac/README.md) | 归约轴/输出轴分离、Split-K `576→577` 边界、`3×3` 8 列复现与成本模型 |
| CONV 算力 | [conv_precision](experiments/conv_precision/README.md) | W8A8 / W4A8 / W4A4 / BF16 / FP32 与 [W4A16](experiments/conv_precision/W4A16.md) 实板吞吐 |
| CONV 双核 | [conv_dual_queue](experiments/conv_dual_queue/README.md) | `both` / `conv0_only` / `conv1_only` 队列隔离实板验证（1.998× 加速） |
| 片上 OCM | [ocm_watermark](experiments/ocm_watermark/README.md) | OCM 2.223 MiB 溢写悬崖与 32 B 预算夹逼实验 |
| 融合与带宽 | [fusion_wall](experiments/fusion_wall/README.md) | `Reshape/Transpose/Cast` 融合边界、Dense vs DW+PW、6.4 GB/s 带宽墙 |
| 双缓冲调度 | [double_buffer](experiments/double_buffer/README.md) | OCM 乒乓/环形缓冲地址验证、三路实板重叠分解与 OCM 挤压悬崖 |

大型原始归档（`evidence.tar.gz`）托管于 GitHub Release [ax620e-evidence-2026-12-06](https://github.com/HiSysCore/maixcam2-ai-practice/releases/tag/ax620e-evidence-2026-12-06)，校验清单见 [evidence-manifest.csv](evidence-manifest.csv)。

---

## 8. 后续待开展实验（Ongoing）

- [ ] **W4A4 / W4A8 三维对齐粒度扫描**：定位低位宽打包是在 `Cin`、`Cout` 还是空间 `W` 轴展开。
- [ ] **多张量并存 OCM 扣减实验**：定量刻画多分支残差结构下的精确溢写阈值。
- [ ] **TENG 其余算子性能表**：LUT 非线性激活（SiLU / GELU / Exp）、Reduce、Transpose 与 Softmax 的实板吞吐与精度。
- [ ] **CONV + TENG 跨引擎并行重叠**：验证异构计算单元间的硬件并发度。
