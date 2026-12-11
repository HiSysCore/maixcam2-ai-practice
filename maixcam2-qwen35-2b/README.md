# Qwen3.5-2B on MaixCAM2

在 **4 GB MaixCAM2（AX630C / AX620E NPU2）** 上部署多模态大模型 **Qwen3.5-2B** 的完整实践工程，包含：MaixCAM2 端侧应用（触屏 + 摄像头 + 离线语音 + 局域网网页）、PTQ/QAT 量化实验程序、AX620E 算子适配与图编译程序，以及改写后的独立 ONNX 样例图。当前板端验证基线为 **[v1.1.3](https://github.com/HiSysCore/maixcam2-ai-practice/releases/tag/v1.1.3)**，稳态解码速度约 **10–12 token/s**。

---

## 目录结构

| 目录 | 定位与内容 |
|---|---|
| `app/` | **MaixCAM2 App**：MaixPy 触屏界面、局域网网页、拍照/离线语音集成、视觉导出与打包（`build_package.py`） |
| `runtime/` | **ARM64 C++ 推理运行器**：4-位置分块预填充、MTP 草稿验证、GDN 状态物化与词表候选精排 |
| `compiler/` | **AX620E 算子适配与图编译**：GDN 指数多项式/PWL 改写、分组 INT4 降维、24 层解码器、MTP 与词表头编译 |
| `training/` | **PTQ 与 QAT 量化实验**：W4A16 / W4A8 / W8A8 量化模块、逐层 MLP 与后 16 层注意力尺度 QAT、图文评估与语料准备 |
| `graphs/` | **改写后的 ONNX 图**：GDN 衰减/递推探针图、静态视觉 Conv2D patch 图及 [原版算子结构图](graphs/qwen35-2b-original-operators.svg) |
| `calibration/` | 最终冻结的第 43,200 步注意力量化尺度（`attention-scales-step-43200.safetensors`） |
| `compat/v1.1.3/` | v1.1.3 配套的 P4 词表精排模型（`vocab_rerank_t4_128.axmodel`） |
| `scripts/` | 交叉编译运行器（`build-runtime.sh`）、冻结解码器编译（`compile-frozen-decoder.py`）与局域网测速（`benchmark-chat.py`） |

---

## 核心适配与量化方案

- **模型结构与精度**：语言主干 24 层（18 层 Gated DeltaNet + 6 层完整注意力），上下文 256，语言投影以 **W4A16** 为主，采用冻结的第 43,200 步注意力 QAT 尺度；视觉输入 **256×256**（生成 64 个图像 token），NPU 执行静态 INT8 视觉投影与 BF16 注意力（完整视觉编码从 ~32 s 降至 ~13.1 s，余弦相似度 0.986–0.993）。
- **算子适配（`compiler/`）**：
  - AX620E 后端在 GDN 衰减上存在 `lut_float` 指数兼容问题：[native_poly.py](compiler/native_poly.py) 将负指数限幅到 `[-16, 0]` 后以多项式近似再经 6 次平方还原；[block_gdn.py](compiler/speed_goal/block_gdn.py) 组织 4 位置可回退递推块。
  - 静态图在时间维复制同一帧，[export_vision.py](app/export_vision.py) 将 Conv3D 两个时间权重合并导出为标准 Conv2D patch。
  - 词表嵌入 CMM 驻留上限设为 **512 MiB**（总占用从 2106 MiB 降至 1648 MiB），避免摄像头帧缓冲损坏。
- **PTQ 与 QAT 量化流程（`training/`）**：

| 阶段 | 核心程序 | 说明 |
|---|---|---|
| PTQ | [qwen35_quantize_w4a16.py](training/helpers/qwen35_quantize_w4a16.py)（含 `w4a8` / `w8a8` / `int8` 模块） | 24 层 MLP 的 G16 非对称 UINT4 权重量化 |
| 逐层 MLP QAT | [qat_mlp.py](compiler/speed_goal/qat_mlp.py) | 逐输出通道有符号 INT4 编码、尺度与通道缩放 |
| 注意力尺度 QAT | [qwen35_long_vision_qat.py](training/qwen35_long_vision_qat.py) / [qwen35_language_vision_qat.py](training/qwen35_language_vision_qat.py) | 后 16 层 52 个注意力投影的图文联合尺度校准（3 轮，冻结视觉塔） |
| 评估与冻结 | [qwen35_language_vision_eval.py](training/qwen35_language_vision_eval.py) / [qwen35_freeze_evaluated.py](training/qwen35_freeze_evaluated.py) | 图文输出评测与检查点冻结 |

---

## 改写后的 ONNX 图（`graphs/`）

所有图均内置必要常量，不依赖 external data，可直接用 `onnx.checker.check_model(...)` 校验：

| 文件 | 改写目的 |
|---|---|
| [gdn/exp.onnx](graphs/gdn/exp.onnx) | GDN 衰减项原始 `Clip + Exp` 对照 |
| [gdn/exp-poly-order5.onnx](graphs/gdn/exp-poly-order5.onnx) | 五阶多项式 + 反复平方近似探针 |
| [gdn/exp-linear-lut.onnx](graphs/gdn/exp-linear-lut.onnx) | `Gather` 查表 + 线性插值近似探针 |
| [gdn/recurrence-reference.onnx](graphs/gdn/recurrence-reference.onnx) | 接收预计算衰减项的 GDN 单步递推参考图 |
| [gdn/recurrence-softmax-div.onnx](graphs/gdn/recurrence-softmax-div.onnx) | 以 `Softmax + Div` 生成衰减项的改写图 |
| [gdn/recurrence-pwl.onnx](graphs/gdn/recurrence-pwl.onnx) | 分段线性（PWL）近似衰减项递推图 |
| [gdn/recurrence-gate.onnx](graphs/gdn/recurrence-gate.onnx) | 有理门控函数替代衰减项的改写图 |
| [vision/patch-256.onnx](graphs/vision/patch-256.onnx) | 单帧 Conv3D 时间轴合并为静态 Conv2D 的视觉 patch 图 |

**结构示意图（SVG）**：[原版算子主图](graphs/qwen35-2b-original-operators.svg) · [视觉编码器](graphs/qwen35-2b-vision-encoder.svg) · [图文 Scatter](graphs/qwen35-2b-image-scatter.svg) · [Decode + MTP 单轮](graphs/qwen35-2b-decode-mtp-step.svg) · [LM Head 词表打分](graphs/qwen35-2b-lm-head.svg)

---

## 快速安装与源码复现

### 1. 安装预编译版（v1.1.3）

```bash
mkdir -p release
gh release download v1.1.3 --repo HiSysCore/maixcam2-ai-practice --dir release \
  --pattern 'qwen_chat_v1.1.3.zip' --pattern 'qwen35-2b-ax620e-text.tar.gz' \
  --pattern 'qwen35-2b-embedding.tar.gz' --pattern 'qwen35-2b-vision256.tar.gz' \
  --pattern 'SHA256SUMS'
(cd release && sha256sum --ignore-missing -c SHA256SUMS)

# 推送并安装到板端（设置 BOARD_IP 为设备 IP）
scp release/qwen_chat_v1.1.3.zip release/qwen35-2b-*.tar.gz \
  compat/v1.1.3/vocab_rerank_t4_128.axmodel root@"$BOARD_IP":/root/
ssh root@"$BOARD_IP" 'mkdir -p /root/qwen35-2b-eval &&
  for b in /root/qwen35-2b-ax620e-text.tar.gz /root/qwen35-2b-embedding.tar.gz /root/qwen35-2b-vision256.tar.gz; do
    tar -xzf "$b" -C /root/qwen35-2b-eval || exit 1
  done &&
  install -m 0644 /root/vocab_rerank_t4_128.axmodel /root/qwen35-2b-eval/models/head-compact-pca512/ &&
  app_store_cli install /root/qwen_chat_v1.1.3.zip'
```

安装后在 MaixCAM2 桌面打开 **Qwen Chat**，点击 **网址** 获取局域网入口，可用 `python3 scripts/benchmark-chat.py "$CHAT_URL"` 测速。

### 2. 交叉编译运行器与打包 App

```bash
export AX_MSP_DIR=/path/to/ax630c/msp
export CXX=/path/to/aarch64-none-linux-gnu-g++
scripts/build-runtime.sh build
hf download Qwen/Qwen3.5-2B tokenizer.json chat_template.jinja LICENSE --local-dir tokenizer
python3 app/build_package.py --runner build/qwen_chat_runner \
  --vision-runner build/qwen_vision_linear --tokenizer-dir tokenizer
```

### 3. 重编译解码器、视觉塔与重新 QAT

```bash
# 重编译 24 层冻结解码器（需 Pulsar2 7.0-patch1 Lite 与 v1.1.3 decoder-inputs 资产）
export QWEN35_PULSAR2_PACKAGE=/path/to/ax_pulsar2_7.0_patch1_lite_package
python3 scripts/compile-frozen-decoder.py models/Qwen3.5-2B decoder-inputs \
  board-models/models/frozen-p4-43200 --jobs 2

# 导出与重编译静态视觉塔
python3 app/export_vision.py --model models/Qwen3.5-2B --images /path/to/vision-train.jsonl --output build/vision --patch-only
python3 app/pack_vision_weights.py models/Qwen3.5-2B build/vision/frozen
compiler/pulsar-python app/build_vision_linears.py compiler build/vision/static \
  --weights build/vision/frozen/weights.bf16 --attention

# 量化校准（PTQ W4A16 -> 注意力尺度 QAT）
python3 training/helpers/qwen35_quantize_w4a16.py --source models/Qwen3.5-2B --output models/Qwen3.5-2B-MLP-W4A16
python3 training/qwen35_long_vision_qat.py --source models/Qwen3.5-2B --compressed models/Qwen3.5-2B-MLP-W4A16 \
  --lab compiler --data /path/to/prepared --workspace work/qat \
  --initial-scales calibration/attention-scales-step-43200.safetensors --output work/qat/train
```

---

## 许可

项目源码采用根目录 [Apache-2.0](../LICENSE)，上游模型 [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) 及依赖声明见 [NOTICE](NOTICE)。
