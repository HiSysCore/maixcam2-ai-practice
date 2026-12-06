# 安装与复现

## 安装预编译版本

目标设备为 4 GB MaixCAM2，安装适用的 MaixPy 固件，并连接与电脑同一局域网。应用可读取固件中的 `/root/models/sensevoice-maixcam2` 完成离线语音识别。

在 [Qwen 工程根目录](../) 下载 v1.1.3 的应用包和三个板端模型包。安装还使用仓库中的 [P4 候选精排模型](../qwen-2b-inference/compat/v1.1.3/vocab_rerank_t4_128.axmodel)。它对应应用的每位置 32 候选配置。

```bash
mkdir -p release
gh release download v1.1.3 --repo HiSysCore/maixcam2-ai-practice --dir release \
  --pattern 'qwen_chat_v1.1.3.zip' --pattern 'qwen35-2b-ax620e-text.tar.gz' \
  --pattern 'qwen35-2b-embedding.tar.gz' --pattern 'qwen35-2b-vision256.tar.gz' \
  --pattern 'SHA256SUMS'
(cd release && sha256sum --ignore-missing -c SHA256SUMS)
```

将 `BOARD_IP` 设为设备实际地址，然后传输和解压。应用的默认模型目录是 `/root/qwen35-2b-eval`。

```bash
scp release/qwen_chat_v1.1.3.zip release/qwen35-2b-ax620e-text.tar.gz \
  release/qwen35-2b-embedding.tar.gz release/qwen35-2b-vision256.tar.gz \
  qwen-2b-inference/compat/v1.1.3/vocab_rerank_t4_128.axmodel root@"$BOARD_IP":/root/
ssh root@"$BOARD_IP" 'mkdir -p /root/qwen35-2b-eval &&
  for bundle in /root/qwen35-2b-ax620e-text.tar.gz /root/qwen35-2b-embedding.tar.gz /root/qwen35-2b-vision256.tar.gz; do
    tar -xzf "$bundle" -C /root/qwen35-2b-eval || exit 1
  done &&
  install -m 0644 /root/vocab_rerank_t4_128.axmodel /root/qwen35-2b-eval/models/head-compact-pca512/ &&
  app_store_cli install /root/qwen_chat_v1.1.3.zip'
```

打开设备桌面的 **Qwen Chat**。在空白对话点击 **网址** 后，可以从 `qwen-2b-inference/` 运行 `python3 scripts/benchmark-chat.py "$CHAT_URL"`。屏幕显示的地址赋给 `CHAT_URL`。

## 交叉编译应用

下面的源码命令在仓库的 [qwen-2b-inference 目录](../qwen-2b-inference/) 中执行。

使用 AX630C 的 AArch64 MSP，目录中应有 `include/` 与 `lib/`。本项目使用 Arm GNU Toolchain 11.3.rel1，板端执行时加载固件 `/opt/lib` 中的 AXERA 动态库。

```bash
export AX_MSP_DIR=/path/to/ax630c/msp
export CXX=/path/to/aarch64-none-linux-gnu-g++
scripts/build-runtime.sh build
hf download Qwen/Qwen3.5-2B tokenizer.json chat_template.jinja LICENSE --local-dir tokenizer
python3 -m pip install Pillow
python3 app/build_package.py --runner build/qwen_chat_runner \
  --vision-runner build/qwen_vision_linear --tokenizer-dir tokenizer
```

## 重编译冻结解码器

使用本地解压的 **Pulsar2 7.0 patch1 Lite** 和原始 [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) checkpoint。发布资产 `qwen35-2b-decoder-inputs.tar.gz` 提供已选中的 INT4 MLP 输入包和注意力输入包。仓库的 `calibration/` 中有该检查点的学习尺度。

```bash
export QWEN35_PULSAR2_PACKAGE=/path/to/ax_pulsar2_7.0_patch1_lite_package
hf download Qwen/Qwen3.5-2B --local-dir models/Qwen3.5-2B
gh release download v1.1.3 --repo HiSysCore/maixcam2-ai-practice \
  --pattern qwen35-2b-decoder-inputs.tar.gz
mkdir -p decoder-inputs
tar -xzf qwen35-2b-decoder-inputs.tar.gz -C decoder-inputs
python3 scripts/compile-frozen-decoder.py models/Qwen3.5-2B decoder-inputs \
  board-models/models/frozen-p4-43200 --jobs 2
```

脚本按层类型选择 GDN 特有的四位置递推和待提交状态选项，并生成应用识别的清单。词表头、MTP 的预编译文件与嵌入表可使用发布资产中的配套版本。其编译器入口位于 `compiler/speed_goal/compile_compact_head.py` 和 `compiler/speed_goal/compile_mtp.py`。

## 重编译视觉编码器

在电脑的 PyTorch 环境中安装带 Qwen3.5 支持的 Transformers、Safetensors、NumPy、Pillow 和 ONNX。`--images` 接收 JSONL，其中每条记录的 `image` 字段是相对于 JSONL 所在目录的图片路径。使用有权使用的校准图片。

```bash
project=$PWD
python3 app/export_vision.py --model models/Qwen3.5-2B \
  --images /path/to/vision-train.jsonl --output build/vision --patch-only
python3 app/pack_vision_weights.py models/Qwen3.5-2B build/vision/frozen
compiler/pulsar-python app/build_vision_linears.py compiler build/vision/static \
  --weights build/vision/frozen/weights.bf16 --attention
(
  cd build/vision
  "$project/compiler/pulsar-python" "$QWEN35_PULSAR2_PACKAGE/pulsar2/axnn/yamain/main.py" \
    build --input patch.onnx --config "$project/app/vision_build.json" \
    --output_dir static --output_name patch.axmodel
  cp frozen/parameters.npz static/
)
```

将生成的 `static` 目录复制到板端 `/root/qwen35-2b-eval/models/vision-256/static`。视觉图像以 256×256 进入 patch 投影。

## 重新训练量化尺度

`training/qwen35_long_vision_qat.py` 对预先准备的文本和视觉数据运行量化尺度训练，结合 BF16 教师输出和 held-out 评估。目录中需要 `text-train.jsonl`、`text-validation.jsonl`、`vision-train.jsonl` 和 `vision-validation.jsonl`。文本记录使用 `prompt`、`answer`，视觉记录再提供 `image`，并可提供多选评估字段。

`training/helpers/qwen35_quantize_w4a16.py` 从原模型生成本地 W4A16 MLP 压缩目录。可以将发布的解码器输入包作为 MLP QAT 基线，将公开的注意力尺度用作训练起点。

```bash
python3 training/helpers/qwen35_quantize_w4a16.py \
  --source models/Qwen3.5-2B --output models/Qwen3.5-2B-MLP-W4A16
ln -s "$PWD/decoder-inputs/qat" compiler/speed_goal/qat-run
python3 training/qwen35_long_vision_qat.py \
  --source models/Qwen3.5-2B --compressed models/Qwen3.5-2B-MLP-W4A16 \
  --lab compiler --data /path/to/prepared --workspace work/qat \
  --initial-scales calibration/attention-scales-step-43200.safetensors \
  --output work/qat/train
```

训练入口需要 PyTorch CUDA 环境，并使用可用空间参数管理本机生成的教师缓存。原发布模型的校准参数与板端图已包含在发布资产中。
