# PTQ 与 QAT

| 阶段 | 程序 | 产物 |
| --- | --- | --- |
| PTQ | [qwen35_quantize_w4a16.py](helpers/qwen35_quantize_w4a16.py) | 24 层 MLP 的 G16 非对称 UINT4 权重及本地加载配置 |
| 逐层 MLP QAT | [qat_mlp.py](../compiler/speed_goal/qat_mlp.py) | 逐输出通道的有符号 INT4 编码、尺度和通道缩放 |
| 注意力尺度 QAT | [qwen35_long_vision_qat.py](qwen35_long_vision_qat.py) | 后 16 层注意力投影的尺度。全量训练前的图文校准入口见 [qwen35_language_vision_qat.py](qwen35_language_vision_qat.py) |
| 评估与选择 | [图文输出评估](qwen35_language_vision_eval.py) · [冻结工具](qwen35_freeze_evaluated.py) | 生成表现与保留的检查点 |

发布配置使用 [第 43,200 步尺度](../calibration/attention-scales-step-43200.safetensors)。完整训练跑了 3 轮，优化对象是后 16 层的 52 个注意力投影的逐输出通道尺度。多模态训练保留原视觉塔权重，并用图像问答约束量化后的语言模型输出。训练环境为带 CUDA 的 PyTorch 与支持 Qwen3.5 的 Transformers，冻结后由 Pulsar2 编译。

## 训练输入

图文数据的清洗脚本是 [初始语料准备](qwen35_prepare_language_data.py) 和 [扩量语料准备](qwen35_prepare_50k_corpus.py)。[下载清单](data-sources/) 记录原始文件名、数据集仓库、revision 和校验值，分别对应初始文本、初始视觉与扩量数据。文本训练使用 Aya、Tülu 3 SFT、ShareGPT、UltraChat 与 OASST2 等公开数据，视觉训练使用 The Cauldron 的 Visual7W 子集。AntiDoom 样本用于生成压力评测。

训练程序接收本地 JSONL，文本记录含 prompt 和 answer，视觉记录另含相对于数据目录的 image 路径。逐层 MLP QAT 的输入另含 GSM8K 题目和已生成的 token 轨迹，入口支持直接使用项目发布的逐层 MLP 校准产物启动尺度训练。命令见 [量化复现](../../docs/reproduce.md#重新训练量化尺度)。

[原始 Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) · [GSM8K](https://huggingface.co/datasets/openai/gsm8k) · [Visual7W 下载来源](https://huggingface.co/datasets/HuggingFaceM4/the_cauldron)
