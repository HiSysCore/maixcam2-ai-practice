# MaixCAM2 AI Practice

在 MaixCAM2 上用微基准研究 AX620E 的执行与访存，再用 Qwen3.5-2B 部署验证这些观察。项目使用 AX630C 板卡，Pulsar2 的编译目标为 AX620E。

## 两条主线

| 主线 | 内容 | 入口 |
| --- | --- | --- |
| AX620E 微基准 | TENG 向量宽度、CONV 吞吐、片上 OCM、DMA 重叠与缓冲调度。保留实验代码、板端计时和分析结果 | [实验目录](AX620E/README.md) |
| Qwen3.5-2B 推理实战 | PTQ 与 QAT、ONNX 与编译图改写、C++ 推理运行时、MaixPy 触屏应用和局域网对话 | [部署目录](inference/README.md) |

## 从哪里开始

- 想复测芯片行为，先看 [AX620E 实验索引与工具链](AX620E/README.md)。每个实验目录说明输入形状、数据精度、计算口径和对应的板端结果。大体积的原始归档见 [AX620E 实验证据](https://github.com/HiSysCore/maixcam2-ai-practice/releases/tag/ax620e-evidence-2026-12-06)。
- 想直接在 4 GB MaixCAM2 上运行，使用 [Qwen Chat v1.1.3 安装包](https://github.com/HiSysCore/maixcam2-ai-practice/releases/tag/v1.1.3)。当前基线为 W4A16、原生 MTP 和 256×256 图像输入，解码速度随提示和草稿接受情况变化。见 [安装与复现](docs/reproduce.md)。
- 想从图和权重看实现，可以读 [改写后的 ONNX 样例](inference/graphs/README.md)、[量化与训练](inference/training/README.md) 和 [推理适配笔记](docs/engineering.md)。

[实践记录](docs/practice-notes.md) 是动机、算子适配、调度优化、模型量化与调试过程的写作入口。

## 许可

项目源码使用 [Apache-2.0](LICENSE)。上游 Qwen 权重、MaixPy 和 AXERA 工具链的来源见 [NOTICE](NOTICE)。
