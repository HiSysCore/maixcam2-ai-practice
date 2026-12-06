# MaixCAM2 AI Practice

面向 **MaixCAM2（AX630C / AX620E NPU）** 的端侧 AI 实践仓库，包含两部分独立内容：

```text
maixcam2-ai-practice/
├── AX620E/                 # AX620E NPU 性能基准与微架构逆向分析（持续更新）
└── maixcam2-qwen35-2b/     # Qwen3.5-2B 端侧部署：MaixCAM2 App、PTQ/QAT 量化、算子适配与改写 ONNX 图
```

- **[AX620E NPU 微架构与性能实测](AX620E/README.md)**：在 MaixCAM2 实板上通过微基准与微码回放测得的 TENG 向量宽度、CONV 双引擎与全精度算力、三维分块粒度、片上 OCM（SRAM）容量水位线、DDR 带宽墙，以及 Pulsar2 双缓冲与算子融合特性。原始归档见 [ax620e-evidence-2026-12-06](https://github.com/HiSysCore/maixcam2-ai-practice/releases/tag/ax620e-evidence-2026-12-06)。
- **[Qwen3.5-2B on MaixCAM2](maixcam2-qwen35-2b/README.md)**：4 GB MaixCAM2 上的多模态大模型部署工程，包含 MaixPy/网页端应用、C++ 推理运行器、PTQ/QAT 量化脚本、AX620E 算子适配编译脚本及改写后的独立 ONNX 图。预编译包见 [v1.1.3](https://github.com/HiSysCore/maixcam2-ai-practice/releases/tag/v1.1.3)。

源码采用 [Apache-2.0](LICENSE) 协议，上游模型与依赖声明见 [NOTICE](maixcam2-qwen35-2b/NOTICE)。
