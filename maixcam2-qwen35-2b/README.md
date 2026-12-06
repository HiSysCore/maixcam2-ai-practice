# Qwen3.5-2B on MaixCAM2

面向 4 GB MaixCAM2（AX630C / AX620E）的 Qwen3.5-2B 端侧部署。包含 W4A16 语言模型、Gated DeltaNet 适配、最多三个原生 MTP 草稿、256×256 视觉编码、摄像头拍照、离线语音输入和 LAN 对话。

开发者板端观察到的稳态解码速度约为 10–12 token/s。此版本采用 512 MiB 的词表嵌入 CMM 常驻上限，已通过带图问答后连续重拍和新建会话后的拍照复测。

- [部署源码](qwen-2b-inference/README.md) · [安装与复现](docs/reproduce.md)
- [原版模型计算图](docs/qwen35-2b-original-operators.svg) · [改写后的 ONNX 样例](qwen-2b-inference/graphs/README.md)
- [量化与训练](qwen-2b-inference/training/README.md) · [推理适配笔记](docs/engineering.md) · [实践记录](docs/practice-notes.md)

项目源码使用 Apache-2.0。[许可证](LICENSE) · [上游资产声明](NOTICE)
