# Qwen3.5-2B on MaixCAM2

在 4 GB MaixCAM2 上运行 Qwen3.5-2B 多模态模型。板端发布版采用 W4A16、原生 MTP 和 256×256 图像输入。

- [部署源码](qwen-2b-inference/README.md) · [安装与复现](docs/reproduce.md)
- [原版模型计算图](docs/qwen35-2b-original-operators.svg) · [改写后的 ONNX 样例](qwen-2b-inference/graphs/README.md)
- [量化与训练](qwen-2b-inference/training/README.md) · [推理适配笔记](docs/engineering.md) · [实践记录](docs/practice-notes.md)

项目源码使用 Apache-2.0。[许可证](LICENSE) · [上游资产声明](NOTICE)
