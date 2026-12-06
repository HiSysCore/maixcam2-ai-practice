# Qwen3.5-2B on MaixCAM2

从量化、图改写到板端应用的一次完整部署。

在 4 GB MaixCAM2 上端侧运行 **Qwen3.5-2B**。项目面向 AX630C 的 AX620E/NPU2 后端，包含量化和编译流程、混合架构运行器，以及带摄像头、离线语音输入和局域网网页的 **Qwen Chat** 应用。当前发布基线为板端验证过的 **v1.1.3**。

**板端使用实测的稳态解码速度约为 10–12 token/s。** 该数字指单会话的生成阶段，随问题、前缀长度和 MTP 接受情况变化。视觉编码和预填充计入首字延迟。

## 实现

- 语言模型以 **W4A16** 为主，使用冻结的 QAT 校准检查点，并在编译阶段为 AX620E 改写 Gated DeltaNet 的衰减和递推图。
- C++ 运行器以四个位置为一组做分块预填充和 MTP 验证。每轮最多提出三个草稿 token。词表打分使用降维候选筛选，再对候选用 BF16 词表向量重排。
- 视觉输入为 **256×256**，生成 64 个图像 token。NPU 执行带 INT8 常量权重的视觉投影和 BF16 注意力，CPU 负责位置旋转、归一化和激活。
- 设备与浏览器共享一个会话。支持拍单帧、按键录音、新对话和关闭应用。词表嵌入的 CMM 常驻上限为 512 MiB，为摄像头留出缓冲空间。

工程细节、实验数据和复测方法见 [适配笔记](../docs/engineering.md)。

## 安装和构建

- [查看已改写的 ONNX 图](graphs/README.md)

- [下载 v1.1.3 与查看安装说明](https://github.com/HiSysCore/maixcam2-ai-practice/releases/tag/v1.1.3)
- [从源码构建应用、运行器与模型图](../docs/reproduce.md)

安装完成后，在 MaixCAM2 桌面打开 **Qwen Chat**。点 **网址** 查询局域网入口。主页的 **摄像头采集** 拍一帧并附到下一条消息，**语音输入** 按一次开始、再按一次结束。使用板端或浏览器的 **新对话** 可以清空会话。

## 源码目录

| 路径 | 内容 |
| --- | --- |
| `app/` | MaixPy 屏幕应用、局域网网页、视觉导出和打包 |
| `runtime/` | ARM64 文本运行器、GDN 状态和候选筛选 |
| `compiler/` | Pulsar2 AX620E 图改写、解码器、MTP 和词表头编译 |
| `training/` | 本地量化校准训练及文本、图像评估 |
| `calibration/` | 最终选用的第 43,200 步注意力量化尺度 |
| `scripts/` | 构建、部署和板端测速 |

## 许可

项目源码使用 [Apache-2.0](../LICENSE)。上游模型为 [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B)。使用 [MaixPy](https://github.com/sipeed/MaixPy)、[AX620E BSP/MSP](https://github.com/AXERA-TECH/ax620e_bsp_sdk) 和 [Pulsar2](https://pulsar2-docs.readthedocs.io/) 提供的环境。资产及上游声明见 [NOTICE](../NOTICE)。
