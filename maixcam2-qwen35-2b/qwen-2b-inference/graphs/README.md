# ONNX 图改写

这里收录可独立读取的原图与改写图。文件包含必要的常量，不依赖 ONNX external data。

| 文件 | 观测目的 |
| --- | --- |
| [exp.onnx](gdn/exp.onnx) | GDN 衰减项的 Clip 和 Exp 对照 |
| [exp-poly-order5.onnx](gdn/exp-poly-order5.onnx) | 五阶多项式与反复平方的小图探针 |
| [exp-linear-lut.onnx](gdn/exp-linear-lut.onnx) | Gather 查表与线性插值的小图探针 |
| [recurrence-reference.onnx](gdn/recurrence-reference.onnx) | 接收预计算衰减项的 GDN 单步递推 |
| [recurrence-softmax-div.onnx](gdn/recurrence-softmax-div.onnx) | 用 Softmax 和 Div 生成衰减项 |
| [recurrence-pwl.onnx](gdn/recurrence-pwl.onnx) | 用分段线性函数近似衰减项后做递推 |
| [recurrence-gate.onnx](gdn/recurrence-gate.onnx) | 用学习到的有理门控函数替代衰减项 |
| [patch-256.onnx](vision/patch-256.onnx) | 复用同一图像帧，沿时间轴合并 Conv3D 的两份权重，导出静态 Conv2D patch |

GDN 文件是适配阶段的独立实验图。部署中的四阶 FP32 指数展开写在 [Pulsar2 建图规则](../compiler/native_poly.py)，分块递推写在 [block_gdn.py](../compiler/speed_goal/block_gdn.py)。视觉 patch 图来自 [单帧视觉导出](../app/export_vision.py)。在生成校准样本后，可以用 [视觉编译配置](../app/vision_build.json) 构建 patch 的 AXModel。详见 [编译流程](../../docs/reproduce.md)。

在 [Qwen 工程根目录](../../) 用装有 ONNX 的 Python 检查图结构。

```bash
python3 -c 'import onnx; onnx.checker.check_model("qwen-2b-inference/graphs/vision/patch-256.onnx")'
```
