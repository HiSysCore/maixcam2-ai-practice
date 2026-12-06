from pathlib import Path
import json
import tarfile

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

rng = np.random.default_rng(620)
shape = [1, 32, 64, 64]
weights = numpy_helper.from_array(rng.normal(0, 0.05, (64, 32, 3, 3)).astype("float32"), "w")
x = helper.make_tensor_value_info("x", TensorProto.FLOAT, shape)
y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 64, 32, 32])
models = []
for name, padding in [("original", {"auto_pad": "SAME_UPPER"}), ("explicit", {"pads": [0, 0, 1, 1]})]:
    conv = helper.make_node("Conv", ["x", "w"], ["c"], name="conv", kernel_shape=[3, 3], strides=[2, 2], **padding)
    relu = helper.make_node("Relu", ["c"], ["y"], name="relu")
    graph = helper.make_graph([conv, relu], name, [x], [y], [weights])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    onnx.checker.check_model(model)
    onnx.save(model, name + ".onnx")
    models.append(ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"]))

with tarfile.open("calibration.tar", "w") as archive:
    for i in range(4):
        sample = rng.normal(size=shape).astype("float32")
        filename = Path(f"sample_{i}.npy")
        np.save(filename, sample)
        archive.add(filename, arcname=filename.name)
        filename.unlink()
for i in range(8):
    sample = rng.normal(size=shape).astype("float32")
    before, after = [sess.run(None, {"x": sample})[0] for sess in models]
    np.testing.assert_array_equal(before, after)
print("ORT CPU: 8/8 outputs exactly equal")
config = {"target_hardware": "AX620E", "npu_mode": "NPU2", "quant": {"input_configs": [
    {"tensor_name": "x", "calibration_dataset": "calibration.tar", "calibration_format": "Numpy", "calibration_size": 4}]},
    "compiler": {"npu_perf": True}}
Path("build.json").write_text(json.dumps(config, indent=2))

softsign_output = helper.make_tensor_value_info("y", TensorProto.FLOAT, shape)
softsign = helper.make_node("Softsign", ["x"], ["y"], name="softsign")
graph = helper.make_graph([softsign], "softsign", [x], [softsign_output])
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
onnx.checker.check_model(model)
onnx.save(model, "softsign.onnx")
