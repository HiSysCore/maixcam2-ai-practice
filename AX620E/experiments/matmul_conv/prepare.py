"""Generate equivalent single-op graphs, matched calibration sets and held-out inputs."""
import argparse
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

SIZES = [(8, 8, 64, 64), (16, 16, 256, 256), (32, 32, 256, 256)]


def pack(values, kind, h, w):
    x, weight = values
    if kind == "mm":
        return x, weight
    k, n = weight.shape
    return (np.ascontiguousarray(x.T.reshape(1, k, h, w)),
            np.ascontiguousarray(weight.T.reshape(n, k, 1, 1)))


def generate_case(root, h, w, k, n):
    m = h * w
    rng = np.random.default_rng(620 + m)
    def inputs():
        return (rng.uniform(-1, 1, (m, k)).astype("float32"),
                rng.uniform(-1, 1, (k, n)).astype("float32"))

    _, fixed = inputs()
    calibration = [inputs() for _ in range(4)]
    x0, w0 = inputs()
    x1, w1 = inputs()
    cases = [(x0, w0), (x1, w0), (x0, w1)]
    for dynamic in (False, True):
        mode = "dynamic" if dynamic else "fixed"
        for kind in ("mm", "conv"):
            path = root / f"m{m}_k{k}_n{n}_{mode}_{kind}"
            path.mkdir(parents=True, exist_ok=True)
            x, weight = pack((x0, fixed), kind, h, w)
            y_shape = (m, n) if kind == "mm" else (1, n, h, w)
            def port(name, shape):
                return helper.make_tensor_value_info(name, TensorProto.FLOAT, list(shape))
            ports = [port("x", x.shape)]
            init = []
            if dynamic:
                ports.append(port("w", weight.shape))
            else:
                init.append(numpy_helper.from_array(weight, "w"))
            node = (helper.make_node("MatMul", ["x", "w"], ["y"]) if kind == "mm"
                    else helper.make_node("Conv", ["x", "w"], ["y"], kernel_shape=[1, 1]))
            graph = helper.make_graph([node], kind, ports, [port("y", y_shape)], init)
            model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
            onnx.checker.check_model(model)
            onnx.save(model, path / "model.onnx")
            session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
            configs = []
            for idx, tensor in enumerate(ports):
                archive_path = path / f"{tensor.name}.tar"
                with tarfile.open(archive_path, "w") as archive:
                    for i, pair in enumerate(calibration):
                        buf = io.BytesIO()
                        np.save(buf, pack(pair, kind, h, w)[idx])
                        entry = tarfile.TarInfo(f"{i}.npy")
                        entry.size = buf.tell()
                        buf.seek(0)
                        archive.addfile(entry, buf)
                configs.append(dict(tensor_name=tensor.name, calibration_dataset=str(archive_path.resolve()),
                                    calibration_format="Numpy", calibration_size=len(calibration)))
            config = dict(target_hardware="AX620E", npu_mode="NPU2", compiler=dict(npu_perf=True),
                          quant=dict(input_configs=configs))
            (path / "config.json").write_text(json.dumps(config, indent=2))
            for i, (a, b) in enumerate(cases if dynamic else cases[:2]):
                b = b if dynamic else fixed
                values = pack((a, b), kind, h, w)
                sample = path / f"sample{i}"
                sample.mkdir(exist_ok=True)
                feed = {tensor.name: value for tensor, value in zip(ports, values)}
                for name, value in feed.items():
                    value.tofile(sample / (name + ".bin"))
                ref = a @ b
                out = session.run(None, feed)[0]
                canonical = out if kind == "mm" else out.reshape(n, m).T
                np.testing.assert_allclose(canonical, ref, atol=2e-5, rtol=1e-5)
                np.save(path / f"ref{i}.npy", ref)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    for dims in SIZES:
        generate_case(args.directory, *dims)
