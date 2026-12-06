"""Replay a Pulsar2 AX620E dispatcher axmodel with the original on-board inputs."""
import argparse
from pathlib import Path

import numpy as np
import onnx
from axnn.backend.ax620e.dot_neu_utils import parse_dot_neu
from axnn.backend.ax620e.simulator import SimulateOption, simulate_assembled_dispatcher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("axmodel", type=Path)
parser.add_argument("input_dir", type=Path)
parser.add_argument("board_output", type=Path)
parser.add_argument("--dump-trace", action="store_true", help="Dump decoded microcode events in the working directory")
args = parser.parse_args()
model = onnx.load(args.axmodel)
arrays = {i.name: i.raw_data for i in model.graph.initializer}
neu, = [data for name, data in arrays.items() if name.endswith("_neu")]
assembled = parse_dot_neu(neu)
inputs = {}
for name, spec in assembled.io_specs.items():
    if spec.type.name != "INPUT" or name.startswith("~"):
        continue
    if name == "params":
        data = arrays["npu_params"]
    elif name.endswith("_offset"):
        data = bytes(spec.size)
    else:
        data = (args.input_dir / (name + ".bin")).read_bytes()
    if len(data) != spec.size:
        raise ValueError(f"{name}: expected {spec.size} bytes, got {len(data)}")
    inputs[name] = data
result = simulate_assembled_dispatcher(assembled, inputs, SimulateOption(debug_cfg=True, dump_trace=args.dump_trace))
if np.asarray(result.outputs["y"]).tobytes() != args.board_output.read_bytes():
    raise ValueError("Simulated result differs from board output")
print("Output matches the saved board result byte for byte.")
