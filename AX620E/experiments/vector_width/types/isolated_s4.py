"""Compile one signed INT4 arithmetic operation without FP32 port adapters."""
import argparse
from pathlib import Path

from axnn.backend import BACKEND
from axnn.opset.tensor import Tensor
from axnn.yasched.llm_builder import llm_utils
from axnn.yasched.onepass_graph import Graph
from axnn.yasched.onepass_op import SliceableOp

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("op", choices=("AxAdd", "AxMul"))
parser.add_argument("rows", type=int)
parser.add_argument("n", type=int)
args = parser.parse_args()
shape = (1, args.rows, args.n)
factor_shape = (1, args.rows, 1) if args.rows > 1 else shape
tensors = {name: Tensor(name, dimensions, "s4")
           for name, dimensions in (("x", shape), ("a", factor_shape), ("y", shape))}
node = SliceableOp(type=args.op, name="kernel", inputs_spec={"x": "x", "y": "a"},
                   outputs_spec={"r": "y"}, attrs={"output_dtype": "s4", "const_inputs": {}})
graph = Graph([node], tensors, ["x", "a"], ["y"], {}, ddr_tensor=set(tensors))
graphs = {"decode": graph}
schedule = llm_utils.compile_graphs(graphs, "kernel", BACKEND.AX620E, npu_mode=1)
llm_utils.construct_axmodel(graphs, schedule, "kernel", Path.cwd(), BACKEND.AX620E, npu_mode=1)
