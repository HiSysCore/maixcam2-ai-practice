"""Split each interior 32-output 1x1 layer without changing its result."""
import argparse
import copy
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import onnx
from onnx import TensorProto, helper, numpy_helper

from build_suite import build, compile_case, write_csv


def split_interior(folder, h, w, parts):
    path = folder / "model.onnx"
    model = onnx.load(path)
    graph = model.graph
    for tensor in list(graph.initializer):
        weight = numpy_helper.to_array(tensor)
        begin = 0
        for index, width in enumerate(parts):
            graph.initializer.append(numpy_helper.from_array(weight[begin:begin + width], f"{tensor.name}_p{index}"))
            begin += width

    nodes = list(graph.node)
    graph.ClearField("node")
    graph.node.append(nodes[0])  # Same head and tail, including their external DMA.
    for node in nodes[1:-1]:
        outputs = []
        for index, width in enumerate(parts):
            branch = copy.deepcopy(node)
            branch.name += f"_p{index}"
            branch.input[1] += f"_p{index}"
            branch.output[0] += f"_p{index}"
            scales = next(a for a in branch.attribute if a.name == "weight_scales")
            scales.floats[:] = [1.0] * width
            graph.node.append(branch)
            outputs.append(branch.output[0])
            graph.value_info.append(helper.make_tensor_value_info(outputs[-1], TensorProto.UINT8, [1, h, w, width]))
        graph.node.append(helper.make_node("AxConcat", outputs, list(node.output), name=node.name + "_join", dim=3))
    graph.node.append(nodes[-1])
    onnx.save(model, path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        p.error(f"not an empty directory: {root}")

    rows, groups = [], []
    for w in (32, 128):
        family = f"fixed_io_w{w}"
        cases = []
        for parts in ((32,), (16, 16), (8, 24)):
            split = "+".join(map(str, parts))
            for depth in (4, 12):
                case = f"h8_w{w}_k32_n32_d{depth}_p{'-'.join(map(str, parts))}"
                build(root / case, 8, w, 32, 32, 1, 1, depth)
                if len(parts) > 1:
                    split_interior(root / case, 8, w, parts)
                cases.append(case)
                rows.append(dict(case=case, family=family, mode="conv0_only", axis="cout",
                                 h=8, w=w, k=32, n=32, depth=depth, split=split))
        groups.append(f"{family} {' '.join(cases)}\n")
    write_csv(root / "manifest.csv", rows)
    (root / "groups.txt").write_text("".join(groups))
    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(lambda row: compile_case(root / row["case"], row["mode"]), rows))
    print(f"Built {len(rows)} fixed-I/O models in {root}")


if __name__ == "__main__":
    main()
