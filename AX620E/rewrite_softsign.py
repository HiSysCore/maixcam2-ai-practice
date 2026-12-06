"""Lower top-level float32 Softsign nodes in a standard ONNX inference graph."""
import argparse
from pathlib import Path

import onnx
from onnx import AttributeProto, TensorProto, helper


def lower_softsign(model):
    graph = model.graph
    if any(attr.type in (AttributeProto.GRAPH, AttributeProto.GRAPHS)
           for node in graph.node for attr in node.attribute):
        raise ValueError("This prototype handles flat graphs only")
    opset = next((entry.version for entry in model.opset_import if not entry.domain), 0)
    if opset < 11:
        raise ValueError("The target profile requires default-domain opset >= 11")

    typed = onnx.shape_inference.infer_shapes(model).graph
    types = {v.name: v.type.tensor_type.elem_type
             for v in [*typed.input, *typed.value_info, *typed.output]}
    types.update({v.name: v.data_type for v in graph.initializer})
    names = set(types) | {node.name for node in graph.node}
    for node in graph.node:
        names.update(node.input)
        names.update(node.output)

    def fresh(stem):
        candidate = stem
        i = 0
        while candidate in names:
            i += 1
            candidate = f"{stem}_{i}"
        names.add(candidate)
        return candidate

    nodes = []
    count = 0
    for node in graph.node:
        if node.domain or node.op_type != "Softsign":
            nodes.append(node)
            continue
        x, = node.input
        y, = node.output
        if types.get(x) != TensorProto.FLOAT:
            raise ValueError(f"Expected a known float32 input for Softsign at {y!r}")
        magnitude = fresh(y + "_abs")
        denominator = fresh(y + "_denominator")
        if count == 0:
            one = fresh("softsign_one")
            graph.initializer.append(helper.make_tensor(one, TensorProto.FLOAT, [], [1.0]))
        nodes.extend([
            helper.make_node("Abs", [x], [magnitude], name=fresh(y + "_Abs")),
            helper.make_node("Add", [magnitude, one], [denominator], name=fresh(y + "_Add")),
            helper.make_node("Div", [x, denominator], [y], name=node.name),
        ])
        count += 1
    del graph.node[:]
    graph.node.extend(nodes)
    onnx.checker.check_model(model)
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.source.resolve() == args.output.resolve():
        parser.error("Choose a separate output path")
    model = onnx.load(args.source)
    onnx.checker.check_model(model)
    changed = lower_softsign(model)
    onnx.save(model, args.output)
    print(f"Softsign nodes lowered: {changed}")
