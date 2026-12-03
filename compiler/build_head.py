"""Compile AX620E target final norm and BF16 vocabulary projection shards."""
from argparse import ArgumentParser
import json
from pathlib import Path

from axnn.backend import BACKEND
from axnn.opset.tensor import Tensor
from axnn.yasched.llm_builder import llm_utils
from axnn.yasched.llm_config.qwen3_5_text import ModelAttrsLoader
from axnn.yasched.onepass_graph import Graph
from axnn.yasched.onepass_op import SliceableOp
import numpy as np

from checkpoint import Checkpoint, vendor_config
from graph_fixes import split_token_norms


def make_graph(kind, attrs, shape_in, shape_out, tokens):
    inputs = {"x": "input"}
    outputs = {"r": "output"}
    tensors = {"input": Tensor("input", shape_in, "bf16"),
               "output": Tensor("output", shape_out, "bf16")}
    op = SliceableOp(type=kind, name="post", attrs=attrs, inputs_spec=inputs, outputs_spec=outputs)
    graph = Graph([op], tensors, ["input"], ["output"], {}, ddr_tensor=set(tensors))
    return split_token_norms(graph) if tokens == 2 else graph


def make_external_head(shape, rows, dtype="bf16"):
    spec = {"x": Tensor("x", shape, "bf16"), "y": Tensor("y", (1, rows, shape[-1]), "bf16"),
            "output": Tensor("output", (*shape[:-1], rows), dtype)}
    op = SliceableOp(type="AxMatMul", name="tied_head", attrs={"transposed": True, "output_dtype": dtype},
                     inputs_spec={"x": "x", "y": "y"}, outputs_spec={"r": "output"})
    return Graph([op], spec, ["x", "y"], ["output"], {}, ddr_tensor=set(spec))


def save(graph, basename, out):
    path = out / f"{basename}.axmodel"
    if not path.is_file():
        graphs = {"decode": graph}
        schedules = llm_utils.compile_graphs(graphs, basename, BACKEND.AX620E, npu_mode=1)
        llm_utils.construct_axmodel(graphs, schedules, basename, out, BACKEND.AX620E, npu_mode=1)
    print(f"{path} ({path.stat().st_size} bytes)", flush=True)
    return path.name


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokens", choices=(1, 2), type=int, default=1)
    parser.add_argument("--rows", type=int, default=31040)
    parser.add_argument("--part", type=int)
    parser.add_argument("--external-weights", action="store_true",
                        help="Read tied BF16 vocabulary rows from an input tensor")
    args = parser.parse_args()
    if args.rows <= 0 or args.rows % 32:
        parser.error("Shard size must be a positive multiple of 32")
    args.output.mkdir(parents=True, exist_ok=True)
    config = vendor_config(args.source, 256)
    weights = Checkpoint(args.source)
    tied = weights.get("lm_head.weight")
    vocab, width = tied.shape
    shape = (1, args.tokens, width)
    assets = ModelAttrsLoader(weights, config)
    norm_attrs = {"output_dtype": "bf16", "epsilon": config.rms_norm_eps,
                  "const_inputs": assets.get_norm_attrs("model.norm", "bf16")}
    norm = make_graph("AxQuantizedRMSNorm", norm_attrs, shape, shape, args.tokens)
    norm_file = save(norm, f"target_norm_t{args.tokens}", args.output)
    shards = []
    external_files = {}
    for index, first in enumerate(range(0, vocab, args.rows)):
        if args.part is not None and index != args.part:
            continue
        end = min(vocab, first + args.rows)
        rows = end - first
        if args.external_weights:
            if rows not in external_files:
                external_files[rows] = save(make_external_head(shape, rows),
                                            f"tied_head_t{args.tokens}_r{rows}_external", args.output)
            filename = external_files[rows]
        else:
            params = {"w": np.ascontiguousarray(tied[first:end]), "b": np.zeros(rows, np.float32),
                      "w_scale": np.ones(rows, np.float32)}
            attrs = {"output_dtype": "bf16", "const_inputs": params}
            graph = make_graph("AxFullyConnected", attrs, shape, (1, args.tokens, rows), args.tokens)
            filename = save(graph, f"tied_head_t{args.tokens}_{index:02}", args.output)
        shards.append({"file": filename, "rows": [first, end]})
    report = {"target_norm": norm_file, "tokens": args.tokens, "hidden_size": width, "vocab_size": vocab,
              "weight_dtype": "BF16", "logits_dtype": "BF16", "head_shards": shards,
              "external_weights": args.external_weights}
    suffix = f"-part{args.part:02}" if args.part is not None else ""
    (args.output / f"head-t{args.tokens}{suffix}.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
