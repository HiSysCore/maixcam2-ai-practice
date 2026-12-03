"""Build local AX620E decoder graphs from the original G16 MLP checkpoint."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import sys

from axnn.backend import BACKEND
from axnn.yasched.llm_builder import llm_utils
from axnn.yasched.llm_config.qwen3_5_text import ModelAttrsLoader, build_layer

from checkpoint import Checkpoint, vendor_config
from graph_fixes import fp32_recurrent_state, split_token_norms, zero_point_correction
from gdn_verify import unroll_two
from int4_conv import ConvProjection
from int4_groups import lower_group_projections
from split_attention import stop_at_mlp


class LocalAttrs(ModelAttrsLoader):
    def has_weight_key(self, key_name):
        return self.wl.has_key(key_name)


def select_layers(value):
    result = []
    for term in value.split(","):
        endpoints = [int(item) for item in term.split("-")]
        result.extend(range(endpoints[0], endpoints[-1] + 1))
    return sorted(set(result))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--context", type=int, default=256)
    parser.add_argument("--layers", type=select_layers, default=[0, 3])
    parser.add_argument("--tokens", type=int, choices=(1, 2, 64), default=1)
    parser.add_argument("--prefix", type=int, default=None)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--weights", choices=("int4-offset", "int4-groups", "int4-conv", "reconstructed-bf16"),
                        default="int4-groups")
    parser.add_argument("--accumulation", choices=("fp32", "bf16"), default="fp32")
    decay = parser.add_mutually_exclusive_group()
    decay.add_argument("--gdn-pwl", type=Path)
    decay.add_argument("--gdn-poly", type=Path)
    parser.add_argument("--fp32-state", action="store_true")
    parser.add_argument("--attention-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.gdn_pwl:
        sys.path.insert(0, str(args.gdn_pwl.parent.resolve()))
        import native_pwl  # Installs the existing negative-exponent lowering.
    if args.gdn_poly:
        sys.path.insert(0, str(args.gdn_poly.parent.resolve()))
        import native_poly  # Installs the range-reduced exponential.

    packed = args.weights != "reconstructed-bf16"
    int4_format = "gptq" if packed else None
    config = vendor_config(args.source, args.context, int4_format=int4_format)
    config.quant_sym = packed
    source = Checkpoint(args.source, int4_format=int4_format, center_weight=packed,
                        reconstruct_bf16=not packed)
    prefix = args.context - args.tokens if args.prefix is None else args.prefix
    if args.jobs < 1 or not args.layers or any(
        layer < 0 or layer >= config.num_hidden_layers for layer in args.layers
    ):
        parser.error("Requested layer or parallelism is outside the checkpoint range")
    if prefix < 0 or prefix + args.tokens > args.context:
        parser.error("Prefix and token block must fit in the declared context")

    def compile_layer(index):
        attrs = LocalAttrs(source, config)
        base = f"qwen3_5_text_t{args.tokens}_l{index}"
        path = args.output / f"{base}.axmodel"
        if path.exists() and path.stat().st_size:
            print("reuse", path, flush=True)
            return str(path)
        print(f"building {base} prefix {prefix} ({config.layer_types[index]})", flush=True)
        unroll = args.tokens == 2 and config.layer_types[index] == "linear_attention"
        graph = build_layer(1 if unroll else args.tokens, lastN=prefix + int(unroll),
                            layer_num=index, m_type="bf16", w_dtype="bf16",
                            al=attrs, cfg=config)
        if args.fp32_state and config.layer_types[index] == "linear_attention":
            graph = fp32_recurrent_state(graph)
        if unroll:
            graph = unroll_two(graph)
        if args.attention_only:
            graph = stop_at_mlp(graph)
        elif args.weights == "int4-offset":
            graph = zero_point_correction(graph, source, index, accumulation=args.accumulation)
        elif args.weights == "int4-groups":
            graph = lower_group_projections(graph, source, index)
        elif args.weights == "int4-conv":
            graph = lower_group_projections(graph, source, index, ConvProjection)
        if args.tokens in (2, 4):
            graph = split_token_norms(graph)
        graphs = {"decode": graph}
        io = {
            role: {name: [list(graph.tensors[name].shape), str(graph.tensors[name].dtype)] for name in names}
            for role, names in (("inputs", graph.inputs), ("outputs", graph.outputs))
        }
        (args.output / f"{base}.io.json").write_text(json.dumps(io, indent=2) + "\n")
        schedules = llm_utils.compile_graphs(graphs, base, BACKEND.AX620E, npu_mode=1)
        llm_utils.construct_axmodel(graphs, schedules, base, args.output, BACKEND.AX620E, npu_mode=1)
        print(f"compiled {path} ({path.stat().st_size} bytes)", flush=True)
        return str(path)

    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        results = list(executor.map(compile_layer, args.layers))
    report = {"source": str(args.source.resolve()), "npu": "AX620E NPU2",
              "tokens": args.tokens, "prefix": prefix, "gdn_pwl": bool(args.gdn_pwl),
              "gdn_poly": bool(args.gdn_poly),
              "fp32_state": args.fp32_state,
              "weights": args.weights, "attention_only": args.attention_only, "files": results}
    layer_ids = "_".join(str(index) for index in args.layers)
    (args.output / f"compile-summary-t{args.tokens}-{layer_ids}.json").write_text(
        json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
