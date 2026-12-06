"""Compile the checkpoint's real BF16 MTP draft layer using the AX620E attention builder."""
from argparse import ArgumentParser
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from axnn.backend import BACKEND
from axnn.opset.tensor import Tensor
from axnn.yasched.llm_builder import llm_utils
from axnn.yasched.llm_config.qwen3_5_text import ModelAttrsLoader, build_layer
from axnn.yasched.onepass_op import SliceableOp

from checkpoint import Checkpoint, vendor_config


class LocalAttrs(ModelAttrsLoader):
    def has_weight_key(self, key_name):
        return self.wl.has_key(key_name)


class DraftCheckpoint(Checkpoint):
    def __init__(self, source, channels):
        super().__init__(source,mtp_only=True)
        self.channels=channels

    def read(self,name):
        value=super().read(name)
        namespace="model.layers.0.mlp."
        if self.channels is not None and name.startswith(namespace):
            kind=name[len(namespace):]
            if kind in ("gate_proj.weight","up_proj.weight"):
                return np.ascontiguousarray(value[self.channels])
            if kind=="down_proj.weight":
                return np.ascontiguousarray(value[:,self.channels])
        return value


def build_draft(source, context, tokens=1, mlp_channels=None):
    config = vendor_config(source, context, mtp_only=True)
    if mlp_channels is not None:
        channels=np.asarray(mlp_channels)
        if (channels.ndim!=1 or not len(channels) or not np.issubdtype(channels.dtype,np.integer)
            or channels.min()<0 or channels.max()>=config.intermediate_size or not (np.diff(channels)>0).all()):
            raise ValueError("MLP channels must be a sorted set of valid channel indices")
        config.intermediate_size=len(channels)
    else:
        channels=None
    weights=DraftCheckpoint(source,channels)
    attrs = LocalAttrs(weights, config)
    graph = build_layer(tokens, lastN=context - tokens, layer_num=0, m_type="bf16", w_dtype="bf16",
                        al=attrs, cfg=config)
    tensors = dict(graph.tensors)
    dtype = tensors["input"].dtype
    shape = tensors["input"].shape
    for name in ("target_hidden", "embedding", "mtp_embed_norm", "mtp_hidden_norm", "draft_hidden"):
        tensors[name] = Tensor(name, shape, dtype)
    tensors["mtp_joined"] = Tensor("mtp_joined", (*shape[:-1], shape[-1] * 2), dtype)

    def norm(label, src, dst, param):
        norm_attrs = {"output_dtype": "bf16", "epsilon": config.rms_norm_eps,
                      "const_inputs": attrs.get_norm_attrs(param, "bf16")}
        return SliceableOp(type="AxQuantizedRMSNorm", name=label, attrs=norm_attrs,
                           inputs_spec={"x": src}, outputs_spec={"r": dst})

    setup = [
        norm("mtp_norm_embed", "embedding", "mtp_embed_norm", "mtp.pre_fc_norm_embedding"),
        norm("mtp_norm_hidden", "target_hidden", "mtp_hidden_norm", "mtp.pre_fc_norm_hidden"),
        SliceableOp(type="AxConcat", name="mtp_join", attrs={"dim": len(shape) - 1},
                    inputs_spec={"xs.0": "mtp_embed_norm", "xs.1": "mtp_hidden_norm"},
                    outputs_spec={"r": "mtp_joined"}),
        SliceableOp(type="AxFullyConnected", name="mtp_fc", attrs={"output_dtype": "bf16", "const_inputs": attrs.get_fc_attrs("mtp.fc", "bf16")},
                    inputs_spec={"x": "mtp_joined"}, outputs_spec={"r": "input"}),
    ]
    inputs = ["target_hidden", "embedding", *(name for name in graph.inputs if name != "input")]
    outputs = [name if name != "output" else "draft_hidden" for name in graph.outputs]
    final = norm("mtp_output_norm", "output", "draft_hidden", "model.norm")
    return replace(graph, ops=[*setup, *graph.ops, final], tensors=tensors,
                   inputs=sorted(inputs), outputs=sorted(outputs),
                   ddr_tensor=(graph.ddr_tensor - {"input", "output"}) | set(inputs) | set(outputs))


def ports(graph, names):
    return {name: {"shape": list(graph.tensors[name].shape), "dtype": str(graph.tensors[name].dtype)}
            for name in names}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--context", type=int, default=256)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    graph = build_draft(args.source, args.context)
    report = {"context": args.context, "inputs": ports(graph, graph.inputs),
              "outputs": ports(graph, graph.outputs), "ops": len(graph.ops)}
    print(json.dumps(report), flush=True)
    graphs = {"decode": graph}
    model_name = "qwen35_2b_mtp_p1_bf16"
    schedules = llm_utils.compile_graphs(graphs, model_name, BACKEND.AX620E, npu_mode=1)
    llm_utils.construct_axmodel(graphs, schedules, model_name, args.output, BACKEND.AX620E, npu_mode=1)
    (args.output / "ports.json").write_text(json.dumps(report, indent=2) + "\n")
    print("MTP AX620E built", flush=True)


if __name__ == "__main__":
    main()
