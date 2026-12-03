"""Compile AX620E native INT4 decoder layers with trained QAT MLP weights."""

from argparse import ArgumentParser
from dataclasses import replace
import importlib
import json
from pathlib import Path
import re
import sys
import time

import ml_dtypes
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "board_eval")]
from axnn.backend import BACKEND
from axnn.opset.tensor import Tensor
from axnn.yasched.llm_builder import llm_utils
from axnn.yasched.llm_config.qwen3_5_text import build_layer
from axnn.yasched.onepass_op import SliceableOp
from board_eval.build_w4_vocab import fit_signed_int4
from checkpoint import Checkpoint, vendor_config
from compile_decoder import LocalAttrs, select_layers
from graph_fixes import fp32_recurrent_state, split_token_norms
from int4_conv import ConvProjection

MLP = ("gate_proj", "up_proj", "down_proj")


def signed_codes(packed):
    q = np.empty((packed.shape[0], packed.shape[1]*2), dtype=np.int8)
    q[:, ::2] = packed & 15
    q[:, 1::2] = packed >> 4
    q[q >= 8] -= 16
    return q.astype(ml_dtypes.int4)


def normalize_weights(weight):
    q = np.empty(weight.shape, dtype=ml_dtypes.int4)
    s = np.empty(weight.shape[0], dtype=np.float32)
    for start in range(0, len(q), 512):
        stop = min(len(q), start+512)
        q[start:stop], s[start:stop] = fit_signed_int4(weight[start:stop])
    return q, s


class FrozenAttention:
    """Map saved INT4 rows and learned scales to the compiler's head shards."""

    def __init__(self, directory, source, layer):
        path = directory / f"layer-{layer:02d}.safetensors"
        payload = Checkpoint(directory, filenames=[path.name])
        self.projections = {}
        self.coverage = {}
        for key in sorted(payload.entries):
            if not key.endswith(".packed") or payload.read(key).shape[0] < 128:
                continue
            name = key.removesuffix(".packed")
            original = source.read(f"model.language_model.layers.{layer}.{name}.weight")
            codes = signed_codes(payload.read(key))
            scales = payload.read(name + ".scale")
            if original.shape != codes.shape or scales.shape != (codes.shape[0],):
                raise ValueError(f"Invalid frozen projection dimensions for layer {layer} {name}")
            self.projections[name] = (original, codes, scales)
            self.coverage[name] = set()

    def __call__(self, op, weight):
        match = re.fullmatch(r"(.*)_(\d+)", op.name)
        if not match or match[1] not in self.projections:
            raise ValueError(f"Missing frozen attention rows for {op.name}")
        name, shard = match[1], int(match[2])
        original, codes, scales = self.projections[name]
        first, end = shard * weight.shape[0], (shard + 1) * weight.shape[0]
        if np.array_equal(original[first:end], weight):
            rows = list(range(first, end))
        else:
            locations = {row.tobytes(): index for index, row in enumerate(original)}
            if len(locations) != len(original):
                raise ValueError(f"Ambiguous frozen row order for {op.name}")
            rows = [locations[row.tobytes()] for row in weight]
        if self.coverage[name].intersection(rows):
            raise ValueError(f"Repeated frozen attention rows in {op.name}")
        self.coverage[name].update(rows)
        return np.ascontiguousarray(codes[rows]), np.ascontiguousarray(scales[rows])

    def verify(self):
        for name, (original, _, _) in self.projections.items():
            if self.coverage[name] != set(range(len(original))):
                raise ValueError(f"Incomplete frozen attention rows for {name}")


def native_weights(graph, qat, attention_type, fit_projection=None):
    tensors, operations = dict(graph.tensors), []
    for op in graph.ops:
        params = op.attrs.get("const_inputs", {})
        if qat and op.name == "post_attention_layernorm_0":
            d = qat.read("norm_divisor")
            attrs = {**op.attrs, "const_inputs": {**params, "scale": params["scale"] / d, "bias": params["bias"] / d}}
            operations.append(replace(op, attrs=attrs))
            continue
        if op.type != "AxFullyConnected" or params["w"].ndim != 2 or min(params["w"].shape) < 128:
            operations.append(op)
            continue
        name = op.name.removeprefix("mlp.").removesuffix("_0")
        if qat and op.name.startswith("mlp.") and name in MLP:
            q, s = signed_codes(qat.read(f"{name}.packed")), qat.read(f"{name}.scale").copy()
        elif op.name.startswith("mlp.") or attention_type == "s4":
            if not np.all(params["w_scale"] == 1):
                raise ValueError(f"Unexpected floating weight scaling in {op.name}")
            q, s = fit_projection(op, params["w"]) if fit_projection else normalize_weights(params["w"])
        else:
            operations.append(op)
            continue
        src = op.inputs_spec["x"]
        if str(tensors[src].dtype) == "FP32":
            cast = f"{op.name}_native_bf16"
            tensors[cast] = Tensor(cast, tensors[src].shape, "bf16")
            operations.append(SliceableOp(type="AxCast", name=cast, attrs={"to": "bf16"},
                                          inputs_spec={"x": src}, outputs_spec={"r": cast}))
            src = cast
        new = {**params, "w": q, "w_scale": s}
        operations.append(replace(op, inputs_spec={"x": src}, attrs={**op.attrs, "const_inputs": new}))
    return replace(graph, ops=operations, tensors=tensors)


def integer_mlp(graph,clip_values,unsigned=False,chunk=0,bits=4,nibbles=False):
    """Use integer MLP inputs and W4 weights with S32 dot products."""
    b = ConvProjection(graph)
    stations = {}
    dtype, zero = ("s8",np.int8(0)) if bits==8 else (
        ("u4",ml_dtypes.uint4(8)) if unsigned else ("s4",ml_dtypes.int4(0)))
    bound=(1 << (bits-1))-1

    def scalar(name,value):
        return b.constant(name,np.array([value],dtype=np.float32))

    def encode_nibbles(name,value,shape):
        q8=b.emit("AxQuantizeLinear",name+"_quantized_s8",{"x":value},shape,"s8",
                  {"output_dtype":"s8","const_inputs":{"r_scale":np.float32(1),"r_zeropoint":np.int8(0)}})
        q8=b.cast(name+"_s8_float",q8,"fp32")
        scaled=b.binary("AxMul",name+"_over_16",q8,scalar(name+"_fraction",1/16),shape)
        high=b.emit("AxFloor",name+"_high_int",{"x":scaled},shape,"s32",{})
        high=b.cast(name+"_high",high,"fp32")
        base=b.binary("AxMul",name+"_high_16",high,scalar(name+"_base16",16),shape)
        low=b.binary("AxSub",name+"_low",q8,base,shape)
        low=b.binary("AxSub",name+"_low_centered",low,scalar(name+"_center",8),shape)
        stacked_shape=(shape[0],2*shape[1],shape[2])
        stacked=b.emit("AxConcat",name+"_stacked",{"xs.0":high,"xs.1":low},stacked_shape,"fp32",{"dim":1})
        nhwc=(*stacked_shape[:2],1,stacked_shape[-1])
        stacked=b.reshape(name+"_nhwc",stacked,nhwc)
        return b.emit("AxQuantizeLinear",name+"_quantized",{"x":stacked},nhwc,"s4",
                      {"output_dtype":"s4","const_inputs":{"r_scale":np.float32(1),"r_zeropoint":ml_dtypes.int4(0)}})

    def inputs(src, clip):
        key = (src, clip)
        if key in stations:
            return stations[key]
        stem = f"{src}_a{bits}"
        shape = b.tensors[src].shape
        fp = b.cast(stem + "_float", src, "fp32")
        absval = b.emit("AxAbs", stem + "_abs", {"x": fp}, shape, "fp32", {})
        p_shape = (*shape[:-1], 1)
        peak = b.emit("AxReduceMax", stem + "_peak", {"x": absval}, p_shape, "fp32", {"dim": [2], "keepdims": True})
        inverse = b.constant(stem + "_divisor", np.array([clip / bound], dtype=np.float32))
        scale = b.binary("AxMul", stem + "_scale", peak, inverse, p_shape)
        epsilon = b.constant(stem + "_eps", np.array([1e-10], dtype=np.float32))
        scale = b.binary("AxMax", stem + "_scale_epsilon", scale, epsilon, p_shape)
        normalized = b.binary("AxDiv", stem + "_normalized", fp, scale, shape)
        min_code = b.constant(stem + "_min", np.array([-bound], dtype=np.float32))
        max_code = b.constant(stem + "_max", np.array([bound], dtype=np.float32))
        normalized = b.binary("AxMax", stem + "_lower", normalized, min_code, shape)
        normalized = b.binary("AxMin", stem + "_clip", normalized, max_code, shape)
        parts = []
        for start in range(0,shape[-1],chunk or shape[-1]):
            end = min(start+(chunk or shape[-1]),shape[-1])
            segment = normalized
            label = f"{stem}_{start}"
            if start or end!=shape[-1]:
                segment = b.emit("AxSlice",label+"_activations",{"x":normalized},(*shape[:2],end-start),"fp32",
                                 {"dims":[2],"starts":[start],"ends":[end],"steps":[1]})
            if nibbles:
                q=encode_nibbles(label,segment,(*shape[:2],end-start))
            else:
                nhwc = (*shape[:2],1,end-start)
                segment = b.reshape(label+"_nhwc",segment,nhwc)
                q = b.emit("AxQuantizeLinear",label+"_quantized",{"x":segment},nhwc,dtype,
                           {"output_dtype":dtype,"const_inputs":{"r_scale":np.float32(1),"r_zeropoint":zero}})
            parts.append((q,start,end))
        stations[key] = (parts, scale)
        return parts, scale

    for op in graph.ops:
        mlp_name = op.name.removeprefix("mlp.").removesuffix("_0")
        if op.type != "AxFullyConnected" or mlp_name not in MLP:
            b.ops.append(op)
            continue
        src, dst = op.inputs_spec["x"], op.outputs_spec["r"]
        parts, xscale = inputs(src, float(clip_values[1 if mlp_name == "down_proj" else 0]))
        base = op.attrs["const_inputs"]
        signed = base["w"]
        rows = signed.shape[0]
        shape = b.tensors[dst].shape
        stem = f"{op.name}_native_a{bits}"
        if signed.dtype != ml_dtypes.int4 or np.any(base["b"]):
            raise ValueError("Native INT4 activation path expects bias-free INT4 MLP projections")
        attrs = {"group": 1, "stride": (1, 1), "padding": (0, 0, 0, 0), "dilation": (1, 1),
                 "layout": "NHWC", "output_dtype": "s32"}
        accum = None
        for q,start,end in parts:
            const = {"w":np.ascontiguousarray(signed[:,start:end]).reshape(rows,end-start,1,1),
                     "b":np.zeros(rows,np.int32),"x_scale":np.float32(1),"w_scale":np.ones(rows,np.float32),
                     "r_scale":np.float32(1),"x_zeropoint":np.int32(int(zero)),"r_zeropoint":np.int32(0)}
            label=f"{stem}_{start}"
            conv_rows=shape[1]*(2 if nibbles else 1)
            dot=b.emit("AxQuantizedConv",label+"_conv",{"x":q},(shape[0],conv_rows,1,rows),"s32",
                       {**attrs,"const_inputs":const})
            dot=b.reshape(label+"_matrix",dot,(shape[0],conv_rows,rows))
            if nibbles:
                high=b.cast(label+"_int4_high",b.group_slice(label+"_slice_high",dot,0,shape[1]),"fp32")
                low=b.cast(label+"_int4_low",b.group_slice(label+"_slice_low",dot,shape[1],conv_rows),"fp32")
                high=b.binary("AxMul",label+"_combine_high",high,scalar(label+"_base16",16),shape)
                dot=b.binary("AxAdd",label+"_combine_low",high,low,shape)
                row_sum=8*signed[:,start:end].astype(np.int32).sum(-1).astype(np.float32).reshape(1,1,rows)
                dot=b.binary("AxAdd",label+"_uncenter",dot,b.constant(label+"_offset",row_sum),shape)
            else:
                dot=b.cast(label+"_float",dot,"fp32")
            accum=dot if accum is None else b.binary("AxAdd",label+"_sum",accum,dot,shape)
        wscale = b.constant(stem + "_weights", np.ascontiguousarray(base["w_scale"].reshape(1, 1, rows)))
        scale = b.binary("AxMul", stem + "_rescale", xscale, wscale, shape)
        b.emit("AxMul", stem + "_result", {"x": accum, "y": scale}, shape, "bf16", {"output_dtype": "bf16"}, output=dst)
    return b.finish(graph)


def save_layer(args, cfg, source, index):
    name = f"qwen3_5_text_t{args.tokens}_l{index}"
    path = args.output / f"{name}.axmodel"
    if path.exists():
        print("reuse", path, flush=True)
        return
    linear = cfg.layer_types[index] == "linear_attention"
    if linear and args.tokens != 1:
        from block_gdn import block_gdn
    graph = build_layer(1 if linear else args.tokens, lastN=args.context - (1 if linear else args.tokens),
                        layer_num=index, m_type="bf16", w_dtype="bf16", al=LocalAttrs(source, cfg), cfg=cfg)
    if linear:
        graph = fp32_recurrent_state(graph)
        if args.fuse_gdn_dots:
            from block_gdn import fuse_state_dots
            graph = fuse_state_dots(graph)
    qat = None
    if args.qat:
        artefact = args.qat / "mlp" / f"layer-{index:02}.safetensors"
        end = time.monotonic()+args.wait_weights
        while not artefact.exists() and time.monotonic()<end:
            time.sleep(1)
        if not artefact.exists():
            raise FileNotFoundError(artefact)
        qat = Checkpoint(artefact.parent, filenames=[artefact.name])
    frozen = FrozenAttention(args.attention_packs, source, index) if args.attention_packs else None
    graph = native_weights(graph, qat, args.attention, fit_projection=frozen)
    if frozen:
        frozen.verify()
    if linear and args.tokens != 1:
        graph = block_gdn(graph, args.tokens, parallel_recurrence=args.parallel_gdn or args.lazy_gdn,
                          lazy_commit=args.lazy_gdn,bf16_dots=args.bf16_gdn_dots,project_pending=args.project_pending_gdn,
                          append_only=args.append_only_gdn,pending_slots=args.pending_gdn_slots)
    if args.a4:
        graph = integer_mlp(graph,qat.read("activation_clips"),unsigned=args.a4_unsigned,chunk=args.a4_chunk)
    if args.a8_mlp:
        graph = integer_mlp(graph,(1.,1.),chunk=2048,bits=8,nibbles=args.a8_nibbles)
    if args.block_linear:
        from block_linear import lower_block_linears
        graph = lower_block_linears(graph,args.block_linear)
    if args.tokens != 1:
        graph = split_token_norms(graph)
    modes = {"decode": graph}
    io = {role: {key: [list(graph.tensors[key].shape), str(graph.tensors[key].dtype)] for key in names}
          for role, names in (("inputs", graph.inputs), ("outputs", graph.outputs))}
    (args.output / f"{name}.io.json").write_text(json.dumps(io, indent=2) + "\n")
    schedule = llm_utils.compile_graphs(modes, name, BACKEND.AX620E, npu_mode=1)
    llm_utils.construct_axmodel(modes, schedule, name, args.output, BACKEND.AX620E, npu_mode=1)
    print(f"compiled {path}: {path.stat().st_size} bytes", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--qat", type=Path)
    parser.add_argument("--layers", type=select_layers, default=list(range(24)))
    parser.add_argument("--tokens", type=int, default=1, choices=(1, 2, 4))
    parser.add_argument("--context", type=int, default=256)
    parser.add_argument("--attention", choices=("s4", "bf16"), default="s4")
    parser.add_argument("--attention-packs", type=Path, help="Use exact INT4 rows and scales from a frozen QAT checkpoint")
    parser.add_argument("--a4", action="store_true")
    parser.add_argument("--a8-mlp", action="store_true", help="Use per-token symmetric INT8 activations within W4 MLPs")
    parser.add_argument("--a8-nibbles", action="store_true", help="Express each INT8 dot product as two signed INT4 terms")
    parser.add_argument("--a4-unsigned", action="store_true", help="Encode the same signed levels as U4 with zero point 8")
    parser.add_argument("--a4-chunk", type=int, default=0, help="Use INT4 partial dot products while retaining one activation scale")
    parser.add_argument("--block-linear", choices=("conv", "a8", "nibbles", "pad8", "pad16", "split1536"))
    parser.add_argument("--fuse-gdn-dots", action="store_true")
    parser.add_argument("--parallel-gdn", action="store_true")
    parser.add_argument("--lazy-gdn", action="store_true", help="Materialize only the accepted V state on the next call")
    parser.add_argument("--bf16-gdn-dots", action="store_true", help="Use BF16 operands with FP32 outputs for block state dot products")
    parser.add_argument("--project-pending-gdn", action="store_true", help="Project cached state and pending updates separately")
    parser.add_argument("--append-only-gdn", action="store_true", help="Compile a probe returning only low-rank state updates")
    parser.add_argument("--pending-gdn-slots", type=int, help="Number of previous low-rank updates stored per layer")
    parser.add_argument("--wait-weights", type=int, default=0)
    args = parser.parse_args()
    if args.attention_packs and (args.attention != "s4" or not args.qat):
        parser.error("Frozen attention packs require INT4 attention and the matching QAT MLP directory")
    if args.a4 and args.a8_mlp:
        parser.error("Choose one integer MLP activation format")
    if args.a8_nibbles and not args.a8_mlp:
        parser.error("--a8-nibbles requires --a8-mlp")
    if args.bf16_gdn_dots and not (args.parallel_gdn or args.lazy_gdn):
        parser.error("--bf16-gdn-dots requires block recurrence")
    if args.project_pending_gdn and not args.lazy_gdn:
        parser.error("--project-pending-gdn requires --lazy-gdn")
    if args.append_only_gdn and not args.lazy_gdn:
        parser.error("--append-only-gdn requires --lazy-gdn")
    if args.pending_gdn_slots is not None and (not args.lazy_gdn or args.pending_gdn_slots<args.tokens):
        parser.error("--pending-gdn-slots needs deferred recurrence and at least the graph token count")
    if (args.a4_unsigned or args.a4_chunk) and not args.a4:
        parser.error("A4 layout options require --a4")
    if args.a4_chunk < 0 or args.a4_chunk % 128:
        parser.error("--a4-chunk must be aligned to 128")
    if (args.parallel_gdn or args.lazy_gdn) and (args.tokens == 1 or args.fuse_gdn_dots):
        parser.error("Block GDN requires a multi-position graph and its own dot products")
    if args.a4 and (not args.qat or json.loads((args.qat/"config.json").read_text())["activation_group_size"] != 0):
        parser.error("The one-scale-per-token A4 compiler requires a matching QAT checkpoint")
    args.output.mkdir(parents=True, exist_ok=True)
    importlib.import_module("native_poly")
    cfg = vendor_config(args.source, args.context)
    source = Checkpoint(args.source, reconstruct_bf16=True)
    for index in args.layers:
        save_layer(args, cfg, source, index)


if __name__ == "__main__":
    main()
