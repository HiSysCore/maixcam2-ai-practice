"""Build native INT4 Qwen3.5 MTP draft models for proposals and committed-prefix updates."""

from argparse import ArgumentParser
from dataclasses import replace
import json
from pathlib import Path

import ml_dtypes
import numpy as np

from native_compile import native_weights, normalize_weights, signed_codes
from build_head import save
from build_mtp import build_draft, ports
from checkpoint import Checkpoint
from graph_fixes import split_token_norms
from int4_conv import ConvProjection


def fit_trained_projections(path, residual=False):
    source = Checkpoint(path.parent, filenames=[path.name])
    packed_key,scale_key=(".residual_packed",".residual_scale") if residual else (".packed",".scale")
    weights = {name.removesuffix(packed_key): (signed_codes(source.read(name)),
               source.read(name.removesuffix(packed_key)+scale_key))
               for name in source.keys() if name.endswith(packed_key)}

    def weight_for(op, original):
        if op.name == "mtp_fc":
            name, index = "fc", 0
        else:
            name, index = op.name.rsplit("_", 1)
            name, index = "layers.0." + name, int(index)
        code, scale = weights[name]
        start, end = index * len(original), (index + 1) * len(original)
        if code[start:end].shape != original.shape or scale.shape[0] != len(code):
            raise ValueError(f"Unexpected QAT draft weight layout for {op.name}")
        return code[start:end].copy(), scale[start:end].copy()

    return weight_for


def lower_higher_precision(original, graph, scheme, trained=None, residual_members=()):
    source = {op.name: op.attrs["const_inputs"]["w"] for op in original.ops if op.type == "AxFullyConnected"}
    b = ConvProjection(graph)
    inputs = {}
    for op in graph.ops:
        if op.type != "AxFullyConnected" or op.name not in source:
            b.ops.append(op)
            continue
        if scheme=="dual4" and residual_members:
            section="fc" if op.name=="mtp_fc" else "mlp" if op.name.startswith("mlp.") else "attention"
            if section not in residual_members:
                b.ops.append(op)
                continue
        w = source[op.name].astype(np.float32)
        params = op.attrs["const_inputs"]
        if scheme in ("group128","manual128"):
            rows, width = w.shape
            if trained:
                layout, scales = trained(op,w)
                if scales.shape!=(rows,width//128):
                    raise ValueError(f"Expected 128-weight groups in {op.name}")
                scales = np.ascontiguousarray(scales.T)
            else:
                blocks = w.reshape(rows,width//128,128).transpose(1,0,2).reshape(-1,128)
                codes, scales = normalize_weights(blocks)
                scales = scales.reshape(width//128,rows)
                layout = codes.reshape(width//128,rows,128).transpose(1,0,2).reshape(rows,width)
            const = {**params,"w":np.ascontiguousarray(layout),"w_scale":scales,"w_zeropoint":np.zeros_like(scales)}
            if scheme == "group128":
                b.ops.append(replace(op,type="AxGroupQuantizedWeightFullyConnected",attrs={**op.attrs,"const_inputs":const}))
                continue
            src, dst = op.inputs_spec["x"], op.outputs_spec["r"]
            shape = b.tensors[dst].shape
            dots = []
            for part, scale in enumerate(scales):
                start, end = part*128, (part+1)*128
                key = src, part
                if key not in inputs:
                    inputs[key] = b.emit("AxSlice",f"{src}_g128_{part}",{"x":src},(*shape[:-1],128),"bf16",
                                         {"dims":[2],"starts":[start],"ends":[end],"steps":[1]})
                weights = {"w":np.ascontiguousarray(layout[:,start:end]),"w_scale":scale.copy(),
                           "b":params["b"] if part==0 else np.zeros_like(params["b"])}
                dots.append(b.emit("AxFullyConnected",f"{op.name}_g128_{part}",{"x":inputs[key]},shape,"fp32",
                                   {"output_dtype":"fp32","const_inputs":weights}))
            step=0
            while len(dots)>1:
                reduced = [b.binary("AxAdd",f"{op.name}_g128_sum_{step}_{i}",dots[i],dots[i+1],shape)
                           for i in range(0,len(dots)-1,2)]
                if len(dots)%2:
                    reduced.append(dots[-1])
                dots=reduced
                step+=1
            b.cast(op.name+"_g128_output",dots[0],b.tensors[dst].dtype,output=dst)
            continue
        if params["w"].dtype != ml_dtypes.int4:
            raise ValueError(f"Expected a native W4 first term for {op.name}")
        if trained:
            more, scale = trained(op,w)
        else:
            residual = w - params["w"].astype(np.float32)*params["w_scale"][:,None]
            more, scale = normalize_weights(residual)
        correction = {**params,"w":more,"w_scale":scale,"b":np.zeros_like(params["b"])}
        src, dst = op.inputs_spec["x"], op.outputs_spec["r"]
        shape, dtype = b.tensors[dst].shape, b.tensors[dst].dtype
        a = b.emit("AxFullyConnected", op.name+"_first", {"x":src}, shape, dtype, op.attrs)
        d = b.emit("AxFullyConnected", op.name+"_residual", {"x":src}, shape, dtype,
                   {**op.attrs,"const_inputs":correction})
        b.emit("AxAdd", op.name+"_merge", {"x":a,"y":d}, shape, dtype, {"output_dtype":"bf16"}, output=dst)
    return b.finish(graph)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--context",type=int,default=256)
    parser.add_argument("--block-linear",choices=("conv","a8","nibbles", "pad8", "pad16","split1536"))
    parser.add_argument("--qat",type=Path,help="INT4 QAT draft weights and optional INT4 residual")
    parser.add_argument("--quantization",choices=("row","group128","manual128","dual4"),default="row")
    parser.add_argument("--tokens",type=int,nargs="+",choices=(1,4),default=[1,4])
    parser.add_argument("--residual-on",nargs="+",choices=("fc","attention","mlp"))
    parser.add_argument("--mlp-channels",type=Path,help="A JSON array of source feed-forward channel indices")
    args=parser.parse_args()
    if args.residual_on and args.quantization!="dual4":
        parser.error("--residual-on requires dual4")
    args.output.mkdir(parents=True,exist_ok=True)
    fit = fit_trained_projections(args.qat) if args.qat else None
    residual = fit_trained_projections(args.qat,residual=True) if args.qat and args.quantization=="dual4" else None
    channels=json.loads(args.mlp_channels.read_text()) if args.mlp_channels else None
    for count in args.tokens:
        original=build_draft(args.source,args.context,count,channels)
        graph=native_weights(original,None,"s4",fit_projection=fit if args.quantization in ("row","dual4") else None)
        if args.quantization!="row":
            trained=residual if args.quantization=="dual4" else fit
            graph=lower_higher_precision(original,graph,args.quantization,trained=trained,residual_members=args.residual_on)
        if count!=1:
            if args.block_linear:
                from block_linear import lower_block_linears
                graph=lower_block_linears(graph,args.block_linear)
            graph=split_token_norms(graph)
        model=save(graph,f"mtp_w4_t{count}",args.output)
        meta={"input_tokens":count,"file":model,"quantization":args.quantization,
              "inputs":ports(graph,graph.inputs),"outputs":ports(graph,graph.outputs)}
        if args.residual_on:
            meta["residual_on"]=args.residual_on
        (args.output/f"mtp_w4_t{count}.json").write_text(json.dumps(meta,indent=2)+"\n")
        print(f"Prepared {model}",flush=True)


if __name__ == "__main__":
    main()
