"""Compile the low-rank INT4 shortlist and its BF16 reranking ports."""

from argparse import ArgumentParser
from dataclasses import replace
import json
from pathlib import Path
import shutil

import ml_dtypes
import numpy as np

from native_compile import signed_codes
from build_head import make_external_head, make_graph, save
from checkpoint import Checkpoint, vendor_config
from compile_decoder import LocalAttrs
from graph_fixes import split_token_norms
from axnn.opset.tensor import Tensor
from axnn.yasched.onepass_op import SliceableOp


def with_top64(graph, steps):
    """Return shortlist candidates in each shard, avoiding CPU reads of most logits."""
    dtype = graph.tensors["output"].dtype
    tensors = {**graph.tensors, "values": Tensor("values",(1,steps,64),dtype),
               "indices": Tensor("indices",(1,steps,64),"s32")}
    operation=SliceableOp(type="AxTopK",name="top64",attrs={"k":64,"dim":-1,"largest":1,"sorted":0},
                          inputs_spec={"x":"output"},outputs_spec={"values":"values","indices":"indices"})
    ports=["values","indices"]
    return replace(graph,ops=[*graph.ops,operation],tensors=tensors,outputs=ports,
                   ddr_tensor=(graph.ddr_tensor-{"output"})|set(ports))


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("compressed",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--tokens",type=int,choices=(1,4),default=1)
    parser.add_argument("--parts",type=int,nargs="+")
    parser.add_argument("--shards",type=int,choices=(1,8),default=8)
    parser.add_argument("--source",type=Path,help="Text checkpoint to compile the final RMSNorm")
    parser.add_argument("--block-linear",choices=("conv","a8","nibbles", "pad8", "pad16"))
    parser.add_argument("--topk",action="store_true")
    args=parser.parse_args()
    if args.parts is None:
        args.parts=list(range(args.shards))
    if any(index<0 or index>=args.shards for index in args.parts):
        parser.error("--parts must select existing shards")
    args.output.mkdir(parents=True,exist_ok=True)
    weight=Checkpoint(args.compressed,filenames=["compact-head.safetensors"])
    projection=weight.read("projection")
    packed,scales=(weight.read(k) for k in ("packed","scale"))
    rank,hidden=projection.shape
    suffix="" if args.tokens==1 else "_t4"
    if 0 in args.parts:
        params={"w":projection,"w_scale":np.ones(rank,dtype=np.float32),"b":np.zeros(rank,dtype=np.float32)}
        graph=make_graph("AxFullyConnected", {"output_dtype":"bf16","const_inputs":params},
                         (1,args.tokens,hidden),(1,args.tokens,rank),args.tokens)
        save(graph,f"project_t{args.tokens}",args.output)
        save(make_external_head((1,args.tokens,hidden),64*args.tokens),
             f"vocab_rerank_t{args.tokens}_{64*args.tokens}",args.output)
        if args.source:
            cfg=vendor_config(args.source,256)
            attrs=LocalAttrs(Checkpoint(args.source),cfg)
            norm={"output_dtype":"bf16","epsilon":cfg.rms_norm_eps,
                  "const_inputs":attrs.get_norm_attrs("model.norm","bf16")}
            shape=(1,args.tokens,hidden)
            graph=make_graph("AxQuantizedRMSNorm",norm,shape,shape,args.tokens)
            if args.tokens==4:
                graph=split_token_norms(graph)
            save(graph,f"target_norm_t{args.tokens}",args.output)
    shard=len(packed)//args.shards
    if len(packed)!=shard*args.shards or packed.shape[-1]*2!=rank:
        raise ValueError("Unexpected compact vocabulary dimensions")
    files=[]
    for index in args.parts:
        lo=index*shard
        q=signed_codes(packed[lo:lo+shard])
        params={"w":q,"w_scale":scales[lo:lo+shard].copy(),"b":np.zeros(shard,dtype=np.float32)}
        graph=make_graph("AxFullyConnected", {"output_dtype":"bf16","const_inputs":params},
                         (1,args.tokens,rank),(1,args.tokens,shard),args.tokens)
        if args.block_linear:
            from block_linear import lower_block_linears
            graph=lower_block_linears(graph,args.block_linear)
        if args.topk:
            graph=with_top64(graph,args.tokens)
        files.append(save(graph,f"vocab_s4_{index:02}{suffix}",args.output))
    path=args.output/f"head_t{args.tokens}_{'_'.join(map(str,args.parts))}.json"
    path.write_text(json.dumps({"models":files,"rank":rank,"rows_per_shard":shard,"positions":args.tokens},indent=2)+"\n")
    ids=args.compressed/"vocab_ids.bin"
    if ids.is_file():
        if args.shards!=1 or args.tokens!=1 or ids.stat().st_size!=len(packed)*4:
            raise ValueError("The proposal vocabulary requires one token, one shard and a complete id map")
        shutil.copyfile(ids,args.output/ids.name)


if __name__ == "__main__":
    main()
