"""Build light two-op chains with a controlled logical U8 intermediate size."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


COARSE = tuple(range(256*1024,3*1024**2+1,128*1024))
KINDS = ("stream","transpose","expand","reduce","flat")


def generate(root, kind, nbytes, cols, ocm_mib):
    assert nbytes % cols == 0
    rows = nbytes//cols
    case = f"h{rows}_w{cols}_{kind}_d2"
    folder = root/case
    folder.mkdir(parents=True,exist_ok=True)
    mid = [1,rows,cols]
    if kind=="flat":
        mid=[1,nbytes]
    expand = kind in ("expand","reduce")
    ishape = [1,rows,1] if expand else mid
    oshape = {"stream":mid,"flat":mid,"transpose":[1,cols,rows],"expand":[1,cols,rows],"reduce":[1,1,cols]}[kind]
    a = (np.arange(cols)%13+2).astype(np.uint8).reshape(1,1,cols) if expand else np.full((1,)*len(mid),3,np.uint8)
    init = [numpy_helper.from_array(a,"a")]
    nodes = [helper.make_node("AxAdd",["x","a"],["mid"],name="produce",output_dtype="U8")]
    if kind in ("stream","flat"):
        init.append(numpy_helper.from_array(np.full((1,)*len(mid),2,np.uint8),"b"))
        nodes.append(helper.make_node("AxMul",["mid","b"],["y"],name="consume",output_dtype="U8"))
    elif kind == "reduce":
        nodes.append(helper.make_node("AxReduceMax",["mid"],["y"],name="consume",dim=[1],keepdims=1))
    else:
        nodes.append(helper.make_node("AxTranspose",["mid"],["y"],name="consume",perm=[0,2,1]))
    def port(name, shape):
        return helper.make_tensor_value_info(name,TensorProto.UINT8,shape)
    graph = helper.make_graph(nodes,"ax-model",[port("x",ishape)],[port("y",oshape)],init,value_info=[port("mid",mid)])
    onnx.save(helper.make_model(graph,producer_name="Pulsar2",ir_version=6,
                                opset_imports=[helper.make_opsetid("",11)]),folder/"model.onnx")
    cfg = dict(model_type="QuantAxModel",target_hardware="AX620E",npu_mode="NPU2",compiler=dict(npu_perf=True))
    if ocm_mib:
        cfg["debug"] = dict(ocm_size=ocm_mib)
    (folder/"config.json").write_text(json.dumps(cfg))
    for seed, sub, reference in ((620,"input","reference.bin"),(621,"check","check_reference.bin")):
        (folder/sub).mkdir(exist_ok=True)
        x = np.random.default_rng(seed).integers(0,90,ishape,dtype=np.uint8)
        if kind=="reduce":
            x.flat[seed%rows] = 99 + seed%4
        y = x+a
        if kind in ("stream","flat"):
            y = y*2
        elif kind=="reduce":
            y = y.max(axis=1,keepdims=True)
        else:
            y = y.transpose(0,2,1)
        x.tofile(folder/sub/"x.bin")
        y.tofile(folder/reference)
    return dict(case=case,kind=kind,bytes=nbytes,rows=rows,cols=cols,input_bytes=int(np.prod(ishape)),
                output_bytes=int(np.prod(oshape)),const_bytes=sum(len(t.raw_data) for t in init),ocm_mib=ocm_mib)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--kinds",nargs="+",choices=KINDS,default=["stream"])
    p.add_argument("--bytes",nargs="+",type=int,dest="sizes",default=COARSE)
    p.add_argument("--cols",type=int,default=256)
    p.add_argument("--ocm-mib",type=float,default=0)
    p.add_argument("--group-size",type=int,default=8)
    args=p.parse_args()
    args.root.mkdir(parents=True,exist_ok=True)
    rows, groups = [],[]
    for kind in args.kinds:
        cases = [generate(args.root,kind,n,args.cols,args.ocm_mib) for n in sorted(set(args.sizes))]
        rows.extend(cases)
        # Keep all sizes of a local block in one randomized measurement batch.
        for i in range(0,len(cases),args.group_size):
            groups.append(f"{kind}_{i//args.group_size} "+" ".join(r["case"] for r in cases[i:i+args.group_size]))
    with (args.root/"manifest.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.root/"groups.txt").write_text("\n".join(groups)+"\n")
