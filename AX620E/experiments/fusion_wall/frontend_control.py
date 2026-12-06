"""Check ordinary ONNX/PTQ lowering independently from the typed probes."""
import argparse
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T, helper as H, numpy_helper as NH


def generate(root,size):
    shape=(1,32,size,size)
    rng=np.random.default_rng(620)
    root.mkdir(parents=True,exist_ok=True)
    with tarfile.open(root/"calibration.tar","w") as tar:
        for i in range(8):
            b=io.BytesIO();np.save(b,rng.uniform(-2,2,shape).astype(np.float32));raw=b.getvalue()
            m=tarfile.TarInfo(f"{i}.npy");m.size=len(raw);tar.addfile(m,io.BytesIO(raw))
    w=rng.choice(np.array([-0.125,0.125],np.float32),(32,32,1,1))
    p=lambda n:H.make_tensor_value_info(n,T.FLOAT,shape)
    cases=[]
    for act in ("conv","relu","relu_reshape","silu","add_scalar","add_runtime"):
        d=root/f"h{size}_w{size}_onnx_{act}_d1";d.mkdir(exist_ok=True)
        cases.append(d.name)
        init=[NH.from_array(w,"w")]; ins=[p("x")]
        nodes=[H.make_node("Conv",["x","w"],["y" if act=="conv" else "mid"],name="conv")]
        if act=="relu":nodes.append(H.make_node("Relu",["mid"],["y"],name="postop"))
        if act=="relu_reshape":
            init.extend([NH.from_array(np.array([1,32,size*size],np.int64),"s1"),NH.from_array(np.array(shape,np.int64),"s2")])
            nodes.extend([H.make_node("Reshape",["mid","s1"],["u"],name="glue_in"),
                          H.make_node("Relu",["u"],["v"],name="postop"),H.make_node("Reshape",["v","s2"],["y"],name="glue_out")])
        if act=="silu":nodes.extend([H.make_node("Sigmoid",["mid"],["s"],name="sigmoid"),H.make_node("Mul",["mid","s"],["y"],name="postop")])
        if act.startswith("add_"):
            if act=="add_scalar":init.append(NH.from_array(np.array(0.25,np.float32),"r"))
            else:ins.append(p("r"))
            nodes.append(H.make_node("Add",["mid","r"],["y"],name="postop"))
        g=H.make_graph(nodes,"control",ins,[p("y")],init)
        onnx.save(H.make_model(g,ir_version=8,opset_imports=[H.make_opsetid("",13)]),d/"model.onnx")
        cfg=dict(model_type="ONNX",target_hardware="AX620E",npu_mode="NPU2",compiler=dict(npu_perf=True),
                 quant=dict(input_configs=[dict(tensor_name=v.name,calibration_dataset=str((root/"calibration.tar").resolve()),
                                               calibration_format="Numpy",calibration_size=8) for v in ins]),
                 debug=dict(dump_frontend_graph=True))
        (d/"config.json").write_text(json.dumps(cfg))
        for sub,seed in (("input",621),("check",622)):
            (d/sub).mkdir(exist_ok=True)
            rng2=np.random.default_rng(seed)
            x=rng2.uniform(-2,2,shape).astype(np.float32)
            y=(x.transpose(0,2,3,1)@w[:,:,0,0].T).transpose(0,3,1,2)
            x.tofile(d/sub/"x.bin")
            if act.startswith("relu"):y=np.maximum(0,y)
            if act=="silu":y=y/(1+np.exp(-y))
            if act=="add_scalar":y=y+0.25
            if act=="add_runtime":
                rr=rng2.uniform(-2,2,shape).astype(np.float32)
                rr.tofile(d/sub/"r.bin");y=y+rr
            y.tofile(d/(sub+"_reference.bin"))
    (root/"groups.txt").write_text(f"relu_{size} "+" ".join(c for c in cases if "_relu" in c or "_conv_" in c)+"\n"
                                  +f"others_{size} "+" ".join(c for c in cases if "_relu" not in c and "_conv_" not in c)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("--size",type=int,default=32);a=p.parse_args();generate(a.root,a.size)
