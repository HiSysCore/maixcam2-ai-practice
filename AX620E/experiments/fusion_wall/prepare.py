"""Create fixed-interface fusion probes and exact-MAC depthwise controls."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T, helper as H, numpy_helper as NH


TYPES = {"S8":T.INT8,"FP32":T.FLOAT,"S16":T.INT16}


class Graph:
    def __init__(self):
        self.nodes,self.params,self.ports,self.inputs=[],[],{},[]

    def tensor(self,name,shape,dtype="S8",input=False):
        self.ports[name]=H.make_tensor_value_info(name,TYPES[dtype],list(shape))
        if input:
            self.inputs.append(name)

    def constant(self,name,v):
        self.params.append(NH.from_array(np.asarray(v),name))

    def op(self,name,kind,inputs,out,result_shape,dtype="S8",**attrs):
        self.nodes.append(H.make_node(kind,inputs,[out],name=name,**attrs))
        self.tensor(out,result_shape,dtype)
        return out

    def conv(self,label,x,y,shape,weight,groups=1,scale=1.0,wname=None):
        wname=wname or "w_"+label
        if not any(t.name==wname for t in self.params):
            self.constant(wname,weight)
        k=weight.shape[2]; p=k//2
        # ReLU is only expressed explicitly in the graph; do not assume fusion.
        return self.op(label,"AxQuantizedConv",[x,wname],y,shape,ksize=[k,k],stride=[1,1],dilation=[1,1],
                       padding=[p]*4,group=groups,layout="NHWC",input_dtype="S8",input_scales=[1.0],
                       input_zeropoints=[0],weight_dtype="S8",weight_scales=[scale]*shape[-1],
                       output_dtype="S8",output_scales=[1.0],output_zeropoints=[0],quant_method=0)

    def save(self,p,extra_outputs=()):
        p.mkdir(parents=True,exist_ok=True)
        o=["y",*extra_outputs]
        g=H.make_graph(self.nodes,"ax-model",[self.ports[n] for n in self.inputs],
                       [self.ports[n] for n in o],self.params,
                       value_info=[v for k,v in self.ports.items() if k not in self.inputs+o])
        onnx.save(H.make_model(g,producer_name="Pulsar2",ir_version=6,opset_imports=[H.make_opsetid("",11)]),p/"model.onnx")
        cfg=dict(model_type="QuantAxModel",target_hardware="AX620E",npu_mode="NPU2",compiler=dict(npu_perf=True))
        (p/"config.json").write_text(json.dumps(cfg))


def weights(rng,n,k,s):
    return rng.choice(np.array([-1,1],np.int8),(n,k,s,s))


def store(p,sub,arrays,ref):
    (p/sub).mkdir(exist_ok=True)
    for k,v in arrays.items():
        v.tofile(p/sub/(k+".bin"))
    ref.astype(np.int8).tofile(p/(("check_" if sub=="check" else "")+"reference.bin"))


def fusion(root,h,act,variant):
    c=32; shape=(1,h,h,c)
    p=root/f"h{h}_w{h}_{act}_{variant}_d1"
    g=Graph(); g.tensor("x",shape,input=True)
    if act=="add":g.tensor("r",shape,input=True)
    weight=weights(np.random.default_rng(620),c,c,1)
    mid=g.conv("conv","x","y" if act=="none" else "mid",shape,weight)
    if act!="none":
        mid0=mid; here=shape; r="r"; cast=variant=="cast"
        if variant in ("reshape","transpose"):
            here=(1,h*h,c) if variant=="reshape" else (1,c,h,h)
            kind="AxReshape" if variant=="reshape" else "AxTranspose"
            opts={"shape":list(here)} if variant=="reshape" else {"perm":[0,3,1,2]}
            mid=g.op("glue_in",kind,[mid],"u",here,**opts)
            if act=="add":r=g.op("glue_side",kind,[r],"rv",here,**opts)
        elif variant=="cast_roundtrip":
            f=g.op("glue_widen","AxCast",[mid],"u16",here,"S16",to="S16")
            mid=g.op("glue_narrow","AxCast",[f],"u",here,to="S8")
        if cast:
            mid=g.op("glue_in","AxCast",[mid],"uf",here,"FP32",to="FP32")
            if act=="add":r=g.op("glue_side","AxCast",[r],"rf",here,"FP32",to="FP32")
        out="y" if variant in ("direct","tap","cast_roundtrip") else "post"
        dt="FP32" if cast else "S8"
        if act=="relu":
            g.op("postop","AxRelu",[mid],out,here,dt,output_dtype=dt)
        elif act=="add":
            g.op("postop","AxAdd",[mid,r],out,here,dt,output_dtype=dt)
        elif cast:
            g.constant("quarter",np.full((1,)*4,0.25,np.float32))
            g.constant("four",np.full((1,)*4,4,np.float32))
            u=g.op("scale_in","AxMul",[mid,"quarter"],"us",here,"FP32",output_dtype="FP32")
            z=g.op("postop","AxSilu",[u],"z",here,"FP32",output_dtype="FP32")
            g.op("scale_out","AxMul",[z,"four"],out,here,"FP32",output_dtype="FP32")
        else:
            g.op("postop","AxQuantizedSilu",[mid],out,here,output_dtype="S8",quant_method=0,
                 input_scales=[0.25],input_zeropoints=[0],output_scales=[0.25],output_zeropoints=[0])
        if variant == "transpose":g.op("glue_out","AxTranspose",[out],"y",shape,perm=[0,2,3,1])
        if variant == "reshape":g.op("glue_out","AxReshape",[out],"y",shape,shape=list(shape))
        if cast:g.op("glue_out","AxCast",[out],"y",shape,to="S8")
        extras=(mid0,) if variant=="tap" else ()
    else:
        extras=()
    g.save(p,extras)
    for sub,s in (("input",621),("check",622)):
        rng=np.random.default_rng(s)
        x=rng.integers(-2,3,shape,dtype=np.int8)
        a={"x":x}
        v=x.astype(np.float32) @ weight[:,:,0,0].astype(np.float32).T
        if act=="add":
            a["r"]=rng.integers(-8,9,shape,dtype=np.int8); v+=a["r"]
        if act=="relu":v=np.maximum(v,0)
        if act=="silu":v=np.rint(v/(1+np.exp(-v*.25)))
        store(p,sub,a,v)
    b=h*h*c
    return dict(case=p.name,family="fusion",h=h,c=c,k=c,act=act,variant=variant,depth=1,
                macs=h*h*c*c,in_bytes=b*(1+(act=="add")),out_bytes=b*(1+bool(extras)),mid_bytes=b)


def conv_ref(x,w,group):
    h,cols=x.shape[1:3]; s=w.shape[2]; p=s//2
    x=np.pad(x.astype(np.float32),((0,0),(p,p),(p,p),(0,0)))
    z=np.zeros((1,h,cols,len(w)),np.float32)
    for i in range(s):
        for j in range(s):
            q=x[:,i:i+h,j:j+cols,:]
            ww=w[:,:,i,j].astype(np.float32)
            z+=q*ww[:,0] if group>1 else q@ww.T
    return z


def wall(root,h,tag,variant,depth=1):
    # 9*K_dense*N = K_dw*(9+N), with a genuine 1:1 depthwise stage.
    kd,k,n={"n72":(16,128,72),"n144":(34,288,144)}[tag] if variant!="dw" else (0,64,64)
    if variant=="dense":k=kd
    if variant=="dw":n=k
    p=root/f"h{h}_w{h}_{tag}_{variant}_d{depth}"
    rng=np.random.default_rng(620); g=Graph(); g.tensor("x",(1,h,h,k),input=True)
    dw=weights(rng,k,1,3); pw=weights(rng,n,k,1); dense=weights(rng,n,k,3)
    ops=[]
    if variant=="dense":ops=[(dense,1,1.0)]
    if variant=="separable":ops=[(dw,k,1.0),(pw,1,1.0)]
    if variant=="dw":ops=[(dw,k,1.0)]*depth
    inp="x"
    for i,(w,group,scale) in enumerate(ops):
        out="y" if i+1==len(ops) else ("mid" if variant=="separable" else f"mid{i}")
        inp=g.conv(f"conv{i}",inp,out,(1,h,h,len(w)),w,group,scale,wname="w_shared" if variant=="dw" else None)
    g.save(p)
    for sub,seed in (("input",621),("check",622)):
        x=np.random.default_rng(seed).integers(-1,2,(1,h,h,k),dtype=np.int8)
        y=x
        for w,group,scale in ops:
            y=np.clip(np.rint(conv_ref(y,w,group)*scale),-128,127)
        store(p,sub,{"x":x},y)
    mac=sum(h*h*w.shape[0]*w.shape[1]*w.shape[2]**2 for w,_,_ in ops)
    return dict(case=p.name,family="wall",h=h,c=n,k=k,act=tag,variant=variant,depth=depth,
                macs=mac,in_bytes=h*h*k,out_bytes=h*h*n,mid_bytes=h*h*k if len(ops)>1 else 0)


def streaming(root,h):
    k=64;shape=(1,h,h,k); out_shape=(1,h,h,k)
    p=root/f"h{h}_w{h}_mem_transpose_d1"
    g=Graph();g.tensor("x",shape,input=True)
    g.op("transpose","AxTranspose",["x"],"y",out_shape,perm=[0,2,1,3]);g.save(p)
    for sub,seed in (("input",621),("check",622)):
        x=np.random.default_rng(seed).integers(-64,65,shape,dtype=np.int8)
        store(p,sub,{"x":x},x.transpose(0,2,1,3))
    return dict(case=p.name,family="stream",h=h,c=k,k=k,act="mem",variant="transpose",depth=1,
                macs=0,in_bytes=h*h*k,out_bytes=h*h*k,mid_bytes=0)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("--family",choices=("fusion","wall","stream"),required=True)
    ap.add_argument("--pilot",action="store_true")
    a=ap.parse_args(); a.root.mkdir(parents=True,exist_ok=True)
    rows,groups=[],[]
    def group(label,items):
        rows.extend(items)
        groups.append(f"{label} "+" ".join(x["case"] for x in items))
    if a.family=="fusion":
        for h in ((32,) if a.pilot else (32,96,224)):
            for act in ("relu","silu","add"):
                group(f"{act}_{h}",[fusion(a.root,h,act,v) for v in ("direct","reshape","transpose","cast_roundtrip","cast","tap")])
            group(f"conv_{h}",[fusion(a.root,h,"none","direct")])
    elif a.family=="wall":
        for h in ((32,) if a.pilot else (32,64,128,192)):
            for tag in ("n72","n144"):
                equal=[wall(a.root,h,tag,v) for v in ("dense","separable")]
                assert equal[0]["macs"]==equal[1]["macs"]
                group(f"{tag}_{h}",equal)
        for h in ((32,) if a.pilot else (32,64,128,224)):
            group(f"dw_{h}",[wall(a.root,h,"n72","dw",d) for d in (1,2,6)])
    else:
        for h in (224,256,320,384):
            group(f"stream_{h}",[streaming(a.root,h),wall(a.root,h,"n72","dw")])
    with (a.root/"manifest.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (a.root/"groups.txt").write_text("\n".join(groups)+"\n")
