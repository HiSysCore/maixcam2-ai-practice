"""Lower batched INT4-weight projections without the AX620E short-M FC tiler."""

import ml_dtypes
import numpy as np

from int4_conv import ConvProjection


def lower_block_linears(graph, mode):
    if mode in ("pad8", "pad16"):
        return pad_block_linears(graph, int(mode.removeprefix("pad")))
    if mode=="split1536":
        return split_block_linears(graph,1536)
    if mode not in ("conv", "a8", "nibbles"):
        raise ValueError(mode)
    b = ConvProjection(graph)
    prepared = {}

    def scalar(name, value):
        return b.constant(name,np.array([value],dtype=np.float32))

    def encode(src):
        if src in prepared:
            return prepared[src]
        stem = src + "_block_a8"
        shape = b.tensors[src].shape
        sf = (*shape[:-1],1)
        xf = b.cast(stem+"_float",src,"fp32")
        absolute = b.emit("AxAbs",stem+"_abs",{"x":xf},shape,"fp32",{})
        peak = b.emit("AxReduceMax",stem+"_peak",{"x":absolute},sf,"fp32",{"dim":[2],"keepdims":True})
        scale = b.binary("AxMul",stem+"_scale",peak,scalar(stem+"_inv",1/127),sf)
        scale = b.binary("AxMax",stem+"_nonzero",scale,scalar(stem+"_eps",1e-10),sf)
        unit = b.binary("AxDiv",stem+"_normalized",xf,scale,shape)
        if mode == "a8":
            offset = b.binary("AxAdd",stem+"_unsigned",unit,scalar(stem+"_128",128),shape)
            q = b.emit("AxQuantizeLinear",stem+"_u8",{"x":offset},shape,"u8",
                       {"output_dtype":"u8","const_inputs":{"r_scale":np.float32(1),"r_zeropoint":np.uint8(0)}})
            dtype = "u8"
        else:
            q8 = b.emit("AxQuantizeLinear",stem+"_s8",{"x":unit},shape,"s8",
                        {"output_dtype":"s8","const_inputs":{"r_scale":np.float32(1),"r_zeropoint":np.int8(0)}})
            value = b.cast(stem+"_q8_float",q8,"fp32")
            norm = b.binary("AxMul",stem+"_head_norm",value,scalar(stem+"_1_16",1/16),shape)
            high = b.emit("AxFloor",stem+"_high_s32",{"x":norm},shape,"s32",{})
            hi = b.cast(stem+"_hi",high,"fp32")
            prod = b.binary("AxMul",stem+"_hi16",hi,scalar(stem+"_16",16),shape)
            low = b.binary("AxSub",stem+"_low",value,prod,shape)
            lo = b.binary("AxSub",stem+"_low_centered",low,scalar(stem+"_8",8),shape)
            shape = (shape[0],shape[1]*2,shape[2])
            both = b.emit("AxConcat",stem+"_parts",{"xs.0":hi,"xs.1":lo},shape,"fp32",{"dim":1})
            q = b.emit("AxQuantizeLinear",stem+"_s4",{"x":both},shape,"s4",
                       {"output_dtype":"s4","const_inputs":{"r_scale":np.float32(1),"r_zeropoint":ml_dtypes.int4(0)}})
            dtype = "s4"
        q = b.reshape(stem+"_nhwc",q,(*shape[:2],1,shape[-1]))
        prepared[src] = q, scale, dtype, shape[1]
        return prepared[src]

    for op in graph.ops:
        const = op.attrs.get("const_inputs",{})
        if op.type!="AxFullyConnected" or const["w"].dtype!=ml_dtypes.int4:
            b.ops.append(op)
            continue
        src, dst = op.inputs_spec["x"], op.outputs_spec["r"]
        shape=b.tensors[dst].shape
        if len(shape)!=3 or len(b.tensors[src].shape)!=3:
            raise ValueError(f"Unsupported batched shape at {op.name}")
        rows,width=const["w"].shape
        name=op.name+"_batch_conv"
        common={"stride":(1,1),"padding":(0,0,0,0),"dilation":(1,1),"group":1,"layout":"NHWC"}
        if mode=="conv":
            q=b.reshape(name+"_input",src,(*shape[:2],1,width))
            params={**const,"w":const["w"].reshape(rows,width,1,1)}
            y=b.emit("AxConv",name,{"x":q},(*shape[:2],1,rows),"bf16",
                     {**common,"output_dtype":"bf16","const_inputs":params})
            b.reshape(name+"_output",y,shape,output=dst)
            continue
        if np.any(const["b"]):
            raise ValueError(f"Unexpected bias at {op.name}")
        q,xscale,_,tokens=encode(src)
        params={"w":const["w"].reshape(rows,width,1,1),"b":np.zeros(rows,np.int32),
                "x_scale":np.float32(1),"w_scale":np.ones(rows,np.float32),"r_scale":np.float32(1),
                "x_zeropoint":np.int32(0),"r_zeropoint":np.int32(0)}
        y=b.emit("AxQuantizedConv",name,{"x":q},(shape[0],tokens,1,rows),"s32",
                 {**common,"output_dtype":"s32","const_inputs":params})
        y=b.reshape(name+"_matrix",y,(shape[0],tokens,rows))
        sum_w=const["w"].astype(np.int32).sum(-1).astype(np.float32).reshape(1,1,rows)
        if mode=="nibbles":
            hi=b.cast(name+"_hi",b.group_slice(name+"_hi_slice",y,0,shape[1]),"fp32")
            lo=b.cast(name+"_lo",b.group_slice(name+"_lo_slice",y,shape[1],tokens),"fp32")
            hi=b.binary("AxMul",name+"_place",hi,scalar(name+"_16",16),shape)
            y=b.binary("AxAdd",name+"_accumulate",hi,lo,shape)
            term=b.constant(name+"_correction",8*sum_w)
        else:
            y=b.cast(name+"_float",y,"fp32")
            term=b.constant(name+"_correction",-128*sum_w)
        y=b.binary("AxAdd",name+"_corrected",y,term,shape)
        wscale=b.constant(name+"_weight_scale",np.ascontiguousarray(const["w_scale"].reshape(1,1,rows)))
        total=b.binary("AxMul",name+"_scale",xscale,wscale,shape)
        b.emit("AxMul",name+"_output",{"x":y,"y":total},shape,"bf16",{"output_dtype":"bf16"},output=dst)
    return b.finish(graph)


def split_block_linears(graph, maximum_width):
    """Keep four active rows and accumulate native INT4 partial dot products in FP32."""
    b=ConvProjection(graph)
    slices={}
    for op in graph.ops:
        const=op.attrs.get("const_inputs",{})
        if (op.type!="AxFullyConnected" or const["w"].dtype!=ml_dtypes.int4 or
            const["w"].shape[-1]<=maximum_width):
            b.ops.append(op)
            continue
        src,dst=(op.inputs_spec["x"],op.outputs_spec["r"])
        shape=b.tensors[dst].shape
        width=b.tensors[src].shape[-1]
        partial=None
        for start in range(0,width,maximum_width):
            stop=min(start+maximum_width,width)
            key=src,start,stop
            if key not in slices:
                cut=b.emit("AxSlice",f"{src}_width_{start}",{"x":src},(*shape[:-1],stop-start),"bf16",
                           {"dims":[2],"starts":[start],"ends":[stop],"steps":[1]})
                slices[key]=cut
            params={**const,"w":np.ascontiguousarray(const["w"][:,start:stop])}
            if start:
                params["b"]=np.zeros_like(const["b"])
            y=b.emit("AxFullyConnected",f"{op.name}_partial_{start}",{"x":slices[key]},shape,"fp32",
                     {**op.attrs,"const_inputs":params,"output_dtype":"fp32"})
            partial=y if partial is None else b.binary("AxAdd",f"{op.name}_sum_{start}",partial,y,shape)
        b.cast(op.name+"_complete",partial,b.tensors[dst].dtype,output=dst)
    return b.finish(graph)


def pad_block_linears(graph, minimum):
    """Keep native W4A16 and feed the kernel its minimum supported row count."""
    from dataclasses import replace

    b=ConvProjection(graph)
    prepared={}
    for op in graph.ops:
        if op.type!="AxFullyConnected" or op.attrs["const_inputs"]["w"].dtype!=ml_dtypes.int4:
            b.ops.append(op)
            continue
        src,dst=op.inputs_spec["x"],op.outputs_spec["r"]
        n,t,k=b.tensors[src].shape
        if t>=minimum:
            b.ops.append(op)
            continue
        if n!=1 or str(b.tensors[src].dtype)!="BF16":
            raise ValueError(f"Unexpected short projection shape for {op.name}")
        if src not in prepared:
            mask=b.constant(src+"_padding",np.zeros((1,minimum-t,k),dtype=ml_dtypes.bfloat16))
            padded=b.emit("AxConcat",src+"_padded",{"xs.0":src,"xs.1":mask},(1,minimum,k),"bf16",{"dim":1})
            prepared[src]=padded
        new=dst+"_padded"
        y_shape=b.tensors[dst].shape
        b.tensors[new]=type(b.tensors[dst])(new,(1,minimum,y_shape[-1]),"bf16")
        b.ops.append(replace(op,inputs_spec={"x":prepared[src]}, outputs_spec={"r":new}))
        b.emit("AxSlice",op.name+"_keep_tokens",{"x":new},y_shape,"bf16",
               {"dims":[1],"starts":[0],"ends":[t],"steps":[1]},output=dst)
    return b.finish(graph)
