import sys
import numpy as np
from axnn.opset import graph_builder as gb
from axnn.yamain.main import pulsar2

original_op = gb.GraphBuilder.op


def exp_lower(self, name, attrs, inputs_spec, outputs_spec=None, output_name=None, rebuild_trace=False, **kwargs):
    if name != "lut_float" or outputs_spec is None or type(attrs.get("func")).__name__ != "Exp":
        return original_op(self,name,attrs,inputs_spec,outputs_spec,output_name,rebuild_trace,**kwargs)
    x=inputs_spec["x"]
    y=outputs_spec["r"]
    if not str(y.name).startswith("linear_attn."):
        return original_op(self,name,attrs,inputs_spec,outputs_spec,output_name,rebuild_trace,**kwargs)
    print(f"Lowering GDN exp {y.name} {x.shape}",flush=True)
    def constant(v):
        return self.from_numpy(np.array([v],dtype=np.float32))
    def binary(op,a,b,dst=None):
        out={"r":dst} if dst is not None else None
        return original_op(self, op, {"output_dtype":"fp32"}, {"x":a,"y":b}, out)["r"]
    bounded=binary("AxMin",binary("AxMax",x,constant(-16)),constant(0))
    u=binary("AxMul",bounded,constant(1/64))
    total=constant(1/24)
    for scale in (1/6, 1/2, 1., 1.):
        total=binary("AxAdd",binary("AxMul",total,u),constant(scale))
    for i in range(6):
        total=binary("AxMul",total,total,y if i==5 else None)
    return {"r":total}
gb.GraphBuilder.op=exp_lower
if __name__ == "__main__":
    pulsar2()
