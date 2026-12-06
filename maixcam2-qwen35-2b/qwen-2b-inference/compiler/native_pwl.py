import sys
import numpy as np
from axnn.opset import graph_builder as gb
from axnn.yamain.main import pulsar2

original_op = gb.GraphBuilder.op
knots = np.array([0, .0625, .125, .25, .5, .75, 1, 1.5, 2, 3, 4, 6, 9, 16])
heights = np.exp(-knots)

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
    zero=constant(0)
    one=constant(1)
    total=constant(heights[-1])
    for i,(left,right) in enumerate(zip(knots,knots[1:])):
        off=binary("AxAdd",x,constant(right))
        scaled=binary("AxMul",off,constant(1/(right-left)))
        ramp=binary("AxMin",binary("AxMax",scaled,zero),one)
        term=binary("AxMul",ramp,constant(heights[i]-heights[i+1]))
        total=binary("AxAdd",total,term,y if i==len(knots)-2 else None)
    return {"r":total}
gb.GraphBuilder.op=exp_lower
if __name__ == "__main__":
    pulsar2()
