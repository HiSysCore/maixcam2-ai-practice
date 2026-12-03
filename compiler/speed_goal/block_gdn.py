"""Share GDN projection weights across verifier positions and keep the recurrence causal."""

from dataclasses import replace
from typing import Sequence

from axnn.opset.tensor import Tensor
from axnn.yasched.onepass_op import SliceableOp


_RECURRENCE = {
    "load_recurrent_state_0", "rec_decay_0_0", "kv_mul_0_0", "kv_sum_0_0",
    "delta_sub_0_0", "delta_0_0", "delta_exp_0_0", "rec_update_mul_0_0",
    "rec_update_0_0", "q_exp_0_0", "out_mul_0_0", "out_sum_0_0",
    "recurrent_state_flat_0", "store_recurrent_state_0",
}
_SNAPSHOTS = {
    "load_recurrent_state_0", "rec_decay_0_0", "rec_update_mul_0_0",
    "rec_update_0_0", "recurrent_state_flat_0", "store_recurrent_state_0",
}


def block_recurrence(graph,ops,tensors,mappings,lazy_commit=False,bf16_dots=False,project_pending=False,
                     append_only=False,pending_slots=None):
    """Project the base state once for all causal query and key rows."""
    from int4_conv import ConvProjection

    b = ConvProjection(replace(graph, tensors=tensors))
    steps = len(mappings)
    slots=pending_slots if pending_slots is not None else steps
    k = [m["linear_attn.k_t_rs_0_0_t_r"] for m in mappings]
    q = [m["linear_attn.q_t_rs_0_0_t_r"] for m in mappings]
    decay = [m["linear_attn.g_exp_rs_0_0_t_r"] for m in mappings]
    n, heads, width = b.tensors[k[0]].shape
    values = graph.tensors["linear_attn.v_t_rs_0_0_t_r"].shape[-1]
    row = (n, heads, 1, values)
    scalar = (n, heads, 1, 1)
    matrix = (n, heads, width, values)
    state = b.reshape("gdn_base_state", "V_cache", matrix)
    base_state = state
    flat=None

    def cat(name, parts, shape):
        return b.emit("AxConcat", name, {f"xs.{i}": v for i, v in enumerate(parts)},
                      shape, "fp32", {"dim": 2})

    def cut(name, src, shape, axes, starts):
        ends = [start + 1 for start in starts]
        return b.emit("AxSlice", name, {"x": src}, shape, "fp32",
                      {"dims": axes, "starts": starts, "ends": ends, "steps": [1] * len(axes)})

    def multiply(name, x, y, shape):
        return b.binary("AxMul", name, x, y, shape)

    def matmul(name, x, y, shape, transpose=False):
        if bf16_dots:
            x=b.cast(name+"_x_bf16",x,"bf16")
            y=b.cast(name+"_y_bf16",y,"bf16")
        return b.emit("AxMatMul", name, {"x": x, "y": y}, shape, "fp32",
                      {"transposed": transpose, "output_dtype": "fp32"})

    if lazy_commit:
        parts = heads*slots*width
        delta_parts = heads*slots*values
        old_keys = b.emit("AxSlice", "gdn_previous_keys", {"x": "V_update"},
                          (n,1,parts), "fp32", {"dims": [2], "starts": [0], "ends": [parts], "steps": [1]})
        old_delta = b.emit("AxSlice", "gdn_previous_delta", {"x": "V_update"},
                           (n,1,delta_parts), "fp32",
                           {"dims": [2], "starts": [parts], "ends": [parts+delta_parts], "steps": [1]})
        old_keys = b.reshape("gdn_previous_key_rows", old_keys, (n,heads,slots,width))
        old_delta = b.reshape("gdn_previous_delta_rows", old_delta, (n,heads,slots,values))
        coeff = b.emit("AxSlice", "gdn_previous_update_coeff", {"x": "V_coefficients"},
                       (n,heads,1,slots), "fp32", {"dims": [3], "starts": [1], "ends": [slots+1], "steps": [1]})
        coeff = b.reshape("gdn_previous_decay_rows", coeff, (n,heads,slots,1))
        coeff_base = cut("gdn_previous_base_coeff", "V_coefficients", scalar, [3], [0])
        scaled = multiply("gdn_previous_weighted_delta", old_delta, coeff, (n,heads,slots,values))
        if not append_only:
            key_columns = b.emit("AxTranspose", "gdn_previous_key_columns", {"x": old_keys},
                                 (n,heads,width,slots), "fp32", {"perm": [0,1,3,2]})
            outer = matmul("gdn_committed_updates", key_columns, scaled, matrix)
            initial = multiply("gdn_committed_base", state, coeff_base, matrix)
            state = b.binary("AxAdd", "gdn_committed_state", initial, outer, matrix)
            flat_shape = graph.tensors["V_cache"].shape
            flat = b.reshape("gdn_committed_flat", state, flat_shape)

    k_rows = [b.reshape(f"gdn_key_{i}", tensor, (n, heads, 1, width)) for i, tensor in enumerate(k)]
    q_rows = [b.reshape(f"gdn_query_{i}", tensor, (n, heads, 1, width)) for i, tensor in enumerate(q)]
    keys = cat("gdn_key_rows", k_rows, (n, heads, steps, width))
    queries = cat("gdn_queries_and_keys", [keys, *q_rows], (n, heads, 2*steps, width))
    projection_shape=(n,heads,2*steps,values)
    if project_pending:
        # The commit can write its dense state while the queries use the prior state and small factors.
        original=matmul("gdn_base_projections",queries,base_state,projection_shape)
        original=multiply("gdn_base_projection_decay",original,coeff_base,projection_shape)
        overlap=matmul("gdn_pending_query_overlap",queries,old_keys,(n,heads,2*steps,slots),True)
        pending=matmul("gdn_pending_projection",overlap,scaled,projection_shape)
        base=b.binary("AxAdd","gdn_base_with_pending",original,pending,projection_shape)
    else:
        base = matmul("gdn_base_projections",queries,state,projection_shape)
    pair = matmul("gdn_position_projections", queries, keys, (n, heads, 2*steps, steps), True)

    updates = []
    decays = []
    prefix = decay[0]
    for i, m in enumerate(mappings):
        if i:
            prefix = multiply(f"gdn_prefix_{i}", prefix, decay[i], scalar)
            decays = [multiply(f"gdn_decay_{j}_to_{i}", prev, decay[i], scalar)
                      for j, prev in enumerate(decays)]
            decays.append(decay[i])

        def project(index, outgoing):
            kind = "query" if outgoing else "key"
            start = index + steps if outgoing else index
            name = f"gdn_{kind}_{index}"
            base_row = cut(name+"_base", base, row, [2], [start])
            result = multiply(name+"_decayed_base", base_row, prefix, row)
            count = len(updates) if outgoing else i
            for j in range(count):
                weight = cut(f"{name}_inner_{j}", pair, scalar, [2, 3], [start, j])
                if j < i:
                    weight = multiply(f"{name}_inner_decayed_{j}", weight, decays[j], scalar)
                value = multiply(f"{name}_update_{j}", weight, updates[j], row)
                result = b.binary("AxAdd", f"{name}_with_{j}", result, value, row)
            return result

        prediction = project(i, False)
        val = b.cast(f"gdn_value_fp32_{i}", m["linear_attn.v_t_rs_0_0_t_r"], "fp32")
        val = b.reshape(f"gdn_value_row_{i}", val, row)
        beta = b.cast(f"gdn_beta_fp32_{i}", m["linear_attn.beta_exp_0_0_t_r"], "fp32")
        beta = b.reshape(f"gdn_beta_{i}", beta, scalar)
        error = b.binary("AxSub", f"gdn_update_error_{i}", val, prediction, row)
        update = multiply(f"gdn_update_{i}", beta, error, row)
        updates.append(update)
        m["linear_attn.delta_exp_0_0_t_r"] = update
        out = project(i, True)
        m["linear_attn.out_sum_0_0_t_r"] = b.reshape(f"gdn_output_{i}", out, (n, heads, values))

    if lazy_commit:
        delta_rows = cat("gdn_delta_rows", updates, (n, heads, steps, values))
        flat_keys = b.reshape("gdn_keys_flat", keys, (n,1,heads*steps*width))
        flat_updates = b.reshape("gdn_updates_flat", delta_rows, (n,1,heads*steps*values))
        flat_decay = [b.reshape(f"gdn_decay_flat_{i}", c, (n,1,heads)) for i,c in enumerate(decay)]
        c_shape=(n,1,steps*heads*(width+values+1))
        packet = cat("gdn_updates_packed", [flat_keys, flat_updates, *flat_decay], c_shape)

    tensors.update(b.tensors)
    ops.extend(b.ops)
    return (flat, packet) if lazy_commit else None


def fuse_state_dots(graph):
    """Compute kᵀS and qᵀS directly instead of materializing broadcast products."""
    from int4_conv import ConvProjection

    b=ConvProjection(graph)
    products={"linear_attn.kv_sum_0_0":"linear_attn.kv_mul_0_0",
              "linear_attn.out_sum_0_0":"linear_attn.out_mul_0_0"}
    by_name={op.name:op for op in graph.ops}
    for op in graph.ops:
        if op.name in products.values():
            continue
        if op.name not in products:
            b.ops.append(op)
            continue
        multiply=by_name[products[op.name]]
        state,vector=(multiply.inputs_spec[key] for key in ("x","y"))
        n,heads,k,v=b.tensors[state].shape
        if b.tensors[vector].shape!=(n,heads,k,1) or op.inputs_spec["x"]!=multiply.outputs_spec["r"]:
            raise ValueError("Unexpected GDN dot product layout")
        row=b.reshape(op.name+"_vector",vector,(n,heads,1,k))
        dot=b.emit("AxMatMul",op.name+"_fused",{"x":row,"y":state},(n,heads,1,v),"fp32",
                   {"transposed":False,"output_dtype":"fp32"})
        b.reshape(op.name+"_output",dot,(n,heads,v),output=op.outputs_spec["r"])
    return b.finish(graph)


def block_gdn(graph,steps,parallel_recurrence=False,lazy_commit=False,bf16_dots=False,project_pending=False,
              append_only=False,pending_slots=None):
    if steps not in (2, 4):
        raise ValueError("The short GDN verifier has either two or four positions")
    states = ("K_cache", "V_cache")
    prefixes = [op for op in graph.ops if op.name.startswith("linear_attn.in_proj_") and op.type == "AxFullyConnected"]
    out, = (op for op in graph.ops if op.name == "linear_attn.out_proj_0")
    if len(prefixes) != 4 or len({op.inputs_spec["x"] for op in prefixes}) != 1:
        raise ValueError("Unexpected GDN input projections")
    prologue_name = prefixes[0].inputs_spec["x"]
    producers = {name: op for op in graph.ops for name in op.outputs_spec.values()}

    prelude_ids = set()
    to_visit = [prologue_name]
    while to_visit:
        name = to_visit.pop()
        if name in states:
            raise ValueError("GDN input projection unexpectedly depends on a cache")
        op = producers.get(name)
        if op is not None and op.name not in prelude_ids:
            prelude_ids.add(op.name)
            to_visit.extend(op.inputs_spec.values())
    prelude = [op for op in graph.ops if op.name in prelude_ids]
    tail = [op for op in graph.ops if op.name.startswith("mlp.")]
    after_output = set(out.outputs_spec.values())
    epilogue = []
    for op in graph.ops:
        if set(op.inputs_spec.values()) & after_output:
            after_output.update(op.outputs_spec.values())
            if not op.name.startswith("mlp."):
                epilogue.append(op)
    skipped = prelude_ids | {op.name for op in [*prefixes, out, *epilogue, *tail]}
    transition = [op for op in graph.ops if op.name not in skipped]
    if len(transition) + len(skipped) != len(graph.ops):
        raise ValueError("Overlapping GDN partitions")
    if parallel_recurrence:
        cut = next(i for i,op in enumerate(transition) if op.name=="linear_attn.out_sum_0_0")
        independent, dependent = transition[:cut], transition[cut:]
        snapshots = [op for op in transition if op.name.removeprefix("linear_attn.") in _SNAPSHOTS]
        transition = [op for op in independent if op.name.removeprefix("linear_attn.") not in _RECURRENCE]
        dependent = [op for op in dependent if op.name.removeprefix("linear_attn.") not in _RECURRENCE]

    tensors = {key: graph.tensors[key] for key in graph.constants}
    ports = set(graph.inputs)
    for name in graph.inputs:
        spec = graph.tensors[name]
        shape = spec.shape if name in states else (spec.shape[0], steps, *spec.shape[2:])
        tensors[name] = Tensor(name, shape, spec.dtype)
    if lazy_commit:
        if not parallel_recurrence:
            raise ValueError("Deferred GDN state updates require block recurrence")
        _, heads, width, values = graph.tensors["linear_attn.load_recurrent_state_0_t_r"].shape
        slots=pending_slots if pending_slots is not None else steps
        tensors["V_update"] = Tensor("V_update", (1,1,slots*heads*(width+values+1)), "fp32")
        tensors["V_coefficients"] = Tensor("V_coefficients", (1,heads,1,slots+1), "fp32")
        ports.update(("V_update", "V_coefficients"))
    ops = []
    mappings = [{name: name for name in graph.constants} for _ in range(steps)]

    def op_node(kind, name, inp, out, attrs):
        ops.append(SliceableOp(type=kind, name=name, attrs=attrs, inputs_spec=inp, outputs_spec={"r": out}))

    def slice_token(src, dest, shape, dtype, index):
        tensors[dest] = Tensor(dest, shape, dtype)
        attrs = {"dims": [1], "starts": [index], "ends": [index + 1], "steps": [1]}
        op_node("AxSlice", dest, {"x": src}, dest, attrs)

    def gather_steps(name, vals: Sequence[str]):
        spec = tensors[vals[0]]
        if len(spec.shape) != 3 or spec.shape[:2] != (1, 1):
            raise ValueError(f"Unexpected token tensor geometry for {name}")
        tensors[name] = Tensor(name, (1, steps, spec.shape[-1]), spec.dtype)
        op_node("AxConcat", name, {f"xs.{i}": value for i, value in enumerate(vals)}, name, {"dim": 1})
        return name

    def clone(op, pos):
        variables = mappings[pos]
        target = {}
        for port, tensor in op.outputs_spec.items():
            name = variables.get(tensor, f"{tensor}_position_{pos}")
            spec = graph.tensors[tensor]
            tensors[name] = Tensor(name, spec.shape, spec.dtype)
            variables[tensor] = name
            target[port] = name
        values = {key: variables[value] for key, value in op.inputs_spec.items()}
        ops.append(replace(op, name=f"{op.name}_position_{pos}", inputs_spec=values, outputs_spec=target))

    def shared_linear(op, src):
        dst = op.outputs_spec["r"]
        spec = graph.tensors[dst]
        batch = dst + "_shared_batch"
        tensors[batch] = Tensor(batch, (1, steps, spec.shape[-1]), spec.dtype)
        ops.append(replace(op, inputs_spec={"x": src}, outputs_spec={"r": batch}))
        for pos, comp in enumerate(mappings):
            chunk = f"{dst}_position_{pos}"
            slice_token(batch, chunk, spec.shape, spec.dtype, pos)
            comp[dst] = chunk

    for pos, comp in enumerate(mappings):
        for name in graph.inputs:
            if name not in states:
                spec = graph.tensors[name]
                target = f"{name}_position_{pos}"
                slice_token(name, target, spec.shape, spec.dtype, pos)
                comp[name] = target
        for op in prelude:
            clone(op,pos)
    shared_input = gather_steps(prologue_name + "_batch", [mapping[prologue_name] for mapping in mappings])
    for op in prefixes:
        shared_linear(op, shared_input)

    for pos, comp in enumerate(mappings):
        for name in states:
            state_out = f"{name}_out"
            comp[name] = mappings[pos-1][state_out] if pos else name
            if parallel_recurrence and name=="V_cache":
                comp[name] = name
            comp[state_out] = f"{state_out}_internal_{pos}"
        for op in transition:
            clone(op,pos)

    if parallel_recurrence:
        deferred_outputs = block_recurrence(graph,ops,tensors,mappings,lazy_commit,bf16_dots,
                                           project_pending or append_only,append_only,pending_slots)
        for pos in range(steps):
            if not lazy_commit:
                mappings[pos]["V_cache"] = mappings[pos-1]["V_cache_out"] if pos else "V_cache"
                for op in snapshots:
                    clone(op,pos)
            for op in dependent:
                clone(op,pos)

    # One ordered tensor per state family keeps their ABI sizes unambiguous on AXEngine.
    outputs = [f"{name}_out" for name in states]
    if append_only:
        outputs.remove("V_cache_out")
    for name in outputs:
        if not lazy_commit or name=="K_cache_out":
            gather_steps(name,[m[name] for m in mappings])
    if lazy_commit:
        # Emit assignments in the AXModel output-port order.
        for name, src in zip(("V_cache_out", "V_update_out"), deferred_outputs):
            if src is None:
                continue
            spec = tensors[src]
            tensors[name] = Tensor(name, spec.shape, spec.dtype)
            attrs = {"dims": [-1], "starts": [0], "ends": [spec.shape[-1]], "steps": [1], "output_shape": spec.shape}
            op_node("assign", name, {"x": src}, name, attrs)
        outputs.append("V_update_out")

    out_input_name = out.inputs_spec["x"]
    batch_out_input = gather_steps(out_input_name + "_batch", [m[out_input_name] for m in mappings])
    shared_linear(out, batch_out_input)
    for pos in range(steps):
        for op in epilogue:
            clone(op,pos)

    needed = set()
    for op in tail:
        needed.update(op.inputs_spec.values())
        needed.difference_update(op.outputs_spec.values())
    needed -= {n for op in tail for n in op.outputs_spec.values()}
    for name in sorted(needed):
        gather_steps(name, [m[name] for m in mappings])
    for op in tail:
        for name in op.outputs_spec.values():
            spec = graph.tensors[name]
            tensors[name] = Tensor(name, (1, steps, spec.shape[-1]), spec.dtype)
        ops.append(op)
    outputs.append("output")
    return replace(graph, ops=ops, tensors=tensors, inputs=sorted(ports), outputs=sorted(outputs),
                   ddr_tensor=ports | set(outputs) | set(graph.constants), rtv_tensor=set())
