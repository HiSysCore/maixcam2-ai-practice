"""Replay generated axmodels, verify outputs and save CONV launch descriptors."""
import argparse
import contextlib
import csv
import gzip
import json
import re
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import onnx
from axnn.backend.ax620e.dot_neu_utils import parse_dot_neu
from axnn.backend.ax620e.simulator import SimulateOption, simulate_assembled_dispatcher

from prepare import write_csv


DEBUG_VIEW = "build/compiler/debug/subgraph_npu_0/b1"


def replay(case, input_dir="input"):
    model = onnx.load(case / "build/compiled.axmodel")
    tensors = {t.name: t.raw_data for t in model.graph.initializer}
    neu, = [v for k,v in tensors.items() if k.endswith("_neu")]
    graph = parse_dot_neu(neu)
    inputs = {}
    for name, spec in graph.io_specs.items():
        if spec.type.name != "INPUT" or name.startswith("~"):
            continue
        if name == "params":
            buf = tensors["npu_params"]
        elif name.endswith("_offset"):
            buf = bytes(spec.size)
        else:
            buf = (case / input_dir / (name+".bin")).read_bytes()
        assert len(buf) == spec.size, (case, name, len(buf), spec.size)
        inputs[name] = buf
    with tempfile.TemporaryFile(mode="w+") as stream:
        with contextlib.redirect_stdout(stream):
            result = simulate_assembled_dispatcher(graph, inputs, SimulateOption(debug_cfg=True))
        stream.seek(0)
        log = stream.read()
    return np.asarray(result.outputs["y"]), log


def conv_records(case, log):
    records = []
    for index, lane, queue, cfg in re.findall(r"PUSH CFG \[(\d+) *\] to (conv[01])\.(\d+)->\n(.*?)(?=-> PUSH CFG|\Z)", log, re.S):
        regs = dict((k,int(v)) for k,v in re.findall(r"cfg\.conv\.conv_core\.([\w.]+) = (\d+)", cfg))

        def get(group,name):
            return regs.get(f"{group}_cfg.{name}",0)

        calc = get("start","compute_start")
        load = get("start","load_start")
        if not (calc or load):
            continue
        layer = lambda name: get("layer",name)
        size = lambda name: layer(name+"_m1")+1
        enable = lambda name: get("func_enable",name+"_cycle_en")
        weight_load = get("load","load_weight_en")
        records.append(dict(case=case.name, lane=lane, queue=int(queue), index=int(index), compute=calc,
                            load=load, weight_enable=weight_load, bias_enable=get("load","load_bk_en"),
                            load_rdma2=(get("load","rdma2_cycle_m1")+1)*get("load","rdma2_cycle_en"),
                            load_icb=get("load","ifm_icb_m1_ld")+1, load_ocb=get("load","ofm_ocb_m1_ld")+1,
                            icb=size("ifm_icb"), ocb=size("ofm_ocb"), h=size("ofm_height"), w=size("ofm_width"),
                            kh=size("kernel_height"), kw=size("kernel_width"),
                            act_mode=layer("ifm_bit_width_mode"), weight_mode=layer("weight_bit_width_mode"),
                            act_signed=layer("ifm_is_signed"), weight_signed=layer("weight_is_signed"),
                            ofm_signed=layer("ofm_is_signed"),
                            post_add_mode=layer("post_add_mode"), ofm_mode=layer("ofm_bit_width_mode"),
                            mac_16p4oc_mode=layer("mac_16p4oc_mode"), ocb_mode=layer("ocb_mode"),
                            conv_mode=layer("conv_mode"), small_pixel_mode=layer("small_pixel_mode"),
                            small_ic_mode=layer("small_ic_mode"), small_oc_mode=layer("small_oc_mode"),
                            small_ic_opt=layer("small_ic_opt"), sparsity_en=layer("sparsity_en"),
                            rdma0=size("rdma0_cycle")*enable("rdma0"), rdma1=size("rdma1_cycle")*enable("rdma1"),
                            wdma=size("wdma_cycle")*enable("wdma"),
                            other_fields=json.dumps({k:v for k,v in regs.items() if any(
                                word in k for word in ("ksize","kernel","psu","partial","accum","add","rdma1","flush"))}, sort_keys=True)))
    return records


def audit(case):
    y, log = replay(case)
    assert y.tobytes() == (case/"reference.bin").read_bytes(), case
    with gzip.open(case/"dispatch.log.gz", "wt") as f:
        f.write(log)
    records = conv_records(case, log)
    trace = json.loads((case/DEBUG_VIEW/"trace.json").read_text())["traceEvents"]
    trace = [e for e in trace if e.get("ph")=="X" and e.get("pid")=="npu-unchunked"]
    conv = [e for e in trace if e["tid"] in ("conv0","conv1") and e["args"].get("outputs")]
    assert len(conv) == sum(r["compute"] for r in records) > 0, case
    assert all(r["act_mode"] == r["weight_mode"] == 2 for r in records if r["compute"]), case
    write_csv(case/"launches.csv", records)
    print(f"{case.name}: {len(conv)} CONV jobs, simulated output matches", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    with (args.root/"manifest.csv").open() as f:
        cases = [args.root/r["case"] for r in csv.DictReader(f)]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(audit,cases))
