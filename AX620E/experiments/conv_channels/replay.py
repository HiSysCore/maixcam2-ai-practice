"""Decode CONV compute launches in an existing AX620E dispatcher axmodel."""
import argparse
import contextlib
import csv
import gzip
import re
import tempfile
from pathlib import Path

import numpy as np
import onnx
from axnn.backend.ax620e.dot_neu_utils import parse_dot_neu
from axnn.backend.ax620e.simulator import SimulateOption, simulate_assembled_dispatcher


def audit(case, tile_shape=False):
    m = onnx.load(case / "build/compiled.axmodel")
    tensors = {t.name: t.raw_data for t in m.graph.initializer}
    neu, = [v for k, v in tensors.items() if k.endswith("_neu")]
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
            buf = (case / "input" / (name + ".bin")).read_bytes()
        assert len(buf) == spec.size
        inputs[name] = buf
    with tempfile.TemporaryFile(mode="w+") as stream:
        with contextlib.redirect_stdout(stream):
            result = simulate_assembled_dispatcher(graph, inputs, SimulateOption(debug_cfg=True))
        stream.seek(0)
        log = stream.read()
    assert np.asarray(result.outputs["y"]).tobytes() == (case / "reference.bin").read_bytes(), case
    if case.name in ("i08_o15", "i16_o16", "i17_o33", "i32_o32", "i65_o65"):
        with gzip.open(case / "dispatch.log.gz", "wt") as f:
            f.write(log)
    records = []
    for lane, cfg in re.findall(r"to (conv[01])\.\d+->\n(.*?)(?=-> PUSH CFG|\Z)", log, re.S):
        if "cfg.conv.conv_core.start_cfg.compute_start = 1" not in cfg:
            continue
        fields = dict(re.findall(r"cfg\.conv\.conv_core\.layer_cfg\.(\w+) = (\d+)", cfg))
        def reg(name):
            return int(fields.get(name, 0))
        records.append(dict(case=case.name, lane=lane, icb=1+reg("ifm_icb_m1"), ocb=1+reg("ofm_ocb_m1"),
                            pixels=(1+reg("ofm_height_m1")) * (1+reg("ofm_width_m1")),
                            ifm_ic_mask=reg("ifm_ic_mask"), ofm_oc_mask=reg("ofm_oc_mask"),
                            act_bits_mode=reg("ifm_bit_width_mode"), weight_bits_mode=reg("weight_bit_width_mode"),
                            rdma_cycles=1+reg("rdma0_cycle_m1"), wdma_cycles=1+reg("wdma_cycle_m1")))
        if tile_shape:
            records[-1].update(tile_h=1+reg("ofm_height_m1"), tile_w=1+reg("ofm_width_m1"))
    assert records, case
    with (case/"launches.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+", type=Path)
    parser.add_argument("--tile-shape", action="store_true", help="Include output tile height and width")
    args = parser.parse_args()
    for case in args.cases:
        audit(case, args.tile_shape)
