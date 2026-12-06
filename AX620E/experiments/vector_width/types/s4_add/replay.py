"""Replay compiled S4 models, count issued TENG add jobs and verify packed outputs."""
import contextlib
import csv
import gzip
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
from axnn.backend.ax620e.dot_neu_utils import parse_dot_neu
from axnn.backend.ax620e.simulator import SimulateOption, simulate_assembled_dispatcher


def audit(case):
    model = onnx.load(case / "build/compiled.axmodel")
    assert all(port.type.tensor_type.elem_type == onnx.TensorProto.INT4
               for port in [*model.graph.input, *model.graph.output])
    neu, = [i.raw_data for i in model.graph.initializer if i.name.endswith("_neu")]
    assembled = parse_dot_neu(neu)
    inputs = {}
    for name, spec in assembled.io_specs.items():
        if spec.type.name != "INPUT" or name.startswith("~"):
            continue
        if name in ("x", "a", "b"):
            inputs[name] = (case / "input" / f"{name}.bin").read_bytes()[:spec.size]
        elif name.endswith("_offset") or name == "params" and spec.size == 0:
            inputs[name] = bytes(spec.size)
        else:
            raise ValueError(f"Unexpected input: {name}")
    with tempfile.TemporaryFile(mode="w+") as trace:
        with contextlib.redirect_stdout(trace):
            result = simulate_assembled_dispatcher(assembled, inputs, SimulateOption(debug_cfg=True))
        trace.seek(0)
        log = trace.read()
    blocks = re.findall(r"-> PUSH CFG \[\d+\s*\] to (\w+\.\d+)->\n(.*?)(?=-> PUSH CFG|\Z)", log, re.S)
    starts = [(lane, cfg) for lane, cfg in blocks if "teng_core.start_cfg.compute_start = 1" in cfg]
    expected = 2 * int(re.search(r"_s(\d+)_", case.name)[1])
    add_count = sum("teng_core.common_cfg.fma_float_en = 1" in cfg
                    and "fma_float_cfg.adder_en = 1" in cfg for _, cfg in starts)
    assert add_count == len(starts) == expected, (case, len(starts), add_count)
    assert all(lane.startswith("teng0.") for lane, _ in starts)
    assert "conv_core.start_cfg.compute_start = 1" not in log
    y = np.asarray(result.outputs["y"]).tobytes()
    assert y == (case / "y.bin").read_bytes()[:len(y)]
    return add_count, log


if __name__ == "__main__":
    root, out = map(Path, sys.argv[1:3])
    out.mkdir(parents=True, exist_ok=True)
    with (out / "microcode.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["series", "case", "teng0_add_starts", "packed_output_matches_board"])
        for series in ("main", "deep"):
            folder = root if series == "main" else root / series
            for path in sorted(folder.glob("r*/y.bin")):
                count, log = audit(path.parent)
                writer.writerow([series, path.parent.name, count, True])
                if path.parent.name in {"r1_s24_n4096", "r1_s512_n10", "r128_s24_n32"}:
                    with gzip.open(out / f"{path.parent.name}.log.gz", "wt") as trace:
                        trace.write(log)
