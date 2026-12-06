"""Measure compute and SDMA interval unions on the AX620E compiler timeline."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("trace", type=Path)
changes = defaultdict(Counter)
for event in json.loads(parser.parse_args().trace.read_text())["traceEvents"]:
    if event["pid"] != "npu-unchunked" or event["ph"] != "X":
        continue
    lane = event["tid"]
    if lane.startswith(("conv", "teng")):
        kind = "compute"
    elif lane.startswith("sdma"):
        kind = "dma"
    else:
        raise ValueError(f"Unknown lane: {lane}")
    start = event["ts"]
    end = start + event["dur"]
    changes[start][kind] += 1
    changes[end][kind] -= 1

if not changes:
    raise ValueError("No complete npu-unchunked tasks")
active = Counter()
compute = dma = overlap = 0.0
previous = min(changes)
for time in sorted(changes):
    duration = time - previous
    if active["compute"]:
        compute += duration
    if active["dma"]:
        dma += duration
    if active["compute"] and active["dma"]:
        overlap += duration
    active.update(changes[time])
    previous = time
print(f"span={max(changes)-min(changes):.4f} us, compute={compute:.4f} us, "
      f"sdma={dma:.4f} us, overlap={overlap:.4f} us")
if dma:
    print(f"fraction of SDMA time concurrent with compute: {overlap / dma:.2%}")
