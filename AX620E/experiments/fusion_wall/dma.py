"""Audit the contiguous mid swap in the three tiled Reshape probes."""
import argparse
import csv
import gzip
import re
from collections import defaultdict
from pathlib import Path


def descriptors(log, unit, *, write=False):
    by_base = defaultdict(list)
    prefix = re.escape(f"cfg.sdma.{unit}.")
    for record in log.split("-> PUSH CFG ")[1:]:
        regs = {k: int(v) for k, v in re.findall(prefix + r"([\w.]+) = (\d+)", record)}
        if regs.get("start_cfg.dma_start") != 1 or (write and regs.get("wr_ddr") != 1):
            continue
        if "start_addr_32B" in regs and "bytes_max" in regs:
            by_base[regs["start_addr_32B"]].append((regs.get("offset_addr", 0), regs["bytes_max"] + 1))
    return by_base


def covers(parts, total):
    end = 0
    for offset, size in sorted(parts):
        if offset != end:
            return False
        end += size
    return end == total


def inspect(root, row):
    case, total = row["case"], int(row["mid_bytes"])
    with gzip.open(root / case / "dispatch.log.gz", "rt") as f:
        log = f.read()
    reads = descriptors(log, "rdmaddr")
    writes = descriptors(log, "wdmaddr", write=True)
    base, = [a for a in writes.keys() & reads.keys() if covers(reads[a], total) and covers(writes[a], total)]
    assert total == int(row["swap_bytes"]), case
    assert len(writes[base]) == int(row["swap_store_jobs"]), case
    for direction, parts in (("write", writes[base]), ("read", reads[base])):
        for offset, size in sorted(parts):
            yield dict(case=case, direction=direction, replay_base_bytes=base * 32,
                       offset_bytes=offset, bytes_max=size - 1, payload_bytes=size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with (args.root / "trace_metrics.csv").open() as f:
        cases = [r for r in csv.DictReader(f) if r["h"] == "224" and r["variant"] == "reshape"]
    assert {r["act"] for r in cases} == {"relu", "silu", "add"}
    rows = [d for r in cases for d in inspect(args.root, r)]
    with args.output.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
