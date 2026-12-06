"""Check the exact payload of a single full DDR-swap store in cmodel replay."""
import argparse
import csv
import gzip
import json
import re
from pathlib import Path


def started(log,unit):
    prefix=f"cfg.sdma.{unit}."
    for record in log.split("-> PUSH CFG ")[1:]:
        if prefix+"start_cfg.dma_start = 1" in record:
            yield {a:int(b) for a,b in re.findall(re.escape(prefix)+r"([\w.]+) = (\d+)",record)}


def inspect(case):
    ctx=json.loads((case/"build/build_context.json").read_text())["subgraphs"][0]["npu_graph_info"]
    n=ctx["swap_bytes"]
    assert n>0,case
    log=gzip.open(case/"dispatch.log.gz","rt").read()
    writes=[d for d in started(log,"wdmaddr") if d.get("wr_ddr")==1 and d["bytes_max"]+1==n]
    assert len(writes)==1,(case,writes)
    write,=writes
    return dict(case=case.name,bytes_max=write["bytes_max"],dma_write_bytes=write["bytes_max"]+1,
                dma_destination_base_byte=32*write["start_addr_32B"],swap_allocated_bytes=n,
                total_DDR_read_bytes=ctx["ddr_read_bytes"],total_DDR_write_bytes=ctx["ddr_write_bytes"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("cases",type=Path,nargs="+")
    a=p.parse_args()
    rows=[inspect(c) for c in a.cases]
    a.out.parent.mkdir(exist_ok=True,parents=True)
    with a.out.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
