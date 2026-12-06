"""Archive runnable cases, their measurements, and the precision probes."""
import argparse
import csv
import tarfile
from pathlib import Path


def pack(tar, root, label, bench=False):
    files = ("manifest.csv", "groups.txt", "board_groups.txt", "board_state.txt", "latency.csv", "audit.csv",
             "audit.log", "audit_pass.log")
    for name in files:
        if (root/name).is_file():
            tar.add(root/name, arcname=f"{label}/{name}")
    rows = csv.DictReader((root/"manifest.csv").read_text().splitlines())
    artifacts = ("model.onnx","config.json","input/x.bin","check/x.bin","reference.npy","check_reference.npy",
                 "sim_y.bin","sim_check_y.bin","y.bin","check_y.bin","launches.csv","dispatch.log.gz","build.log",
                 "build/compiled.axmodel","build/build_context.json",
                 "build/compiler/debug/subgraph_npu_0/b1/trace.json","build/compiler/debug/subgraph_npu_0/b1/op_profile.csv")
    for r in rows:
        n = r["case"]
        if bench and not (root/n/"y.bin").is_file():
            continue
        for f in artifacts:
            path = root/n/f
            if path.is_file():
                tar.add(path, arcname=f"{label}/{n}/{f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("sweep",type=Path)
    p.add_argument("probes",type=Path,nargs="*")
    p.add_argument("--unsigned-sweep",type=Path)
    p.add_argument("--common",type=Path)
    args = p.parse_args()
    with tarfile.open(args.out,"w:gz",compresslevel=3) as tar:
        pack(tar,args.sweep,"sweep",bench=True)
        if args.unsigned_sweep:
            pack(tar,args.unsigned_sweep,"unsigned_sweep",bench=True)
        if args.common:
            pack(tar,args.common,"common",bench=True)
        for i,probe in enumerate(args.probes,1):
            pack(tar,probe,f"probe{i}")
