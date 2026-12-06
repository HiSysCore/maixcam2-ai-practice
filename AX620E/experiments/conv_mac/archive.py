"""Collect just the files needed to check or reproduce a completed run."""
import argparse
import csv
import tarfile
from pathlib import Path


def archive(tar, root, label):
    files = [Path(f) for f in ("manifest.csv","groups.txt","latency.csv","board_state.txt","audit.log")]
    names = [r["case"] for r in csv.DictReader((root/"manifest.csv").read_text().splitlines())]
    artifacts = ("model.onnx", "config.json", "input/x.bin", "reference.bin", "y.bin", "launches.csv",
                 "dispatch.log.gz", "build/compiled.axmodel", "build/build_context.json", "build.log",
                 "build/compiler/debug/subgraph_npu_0/b1/trace.json",
                 "build/compiler/debug/subgraph_npu_0/b1/op_profile.csv")
    files += [Path(n)/f for n in names for f in artifacts]
    for p in files:
        tar.add(root/p, arcname=str(Path(label)/p), recursive=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("main", type=Path)
    parser.add_argument("split", type=Path)
    parser.add_argument("spatial", type=Path)
    args = parser.parse_args()
    with tarfile.open(args.out,"w:gz",compresslevel=6) as tar:
        archive(tar,args.main,"main")
        archive(tar,args.split,"split")
        archive(tar,args.spatial,"spatial")
