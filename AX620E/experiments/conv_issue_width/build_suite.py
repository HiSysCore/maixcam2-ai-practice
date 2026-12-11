"""Compile isolated, dense W8A8 1x1 probes for the two channel axes."""
import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


LAB = Path(__file__).resolve().parent
PULSAR_PY = LAB.parents[2] / "maixcam2-qwen35-2b/compiler/pulsar-python"
WORKER = LAB.parent / "conv_dual_queue/build_suite.py"
sys.path.insert(0, str(LAB.parent / "conv_mac"))
from prepare import build, write_csv


# Both sides of a putative step, plus transitions at 16/8 encoding
# boundaries that are not predicted to add another 32-channel group.
SWEEPS = {
    "cin": (15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 79, 80, 81, 95, 96, 97),
    "cout": (7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32, 33, 39, 40, 41, 47, 48, 49,
             55, 56, 57, 63, 64, 65, 95, 96, 97),
}
# conv1 is a cross-check, not another sample from conv0.
CHECKS = {"cin": (16, 17, 32, 33, 48, 49, 64, 65),
          "cout": (8, 16, 24, 32, 33, 64, 65)}


def suite():
    for mode, widths, sweeps in (("conv0_only", (32, 128), SWEEPS),
                                  ("conv1_only", (128,), CHECKS)):
        for w in widths:
            for axis, channels in sweeps.items():
                family = f"{mode}_w{w}_{axis}"
                for value in channels:
                    k, n = (value, 32) if axis == "cin" else (64, value)
                    case = f"h8_w{w}_k{k}_n{n}_d1_{mode}"
                    yield dict(case=case, family=family, mode=mode, axis=axis, value=value,
                               h=8, w=w, k=k, n=n)


def compile_case(folder, mode):
    # The vendor Python wrapper exports its own libc. Do not load it into
    # the system shell that starts the next vendor Python process.
    env = {k: v for k, v in os.environ.items() if k not in ("LD_LIBRARY_PATH", "PYTHONHOME", "PYTHONPATH")}
    with (folder / "build.log").open("w") as log:
        result = subprocess.run([PULSAR_PY, WORKER, "--compile-one", folder, "--mode", mode],
                                stdout=log, stderr=subprocess.STDOUT, env=env)
    if result.returncode or not (folder / "build/compiled.axmodel").is_file():
        raise RuntimeError(f"Build failed for {folder}; see {folder / 'build.log'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="New work directory (or an empty directory)")
    parser.add_argument("--jobs", type=int, default=5)
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        parser.error(f"not an empty directory: {root}")
    cases, groups, rows = {}, {}, list(suite())
    for row in rows:
        name = row["case"]
        groups.setdefault(row["family"], []).append(name)
        if name not in cases:
            cases[name] = row["mode"]
            build(root / name, row["h"], row["w"], row["k"], row["n"], 1, 1, 1)
    write_csv(root / "manifest.csv", rows)
    (root / "groups.txt").write_text("".join(f"{name} {' '.join(cases)}\n" for name, cases in groups.items()))
    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(lambda case: compile_case(root / case, cases[case]), cases))
    print(f"Built {len(cases)} models in {root}")


if __name__ == "__main__":
    main()
