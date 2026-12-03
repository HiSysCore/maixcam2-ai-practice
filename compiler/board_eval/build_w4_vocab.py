"""Build INT4 vocabulary shards for candidate selection before BF16 reranking."""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys

import ml_dtypes
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from build_head import make_external_head, make_graph, save
from checkpoint import Checkpoint


def fit_signed_int4(weight):
    rows = weight.astype(np.float32)
    peak_scale = np.maximum(np.max(np.abs(rows), axis=1) / 7, 1e-10)
    best = np.full(len(rows), np.inf, dtype=np.float32)
    codes = np.empty(rows.shape, dtype=ml_dtypes.int4)
    scales = np.empty(len(rows), dtype=np.float32)
    for factor in (1.0, .96, .92, .88, .84, .80, .76, .72):
        guess = np.clip(np.rint(rows / (peak_scale * factor)[:, None]), -7, 7)
        norm = np.maximum(np.sum(guess * guess, axis=1), 1)
        scale = np.maximum(np.sum(guess * rows, axis=1) / norm, 1e-10)
        error = np.sum(np.square(rows - guess * scale[:, None]), axis=1)
        use = error < best
        best[use] = error[use]
        codes[use] = guess[use].astype(ml_dtypes.int4)
        scales[use] = scale[use]
    return codes, scales


def load_fixtures(directory, width):
    if directory is None:
        return None
    snapshots = sorted(directory.glob("*.hidden.bf16"))
    if not snapshots:
        raise ValueError(f"No hidden states in {directory}")
    return np.vstack([np.fromfile(path, dtype=ml_dtypes.bfloat16).reshape(-1, width) for path in snapshots]).astype(np.float32)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("parts", nargs="*", type=int)
    parser.add_argument("--fixtures", type=Path)
    parser.add_argument("--scores-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    weight = Checkpoint(args.source).get("lm_head.weight")
    vocab, hidden = weight.shape
    shard = 31040
    ports = (1, 1, hidden)
    parts = args.parts or list(range(vocab // shard))
    if vocab % shard or any(index < 0 or index >= vocab // shard for index in parts):
        raise ValueError("Unexpected vocabulary or shard indices")
    snapshots = load_fixtures(args.fixtures, hidden)
    if args.scores_only and snapshots is None:
        parser.error("--scores-only requires hidden-state fixtures")
    reports = []
    for index in parts:
        begin = index * shard
        code = np.empty((shard, hidden), dtype=ml_dtypes.int4)
        scale = np.empty(shard, dtype=np.float32)
        if snapshots is not None:
            raw_scores = np.empty((len(snapshots), shard), dtype=np.float32)
            w4_scores = np.empty_like(raw_scores)
        for lo in range(0, shard, 768):
            hi = min(shard, lo + 768)
            rows = weight[begin + lo:begin + hi]
            code[lo:hi], scale[lo:hi] = fit_signed_int4(rows)
            if snapshots is not None:
                raw_scores[:, lo:hi] = snapshots @ rows.astype(np.float32).T
                w4_scores[:, lo:hi] = snapshots @ (code[lo:hi].astype(np.float32) * scale[lo:hi, None]).T
        if not args.scores_only:
            params = {"w": code, "w_scale": scale, "b": np.zeros(shard, dtype=np.float32)}
            graph = make_graph("AxFullyConnected", {"output_dtype": "bf16", "const_inputs": params},
                               ports, (1, 1, shard), 1)
            filename = save(graph, f"vocab_s4_{index:02}", args.output)
            reports.append({"file": filename, "rows": [begin, begin + shard]})
        if snapshots is not None:
            np.savez(args.output / f"scores-{index:02}.npz", exact=raw_scores, int4=w4_scores)
    if args.scores_only:
        return
    if 0 in parts:
        save(make_external_head(ports, 64), "vocab_rerank_t1_64", args.output)
    (args.output / ("parts-" + "_".join(map(str, parts)) + ".json")).write_text(json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    main()
