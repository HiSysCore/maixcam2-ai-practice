"""Compare completed generation evaluations and preserve an explicitly selected checkpoint."""

from argparse import ArgumentParser
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def file_identity(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def case_identity(rows, fields):
    keys = {row["key"] for row in rows}
    if len(keys) != len(rows):
        raise ValueError("Repeated evaluation case keys")
    return {row["key"]: tuple(row.get(field) for field in fields) for row in rows}


def summarize_evaluation(path, natural_end_ids):
    report = read_json(path)
    if report["text_repeat_cost"] != 0:
        raise ValueError(f"Checkpoint selection requires ordinary greedy generation in {path}")
    entry = report["models"]["mixed"]
    text, vision = entry["text"], entry["vision"]
    panels = Counter(row["panel"] for row in text)
    expected = {"external": 107, "stress": 20, "chinese-held-out": 200, "antidoom": 959}
    choices = [row for row in vision if "matched_choice" in row]
    if panels != expected or len(choices) != 64:
        raise ValueError(f"Incomplete evaluation suite in {path}")
    text_cases = case_identity(text, ("panel", "language", "prompt", "answer"))
    vision_cases = case_identity(vision, ("panel", "image", "prompt", "choice_prompt", "choice_answer"))
    defects = ("unicode_error", "control_marker", "all_symbols", "empty_reply")
    loops = {row["key"] for row in text if row["cycle"] or row["repeated_sentence"]}
    if len(loops) != entry["metrics"]["text"]["detected_loops"]:
        raise ValueError(f"Saved repeat count differs from the generated answers in {path}")
    by_panel = {}
    for name, count in sorted(panels.items()):
        rows = [row for row in text if row["panel"] == name]
        by_panel[name] = {
            "count": count,
            "repeat_cases": sum(row["key"] in loops for row in rows),
            "repeats_at_length_limit": sum(row["key"] in loops and not row["natural_end"] for row in rows),
            "ordinary_eos": sum(row["end_token"] in natural_end_ids for row in rows),
            "length_limits": sum(not row["natural_end"] for row in rows),
        }
    summary = {
        "device": report["device"], "evaluation": str(path),
        "text": {
            "count": len(text), "repeat_cases": len(loops),
            "repeats_at_length_limit": sum(row["key"] in loops and not row["natural_end"] for row in text),
            "ordinary_eos": sum(row["end_token"] in natural_end_ids for row in text),
            "length_limits": sum(not row["natural_end"] for row in text),
            "text_defects": sum(any(row[key] for key in defects) for row in text),
            **{key: sum(bool(row[key]) for row in text) for key in defects},
        },
        "text_panels": by_panel,
        "visual_correct": sum(bool(row["matched_choice"]) for row in choices),
        "visual_questions": len(choices),
        "classroom": {row["key"]: row["text"] for row in vision if row["panel"] == "classroom"},
        "spot_checks": {row["key"]: row["text"] for row in text
                        if row["key"] in {"nihao", "final_fantasy", "addition", "two_hellos"}},
    }
    return summary, (text_cases, vision_cases), loops


def compare(run, model):
    policy = read_json(run / "round-policy.json")
    if ((run / "round-policy.exit").read_text().strip() != "0"
            or policy["phase"] not in {"generation_tests_clean", "training_and_generation_evaluation_complete"}):
        raise ValueError("Wait for the conditional training and evaluation policy to finish")
    rounds = policy["completed_rounds"]
    if rounds not in (2, 3):
        raise ValueError("Unexpected completed training rounds")

    decoder = read_json(model / "tokenizer_config.json")["added_tokens_decoder"]
    normal_ends = {int(index) for index, row in decoder.items()
                   if row["content"] in {"<|im_end|>", "<|endoftext|>"}}
    if len(normal_ends) != 2:
        raise ValueError("The tokenizer does not define the expected two ordinary end tokens")
    original = run / "rounds/02"
    candidates = [(0, "baseline", run.parent / "mixed-resumed/last-attention-scales.safetensors",
                   original / "baseline-evaluation.json")]
    for epoch in range(2, rounds + 1):
        directory = run / "rounds" / f"{epoch:02d}"
        trained = read_json(directory / "training.json")
        if (not trained["finished"] or trained["step"] != epoch * trained["steps_per_epoch"]
                or trained["visual_sha256"] != trained["final_visual_sha256"]):
            raise ValueError(f"Invalid completed round {epoch}")
        candidates.extend([
            (trained["step"], f"round-{epoch}-final", directory / "last-attention-scales.safetensors",
             directory / "final-evaluation.json"),
            (trained["best"]["step"], f"round-{epoch}-validation-best", directory / "best-attention-scales.safetensors",
             directory / "best-evaluation.json"),
        ])
    comparison = {"rounds_completed": rounds, "profiles": {}}
    baseline_cases = baseline_loops = None
    for step, name, weights, report in candidates:
        summary, cases, loops = summarize_evaluation(report, normal_ends)
        if name == "baseline":
            baseline_cases, baseline_loops = cases, loops
        if cases != baseline_cases or summary["device"] != comparison["profiles"].get("baseline", summary)["device"]:
            raise ValueError(f"Evaluation cases or execution device differ for {name}")
        summary.update(step=step, scales=file_identity(weights), baseline_repeats_resolved=len(baseline_loops - loops),
                       newly_repeating_cases=len(loops - baseline_loops))
        comparison["profiles"][name] = summary
    return comparison


def components(model, lab, study):
    weight_map = read_json(model / "model.safetensors.index.json")["weight_map"]
    model_files = {
        "config.json", "configuration.json", "chat_template.jinja", "merges.txt", "tokenizer.json",
        "tokenizer_config.json", "vocab.json", "preprocessor_config.json", "video_preprocessor_config.json",
        "model.safetensors.index.json", *weight_map.values(),
    }
    qat = lab / "speed_goal/qat-run"
    mlp = [qat / "mlp" / f"layer-{i:02d}.safetensors" for i in range(24)]
    if not all(path.is_file() for path in mlp):
        raise FileNotFoundError("One or more required MLP weight shards are missing")
    implementation = [
        study / "qwen35_decode_study.py", study / "qwen35_language_vision_qat.py",
        study / "qwen35_int4_scale_qat.py", lab / "speed_goal/eval_native.py", lab / "speed_goal/qat_mlp.py",
    ]
    return {
        "model": [file_identity(model / name) for name in sorted(model_files)],
        "mlp": [file_identity(path) for path in [qat / "config.json", *mlp]],
        "implementation": [file_identity(path) for path in implementation],
    }


def freeze(run, model, lab, comparison, chosen, reason):
    profile = comparison["profiles"][chosen]
    destination = run / "frozen-best"
    if destination.is_dir():
        manifest = read_json(destination / "manifest.json")
        expected = profile["scales"]["sha256"]
        if (manifest["selected_profile"] != chosen or manifest["scales"]["sha256"] != expected
                or file_identity(destination / "attention-scales.safetensors")["sha256"] != expected):
            raise ValueError(f"A different checkpoint is already frozen in {destination}")
        return destination

    assets = components(model, lab, run.parents[1])
    with TemporaryDirectory(prefix=".freeze-", dir=run) as temporary:
        pending = Path(temporary) / destination.name
        pending.mkdir()
        weights = pending / "attention-scales.safetensors"
        shutil.copyfile(profile["scales"]["path"], weights)
        identity = file_identity(weights)
        if identity["sha256"] != profile["scales"]["sha256"]:
            raise ValueError("The selected checkpoint changed while it was being copied")
        identity["path"] = str(destination / weights.name)
        weights.chmod(0o444)
        write_json(pending / "manifest.json", {
            "selected_profile": chosen, "selection_reason": reason, "step": profile["step"],
            "rounds_completed": comparison["rounds_completed"], "scales": identity,
            "required_components": assets, "metrics": profile, "training_frozen": True,
        })
        pending.replace(destination)
    return destination


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--lab", type=Path, required=True)
    parser.add_argument("--choose")
    parser.add_argument("--reason")
    args = parser.parse_args()
    if bool(args.choose) != bool(args.reason):
        parser.error("Select a checkpoint and record the reason together")
    run, model, lab = args.run.resolve(), args.model.resolve(), args.lab.resolve()
    comparison = compare(run, model)
    write_json(run / "checkpoint-comparison.json", comparison)
    if args.choose:
        if args.choose not in comparison["profiles"]:
            parser.error(f"Unknown evaluated checkpoint {args.choose}")
        print(freeze(run, model, lab, comparison, args.choose, args.reason))
    else:
        for name, profile in comparison["profiles"].items():
            print(name, profile["step"], profile["text"], "vision", profile["visual_correct"], flush=True)


if __name__ == "__main__":
    main()
