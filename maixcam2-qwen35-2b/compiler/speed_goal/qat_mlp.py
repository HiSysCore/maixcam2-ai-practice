"""Blockwise W4A4/W4A16 QAT for the AX620E native signed-INT4 MLP path."""

from argparse import ArgumentParser
import json
from pathlib import Path
import random
import sys
import time

from safetensors import safe_open
from safetensors.torch import save_file
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoTokenizer

PROJECTIONS = ("gate_proj", "up_proj", "down_proj")


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def load_cases(experiments, training, validation, heldout):
    from gsm8k_mtp_bench import ARCHIVE, INSTRUCTION, load_questions

    traces = experiments / "results/gsm8k_mtp_draft_w4_g16_500_seed42.jsonl"
    with traces.open() as source:
        config = json.loads(next(source))
        tokens = {row["index"]: row["tokens"] for row in map(json.loads, source) if row["kind"] == "sample"}
    questions = {index: question for index, question, _ in load_questions(ARCHIVE, len(tokens), config["seed"])}
    order = random.Random(4205).sample(sorted(tokens), training + validation + heldout)
    cases = {"train": order[:training], "validation": order[training:training + validation],
             "heldout": order[training + validation:]}
    return cases, {i: (questions[i] + "\n" + INSTRUCTION, tokens[i]) for i in order}


def make_input(tokenizer, question, generated, device):
    prompt = tokenizer.apply_chat_template([{"role": "user", "content": question}], tokenize=True,
                                           add_generation_prompt=True, enable_thinking=False, return_dict=True)["input_ids"]
    continuation = generated[:96]
    ids = torch.tensor([prompt + continuation], device=device)
    return ids, len(prompt)


@torch.inference_mode()
def capture(args, cases, payload, count):
    from qwen35_w4a16 import enable_weight_cache, load_w4a16_text_model

    output = args.output / "activations"
    output.mkdir(exist_ok=True)
    files = [output / f"layer-{i:02}.pt" for i in range(count)]
    if all(path.is_file() for path in files):
        return files
    model = load_w4a16_text_model(args.checkpoint, args.device)
    enable_weight_cache(model)
    decoder = model.get_decoder()
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    snapshots = [{kind: [[], []] for kind in ("train", "validation")} for _ in range(count)]
    indices = None
    split = None

    def save_layer(index):
        def hook(_module, inputs, result):
            x, y = snapshots[index][split]
            x.append(inputs[0][0].index_select(0, indices).detach().cpu())
            y.append(result[0].index_select(0, indices).detach().cpu())
        return hook

    hooks = [layer.mlp.register_forward_hook(save_layer(i)) for i, layer in enumerate(decoder.layers)]
    try:
        for split in ("train", "validation"):
            for i in cases[split]:
                ids, length = make_input(tokenizer, *payload[i], args.device)
                indices = torch.linspace(max(length - 9, 0), ids.shape[-1] - 1, args.tokens_per_prompt,
                                         device=ids.device).long()
                decoder(input_ids=ids, use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    for path, data in zip(files, snapshots):
        temporary = path.with_suffix(".tmp")
        torch.save({split: [torch.cat(x), torch.cat(y)] for split, (x, y) in data.items()}, temporary)
        temporary.replace(path)
    print(f"Captured {args.tokens_per_prompt * len(cases['train'])} training positions in all {count} MLP blocks", flush=True)
    return files


def decode_weight(raw, stem):
    from qwen35_w4a8 import unpack_int4

    packed = raw.get_tensor(stem + ".weight_packed")
    scale = raw.get_tensor(stem + ".weight_scale")
    zero = raw.get_tensor(stem + ".weight_zero")
    code = unpack_int4(packed, packed.shape[-1] * 2).float().reshape(*scale.shape, 16)
    return ((code - zero.float()[..., None]) * scale[..., None]).reshape(packed.shape[0], -1).to(torch.bfloat16)


def integer_codes(x, scale, peak):
    z = x / scale
    return (z + (z.round() - z).detach()).clamp(-peak, peak)


def quant_activation(x, act_group, clip):
    shape = x.shape
    x = x.float().reshape(*shape[:-1], -1, act_group or shape[-1])
    scale = ((x.abs().amax(-1, keepdim=True).detach() / 7) * clip).clamp_min(1e-10)
    return (integer_codes(x, scale, 7) * scale).reshape(shape).to(torch.bfloat16)


class QatMLP(nn.Module):
    def __init__(self, base, rank, act_group):
        super().__init__()
        self.base = [weight.float() for weight in base]
        width, hidden = base[0].shape[-1], base[0].shape[0]
        self.log_input = nn.Parameter(torch.zeros(width, device=base[0].device))
        self.log_product = nn.Parameter(torch.zeros(hidden, device=base[0].device))
        self.log_clip = nn.Parameter(torch.zeros(2, device=base[0].device))
        self.row_log_scale = nn.ParameterList(nn.Parameter(torch.zeros((w.shape[0], 1), device=w.device)) for w in base)
        self.left = nn.ParameterList(nn.Parameter(torch.zeros((w.shape[0], rank), device=w.device)) for w in base)
        self.right = nn.ParameterList(nn.Parameter(torch.randn((rank, w.shape[1]), device=w.device) * .012) for w in base)
        self.act_group = act_group

    def transformed(self):
        d0, d1 = (v.clamp(-1.4, 1.4).exp() for v in (self.log_input, self.log_product))
        base = [w + 2 * (l @ r) for w, l, r in zip(self.base, self.left, self.right)]
        return (base[0] * d0, (base[1] * d0) / d1[:, None], base[2] * d1), d0

    def weights(self):
        weights, divisor = self.transformed()
        codes, scales = [], []
        for w, adjustment in zip(weights, self.row_log_scale):
            scale = ((w.abs().amax(-1, keepdim=True).detach() / 7) * adjustment.clamp(-.8, .4).exp()).clamp_min(1e-10)
            codes.append(integer_codes(w, scale, 7))
            scales.append(scale)
        return codes, scales, divisor

    def predict(self, x, use_a4, weights):
        matrices, divisor = weights
        x = (x.float() / divisor).to(torch.bfloat16)
        clips = self.log_clip.clamp(-.5, .25).exp()
        if use_a4:
            x = quant_activation(x, self.act_group, clips[0])
        product = F.silu(F.linear(x, matrices[0])) * F.linear(x, matrices[1])
        if use_a4:
            product = quant_activation(product, self.act_group, clips[1])
        return F.linear(product, matrices[2]).float()

    def forward(self, x, use_a4):
        codes, scales, divisor = self.weights()
        matrices = [(q * s).to(torch.bfloat16) for q, s in zip(codes, scales)]
        weights = (matrices, divisor)
        value = self.predict(x, False, weights)
        return value, self.predict(x, True, weights) if use_a4 else None


def relative(prediction, expected):
    return float(torch.linalg.vector_norm((prediction - expected).float()) / torch.linalg.vector_norm(expected.float()))


def train_one(index, args, data_file, raw):
    target = args.output / "mlp" / f"layer-{index:02}.safetensors"
    metadata = target.with_suffix(".json")
    if target.is_file() and metadata.is_file():
        return json.loads(metadata.read_text())
    torch.manual_seed(327 + index)
    cache = torch.load(data_file, map_location=args.device, weights_only=True)
    x, y = cache["train"]
    vx, vy = cache["validation"]
    y, vy = y.float(), vy.float()
    base = [decode_weight(raw, f"model.layers.{index}.mlp.{name}").to(args.device) for name in PROJECTIONS]
    student = QatMLP(base, args.rank, args.act_group).to(args.device)
    with torch.no_grad():
        original = [relative(pred, vy) for pred in student(vx, True)]
        sample = x[: min(512, len(x))].float()
        intermediate = (F.silu(F.linear(sample.bfloat16(), base[0])) * F.linear(sample.bfloat16(), base[1])).float()
        # Search a modest equivalent channel rescaling before any gradient updates.
        x_range = sample.square().mean(dim=0).sqrt().clamp_min(1e-6).log()
        y_range = intermediate.square().mean(dim=0).sqrt().clamp_min(1e-6).log()
        best = float("inf")
        for strength in (0., .25, .50, .75, 1.):
            student.log_input.copy_((x_range - x_range.mean()) * strength)
            student.log_product.copy_((y_range - y_range.mean()) * strength)
            trial = student(vx, True)
            errors = [relative(pred, vy) for pred in trial]
            score = errors[0] * .6 + errors[1] * .4
            if score < best:
                best, initial, init_strength = score, errors, strength
                selected = {k: v.detach().clone() for k, v in student.state_dict().items()}
        student.load_state_dict(selected)

    factors = [student.log_input, student.log_product, student.log_clip, *student.row_log_scale]
    lora = [*student.left, *student.right]
    optimizer = torch.optim.AdamW([{"params": factors, "lr": args.scale_lr},
                                   {"params": lora, "lr": args.lora_lr}], weight_decay=0.)
    energy = y.square().mean().clamp_min(1e-10)
    best_errors, best_step = initial, 0
    for step in range(args.steps):
        selected_ids = torch.randint(len(x), (args.batch,), device=x.device)
        available = step >= args.steps // 5
        w4a16, w4a4 = student(x[selected_ids], available)
        mse16 = F.mse_loss(w4a16, y[selected_ids])
        loss = (.6*mse16 + .4*F.mse_loss(w4a4, y[selected_ids])) if available else mse16
        optimizer.zero_grad(set_to_none=True)
        (loss / energy).backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.)
        optimizer.step()
        if (step + 1) % 8 == 0 or (step + 1) == args.steps:
            with torch.no_grad():
                errors = [relative(output, vy) for output in student(vx, True)]
            score = errors[0] * .6 + errors[1] * .4
            if score < best:
                best, best_errors, best_step = score, errors, step + 1
                selected = {k: v.detach().clone() for k, v in student.state_dict().items()}
    student.load_state_dict(selected)
    with torch.no_grad():
        codes, scales, d0 = student.weights()
        tensors = {"norm_divisor": d0.cpu().contiguous(), "activation_clips": student.log_clip.clamp(-.5,.25).exp().cpu()}
        for name, values, scale in zip(PROJECTIONS, codes, scales):
            raw_codes = values.round().to(torch.uint8) & 15
            packed = raw_codes[:, ::2] | (raw_codes[:, 1::2] << 4)
            tensors[f"{name}.packed"] = packed.cpu().contiguous()
            tensors[f"{name}.scale"] = scale[:, 0].cpu().contiguous()
    temporary = target.with_suffix(".tmp")
    save_file(tensors, str(temporary))
    temporary.replace(target)
    report = {"layer": index, "native_unscaled_w4a16_and_w4a4": original, "initial_w4a16_and_w4a4": initial,
              "selected_w4a16_and_w4a4": best_errors, "training_step": best_step, "smooth_init_strength": init_strength}
    atomic_json(metadata, report)
    print(f"layer {index:02}: initial {[round(x,4) for x in initial]} -> QAT {[round(x,4) for x in best_errors]}, step {best_step}", flush=True)
    return report


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("experiments", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=96)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lora-lr", type=float, default=.0003)
    parser.add_argument("--scale-lr", type=float, default=.002)
    parser.add_argument("--act-group", type=int, default=0, help="0 is one dynamic activation scale per token")
    parser.add_argument("--training-questions", type=int, default=40)
    parser.add_argument("--validation-questions", type=int, default=8)
    parser.add_argument("--heldout-questions", type=int, default=16)
    parser.add_argument("--tokens-per-prompt", type=int, default=32)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.device == "cuda" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("CUDA BF16 is required for this training run")
    sys.path.insert(0, str(args.experiments.resolve()))
    start = time.perf_counter()
    config = json.loads((args.checkpoint / "config.json").read_text())
    count = config["num_hidden_layers"]
    cases, payload = load_cases(args.experiments, args.training_questions, args.validation_questions, args.heldout_questions)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "mlp").mkdir(exist_ok=True)
    settings = {"checkpoint": str(args.checkpoint.resolve()), "cases": cases, "steps": args.steps, "rank":args.rank,
                "activation_group_size": args.act_group, "tokens_per_prompt": args.tokens_per_prompt,
                "weight_scheme": "native signed int4 per output channel with learned equivalent scaling", "shape": [count, 3]}
    existing = args.output / "config.json"
    if existing.is_file() and json.loads(existing.read_text()) != settings:
        raise ValueError("Checkpoint settings differ; choose a new output directory")
    atomic_json(existing, settings)
    files = capture(args, cases, payload, count)
    if args.device == "cuda":
        torch.cuda.empty_cache()
    with safe_open(args.checkpoint / "model.safetensors", framework="pt", device="cpu") as source:
        reports = [train_one(i, args, path, source) for i, path in enumerate(files)]
    atomic_json(args.output / "training-report.json", {**settings, "layers": reports,
                "elapsed_seconds": time.perf_counter() - start})
    print(f"Saved {len(reports)} complete per-layer QAT checkpoints in {args.output}", flush=True)


if __name__ == "__main__":
    main()
