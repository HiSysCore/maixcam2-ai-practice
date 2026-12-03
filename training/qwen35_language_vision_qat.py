"""Calibrate INT4 text projections with multilingual and visual supervision."""

from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import random
import sys
import time

from PIL import Image
from safetensors.torch import load_file, save_file
import torch
from torch.nn import functional as F

from qwen35_decode_study import load_model, prompt_ids, template_and_tokenizer, write_report
from qwen35_int4_scale_qat import balanced_examples, quantize_attention, weighted_cross_entropy


class LanguageLayers:
    def __init__(self, model):
        self.layers = model.model.language_model

    def get_decoder(self):
        return self.layers


def put_w4_in_text_tower(model, source, lab, trainable_layers=0, scale_file=None):
    sys.path[:0] = [str(Path(__file__).resolve().parent / "helpers"), str(lab / "speed_goal")]
    from eval_native import apply_mlp

    model.requires_grad_(False)
    view = LanguageLayers(model)
    device = next(model.parameters()).device
    apply_mlp(view, lab / "speed_goal" / "qat-run", str(device))
    scales = load_file(str(scale_file)) if scale_file else None
    return quantize_attention(view, trainable_layers, scales)


def visual_encoding(processor, image_path, question, size=384):
    with Image.open(image_path) as decoded:
        image = decoded.convert("RGB")
    image.thumbnail((size, size))
    context = [{"role": "user", "content": [{"type": "image", "image": image},
                                           {"type": "text", "text": question}]}]
    return dict(processor.apply_chat_template(context, tokenize=True, add_generation_prompt=True,
                     enable_thinking=False, return_dict=True, return_tensors="pt"))


def extend_prefix(inputs, tail):
    suffix = torch.tensor([tail], dtype=torch.long)
    prompt_len = inputs["input_ids"].shape[-1]
    complete = {**inputs, "input_ids": torch.cat((inputs["input_ids"], suffix), dim=1)}
    for name, fill in (("attention_mask", 1), ("mm_token_type_ids", 0), ("token_type_ids", 0)):
        if name in inputs and inputs[name].shape[-1] == prompt_len:
            complete[name] = F.pad(inputs[name], (0, len(tail)), value=fill)
    return complete


def encode_record(row, root, template, tokenizer, processor):
    if "image" in row:
        prefix = visual_encoding(processor, root / row["image"], row["prompt"])
    else:
        ids = prompt_ids(template, tokenizer, row["prompt"])
        prefix = {"input_ids": torch.tensor([ids])}
    target = tokenizer.encode(row["answer"], add_special_tokens=False).ids
    target.append(tokenizer.token_to_id("<|im_end|>"))
    data = extend_prefix(prefix, target[:-1])
    return data, torch.tensor(target, dtype=torch.long)


def read_jsonl(path):
    with path.open(encoding="utf-8", newline="\n") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def logits_for(model, example, device):
    data, labels = example
    moved = {k: v.to(device) for k, v in data.items()}
    result = model(**moved, use_cache=False, logits_to_keep=labels.numel()).logits[0].float()
    return result, labels.to(device)


@torch.inference_mode()
def make_targets(model, records, examples, rng):
    text_indices = [i for i, row in enumerate(records) if "image" not in row and row["source"] != "curated"]
    indices = {i for i, row in enumerate(records) if "image" in row or row["source"] == "curated"}
    indices.update(rng.sample(text_indices, min(len(text_indices), 340)))
    targets = {}
    for i in sorted(indices):
        logits, _ = logits_for(model, examples[i], "cuda")
        top = logits.topk(48, dim=-1)
        targets[i] = (top.indices.cpu(), (top.values / 2.).softmax(-1).cpu())
    return targets


def hash_vision(model):
    digest = hashlib.sha256()
    for name, tensor in sorted(model.model.visual.state_dict().items()):
        digest.update(name.encode())
        copied = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        digest.update(memoryview(copied.numpy()))
    return digest.hexdigest()


@torch.inference_mode()
def validation(model, examples):
    costs = [float(weighted_cross_entropy(*logits_for(model, x, "cuda"))) for x in examples]
    return sum(costs) / len(costs)


def repetition_loss(model, example):
    data, answer = example
    picture = "pixel_values" in data
    if picture or not 14 <= answer.numel() <= 52:
        return None
    partial = answer[:6].unsqueeze(0)
    repeated = torch.cat((data["input_ids"], partial), dim=-1).to("cuda")
    scores = model(input_ids=repeated, logits_to_keep=1, use_cache=False).logits[0, -1].float()
    probability = scores.softmax(-1)[int(answer[6])].clamp_max(.9999)
    return -torch.log1p(-probability)


def curated_rows(pairs):
    return [dict(prompt=p, answer=a, source="curated", language="zh") for p, a in pairs]


def save_scales(projections, path):
    with torch.no_grad():
        values = {name: module.learned_scale().cpu().contiguous() for name, module in projections.items()}
    temporary = path.with_suffix(".tmp")
    save_file(values, str(temporary))
    temporary.replace(path)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--compressed", type=Path, required=True)
    parser.add_argument("--lab", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--initial-scales", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--resume-at", type=int, default=0, help="Number of steps represented by the initial scales")
    parser.add_argument("--learning-rate", type=float, default=.0012)
    args = parser.parse_args()
    if args.steps is not None and args.steps < 1:
        parser.error("Steps must be positive")
    if args.resume_at < 0:
        parser.error("Resume step must be zero or positive")
    torch.set_num_threads(4)
    from transformers import AutoProcessor

    rng = random.Random(8613)
    training, heldout = balanced_examples()
    text = read_jsonl(args.data/"text-train.jsonl")
    images = read_jsonl(args.data/"vision-train.jsonl")
    records = text + images + curated_rows(training)
    validation_records = read_jsonl(args.data/"text-validation.jsonl") + curated_rows(heldout)
    images_valid = read_jsonl(args.data/"vision-validation.jsonl")
    if not text or not images or not images_valid:
        raise ValueError("Text, image and independent image validation data are required")
    template, tokenizer = template_and_tokenizer(args.source)
    processor = AutoProcessor.from_pretrained(args.source, local_files_only=True)

    def encode(rows):
        return [encode_record(row, args.data, template, tokenizer, processor) for row in rows]

    examples = encode(records)
    text_valid = encode(validation_records)
    vision_valid = encode(images_valid)
    print("examples", len(text), "external text,", len(images), "vision,", len(training), "curated", flush=True)
    model = load_model(args.source, args.compressed, args.lab, "cuda", "bf16")
    frozen = hash_vision(model)
    distillation = make_targets(model, records, examples, rng)
    print("teacher locations", len(distillation), flush=True)
    projections = put_w4_in_text_tower(model, args.source, args.lab, 16, args.initial_scales)
    params = [module.log_gain for module in projections.values()]
    assert all(not p.requires_grad for p in model.model.visual.parameters())
    optimizer = torch.optim.AdamW(params, lr=args.learning_rate, weight_decay=0.)
    initial_text = validation(model, text_valid)
    initial_visual = validation(model, vision_valid)
    total_steps = args.steps or (len(examples)+1)//2
    if args.resume_at >= total_steps or 2*args.resume_at >= len(examples):
        parser.error("Resume step must be inside the first pass over the dataset")
    args.output.mkdir(parents=True, exist_ok=True)
    report = {"external_text": len(text), "vision_examples": len(images), "curated": len(training),
              "teacher_examples": len(distillation), "steps": total_steps,
              "resumed_from": args.resume_at,
              "initial_text_ce": initial_text, "initial_visual_ce": initial_visual, "evaluations": []}
    print("initial CE", round(initial_text,4), round(initial_visual,4), flush=True)
    best = 1.
    report["selected"] = dict(step=args.resume_at, text_ce=initial_text, visual_ce=initial_visual, objective=1.)
    save_scales(projections, args.output/"attention-scales.safetensors")
    indices = list(range(len(records)))
    rng.shuffle(indices)
    observed = set(indices[:2*args.resume_at])
    order = iter(indices[2*args.resume_at:])
    visual_count = sum("image" in records[i] for i in observed)
    repeats = 0
    started = time.monotonic()
    for step in range(args.resume_at+1, total_steps+1):
        optimizer.zero_grad(set_to_none=True)
        for batch in range(2):
            index = next(order, None)
            if index is None:
                rng.shuffle(indices)
                order = iter(indices)
                index = next(order)
            observed.add(index)
            example = examples[index]
            image_example = "image" in records[index]
            visual_count += image_example
            logits, labels = logits_for(model, example, "cuda")
            loss = weighted_cross_entropy(logits, labels)
            if index in distillation:
                top_idx, prob = (x.to("cuda") for x in distillation[index])
                copy = (logits.gather(-1, top_idx) / 2.).log_softmax(-1)
                kd = F.kl_div(copy, prob, reduction="batchmean") * 4.
                coef = .35 if image_example else .15
                loss = (1-coef)*loss + coef*kd
            if step % 13 == 0 and batch == 0:
                penalty = repetition_loss(model, example)
                if penalty is not None:
                    loss = loss + .10*penalty
                    repeats += 1
            ((1.3 if image_example else 1.)*loss/2.).backward()
        grad = torch.nn.utils.clip_grad_norm_(params, 1.)
        if not torch.isfinite(grad):
            raise FloatingPointError("Non-finite gradients")
        optimizer.step()
        if step % 80 == 0 or step == total_steps:
            text_ce = validation(model, text_valid)
            visual_ce = validation(model, vision_valid)
            objective = .6*text_ce/max(initial_text,.01) + .4*visual_ce/max(initial_visual,.01)
            stats = dict(step=step, text_ce=text_ce, visual_ce=visual_ce, objective=objective,
                         seconds=round(time.monotonic()-started,2))
            report["evaluations"].append(stats)
            print("validation", stats, "unique",len(observed),"visual",visual_count,flush=True)
            if objective < best:
                best = objective
                save_scales(projections, args.output/"attention-scales.safetensors")
                report["selected"] = stats
            report.update({"unique_examples_seen":len(observed),"visual_examples_seen":visual_count,
                           "repetition_penalties":repeats,"frozen_vision_sha256_before":frozen})
            write_report(args.output/"training.json",report)
    unchanged = hash_vision(model)
    report["frozen_vision_sha256_after"]=unchanged
    assert unchanged == frozen
    save_scales(projections, args.output/"last-attention-scales.safetensors")
    write_report(args.output/"training.json",report)
    print("vision digest verified",unchanged,flush=True)


if __name__ == "__main__":
    main()
