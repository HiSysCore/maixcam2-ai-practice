"""Resume multilingual INT4 scale QAT with a frozen multimodal encoder."""

from argparse import ArgumentParser
import fcntl
import hashlib
import json
from pathlib import Path
import random
import subprocess
import time

import torch
from torch.nn import functional as F

from qwen35_decode_study import load_model, template_and_tokenizer, write_report
from qwen35_int4_scale_qat import balanced_examples, weighted_cross_entropy
from qwen35_language_vision_qat import (
    curated_rows,
    encode_record,
    hash_vision,
    logits_for,
    put_w4_in_text_tower,
    read_jsonl,
    repetition_loss,
    save_scales,
)


def atomic_state(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def make_examples(args, signature, records, text_valid, vision_valid):
    cache = args.output / "encoded.pt"
    if cache.exists():
        state = torch.load(cache, map_location="cpu", weights_only=True)
        if state["signature"] != signature:
            raise ValueError("Cached inputs belong to another dataset")
        return state["groups"]
    from transformers import AutoProcessor

    template, tokenizer = template_and_tokenizer(args.source)
    processor = AutoProcessor.from_pretrained(args.source, local_files_only=True)
    print("encoding language and vision inputs", len(records), flush=True)

    def encode(rows):
        examples = []
        for position, row in enumerate(rows, 1):
            tokens, labels = encode_record(row, args.data, template, tokenizer, processor)
            if "pixel_values" in tokens:
                tokens["pixel_values"] = tokens["pixel_values"].bfloat16()
            examples.append((tokens, labels))
            if position % 4000 == 0:
                print("encoded inputs", position, "of", len(rows), flush=True)
        return examples

    groups = dict(train=encode(records), text_valid=encode(text_valid), vision_valid=encode(vision_valid))
    atomic_state(cache, dict(signature=signature, groups=groups))
    print("saved encoded inputs", cache.stat().st_size, "bytes", flush=True)
    return groups


def batched_text_logits(model, examples, device):
    lengths = [data["input_ids"].shape[-1] for data, _ in examples]
    size = max(lengths)
    tokens = torch.zeros((len(examples), size), dtype=torch.long, device=device)
    mask = torch.zeros_like(tokens)
    for i, ((data, _), length) in enumerate(zip(examples, lengths)):
        tokens[i, :length] = data["input_ids"][0].to(device)
        mask[i, :length] = 1
    features = model.model(input_ids=tokens, attention_mask=mask, use_cache=False).last_hidden_state
    targets = [label.to(device) for _, label in examples]
    selected = torch.cat([features[i, length-len(label):length]
                          for i, (length, label) in enumerate(zip(lengths, targets))])
    logits = model.get_output_embeddings()(selected).float()
    return list(zip(logits.split([len(label) for label in targets]), targets))


def group_logits(model, examples, batched=True):
    if batched and len(examples) > 1 and all("pixel_values" not in x[0] for x in examples):
        return batched_text_logits(model, examples, "cuda")
    return [logits_for(model, x, "cuda") for x in examples]


@torch.inference_mode()
def get_teacher_cache(model, records, examples, path, signature):
    if path.exists():
        cached = torch.load(path, map_location="cpu", weights_only=True)
        if cached["signature"] != signature:
            raise ValueError("Teacher cache belongs to another dataset")
        return cached["targets"]
    rng = random.Random(2761)
    text = [i for i, row in enumerate(records) if "image" not in row and row["source"] != "curated"]
    visuals = [i for i, row in enumerate(records) if "image" in row]
    anchors = [i for i, row in enumerate(records) if row["source"] == "curated"]
    chosen = sorted(rng.sample(text, min(len(text), 1000)) + anchors)
    targets = {}
    groups = [chosen[i:i+2] for i in range(0,len(chosen),2)] + [[i] for i in visuals]
    for n, batch in enumerate(groups, 1):
        out = group_logits(model, [examples[i] for i in batch])
        for index, (logits, _) in zip(batch, out):
            top = logits.topk(48, dim=-1)
            targets[index] = (top.indices.cpu().int(), (top.values/2.).softmax(-1).cpu().half())
        if n % 160 == 0:
            print("BF16 teacher targets", len(targets), flush=True)
    atomic_state(path, dict(signature=signature, targets=targets))
    return targets


@torch.inference_mode()
def held_loss(model, examples, batched):
    total = 0.
    for start in range(0, len(examples), 2):
        for z, y in group_logits(model, examples[start:start+2], batched):
            total += float(weighted_cross_entropy(z,y))
    return total/len(examples)


def fixed_epoch_batches(records, epoch):
    indices = list(range(len(records)))
    random.Random(70225+epoch).shuffle(indices)
    return [indices[i:i+2] for i in range(0,len(indices),2)]


def workspace_use(args):
    def measure():
        output = subprocess.check_output(["du", "-sx", "-B1", str(args.workspace)], text=True)
        return int(output.split()[0])

    used = measure()
    if used <= args.workspace_limit:
        return used
    if args.reclaim_from:
        retired = args.reclaim_from.resolve()
        report_path = retired / "training.json"
        if (retired.is_relative_to(args.workspace.resolve())
                and not args.output.resolve().is_relative_to(retired)
                and report_path.is_file()):
            with (retired.parent / "trainer.lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    pass
                else:
                    if json.loads(report_path.read_text())["finished"]:
                        for name in ("encoded.pt", "teacher.pt"):
                            used = measure()
                            if used <= args.workspace_limit:
                                return used
                            cache = retired / name
                            if cache.is_file() and not cache.is_symlink():
                                size = cache.stat().st_size
                                cache.unlink()
                                print("reclaimed retired cache", cache, size, "bytes", flush=True)
    used = measure()
    if used > args.workspace_limit:
        raise RuntimeError(f"Workspace usage {used} exceeds the {args.workspace_limit}-byte disk budget")
    return used


def record_signature(args, records, text_valid, vision_valid):
    digest = hashlib.sha256(args.initial_scales.read_bytes())
    digest.update(json.dumps([records,text_valid,vision_valid], sort_keys=True, ensure_ascii=False).encode())
    policy = (args.learning_rate, args.epochs, args.validation_every, args.single_text)
    if args.min_epochs != 1:
        policy += (args.min_epochs,)
    digest.update(repr(policy).encode())
    return digest.hexdigest()


def evaluation_round_target(args):
    path = args.output / "evaluation-round-target.json"
    if not path.is_file():
        return None
    target = json.loads(path.read_text())["epochs"]
    if type(target) is not int or not args.min_epochs <= target <= args.epochs:
        raise ValueError(f"Invalid evaluation round target in {path}")
    return target


def reopen_evaluated_round(state, target, steps_per_epoch):
    report = state["report"]
    previous = report.get("evaluation_epoch_target")
    if (target is None or previous is None or target != previous + 1
            or report.get("finish_reason") != "round_evaluation"
            or state["step"] != previous * steps_per_epoch):
        return False
    report["finished"] = False
    report.pop("finish_reason")
    report.pop("final_visual_sha256", None)
    return True


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--compressed", type=Path, required=True)
    parser.add_argument("--lab", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--initial-scales", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--min-epochs", type=int, default=1)
    parser.add_argument("--segment-steps", type=int, default=380)
    parser.add_argument("--validation-every", type=int, default=480)
    parser.add_argument("--learning-rate", type=float, default=.00065)
    parser.add_argument("--workspace-limit", type=int, default=25_000_000_000)
    parser.add_argument("--reclaim-from", type=Path, help="Completed run whose input and teacher caches can be removed")
    parser.add_argument("--single-text", action="store_true")
    args = parser.parse_args()
    if min(args.segment_steps, args.validation_every, args.workspace_limit) < 1 or args.learning_rate <= 0:
        parser.error("Training counts, learning rate and workspace limit must be positive")
    if not 1 <= args.min_epochs <= args.epochs:
        parser.error("Minimum epochs must be positive and at most the total epochs")
    torch.set_num_threads(4)
    workspace_use(args)
    args.output.mkdir(parents=True,exist_ok=True)
    curated, hold = balanced_examples()
    text = read_jsonl(args.data/"text-train.jsonl")
    visuals = read_jsonl(args.data/"vision-train.jsonl")
    records = text + visuals + curated_rows(curated)
    valid_text = read_jsonl(args.data/"text-validation.jsonl") + curated_rows(hold)
    valid_vision = read_jsonl(args.data/"vision-validation.jsonl")
    if not text or not visuals or not valid_vision:
        parser.error("Training and validation both require text and visual examples")
    signature = record_signature(args, records, valid_text, valid_vision)
    groups = make_examples(args,signature,records,valid_text,valid_vision)
    workspace_use(args)
    examples = groups["train"]
    steps_per_epoch = (len(examples)+1)//2
    evaluation_target = evaluation_round_target(args)
    stop_step = steps_per_epoch * (evaluation_target or args.epochs)
    checkpoint = args.output/"optimizer-state.pt"
    state = torch.load(checkpoint,map_location="cpu",weights_only=True) if checkpoint.exists() else None
    if state and state["signature"]!=signature:
        raise ValueError("Checkpoint settings differ from the run")
    if state and state["report"]["finished"]:
        if not reopen_evaluated_round(state, evaluation_target, steps_per_epoch):
            print("Training already complete",state["step"],flush=True)
            return
    if state and state["step"] >= stop_step:
        raise ValueError("The checkpoint has already reached the configured round boundary")
    model = load_model(args.source,args.compressed,args.lab,"cuda","bf16")
    frozen = hash_vision(model)
    teacher = get_teacher_cache(model,records,examples,args.output/"teacher.pt",signature)
    workspace_use(args)
    scale_layers = put_w4_in_text_tower(model,args.source,args.lab,16,args.initial_scales)
    assert all(not p.requires_grad for p in model.model.visual.parameters())
    params = [layer.log_gain for layer in scale_layers.values()]
    adam = torch.optim.AdamW(params,lr=args.learning_rate,weight_decay=0.)
    if state:
        if state["report"]["visual_sha256"]!=frozen:
            raise ValueError("Frozen vision weights changed after resume")
        with torch.no_grad():
            for key,layer in scale_layers.items():
                layer.log_gain.copy_(state["gains"][key])
        adam.load_state_dict(state["optimizer"])
        report = state["report"]
    else:
        a = held_loss(model,groups["text_valid"],not args.single_text)
        b = held_loss(model,groups["vision_valid"],False)
        report = dict(step=0,finished=False,visual_sha256=frozen,initial_text_ce=a,initial_visual_ce=b,
                      rows=dict(text=len(text),vision=len(visuals),curated=len(curated)),
                      validation_rows=dict(text=len(valid_text),vision=len(valid_vision)),
                      steps_per_epoch=steps_per_epoch,teacher_examples=len(teacher),epochs=args.epochs,
                      history=[],best=dict(step=0,objective=1.,text_ce=a,visual_ce=b),
                      significant_score=1.,stalled=0,elapsed_seconds=0.,image_updates=0,repeat_updates=0)
        save_scales(scale_layers,args.output/"attention-scales.safetensors")
    del state
    if evaluation_target is not None:
        report["evaluation_epoch_target"] = evaluation_target
    print("resume",report["step"],"of",stop_step,"samples",report["rows"],
          "initial CE",report["initial_text_ce"],report["initial_visual_ce"],flush=True)
    start_step = report["step"]
    limit = min(stop_step,start_step+args.segment_steps)
    start = time.monotonic()
    elapsed = report["elapsed_seconds"]
    epoch_number = -1
    batches = []
    rolling = []

    def save():
        report["elapsed_seconds"] = elapsed + time.monotonic()-start
        report["workspace_bytes"] = workspace_use(args)
        gains = {key:layer.log_gain.detach().cpu() for key,layer in scale_layers.items()}
        atomic_state(checkpoint,dict(signature=signature,step=report["step"],report=report,
                                     gains=gains,optimizer=adam.state_dict()))
        write_report(args.output/"training.json",report)
        free_bytes, _ = torch.cuda.mem_get_info()
        reserved_bytes = torch.cuda.memory_reserved()
        unused_bytes = reserved_bytes - torch.cuda.memory_allocated()
        if free_bytes < 512 * 1024**2 and unused_bytes >= 256 * 1024**2:
            torch.cuda.empty_cache()
            released_bytes = reserved_bytes - torch.cuda.memory_reserved()
            if released_bytes:
                print("released idle CUDA cache", released_bytes // 1024**2,
                      "MiB at step", report["step"], flush=True)

    for step in range(start_step+1,limit+1):
        epoch, position = divmod(step-1,steps_per_epoch)
        if epoch != epoch_number:
            epoch_number = epoch
            batches = fixed_epoch_batches(records,epoch)
        rate = args.learning_rate*(.63**epoch)*min(1.,step/160)
        for group in adam.param_groups:
            group["lr"] = rate
        adam.zero_grad(set_to_none=True)
        indices = batches[position]
        fused = not args.single_text and all("image" not in records[i] for i in indices)
        groups_for_step = [indices] if fused else [[i] for i in indices]
        for bunch in groups_for_step:
            out = group_logits(model,[examples[i] for i in bunch],fused)
            group_loss = 0.
            for index,(logits,labels) in zip(bunch,out):
                visual = "image" in records[index]
                report["image_updates"] += visual
                loss = weighted_cross_entropy(logits,labels)
                if index in teacher:
                    hint,prob = teacher[index]
                    student = (logits.gather(-1,hint.to("cuda",dtype=torch.long))/2.).log_softmax(-1)
                    kd = F.kl_div(student,prob.float().to("cuda"),reduction="batchmean")*4.
                    part = .35 if visual else .14
                    loss = (1.-part)*loss + part*kd
                group_loss += (1.25 if visual else 1.)*loss/len(indices)
            rolling.append(float(group_loss.detach()))
            group_loss.backward()
            del out, logits, loss, group_loss
        if step % 9 == 0:
            repeat = repetition_loss(model, examples[indices[0]])
            if repeat is not None:
                (.13*repeat).backward()
                report["repeat_updates"] += 1
        norm = torch.nn.utils.clip_grad_norm_(params,1.)
        if not torch.isfinite(norm):
            raise FloatingPointError("Gradient is not finite")
        adam.step()
        report["step"] = step
        if step%80==0:
            print("training",step,"objective batch mean",round(sum(rolling)/max(1,len(rolling)),4),
                  "epoch",1+epoch,"lr",round(rate,7),"seconds",round(time.monotonic()-start,1),flush=True)
            rolling.clear()
        validated = step % args.validation_every == 0 or step % steps_per_epoch == 0
        if validated:
            a = held_loss(model,groups["text_valid"],not args.single_text)
            b = held_loss(model,groups["vision_valid"],False)
            score = .6*a/max(.01,report["initial_text_ce"]) + .4*b/max(.01,report["initial_visual_ce"])
            clipped = sum(int((p.detach().abs() >= .25).sum()) for p in params)
            measures = dict(step=step,text_ce=a,visual_ce=b,objective=score,epoch=1+epoch,
                            clamped_scales=clipped)
            report["history"].append(measures)
            save_scales(scale_layers,args.output/f"scales-step-{step:05}.safetensors")
            if score < report["best"]["objective"]:
                report["best"] = measures
                save_scales(scale_layers,args.output/"attention-scales.safetensors")
            if score < report["significant_score"]-.002:
                report["significant_score"] = score
                report["stalled"] = 0
            else:
                report["stalled"] += 1
            if evaluation_target is None and step >= steps_per_epoch * args.min_epochs and report["stalled"] >= 4:
                report["finished"] = True
                report["finish_reason"] = "validation_plateau"
            print("validation",json.dumps(measures),"stalled",report["stalled"],flush=True)
        if step == stop_step:
            report["finished"] = True
            reason = "round_evaluation" if evaluation_target is not None else "epoch_limit"
            report["finish_reason"] = report.get("finish_reason", reason)
        if report["finished"]:
            final_hash = hash_vision(model)
            if final_hash != frozen:
                raise RuntimeError("Frozen vision state changed")
            report["final_visual_sha256"] = final_hash
            save_scales(scale_layers,args.output/"last-attention-scales.safetensors")
        if step%80==0 or validated or step==limit or report["finished"]:
            save()
        if report["finished"]:
            break


if __name__ == "__main__":
    main()
