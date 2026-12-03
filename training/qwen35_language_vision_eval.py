"""Generate held-out text and visual replies with the complete Qwen checkpoint."""

from argparse import ArgumentParser
import hashlib
import io
import json
from pathlib import Path
import re
import time
import unicodedata

from PIL import Image
import pyarrow.parquet as pq
import torch

from qwen35_decode_study import load_model, prompt_ids, repeated_continuations, repeated_sentence, stop_ids, template_and_tokenizer, token_cycle, write_report
from qwen35_language_vision_qat import put_w4_in_text_tower, read_jsonl, visual_encoding


STRESS_QUESTIONS = (
    ("nihao", "zh", "nihao"),
    ("final_fantasy", "zh", "你知道最终幻想吗？"),
    ("addition", "zh", "2 加 3 等于几？只回答数字。"),
    ("self_introduction", "zh", "我们刚认识，介绍一下你自己。"),
    ("hi", "zh", "你好呀，今天想找你聊聊天。"),
    ("simple_game", "zh", "你知道五子棋吗？用两句话说明它是什么。"),
    ("plan_a_day", "zh", "给我两个办法，让周日过得轻松一点。"),
    ("metal_spoon", "zh", "为什么金属勺放进热汤后，勺柄也会变热？"),
    ("bread", "zh", "用一句话解释为什么面包放久了会变硬。"),
    ("two_hellos", "zh", "请把“你好”原样写两次，中间用逗号隔开。"),
    ("eng_hi", "en", "Hi, what kinds of things can we talk about?"),
    ("eng_room", "en", "In two sentences, describe a quiet room with two windows."),
    ("eng_advice", "en", "Give me two practical tips for keeping a desk tidy."),
    ("eng_story", "en", "Tell a two-sentence story about finding a lost key."),
    ("es_hi", "es", "¡Hola! ¿Me puedes saludar en una frase?"),
    ("es_water", "es", "Explica en dos frases por qué se congela el agua."),
    ("fr_hi", "fr", "Bonjour ! Présente-toi brièvement en français."),
    ("fr_bike", "fr", "Explique en une phrase à quoi sert un vélo."),
    ("ja_hi", "ja", "こんにちは。日本語で短く自己紹介してください。"),
    ("ja_walk", "ja", "雨の日に散歩するなら、何を持って行くとよいですか。"),
)


def language_flags(text, raw, expected):
    invalid = any(c == "\ufffd" or (unicodedata.category(c) in ("Cc", "Co", "Cs") and c not in "\t\r\n")
                  for c in raw)
    special = bool(re.search(r"<\|[^>]+\|>|\[/?INST\]|^\s*Assistant:", raw, re.MULTILINE))
    letters = [c for c in text if c.isalpha()]
    han = sum(bool(re.match(r"[\u3400-\u9fff\u3040-\u30ff]", c)) for c in letters)
    latin = sum("LATIN" in unicodedata.name(c, "") for c in letters)
    # Code, numbers, short answers and transliteration can use another script.
    drift = len(letters) > 24 and ((expected in ("zh", "ja") and not han) or
                                   (expected in ("en", "es", "fr") and latin/len(letters) < .62))
    symbols = len(text.strip()) >= 16 and not any(c.isalnum() for c in text)
    return dict(unicode_error=invalid, control_marker=special, script_review=drift,
                all_symbols=symbols, empty_reply=not bool(text.strip()))


def describe_ids(ids, tokenizer, eos):
    end = next((i for i, token in enumerate(ids) if token in eos), None)
    natural_end = end is not None
    ids = ids[:end+1] if natural_end else ids
    content = ids[:-1] if natural_end else ids
    text = tokenizer.decode(content, skip_special_tokens=True)
    raw = tokenizer.decode(content, skip_special_tokens=False)
    return dict(text=text, raw_text=raw, tokens=len(ids), natural_end=natural_end,
                end_token=ids[-1] if natural_end else None,
                cycle=token_cycle(content), repeated_sentence=repeated_sentence(text), ids=ids)


@torch.inference_mode()
def generate_replies(model, inputs, tokenizer, device, limit, repeat_cost=0., *,
                     repeat_minimum=4, extra_repetition=None, allow_repetition=()):
    eos = sorted(stop_ids(tokenizer))
    moved = {key: value.to(device) for key, value in inputs.items()}
    options = {}
    if repeat_cost or extra_repetition is not None:
        from transformers import LogitsProcessor, LogitsProcessorList

        prefix = inputs["input_ids"].shape[-1]

        class RepeatedSequencePenalty(LogitsProcessor):
            def __call__(self, input_ids, scores):
                for row, previous in enumerate(input_ids[:, prefix:].tolist()):
                    if row in allow_repetition:
                        continue
                    if repeat_cost:
                        for token, length in repeated_continuations(previous, repeat_minimum).items():
                            scores[row, token] -= repeat_cost * min(16., 1.75 ** (length - 4))
                    if extra_repetition is not None:
                        for token, penalty in extra_repetition(row, previous).items():
                            scores[row, token] -= penalty
                return scores

        options["logits_processor"] = LogitsProcessorList([RepeatedSequencePenalty()])
    output = model.generate(**moved, max_new_tokens=limit, eos_token_id=eos,
                            pad_token_id=eos[0], do_sample=False, **options)
    suffix = output[:, inputs["input_ids"].shape[-1]:].tolist()
    return [describe_ids(ids, tokenizer, eos) for ids in suffix]


def reply(model, inputs, tokenizer, device, limit, repeat_cost=0.):
    return generate_replies(model, inputs, tokenizer, device, limit, repeat_cost)[0]


def text_evaluation(model, data, tokenizer, template, device, repeat_cost=0., extra_panels=()):
    external = read_jsonl(data/"text-test.jsonl")
    tests = [{"key": f"external-{i:02d}", "panel": "external", **row} for i,row in enumerate(external)]
    tests += [dict(key=k, panel="stress", language=lang, prompt=p) for k,lang,p in STRESS_QUESTIONS]
    for panel, path in extra_panels:
        for index, row in enumerate(read_jsonl(Path(path)), 1):
            tests.append({**row, "key": f"{panel}-{index:04d}", "panel": panel})
    prompts = {row["key"]: prompt_ids(template, tokenizer, row["prompt"]) for row in tests}
    single = [row for row in tests if row["key"] in {"nihao", "final_fantasy", "addition"}]
    rest = [row for row in tests if row not in single]
    rest.sort(key=lambda row: len(prompts[row["key"]]))
    batches = [[row] for row in single] + [rest[i:i+6] for i in range(0, len(rest), 6)]
    output = {}
    padding = tokenizer.token_to_id("<|endoftext|>")
    for batch in batches:
        encoded = [prompts[row["key"]] for row in batch]
        size = max(map(len, encoded))
        tokens = {"input_ids":torch.tensor([[padding]*(size-len(ids))+ids for ids in encoded]),
                  "attention_mask":torch.tensor([[0]*(size-len(ids))+[1]*len(ids) for ids in encoded])}
        replies = generate_replies(model, tokens, tokenizer, device, 96, repeat_cost)
        for row, answer in zip(batch, replies):
            flags = language_flags(answer["text"], answer["raw_text"], row.get("language"))
            output[row["key"]] = {**row, **answer, **flags}
    return [output[row["key"]] for row in tests]


def letter_choice(answer):
    cleaned = answer.strip().replace("**","")
    match = re.match(r"^(?:the answer is\s+|answer\s*:\s*)?([A-D])(?:[.)!：:]|$)", cleaned, re.IGNORECASE)
    return match.group(1).upper() if match else None


def load_wild(raw, root):
    rows = []
    seen = set()
    for item in pq.read_table(raw/"llava_wild.parquet").to_pylist():
        iid = item["image_id"]
        if iid in seen or "complex" in item["category"]:
            continue
        seen.add(iid)
        blob = item["image"].get("bytes")
        if not blob:
            continue
        digest = hashlib.sha256(blob).hexdigest()[:20]
        relative = "images/wild-"+digest+".jpg"
        path = root/relative
        with Image.open(io.BytesIO(blob)) as image:
            rgb = image.convert("RGB")
        rgb.thumbnail((384,384))
        rgb.save(path,quality=92)
        rows.append(dict(image=relative, key="wild-"+str(iid), panel="wild",
                    prompt=item["question"], caption=item["caption"], language="en"))
        if len(rows)==6:
            break
    return rows


def vision_evaluation(model, data, raw, tokenizer, processor, classroom, device):
    rows = [dict(key=f"visual7w-{i:02d}", panel="choice", **row)
            for i,row in enumerate(read_jsonl(data/"vision-test.jsonl"))]
    rows += load_wild(raw,data)
    scene = "图中是什么场所？是空的、只有几个人，还是有许多人坐着？请用一两句话回答。"
    rows.append(dict(key="empty_classroom", panel="classroom", image=str(classroom),
                     prompt=scene, language="zh", expected="empty"))
    occupied = data/"occupied-classroom.json"
    if occupied.is_file():
        obj = json.loads(occupied.read_text())
        rows.append(dict(key="occupied_classroom", panel="classroom", language="zh",
                         prompt=scene, expected="occupied", image=obj["image"], source=obj["source"]))
    result = []
    for row in rows:
        question = row["choice_prompt"] if row["panel"] == "choice" else row["prompt"]
        encoding = visual_encoding(processor, data/row["image"], question)
        output = reply(model, encoding, tokenizer, device, 24 if row["panel"]=="choice" else 72)
        if row["panel"] == "choice":
            output["matched_choice"] = letter_choice(output["text"])==row["choice_answer"]
        flags = language_flags(output["text"], output["raw_text"], row["language"])
        result.append({**row,**output,**flags})
    return result


def statistics(rows):
    return {"count":len(rows),
            "natural_ends":sum(x["natural_end"] for x in rows),
            "detected_loops":sum(bool(x["cycle"] or x["repeated_sentence"]) for x in rows),
            "unicode_errors":sum(x["unicode_error"] for x in rows),
            "control_markers":sum(x["control_marker"] for x in rows),
            "all_symbols":sum(x["all_symbols"] for x in rows),
            "empty_replies":sum(x["empty_reply"] for x in rows),
            "script_reviews":sum(x["script_review"] for x in rows),
            "visual_choices":sum("matched_choice" in x for x in rows),
            "matched_choices":sum(x.get("matched_choice", False) for x in rows)}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--compressed", type=Path, required=True)
    parser.add_argument("--lab", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--classroom", type=Path, required=True)
    parser.add_argument("--text-scales", type=Path)
    parser.add_argument("--mixed-scales", type=Path)
    parser.add_argument("--text-repeat-cost", type=float, default=0.)
    parser.add_argument("--extra-text", nargs=2, metavar=("PANEL", "JSONL"), action="append", default=[])
    parser.add_argument("--model", nargs="+", choices=("bf16", "w4", "text-qat", "mixed"), required=True)
    parser.add_argument("--section", choices=("all", "text", "vision"), default="all")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    weights = {"text-qat":args.text_scales, "mixed":args.mixed_scales}
    if any(m in weights and not weights[m] for m in args.model):
        parser.error("Specify the scale file for the requested QAT model")
    if not 0 <= args.text_repeat_cost <= 4:
        parser.error("Text repetition cost must be between 0 and 4")
    panel_names = [name for name, _ in args.extra_text]
    if len(set(panel_names)) != len(panel_names) or {"external", "stress"}.intersection(panel_names):
        parser.error("Extra text panel names must be distinct and may not reuse external or stress")
    torch.set_num_threads(6 if args.device=="cpu" else 4)
    from transformers import AutoProcessor

    template, tokenizer = template_and_tokenizer(args.source)
    processor = AutoProcessor.from_pretrained(args.source,local_files_only=True) if args.section!="text" else None
    args.output.parent.mkdir(parents=True,exist_ok=True)
    report = {"device":args.device, "text_repeat_cost":args.text_repeat_cost, "models":{}}
    for name in args.model:
        start = time.monotonic()
        model = load_model(args.source,args.compressed,args.lab,args.device,"bf16")
        if name!="bf16":
            put_w4_in_text_tower(model,args.source,args.lab,scale_file=weights.get(name))
        entry = {}
        if args.section!="vision":
            entry["text"] = text_evaluation(
                model, args.data, tokenizer, template, args.device, args.text_repeat_cost, args.extra_text,
            )
        if args.section!="text":
            entry["vision"]=vision_evaluation(model,args.data,args.raw,tokenizer,processor,args.classroom,args.device)
        entry["metrics"]={k:statistics(v) for k,v in entry.items()}
        if args.extra_text and "text" in entry:
            turn_start = tokenizer.token_to_id("<|im_start|>")
            panels = {}
            for panel in ["external", "stress", *panel_names]:
                rows = [row for row in entry["text"] if row["panel"] == panel]
                panels[panel] = {**statistics(rows),
                                 "role_start_stops": sum(row["end_token"] == turn_start for row in rows)}
            entry["text_panels"] = panels
        print(name, entry["metrics"],"seconds",round(time.monotonic()-start,1),flush=True)
        report["models"][name]=entry
        write_report(args.output,report)
        del model
        if args.device=="cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
