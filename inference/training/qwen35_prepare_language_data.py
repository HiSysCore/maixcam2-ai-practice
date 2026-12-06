"""Select complete, short dialogue and visual answers from pinned datasets."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import hashlib
import io
from itertools import chain
import json
from pathlib import Path
import random
import re
import unicodedata

from PIL import Image
import pyarrow.parquet as pq

from qwen35_decode_study import DEVELOPMENT, HOLDOUT, prompt_ids, repeated_sentence, template_and_tokenizer, token_cycle


LANGS = dict(zho="zh", eng="en", jpn="ja", spa="es", fra="fr", cmn="zh")
LANGS.update({x: x for x in ("zh", "en", "ja", "es", "fr")})
TRAIN_COUNTS = {
    "aya": {"zh": 180, "en": 60, "es": 55, "fr": 55, "ja": 45},
    "oasst": {"zh": 170, "en": 160, "es": 55, "fr": 40, "ja": 25},
    "ultra": {"en": 400},
    "share": {"zh": 430},
}
TEST_COUNTS = {
    "aya": {"zh": 8, "en": 4, "es": 3, "fr": 3, "ja": 3},
    "oasst": {"zh": 7, "en": 7, "es": 3, "fr": 3, "ja": 3},
    "ultra": {"en": 11},
    "share": {"zh": 10},
}
EXPANDED_TRAIN_COUNTS = {
    "aya": {"zh": 850, "en": 500, "es": 350, "fr": 280, "ja": 340},
    "oasst": {"zh": 280, "en": 700, "es": 420, "fr": 72, "ja": 40},
    "ultra": {"en": 1800},
    "share": {"zh": 2100},
}
EXPANDED_TEST_COUNTS = {
    "aya": {"zh": 45, "en": 24, "es": 8, "fr": 8, "ja": 8},
    "oasst": {"zh": 16, "en": 25, "es": 14, "fr": 4, "ja": 4},
    "ultra": {"en": 40},
    "share": {"zh": 50},
}


def text_key(value):
    return re.sub(r"[^\w]", "", unicodedata.normalize("NFKC", value)).casefold()


def clean_text(value):
    return (isinstance(value, str) and value.strip() and "\ufffd" not in value
            and "<|" not in value and "[INST]" not in value
            and not any(unicodedata.category(c) in ("Cc", "Co", "Cs") and c not in "\n\r\t" for c in value))


def parquet_rows(path, fields=None, size=1024):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=size, columns=fields):
        yield from batch.to_pylist()


def first_pair(messages):
    user = next((i for i, m in enumerate(messages) if m.get("role") == "user"), None)
    if user is not None and user + 1 < len(messages) and messages[user + 1].get("role") == "assistant":
        return messages[user].get("content"), messages[user + 1].get("content")
    return None


def text_rows(root, source, test):
    if source == "aya":
        file = root / ("aya_test.parquet" if test else "aya_train.parquet")
        for row in parquet_rows(file, ["inputs", "targets", "language_code"]):
            yield LANGS.get(row["language_code"]), row["inputs"], row["targets"]
    elif source == "oasst":
        file = root / ("oasst_eval.parquet" if test else "oasst_train.parquet")
        rows = [r for r in parquet_rows(file, ["message_id", "parent_id", "text", "role", "lang",
                                              "deleted", "rank", "synthetic", "review_result"])
                if r["lang"] in LANGS and not r["deleted"]]
        parents = {r["message_id"]: r["text"] for r in rows
                   if r["role"] == "prompter" and r["parent_id"] is None}
        for row in rows:
            if (row["role"] == "assistant" and row["rank"] == 0 and not row["synthetic"]
                    and row["review_result"] is not False and row["parent_id"] in parents):
                yield LANGS[row["lang"]], parents[row["parent_id"]], row["text"]
    elif source == "ultra":
        for path in sorted(root.glob("ultra_test.parquet" if test else "ultra_train*.parquet")):
            for row in parquet_rows(path, ["messages"]):
                pair = first_pair(row["messages"])
                if pair:
                    yield "en", *pair
    elif source == "share":
        with (root / "share_zh.jsonl").open() as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                series = row.get("conversation", [])
                if not series:
                    continue
                pair = series[0]
                prompt = pair.get("human")
                answer = pair.get("assistant")
                if not isinstance(prompt, str):
                    continue
                digest = hashlib.sha256(text_key(prompt).encode()).digest()
                if (digest[0] < 32) == test:
                    yield "zh", prompt, answer


def reservoir(rows, requested, excluded, rng):
    pools = defaultdict(list)
    counts = Counter()
    for lang, prompt, answer in rows:
        if lang not in requested or not isinstance(prompt, str) or not isinstance(answer, str):
            continue
        if not 2 <= len(prompt) <= 300 or not 1 <= len(answer) <= 400:
            continue
        if not clean_text(prompt) or not clean_text(answer) or text_key(prompt) in excluded:
            continue
        counts[lang] += 1
        maximum = requested[lang] * 12
        bucket = pools[lang]
        if len(bucket) < maximum:
            bucket.append((prompt.strip(), answer.strip()))
        else:
            target = rng.randrange(counts[lang])
            if target < maximum:
                bucket[target] = (prompt.strip(), answer.strip())
    return pools, counts


def select(root, template, tokenizer, counts, excluded, rng, test=False, expanded=False):
    results = []
    scanned = {}
    for source, requested in counts.items():
        pools, seen = reservoir(text_rows(root, source, test), requested, excluded, rng)
        scanned[source] = dict(seen)
        for lang, amount in requested.items():
            available = pools[lang]
            rng.shuffle(available)
            chosen = []
            length_counts = Counter()
            deferred = []
            for prompt, answer in available:
                key = text_key(prompt)
                if key in excluded:
                    continue
                if expanded and ((len(key) >= 8 and key == text_key(answer))
                                 or (source == "share" and not re.search(r"[\u3400-\u9fff]", prompt))):
                    continue
                ids = tokenizer.encode(answer, add_special_tokens=False).ids
                if not 1 <= len(ids) <= 84 or token_cycle(ids) or repeated_sentence(answer):
                    continue
                if lang == "zh" and not (re.search(r"[\u3400-\u9fff]", answer) or len(ids) <= 8):
                    continue
                if len(prompt_ids(template, tokenizer, prompt)) + len(ids) > 112:
                    continue
                row = {"source": source, "language": lang, "prompt": prompt, "answer": answer, "answer_tokens": len(ids)}
                bucket = 0 if len(ids) <= 16 else 1 if len(ids) <= 40 else 2
                if length_counts[bucket] >= (amount+2)//3:
                    deferred.append(row)
                    continue
                length_counts[bucket] += 1
                chosen.append(row)
                excluded.add(key)
                if len(chosen) == amount:
                    break
            for row in deferred:
                if len(chosen) == amount:
                    break
                key = text_key(row["prompt"])
                if key not in excluded:
                    chosen.append(row)
                    excluded.add(key)
            results.extend(chosen)
    rng.shuffle(results)
    return results, scanned


def visual_pair(pair):
    question = pair.get("user")
    answer = pair.get("assistant")
    if not clean_text(question) or not clean_text(answer):
        return None
    selected = re.fullmatch(r"Answer:\s*([A-D])\s*\.?", answer.strip())
    plain = re.match(r"Question:\s*([^\n]+)", question)
    if selected and plain:
        choices = dict(re.findall(r"^([A-D])\.\s*([^\n]+)", question, re.MULTILINE))
        text = choices.get(selected.group(1))
        if text and 4 < len(plain.group(1)) <= 100 and len(text) <= 58 and "why " not in plain.group(1).lower():
            return (plain.group(1), text, question, selected.group(1))
    return None


def extract_images(root, output, rng, limits=None, excluded=(), files=None):
    files = files or [root / "visual7w.parquet"]
    seen = set(excluded)
    limits = limits or {"train": 110, "test": 32}
    proposed = {"train": [], "test": []}
    classroom = []
    directory = output / "images"
    directory.mkdir(exist_ok=True)
    rows = chain.from_iterable(parquet_rows(path, ["images", "texts"], size=4) for path in files)
    for row in rows:
        if not row["images"] or len(row["images"]) != 1:
            continue
        blob = row["images"][0].get("bytes")
        if not blob:
            continue
        sha = hashlib.sha256(blob).hexdigest()
        if sha in seen:
            continue
        seen.add(sha)
        candidates = [item for question in row["texts"] if (item := visual_pair(question)) is not None]
        if not candidates:
            continue
        label = "test" if int(sha[:2], 16) < 76 else "train"
        limit = limits[label]
        is_classroom = any(re.search(r"classroom|students seated|lecture hall|computer lab", question+" "+answer, re.IGNORECASE)
                           for question, answer, _, _ in candidates)
        if len(proposed[label]) >= limit and (not is_classroom or len(classroom) >= 6):
            continue
        with Image.open(io.BytesIO(blob)) as original:
            image = original.convert("RGB")
        image.thumbnail((384, 384))
        filename = sha[:20]+".jpg"
        image.save(directory / filename, quality=90)
        prompt, answer, choice_prompt, letter = rng.choice(candidates)
        row = {"source": "visual7w", "language": "en", "image": "images/"+filename,
               "prompt": prompt, "answer": answer, "image_sha256": sha,
               "choice_prompt": choice_prompt, "choice_answer": letter}
        if is_classroom and len(classroom) < 6:
            classroom.append(row)
        elif len(proposed[label]) < limit:
            proposed[label].append(row)
    return proposed, classroom


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(x, ensure_ascii=False)+"\n" for x in rows), encoding="utf-8")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--part", choices=("text", "vision"), required=True)
    parser.add_argument("--expanded", action="store_true")
    parser.add_argument("--previous-evaluation", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rng = random.Random(10427 if args.expanded else 7192)
    previous = args.previous_evaluation
    if args.part == "vision":
        excluded_images = set()
        if previous:
            for name in ("vision-test.jsonl", "vision-validation.jsonl", "vision-classroom.jsonl"):
                excluded_images.update(json.loads(line)["image_sha256"] for line
                                       in (previous/name).read_text().splitlines() if line)
        limits = {"train": 480, "test": 96} if args.expanded else None
        proposed, classroom = extract_images(args.raw, args.output, rng, limits, excluded_images)
        validation_images = 32 if args.expanded else 8
        write_jsonl(args.output/"vision-train.jsonl", proposed["train"])
        write_jsonl(args.output/"vision-validation.jsonl", proposed["test"][:validation_images])
        write_jsonl(args.output/"vision-test.jsonl", proposed["test"][validation_images:])
        write_jsonl(args.output/"vision-classroom.jsonl", classroom)
        print("images", {k: len(v) for k, v in proposed.items()}, "classroom candidates", len(classroom), flush=True)
        return
    template, tokenizer = template_and_tokenizer(args.source)
    excluded = {text_key(x.prompt) for x in DEVELOPMENT+HOLDOUT}
    if previous:
        from qwen35_language_vision_eval import STRESS_QUESTIONS

        excluded.update(text_key(x[2]) for x in STRESS_QUESTIONS)
        for name in ("text-test.jsonl", "text-validation.jsonl"):
            excluded.update(text_key(json.loads(line)["prompt"]) for line
                            in (previous/name).read_text().splitlines() if line)
    train_counts = EXPANDED_TRAIN_COUNTS if args.expanded else TRAIN_COUNTS
    test_counts = EXPANDED_TEST_COUNTS if args.expanded else TEST_COUNTS
    test, test_scanned = select(args.raw, template, tokenizer, test_counts, excluded, rng,
                                test=True, expanded=args.expanded)
    train, train_scanned = select(args.raw, template, tokenizer, train_counts, excluded, rng, expanded=args.expanded)
    if args.expanded:
        val, held = test[:96], test[96:]
    else:
        val = test[::4]
        held = [x for i, x in enumerate(test) if i % 4]
    write_jsonl(args.output/"text-train.jsonl", train)
    write_jsonl(args.output/"text-validation.jsonl", val)
    write_jsonl(args.output/"text-test.jsonl", held)
    stats = {"train": len(train), "validation": len(val), "test": len(held),
             "train_by_source": dict(Counter(x["source"] for x in train)),
             "train_by_language": dict(Counter(x["language"] for x in train)),
             "training_candidates": train_scanned, "test_candidates": test_scanned}
    (args.output/"text-selection.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False)+"\n")
    print(json.dumps(stats, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
