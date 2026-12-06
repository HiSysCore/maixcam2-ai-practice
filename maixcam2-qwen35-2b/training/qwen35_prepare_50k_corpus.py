"""Prepare larger QAT datasets from the locally downloaded public training shards."""

from argparse import ArgumentParser
from collections import Counter, defaultdict, deque
import json
from pathlib import Path
import random
import re
import shutil

from qwen35_decode_study import (
    DEVELOPMENT, HOLDOUT, prompt_ids, repeated_sentence, template_and_tokenizer, token_cycle,
)
from qwen35_language_vision_eval import STRESS_QUESTIONS
from qwen35_language_vision_qat import read_jsonl
from qwen35_prepare_language_data import (
    clean_text, extract_images, first_pair, parquet_rows, select, text_key, write_jsonl,
)


HAN = re.compile(r"[\u3400-\u9fff]")


def exclusions(previous):
    blocked = {text_key(row.prompt) for row in DEVELOPMENT+HOLDOUT}
    blocked.update(text_key(value[2]) for value in STRESS_QUESTIONS)
    for root in (previous/"prepared",previous/"expanded-qat"/"prepared"):
        for name in ("text-test.jsonl","text-validation.jsonl"):
            blocked.update(text_key(row["prompt"]) for row in read_jsonl(root/name))
    return blocked


def aya_rows(paths, split):
    fields = ["inputs","targets","dataset_name","sub_dataset_name","language","id"]
    for path in paths:
        for row in parquet_rows(path,fields,size=2048):
            label = row["dataset_name"] or "aya"
            yield dict(source="aya-collection-zh",source_group=label,source_id=str(row["id"]),
                       source_subset=row["sub_dataset_name"],split=split,language="zh",
                       prompt=row["inputs"],answer=row["targets"])


def tulu_rows(paths):
    for path in paths:
        for row in parquet_rows(path,["source","id","messages"],size=1024):
            group = row["source"] or "tulu"
            if any(label in group for label in ("coconot","wildguardmix","wildjailbreak","hard_coded_repeated")):
                continue
            pair = first_pair(row["messages"] or [])
            if not pair or not isinstance(pair[0],str):
                continue
            prompt, answer = pair
            lang = "zh" if HAN.search(prompt) else "en"
            yield dict(source="tulu-3-sft",source_group=group,
                       source_id=str(row["id"]),split="train",language=lang,prompt=prompt,answer=answer)


def choose_rows(iterator, count, blocked, template, tokenizer, rng, chinese=False):
    # Sample before tokenizing so the whole source is scanned without storing
    # every prompt or disproportionately taking rows from the first shard.
    pools = defaultdict(list)
    seen = Counter()
    eligible = 0
    for row in iterator:
        q, a = row["prompt"], row["answer"]
        if not isinstance(q,str) or not isinstance(a,str) or not 2 <= len(q) <= 300 or not 1 <= len(a) <= 400:
            continue
        q, a = q.strip(), a.strip()
        if not q or not a or (chinese and not HAN.search(q)):
            continue
        group = row["source_group"]
        seen[group] += 1
        eligible += 1
        pool = pools[group]
        cap = min(18000, max(400, count))
        pos = len(pool) if len(pool)<cap else rng.randrange(seen[group])
        if pos < cap:
            candidate = {**row,"prompt":q,"answer":a}
            if pos == len(pool):
                pool.append(candidate)
            else:
                pool[pos] = candidate
    order = deque()
    for name in sorted(pools):
        rng.shuffle(pools[name])
        order.append(iter(pools[name]))
    selected = []
    deferred = []
    bins = Counter()
    while order and len(selected) < count:
        group = order.popleft()
        row = next(group,None)
        if row is None:
            continue
        order.append(group)
        q,a = row["prompt"],row["answer"]
        key = text_key(q)
        if not key or key in blocked or (len(key) >= 8 and key==text_key(a)):
            continue
        if not clean_text(q) or not clean_text(a):
            continue
        ids = tokenizer.encode(a,add_special_tokens=False).ids
        if not 1 <= len(ids) <= 84 or token_cycle(ids) or repeated_sentence(a):
            continue
        if row["language"]=="zh" and len(ids)>8 and not HAN.search(a):
            continue
        if len(prompt_ids(template,tokenizer,q))+len(ids)>112:
            continue
        bucket = 0 if len(ids)<=16 else 1 if len(ids)<=40 else 2
        row["answer_tokens"]=len(ids)
        if bins[bucket]>=(count+2)//3:
            deferred.append(row)
            continue
        bins[bucket] += 1
        blocked.add(key)
        selected.append(row)
    for row in deferred:
        if len(selected)==count:
            break
        key = text_key(row["prompt"])
        if key not in blocked:
            blocked.add(key)
            selected.append(row)
    return selected, dict(length_eligible=eligible, source_groups=dict(Counter(x["source_group"] for x in selected)))


def copy_text_holdouts(previous, output):
    directory = previous/"expanded-qat"/"prepared"
    for name in ("text-validation.jsonl","text-test.jsonl"):
        shutil.copyfile(directory/name,output/name)


def prepare_text(args, template, tokenizer):
    known = exclusions(args.previous)
    rng = random.Random(10427)
    raw = args.additional
    previous_counts = json.loads((args.previous/"expanded-qat"/"prepared"/"text-selection.json").read_text())
    existing, _ = select(args.previous/"data",template,tokenizer,previous_counts["training_candidates"],
                         known,rng,expanded=True)
    print("Existing usable pairs",len(existing),flush=True)
    additional_test, _ = choose_rows(aya_rows([raw/"aya_zh_validation.parquet"],"validation"),200,known,
                                     template,tokenizer,random.Random(319),chinese=True)
    print("Independent Chinese evaluation pairs",len(additional_test),flush=True)
    chinese, a = choose_rows(aya_rows([raw/"aya_zh.parquet",raw/"aya_zh_general.parquet"],"train"),
                            20500,known,template,tokenizer,random.Random(2073),chinese=True)
    print("New Aya pairs",len(chinese),a,flush=True)
    tulu, b = choose_rows(tulu_rows(sorted(raw.glob("tulu_*.parquet"))),15000,known,
                          template,tokenizer,random.Random(4400))
    print("New Tulu pairs",len(tulu),b,flush=True)
    rows = existing+chinese+tulu
    rng.shuffle(rows)
    write_jsonl(args.output/"text-train.jsonl",rows)
    write_jsonl(args.output/"extra-chinese-eval.jsonl",additional_test)
    copy_text_holdouts(args.previous,args.output)
    notes = {"existing_pairs":len(existing),"new_aya":len(chinese),"new_tulu":len(tulu),
             "text_pairs":len(rows),"language":dict(Counter(x["language"] for x in rows)),
             "sources":dict(Counter(x["source"] for x in rows)),
             "new_aya_eval":len(additional_test),"aya_selection":a,"tulu_selection":b}
    (args.output/"text-selection.json").write_text(json.dumps(notes,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps(notes,ensure_ascii=False),flush=True)


def prepare_vision(args):
    blocked = set()
    for directory in (args.previous/"prepared",args.previous/"expanded-qat"/"prepared"):
        for name in ("vision-test.jsonl","vision-validation.jsonl","vision-classroom.jsonl"):
            blocked.update(x["image_sha256"] for x in read_jsonl(directory/name))
    files = [args.previous/"data"/"visual7w.parquet",*sorted(args.additional.glob("visual7w_*.parquet"))]
    selected, classroom = extract_images(args.additional,args.output,random.Random(7192),
                                         {"train":3200,"test":0},blocked,files)
    write_jsonl(args.output/"vision-train.jsonl",selected["train"])
    write_jsonl(args.output/"vision-classroom.jsonl",classroom)
    holdout = args.previous/"expanded-qat"/"prepared"
    for name in ("vision-validation.jsonl","vision-test.jsonl"):
        shutil.copyfile(holdout/name,args.output/name)
        for row in read_jsonl(holdout/name):
            relative = Path(row["image"])
            shutil.copyfile(holdout/relative,args.output/relative)
    classroom_info = holdout/"occupied-classroom.json"
    shutil.copyfile(classroom_info,args.output/classroom_info.name)
    occupied = Path(json.loads(classroom_info.read_text())["image"])
    shutil.copyfile(holdout/occupied,args.output/occupied)
    stats = {"vision_train":len(selected["train"]),"vision_validation":len(read_jsonl(args.output/"vision-validation.jsonl")),
             "vision_test":len(read_jsonl(args.output/"vision-test.jsonl")),
             "classroom_candidates":len(classroom),"raw_shards":len(files)}
    (args.output/"vision-selection.json").write_text(json.dumps(stats,indent=2)+"\n")
    print(stats,flush=True)


def prepare_probes(args, tokenizer):
    rng = random.Random(802)
    pools = defaultdict(list)
    counts = Counter()
    total = 0
    bad_json = 0
    reserved = exclusions(args.previous)
    for name in ("text-train.jsonl", "extra-chinese-eval.jsonl"):
        text = args.output/name
        if text.exists():
            reserved.update(text_key(row["prompt"]) for row in read_jsonl(text))
    with (args.additional/"antidoom_prompts.jsonl").open(encoding="utf-8",newline="\n",errors="replace") as handle:
        for line in handle:
            total += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                bad_json += 1
                continue
            messages = row.get("conversations",[])
            if len(messages)!=1 or messages[0].get("from")!="human":
                continue
            prompt = messages[0].get("value")
            if not isinstance(prompt,str) or not 8<=len(prompt)<=270 or not clean_text(prompt):
                continue
            key = text_key(prompt)
            if key in reserved or len(tokenizer.encode(prompt,add_special_tokens=False).ids)>96:
                continue
            source = row.get("source") or "unknown"
            if not any(s in source.lower() for s in ("ultrachat","arena","autoif","chat","flan")):
                continue
            counts[source]+=1
            pool = pools[source]
            selected = dict(prompt=prompt,id=row.get("id"),source=source,source_license=row.get("source_license"))
            if len(pool)<320:
                pool.append(selected)
            else:
                pos=rng.randrange(counts[source])
                if pos<320:
                    pool[pos]=selected
    shortlist=[]
    for key in sorted(pools):
        for row in pools[key]:
            norm=text_key(row["prompt"])
            if norm not in reserved:
                reserved.add(norm)
                shortlist.append(row)
    rng.shuffle(shortlist)
    shortlist=shortlist[:1200]
    write_jsonl(args.output/"anti-loop-prompts.jsonl",shortlist)
    stats={"raw_lines":total,"unparsed_lines":bad_json,"prompt_only_shortlist":len(shortlist),"with_reference_answers":0}
    (args.output/"anti-loop-selection.json").write_text(json.dumps(stats,indent=2)+"\n")
    print(stats,flush=True)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--previous",type=Path,required=True)
    parser.add_argument("--additional",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--part",choices=("text","vision","probes"),required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    if args.part=="vision":
        prepare_vision(args)
        return
    template,tokenizer=template_and_tokenizer(args.source)
    if args.part=="probes":
        prepare_probes(args,tokenizer)
    else:
        prepare_text(args,template,tokenizer)


if __name__=="__main__":
    main()
