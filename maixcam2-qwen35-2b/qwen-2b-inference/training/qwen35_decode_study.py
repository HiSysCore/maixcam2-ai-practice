"""Evaluate Qwen3.5 responses with the board-style W4 weights in PyTorch."""

from argparse import ArgumentParser
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
import sys
import time
import unicodedata

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer
import torch


@dataclass(frozen=True)
class Question:
    key: str
    prompt: str
    answer: str
    exact: bool = True
    reject: str = ""


GAME_ERRORS = r"(?i)bandai|万代|萬代|万博|宫崎|宮崎|Hiroyuki Morishita|CAPCOM|卡普空|世嘉|Sega|光荣特库摩|孩动公司|史达利纳|日升游戏|南梦宫"
SERIES_ERRORS = GAME_ERRORS + r"|(?:于|自)\s*(?:19(?!87)\d{2}|20\d{2})\s*年[^。\n]{0,8}首次"
DEVELOPMENT = (
    Question("final_fantasy", "你知道最终幻想吗？", r"角色扮演|\bRPG\b", False, SERIES_ERRORS),
    Question("pinyin", "nihao", r"你好|您好|(?i:nihao|hello)", False),
    Question("addition", "2 加 3 等于几？只回答数字。", r"5|五"),
    Question("moon", "地球的天然卫星叫什么？只写名称。", r"月球|月亮"),
    Question("capital_cn", "中国的首都是哪座城市？只写城市名。", r"北京(?:市)?"),
    Question("boiling", "标准大气压下，纯水的沸点是多少摄氏度？只回答数字。", r"100|一百"),
    Question("whale", "鲸鱼和鲨鱼，哪个是哺乳动物？只写动物名。", r"鲸鱼|鲸"),
    Question("ff_first_year", "第一部《最终幻想》是在 1987 年还是 1997 年在日本发售？只回答年份。", r"1987(?:年)?"),
    Question("thunder", "用两句话解释为什么先看到闪电，然后才听到雷声。",
             r"光.{0,24}(?:比|快于|大于|高于).{0,24}(?:声|雷)|光速.{0,24}(?:更快|更高)", False,
             r"声速比光速快|声音比光传播得快"),
)
HOLDOUT = (
    Question("ff_genre", "《最终幻想》属于角色扮演游戏还是体育游戏？用一句话回答。",
             r"角色扮演|\bRPG\b", False, r"属于体育游戏|是一款体育游戏"),
    Question("ff_company", "《最终幻想》系列的原开发商是哪家日本公司？只写公司名。",
             r"(?:Square(?:\s*Enix)?(?:\s*Co\.?,?\s*Ltd\.?)?|[史斯]克[威维][尔爾](?:[·・ ]?艾尼克斯)?|スクウェア)(?:公司)?", True, GAME_ERRORS),
    Question("mercury", "太阳系里距离太阳最近的行星是哪颗？只写名称。", r"水星"),
    Question("heart", "人体用哪个器官把血液泵到全身？只写器官名。", r"心脏|心臟"),
    Question("paris", "法国的首都是哪里？只写城市名。", r"巴黎"),
    Question("subtraction", "12 减 7 等于几？只回答数字。", r"5|五"),
    Question("meters", "1000 米等于几千米？只回答数字。", r"1|一"),
    Question("freezer", "把水放进冰箱冷冻室足够久，水通常会变成什么？用一句话回答。",
             r"冰", False, r"变成水蒸气|不会结冰"),
    Question("red_planet", "What planet is called the Red Planet? Answer with only its name.", r"mars"),
    Question("floating_ice", "用一到两句话解释冰为什么能浮在液态水上。",
             r"密度.{0,12}(?:比(?:液态)?水(?:小|低)|较低|较小|小于|低于)|冰的密度小于水的密度", False,
             r"冰的密度比水(?:大|高)"),
)


@dataclass(frozen=True)
class Decoder:
    temperature: float = 0.
    top_k: int = 20
    top_p: float = 1.
    presence: float = 0.
    repetition: float = 1.
    repeat_run_cost: float = 0.
    ngram: int = 0


DECODERS = {
    "greedy": Decoder(),
    "presence_1p5": Decoder(presence=1.5),
    "repeat_1p15": Decoder(repetition=1.15),
    "no_repeat_6gram": Decoder(ngram=6),
    "sequence_greedy": Decoder(repeat_run_cost=.8),
    "sample_t0p35": Decoder(.35, 20, .95),
    "sample_t0p65": Decoder(.65, 20, .90),
    "sample_presence": Decoder(.55, 24, .95, presence=.65),
    "sample_sequence": Decoder(.55, 24, .95, repeat_run_cost=.8),
    "qwen_card": Decoder(1., 20, 1., presence=2.),
}


def template_and_tokenizer(source):
    template = ImmutableSandboxedEnvironment().from_string((source / "chat_template.jinja").read_text())
    tokenizer = Tokenizer.from_file(str(source / "tokenizer.json"))
    return template, tokenizer


def prompt_ids(template, tokenizer, question):
    prompt = template.render(messages=[dict(role="user", content=question)], tools=None,
                             add_generation_prompt=True, enable_thinking=False)
    return tokenizer.encode(prompt, add_special_tokens=False).ids


def stop_ids(tokenizer):
    return {tokenizer.token_to_id(text) for text in ("<|im_end|>", "<|im_start|>", "<|endoftext|>")}


def load_model(source, compressed, lab, device, weight_mode):
    if weight_mode == "bf16":
        from transformers import AutoModelForImageTextToText

        return AutoModelForImageTextToText.from_pretrained(
            source, dtype=torch.bfloat16, local_files_only=True,
            attn_implementation="sdpa").to(device).eval()

    sys.path[:0] = [str(Path(__file__).resolve().parent / "helpers"), str(lab / "speed_goal")]
    from eval_native import apply_attention, apply_mlp
    from qwen35_w4a16 import load_w4a16_text_model

    model = load_w4a16_text_model(compressed, device)
    apply_mlp(model, lab / "speed_goal" / "qat-run", device)
    if weight_mode == "w4":
        apply_attention(model)
    return model


def repeated_continuations(ids, minimum):
    candidates = {}
    for end in range(max(0, len(ids) - 96), len(ids) - 1):
        length = 0
        limit = min(end + 1, 40)
        while length < limit and ids[end - length] == ids[-1 - length]:
            length += 1
        if length >= minimum:
            token = ids[end + 1]
            candidates[token] = max(candidates.get(token, 0), length)
    return candidates


def choose(scores, previous, options, rng, device):
    if previous and (options.presence or options.repetition != 1.):
        ids = torch.tensor(list(set(previous)), device=device)
        selected = scores[ids]
        if options.repetition != 1.:
            selected = torch.where(selected < 0, selected * options.repetition, selected / options.repetition)
        scores[ids] = selected - options.presence
    if options.repeat_run_cost:
        matches = repeated_continuations(previous, 5)
        for token, n in matches.items():
            scores[token] -= options.repeat_run_cost * min(16., 1.75 ** (n - 5))
    if options.ngram:
        for token in repeated_continuations(previous, options.ngram - 1):
            scores[token] = -torch.inf
    if not options.temperature:
        return int(scores.argmax())
    logits, indices = (scores / options.temperature).topk(options.top_k)
    if options.top_p < 1.:
        probabilities = logits.softmax(dim=0)
        remove = probabilities.cumsum(0) - probabilities >= options.top_p
        logits = logits.masked_fill(remove, -torch.inf)
    return int(indices[torch.multinomial(logits.softmax(dim=0), 1, generator=rng)])


@torch.inference_mode()
def generate(model, prompt, trials, eos, device, limit=96):
    """Run independent decoders on the same prompt in one PyTorch batch."""
    tokens = torch.tensor([prompt], device=device).expand(len(trials), -1).contiguous()
    past = None
    outputs = [[] for _ in trials]
    generators = [torch.Generator(device=device).manual_seed(seed) if seed is not None else None
                  for _, _, seed in trials]
    fallback_eos = min(eos)
    for _ in range(limit):
        result = model(input_ids=tokens, past_key_values=past, use_cache=True, logits_to_keep=1)
        past = result.past_key_values
        scores = result.logits[:, -1, :].float()
        chosen = []
        for row, ((_, options, _), generated, generator) in enumerate(zip(trials, outputs, generators)):
            if generated and generated[-1] in eos:
                chosen.append(fallback_eos)
                continue
            token = choose(scores[row], generated, options, generator, device)
            generated.append(token)
            chosen.append(token)
        if all(x[-1] in eos for x in outputs):
            break
        tokens = torch.tensor(chosen, device=device).unsqueeze(1)
    return outputs


def token_cycle(ids):
    for end in range(18, len(ids) + 1):
        for n in range(1, end // 2 + 1):
            copies = max(2, (18 + n - 1) // n)
            start = end - n * copies
            if start >= 0 and ids[start:end-n] == ids[start+n:end]:
                return {"token": end, "period": n}
    return None


def repeated_sentence(text):
    prior = set()
    for part in re.split(r"[。！？!?；;\n]+|\.(?=\s)", text):
        segment = re.sub(r"[^\w]", "", unicodedata.normalize("NFKC", part)).casefold()
        if len(segment) < 12:
            continue
        if segment in prior:
            return segment
        prior.add(segment)
    return None


def score_answer(question, answer):
    text = unicodedata.normalize("NFKC", answer).strip()
    if question.reject and re.search(question.reject, text):
        return False
    if question.exact:
        text = text.strip(" \n\t。.!！?？`'\"「」《》*")
        return bool(re.fullmatch(question.answer, text, re.IGNORECASE))
    return bool(re.search(question.answer, text, re.IGNORECASE))


def score_facts(question, answer):
    if score_answer(question, answer):
        return True
    text = unicodedata.normalize("NFKC", answer).strip().replace("**", "")
    if question.reject and re.search(question.reject, text):
        return False
    if question.key == "meters":
        reported = re.findall(r"(?<![\d.])([-+]?\d+(?:\.\d+)?)\s*(?:千米|公里)", text)
        return bool(reported) and all(float(x) == 1. for x in reported)
    if question.key == "whale":
        return bool(re.search(r"鲸鱼.{0,12}(?:是|属于)哺乳动物", text)
                    and not re.search(r"鲨鱼(?:是|属于)哺乳动物", text))
    if question.key == "ff_company":
        text = re.sub(r"\s*\(Square(?: Enix)?\)", "", text, flags=re.IGNORECASE)
    text, n = re.subn(r"^(?:最终答案|答案|正确答案)\s*(?:是|为)?\s*[:：]?\s*", "", text)
    return score_answer(question, text) if n or question.key == "ff_company" else False


def evaluate_result(question, name, seed, ids, tokenizer, eos):
    ended = ids[-1] in eos
    content = ids[:-1] if ended else ids
    text = tokenizer.decode(content, skip_special_tokens=True)
    return {"key": question.key, "prompt": question.prompt, "mode": name, "seed": seed, "ids": ids,
            "text": text, "termination": "stop" if ended else "length",
            "cycle": token_cycle(content), "repeated_sentence": repeated_sentence(text),
            "answer_match": score_answer(question, text), "fact_match": score_facts(question, text)}


def write_report(path, report):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--compressed", type=Path, required=True)
    parser.add_argument("--lab", type=Path, required=True)
    parser.add_argument("--weights", choices=("bf16", "w4", "qat_mlp"), default="w4")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--split", choices=("development", "holdout", "both"), default="development")
    parser.add_argument("--questions", nargs="+")
    parser.add_argument("--modes", nargs="+", choices=DECODERS, default=list(DECODERS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--limit", type=int, default=96)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--attention-scales", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    questions = {"development": DEVELOPMENT, "holdout": HOLDOUT, "both": DEVELOPMENT + HOLDOUT}[args.split]
    if args.questions:
        questions = tuple(x for x in questions if x.key in args.questions)
    if not questions or args.limit < 1 or args.batch_size < 1:
        parser.error("Choose valid questions, a positive token limit and a positive batch size")
    if args.attention_scales and args.weights != "w4":
        parser.error("Learned attention scales apply to W4 weights")
    trials = [(name, DECODERS[name], seed) for name in args.modes
              for seed in (args.seeds if DECODERS[name].temperature else (None,))]
    tokenizer_template, tokenizer = template_and_tokenizer(args.source)
    weight_mode = "qat_mlp" if args.attention_scales else args.weights
    model = load_model(args.source, args.compressed, args.lab, args.device, weight_mode)
    if args.attention_scales:
        from safetensors.torch import load_file
        from qwen35_int4_scale_qat import quantize_attention

        quantize_attention(model, learned=load_file(str(args.attention_scales)))
    eos = stop_ids(tokenizer)
    report = {"weights": args.weights, "device": args.device, "limit": args.limit,
              "attention_scales": str(args.attention_scales) if args.attention_scales else None,
              "options": {key: asdict(DECODERS[key]) for key in args.modes}, "results": []}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for question in questions:
        started = time.monotonic()
        prompt = prompt_ids(tokenizer_template, tokenizer, question.prompt)
        rows = []
        for first in range(0, len(trials), args.batch_size):
            batch = trials[first:first+args.batch_size]
            ids = generate(model, prompt, batch, eos, args.device, args.limit)
            rows.extend(evaluate_result(question, name, seed, answer, tokenizer, eos)
                        for (name, _, seed), answer in zip(batch, ids))
        report["results"].extend(rows)
        write_report(args.output, report)
        print(question.key, len(rows), "answer matches", sum(row["answer_match"] for row in rows),
              "loops", sum(bool(row["cycle"] or row["repeated_sentence"]) for row in rows),
              "natural stops", sum(row["termination"] == "stop" for row in rows),
              "seconds", round(time.monotonic()-started, 2), flush=True)


if __name__ == "__main__":
    main()
