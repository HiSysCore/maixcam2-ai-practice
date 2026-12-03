"""Portable score policy extracted from the locally validated Qwen method."""

from collections import Counter
from functools import lru_cache
import re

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

LIST_ITEM = re.compile(r"^[ \t]*(?:(\d{1,3})[.)、]|([-*+•])(?=[ \t]|$))([ \t]*.*)$")

REQUESTED_REPETITION = re.compile(
    r"\b(?:repeat|duplicate)\b[^\n.!?]{0,90}\b(?:twice|thrice|times|exactly|same)\b"
    r"|\beach(?: (?:line|item))?\b[^\n.]{0,65}\b(?:same sentence|same phrase)\b"
    r"|\b(?:start|begin) each (?:line|item)\b[^\n.]{0,20}\bwith\b"
    r"|重复[^。！？\n]{0,30}(?:次|遍|行)|每(?:一)?行[^。！？\n]{0,12}(?:相同|同一句)"
    r"|原样[^。！？\n]{0,15}(?:遍|次)|每(?:一)?(?:项|行)[^。！？\n]{0,18}以[^。！？\n]{0,24}开头",
    re.IGNORECASE,
)

REQUESTED_DATE_SEQUENCE = re.compile(
    r"\b(?:list|write|give)\b[^\n.]{0,48}\b(?:consecutive\s+dates|dates\s+for\s+each\s+day|each\s+year)\b"
    r"|(?:列出|写出|打印)[^。！？\n]{0,35}(?:连续[^。！？\n]{0,15}日期|每天的日期|逐日日期|逐年年份)",
    re.IGNORECASE,
)

def numbered_list_continuations(tokenizer, generated, *, prefix_guard=False, first_token_guard=False,
                                bullet_guard=False):
    if len(generated) < 12:
        return set()
    lines = tokenizer.decode(generated[-256:], skip_special_tokens=True).split("\n")
    current = LIST_ITEM.fullmatch(lines[-1])
    if current is None or (current[2] and not bullet_guard):
        return set()
    marker = current[2]
    ordinal = int(current[1]) if current[1] else None
    body = tokenizer.encode(current[3].rstrip(), add_special_tokens=False).ids
    if (body and generated[-len(body):] != body) or (not body and not first_token_guard):
        return set()
    earlier = []
    for line in reversed(lines[:-1]):
        if not line.strip():
            continue
        matched = LIST_ITEM.fullmatch(line)
        if matched is None or matched[2] != marker:
            break
        if ordinal is not None:
            if int(matched[1]) != ordinal - 1:
                break
            ordinal -= 1
        item = matched[3].rstrip(" \t.,:;。，、；：")
        if not item:
            break
        earlier.append(item)
    if len({item.strip().casefold() for item in earlier}) < 3:
        return set()
    prior = [tokenizer.encode(item, add_special_tokens=False).ids for item in earlier]
    minimum = 0 if first_token_guard else 2
    candidates = {
        ids[-1] for ids in prior if len(body) >= minimum and len(ids) == len(body) + 1 and ids[:-1] == body
    }
    if (prefix_guard and 1 <= len(body) <= 2) or (first_token_guard and not body):
        # Move away from a repeating list stem while the item can still change meaningfully.
        next_tokens = Counter(ids[len(body)] for ids in prior[:4] if len(ids) > len(body) and ids[:len(body)] == body)
        candidates.update(token for token, copies in next_tokens.items() if copies >= 3)
    return candidates

def numeric_pattern_continuations(generated, token_text):
    """Find repeated words in text patterns whose numeric fields keep changing."""
    number = -1
    normalized = []
    for token in generated[-128:]:
        raw = token_text(token)
        if raw.strip().isdecimal():
            if not normalized or normalized[-1] != number or raw[0].isspace():
                normalized.append(number)
        else:
            normalized.append(token)

    matched = set()
    for token, length in repeated_continuations(normalized, 6).items():
        if token == number:
            continue
        tail = normalized[-min(length, 10):]
        if tail.count(number) < 2:
            continue
        words = {item for item in tail if item != number and any(c.isalpha() for c in token_text(item))}
        if len(words) < 2:
            continue
        pattern = [*tail, token]
        occurrences = sum(normalized[i:i + len(pattern)] == pattern
                          for i in range(len(normalized) - len(pattern) + 1))
        if occurrences >= 2:
            matched.add(token)
    return matched

class StructurePolicy:
    def __init__(self, tokenizer, profile):
        self.tokenizer = tokenizer
        self.profile = profile
        decoder = profile["decoder"]
        if decoder["temperature"] or decoder["ngram"] or decoder["presence"] or decoder["repetition"] != 1:
            raise ValueError("The board structure policy needs greedy token scoring.")
        self.cost = decoder["repeat_run_cost"]
        self.token_text = lru_cache(maxsize=4096)(self._decode_token)

    def _decode_token(self, token):
        return self.tokenizer.decode([token], skip_special_tokens=False)

    def protected(self, prompt_ids):
        prompt = self.tokenizer.decode(prompt_ids, skip_special_tokens=True)
        return bool(
            (self.profile["protect_requested_repetition"] and REQUESTED_REPETITION.search(prompt))
            or (self.profile["protect_requested_dates"] and REQUESTED_DATE_SEQUENCE.search(prompt))
        )

    def penalties(self, previous):
        profile = self.profile
        result = {
            token: self.cost * min(16., 1.75 ** (length - 4))
            for token, length in repeated_continuations(previous, profile["repeat_minimum"]).items()
        }
        extras = dict.fromkeys(
            numbered_list_continuations(
                self.tokenizer, previous, prefix_guard=profile["list_prefix_guard"],
                first_token_guard=profile["list_first_token_guard"], bullet_guard=profile["bullet_list_guard"],
            ),
            profile["list_repeat_cost"],
        )
        for token in numeric_pattern_continuations(previous, self.token_text):
            extras[token] = max(extras.get(token, 0.), profile["numeric_repeat_cost"])
        for token, cost in extras.items():
            result[token] = result.get(token, 0.) + cost
        return result
