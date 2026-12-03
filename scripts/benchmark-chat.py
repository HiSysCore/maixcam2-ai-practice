#!/usr/bin/env python3
"""Measure a single text request against a running Qwen Chat app."""

import argparse
import json
from time import monotonic, sleep
from urllib.request import ProxyHandler, Request, build_opener


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="The LAN URL displayed in Qwen Chat")
    parser.add_argument("--prompt", default="按顺序写出数字 1 到 80，用逗号隔开。")
    parser.add_argument("--timeout", type=float, default=90)
    args = parser.parse_args()
    opener = build_opener(ProxyHandler({}))
    base = args.url.rstrip("/")

    def call(path, payload=None):
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if body is not None else {}
        with opener.open(Request(base + path, body, headers), timeout=5) as response:
            return json.load(response)

    prior = call("/api/conversation")
    previous = {entry["id"] for entry in prior["messages"]}
    started = monotonic()
    call("/api/chat", {"text": args.prompt})
    first_visible = None
    while monotonic() - started < args.timeout:
        sleep(0.2)
        state = call("/api/conversation")
        values = state["messages"]
        elapsed = monotonic() - started
        for user, answer in zip(values[::2], values[1::2]):
            if user["id"] in previous or user["content"] != args.prompt:
                continue
            if answer["content"] and first_visible is None:
                first_visible = elapsed
            if answer.get("error"):
                raise RuntimeError(answer["error"])
            if metrics := answer.get("metrics"):
                result = {
                    "visible_first_s": round(first_visible, 3) if first_visible is not None else None,
                    "end_to_end_s": round(elapsed, 3),
                    "native_first_ms": metrics["first_ms"],
                    "generated_tokens": metrics["tokens"],
                    "decode_tokens_per_second": metrics["decode_tps"],
                    "finish": metrics["finish"],
                }
                print(json.dumps(result, ensure_ascii=False, indent=2))
                return
    raise TimeoutError("Timed out while waiting for a reply")


if __name__ == "__main__":
    main()
