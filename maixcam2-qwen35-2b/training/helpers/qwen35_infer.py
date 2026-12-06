#!/usr/bin/env python3
"""Local Qwen3.5 BF16 text inference and multi-step MTP acceptance measurement.

Run: ~/base/bin/python qwen35_infer.py --prompt '你好！请用一句话向我问好。'
"""

import argparse
import statistics
import time
from pathlib import Path

import torch
from transformers import AutoConfig, AutoTokenizer, Qwen3_5ForCausalLM

from qwen35_mtp import MTPStats, Qwen35MTP, Result, run_mtp, synchronize

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "Qwen3.5-2B"


@torch.inference_mode()
def run(model, prompt_ids, eos_ids, max_new_tokens: int) -> Result:
    """Greedy decoding for one unpadded prompt, using a fresh cache each run."""
    token_ids = []
    past = None
    input_ids = prompt_ids
    first = last = None
    synchronize(prompt_ids.device)
    start = time.perf_counter()
    for _ in range(max_new_tokens):
        output = model(
            input_ids=input_ids,
            past_key_values=past,
            use_cache=True,
            logits_to_keep=1,
        )
        past = output.past_key_values
        input_ids = output.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        # Reading the token waits for CUDA and includes the host-side cost of
        # making each token available and checking EOS, as in streaming.
        token_id = input_ids.item()
        last = time.perf_counter()
        if first is None:
            first = last
        token_ids.append(token_id)
        if token_id in eos_ids:
            break

    ttft_ms = (first - start) * 1_000
    tpot_ms = (last - first) * 1_000 / (len(token_ids) - 1) if len(token_ids) > 1 else None
    return Result(token_ids, ttft_ms, tpot_ms)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--prompt", action="append", help="User prompt (repeat for multiple prompts)")
    parser.add_argument("--mtp", action="store_true", help="Enable MTP and check token IDs against MTP off")
    parser.add_argument("--mtp-draft-tokens", type=int, choices=(1, 2, 3), default=1, help="Max drafts per MTP round")
    parser.add_argument("--mtp-verifier", choices=("serial", "block"), default="serial",
                        help="Verify one token at a time (reference) or in one target forward (may replay on rejection)")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    if args.max_new_tokens < 1 or args.runs < 1 or args.warmup < 0:
        parser.error("--max-new-tokens and --runs must be positive; --warmup must be nonnegative")
    if not (args.model_dir / "config.json").is_file():
        parser.error(f"no config.json in local model directory: {args.model_dir}")

    name = args.device
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "cpu"
    if name == "cuda" and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        parser.error("CUDA with BF16 support is not available; try --device cpu")
    device = torch.device(name)

    model_dir = args.model_dir.resolve()
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    config = AutoConfig.from_pretrained(model_dir, local_files_only=True).get_text_config()
    if config.model_type != "qwen3_5_text":
        parser.error(f"expected a Qwen3.5 dense text config, got {config.model_type!r}")
    # The text-only class loads the language model, ignoring model.visual.* and
    # mtp.* checkpoint weights. With --mtp, those are loaded into a separate drafter.
    model, load_info = Qwen3_5ForCausalLM.from_pretrained(
        model_dir,
        config=config,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
        use_safetensors=True,
        output_loading_info=True,
    )
    if load_info["missing_keys"] or load_info["mismatched_keys"]:
        raise RuntimeError(f"Incomplete language-model weights: {load_info}")
    model = model.eval().to(device)
    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos or [])
    if tokenizer.eos_token_id is not None:
        eos_ids.add(tokenizer.eos_token_id)

    drafter = Qwen35MTP(model, model_dir) if args.mtp else None
    device_label = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    mode = f"MTP on (max {args.mtp_draft_tokens} drafts/round, {args.mtp_verifier} verifier)" if args.mtp else "MTP off"
    print(f"{model_dir.name} | {device_label} | BF16 | {mode} | batch=1 | greedy")
    aggregate = MTPStats()
    prompts = args.prompt or ["你好！请用一句话向我问好。"]
    for prompt in prompts:
        prompt_ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            enable_thinking=False,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )["input_ids"].to(device)
        print(f"\nPrompt: {prompt}\nInput: {prompt_ids.shape[1]} tokens; warm-up: {args.warmup}")
        baseline = run(model, prompt_ids, eos_ids, args.max_new_tokens) if drafter is not None else None

        def measure():
            if drafter is None:
                return run(model, prompt_ids, eos_ids, args.max_new_tokens)
            return run_mtp(model, drafter, prompt_ids, eos_ids, args.max_new_tokens,
                           num_drafts=args.mtp_draft_tokens, verifier=args.mtp_verifier)

        for _ in range(args.warmup):
            measure()

        results = []
        for i in range(args.runs):
            result = measure()
            if baseline is not None and baseline.token_ids != result.token_ids:
                raise RuntimeError(f"MTP and baseline greedy tokens differ: {result.token_ids} != {baseline.token_ids}")
            results.append(result)
            tpot = "n/a" if result.tpot_ms is None else f"{result.tpot_ms:.2f} ms/token"
            suffix = f" | accepted {result.mtp.accepted}/{result.mtp.drafted}" if result.mtp else ""
            print(f"Run {i + 1}: {len(result.token_ids)} output tokens, TTFT {result.ttft_ms:.2f} ms, TPOT {tpot}{suffix}")

        print("Reply:", tokenizer.decode(results[0].token_ids, skip_special_tokens=True).strip())
        print(f"Median TTFT: {statistics.median(r.ttft_ms for r in results):.2f} ms")
        tpots = [r.tpot_ms for r in results if r.tpot_ms is not None]
        if tpots:
            median = statistics.median(tpots)
            print(f"Median TPOT: {median:.2f} ms/token ({1_000 / median:.2f} tokens/s after the first token)")
        else:
            print("Median TPOT: n/a (fewer than two output tokens per run)")
        if args.mtp:
            print("Greedy token IDs match MTP off (including EOS, if produced).")
            # Use one deterministic run per prompt rather than weighting by repetitions.
            stats = results[0].mtp
            print_acceptance(stats)
            aggregate.add(stats)

    if args.mtp and len(prompts) > 1:
        print("\nPooled over one run per prompt:")
        print_acceptance(aggregate)


def print_acceptance(stats: MTPStats) -> None:
    if not stats.rounds:
        print("No draft tokens were verified.")
        return
    rate = stats.accepted / stats.drafted
    print(f"Draft acceptance: {stats.accepted}/{stats.drafted} ({rate:.2%}) over {stats.rounds} rounds")
    print(f"Mean accepted draft tokens/round: {stats.accepted / stats.rounds:.3f}")
    print(f"Accepted draft length histogram: {dict(sorted(stats.accepted_lengths.items()))}")
    print(f"Mean emitted tokens/round (incl. target correction or bonus when emitted): {stats.emitted / stats.rounds:.3f}")


if __name__ == "__main__":
    main()
