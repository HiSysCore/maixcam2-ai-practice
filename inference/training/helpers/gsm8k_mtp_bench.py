#!/usr/bin/env python3
"""Compare Qwen3.5 MTP draft depths 1 and 3 on local GSM8K test records."""

import argparse
import json
import os
import random
import tarfile
from dataclasses import asdict
from pathlib import Path

import torch
from transformers import AutoConfig, AutoTokenizer, Qwen3_5ForCausalLM
from transformers.cache_utils import DynamicCache

from qwen35_infer import DEFAULT_MODEL
from qwen35_int8 import enable_weight_cache, load_quantized_text_model
from qwen35_w8a8 import load_w8a8_text_model
from qwen35_w4a16 import enable_weight_cache as enable_w4a16_cache, load_w4a16_text_model
from qwen35_mtp import MTPStats, Qwen35MTP, propose, run_mtp

ARCHIVE = Path(os.environ.get("QWEN35_GSM8K_ARCHIVE", "data/gsm8k-test.jsonl"))
INSTRUCTION = r'Please reason step by step, and put your final answer within \boxed{}.'
DEPTHS = (1, 3)


def load_questions(archive, count, seed):
    archive = Path(archive)
    if archive.suffix == ".jsonl":
        records = []
        with archive.open(encoding="utf-8") as source:
            for index, line in enumerate(source):
                if line.strip():
                    row = json.loads(line)
                    records.append((index, row["question"].strip(), row["answer"]))
        yield from sorted(random.Random(seed).sample(records, count))
        return
    with tarfile.open(archive, "r:*") as bundle:
        matches = [member for member in bundle.getmembers()
                   if member.isfile() and Path(member.name).name == "reviews.jsonl"]
        if len(matches) != 1:
            raise ValueError("Expected one reviews.jsonl member in the archive")
        with bundle.extractfile(matches[0]) as source:
            records = sorted((json.loads(line) for line in source if line.strip()), key=lambda row: row['index'])
    if len(records) != 1319 or len({row['index'] for row in records}) != 1319:
        raise ValueError('Expected 1,319 unique GSM8K test records')
    selected = sorted(random.Random(seed).sample(records, count), key=lambda row: row['index'])
    for row in selected:
        prompt, = (m['content'] for m in row['messages'] if m['role'] == 'user')
        question, instruction = prompt.rsplit('\n\n', 1)[-1].rsplit('\n', 1)
        if instruction != INSTRUCTION or not question.strip():
            raise ValueError(f"Unexpected GSM8K prompt format at row {row['index']}")
        yield row['index'], question.strip(), row['target']


@torch.inference_mode()
def reference_trajectory(target, prompt_ids, eos_ids, max_new_tokens):
    """Record both greedy token IDs and the target hidden states used by MTP."""
    decoder = target.get_decoder()
    lm_head = target.get_output_embeddings()
    tokens, hidden = [], []
    cache = None
    ids = prompt_ids
    for _ in range(max_new_tokens):
        out = decoder(input_ids=ids, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        hidden.append(out.last_hidden_state)
        ids = lm_head(out.last_hidden_state[:, -1:, :]).argmax(dim=-1)
        tokens.append(ids.item())
        if tokens[-1] in eos_ids:
            break
    return tokens, torch.cat(hidden, dim=1)


@torch.inference_mode()
def acceptance_on_reference(target, drafter, prompt_ids, tokens, hidden, eos_ids, max_new_tokens, depth):
    """Replay the serial greedy verifier using the shared, immutable target trajectory."""
    cache = DynamicCache(config=drafter.config)
    seq = torch.cat((prompt_ids, prompt_ids.new_tensor([tokens])), dim=1)
    stats = MTPStats()
    emitted = 1  # The first token comes directly from the prompt prefill.
    while emitted < len(tokens):
        count = min(depth, max_new_tokens - emitted - 1)
        if count == 0:
            break  # Final target-only token is outside the MTP rounds.
        end = prompt_ids.shape[1] + emitted - 1
        start = cache.get_seq_length()
        proposals = propose(target, drafter, seq[:, start+1:end+1], hidden[:, start:end], cache, count, eos_ids)
        proposals = proposals[0].tolist()
        accepted = 0
        for a, b in zip(proposals, tokens[emitted:]):
            if a != b:
                break
            accepted += 1
        # The extra token is either a target correction or a bonus. No bonus after EOS.
        advance = min(accepted + 1, len(tokens) - emitted)
        stats.rounds += 1
        stats.drafted += len(proposals)
        stats.accepted += accepted
        stats.emitted += advance
        stats.accepted_lengths[accepted] += 1
        emitted += advance
    return stats


def metrics(stats):
    return {
        **asdict(stats),
        'accepted_lengths': dict(sorted(stats.accepted_lengths.items())),
        'acceptance_rate': stats.accepted / stats.drafted if stats.drafted else None,
        'mean_accepted_length': stats.accepted / stats.rounds if stats.rounds else None,
        'mean_emitted_length': stats.emitted / stats.rounds if stats.rounds else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=ARCHIVE)
    parser.add_argument('--model-dir', type=Path, default=DEFAULT_MODEL)
    parser.add_argument('--quantized-dir', type=Path, help='Load the target from an MLP-INT8 checkpoint; --model-dir supplies BF16 MTP weights')
    parser.add_argument('--device', default='cuda', choices=('cuda', 'cpu'))
    parser.add_argument('--count', type=int, default=20, choices=range(1, 1320), metavar='N')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max-new-tokens', type=int, default=128)
    parser.add_argument('--lengths', type=int, nargs='+', help='Output-length budgets (defaults to --max-new-tokens)')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    lengths = sorted(set(args.lengths or [args.max_new_tokens]))
    if min(lengths) < 1:
        parser.error('All output lengths must be positive')
    if args.device == 'cuda' and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        parser.error('CUDA BF16 not available; choose --device cpu')
    if args.output.exists():
        parser.error(f'Output already exists: {args.output}')

    questions = list(load_questions(args.archive, args.count, args.seed))
    tokenizer_dir = args.quantized_dir or args.model_dir
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    if args.quantized_dir:
        manifest = json.loads((args.quantized_dir / 'quantization_manifest.json').read_text())
        method = manifest.get('method')
        if method == 'smoothquant_dynamic_w8a8':
            target = load_w8a8_text_model(args.quantized_dir, args.device)
        elif method == 'groupwise_asymmetric_w4a16':
            target = load_w4a16_text_model(args.quantized_dir, args.device)
            cached = enable_w4a16_cache(target)
            print(f'Cached {cached} dequantized W4A16 weights for numerically identical fast evaluation', flush=True)
        else:
            target = load_quantized_text_model(args.quantized_dir, args.device)
            cached = enable_weight_cache(target)
            print(f'Cached {cached} dequantized W8A16 weights for numerically identical fast evaluation', flush=True)
        target_precision = manifest.get('precision', manifest.get('method'))
        target_path = args.quantized_dir.resolve()
        mtp_path = args.model_dir.resolve()
    else:
        config = AutoConfig.from_pretrained(args.model_dir, local_files_only=True).get_text_config()
        target, info = Qwen3_5ForCausalLM.from_pretrained(
            args.model_dir, config=config, dtype=torch.bfloat16, attn_implementation='sdpa',
            local_files_only=True, use_safetensors=True, output_loading_info=True,
        )
        if info['missing_keys'] or info['mismatched_keys']:
            raise RuntimeError(f'Incomplete language model: {info}')
        target = target.eval().to(args.device)
        target_precision = 'BF16'
        target_path = args.model_dir.resolve()
        mtp_path = args.model_dir.resolve()
    drafter = Qwen35MTP(target, mtp_path)
    eos = target.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos or [])
    if tokenizer.eos_token_id is not None:
        eos_ids.add(tokenizer.eos_token_id)

    totals = {(k, length): MTPStats() for length in lengths for k in DEPTHS}
    stops = 0
    output_tokens = 0
    trajectory_tokens = max(lengths)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8', buffering=1) as output:
        def write(record):
            output.write(json.dumps(record, ensure_ascii=False) + '\n')

        write({'kind': 'config', 'model': str(target_path), 'target_precision': target_precision,
               'mtp_model_dir': str(mtp_path), 'archive': str(args.archive.resolve()),
               'archive_member': MEMBER, 'sample_ids': [i for i, _, _ in questions], 'seed': args.seed,
               'max_new_tokens': trajectory_tokens, 'lengths': lengths, 'dtype': 'bf16', 'device': args.device,
               'prompt_format': 'zero-shot', 'thinking': False, 'sampling': 'greedy',
               'verifier': 'serial greedy replay', 'depths': DEPTHS})
        for n, (index, question, answer) in enumerate(questions, 1):
            prompt = f'{question}\n{INSTRUCTION}'
            ids = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}],
                add_generation_prompt=True, enable_thinking=False, tokenize=True,
                return_dict=True, return_tensors='pt')['input_ids'].to(args.device)
            tokens, hidden = reference_trajectory(target, ids, eos_ids, trajectory_tokens)
            eos_reached = tokens[-1] in eos_ids
            stops += eos_reached
            output_tokens += len(tokens)
            results = {str(length): {} for length in lengths}
            for length in lengths:
                for k in DEPTHS:
                    stats = acceptance_on_reference(target, drafter, ids, tokens, hidden, eos_ids, length, k)
                    if n == 1:
                        check = run_mtp(target, drafter, ids, eos_ids, length, k, 'serial')
                        if check.token_ids != tokens[:length] or check.mtp != stats:
                            raise RuntimeError(f'Replay did not match the online serial verifier at depth {k}, length {length}')
                    totals[(k, length)].add(stats)
                    results[str(length)][f'1+{k}'] = metrics(stats)
            write({'kind': 'sample', 'index': index, 'question': question, 'reference_answer': answer,
                   'input_tokens': ids.shape[1], 'output_tokens': len(tokens), 'eos': eos_reached,
                   'reply': tokenizer.decode(tokens, skip_special_tokens=True), 'results': results})
            summary = ' | '.join(
                f'{length}: ' + ', '.join(f'{k} {v["accepted"]}/{v["drafted"]}' for k, v in results[str(length)].items())
                for length in lengths
            )
            print(f'{n}/{len(questions)} GSM8K test[{index}] output={len(tokens)} | {summary}', flush=True)
        summary = {'kind': 'summary', 'samples': len(questions), 'eos_samples': stops,
                   'output_tokens': output_tokens, 'online_serial_check': 'first sample; all lengths and depths matched',
                   'results': {str(length): {f'1+{k}': metrics(totals[(k, length)]) for k in DEPTHS} for length in lengths}}
        write(summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
