"""Multi-step MTP decoding for the dense Qwen3.5 text checkpoint."""

import copy
import json
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn
from transformers.cache_utils import DynamicCache, LinearAttentionCacheLayerMixin
from transformers.masking_utils import create_causal_mask
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5RMSNorm


def load_mtp_weights(model_dir):
    """Load the draft's tensors from a Qwen checkpoint or a separate draft package."""
    index = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    shards = {}
    for name, shard in index.items():
        if name.startswith("mtp."):
            shards.setdefault(shard, []).append(name)
    state = {}
    for shard, names in shards.items():
        with safe_open(model_dir / shard, framework="pt", device="cpu") as weights:
            for name in names:
                state[name.removeprefix("mtp.")] = weights.get_tensor(name)
    return state


@dataclass
class MTPStats:
    rounds: int = 0
    drafted: int = 0
    accepted: int = 0
    emitted: int = 0
    accepted_lengths: Counter = field(default_factory=Counter)

    def add(self, other):
        self.rounds += other.rounds
        self.drafted += other.drafted
        self.accepted += other.accepted
        self.emitted += other.emitted
        self.accepted_lengths.update(other.accepted_lengths)


@dataclass
class Result:
    token_ids: list[int]
    ttft_ms: float
    tpot_ms: float | None
    mtp: MTPStats | None = None


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class Qwen35MTP(nn.Module):
    """The checkpoint's one full-attention MTP block, sharing the target embeddings and LM head."""

    def __init__(self, target, model_dir):
        super().__init__()
        model_dir = Path(model_dir)
        config = copy.deepcopy(target.config)
        if getattr(config, "mtp_num_hidden_layers", None) != 1 or getattr(
            config, "mtp_use_dedicated_embeddings", False
        ):
            raise ValueError("Expected a single MTP layer with shared embeddings")
        config.layer_types = ["full_attention"]
        config.num_hidden_layers = 1
        self.config = config
        self.layers = nn.ModuleList([Qwen3_5DecoderLayer(config, 0)])
        self.fc = nn.Linear(config.hidden_size * 2, config.hidden_size, bias=False)
        self.pre_fc_norm_embedding = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.pre_fc_norm_hidden = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.norm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        packed_manifest = model_dir / "mtp_quantization.json"
        if packed_manifest.is_file():
            from qwen35_w4a16 import W4A16Linear

            packed = json.loads(packed_manifest.read_text())
            if packed["method"] != "groupwise_asymmetric_w4a16" or target.dtype != torch.bfloat16:
                raise ValueError("This packed MTP format uses asymmetric INT4 weights with BF16 activations")
            for name in packed["projections"]:
                linear = self.get_submodule(name)
                if not isinstance(linear, nn.Linear) or linear.bias is not None:
                    raise ValueError(f"Unexpected MTP projection {name}")
                self.set_submodule(name, W4A16Linear(linear.in_features, linear.out_features, packed["group_size"]))
        self.load_state_dict(load_mtp_weights(model_dir), strict=True, assign=True)
        # The packed format stores its group scales in FP32.
        dtype = None if packed_manifest.is_file() else target.dtype
        self.to(device=target.device, dtype=dtype).eval()

    def hidden_states(self, target, shifted_ids, previous_hidden, positions, cache, attention_mask=None):
        embeds = target.get_input_embeddings()(shifted_ids)
        hidden = self.fc(torch.cat((self.pre_fc_norm_embedding(embeds), self.pre_fc_norm_hidden(previous_hidden)), dim=-1))
        mask = create_causal_mask(self.config, hidden, attention_mask, cache, positions)
        return self.layers[0](
            hidden,
            position_embeddings=target.get_decoder().rotary_emb(hidden, positions),
            attention_mask=mask,
            position_ids=positions,
            past_key_values=cache,
        )

    def forward(self, target, shifted_ids, previous_hidden, cache):
        # The MTP token stream is shifted +1 relative to the target hidden states.
        # Its first position is 1, while the first target position is 0.
        positions = torch.arange(shifted_ids.shape[1], device=shifted_ids.device)[None, :] + cache.get_seq_length() + 1
        hidden = self.hidden_states(target, shifted_ids, previous_hidden, positions, cache)
        last_hidden = self.norm(hidden[:, -1:, :])
        logits = target.get_output_embeddings()(last_hidden)
        return logits.argmax(dim=-1), last_hidden



def propose(target, drafter, shifted_ids, previous_hidden, draft_cache, count, eos_ids):
    """Roll the same trained MTP layer forward autoregressively."""
    drafts = []
    for _ in range(count):
        shifted_ids, previous_hidden = drafter(target, shifted_ids, previous_hidden, draft_cache)
        drafts.append(shifted_ids)
        if shifted_ids.item() in eos_ids:
            break
    # Only the first forward used the target's actual hidden states. Discard
    # later provisional KV entries; rebuild them with target states next round.
    if len(drafts) > 1:
        draft_cache.crop(1 - len(drafts))
    return torch.cat(drafts, dim=1)


def verify_serial(decoder, lm_head, cache, anchor, draft_ids, eos_ids):
    """Greedy reference: never put an unverified token in the target cache."""
    hidden = []
    emitted = []
    accepted = 0
    # In the final iteration there is no draft, only the target bonus token.
    for draft_id in [*draft_ids, None]:
        out = decoder(input_ids=anchor, past_key_values=cache, use_cache=True)
        hidden.append(out.last_hidden_state)
        anchor = lm_head(out.last_hidden_state).argmax(dim=-1)
        token_id = anchor.item()
        emitted.append(token_id)
        if token_id != draft_id:
            break
        accepted += 1
        if token_id in eos_ids:
            break
    return emitted, accepted, anchor, torch.cat(hidden, dim=1)


def verify_block(decoder, lm_head, cache, anchor, drafts, draft_ids, eos_ids):
    """Verify all draft logits and compute the possible bonus in one forward."""
    linear_states = [
        (layer, layer.conv_states[0].clone(), layer.recurrent_states[0].clone())
        for layer in cache.layers
        if isinstance(layer, LinearAttentionCacheLayerMixin)
    ]
    block = torch.cat((anchor, drafts), dim=1)
    out = decoder(input_ids=block, past_key_values=cache, use_cache=True)
    predicted = lm_head(out.last_hidden_state).argmax(dim=-1)
    target_ids = predicted[0].tolist()
    accepted = 0
    for draft_id, correct in zip(draft_ids, target_ids):
        if draft_id != correct:
            break
        accepted += 1
        if correct in eos_ids:
            # EOS consumes the last accepted draft; there is no bonus.
            return target_ids[:accepted], accepted, predicted[:, accepted - 1 : accepted], None

    emitted = target_ids[: accepted + 1]
    next_anchor = predicted[:, accepted : accepted + 1]
    hidden = out.last_hidden_state
    if accepted < len(draft_ids) and emitted[-1] not in eos_ids:
        # KV can be cropped, but the recurrent state cannot. Restore and replay
        # only [old anchor, accepted drafts]; the correction is the new anchor.
        for layer in cache.layers:
            if not isinstance(layer, LinearAttentionCacheLayerMixin):
                layer.crop(-block.shape[1])
        for layer, conv, recurrent in linear_states:
            layer.conv_states[0].copy_(conv)
            layer.recurrent_states[0].copy_(recurrent)
        replay = decoder(input_ids=block[:, : accepted + 1], past_key_values=cache, use_cache=True)
        hidden = replay.last_hidden_state
    return emitted, accepted, next_anchor, hidden


@torch.inference_mode()
def run_mtp(target, drafter, prompt_ids, eos_ids, max_new_tokens, num_drafts=1, verifier="serial"):
    """Greedy speculative decoding with serial or single-forward verification."""
    decoder = target.get_decoder()
    lm_head = target.get_output_embeddings()
    draft_cache = DynamicCache(config=drafter.config)
    stats = MTPStats()

    synchronize(prompt_ids.device)
    start = time.perf_counter()
    out = decoder(input_ids=prompt_ids, use_cache=True)
    cache = out.past_key_values
    previous_hidden = out.last_hidden_state
    anchor = lm_head(previous_hidden[:, -1:, :]).argmax(dim=-1)
    tokens = [anchor.item()]
    first = last = time.perf_counter()
    shifted_ids = torch.cat((prompt_ids[:, 1:], anchor), dim=1)

    while len(tokens) < max_new_tokens and tokens[-1] not in eos_ids:
        # Reserve space for the target correction or bonus when generating drafts.
        count = min(num_drafts, max_new_tokens - len(tokens) - 1)
        if not count:
            out = target(input_ids=anchor, past_key_values=cache, use_cache=True, logits_to_keep=1)
            tokens.append(out.logits[:, -1, :].argmax().item())
            last = time.perf_counter()
            break

        drafts = propose(target, drafter, shifted_ids, previous_hidden, draft_cache, count, eos_ids)
        draft_ids = drafts[0].tolist()
        if verifier == "serial":
            emitted, accepted, anchor, previous_hidden = verify_serial(
                decoder, lm_head, cache, anchor, draft_ids, eos_ids
            )
        else:
            emitted, accepted, anchor, previous_hidden = verify_block(
                decoder, lm_head, cache, anchor, drafts, draft_ids, eos_ids
            )
        tokens.extend(emitted)
        last = time.perf_counter()
        stats.rounds += 1
        stats.drafted += len(draft_ids)
        stats.accepted += accepted
        stats.emitted += len(emitted)
        stats.accepted_lengths[accepted] += 1
        if tokens[-1] not in eos_ids and len(tokens) < max_new_tokens:
            shifted_ids = torch.cat((drafts[:, :accepted], anchor), dim=1)

    ttft_ms = (first - start) * 1_000
    tpot_ms = (last - first) * 1_000 / (len(tokens) - 1) if len(tokens) > 1 else None
    return Result(tokens, ttft_ms, tpot_ms, stats)
