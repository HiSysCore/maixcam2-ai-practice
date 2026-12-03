"""Check the native-QAT decoder on held-out prefixes and collect vocabulary calibration states."""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys

from safetensors.torch import load_file
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoTokenizer

from qat_mlp import load_cases, make_input, quant_activation


def unpack(packed):
    q = torch.empty((packed.shape[0], 2 * packed.shape[1]), dtype=torch.int8, device=packed.device)
    q[:, ::2] = packed & 15
    q[:, 1::2] = packed >> 4
    q[q >= 8] -= 16
    return q


def fit_rows(weight, factors=(1.0, .96, .92, .88, .84, .80, .76, .72)):
    """Same symmetric per-output least-squares search used by the compiler."""
    q = torch.empty(weight.shape, dtype=torch.int8, device=weight.device)
    s = torch.empty(weight.shape[0], dtype=torch.float32, device=weight.device)
    for first in range(0, len(weight), 768):
        block = weight[first:first+768].float()
        end = first + len(block)
        first_scale = (block.abs().amax(-1, keepdim=True)/7).clamp_min_(1e-10)
        best = torch.full((len(block),), torch.inf, device=weight.device)
        for factor in factors:
            codes = (block/(first_scale*factor)).round().clamp_(-7,7)
            scale = ((codes*block).sum(-1)/(codes.square().sum(-1).clamp_min(1))).clamp_min_(1e-10)
            error = (block - codes * scale[:, None]).square().sum(-1)
            take = error < best
            best = torch.where(take, error, best)
            q[first:end][take] = codes[take].to(torch.int8)
            s[first:end][take] = scale[take]
    return q, s


class NativeMLP(nn.Module):
    def __init__(self, payload, act_group):
        super().__init__()
        for name in ("gate_proj", "up_proj", "down_proj"):
            decoded = (unpack(payload[f"{name}.packed"]).float()*payload[f"{name}.scale"][:,None]).bfloat16()
            self.register_buffer(name, decoded, persistent=False)
        self.register_buffer("divisor", payload["norm_divisor"], persistent=False)
        self.register_buffer("clips", payload["activation_clips"], persistent=False)
        self.act_group = act_group
        self.a4 = False

    def forward(self, x):
        x = (x.float() / self.divisor).bfloat16()
        if self.a4:
            x = quant_activation(x, self.act_group, self.clips[0])
        product = F.silu(F.linear(x, self.gate_proj)) * F.linear(x, self.up_proj)
        if self.a4:
            product = quant_activation(product, self.act_group, self.clips[1])
        return F.linear(product,self.down_proj)


def apply_mlp(model, path, device):
    config = json.loads((path/"config.json").read_text())
    for i, layer in enumerate(model.get_decoder().layers):
        payload = load_file(str(path / "mlp" / f"layer-{i:02}.safetensors"), device=device)
        layer.mlp = NativeMLP(payload, config["activation_group_size"])


def apply_attention(model):
    for layer in model.get_decoder().layers:
        attn = layer.linear_attn if hasattr(layer, "linear_attn") else layer.self_attn
        for op in attn.modules():
            if isinstance(op, nn.Linear) and min(op.weight.shape) >= 128:
                q,s = fit_rows(op.weight.detach())
                op.weight = nn.Parameter((q.float()*s[:,None]).bfloat16(), requires_grad=False)


def evaluate(model, tokenizer, examples, payload, device):
    out = []
    for i in examples:
        ids, length = make_input(tokenizer, *payload[i], device)
        x = model.get_decoder()(input_ids=ids, use_cache=False).last_hidden_state[0]
        positions = [length - 1, length + 7, length + 39, ids.shape[-1] - 1]
        out.append(model.get_output_embeddings()(x[positions]).float().cpu())
    return torch.cat(out)


def metrics(value, reference):
    match = value.argmax(-1) == reference.argmax(-1)
    error = torch.linalg.vector_norm(value-reference,dim=-1)/torch.linalg.vector_norm(reference,dim=-1)
    return {"top1_matches": int(match.sum()), "states":match.numel(), "mean_logit_l2":float(error.mean())}


def head_bank(model, tokenizer, cases, payload, args):
    from qwen35_mtp import Qwen35MTP
    from qwen35_w4a16 import enable_weight_cache

    draft = Qwen35MTP(model, args.draft)
    enable_weight_cache(draft)
    output = {}
    decoder = model.get_decoder()
    for split in ("train", "heldout"):
        true_hidden, draft_hidden = [], []
        for index in cases[split]:
            ids, length = make_input(tokenizer,*payload[index],args.device)
            hidden = decoder(input_ids=ids, use_cache=False).last_hidden_state
            positions = torch.arange(1,ids.shape[-1],device=ids.device)[None]
            d = draft.hidden_states(model, ids[:,1:], hidden[:,:-1], positions, None)
            selected = torch.linspace(max(0,length-5),ids.shape[-1]-2,24,device=ids.device).long()
            true_hidden.append(hidden[0,selected].cpu())
            draft_hidden.append(draft.norm(d[0,selected]).cpu())
        output[f"{split}_main"] = torch.cat(true_hidden)
        output[f"{split}_draft"] = torch.cat(draft_hidden)
    torch.save(output,args.head_bank)
    print('Saved vocabulary calibration states', {k:len(v) for k,v in output.items()}, flush=True)


@torch.inference_mode()
def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("experiments",type=Path)
    parser.add_argument("qat",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--head-bank",type=Path)
    parser.add_argument("--draft",type=Path)
    args=parser.parse_args()
    torch.set_num_threads(4)
    sys.path.insert(0,str(args.experiments.resolve()))
    from qwen35_w4a16 import enable_weight_cache,load_w4a16_text_model

    cfg=json.loads((args.qat/"config.json").read_text())
    roles=cfg["cases"]
    cases,payload=load_cases(args.experiments,*(len(roles[k]) for k in ("train", "validation", "heldout")))
    assert roles==cases
    tokenizer=AutoTokenizer.from_pretrained(args.checkpoint,local_files_only=True)
    model=load_w4a16_text_model(args.checkpoint,args.device)
    enable_weight_cache(model)
    heldout=cases["heldout"]
    reference=evaluate(model,tokenizer,heldout,payload,args.device)
    apply_mlp(model,args.qat,args.device)
    result={"heldout_questions":heldout}
    result["qat_mlp_w4a16"]=metrics(evaluate(model,tokenizer,heldout,payload,args.device),reference)
    print('qat mlp',result["qat_mlp_w4a16"],flush=True)
    apply_attention(model)
    result["all_linear_w4a16"]=metrics(evaluate(model,tokenizer,heldout,payload,args.device),reference)
    print('all W4',result["all_linear_w4a16"],flush=True)
    for layer in model.get_decoder().layers:
        layer.mlp.a4=True
    result["all_linear_w4_mlp_a4"]=metrics(evaluate(model,tokenizer,heldout,payload,args.device),reference)
    print('W4 MLP A4',result["all_linear_w4_mlp_a4"],flush=True)
    args.output.write_text(json.dumps(result,indent=2)+"\n")
    if args.head_bank:
        if not args.draft:
            parser.error("--head-bank requires --draft")
        for layer in model.get_decoder().layers:
            layer.mlp.a4=False
        head_bank(model,tokenizer,cases,payload,args)


if __name__ == "__main__":
    main()
