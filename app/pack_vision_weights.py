"""Pack the frozen Qwen3.5 image tower for the board's native projections."""

import argparse
from pathlib import Path

import numpy as np
import torch

from export_vision import ImageTower, load_tower
from media import VISION_SIZE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    with torch.no_grad():
        tower = load_tower(args.model)
        image = ImageTower(tower, VISION_SIZE)
        p = {"cos": image.cos.numpy(), "sin": image.sin.numpy()}
        norms = {
            "norm1_weight": lambda b: b.norm1.weight, "norm1_bias": lambda b: b.norm1.bias,
            "norm2_weight": lambda b: b.norm2.weight, "norm2_bias": lambda b: b.norm2.bias,
            "qkv_bias": lambda b: b.attn.qkv.bias, "proj_bias": lambda b: b.attn.proj.bias,
            "fc1_bias": lambda b: b.mlp.linear_fc1.bias, "fc2_bias": lambda b: b.mlp.linear_fc2.bias,
        }
        for name, get in norms.items():
            p[name] = torch.stack([get(block) for block in tower.blocks]).numpy()
        p.update(merge_weight=tower.merger.norm.weight.numpy(), merge_bias=tower.merger.norm.bias.numpy(),
                 merge_fc1_bias=tower.merger.linear_fc1.bias.numpy(), merge_fc2_bias=tower.merger.linear_fc2.bias.numpy())
        np.savez(args.output / "parameters.npz", **p)
        with (args.output / "weights.bf16").open("wb") as output:
            for block in tower.blocks:
                for projection in (block.attn.qkv, block.attn.proj, block.mlp.linear_fc1, block.mlp.linear_fc2):
                    projection.weight.to(torch.bfloat16).view(torch.uint16).numpy().tofile(output)
            for projection in (tower.merger.linear_fc1, tower.merger.linear_fc2):
                projection.weight.to(torch.bfloat16).view(torch.uint16).numpy().tofile(output)


if __name__ == "__main__":
    main()
