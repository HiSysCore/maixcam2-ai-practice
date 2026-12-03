"""Export the frozen Qwen3.5-2B image tower for a fixed single-frame AXModel."""

import argparse
import io
import json
from pathlib import Path
import tarfile

import numpy as np
from safetensors import safe_open
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5VisionModel, get_vision_interpolation_indices_and_weights, get_vision_position_ids,
)

from media import VISION_SIZE, image_pixels


def load_tower(model_dir):
    config = AutoConfig.from_pretrained(model_dir, local_files_only=True).vision_config
    config._attn_implementation = "eager"
    model = Qwen3_5VisionModel(config).eval()
    index = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    prefix = "model.visual."
    parameters = {}
    for file in sorted({file for key, file in index.items() if key.startswith(prefix)}):
        with safe_open(model_dir / file, framework="pt") as shard:
            for key in shard.keys():
                if key.startswith(prefix):
                    parameters[key.removeprefix(prefix)] = shard.get_tensor(key)
        model.load_state_dict(parameters, strict=True)
    return model


class ImageTower(nn.Module):
    def __init__(self, tower, size, patch_only=False):
        super().__init__()
        self.tower = tower
        config = tower.config
        self.patch = config.patch_size
        self.merge = config.spatial_merge_size
        self.dim = config.hidden_size
        self.side = size // self.patch // self.merge
        self.patch_only = patch_only
        grid = torch.tensor([[1, self.side * self.merge, self.side * self.merge]])
        indices, weights = get_vision_interpolation_indices_and_weights(
            grid, num_grid_per_side=tower.num_grid_per_side, mode=tower.interpolation_mode,
            align_corners=tower.interpolation_align_corners, spatial_merge_size=self.merge, kwargs={},
        )
        position = (tower.pos_embed(indices) * weights[:, :, None]).sum(1)
        ids = get_vision_position_ids(grid, self.merge, kwargs={})
        cos, sin = tower.rotary_pos_emb(position, ids)
        self.register_buffer("position", position)
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)
        self.register_buffer("lengths", torch.tensor([0, position.shape[0]], dtype=torch.int32))
        # A still image repeats the same patch in both temporal slots.
        self.register_buffer("patch_weight", tower.patch_embed.proj.weight.sum(dim=2))

    def forward(self, image):
        hidden = F.conv2d(image, self.patch_weight, self.tower.patch_embed.proj.bias, stride=self.patch)
        hidden = (hidden.reshape(self.dim, self.side, self.merge, self.side, self.merge)
                  .permute(1, 3, 2, 4, 0).reshape(-1, self.dim))
        hidden = hidden + self.position
        if self.patch_only:
            return hidden
        for block in self.tower.blocks:
            hidden = block(hidden, self.lengths, position_embeddings=(self.cos, self.sin))
        return self.tower.merger(hidden)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True, help="JSONL with image paths relative to the JSONL")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", type=int, default=VISION_SIZE)
    parser.add_argument("--patch-only", action="store_true", help="export the verified patch projection for the app")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    rows = [json.loads(line) for line in args.images.read_text().splitlines()]
    paths = list(dict.fromkeys(args.images.parent / row["image"] for row in rows))
    indices = np.linspace(0, len(paths) - 1, min(len(paths), 32), dtype=int)
    samples = [image_pixels(paths[i], args.size) for i in indices]

    with tarfile.open(args.output / "calibration.tar", "w") as tar:
        for i, sample in enumerate(samples):
            stream = io.BytesIO()
            np.save(stream, sample)
            info = tarfile.TarInfo(f"{i:03d}.npy")
            info.size = stream.tell()
            stream.seek(0)
            tar.addfile(info, stream)

    with torch.no_grad():
        tower = load_tower(args.model)
        if args.size % (tower.patch_size * tower.spatial_merge_size):
            raise ValueError("Image dimensions must be divisible by patch size times merge size")
        static = ImageTower(tower, args.size, args.patch_only).eval()
        sample = torch.from_numpy(samples[0])
        patch = static.patch
        merge = static.merge
        side = static.side
        patches = (sample.reshape(3, side, merge, patch, side, merge, patch)
                   .permute(1, 4, 2, 5, 0, 3, 6).unsqueeze(5)
                   .expand(-1, -1, -1, -1, -1, tower.config.temporal_patch_size, -1, -1)
                   .reshape(side * side * merge * merge, -1))
        grid = torch.tensor([[1, side * merge, side * merge]])
        expected = (tower.patch_embed(patches) + static.position if args.patch_only
                    else tower(patches, grid_thw=grid).pooler_output)
        actual = static(sample)
        torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-3)
        print(f"Vision parity {tuple(actual.shape)}, max abs error {(actual-expected).abs().max():.6g}", flush=True)
        np.save(args.output / "reference-input.npy", samples[0])
        np.save(args.output / "reference-output.npy", expected.numpy())
        name = "patch.onnx" if args.patch_only else "vision.onnx"
        torch.onnx.export(static, (sample,), args.output / name, input_names=["image"],
                          output_names=["embeddings"], opset_version=17, dynamo=False)


if __name__ == "__main__":
    main()
