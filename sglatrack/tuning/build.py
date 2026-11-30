"""Compile batch-one fixed-tail candidates using the original checkpoint and crop geometry."""

import argparse
from pathlib import Path

import numpy as np
import torch
from rknn.api import RKNN
from torch import nn
from torch.nn import functional as F

from nanotrack.backend import checked
from nanotrack.data import digest, write_json
from sglatrack.export import ROOT, export, load_model
from sglatrack.tuning.patches import pack_pixels

# Template and search widths in original 16-pixel patches. Keep the original sampling scale.
CONFIGS = [
    (16, 8, False),
    (16, 8, True),
    (14, 8, False),
    (14, 6, False),
    (12, 6, False),
    (12, 6, True),
    (12, 4, False),
    (10, 6, False),
    (10, 4, True),
    (8, 4, False),
    (10, 6, True),
    (8, 4, True),
    (8, 6, False),
    (8, 6, True),
    (8, 8, True),
    (6, 6, True),
    (12, 6, True),  # c17 skips shared block 4
    (12, 6, True),  # c18 skips shared block 5
    (12, 6, True),  # c19 skips shared blocks 3 and 5
    (12, 4, False),  # c20 tests compact output without the compiler's output Pad
    (10, 6, True),  # c21 compact output
    (12, 6, False),  # c22 compact FP16 control for c05
    (12, 6, True),  # c23 compact INT8 control for c06
    (10, 8, True),  # c24 restores the full template grid
]
PACK_FACTORS = {25: 4, 26: 16}
CONFIGS.extend([(12, 6, True)] * len(PACK_FACTORS))
SKIPPED_BLOCKS = {17: (4,), 18: (5,), 19: (3, 5)}
COMPACT_OUTPUT = set(range(13, len(CONFIGS) + 1))


class Fused(nn.Module):
    def __init__(self, model, search, template, index):
        super().__init__()
        self.model = model
        self.search = search
        self.template = template
        self.factor = PACK_FACTORS.get(index, 1)
        if self.factor > 1:
            proj = model.backbone.patch_embed.proj
            f = self.factor
            k = 16 // f
            self.packed_weight = nn.Parameter(
                proj.weight.reshape(192, 3, k, f, k, f)
                .permute(0, 1, 3, 5, 2, 4)
                .reshape(192, 3 * f * f, k, k)
            )
        self.skip = SKIPPED_BLOCKS.get(index, ())
        self.compact = index in COMPACT_OUTPUT

    def embed(self, image, position, width, full):
        margin = (full - width) // 2
        end = margin + width
        embed = self.model.backbone.patch_embed
        if self.factor > 1:
            projected = F.conv2d(
                image, self.packed_weight, embed.proj.bias, stride=16 // self.factor
            )
            tokens = embed.norm(projected.flatten(2).transpose(1, 2))
        else:
            tokens = embed(image[:, :, margin * 16 : end * 16, margin * 16 : end * 16])
        pos = position.reshape(1, full, full, 192)[:, margin:end, margin:end]
        return tokens + pos.reshape(1, width * width, 192)

    def forward(self, template, search):
        b = self.model.backbone
        z = self.embed(template, b.pos_embed_z, self.template, 8)
        x = self.embed(search, b.pos_embed_x, self.search, 16)
        tokens = torch.cat((z, x), 1)
        for index, block in enumerate(b.blocks[:6]):
            if index not in self.skip:
                tokens = block(tokens)
        # Tail 2 was the winner for every one of the 48 calibration pairs.
        features = b.norm(b.blocks[8](tokens))[:, -(self.search**2) :]
        maps = self.model.box_head.get_score_map(
            features.transpose(1, 2).reshape(1, 192, self.search, self.search)
        )
        if self.compact:
            return maps
        pad = (16 - self.search) // 2
        return tuple(F.pad(value, (pad,) * 4) for value in maps) if pad else maps


def build(index, output):
    search, template, int8 = CONFIGS[index - 1]
    dest = output / f"c{index:02}"
    dest.mkdir(parents=True, exist_ok=True)
    model = Fused(load_model(ROOT), search, template, index).eval()
    paths = (ROOT / "calibration/router.txt").read_text().splitlines()[0].split()
    inputs = tuple(torch.from_numpy(np.load(path)) for path in paths)
    dataset = ROOT / "calibration/router.txt"
    if index in PACK_FACTORS:
        factor = PACK_FACTORS[index]
        packed = dest / "calibration"
        packed.mkdir(exist_ok=True)
        lines = []
        for i, line in enumerate(dataset.read_text().splitlines()):
            pair = []
            for j, (path, width) in enumerate(
                zip(line.split(), (template, search), strict=True)
            ):
                out = packed / f"{i}-{j}.npy"
                np.save(out, pack_pixels(np.load(path), width, factor))
                pair.append(str(out.resolve()))
            lines.append(" ".join(pair))
        dataset = packed / "pairs.txt"
        dataset.write_text("\n".join(lines) + "\n")
        original_inputs = inputs
        inputs = tuple(torch.from_numpy(np.load(path)) for path in lines[0].split())
        with torch.no_grad():
            reference = Fused(model.model, search, template, 23).eval()(
                *original_inputs
            )
            for a, b in zip(reference, model(*inputs), strict=True):
                torch.testing.assert_close(a, b, atol=3e-4, rtol=3e-4)
    with torch.no_grad():
        export(
            model,
            inputs,
            dest / "tracker.onnx",
            ["template", "search"],
            ["score", "size", "offset"],
        )
    compiler = RKNN(verbose=True)
    try:
        checked(
            compiler.config(
                target_platform="rk3588",
                optimization_level=3,
                quantized_method="channel",
                quantized_algorithm="normal",
            ),
            "configure",
        )
        checked(compiler.load_onnx(model=str(dest / "tracker.onnx")), "import")
        checked(
            compiler.build(
                do_quantization=int8,
                dataset=str(dataset) if int8 else None,
            ),
            "build",
        )
        checked(compiler.export_rknn(str(dest / "tracker.rknn")), "export")
    finally:
        compiler.release()
    write_json(
        dest / "model.json",
        {
            "search": search,
            "template": template,
            "int8": int8,
            "sha256": digest(dest / "tracker.rknn"),
            "pack_factor": PACK_FACTORS.get(index, 1),
            "output_width": search if index in COMPACT_OUTPUT else 16,
            "skipped_blocks": list(SKIPPED_BLOCKS.get(index, ())),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=int, choices=range(1, len(CONFIGS) + 1))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.index, args.output)
