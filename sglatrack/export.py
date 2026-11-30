"""Export the authors' DeiT checkpoint as a router and six selectable tails."""
import argparse
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch import nn

from nanotrack.data import digest

ROOT = Path("artifacts/sglatrack")
SHA256 = "88447c7724704edaf03488f519d3e300385fef05c2f1fac02fe22f7941cf334e"


class Router(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, template, search):
        b = self.backbone
        z = b.patch_embed(template) + b.pos_embed_z
        x = b.patch_embed(search) + b.pos_embed_x
        tokens = torch.cat((z, x), dim=1)
        for block in b.blocks[:6]:
            tokens = block(tokens)
        return tokens.unsqueeze(1), b.MLP(tokens[:, :, 0])


class Tail(nn.Module):
    def __init__(self, model, index):
        super().__init__()
        self.block = model.backbone.blocks[index]
        self.norm = model.backbone.norm
        self.head = model.box_head

    def forward(self, tokens):
        x = self.norm(self.block(tokens.squeeze(1)))[:, -256:]
        return self.head.get_score_map(x.transpose(1, 2).reshape(1, 192, 16, 16))


def export(module, inputs, path, names, outputs):
    inputs = inputs if isinstance(inputs, tuple) else (inputs,)
    torch.onnx.export(module.eval(), inputs, path, opset_version=17,
                      input_names=names, output_names=outputs)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    actual = session.run(outputs, {key: value.numpy() for key, value in zip(names, inputs)})
    for value, expected in zip(actual, module(*inputs), strict=True):
        np.testing.assert_allclose(value, expected.numpy(), atol=2e-4, rtol=2e-4)


def load_model(root):
    source = root / "upstream"
    checkpoint = root / "sglatrack_ep0297.pth.tar"
    if digest(checkpoint) != SHA256:
        raise ValueError("Checkpoint does not match the official DeiT epoch 297 file")
    sys.path.insert(0, str(source.resolve()))
    from lib.config.sglatrack.config import cfg, update_config_from_file
    from lib.models.sglatrack import build_sglatrack
    update_config_from_file(str(source / "experiments/sglatrack/deit_distilled.yaml"))
    model = build_sglatrack(cfg, training=False).eval()
    # The legacy checkpoint contains four training metadata classes alongside the weights.
    metadata = [type(name, (), {"__module__": "lib.train.admin." + module}) for module, name in
                (("settings", "Settings"), ("local", "EnvironmentSettings"),
                 ("stats", "StatValue"), ("stats", "AverageMeter"))]
    torch.serialization.add_safe_globals(metadata)
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    model.load_state_dict(state["net"], strict=True)
    for block in model.backbone.blocks:
        block.attn.fused_attn = False

    return model


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    model = load_model(args.root)
    dest = args.root / "onnx"
    dest.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    inputs = (torch.randn(1, 3, 128, 128), torch.randn(1, 3, 256, 256))
    router = Router(model.backbone).eval()
    tokens, scores = router(*inputs)
    original = model(*inputs)
    tails = [Tail(model, index).eval() for index in range(6, 12)]
    names = ["score_map", "size_map", "offset_map"]
    for actual, key in zip(tails[int(scores.argmax())](tokens), names):
        torch.testing.assert_close(actual, original[key])
    export(router, inputs, dest / "router.onnx", ["template", "search"], ["tokens", "routes"])
    for index, tail in enumerate(tails):
        export(tail, tokens, dest / f"tail{index}.onnx", ["tokens"], names)


if __name__ == "__main__":
    main()
