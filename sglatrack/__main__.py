"""Run pretrained SGLATrack-DeiT on the project's UAV123 splits."""
import argparse
import json
from contextlib import ExitStack, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnxruntime as ort

from nanotrack.backend import checked, conversion_report
from nanotrack.data import CAL, DATA, DEV, TEST, compare, evaluate, labels, read_image, visible, write_json
from nanotrack.viewer import PlaybackStopped, playback
from .tracker import Tracker, crop


class Graphs:
    def __init__(self, root, profile, stack, *, export=True):
        self.export = export
        self.root = root
        self.profile = profile
        self.stack = stack
        self.sessions = {}

    def build(self, name):
        path = self.root / "onnx" / f"{name}.onnx"
        if self.profile == "onnx":
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        dest = self.root / "models" / self.profile
        from rknn.api import RKNN
        with conversion_report(dest, name, export=self.export):
            model = RKNN(verbose=self.export)
            self.stack.callback(model.release)
            quantize = self.profile == "int8" or (self.profile == "mixed" and name != "router")
            dataset = self.root / "calibration" / ("router.txt" if name == "router" else "tokens.txt")
            checked(model.config(target_platform="rk3588", optimization_level=3,
                                 quantized_method="channel", quantized_algorithm="normal"), "config")
            checked(model.load_onnx(model=str(path)), f"load {name}")
            checked(model.build(do_quantization=quantize, dataset=str(dataset) if quantize else None), f"build {name}")
            if self.export:
                dest.mkdir(parents=True, exist_ok=True)
                checked(model.export_rknn(str(dest / f"{name}.rknn")), "export")
        checked(model.init_runtime(), "initialize simulator")
        return model

    def run(self, name, *inputs):
        if name not in self.sessions:
            self.sessions[name] = self.build(name)
        session = self.sessions[name]
        if self.profile == "onnx":
            values = session.run(None, {i.name: a for i, a in zip(session.get_inputs(), inputs, strict=True)})
        else:
            values = session.inference(inputs=list(inputs), data_format=["nchw"] * len(inputs))
        if values is None or not all(np.isfinite(a).all() for a in values):
            raise RuntimeError(f"Invalid {name} output")
        return values


def calibrate(root, data, reference):
    dest = (root / "calibration").resolve()
    dest.mkdir(parents=True, exist_ok=True)
    rows, features, pairs = [], [], []
    for seq in CAL:
        truth = labels(data, seq)
        valid = [i for i in range(len(truth)-5) if visible(truth[i]) and visible(truth[i+5])]
        if len(valid) < 16:
            raise ValueError(f"Too few valid calibration pairs in {seq}")
        for slot in np.linspace(0, len(valid)-1, 16, dtype=int):
            i = valid[slot]
            z, _ = crop(read_image(data, seq, i+1), truth[i], 2, 128)
            x, _ = crop(read_image(data, seq, i+6), truth[i], 4, 256)
            tokens, _ = reference.run("router", z, x)
            paths = [dest / f"{seq}_{i+1}_{key}.npy" for key in ("template", "search", "tokens")]
            for path, value in zip(paths, (z, x, tokens)):
                np.save(path, value)
            rows.append(f"{paths[0]} {paths[1]}")
            features.append(str(paths[2]))
            pairs.append(dict(sequence=seq, template_frame=i+1, search_frame=i+6))
    for name, lines in (("router", rows), ("tokens", features)):
        (dest / f"{name}.txt").write_text("\n".join(lines) + "\n")
    write_json(dest / "pairs.json", pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=["onnx", "fp16", "mixed", "int8"], default="fp16")
    parser.add_argument("--root", type=Path, default=Path("artifacts/sglatrack"))
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--video", type=Path, default=Path("data/car1.mp4"))
    parser.add_argument("--split", choices=["dev", "car1"], default="car1")
    parser.add_argument("--view", action="store_true")
    args = parser.parse_args()
    with ExitStack() as stack:
        graphs = Graphs(args.root, args.profile, stack)
        if args.profile in ("mixed", "int8"):
            calibrate(args.root, args.data, Graphs(args.root, "onnx", stack))
        # Build outside the tracking loop so FPS excludes model compilation.
        for name in ["router"] + [f"tail{i}" for i in range(6)]:
            graphs.sessions[name] = graphs.build(name)
        with playback(args.profile, "SGLATrack-DeiT") if args.view else nullcontext() as viewer:
            split_dir = args.root / args.split
            dest = Path(stack.enter_context(TemporaryDirectory())) if args.view else split_dir / args.profile
            metrics = evaluate(graphs, None, DEV if args.split == "dev" else TEST,
                               args.data, args.video, dest, viewer, tracker_factory=Tracker)
            baseline = split_dir / "onnx" / "summary.json"
            if args.profile != "onnx" and baseline.exists():
                write_json(dest / "gate.json", compare(metrics, json.loads(baseline.read_text())))
            for name, row in metrics.items():
                print(f"{name}  mean IoU {row['mean_iou']:.4f}  host tracking FPS {row['host_fps']:.2f}")


if __name__ == "__main__":
    try:
        main()
    except PlaybackStopped:
        pass
