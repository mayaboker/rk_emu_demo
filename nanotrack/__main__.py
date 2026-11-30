"""Reproduce calibration, development-set selection and frozen car1 acceptance."""
import argparse
from contextlib import closing, nullcontext
from dataclasses import asdict
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import platform
import sys

import cv2
import numpy as np

from .backend import MODELS, ROOT, Reference, Simulator
from .data import CAL, DATA, DEV, TEST, VIDEO, TOLERANCE, compare, calibrate, crop, context_size, digest
from .data import evaluate, labels, read_image, write_json
from .inventory import record
from .tracker import Params
from .viewer import PlaybackStopped, playback

PROFILES = ("fp16", "mixed", "int8")


def parity(ref, sim, data):
    # Identical inputs to each graph isolate conversion from closed-loop drift.
    name = DEV[0][0]
    box = labels(data, name)[0]
    center = box[:2] + (box[2:] - 1) / 2
    side = context_size(*box[2:])
    first = read_image(data, name, 1)
    mean = tuple(map(int, cv2.mean(first)[:3]))
    features, metrics = [], {}
    for graph, frame, size in (("template", first, 127), ("search", read_image(data, name, 2), 255),
                               ("head", None, None)):
        inputs = features if graph == "head" else [crop(frame, center, round(side * size / 127), size, mean)]
        expected = ref.run(graph, *inputs)
        actual = sim.run(graph, *inputs)
        metrics[graph] = []
        for a, b in zip(expected, actual, strict=True):
            if a.shape != b.shape:
                raise ValueError(f"{graph} shape mismatch: {a.shape}, {b.shape}")
            metrics[graph].append(dict(shape=list(a.shape), max_abs=float(np.max(np.abs(a-b))),
                                       mean_abs=float(np.mean(np.abs(a-b)))))
        if graph != "head":
            features.append(expected[0])
    return metrics


def experiment(data, video, out):
    ref = Reference()
    out.mkdir(parents=True, exist_ok=True)
    calibrate(data, out, ref)
    trials = []
    for params in [Params(), Params(window=0.40), Params(window=0.50)]:
        result = evaluate(ref, params, DEV, data, video, out / "dev" / f"window-{params.window}")
        trials.append((np.mean([r["mean_iou"] for r in result.values()]), params, result))
    _, params, dev_ref = max(trials, key=lambda trial: trial[0])
    frozen = dict(params=asdict(params), precision=[], target="rk3588", tolerance=TOLERANCE,
                  development=DEV, calibration=CAL,
                  model_sha256={k: digest(v) for k,v in MODELS.items()},
                  lock_sha256=digest(ROOT / "uv.lock"),
                  versions={p:version(p) for p in ("rknn-toolkit2", "onnx", "onnxruntime", "numpy", "opencv-python")},
                  host=platform.platform(), python=sys.version, trials=[dict(mean_iou=s, **asdict(p)) for s,p,_ in trials])
    for profile in PROFILES:
        with closing(Simulator(profile, out)) as sim:
            dest = out / "dev" / profile
            result = evaluate(sim, params, DEV, data, video, dest)
            write_json(dest / "graph-parity.json", parity(ref, sim, data))
            gate = compare(result, dev_ref)
            write_json(dest / "gate.json", gate)
            if all(item["passed"] for item in gate.values()):
                frozen["precision"].append(profile)
    # Freeze candidates before opening the acceptance movie.
    write_json(out / "frozen.json", frozen)
    if not frozen["precision"]:
        raise RuntimeError("No candidate passed the development gate. See dev reports.")
    reference = evaluate(ref, params, TEST, data, video, out / "car1/onnx")
    acceptance = {"reference":reference, "profiles":{}, "video_sha256":digest(video),
                  "annotations_sha256":{name:digest(data / "anno/UAV123_10fps" / f"{name}.txt")
                                        for name,_,_ in TEST}, "hardware_speed_gate":"pending RK3588"}
    for profile in frozen["precision"]:
        with closing(Simulator(profile, out)) as sim:
            result = evaluate(sim, params, TEST, data, video, out / "car1" / profile)
        acceptance["profiles"][profile] = dict(metrics=result, gate=compare(result, reference),
                rknn_sha256={g:digest(out / "models" / profile / f"{g}.rknn") for g in MODELS})
    write_json(out / "acceptance.json", acceptance)
    record(data, video, out)
    for profile, result in acceptance["profiles"].items():
        print(profile, result["gate"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA, help="Extracted UAV123_10fps directory containing anno/ and data_seq/")
    parser.add_argument("--video", type=Path, default=VIDEO, help="car1.mp4 export with original frame order")
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--replay", choices=("onnx", *PROFILES),
                        help="Replay one frozen profile on car1, using an existing experiment directory")
    parser.add_argument("--show", action="store_true", help="Play the replay with live tracking FPS and IoU")
    args = parser.parse_args()
    if args.show and not args.replay:
        parser.error("--show requires --replay PROFILE")
    cv2.setNumThreads(1)
    out = args.out.resolve()
    if args.replay:
        frozen = json.loads((out / "frozen.json").read_text())
        if args.replay != "onnx" and args.replay not in frozen["precision"]:
            parser.error("The requested precision did not qualify on the development split")
        runtime = nullcontext(Reference()) if args.replay == "onnx" else closing(Simulator(args.replay, out, export=False))
        # An interrupted windowed replay must not truncate a saved benchmark.
        destination = TemporaryDirectory() if args.show else nullcontext(out / "replay" / args.replay)
        window = playback(args.replay) if args.show else nullcontext()
        with runtime as backend, destination as folder, window as viewer:
            try:
                result = evaluate(backend, Params(**frozen["params"]), TEST, args.data, args.video,
                                  Path(folder), viewer=viewer)
            except PlaybackStopped:
                return
        print(json.dumps(result, indent=2))
    else:
        experiment(args.data, args.video, out)


if __name__ == "__main__":
    main()
