"""Run the frozen INT8 car1 experiment on a ROCK 5B NPU."""
import argparse
from contextlib import ExitStack, nullcontext
from importlib.metadata import version
import json
from pathlib import Path
import platform

import cv2
import numpy as np

from .data import TEST, digest, evaluate, frames, labels, write_json
from .tracker import Params, Tracker
from .profiling import measure
from .viewer import PlaybackStopped, playback

ROOT = Path(__file__).resolve().parents[1]
LIBRARY = ROOT / "deploy/rock5b/vendor/librknnrt.so"
DATA = ROOT / "data"
VIDEO = DATA / "car1.mp4"
SHAPES = {"template": [(1, 96, 8, 8)], "search": [(1, 96, 16, 16)],
          "head": [(1, 2, 15, 15), (1, 4, 15, 15)]}


class Board:
    def __init__(self, cleanup, hashes, *, directory=None, shapes=SHAPES, core_mask=None):
        from rknnlite.api import RKNNLite, rknn_lite, rknn_runtime

        # Lite2 2.3.2 hardcodes the system path on ARM. Override only the
        # resolver in this process for the lifetime of these model contexts.
        class ProjectRuntime(rknn_runtime.RKNNRuntime):
            def _get_rknn_api_lib_path(self):
                return str(LIBRARY)

        cleanup.callback(setattr, rknn_lite, "RKNNRuntime", rknn_lite.RKNNRuntime)
        rknn_lite.RKNNRuntime = ProjectRuntime

        self.graphs = {}
        self.shapes = shapes
        directory = directory or ROOT / "artifacts/models/int8"
        if core_mask is None:
            core_mask = RKNNLite.NPU_CORE_0
        for name in shapes:
            path = directory / f"{name}.rknn"
            if digest(path) != hashes[name]:
                raise ValueError(f"Model checksum mismatch: {path}")
            model = RKNNLite()
            cleanup.callback(model.release)
            if model.load_rknn(str(path)) != 0 or model.init_runtime(core_mask=core_mask) != 0:
                raise RuntimeError(f"Cannot initialize {name} with NPU core mask {core_mask}")
            self.graphs[name] = model
        loaded = {line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
                  if "librknnrt.so" in line}
        if loaded != {str(LIBRARY)}:
            raise RuntimeError(f"Unexpected loaded RKNN runtime: {loaded}")
        self.sdk = next(iter(self.graphs.values())).get_sdk_version()

    def run(self, name, *inputs):
        nhwc = [np.ascontiguousarray(x.transpose(0, 2, 3, 1)) for x in inputs]
        outputs = measure("rknn_" + name, self.graphs[name].inference,
                          inputs=nhwc, data_format=["nhwc"] * len(inputs))
        if outputs is None or [o.shape for o in outputs] != self.shapes[name]:
            raise RuntimeError(f"Unexpected outputs for {name}: {None if outputs is None else [o.shape for o in outputs]}")
        return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--show", action="store_true", help="Play on the board desktop")
    mode.add_argument("--smoke", action="store_true", help="Initialize and track one update")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    artifacts = ROOT / "artifacts"
    frozen = json.loads((artifacts / "frozen.json").read_text())
    previous = json.loads((artifacts / "acceptance.json").read_text())
    hashes = previous["profiles"]["int8"]["rknn_sha256"]
    params = Params(**frozen["params"])
    if digest(VIDEO) != previous["video_sha256"]:
        raise ValueError("car1 video checksum mismatch")
    for name, expected in previous["annotations_sha256"].items():
        if digest(DATA / "anno/UAV123_10fps" / f"{name}.txt") != expected:
            raise ValueError(f"Annotation checksum mismatch: {name}")
    with ExitStack() as cleanup:
        board = Board(cleanup, hashes)
        if args.smoke:
            name, start, end = TEST[0]
            stream = frames(DATA, VIDEO, name, start, end)
            cleanup.callback(stream.close)
            tracker = Tracker(board, params)
            tracker.initialize(next(stream), labels(DATA, name)[0])
            box, score = tracker.track(next(stream))
            if not np.isfinite(box).all() or not np.isfinite(score):
                raise RuntimeError("Non-finite first prediction")
            print(f"Core 0 smoke test passed: box={box}, confidence={score:.4f}, SDK={board.sdk}")
            return
        dest = artifacts / "board" / ("hdmi" if args.show else "benchmark")
        window = playback("RK3588 INT8 core 0") if args.show else nullcontext()
        with window as viewer:
            try:
                results = evaluate(board, params, TEST, DATA, VIDEO, dest, viewer)
            except PlaybackStopped:
                return
        gates = {}
        for name, start, end in TEST:
            result = results[name]
            reference = previous["reference"][name]
            gates[name] = dict(complete=result["updates"] == end-start and result["scored"] == reference["scored"],
                               accuracy=result["mean_iou"] >= reference["mean_iou"] - frozen["tolerance"],
                               speed=result["replay_fps"] >= 30 and result["host_p95_ms"] <= 33.3)
        report = dict(core=0, sdk=str(board.sdk), lite_version=version("rknn-toolkit-lite2"),
                      kernel=platform.release(), library=str(LIBRARY), library_sha256=digest(LIBRARY),
                      models_sha256=hashes, segments=results, gates=gates)
        write_json(dest / "report.json", report)
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
