"""Select and play a validated SGLATrack profile on a ROCK 5B."""
import argparse
from contextlib import ExitStack
import json
import sys
from tempfile import TemporaryDirectory
from pathlib import Path

import cv2
import numpy as np

from nanotrack.board import Board, DATA, ROOT, VIDEO
from nanotrack.data import TEST, TOLERANCE, evaluate, write_json
from nanotrack.viewer import PlaybackStopped, playback
from .tracker import Tracker

BASE = ROOT / "artifacts/sglatrack"
RESULTS = BASE / "board"
SHAPES = {"router": [(1, 1, 320, 192), (1, 6)]}
SHAPES.update({f"tail{i}": [(1, 1, 16, 16), (1, 2, 16, 16), (1, 2, 16, 16)] for i in range(6)})


def open_graphs(stack, profile, cores):
    from rknnlite.api import RKNNLite
    mask = {1: RKNNLite.NPU_CORE_0, 2: RKNNLite.NPU_CORE_0_1, 3: RKNNLite.NPU_CORE_0_1_2}[cores]
    hashes = json.loads((BASE / "fixtures/models.json").read_text())[profile]
    return Board(stack, hashes, directory=BASE / "models" / profile, shapes=SHAPES, core_mask=mask)


def validate(graphs, profile):
    # Compare each tail with identical reference tokens to isolate boundary/layout errors.
    errors = {}
    with np.load(BASE / "fixtures" / f"{profile}.npz") as ref:
        for name in SHAPES:
            if name == "router":
                outputs = graphs.run(name, ref["template"], ref["search"])
                keys = ["tokens", "routes"]
                if outputs[1].argmax() != ref["routes"].argmax():
                    raise ValueError("Simulator and board selected different routes on the validation pair")
            else:
                outputs = graphs.run(name, ref["tokens"])
                keys = [f"{name}_{i}" for i in range(3)]
            for actual, key in zip(outputs, keys, strict=True):
                expected = ref[key]
                rms = np.sqrt(np.mean((actual - expected)**2))
                error = float(rms / max(1e-3, np.sqrt(np.mean(expected**2))))
                if not np.isfinite(error) or error > 0.10:
                    raise ValueError(f"{profile} {key}: normalized RMS error {error:.4f} exceeds 0.10")
                errors[key] = error
    return errors


def benchmark():
    reference = json.loads((BASE / "car1/onnx/summary.json").read_text())
    RESULTS.mkdir(parents=True, exist_ok=True)
    candidates = []
    for cores in (1, 2, 3):
        for profile in ("fp16", "mixed"):
            print(f"Benchmarking {profile} on {cores} core(s)", flush=True)
            row = dict(profile=profile, cores=cores, qualified=False, accurate=False)
            candidates.append(row)
            try:
                with ExitStack() as stack:
                    graphs = open_graphs(stack, profile, cores)
                    row["relative_rms"] = validate(graphs, profile)
                    metrics = evaluate(graphs, None, TEST, DATA, VIDEO, RESULTS / f"{profile}-{cores}",
                                       tracker_factory=Tracker)
                row["segments"] = metrics
                row["accurate"] = all(
                    metrics[n]["updates"] == end-start and metrics[n]["scored"] == reference[n]["scored"]
                    and metrics[n]["mean_iou"] >= reference[n]["mean_iou"] - TOLERANCE
                    for n, start, end in TEST)
                row["min_fps"] = min(v["replay_fps"] for v in metrics.values())
                row["worst_p95_ms"] = max(v["host_p95_ms"] for v in metrics.values())
                row["qualified"] = row["accurate"] and row["min_fps"] >= 30 and row["worst_p95_ms"] <= 33.3
                print(f"Accurate={row['accurate']}  minimum FPS={row['min_fps']:.2f}  "
                      f"worst p95={row['worst_p95_ms']:.2f} ms", flush=True)
            except (ValueError, RuntimeError) as exc:
                row["error"] = str(exc)
                print(exc, file=sys.stderr, flush=True)
            write_json(RESULTS / "candidates.json", candidates)
        passing = [r for r in candidates if r["qualified"]]
        if passing:
            return min(passing, key=lambda r: r["worst_p95_ms"])
    accurate = [r for r in candidates if r["accurate"]]
    if not accurate:
        raise RuntimeError(f"No accuracy-passing hardware configuration. See {RESULTS}/candidates.json")
    return max(accurate, key=lambda r: (r["min_fps"], -r["worst_p95_ms"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show", action="store_true", help="Play using the saved hardware selection")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    selection = RESULTS / "selected.json"
    if args.show:
        row = json.loads(selection.read_text())
    else:
        selection.unlink(missing_ok=True)
        row = benchmark()
        write_json(selection, row)
    profile, cores = row["profile"], row["cores"]
    print(f"Selected {profile}, cores {list(range(cores))}, minimum {row['min_fps']:.2f} FPS, "
          f"worst p95 {row['worst_p95_ms']:.2f} ms; 30 FPS gate passed={row['qualified']}", flush=True)
    if args.show:
        title = f"{profile} | cores {','.join(str(i) for i in range(cores))}"
        with ExitStack() as stack:
            graphs = open_graphs(stack, profile, cores)
            with playback(title, "SGLATrack-DeiT") as viewer, TemporaryDirectory() as tmp:
                evaluate(graphs, None, TEST, DATA, VIDEO, Path(tmp), viewer, tracker_factory=Tracker)


if __name__ == "__main__":
    try:
        main()
    except PlaybackStopped:
        pass
