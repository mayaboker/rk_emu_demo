"""Replay NanoTrack INT8 with KalmanNet feedback on RK3588 or its simulator."""

import argparse
import csv
import json
from collections import deque
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from .board import ROOT, VIDEO, Board
from .data import ConfidenceMonitor, digest, overlap, write_json
from .recovery import APPEARANCE_MIN, Feedback, appearance_score, bounded, patch
from .tracker import Params, Tracker
from .viewer import PlaybackStopped, Viewer

ART = ROOT / "artifacts"
MODEL = ART / "kalmannet"
DEFAULT_SEED = (622, 475, 69, 89)  # Known first-frame ROI, zero-based xywh.


class BoxEstimator:
    def __init__(self, graph, seed):
        self.graph = graph
        self.reset(seed)

    def reset(self, seed):
        self.origin = np.asarray(seed, dtype=np.float32)
        self.scale = np.tile(self.origin[2:], 2)
        self.x = np.zeros(4, np.float32)
        self.previous = self.last_obs = self.last_prior = self.x
        self.hidden = np.tile(np.eye(4, dtype=np.float32).flatten(), 3)

    def update(self, box):
        obs = (box.astype(np.float32) - self.origin) / self.scale
        prior = self.x + 0.7 * (self.x - self.previous)
        residual = obs - prior
        features = [
            v / max(np.linalg.norm(v), 1e-12)
            for v in (
                obs - self.last_obs,
                residual,
                self.x - self.previous,
                self.x - self.last_prior,
            )
        ]
        inp = (
            np.concatenate([*features, self.hidden])
            .astype(np.float32)
            .reshape(1, 64, 1, 1)
        )
        result = self.graph.run("gain", inp)[0].ravel()
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite KalmanNet output")
        self.previous, self.last_prior, self.last_obs = self.x, prior, obs
        self.x = prior + result[:16].reshape(4, 4) @ residual
        self.hidden = result[16:]
        return self.origin + self.scale * self.x


class DemoViewer(Viewer):
    def __init__(self, profile, model, runtime):
        super().__init__(profile, model)
        self.frame_starts = deque(maxlen=31)
        self.runtime = runtime

    def draw(self, frame, number, raw, filtered, score, status, start, step_ms):
        self.frame_starts.append(start)
        if step_ms is not None:
            self.durations.append(step_ms)
        tracking = f"{1000 / np.mean(self.durations):.1f}" if self.durations else "--"
        playback = (
            f"{(len(self.frame_starts) - 1) / (start - self.frame_starts[0]):.1f}"
            if len(self.frame_starts) > 1
            else "--"
        )
        for box, color, width in [
            (raw, (225, 70, 235), 4),
            (filtered, (80, 240, 100), 2),
        ]:
            x, y, w, h = np.rint(box).astype(int)
            cv2.rectangle(
                frame, (x, y), (x + w - 1, y + h - 1), color, width, cv2.LINE_AA
            )
        text = (
            f"Frame {number}    Target score {score:.4f}    {status}"
            if score is not None
            else "Frame 1    Seed box"
        )
        cv2.rectangle(frame, (8, 8), (745, 109), (24, 24, 24), -1)
        for label, xy, color in [
            (
                f"Playback FPS {playback}     Tracking FPS {tracking}",
                (18, 96),
                (245, 245, 245),
            ),
            (text, (18, 36), (245, 245, 245)),
            ("NanoTrack / " + ("core 0" if self.runtime == "board" else "simulator"), (18, 66), (225, 70, 235)),
            ("KalmanNet / " + ("core 1" if self.runtime == "board" else "simulator"), (300, 66), (80, 240, 100)),
            ("R: search", (590, 66), (240, 240, 240)),
        ]:
            cv2.putText(
                frame, label, xy, cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 1, cv2.LINE_AA
            )
        return self.present(frame, start)


def replay(
    tracker_graph,
    gain_graph,
    params,
    seed,
    output,
    viewer=None,
    reference=None,
    feedback=True,
    video=VIDEO,
    coast_frames=60,
):
    tracker = Tracker(tracker_graph, params)
    estimator = BoxEstimator(gain_graph, seed)
    monitor = ConfidenceMonitor()
    cap = cv2.VideoCapture(str(video))
    count = 0
    try:
        if not cap.isOpened():
            raise OSError(f"Cannot open {video}")
        with output.open("x") as fp:
            writer = csv.writer(fp)
            writer.writerow(
                [
                    "frame",
                    "score",
                    "score_status",
                    "appearance_score",
                    "raw_x",
                    "raw_y",
                    "raw_w",
                    "raw_h",
                    "filtered_x",
                    "filtered_y",
                    "filtered_w",
                    "filtered_h",
                    "review_iou",
                    "step_ms",
                    "tracking_state",
                ]
            )
            length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if length < 2:
                raise ValueError(f"Invalid frame count for {video}")
            for number in range(1, length + 1):
                start = perf_counter()
                ok, frame = cap.read()
                if not ok:
                    raise OSError(f"Missing frame {number}")
                if number == 1:
                    if np.any(seed[:2] + seed[2:] > frame.shape[1::-1]):
                        raise ValueError("Seed extends beyond the first frame")
                    tracker.initialize(frame, seed)
                    controller = (
                        Feedback(frame, seed, tracker, estimator, coast_frames)
                        if feedback
                        else None
                    )
                    # Preserve the seed template while building the adaptive appearance history.
                    locked_tracker = None
                    if feedback:
                        locked_tracker = Tracker(tracker_graph, params)
                        locked_tracker.initialize(frame, seed)
                        snapshots = deque(
                            [(number, frame.copy(), seed.copy())], maxlen=4
                        )
                        seed_views = deque(
                            [(patch(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), seed), None)],
                            maxlen=4,
                        )
                        locked_filter = BoxEstimator(gain_graph, seed)
                    tracking_state = "Initialized"
                    raw = filtered = seed
                    score = step_ms = visual_score = None
                else:
                    t = perf_counter()
                    if controller:
                        if locked_tracker is not None:
                            locked_raw, locked_score = locked_tracker.track(frame)
                            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                            locked_visual = appearance_score(gray, locked_raw, seed_views)
                            seed_trusted = locked_score >= 0.95 and locked_visual >= APPEARANCE_MIN
                            if seed_trusted:
                                locked_box = locked_filter.update(locked_raw)
                            if seed_trusted and number % 8 == 0:
                                sample = bounded(locked_box, frame.shape[1::-1])
                                snapshots.append(
                                    (
                                        number,
                                        frame.copy(),
                                        sample,
                                    )
                                )
                                seed_views.append((patch(gray, sample), None))
                            if not seed_trusted:
                                if overlap(controller.box, snapshots[-1][2]) <= 0.35:
                                    controller.resume_from_seed_track(snapshots, number)
                                locked_tracker = None
                        raw, score, filtered, tracking_state, visual_score = controller.step(
                            frame, number
                        )
                        if locked_tracker is not None:
                            raw, score, filtered, tracking_state, visual_score = (
                                locked_raw,
                                locked_score,
                                locked_box,
                                "Seed template",
                                locked_visual,
                            )
                    else:
                        raw, score = tracker.track(frame)
                        filtered = estimator.update(raw)
                        tracking_state = "Observer"
                        visual_score = None
                    step_ms = (perf_counter() - t) * 1000
                status = monitor.update(score)
                # Evaluation-only reference is accessed after all inference and state updates.
                iou = (
                    None
                    if reference is None or score is None
                    else overlap(raw, reference[number - 1])
                )
                writer.writerow(
                    [
                        number,
                        score,
                        status,
                        visual_score,
                        *raw,
                        *filtered,
                        iou,
                        step_ms,
                        tracking_state,
                    ]
                )
                count += 1
                if viewer:
                    key = viewer.draw(
                        frame,
                        number,
                        raw,
                        filtered,
                        score,
                        tracking_state + " / " + status,
                        start,
                        step_ms,
                    )
                    if controller and key in (ord("r"), ord("R")):
                        locked_tracker = None
                        controller.request_search()
                        print(f"Manual search requested at frame {number}", flush=True)
    finally:
        cap.release()
    return count


def verify_gain(graph, manifest):
    path = MODEL / "fixtures.npz"
    if digest(path) != manifest["fixture_sha256"]:
        raise ValueError("Fixture checksum mismatch")
    with np.load(path) as data:
        actual = np.stack([graph.run("gain", x[None])[0][0] for x in data["inputs"]])
        expected = data["outputs"]
        np.testing.assert_allclose(actual, expected, atol=0.005, rtol=0.01)
        return float(np.max(np.abs(actual - expected)))


def check_scores(blind, altered, frames):
    with blind.open() as a, altered.open() as b:
        rows = list(zip(csv.DictReader(a), csv.DictReader(b), strict=True))
    keys = [
        "score",
        "score_status",
        "appearance_score",
        "tracking_state",
        *[f"{kind}_{v}" for kind in ("raw", "filtered") for v in "xywh"],
    ]
    assert len(rows) == frames and rows[0][0]["score"] == ""
    for index, (left, right) in enumerate(rows):
        if any(left[k] != right[k] for k in ["frame", *keys]):
            raise AssertionError(f"Different predictions at frame {index + 1}")
        if index and (
            not left["score"] or left["review_iou"] or not right["review_iou"]
        ):
            raise AssertionError("Missing score or incorrect annotation control")
    return len(rows) - 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--audit", action="store_true")
    mode.add_argument("--benchmark", action="store_true")
    mode.add_argument("--show", action="store_true")
    parser.add_argument(
        "--seed",
        type=float,
        nargs=4,
        metavar=("X", "Y", "W", "H"),
    )
    parser.add_argument("--output", type=Path, required=True, help="New run directory")
    parser.add_argument(
        "--observer",
        action="store_true",
        help="Use the original downstream-only filter",
    )
    parser.add_argument("--video", type=Path, default=VIDEO)
    parser.add_argument("--coast-frames", type=int, default=60)
    parser.add_argument("--runtime", choices=("board", "simulator"), default="board")
    args = parser.parse_args()
    if args.coast_frames < 1:
        parser.error("--coast-frames must be positive")
    if args.seed is None:
        if args.video.resolve() != VIDEO.resolve():
            parser.error("Provide a first-frame --seed for the selected video")
        args.seed = DEFAULT_SEED
    seed = np.array(args.seed, dtype=float)
    if not np.isfinite(seed).all() or np.any(seed[:2] < 0) or np.any(seed[2:] <= 0):
        parser.error("Seed must be a positive-size ROI inside the first frame")
    args.output.mkdir(parents=True, exist_ok=False)
    print(f"Run output: {args.output}", flush=True)
    cv2.setNumThreads(1)
    original = json.loads((ART / "acceptance.json").read_text())["profiles"]["int8"][
        "rknn_sha256"
    ]
    params = Params(**json.loads((ART / "frozen.json").read_text())["params"])
    manifest = json.loads((MODEL / "model.json").read_text())
    with ExitStack() as stack:
        if args.runtime == "board":
            from rknnlite.api import RKNNLite

            nano = Board(stack, original, core_mask=RKNNLite.NPU_CORE_0)
            gain = Board(
                stack,
                {"gain": manifest["sha256"]},
                directory=MODEL,
                shapes={"gain": [(1, 64, 1, 1)]},
                core_mask=RKNNLite.NPU_CORE_1,
            )
        else:
            from .backend import GainSimulator, Simulator

            nano = Simulator("int8", ART, export=False)
            stack.callback(nano.close)
            gain = GainSimulator(MODEL / "gain.onnx")
            stack.callback(gain.close)
        error = verify_gain(gain, manifest)
        viewer = None
        if args.show:
            viewer = DemoViewer("RK3588 " + args.runtime, "NanoTrack + KalmanNet", args.runtime)
            cv2.namedWindow(viewer.title, cv2.WINDOW_NORMAL)
            stack.callback(cv2.destroyAllWindows)
        blind = args.output / "blind.csv"
        started = perf_counter()
        frames = replay(
            nano,
            gain,
            params,
            seed,
            blind,
            viewer,
            feedback=not args.observer,
            video=args.video,
            coast_frames=args.coast_frames,
        )
        report = {
            "frames": frames,
            "video": args.video.name,
            "replay_fps": (frames - 1) / (perf_counter() - started),
            "feedback": not args.observer,
            "coast_frames": args.coast_frames,
            "seed": seed.tolist(),
            "runtime": args.runtime,
            "nanotrack_core": 0 if args.runtime == "board" else None,
            "kalmannet_core": 1 if args.runtime == "board" else None,
            "fixture_max_abs_error": error,
            "kalmannet_sha256": manifest["sha256"],
        }
        if args.runtime == "simulator":
            report["kalmannet_onnx_sha256"] = digest(MODEL / "gain.onnx")
        if args.audit:
            altered = args.output / "wrong-labels.csv"
            rng = np.random.default_rng(19)
            decoys = rng.uniform([0, 0, 10, 10], [1150, 620, 100, 80], size=(frames, 4))
            replay(
                nano,
                gain,
                params,
                seed,
                altered,
                reference=decoys,
                video=args.video,
                coast_frames=args.coast_frames,
                feedback=not args.observer,
            )
            report["identical_scored_updates"] = check_scores(blind, altered, frames)
        write_json(args.output / "report.json", report)
        print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    try:
        main()
    except PlaybackStopped:
        print("Playback closed.", flush=True)
