"""Replay NanoTrack or SGLATrack with KalmanNet feedback on RK3588."""

import argparse
import csv
import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from pathlib import Path
from functools import partial
from time import perf_counter

import cv2
import numpy as np

from .board import ROOT, VIDEO, Board
from .data import ConfidenceMonitor, digest, overlap, write_json
from .recovery import (
    ALERT_APPEARANCE_MIN, APPEARANCE_MIN, Feedback, ResponseHistory,
    aim, appearance_score, bounded, camera_transform, move_box, patch,
)
from .tracker import Params, Tracker
from .profiling import Profile, measure
from .prediction_stream import PredictionStream
from .live import DelayedDetector, LivePlayback
from .viewer import PlaybackStopped, Viewer
from .visdrone import associate, detect, detect_board, simulator as detector_simulator

ART = ROOT / "artifacts"
MODEL = ART / "kalmannet"
DEFAULT_SEED = (622, 475, 69, 89)  # Known first-frame ROI, zero-based xywh.


class BoxEstimator:
    def __init__(self, graph, seed, diagnostics=False):
        self.graph = graph
        self.diagnostics = diagnostics
        self.reset(seed)

    def reset(self, seed):
        self.seed_size = np.asarray(seed[2:], dtype=float).copy()
        self.seed_center = np.asarray(seed[:2], dtype=float) + self.seed_size / 2
        self.x = np.zeros(4, np.float32)
        self.previous = self.last_obs = self.last_prior = self.x
        self.hidden = np.tile(np.eye(4, dtype=np.float32).flatten(), 3)
        self.last_step = None

    def encode(self, box):
        size = np.asarray(box[2:], dtype=float)
        log_w, log_h = np.log(size / self.seed_size)
        center = box[:2] + size / 2
        return np.asarray([*((center - self.seed_center) / self.seed_size),
                           (log_w + log_h) / 2, log_w - log_h], dtype=np.float32)

    def decode(self, state):
        center = self.seed_center + state[:2] * self.seed_size
        log_size, log_aspect = state[2:]
        size = self.seed_size * np.exp([log_size + log_aspect / 2, log_size - log_aspect / 2])
        return np.r_[center - size / 2, size]

    def move_camera(self, transform):
        for name in ("x", "previous", "last_obs", "last_prior"):
            state = getattr(self, name).copy()
            center = self.seed_center + state[:2] * self.seed_size
            moved = transform[:, :2] @ center + transform[:, 2]
            state[:2] = (moved - self.seed_center) / self.seed_size
            setattr(self, name, state)

    def prediction(self):
        return self.decode(self.x + 0.7 * (self.x - self.previous))

    def _evaluate(self, box):
        obs = self.encode(box)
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
        gain = result[:16].reshape(4, 4)
        estimate = prior + gain @ residual
        return obs, prior, residual, gain, result[16:], estimate

    def _describe(self, box, prior, residual, gain, estimate):
        predicted = self.decode(prior)
        corrected = self.decode(estimate)
        return {
            "prediction_xywh": predicted.tolist(),
            "measurement_xywh": np.asarray(box).tolist(),
            "innovation_xywh": (np.asarray(box) - predicted).tolist(),
            "innovation_normalized": residual.tolist(),
            "gain_coordinates": ["center_x_normalized", "center_y_normalized", "log_linear_size", "log_aspect_ratio"],
            "predicted_aspect_ratio": float(predicted[2] / predicted[3]),
            "measured_aspect_ratio": float(box[2] / box[3]),
            "estimated_aspect_ratio": float(corrected[2] / corrected[3]),
            "gain": gain.tolist(),
            "hypothetical_estimate_xywh": corrected.tolist(),
        }

    def inspect(self, box):
        """Evaluate a rejected measurement without changing filter state."""
        _, prior, residual, gain, _, estimate = self._evaluate(box)
        return self._describe(box, prior, residual, gain, estimate)

    def update(self, box):
        obs, prior, residual, gain, hidden, estimate = self._evaluate(box)
        if self.diagnostics:
            self.last_step = self._describe(box, prior, residual, gain, estimate)
        self.previous, self.last_prior, self.last_obs = self.x, prior, obs
        self.x = estimate
        self.hidden = hidden
        return self.decode(self.x)


class DemoViewer(Viewer):
    def __init__(self, profile, model, runtime, pause_on_loss=False):
        super().__init__(profile, model)
        self.frame_starts = deque(maxlen=31)
        self.runtime = runtime
        self.tracker_name = model.split(" + ")[0]
        self.pause_on_loss = pause_on_loss
        self.in_loss = False
        self.paused = False
        self.slow = False

    def draw(self, frame, number, raw, filtered, score, status, start, step_ms, search_regions=(), tracking_state=None, prediction_points=None):
        self.frame_starts.append(start)
        if step_ms is not None:
            self.durations.append(step_ms)
        tracking = f"{1000 / np.mean(self.durations):.1f}" if self.durations else "--"
        playback = (
            f"{(len(self.frame_starts) - 1) / (start - self.frame_starts[0]):.1f}"
            if len(self.frame_starts) > 1
            else "--"
        )
        colors = {f"{self.tracker_name} crop": (255, 235, 0), "Recovery scan": (0, 175, 255), "VisDrone crop": (0, 175, 255), "Verify crop": (255, 150, 90)}
        if any(label == "VisDrone crop" for label, _ in search_regions):
            colors["Recovery scan"] = (40, 110, 215)
        legend_x = 12
        for label, (x, y, w, h) in search_regions:
            color = colors[label]
            cv2.rectangle(frame, (x, y), (x + w - 1, y + h - 1), color, 1, cv2.LINE_AA)
            origin = (legend_x, frame.shape[0] - 12)
            for ink, thickness in [((20, 20, 20), 3), (color, 1)]:
                cv2.putText(frame, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.55, ink, thickness, cv2.LINE_AA)
            legend_x += cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0][0] + 20
        if raw is not None:
            x, y, w, h = np.rint(raw).astype(int)
            cv2.rectangle(frame, (x, y), (x + w - 1, y + h - 1), (225, 70, 235), 4, cv2.LINE_AA)
        x, y, w, h = np.rint(filtered).astype(int)
        final_start, final_end = (x, y), (x + w - 1, y + h - 1)
        final_color = (0, 0, 255)
        if prediction_points is not None:
            camera, forecast = [tuple(np.rint(point).astype(int)) for point in prediction_points]
            cv2.circle(frame, camera, 7, (0, 235, 255), 2, cv2.LINE_AA)
            cv2.circle(frame, forecast, 3, (255, 255, 255), -1, cv2.LINE_AA)
            label = "Yellow ring: background    White dot: forecast"
            for ink, width in [((20, 20, 20), 3), ((245, 245, 245), 1)]:
                cv2.putText(frame, label, (12, frame.shape[0] - 37), cv2.FONT_HERSHEY_SIMPLEX,
                            0.55, ink, width, cv2.LINE_AA)
        text = (
            f"Frame {number}    Target score {score:.4f}    {status}"
            if score is not None
            else f"Frame {number}    {status}" if number > 1 else "Frame 1    Seed box"
        )
        # Keep the forecast visible when the car passes behind the usual HUD position.
        hud = frame
        if prediction_points is not None and any(0 <= x < 755 and 0 <= y < 150 for x, y in prediction_points):
            hud = frame[max(0, frame.shape[0] - 205):]
        cv2.rectangle(hud, (8, 8), (745, 109), (24, 24, 24), -1)
        for label, xy, color in [
            (
                f"Playback FPS {playback}     Tracking FPS {tracking}",
                (18, 96),
                (245, 245, 245),
            ),
            (text, (18, 36), (245, 245, 245)),
            (self.tracker_name + " / " + ("core 0" if self.runtime == "board" else "simulator"), (18, 66), (225, 70, 235)),
            ("Final estimate / " + ("core 1" if self.runtime == "board" else "simulator"), (300, 66), final_color),
            ("R: search", (590, 66), (240, 240, 240)),
        ]:
            cv2.putText(
                hud, label, xy, cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 1, cv2.LINE_AA
            )
        lost = tracking_state in {"Coasting", "Confirming", "Searching"}
        if self.pause_on_loss and lost and not self.in_loss:
            self.paused = True
            print(f"Paused at frame {number} ({tracking_state})", flush=True)
        self.in_loss = lost
        while True:
            mode = "Paused" if self.paused else "Slow" if self.slow else "Playing"
            cv2.rectangle(hud, (8, 110), (625, 138), (24, 24, 24), -1)
            cv2.putText(hud, f"{mode}   N next frame   Space play/pause   S slow (2 fps)   Q quit",
                        (18, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (245, 245, 245), 1, cv2.LINE_AA)
            cv2.rectangle(frame, final_start, final_end, final_color, 3, cv2.LINE_AA)
            cv2.imshow(self.title, frame)
            period = 0.5 if self.slow else 1 / 30
            delay = 75 if self.paused else max(1, round(1000 * (period - (perf_counter() - start))))
            key = cv2.waitKey(delay) & 0xff
            if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE) < 1:
                raise PlaybackStopped
            if key in (ord("n"), ord("N")):
                self.paused = True
                return key
            if key == ord(" "):
                self.paused = not self.paused
                if self.paused:
                    continue
            if key in (ord("s"), ord("S")):
                self.slow = True
                self.paused = False
            elif key == ord(" ") and not self.paused:
                self.slow = False
            if not self.paused or key in (ord("r"), ord("R")):
                return key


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
    gain_log=None,
    response_alerts=False,
    detector=None,
    detector_on_loss=False,
    tracker_factory=Tracker,
    profile=None,
    recovery_mode="full",
    prediction_output=None,
    live=None,
):
    tracker = tracker_factory(tracker_graph, params, diagnostics=gain_log is not None)
    estimator = BoxEstimator(gain_graph, seed, diagnostics=gain_log is not None)
    monitor = ConfidenceMonitor()
    monitor.threshold = tracker.tracking_threshold
    cap = cv2.VideoCapture(str(video))
    count = 0
    try:
        if not cap.isOpened():
            raise OSError(f"Cannot open {video}")
        if live is not None:
            detector.source_fps = cap.get(cv2.CAP_PROP_FPS) or 30
        with output.open("x") as fp, (
            gain_log.open("x") if gain_log is not None else nullcontext()
        ) as gain_fp, (profile.activate() if profile else nullcontext()), (
            ThreadPoolExecutor(max_workers=1) if recovery_mode == "medium" else nullcontext()
        ) as scan_worker, (
            PredictionStream(prediction_output, cap.get(cv2.CAP_PROP_FPS) or 30)
            if prediction_output is not None else nullcontext()
        ) as prediction_stream:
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
            def sequential_frames():
                for number in range(1, length + 1):
                    start = perf_counter()
                    ok, frame = measure("decode_io", cap.read)
                    if not ok:
                        raise OSError(f"Missing frame {number}")
                    yield number, frame, start

            previous_number = 0
            stream = ((n, f, perf_counter()) for n, f in live.frames()) if live is not None else sequential_frames()
            for number, frame, start in stream:
                frame_gap = number - previous_number
                previous_number = number
                match = None
                prediction_points = None
                transform = None
                if number == 1:
                    if np.any(seed[:2] + seed[2:] > frame.shape[1::-1]):
                        raise ValueError("Seed extends beyond the first frame")
                    tracker.initialize(frame, seed)
                    controller = (
                        Feedback(
                            frame,
                            seed,
                            tracker,
                            estimator,
                            coast_frames,
                            diagnostics=gain_log is not None,
                            response_alerts=response_alerts,
                            scan_worker=scan_worker,
                        )
                        if feedback
                        else None
                    )
                    # Preserve the seed template while building the adaptive appearance history.
                    locked_tracker = None
                    if feedback:
                        locked_tracker = tracker_factory(
                            tracker_graph, params, diagnostics=gain_log is not None
                        )
                        locked_tracker.initialize(frame, seed)
                        previous_small = cv2.pyrDown(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
                        locked_box = seed.copy()
                        seed_velocity = np.zeros(2)
                        snapshots = deque(
                            [(number, frame.copy(), seed.copy())], maxlen=4
                        )
                        seed_views = deque(
                            [(patch(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), seed), None)],
                            maxlen=4,
                        )
                        seed_history = ResponseHistory()
                        locked_filter = BoxEstimator(
                            gain_graph, seed, diagnostics=gain_log is not None
                        )
                    tracking_state = "Initialized"
                    raw = filtered = seed
                    score = step_ms = visual_score = None
                else:
                    t = perf_counter()
                    detections = measure("detector_cpu", detector, frame) if detector is not None and not detector_on_loss else None
                    if controller:
                        gray = measure("camera_preprocess", cv2.cvtColor, frame, cv2.COLOR_BGR2GRAY)
                        small = measure("camera_preprocess", cv2.pyrDown, gray)
                        active_box = locked_box if locked_tracker is not None else controller.box
                        transform = measure("camera_alignment", camera_transform, previous_small, small, active_box)
                        previous_small = small
                        if locked_tracker is not None:
                            camera_box = locked_box.copy()
                            if transform is not None:
                                camera_box = move_box(locked_box, transform)
                                measure("kalman_cpu", locked_filter.move_camera, transform)
                            prior = locked_filter.prediction()
                            aim(locked_tracker, bounded(prior, frame.shape[1::-1]))
                            seed_points = (camera_box[:2] + camera_box[2:] / 2, prior[:2] + prior[2:] / 2)
                            locked_raw, locked_score = measure("sot_cpu", locked_tracker.track, frame)
                            locked_match = measure("association", associate, locked_raw, locked_score, detections) if detections is not None else None
                            if locked_match is not None:
                                locked_raw = locked_match.measurement
                            locked_visual = measure("appearance", appearance_score, gray, locked_raw, seed_views)
                            seed_trusted = locked_score >= locked_tracker.tracking_threshold and locked_visual >= APPEARANCE_MIN
                            seed_trusted = seed_trusted and (locked_match is None or locked_match.supported)
                            threshold = seed_history.threshold() if response_alerts else None
                            seed_alert = threshold is not None and locked_tracker.margin < threshold
                            if seed_alert:
                                delta = locked_raw - prior
                                distance = np.linalg.norm(delta[:2] + delta[2:] / 2)
                                seed_trusted = (
                                    seed_trusted
                                    and locked_visual >= ALERT_APPEARANCE_MIN
                                    and distance <= max(48, 3 * max(prior[2:]))
                                )
                            if seed_trusted:
                                if response_alerts:
                                    seed_history.accepted.append(locked_tracker.margin)
                                locked_box = measure("kalman_cpu", locked_filter.update, locked_raw)
                                seed_velocity = locked_box[:2] + locked_box[2:] / 2 - seed_points[0]
                            if seed_trusted and not seed_alert and number % 8 == 0:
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
                                    controller.resume_from_seed_track(snapshots, locked_box, seed_velocity)
                                locked_tracker = None
                        raw, score, filtered, tracking_state, visual_score = measure(
                            "controller", controller.step, frame, number, gray, transform, detections,
                            detector if detector_on_loss and locked_tracker is None else None, frame_gap
                        )
                        match = controller.last_match
                        prediction_points = controller.prediction_points
                        if locked_tracker is not None:
                            match = locked_match
                            prediction_points = seed_points
                            raw, score, filtered, tracking_state, visual_score = (
                                locked_raw,
                                locked_score,
                                locked_box,
                                "Seed template",
                                locked_visual,
                            )
                    else:
                        raw, score = measure("sot_cpu", tracker.track, frame)
                        filtered = measure("kalman_cpu", estimator.update, raw)
                        tracking_state = "Observer"
                        visual_score = None
                    step_ms = (perf_counter() - t) * 1000
                if prediction_stream is not None:
                    velocity = np.zeros(2)
                    if controller is not None:
                        if locked_tracker is not None:
                            velocity = seed_velocity
                        elif detector_on_loss or controller.misses <= coast_frames:
                            velocity = controller.velocity
                    if live is not None:
                        live.velocity = velocity.copy()
                    prediction_stream.update(
                        number, tracking_state, filtered, velocity, np.array(frame.shape[1::-1])
                    )
                status = monitor.update(score)
                if number > 1 and score is None and detector_on_loss:
                    status = "VisDrone recovery"
                # Evaluation-only reference is accessed after all inference and state updates.
                iou = (
                    None
                    if reference is None or number == 1
                    else overlap(raw, reference[number - 1])
                )
                measure(
                    "output_io", writer.writerow,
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
                if gain_fp is not None:
                    if number == 1:
                        record = {
                            "frame": number,
                            "state": tracking_state,
                            "applied": False,
                            "reason": "seed",
                        }
                    else:
                        seed_selected = controller is not None and locked_tracker is not None
                        selected = locked_filter if seed_selected else estimator
                        applied = (
                            True
                            if seed_selected or controller is None
                            else controller.last_accepted
                        )
                        step = selected.last_step if applied else measure("kalman_cpu", selected.inspect, raw)
                        if step is None:
                            raise RuntimeError(f"Missing KalmanNet diagnostics at frame {number}")
                        record = {
                            "frame": number,
                            "state": tracking_state,
                            "camera_transform": None if transform is None else transform.tolist(),
                            "camera_only_center_xy": None if prediction_points is None else prediction_points[0].tolist(),
                            "forecast_center_xy": None if prediction_points is None else prediction_points[1].tolist(),
                            "filter": "seed" if seed_selected else "adaptive",
                            "applied": applied,
                            "reason": (
                                "accepted_seed"
                                if seed_selected
                                else "observer"
                                if controller is None
                                else controller.last_reason
                            ),
                            "network_score": score,
                            "appearance_score": visual_score,
                            "response_alert": seed_alert if seed_selected else bool(controller and controller.last_trace["response_alert"]),
                            "displayed_xywh": np.asarray(filtered).tolist(),
                            "siamese": (
                                locked_tracker.last_diagnostic
                                if seed_selected
                                else controller.last_siamese
                                if controller is not None
                                else tracker.last_diagnostic
                            ),
                            "controller": (
                                None
                                if controller is None or seed_selected
                                else controller.last_trace
                            ),
                            **step,
                        }
                    if match is not None:
                        record["detector_fusion"] = match.record()
                    encoded = measure("log_encode", json.dumps, record, allow_nan=False)
                    measure("output_io", gain_fp.write, encoded + "\n")
                count += 1
                if viewer:
                    search_regions = []
                    if number > 1:
                        if controller is None:
                            search_regions = [(f"{tracker.name} crop", tracker.search_box)]
                        elif locked_tracker is not None:
                            search_regions = [(f"{tracker.name} crop", locked_tracker.search_box)]
                        else:
                            search_regions = controller.search_regions
                    key = viewer.draw(
                        frame,
                        number,
                        match.nano_box if match is not None else raw if score is not None else None,
                        filtered,
                        score,
                        tracking_state + " / " + status + (
                            f"  Joint {match.product:.2f}" if match is not None and match.product is not None else ""
                        ),
                        start,
                        step_ms,
                        search_regions,
                        tracking_state,
                        prediction_points,
                    )
                    if controller and key in (ord("r"), ord("R")):
                        locked_tracker = None
                        controller.request_search()
                        print(f"Manual search requested at frame {number}", flush=True)
                if profile is not None:
                    profile.finish_frame(number, tracking_state, start)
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
            left["review_iou"] or not right["review_iou"]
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
    parser.add_argument(
        "--gain-log",
        action="store_true",
        help="Save per-frame Kalman gain, innovation, and measurement decisions",
    )
    parser.add_argument("--response-alerts", action="store_true", help="Verify measurements after a drop in the tracker response")
    parser.add_argument("--pause-on-loss", action="store_true", help="Pause the viewer on entry into recovery")
    parser.add_argument("--detector-onnx", type=Path, help="Fuse car detections from the RK3588 VisDrone simulator")
    parser.add_argument("--tracker", choices=("nano", "sgla"), default="nano",
                        help="Single-object tracker used for proposals and recovery verification")
    parser.add_argument("--detector-rknn", type=Path, help="Fuse car detections from a VisDrone model on NPU core 2")
    parser.add_argument("--profile", action="store_true", help="Record exclusive per-frame stage timings")
    parser.add_argument("--recovery-mode", choices=("full", "medium"), default="full")
    parser.add_argument("--detector-on-loss", action="store_true", help="Use VisDrone only to recover lost cars")
    parser.add_argument("--prediction-stream", action="store_true", help="Output estimates at 30 Hz")
    parser.add_argument("--live-30", action="store_true", help="Play video independently at 30 FPS with delayed VisDrone recovery")
    args = parser.parse_args()
    if args.live_30 and not (args.show and args.detector_on_loss):
        parser.error("--live-30 requires --show and --detector-on-loss")
    if args.detector_on_loss and not (args.detector_rknn or args.detector_onnx):
        parser.error("--detector-on-loss requires a detector model")
    if args.detector_rknn and (args.observer or args.runtime != "board"):
        parser.error("--detector-rknn requires board feedback mode")
    if args.detector_onnx and (args.observer or args.runtime != "simulator"):
        parser.error("--detector-onnx requires simulator feedback mode")
    if args.response_alerts and args.observer:
        parser.error("--response-alerts requires feedback mode")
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
    tracker_factory = Tracker
    if args.tracker == "sgla":
        from sglatrack.feedback import FeedbackTracker, simulator as sgla_simulator

        tracker_factory = FeedbackTracker
        candidate_dir = ART / "sglatrack/tuning/c25"
    with ExitStack() as stack:
        if args.runtime == "board":
            from rknnlite.api import RKNNLite

            if args.tracker == "sgla":
                candidate = json.loads((candidate_dir / "model.json").read_text())
                width = candidate["output_width"]
                tracker_graph = Board(stack, {"tracker": candidate["sha256"]}, directory=candidate_dir,
                             shapes={"tracker": [(1, channels, width, width) for channels in (1, 2, 2)]},
                             core_mask=RKNNLite.NPU_CORE_0)
            else:
                tracker_graph = Board(stack, original, core_mask=RKNNLite.NPU_CORE_0)
            gain = Board(
                stack,
                {"gain": manifest["sha256"]},
                directory=MODEL,
                shapes={"gain": [(1, 64, 1, 1)]},
                core_mask=RKNNLite.NPU_CORE_1,
            )
        else:
            from .backend import GainSimulator, Simulator

            if args.tracker == "sgla":
                tracker_graph = stack.enter_context(sgla_simulator(candidate_dir))
            else:
                tracker_graph = Simulator("int8", ART, export=False)
                stack.callback(tracker_graph.close)
            gain = GainSimulator(MODEL / "gain.onnx")
            stack.callback(gain.close)
        error = verify_gain(gain, manifest)
        viewer = None
        live = LivePlayback(f"{tracker_factory.name} + KalmanNet | 30 FPS live") if args.live_30 else None
        if args.show and live is None:
            viewer = DemoViewer("RK3588 " + args.runtime, f"{tracker_factory.name} + KalmanNet", args.runtime, args.pause_on_loss)
            cv2.namedWindow(viewer.title, cv2.WINDOW_NORMAL)
            stack.callback(cv2.destroyAllWindows)
        detector = None
        if args.detector_onnx:
            detector = partial(detect, stack.enter_context(detector_simulator(args.detector_onnx)))
        elif args.detector_rknn:
            path = args.detector_rknn
            graph = Board(stack, {path.stem: digest(path)}, directory=path.parent,
                          shapes={path.stem: [(1, 14, 5040)]}, core_mask=RKNNLite.NPU_CORE_2)
            detector = partial(detect_board, graph, path.stem)
        blind = args.output / "blind.csv"
        profile = Profile() if args.profile else None
        prediction_stream_enabled = args.prediction_stream or args.detector_on_loss
        started = perf_counter()
        if live is not None:
            detector = DelayedDetector(detector, stack.enter_context(ThreadPoolExecutor(max_workers=1)))
            stack.callback(detector.close)
        run = partial(replay,
            tracker_graph,
            gain,
            params,
            seed,
            blind,
            live if live is not None else viewer,
            live=live,
            feedback=not args.observer,
            video=args.video,
            coast_frames=args.coast_frames,
            response_alerts=args.response_alerts,
            detector=detector,
            detector_on_loss=args.detector_on_loss,
            tracker_factory=tracker_factory,
            profile=profile,
            prediction_output=args.output / "predictions-30hz.jsonl" if prediction_stream_enabled else None,
            recovery_mode=args.recovery_mode,
            gain_log=args.output / "gain.jsonl" if args.gain_log else None,
        )
        if live is None:
            frames = run()
        else:
            with ThreadPoolExecutor(max_workers=1) as worker:
                job = worker.submit(run)
                live.render(args.video, seed, job)
                frames = job.result()
        report = {
            "frames": frames,
            "displayed_frames": live.displayed if live is not None else None,
            "display_fps": live.fps if live is not None else None,
            "display_ticks": live.display_ticks if live is not None else None,
            "detector_requests_started": detector.started if live is not None else None,
            "detector_waiting_frames_replaced": detector.replaced if live is not None else None,
            "detector_on_loss": args.detector_on_loss,
            "recovery_mode": args.recovery_mode,
            "tracker": tracker_factory.name,
            "tracker_thresholds": {
                "tracking": tracker_factory.tracking_threshold,
                "recovery": tracker_factory.recovery_threshold,
                "refresh": tracker_factory.refresh_threshold,
            },
            "video": args.video.name,
            "replay_fps": (frames - 1) / (perf_counter() - started),
            "feedback": not args.observer,
            "response_alerts": args.response_alerts,
            "coast_frames": args.coast_frames,
            "seed": seed.tolist(),
            "runtime": args.runtime,
            "nanotrack_core": 0 if args.runtime == "board" and args.tracker == "nano" else None,
            "sglatrack_core": 0 if args.runtime == "board" and args.tracker == "sgla" else None,
            "kalmannet_core": 1 if args.runtime == "board" else None,
            "fixture_max_abs_error": error,
            "kalmannet_sha256": manifest["sha256"],
        }
        if prediction_stream_enabled:
            report["prediction_stream"] = "predictions-30hz.jsonl"
        if profile is not None:
            with (args.output / "profile.jsonl").open("x") as fp:
                for row in profile.rows:
                    fp.write(json.dumps(row) + "\n")
            report["profile"] = "profile.jsonl"
        if args.runtime == "simulator":
            report["kalmannet_onnx_sha256"] = digest(MODEL / "gain.onnx")
        if args.detector_onnx:
            report["detector_onnx_sha256"] = digest(args.detector_onnx)
        if args.detector_rknn:
            report["detector_rknn_sha256"] = digest(args.detector_rknn)
            report["detector_core"] = 2
        if args.gain_log:
            report["gain_log"] = "gain.jsonl"
        if args.audit:
            altered = args.output / "wrong-labels.csv"
            rng = np.random.default_rng(19)
            decoys = rng.uniform([0, 0, 10, 10], [1150, 620, 100, 80], size=(frames, 4))
            replay(
                tracker_graph,
                gain,
                params,
                seed,
                altered,
                reference=decoys,
                detector=detector,
                detector_on_loss=args.detector_on_loss,
                tracker_factory=tracker_factory,
                recovery_mode=args.recovery_mode,
                response_alerts=args.response_alerts,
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
