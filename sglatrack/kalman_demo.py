"""Show raw, gated Kalman and annotation boxes for the selected ROCK 5B tracker."""

import argparse
from collections import deque
from contextlib import ExitStack
from time import perf_counter

import cv2
import numpy as np

from nanotrack.data import TEST, labels, overlap, visible
from nanotrack.viewer import PlaybackStopped, Viewer
from sglatrack.tuning.display import pipelined_display


class BoxFilter:
    """Constant velocity on center and size; time is measured in video frames."""

    min_score = 0.14
    recovery_score = 0.22

    def __init__(self, box, max_coast_frames=15):
        if max_coast_frames < 1:
            raise ValueError("coast frames must be positive")
        self.max_coast_frames = max_coast_frames
        self.F = np.eye(8)
        self.F[:4, 4:] = np.eye(4)
        self.reset(box)

    def reset(self, box):
        self.missed = 0
        self.pending = None
        self.status = "Initialized"
        self.x = np.zeros(8)
        self.x[:4] = self.measure(box)
        self.P = np.diag(np.tile(np.maximum(1.0, self.x[2:4]), 4) ** 2 * 0.04)

    @staticmethod
    def measure(box):
        return np.r_[box[:2] + box[2:] / 2, box[2:]]

    def update(self, raw, bounds, confidence, appearance_ok, rediscovered=False):
        bounds = np.asarray(bounds)
        prev_size = self.x[2:4].copy()
        scale = np.tile(prev_size, 2)
        if self.missed >= self.max_coast_frames:
            self.x[4:6] = 0
        previous = self.x.copy()
        self.x = self.F @ self.x
        if self.missed < self.max_coast_frames:
            self.P = self.F @ self.P @ self.F.T + np.diag(
                np.tile(np.maximum(0.3, 0.04 * scale), 2) ** 2
            )
        self.x[2:4] = np.clip(self.x[2:4], 2, bounds)
        accepted = False
        threshold = self.recovery_score if self.missed else self.min_score
        if (
            appearance_ok
            and np.isfinite(confidence)
            and confidence >= threshold
            and np.isfinite(raw).all()
            and np.all(raw[2:] > 0)
        ):
            delta = self.measure(raw) - self.x[:4]
            ratio = raw[2:] / self.x[2:4]
            R = np.diag(np.maximum(1.0, 0.10 * scale) ** 2)
            S = self.P[:4, :4] + R
            accepted = (
                np.linalg.norm(delta[:2] / prev_size) <= (1.25 if self.missed else 0.8)
                and np.all((ratio >= 1 / 1.65) & (ratio <= 1.65))
                and delta @ np.linalg.solve(S, delta) <= 18.5
            )
            relocate = rediscovered and self.missed >= 3 and not accepted
            previous_candidate = self.pending
            if (accepted or relocate) and self.missed:
                candidate = self.measure(raw)
                expected_step = self.x[4:6]
                consistent = (
                    self.pending is not None
                    and np.linalg.norm(
                        (candidate[:2] - self.pending[:2] - expected_step) / prev_size
                    )
                    <= 0.5
                    and np.all(np.abs(np.log(candidate[2:] / self.pending[2:])) < 0.35)
                )
                self.pending = candidate
                accepted = consistent
            else:
                self.pending = None
            if accepted:
                if relocate:
                    self.reset(raw)
                    self.x[4:6] = candidate[:2] - previous_candidate[:2]
                    self.status = "Reacquired"
                    return raw.copy(), True
                gain = np.linalg.solve(S, self.P[:4, :]).T
                self.x += gain @ delta
                self.P -= gain @ self.P[:4, :]
                self.P = (self.P + self.P.T) * 0.5
        else:
            self.pending = None
        if accepted:
            self.status = "Reacquired" if self.missed else "Tracking"
            self.missed = 0
            self.pending = None
        else:
            self.missed += 1
            self.x[2:4] = prev_size
            self.x[6:] = 0
            self.status = f"Coasting {self.missed}/{self.max_coast_frames}"
            if self.missed > self.max_coast_frames:
                self.x[:2] = previous[:2]
                self.x[4:6] = 0
                self.status = "Lost - holding"
            if self.pending is not None:
                self.status = "Confirming 1/2"
        size = np.clip(self.x[2:4], 2, bounds)
        corner = np.clip(self.x[:2] - size / 2, 0, bounds - size)
        self.x[:4] = np.r_[corner + size / 2, size]
        return np.r_[corner, size], accepted


def appearance(frame, box):
    """Use the central part of the box to limit background in the color signature."""
    if not np.isfinite(box).all() or np.any(box[2:] <= 0):
        return None
    size = np.asarray(frame.shape[1::-1])
    lo = np.clip(np.floor(box[:2] + 0.15 * box[2:]).astype(int), 0, size)
    hi = np.clip(np.ceil(box[:2] + 0.85 * box[2:]).astype(int), 0, size)
    patch = frame[lo[1] : hi[1], lo[0] : hi[0]]
    if not patch.size:
        return None
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [6, 3, 4], [0, 180, 0, 256, 0, 256])
    return hist.ravel() / hist.sum()


def gray_patch(frame, box):
    x, y, w, h = np.rint(box).astype(int)
    roi = frame[max(0, y) : max(0, y + h), max(0, x) : max(0, x + w)]
    return cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.size else None


def find_nearby(frame, predicted, template, missed):
    """Search a bounded neighborhood for a distinct match to the last trusted patch."""
    if template is None or template.std() < 6:
        return None
    h, w = template.shape
    radius = np.minimum(
        384, np.maximum([w, h], predicted[2:]) * min(10, 2 + missed / 3)
    )
    center = predicted[:2] + predicted[2:] / 2
    lo = np.maximum(0, (center - radius).astype(int))
    hi = np.minimum(frame.shape[1::-1], (center + radius).astype(int))
    region = frame[lo[1] : hi[1], lo[0] : hi[0]]
    if region.shape[0] < h or region.shape[1] < w:
        return None
    response = cv2.matchTemplate(
        cv2.cvtColor(region, cv2.COLOR_BGR2GRAY), template, cv2.TM_CCOEFF_NORMED
    )
    _, best, _, (x, y) = cv2.minMaxLoc(response)
    if best < 0.68:
        return None
    response[
        max(0, y - h // 2) : y + h // 2 + 1, max(0, x - w // 2) : x + w // 2 + 1
    ] = -1
    if response.max() > best - 0.04:
        return None
    return best, np.array([x + lo[0], y + lo[1], w, h], dtype=float)


class ComparisonViewer(Viewer):
    def show(self, frame, name, number, raw, filtered, truth, status, ms, start):
        colors = ((0, 165, 255), (235, 70, 230), (100, 245, 85))
        for box, color, thick in zip(
            (truth, raw, filtered), colors, (7, 4, 1), strict=True
        ):
            if box is not None:
                x, y, w, h = np.rint(box).astype(int)
                cv2.rectangle(
                    frame, (x, y), (x + w - 1, y + h - 1), color, thick, cv2.LINE_AA
                )
        if ms is None:
            self.durations.clear()
        else:
            self.durations.append(ms)
        fps = f"{1000 / np.mean(self.durations):.1f}" if self.durations else "--"
        cv2.rectangle(frame, (8, 8), (678, 82), (24, 24, 24), -1)

        def label(text, x, y, color):
            cv2.putText(
                frame,
                text,
                (x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.61,
                color,
                1,
                cv2.LINE_AA,
            )

        label(
            f"{name}  #{number}   Tracking FPS {fps}    {status}",
            18,
            35,
            (240, 240, 240),
        )
        for x, title, color, box in zip(
            (18, 182, 410),
            ("Ground truth", "Raw", "Kalman"),
            colors,
            (truth, raw, filtered),
            strict=True,
        ):
            if title != "Ground truth":
                value = (
                    f"{overlap(box, truth):.3f}"
                    if truth is not None and box is not None and ms is not None
                    else "--"
                )
                title += f" IoU {value}"
            label(title, x, 66, color)
        self.present(frame, start)


def main():
    from nanotrack.board import DATA, VIDEO
    from sglatrack.tuning.board import open_candidate
    from sglatrack.tuning.stream import Car1Stream

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--coast-frames", type=int, default=15)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    viewer = ComparisonViewer(args.candidate, "SGLATrack Kalman")
    with ExitStack() as stack:
        board, factory = open_candidate(stack, args.candidate)
        cv2.namedWindow(viewer.title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(viewer.title, 960, 540)
        stack.callback(cv2.destroyAllWindows)
        stream = stack.enter_context(Car1Stream(VIDEO))

        def track(sink):
            rejected = updates = recoveries = longest_gap = verified = 0
            for name, start, end in TEST:
                truth = labels(DATA, name)
                tracker = factory(board)
                for i, frame in enumerate(
                    stream.segment(DATA, VIDEO, name, start, end)
                ):
                    now = perf_counter()
                    if i == 0:
                        box = truth[0].copy()
                        tracker.initialize(frame, box)
                        kalman = BoxFilter(box, args.coast_frames)
                        reference = appearance(frame, box)
                        recent = reference
                        patches = deque([gray_patch(frame, box)], maxlen=4)
                        raw, ms, status = None, None, "Initialized"
                    else:
                        proposal = None
                        if kalman.missed >= 3:
                            candidates = [
                                match
                                for patch in patches
                                if (
                                    match := find_nearby(
                                        frame, box, patch, kalman.missed
                                    )
                                )
                                is not None
                            ]
                            if candidates:
                                _, proposal = max(
                                    candidates, key=lambda match: match[0]
                                )
                        if proposal is not None:
                            tracker.box = proposal
                        raw, confidence = tracker.track(frame)
                        signature = appearance(frame, raw)
                        matches = (
                            signature is not None
                            and reference is not None
                            and min(
                                cv2.compareHist(
                                    ref, signature, cv2.HISTCMP_BHATTACHARYYA
                                )
                                for ref in (reference, recent)
                            )
                            <= 0.80
                        )
                        box, ok = kalman.update(
                            raw,
                            frame.shape[1::-1],
                            confidence,
                            matches,
                            proposal is not None and overlap(raw, proposal) >= 0.5,
                        )
                        longest_gap = max(longest_gap, kalman.missed)
                        recoveries += int(kalman.status == "Reacquired")
                        if (
                            kalman.status == "Reacquired"
                            and visible(truth[i])
                            and overlap(box, truth[i]) >= 0.5
                        ):
                            verified += 1
                        if ok and confidence >= kalman.recovery_score:
                            recent = 0.85 * recent + 0.15 * signature
                            if i % 8 == 0:
                                patches.append(gray_patch(frame, raw))
                        tracker.box = box
                        rejected += int(not ok)
                        updates += 1
                        ms = (perf_counter() - now) * 1000
                        status = kalman.status
                    draw_raw = (
                        raw
                        if raw is not None
                        and np.isfinite(raw).all()
                        and np.all(raw[2:] > 0)
                        else None
                    )
                    sink.show(
                        frame,
                        name,
                        start + i,
                        draw_raw,
                        box,
                        truth[i] if visible(truth[i]) else None,
                        status,
                        ms,
                        now,
                    )
            return updates, rejected, recoveries, longest_gap, verified

        start = perf_counter()
        updates, rejected, recoveries, longest_gap, verified = pipelined_display(
            viewer, track
        )
        print(
            f"{updates} updates, {rejected} prediction-only, {recoveries} confirmed returns ({verified} with visible IoU >= 0.5), longest gap {longest_gap} frames, {updates / (perf_counter() - start):.2f} playback FPS",
            flush=True,
        )


if __name__ == "__main__":
    try:
        main()
    except PlaybackStopped:
        print("Playback closed.", flush=True)
