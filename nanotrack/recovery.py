"""Feedback controller for the NanoTrack + KalmanNet demo. Inputs are image pixels only."""

from collections import deque

import cv2
import numpy as np

from .data import overlap


def bounded(box, bounds):
    size = np.clip(box[2:], 10.0, bounds)
    return np.r_[np.clip(box[:2], 0.0, bounds - size), size]


def aim(tracker, box):
    tracker.size = box[2:].copy()
    tracker.center = box[:2] + tracker.size / 2


def patch(gray, box):
    x, y, w, h = np.rint(box).astype(int)
    return gray[y : y + h, x : x + w].copy()


APPEARANCE_MIN = 0.25
RECOVERY_APPEARANCE_MIN = 0.10


def appearance_score(gray, box, templates):
    """Best normalized patch match against views saved from accepted updates."""
    candidate = patch(gray, bounded(box, np.array(gray.shape[::-1])))
    if candidate.size == 0:
        return -1.0
    usable = [
        template for template, _ in templates if template.size and template.std() >= 1
    ]
    if not usable:
        return 1.0  # A textureless target has no useful correlation reference.
    if candidate.std() < 1:
        return -1.0
    scores = []
    for template in usable:
        resized = cv2.resize(candidate, (template.shape[1], template.shape[0]))
        scores.append(float(cv2.matchTemplate(resized, template, cv2.TM_CCOEFF_NORMED)[0, 0]))
    return max(scores)


def motion_map(previous, current):
    """Suppress static distractors when camera translation can be estimated reliably."""
    a, b = (
        cv2.resize(img, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA).astype(
            np.float32
        )
        for img in (previous, current)
    )
    (dx, dy), quality = cv2.phaseCorrelate(a, b)
    if quality < 0.12 or not np.isfinite([dx, dy]).all():
        return None
    aligned = cv2.warpAffine(
        previous,
        np.float32([[1, 0, 4 * dx], [0, 1, 4 * dy]]),
        (current.shape[1], current.shape[0]),
        borderMode=cv2.BORDER_REPLICATE,
    )
    return cv2.absdiff(current, aligned)


def locate(gray, anchor, templates, misses, edge=False, motion=None):
    """Look around the motion prediction while excluding implausible jumps."""
    bounds = np.array(gray.shape[::-1])
    center = anchor[:2] + anchor[2:] / 2
    radius = np.maximum(anchor[2:] * min(2 + misses * 0.7, 12), 48)
    plausible_radius = np.maximum(anchor[2:] * 3, max(4 * misses, 48))
    radius = np.minimum(radius, plausible_radius)
    lo, hi = (
        np.maximum(0, (center - radius).astype(int)),
        np.minimum(bounds, (center + radius).astype(int)),
    )
    if edge and misses >= 16:
        radius = np.minimum(radius, 192)
        lo, hi = (
            np.maximum(0, (center - radius).astype(int)),
            np.minimum(bounds, (center + radius).astype(int)),
        )
    roi = gray[lo[1] : hi[1], lo[0] : hi[0]]
    coarse = misses >= 16
    if coarse:
        roi = cv2.resize(roi, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    integral = None
    if motion is not None:
        change = motion[lo[1] : hi[1], lo[0] : hi[0]]
        if coarse:
            change = cv2.resize(
                change, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_AREA
            )
        integral = cv2.integral(change, sdepth=cv2.CV_32F)
    best = None
    if coarse:
        views = (
            (cv2.resize(v, None, fx=0.5 * scale, fy=0.5 * scale), embedding)
            for t, embedding in templates
            for v in (
                t,
                np.rot90(t),
                np.rot90(t, 2),
                np.rot90(t, 3),
                cv2.flip(t, 0),
                cv2.flip(t, 1),
            )
            for scale in (0.8, 1.0)
        )
    else:
        views = iter(templates)
    for template, embedding in views:
        h, w = template.shape
        if h > roi.shape[0] or w > roi.shape[1] or template.std() < 6:
            continue
        response = cv2.matchTemplate(roi, template, cv2.TM_CCOEFF_NORMED)
        if integral is not None:
            activity = (
                integral[h:, w:]
                - integral[:-h, w:]
                - integral[h:, :-w]
                + integral[:-h, :-w]
            ) / (w * h)
            response += 0.25 * np.clip((activity - 7) / 25, -1, 1)
            response[activity < 6] = -1
        _, peak, _, (x, y) = cv2.minMaxLoc(response)
        if peak < (0.50 if coarse else 0.60) or (best is not None and peak <= best[0]):
            continue
        response[
            max(0, y - h // 2) : y + h // 2 + 1, max(0, x - w // 2) : x + w // 2 + 1
        ] = -1
        if peak - response.max() >= (0.015 if coarse else 0.035):
            best = (
                peak,
                np.array(
                    [
                        x * (2 if coarse else 1) + lo[0],
                        y * (2 if coarse else 1) + lo[1],
                        w * (2 if coarse else 1),
                        h * (2 if coarse else 1),
                    ],
                    float,
                ),
                embedding,
            )
    return best


class Feedback:
    def __init__(self, frame, seed, tracker, estimator, coast_frames=60):
        self.coast_frames = coast_frames
        self.box = seed.copy()
        self.velocity = np.zeros(2)
        self.edge_velocity = None
        self.edge_still = 0
        self.history = deque(maxlen=3)
        self.last_center = seed[:2] + seed[2:] / 2
        self.estimator = estimator
        self.tracker = tracker
        self.templates = deque(
            [(patch(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), seed), tracker.template)],
            maxlen=5,
        )
        self.misses = 0
        self.pending = None

    def resume_from_seed_track(self, snapshots, frame_number):
        """Discard a divergent hypothesis and coast from the seed track's accepted views."""
        first_number, _, first_box = snapshots[0]
        last_number, _, box = snapshots[-1]
        elapsed = max(1, last_number - first_number)
        self.velocity = (
            (box[:2] - first_box[:2]) + (box[2:] - first_box[2:]) / 2
        ) / elapsed
        self.templates.clear()
        for _, frame, sample in snapshots:
            self.tracker.initialize(frame, sample)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            self.templates.append((patch(gray, sample), self.tracker.template))
        self.box = box.copy()
        self.misses = frame_number - last_number - 1
        self.box[:2] += self.velocity * min(self.misses, self.coast_frames)
        self.estimator.reset(box)
        self.edge_velocity = self.pending = None
        self.edge_still = 0
        self.last_center = box[:2] + box[2:] / 2

    def request_search(self):
        """Require appearance confirmation even if the current detector score is high."""
        self.misses = max(1, self.misses)
        self.pending = None

    def step(self, frame, number):
        bounds = np.array(frame.shape[1::-1])
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        motion_source = self.history[0] if len(self.history) == 3 else None
        self.history.append(gray)
        forecast = self.box.copy()
        edge = self.edge_velocity is not None
        horizon = max(80, self.coast_frames) if edge else self.coast_frames
        if self.misses < horizon:
            forecast[:2] += self.velocity
        forecast = bounded(forecast, bounds)
        aim(self.tracker, forecast)
        raw, score = self.tracker.track(frame)
        # A clipped object can score highly even when most of the target has left the frame.
        near_edge = np.any(raw[:2] < 2) or np.any(raw[:2] + raw[2:] > bounds - 2)
        raw = bounded(raw, bounds)
        visual_score = appearance_score(gray, raw, self.templates)
        visual_mismatch = visual_score < APPEARANCE_MIN
        if visual_mismatch and not self.misses:
            self.misses = 1
            self.pending = None
        motion = (
            motion_map(motion_source, gray)
            if motion_source is not None and (self.misses >= 3 or visual_mismatch)
            else None
        )
        evidence = None
        measured_center = raw[:2] + raw[2:] / 2
        if not self.misses:
            if near_edge:
                if self.edge_velocity is None:
                    self.edge_velocity = self.velocity.copy()
                self.edge_still = (
                    self.edge_still + 1
                    if np.linalg.norm(measured_center - self.last_center) < 2
                    else 0
                )
            else:
                self.edge_velocity = None
                self.edge_still = 0
            self.last_center = measured_center
        stalled = (
            near_edge
            and self.edge_still >= 3
            and self.edge_velocity is not None
            and np.linalg.norm(self.edge_velocity) > 2
        )
        if score < 0.95 or self.misses or stalled:
            anchor = self.pending if self.pending is not None else forecast
            evidence = locate(gray, anchor, self.templates, self.misses, edge, motion)
        agrees = evidence is not None and overlap(evidence[1], raw) > 0.45
        if evidence is not None and not agrees:
            aim(self.tracker, evidence[1])
            original_template = self.tracker.template
            self.tracker.template = evidence[2]
            candidate, confidence = self.tracker.track(frame)
            self.tracker.template = original_template
            if overlap(evidence[1], candidate) > 0.45 and confidence > 0.35:
                candidate = bounded(candidate, bounds)
                candidate_visual = appearance_score(gray, candidate, self.templates)
                if candidate_visual >= RECOVERY_APPEARANCE_MIN:
                    raw, score = candidate, confidence
                    visual_score = candidate_visual
                    agrees = True
        trusted = (
            (score >= 0.95 or (agrees and score > 0.35))
            and not stalled
            and visual_score >= APPEARANCE_MIN
        )
        if self.misses:
            displacement = np.linalg.norm(
                raw[:2] + raw[2:] / 2 - forecast[:2] - forecast[2:] / 2
            )
            plausible = displacement <= max(
                3 * np.max(forecast[2:]), 4 * self.misses, 48
            )
            trusted = (
                agrees
                and score > 0.35
                and visual_score >= RECOVERY_APPEARANCE_MIN
                and plausible
            )
            current = raw if trusted else None
            trusted = (
                current is not None
                and self.pending is not None
                and overlap(current, self.pending) > 0.35
            )
            self.pending = current
        if trusted:
            recovered = self.misses > 0
            if recovered:
                self.edge_velocity = None
                self.edge_still = 0
                self.estimator.reset(raw)
                self.velocity = np.zeros(2)
            filtered = bounded(self.estimator.update(raw), bounds)
            delta = filtered[:2] + filtered[2:] / 2 - self.box[:2] - self.box[2:] / 2
            if not recovered:
                self.velocity = 0.45 * self.velocity + 0.55 * np.clip(
                    delta, -self.box[2:], self.box[2:]
                )
            self.misses = 0
            self.pending = None
            self.box = filtered
            if recovered or (number % 8 == 0 and score > 0.90):
                self.tracker.initialize(frame, raw)
                if not near_edge:
                    self.templates.append((patch(gray, raw), self.tracker.template))

            state = "Reacquired" if recovered else "Tracking"
        else:
            if stalled and not self.misses:
                self.velocity = self.edge_velocity.copy()
            self.misses += 1
            self.box = forecast
            state = (
                "Confirming"
                if self.pending is not None
                else ("Coasting" if self.misses <= horizon else "Searching")
            )
        aim(self.tracker, self.box)
        return raw, score, self.box, state, visual_score
