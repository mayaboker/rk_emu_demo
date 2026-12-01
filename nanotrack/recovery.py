"""Feedback controller for the NanoTrack + KalmanNet demo. Inputs are image pixels only."""

from collections import deque

import cv2
import numpy as np

from .data import overlap
from .profiling import measure
from .visdrone import associate


def bounded(box, bounds):
    size = np.clip(box[2:], 10.0, bounds)
    return np.r_[np.clip(box[:2], 0.0, bounds - size), size]


def aim(tracker, box):
    tracker.aim(box)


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


def camera_transform(previous, current, box):
    """Fit previous-to-current background motion with unit scale."""
    h, w = previous.shape
    mask = np.full((h, w), 255, np.uint8)
    # Camera estimation runs on half-resolution frames. Exclude the car with context.
    x, y, bw, bh = np.asarray(box) / 2
    cv2.rectangle(mask, (int(x - bw / 4), int(y - bh / 4)),
                  (int(x + 1.25 * bw), int(y + 1.25 * bh)), 0, -1)
    points = cv2.goodFeaturesToTrack(previous, 240, 0.015, 9, mask=mask)
    if points is None or len(points) < 12:
        return None
    found, status, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None)
    if found is None:
        return None
    valid = status.ravel().astype(bool)
    src, dst = points[valid, 0], found[valid, 0]
    if len(src) < 12:
        return None
    _, consensus = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                                ransacReprojThreshold=1.5)
    if consensus is None:
        return None
    keep = consensus.ravel().astype(bool)
    if keep.sum() < max(12, len(src) * 0.55):
        return None
    a, b = src[keep], dst[keep]
    if cv2.contourArea(cv2.convexHull(a)) < 0.08 * w * h:
        return None
    # Refit the consensus as rotation and translation only.
    ac, bc = a - a.mean(axis=0), b - b.mean(axis=0)
    angle = np.arctan2(np.sum(ac[:, 0] * bc[:, 1] - ac[:, 1] * bc[:, 0]), np.sum(ac * bc))
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, -s], [s, c]], dtype=float)
    if np.median(np.linalg.norm(ac @ rotation.T - bc, axis=1)) > 1.5:
        return None
    # pyrDown samples full-resolution pixels at even coordinates.
    shift = 2 * (b.mean(axis=0) - rotation @ a.mean(axis=0))
    return np.column_stack((rotation, shift))


def move_box(box, transform):
    """Carry the center into the new frame, preserving tracked width and height."""
    moved = box.copy()
    center = box[:2] + box[2:] / 2
    moved[:2] = transform[:, :2] @ center + transform[:, 2] - box[2:] / 2
    return moved


def motion_map(previous, current, transforms):
    if any(matrix is None for matrix in transforms):
        return None
    combined = np.eye(3)
    for matrix in transforms:
        combined[:2] = matrix @ combined
    size = current.shape[::-1]
    aligned = cv2.warpAffine(previous, combined[:2], size)
    valid = cv2.warpAffine(np.full_like(previous, 255), combined[:2], size)
    change = cv2.absdiff(current, aligned)
    change[valid != 255] = 0
    return change


def recovery_bounds(bounds, anchor, misses, edge):
    center = anchor[:2] + anchor[2:] / 2
    radius = np.maximum(anchor[2:] * min(2 + misses * 0.7, 12), 48)
    plausible_radius = np.maximum(anchor[2:] * 3, max(4 * misses, 48))
    radius = np.minimum(radius, plausible_radius)
    if edge and misses >= 16:
        radius = np.minimum(radius, 192)
    lo = np.maximum(0, (center - radius).astype(int))
    hi = np.minimum(bounds, (center + radius).astype(int))
    return lo, hi


def locate(gray, lo, hi, templates, misses, motion, *, expanded=True):
    """Match saved views inside the recovery search area."""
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
            for v in ((
                t,
                np.rot90(t),
                np.rot90(t, 2),
                np.rot90(t, 3),
                cv2.flip(t, 0),
                cv2.flip(t, 1),
            ) if expanded else (t,))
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
            response += 0.25 * np.clip((activity - 7) / 25, 0, 1)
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


class ResponseHistory:
    def __init__(self):
        self.accepted = deque(maxlen=30)

    def threshold(self):
        if len(self.accepted) == self.accepted.maxlen:
            return float(np.median(self.accepted)) * 0.5
        return None


ALERT_APPEARANCE_MIN = 0.45


class Feedback:
    def __init__(self, frame, seed, tracker, estimator, coast_frames=60, diagnostics=False, response_alerts=False, scan_worker=None):
        self.scan_worker = scan_worker
        self.last_scan_frame = None
        self.failed_scans = 0
        self.response_alerts = response_alerts
        self.responses = ResponseHistory()
        self.coast_frames = coast_frames
        self.diagnostics = diagnostics
        self.box = seed.copy()
        self.velocity = np.zeros(2)
        self.velocity_samples = deque(maxlen=5)
        self.edge_velocity = None
        self.edge_still = 0
        self.history = deque([cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)], maxlen=3)
        self.transforms = deque(maxlen=3)
        self.last_center = seed[:2] + seed[2:] / 2
        self.estimator = estimator
        self.tracker = tracker
        self.templates = deque(
            [(patch(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), seed), tracker.template)],
            maxlen=5,
        )
        self.misses = 0
        self.pending = None
        self.detector_pending = None
        self.last_accepted = False
        self.last_reason = "seed"
        self.last_trace = None
        self.last_siamese = None

    def resume_from_seed_track(self, snapshots, box, velocity):
        """Restore trusted views and the last accepted seed-track motion."""
        self.responses.accepted.clear()
        self.velocity = velocity.copy()
        self.velocity_samples.clear()
        self.templates.clear()
        for _, frame, sample in snapshots:
            measure("template_cpu", self.tracker.initialize, frame, sample)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            self.templates.append((patch(gray, sample), self.tracker.template))
        self.box = box.copy()
        self.misses = 1
        self.estimator.reset(box)
        self.edge_velocity = self.pending = self.detector_pending = None
        self.edge_still = 0
        self.last_center = box[:2] + box[2:] / 2

    def request_search(self):
        """Require appearance confirmation even if the current detector score is high."""
        self.misses = max(1, self.misses)
        self.pending = self.detector_pending = None

    def step(self, frame, number, gray, transform, detections=None, loss_detector=None, frame_gap=1):
        bounds = np.array(frame.shape[1::-1])
        box_before = self.box.copy()
        velocity_before = self.velocity.copy()
        misses_before = self.misses
        views_before = len(self.templates)
        previous_measured_center = self.last_center.copy()
        pending_before = None if self.pending is None else self.pending.copy()
        motion_source = self.history[0] if len(self.history) == 3 else None
        self.history.append(gray)
        self.transforms.append(transform)
        camera_box = self.box.copy()
        if transform is not None:
            camera_box = move_box(self.box, transform)
            measure("kalman_cpu", self.estimator.move_camera, transform)
            self.velocity = transform[:, :2] @ self.velocity
            for sample in self.velocity_samples:
                sample[:] = transform[:, :2] @ sample
            self.last_center = transform[:, :2] @ self.last_center + transform[:, 2]
            if self.edge_velocity is not None:
                self.edge_velocity = transform[:, :2] @ self.edge_velocity
        forecast = camera_box.copy()
        edge = self.edge_velocity is not None
        horizon = max(80, self.coast_frames) if edge else self.coast_frames
        keep_moving = loss_detector is not None or self.misses < horizon
        if keep_moving:
            forecast[:2] += self.velocity * frame_gap
        forecast = bounded(forecast, bounds)
        self.prediction_points = (camera_box[:2] + camera_box[2:] / 2, forecast[:2] + forecast[2:] / 2)
        if self.pending is not None:
            if transform is not None:
                self.pending = move_box(self.pending, transform)
            if keep_moving:
                self.pending[:2] += self.velocity * frame_gap
            self.pending = bounded(self.pending, bounds)
        detector_anchor = self.detector_pending
        if detector_anchor is not None:
            detector_anchor = detector_anchor.copy()
            if transform is not None:
                detector_anchor = move_box(detector_anchor, transform)
            if keep_moving:
                detector_anchor[:2] += self.velocity * frame_gap
            detector_anchor = bounded(detector_anchor, bounds)

        anchor = self.pending if self.pending is not None else forecast
        if detector_anchor is not None:
            anchor = detector_anchor
        # Known recovery frames can scan the same image while the first SOT pass runs.
        scan_due = (
            self.scan_worker is None or not misses_before or self.pending is not None
            or self.last_scan_frame is None or number - self.last_scan_frame >= 3
        )

        def scan(lo, hi, views, misses, previous, transforms, expanded):
            motion = motion_map(previous, gray, transforms) if previous is not None else None
            return motion, locate(gray, lo, hi, views, misses, motion, expanded=expanded)

        future = None
        if loss_detector is None and self.scan_worker is not None and scan_due and misses_before:
            lo, hi = recovery_bounds(bounds, anchor, self.misses, edge)
            expanded = self.failed_scans >= 3 or self.pending is not None
            views = tuple(self.templates)
            future = self.scan_worker.submit(
                scan, lo, hi, views if expanded else views[-3:], self.misses,
                motion_source if self.misses >= 3 else None, tuple(self.transforms), expanded,
            )
        sot_ran = loss_detector is None or not misses_before
        self.search_regions = []
        initial_siamese = None
        if sot_ran:
            aim(self.tracker, forecast)
            raw, score = measure("sot_cpu", self.tracker.track, frame)
            self.search_regions.append((f"{self.tracker.name} crop", self.tracker.search_box))
            match = measure("association", associate, raw, score, detections) if detections is not None else None
            if match is not None:
                raw = match.measurement
            margin = self.tracker.margin
            initial_siamese = self.tracker.last_diagnostic
            # A clipped object can score highly after most of it leaves the frame.
            near_edge = np.any(raw[:2] < 2) or np.any(raw[:2] + raw[2:] > bounds - 2)
            raw = bounded(raw, bounds)
            visual_score = measure("appearance", appearance_score, gray, raw, self.templates)
        else:
            raw, score, match, margin = forecast.copy(), 0.0, None, None
            near_edge, visual_score = False, None
        initial_margin = margin
        threshold = self.responses.threshold() if self.response_alerts else None
        alert = margin is not None and threshold is not None and margin < threshold
        initial_raw = raw.copy()
        initial_score = score if sot_ran else None
        initial_visual = visual_score
        visual_mismatch = visual_score is not None and visual_score < APPEARANCE_MIN
        if visual_mismatch and not self.misses:
            self.misses = 1
            self.pending = None
        motion = (
            measure("motion_map", motion_map, motion_source, gray, self.transforms)
            if loss_detector is None and self.scan_worker is None and motion_source is not None and (self.misses >= 3 or visual_mismatch)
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
        scanned = loss_detector is None and scan_due and bool(score < self.tracker.tracking_threshold or self.misses or stalled)
        if scanned:
            lo, hi = recovery_bounds(bounds, anchor, self.misses, edge)
            self.search_regions.append(("Recovery scan", (*lo, *(hi - lo))))
            self.last_scan_frame = number
            if future is not None:
                motion, evidence = measure("recovery_scan", future.result)
            elif self.scan_worker is not None:
                expanded = self.failed_scans >= 3
                views = tuple(self.templates)
                motion, evidence = measure(
                    "recovery_scan", scan, lo, hi, views if expanded else views[-3:],
                    self.misses, motion_source if self.misses >= 3 or visual_mismatch else None,
                    tuple(self.transforms), expanded,
                )
            else:
                evidence = measure("recovery_scan", locate, gray, lo, hi, self.templates, self.misses, motion)
        agrees = evidence is not None and overlap(evidence[1], raw) > 0.45
        verification = None
        final_siamese = initial_siamese
        consecutive_patch_score = None
        confirmed_by_previous_view = False

        def previous_view_score(candidate, confidence, saved_view_score):
            if not (
                self.response_alerts and self.misses >= 16 and pending_before is not None
                and saved_view_score < RECOVERY_APPEARANCE_MIN and confidence >= self.tracker.tracking_threshold
                and motion is not None and evidence[0] >= 0.65
                and overlap(candidate, self.pending) > 0.35
            ):
                return None
            prior_patch = patch(self.history[-2], pending_before)
            if prior_patch.size and prior_patch.std() >= 6:
                return measure("appearance", appearance_score, gray, candidate, [(prior_patch, None)])
            return None

        if agrees:
            consecutive_patch_score = previous_view_score(raw, score, visual_score)
            confirmed_by_previous_view = consecutive_patch_score is not None and consecutive_patch_score >= 0.40
        elif evidence is not None:
            aim(self.tracker, evidence[1])
            original_template = self.tracker.template
            self.tracker.template = evidence[2]
            candidate, confidence = measure("sot_cpu", self.tracker.track, frame)
            self.search_regions.append(("Verify crop", self.tracker.search_box))
            candidate_match = measure("association", associate, candidate, confidence, detections) if detections is not None else None
            if candidate_match is not None:
                candidate = candidate_match.measurement
            verification = {
                "box_xywh": np.asarray(candidate).tolist(),
                "network_score": confidence,
                "evidence_overlap": overlap(evidence[1], candidate),
            }
            if self.diagnostics:
                verification["appearance_score"] = measure(
                    "appearance", appearance_score, gray, candidate, self.templates
                )
                verification["siamese"] = self.tracker.last_diagnostic
            self.tracker.template = original_template
            if overlap(evidence[1], candidate) > 0.45 and confidence > self.tracker.recovery_threshold and (candidate_match is None or candidate_match.supported):
                candidate = bounded(candidate, bounds)
                candidate_visual = measure("appearance", appearance_score, gray, candidate, self.templates)
                consecutive_patch_score = previous_view_score(candidate, confidence, candidate_visual)
                confirmed_by_previous_view = consecutive_patch_score is not None and consecutive_patch_score >= 0.40
                if candidate_visual >= RECOVERY_APPEARANCE_MIN or confirmed_by_previous_view:
                    raw, score = candidate, confidence
                    match = candidate_match
                    visual_score = candidate_visual
                    agrees = True
                    final_siamese = self.tracker.last_diagnostic
                    margin = self.tracker.margin
        trusted = (
            (score >= self.tracker.tracking_threshold or (agrees and score > self.tracker.recovery_threshold))
            and not stalled
            and visual_score >= APPEARANCE_MIN
        )
        misses_for_gate = self.misses
        displacement = np.linalg.norm(
            raw[:2] + raw[2:] / 2 - forecast[:2] - forecast[2:] / 2
        )
        allowed = max(3 * np.max(forecast[2:]), 4 * self.misses, 48)
        plausible = displacement <= allowed
        if alert:
            trusted = trusted and plausible and (visual_score >= ALERT_APPEARANCE_MIN or agrees)
        pending_overlap = (
            None if pending_before is None else overlap(raw, self.pending)
        )
        if self.misses:
            trusted = (
                agrees
                and score > self.tracker.recovery_threshold
                and (visual_score >= RECOVERY_APPEARANCE_MIN or confirmed_by_previous_view)
                and plausible
                # A distant recovery candidate also needs a normal appearance match.
                and (self.misses < 16 or displacement <= max(forecast[2:]) or visual_score >= APPEARANCE_MIN)
            )
            current = raw if trusted and (match is None or match.supported) else None
            trusted = (
                current is not None
                and self.pending is not None
                and overlap(current, self.pending) > 0.35
            )
            self.pending = current
        if self.scan_worker is not None:
            if trusted:
                self.failed_scans = 0
            elif scanned and self.pending is None:
                self.failed_scans += 1
        self.last_match = match
        if match is not None and not match.supported:
            trusted = False
        detector_ran = False
        detector_return = False
        detector_roi = None
        detector_source_frame = None
        delayed_verification = None
        delayed = hasattr(loss_detector, "search")
        if delayed:
            detector_displacement = self.velocity * frame_gap if keep_moving else np.zeros(2)
            loss_detector.advance(number, transform, detector_displacement)
        if loss_detector is not None and not trusted:
            lo, hi = recovery_bounds(bounds, anchor, self.misses, edge)
            # Expand only the detector crop. Its network input size is fixed,
            # so very wide searches sacrifice detail on small cars.
            if detector_anchor is None:
                padding = min(128, 2 * max(0, self.misses - 16))
                lo = np.maximum(0, lo - padding)
                hi = np.minimum(bounds, hi + padding)
            self.search_regions.append(("VisDrone crop", (*lo, *(hi - lo))))
            detector_roi = [*map(int, lo), *map(int, hi - lo)]
            detector_ran = True
            crop = frame[lo[1]:hi[1], lo[0]:hi[0]]
            if delayed:
                cars, detector_source_frame, detector_ran = loss_detector.search(crop, lo)
            else:
                cars = measure("detector_cpu", loss_detector, crop)
                detector_source_frame = number
            prior = detector_anchor

            best = None
            for detection in cars or ():
                if detection["cls"] != 3 or detection["conf"] < 0.40:
                    continue
                box = np.asarray(detection["xyxy"], dtype=float).copy()
                box[2:] -= box[:2]
                if not delayed:
                    box[:2] += lo
                if np.any(box[2:] <= 0):
                    continue
                box = bounded(box, bounds)
                offset = box[:2] + box[2:] / 2 - forecast[:2] - forecast[2:] / 2
                distance = np.linalg.norm(offset)
                if distance > allowed:
                    continue
                confirmed = prior is not None and overlap(box, prior) > 0.35
                rank = (confirmed, detection["conf"], -distance)
                if best is None or rank > best[0]:
                    best = rank, box, detection
            self.detector_pending = prior if cars is None else None if best is None else best[1]
            confirmed_box = None
            if delayed and best is not None:
                aim(self.tracker, best[1])
                proposal, proposal_score = measure("sot_cpu", self.tracker.track, frame)
                self.search_regions.append(("Verify crop", self.tracker.search_box))
                proposal = bounded(proposal, bounds)
                age = number - detector_source_frame
                center = proposal[:2] + proposal[2:] / 2
                delayed_verification = {
                    "projected_xywh": best[1].tolist(),
                    "verified_xywh": proposal.tolist(),
                    "score": proposal_score,
                }
                if proposal_score >= self.tracker.tracking_threshold:
                    confirmed_box = proposal
                    score = proposal_score
                    sot_ran = True
                    final_siamese = self.tracker.last_diagnostic
                    if age > 0:
                        movement = (center - best[2]["camera_only_center"]) / age
                        self.velocity = np.clip(movement, -proposal[2:] / 2, proposal[2:] / 2)
            elif best is not None and best[0][0]:
                confirmed_box = best[1]
            if confirmed_box is not None:
                raw = confirmed_box
                visual_score = None
                near_edge = np.any(raw[:2] < 2) or np.any(raw[:2] + raw[2:] > bounds - 2)
                detector_return = trusted = True
                if delayed:
                    loss_detector.reset()
        else:
            self.detector_pending = None
        if trusted:
            recovered = self.misses > 0
            if recovered:
                self.edge_velocity = None
                self.edge_still = 0
                self.estimator.reset(raw)
                self.velocity_samples.clear()
                if loss_detector is None:
                    self.velocity = np.zeros(2)
            filtered = bounded(measure("kalman_cpu", self.estimator.update, raw), bounds)
            delta = filtered[:2] + filtered[2:] / 2 - camera_box[:2] - camera_box[2:] / 2
            if not recovered:
                movement = np.clip(delta / frame_gap, -self.box[2:], self.box[2:])
                if loss_detector is None:
                    self.velocity = 0.45 * self.velocity + 0.55 * movement
                elif not near_edge:
                    # Two fully visible boxes are needed to measure a clean displacement.
                    previous_clipped = (
                        np.any(box_before[:2] < 2)
                        or np.any(box_before[:2] + box_before[2:] > bounds - 2)
                    )
                    if not previous_clipped:
                        self.velocity_samples.append(movement)
                        if len(self.velocity_samples) >= 3:
                            self.velocity = np.median(self.velocity_samples, axis=0)
            self.misses = 0
            self.pending = self.detector_pending = None
            self.box = filtered
            if self.response_alerts and not detector_return:
                self.responses.accepted.append(margin)
            refresh = recovered or (not alert and number % 8 == 0 and score > self.tracker.refresh_threshold)
            if refresh:
                measure("template_cpu", self.tracker.initialize, frame, raw)
                if detector_return:
                    self.templates.clear()
                if detector_return or not near_edge or confirmed_by_previous_view:
                    self.templates.append((patch(gray, raw), self.tracker.template))

            state = "Reacquired" if recovered else "Tracking"
            self.last_accepted = True
            self.last_reason = ("detector_confirmed_return" if detector_return else
                                "confirmed_return" if recovered else "accepted")
        else:
            if stalled and not self.misses:
                self.velocity = self.edge_velocity.copy()
            self.misses += 1
            self.box = forecast
            state = (
                "Confirming"
                if self.pending is not None or self.detector_pending is not None
                else ("Coasting" if self.misses <= horizon else "Searching")
            )
            self.last_accepted = False
            if self.detector_pending is not None:
                self.last_reason = "awaiting_detector_confirmation"
            elif self.pending is not None:
                self.last_reason = "awaiting_confirmation"
            elif match is not None and not match.supported:
                self.last_reason = "low_joint_score"
            elif not sot_ran:
                self.last_reason = "waiting_for_detector"
            elif visual_score < APPEARANCE_MIN:
                self.last_reason = "appearance_mismatch"
            elif alert:
                self.last_reason = "response_unconfirmed"
            elif stalled:
                self.last_reason = "edge_stall"
            elif score < self.tracker.tracking_threshold:
                self.last_reason = "low_network_score"
            else:
                self.last_reason = "recovery_unconfirmed"
        aim(self.tracker, self.box)
        if self.diagnostics:
            self.last_siamese = final_siamese
            self.last_trace = {
                "loss_detector_ran": detector_ran,
                "loss_detector_roi_xywh": detector_roi,
                "loss_detector_source_frame": detector_source_frame,
                "delayed_detector_verification": delayed_verification,
                "detector_pending_xywh": None if self.detector_pending is None else self.detector_pending.tolist(),
                "consecutive_patch_score": consecutive_patch_score,
                "confirmed_by_previous_view": confirmed_by_previous_view,
                "response_alert": alert,
                "initial_margin": initial_margin,
                "alert_threshold": threshold,
                "template_refreshed": bool(trusted and refresh),
                "previous_estimate_xywh": box_before.tolist(),
                "forecast_xywh": forecast.tolist(),
                "velocity_xy_px_per_frame": velocity_before.tolist(),
                "next_velocity_xy_px_per_frame": self.velocity.tolist(),
                "velocity_samples": len(self.velocity_samples),
                "misses_before": misses_before,
                "misses_for_gate": misses_for_gate,
                "initial_proposal_xywh": initial_raw.tolist(),
                "initial_network_score": initial_score,
                "sot_ran": sot_ran,
                "initial_appearance_score": initial_visual,
                "saved_views": views_before,
                "recovery_scan_ran": scanned,
                "camera_motion_available": motion is not None,
                "appearance_mismatch": visual_mismatch,
                "edge_stall": bool(stalled),
                "appearance_candidate": None if evidence is None else {
                    "score": float(evidence[0]),
                    "box_xywh": evidence[1].tolist(),
                    "overlap_with_initial_proposal": overlap(evidence[1], initial_raw),
                },
                "verification": verification,
                "motion_gate": {
                    "applied": bool(misses_for_gate or alert),
                    "center_distance_px": float(displacement),
                    "allowed_distance_px": float(allowed),
                    "inside": bool(plausible),
                },
                "temporal_agreement": {
                    "previous_measured_center_xy": previous_measured_center.tolist(),
                    "proposal_center_move_px": float(
                        np.linalg.norm(raw[:2] + raw[2:] / 2 - previous_measured_center)
                    ),
                    "proposal_vs_previous_estimate_iou": overlap(raw, box_before),
                    "previous_pending_xywh": None if pending_before is None else pending_before.tolist(),
                    "proposal_vs_pending_iou": pending_overlap,
                    "pending_after_xywh": None if self.pending is None else self.pending.tolist(),
                },
            }
        return raw, score if sot_ran else None, self.box, state, visual_score
