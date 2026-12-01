"""Clocked playback and one-in-flight detector requests for live feedback."""
from threading import Condition
from time import perf_counter, sleep

import cv2
import numpy as np

from .recovery import bounded


class DelayedDetector:
    def __init__(self, detector, worker):
        self.detector = detector
        self.condition = Condition()
        self.waiting = None
        self.ready = None
        self.closed = False
        self.pose = np.eye(3)
        self.camera_pose = np.eye(3)
        self.generation = 0
        self.source_fps = 30
        self.replaced = 0
        self.started = 0
        self.job = worker.submit(self.run)

    def reset(self):
        with self.condition:
            self.generation += 1
            self.waiting = self.ready = None

    def close(self):
        with self.condition:
            self.closed = True
            self.condition.notify()
        self.job.result()

    def run(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.closed or self.waiting is not None)
                if self.closed:
                    return
                image, request = self.waiting
                self.waiting = None
                self.started += 1
            detections = self.detector(image)
            with self.condition:
                if request[-1] == self.generation:
                    self.ready = detections, request

    def advance(self, frame, transform, displacement):
        self.frame = frame
        motion = np.eye(3)
        if transform is not None:
            motion[:2] = transform
        self.camera_pose = motion @ self.camera_pose
        motion[:2, 2] += displacement
        self.pose = motion @ self.pose

    def search(self, image, origin):
        if self.job.done():
            self.job.result()
        request = self.frame, self.pose.copy(), self.camera_pose.copy(), origin.copy(), self.generation
        with self.condition:
            if self.waiting is not None:
                self.replaced += 1
            self.waiting = image.copy(), request
            ready, self.ready = self.ready, None
            self.condition.notify()
        if ready is None:
            return None, None, True
        detections, (source, pose, camera_pose, offset, _) = ready
        if (self.frame - source) / self.source_fps > 0.75:
            return [], source, True

        advance = self.pose @ np.linalg.inv(pose)
        camera_advance = self.camera_pose @ np.linalg.inv(camera_pose)
        result = []
        for detection in detections:
            x, y, right, bottom = np.asarray(detection["xyxy"]) + np.tile(offset, 2)
            source_center = [(x + right) / 2, (y + bottom) / 2, 1]
            center = advance[:2] @ source_center
            half = np.array([right - x, bottom - y]) / 2
            result.append({**detection, "xyxy": np.r_[center - half, center + half],
                           "camera_only_center": camera_advance[:2] @ source_center})
        return result, source, True


class LivePlayback:
    """Publish decoded frames to a one-slot mailbox and render independently."""
    def __init__(self, title):
        self.title = title
        self.condition = Condition()
        self.latest = None
        self.overlay = None
        self.closed = False
        self.started = None
        self.displayed = 0
        self.display_ticks = 0
        self.fps = None
        self.velocity = np.zeros(2)

    def frames(self):
        number = 0
        while True:
            with self.condition:
                self.condition.wait_for(
                    lambda: self.closed or (self.latest is not None and self.latest[0] > number)
                )
                if self.closed and (self.latest is None or self.latest[0] == number):
                    return
                number, frame = self.latest
            yield number, frame

    def draw(self, frame, number, raw, filtered, score, status, start, step_ms,
             search_regions, tracking_state, prediction_points):
        self.overlay = number, filtered.copy(), status, search_regions, self.velocity.copy()
        return -1

    def render(self, video, seed, job):
        cap = cv2.VideoCapture(str(video))
        rate = 30
        try:
            if not cap.isOpened():
                raise OSError(f"Cannot open {video}")
            cv2.namedWindow(self.title, cv2.WINDOW_NORMAL)
            source_fps = cap.get(cv2.CAP_PROP_FPS) or rate
            number = 0
            source_position = 0.0
            paused_at = None
            paused_seconds = 0.0
            deadline = None
            while not job.done():
                target = int(source_position + 1e-8) + 1
                if target > number:
                    ok = True
                    while number < target:
                        ok, frame = cap.read()
                        if not ok:
                            break
                        number += 1
                    if not ok:
                        break
                    with self.condition:
                        self.latest = number, frame
                        self.condition.notify()
                    if number == 1:
                        while self.overlay is None and not job.done():
                            sleep(0.001)
                        self.started = perf_counter()
                        deadline = self.started
                display = frame.copy()
                overlay = self.overlay
                source, box, status, regions, velocity = overlay or (1, seed, "Initializing", (), np.zeros(2))
                box = box.copy()
                box[:2] += velocity * min(0.75 * source_fps, max(0.0, source_position + 1 - source))
                box = bounded(box, np.array(display.shape[1::-1]))
                colors = {"VisDrone crop": (0, 175, 255), "Verify crop": (255, 150, 90)}
                for label, region in regions:
                    if number == source or label == "VisDrone crop":
                        x,y,w,h = map(int, region)
                        cv2.rectangle(display,(x,y),(x+w-1,y+h-1),colors.get(label, (255,235,0)),1)
                x,y,w,h = np.rint(box).astype(int)
                cv2.rectangle(display,(x,y),(x+w-1,y+h-1),(0,0,255),3)
                cv2.rectangle(display,(8,8),(760,69),(24,24,24),-1)
                label = f"Video {number}   Estimate {source}   {status}"
                cv2.putText(display,label,(18,35),0,.65,(245,245,245),1,cv2.LINE_AA)
                mode = "30 FPS" if paused_at is None else (
                    "Paused - processing frame" if source != number else "Paused"
                )
                controls = f"{mode}  |  Space pause/resume   N next frame   Q quit"
                cv2.putText(display, controls, (18,58),0,.53,(245,245,245),1,cv2.LINE_AA)
                cv2.imshow(self.title,display)
                self.displayed = number
                delay = 15
                if paused_at is None:
                    self.display_ticks += 1
                    deadline += 1 / rate
                    delay = max(1, round(1000 * (deadline - perf_counter())))
                key = cv2.waitKey(delay) & 255
                if key in (27, ord("q")) or cv2.getWindowProperty(self.title,cv2.WND_PROP_VISIBLE)<1:
                    break
                if key == ord(" "):
                    now = perf_counter()
                    if paused_at is None:
                        paused_at = now
                        source_position = float(number - 1)
                    else:
                        paused_seconds += now - paused_at
                        paused_at = None
                        deadline = now
                elif paused_at is not None and key in (ord("n"), ord("N")) and source == number:
                    source_position = float(number)
                elif paused_at is None:
                    source_position += source_fps / rate
        finally:
            with self.condition:
                self.closed = True
                self.condition.notify_all()
            if self.displayed and self.started is not None:
                end = paused_at if paused_at is not None else perf_counter()
                active_seconds = end - self.started - paused_seconds
                if active_seconds > 0:
                    self.fps = self.display_ticks / active_seconds
            cap.release()
            cv2.destroyAllWindows()
