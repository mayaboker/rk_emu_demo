"""Display live tracking results using OpenCV HighGUI."""
from collections import deque
from contextlib import contextmanager
from time import perf_counter

import cv2
import numpy as np


class PlaybackStopped(Exception):
    """The user closed the viewer."""


class Viewer:
    def __init__(self, profile, model="NanoTrack V3"):
        self.title = f"{model} - {profile.upper()}"
        self.durations = deque(maxlen=30)

    def show(self, frame, segment, number, box, truth, score, elapsed_ms, frame_start, diagnostics=None):
        if elapsed_ms is None:
            self.durations.clear()
        else:
            self.durations.append(elapsed_ms)
        fps = f"{1000 / np.mean(self.durations):.1f}" if self.durations else "--"
        iou = f"{score:.3f}" if score is not None else "--"
        green, orange = (80, 235, 90), (0, 165, 255)
        # A wider annotation outline stays visible underneath a matching prediction.
        for coords, color, thickness in ((truth, orange, 4), (box, green, 2)):
            if coords is not None:
                x, y, w, h = np.rint(coords).astype(int)
                cv2.rectangle(frame, (x, y), (x+w-1, y+h-1), color, thickness, cv2.LINE_AA)
        panel = (665, 109) if diagnostics else (500, 78)
        cv2.rectangle(frame, (8, 8), panel, (25, 25, 25), -1)
        font = cv2.FONT_HERSHEY_SIMPLEX
        status = f"{segment}  #{number}    Tracking FPS {fps}    IoU {iou}"
        cv2.putText(frame, status, (18, 35), font, 0.61, (245, 245, 245), 1, cv2.LINE_AA)
        cv2.putText(frame, "Prediction", (18, 65), font, 0.58, green, 1, cv2.LINE_AA)
        cv2.putText(frame, "Ground truth", (135, 65), font, 0.58, orange, 1, cv2.LINE_AA)
        if diagnostics:
            confidence, state, annotation = diagnostics
            value = "--" if confidence is None else f"{confidence:.4f}"
            color = (80, 130, 255) if state == "Possible loss" else (240, 240, 240)
            cv2.putText(frame, f"Target score {value}   {state}   |   Label: {annotation}",
                        (18, 95), font, 0.61, color, 1, cv2.LINE_AA)
        self.present(frame, frame_start)

    def present(self, frame, frame_start):
        cv2.imshow(self.title, frame)
        remaining_ms = 1000 * (1/30 - (perf_counter() - frame_start))
        key = cv2.waitKey(max(1, round(remaining_ms))) & 0xff
        if key in (27, ord("q")) or cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE) < 1:
            raise PlaybackStopped
        return key


@contextmanager
def playback(profile, model="NanoTrack V3"):
    viewer = Viewer(profile, model)
    cv2.namedWindow(viewer.title, cv2.WINDOW_NORMAL)
    try:
        yield viewer
    finally:
        cv2.destroyAllWindows()
