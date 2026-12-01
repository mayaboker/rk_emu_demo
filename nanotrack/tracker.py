"""Shared NanoTrack V3 crop, decoder and state update for both runtimes."""
from dataclasses import dataclass
import cv2
import numpy as np


@dataclass(frozen=True)
class Params:
    window: float = 0.455
    penalty: float = 0.138
    learning_rate: float = 0.348


GRID = np.array(np.meshgrid(np.arange(-7, 8) * 16, np.arange(-7, 8) * 16)).reshape(2, -1)
WINDOW = np.outer(np.hanning(15), np.hanning(15)).ravel()


def context_size(width, height):
    pad = (width + height) / 2
    return np.sqrt((width + pad) * (height + pad))


def crop_origin(center, side):
    return np.floor(center - side / 2).astype(int)


def crop(frame, center, side, output, mean):
    x, y = crop_origin(center, side)
    height, width = frame.shape[:2]
    patch = frame[max(0, y):min(y + side, height), max(0, x):min(x + side, width)]
    patch = cv2.copyMakeBorder(patch, max(-y, 0), max(y + side - height, 0),
                               max(-x, 0), max(x + side - width, 0),
                               cv2.BORDER_CONSTANT, value=mean)
    patch = cv2.resize(patch, (output, output), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(patch.transpose(2, 0, 1)[None], dtype=np.float32)


class Tracker:
    name = "NanoTrack"
    tracking_threshold = 0.95
    recovery_threshold = 0.35
    refresh_threshold = 0.90

    def aim(self, box):
        self.size = box[2:].copy()
        self.center = box[:2] + self.size / 2

    def __init__(self, backend, params, diagnostics=False):
        self.backend = backend
        self.params = params
        self.diagnostics = diagnostics
        self.last_diagnostic = None

    def initialize(self, frame, box):
        self.size = box[2:].copy()
        self.center = box[:2] + (self.size - 1) / 2
        self.mean = tuple(map(int, cv2.mean(frame)[:3]))
        image = crop(frame, self.center, round(context_size(*self.size)), 127, self.mean)
        self.template = self.backend.run("template", image)[0]

    def track(self, frame):
        scale = 127 / context_size(*self.size)
        side = round(255 / scale)
        self.search_box = (*crop_origin(self.center, side), side, side)
        image = crop(frame, self.center, side, 255, self.mean)
        features = self.backend.run("search", image)[0]
        cls, loc = self.backend.run("head", self.template, features)
        bg, fg = cls.reshape(2, -1)
        scores = np.exp(fg - np.logaddexp(bg, fg))
        left, top, right, bottom = loc.reshape(4, -1)
        width = np.maximum(left + right, 1e-6)
        height = np.maximum(top + bottom, 1e-6)
        size_ratio = context_size(width, height) / (context_size(*self.size) * scale)
        aspect_ratio = (self.size[0] / self.size[1]) / (width / height)
        change = np.maximum(size_ratio, 1 / size_ratio) * np.maximum(aspect_ratio, 1 / aspect_ratio)
        penalty = np.exp(-(change - 1) * self.params.penalty)
        rank = (1 - self.params.window) * penalty * scores + self.params.window * WINDOW
        i = np.argmax(rank)
        self.margin = float(fg[i] - bg[i])
        if self.diagnostics:
            row, col = divmod(int(i), 15)
            distant = np.ones((15, 15), bool)
            distant[max(0, row - 1) : row + 2, max(0, col - 1) : col + 2] = False
            other = np.flatnonzero(distant.ravel())
            runner = int(other[np.argmax(rank[other])])
            logit_margin = fg - bg
            self.last_diagnostic = {
                "selected_index": int(i),
                "selected_row_col": [row, col],
                "selected_logit_margin": float(logit_margin[i]),
                "selected_rank": float(rank[i]),
                "runner_index": runner,
                "runner_logit_margin": float(logit_margin[runner]),
                "runner_rank": float(rank[runner]),
                "rank_gap": float(rank[i] - rank[runner]),
                "logit_gap": float(logit_margin[i] - logit_margin[runner]),
                "background_logits": bg.tolist(),
                "foreground_logits": fg.tolist(),
                "foreground_scores": scores.tolist(),
                "size_penalties": penalty.tolist(),
                "ranking_values": rank.tolist(),
                "box_offsets": loc.reshape(4, -1).tolist(),
            }
        offset = np.array([right[i] - left[i], bottom[i] - top[i]]) / 2
        bounds = frame.shape[1::-1]
        self.center = np.clip(self.center + (GRID[:, i] + offset) / scale, 0, bounds)
        rate = penalty[i] * scores[i] * self.params.learning_rate
        new_size = np.array([width[i], height[i]]) / scale
        self.size = np.clip((1 - rate) * self.size + rate * new_size, 10, bounds)
        return np.r_[self.center - self.size / 2, self.size], float(scores[i])
