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


def crop(frame, center, side, output, mean):
    x, y = np.floor(center - side / 2).astype(int)
    height, width = frame.shape[:2]
    patch = frame[max(0, y):min(y + side, height), max(0, x):min(x + side, width)]
    patch = cv2.copyMakeBorder(patch, max(-y, 0), max(y + side - height, 0),
                               max(-x, 0), max(x + side - width, 0),
                               cv2.BORDER_CONSTANT, value=mean)
    patch = cv2.resize(patch, (output, output), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(patch.transpose(2, 0, 1)[None], dtype=np.float32)


class Tracker:
    def __init__(self, backend, params):
        self.backend = backend
        self.params = params

    def initialize(self, frame, box):
        self.size = box[2:].copy()
        self.center = box[:2] + (self.size - 1) / 2
        self.mean = tuple(map(int, cv2.mean(frame)[:3]))
        image = crop(frame, self.center, round(context_size(*self.size)), 127, self.mean)
        self.template = self.backend.run("template", image)[0]

    def track(self, frame):
        scale = 127 / context_size(*self.size)
        image = crop(frame, self.center, round(255 / scale), 255, self.mean)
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
        offset = np.array([right[i] - left[i], bottom[i] - top[i]]) / 2
        bounds = frame.shape[1::-1]
        self.center = np.clip(self.center + (GRID[:, i] + offset) / scale, 0, bounds)
        rate = penalty[i] * scores[i] * self.params.learning_rate
        new_size = np.array([width[i], height[i]]) / scale
        self.size = np.clip((1 - rate) * self.size + rate * new_size, 10, bounds)
        return np.r_[self.center - self.size / 2, self.size], float(scores[i])
