"""DeiT evaluation crops, center-head decoding and per-frame routing."""
import math

import cv2
import numpy as np


def crop(frame, box, factor, size):
    x, y, w, h = box
    side = math.ceil(math.sqrt(w*h) * factor)
    left = round(x + (w - side) / 2)
    top = round(y + (h - side) / 2)
    right, bottom = left + side, top + side
    # Match the upstream sample_target boundary convention.
    pad_r = max(0, right - frame.shape[1] + 1)
    pad_b = max(0, bottom - frame.shape[0] + 1)
    patch = frame[max(0, top):bottom-pad_b, max(0, left):right-pad_r]
    patch = cv2.copyMakeBorder(patch, max(0, -top), pad_b, max(0, -left), pad_r, cv2.BORDER_CONSTANT)
    rgb = cv2.resize(patch, (size, size))[:, :, ::-1].astype(np.float32) / 255
    rgb -= np.array([0.485, 0.456, 0.406], dtype=np.float32)
    rgb /= np.array([0.229, 0.224, 0.225], dtype=np.float32)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None]), side


class Tracker:
    def __init__(self, backend, params=None):
        self.backend = backend
        window = np.hanning(18)[1:-1]
        self.window = np.outer(window, window)

    def initialize(self, frame, box):
        self.box = np.asarray(box).copy()
        self.template, _ = crop(frame, box, 2, 128)

    def predict(self, search):
        tokens, routes = self.backend.run("router", self.template, search)
        return self.backend.run(f"tail{int(routes.argmax())}", tokens)

    def track(self, frame):
        search, side = crop(frame, self.box, 4, 256)
        x, y, w, h = self.box
        self.search_box = (round(x + (w - side) / 2), round(y + (h - side) / 2), side, side)
        score, size, offset = self.predict(search)
        width = score.shape[-1]
        margin = (16 - width) // 2
        response = self.window[margin:margin+width, margin:margin+width] * score.reshape(width, width)
        row, col = np.unravel_index(response.argmax(), response.shape)
        self.center_scores = score.reshape(width, width)
        self.selected_score = self.center_scores[row, col]
        self.selected_cell = [int(row + margin), int(col + margin)]
        wh = size[0, :, row, col] * side
        center = self.box[:2] + self.box[2:] / 2
        center += ((np.array([col + margin, row + margin]) + offset[0, :, row, col]) / 16 - 0.5) * side
        bounds = np.array([frame.shape[1], frame.shape[0]])
        xy = np.clip(center - wh/2, 0, bounds - 10)
        end = np.clip(center + wh/2, 10, bounds)
        self.box = np.concatenate([xy, np.maximum(10, end - xy)])
        return self.box, float(response[row, col])
