"""Publish the latest filtered box on an independent 30 Hz clock."""
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock
from time import perf_counter

import numpy as np

from .recovery import bounded


class PredictionStream:
    rate = 30

    def __init__(self, output, source_fps):
        self.output = output
        self.source_fps = source_fps
        self.latest = None
        self.lock = Lock()
        self.done = Event()
        self.ready = Event()

    def __enter__(self):
        self.file = self.output.open("x", buffering=1)
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.worker = self.executor.submit(self.run)
        return self

    def __exit__(self, *exc):
        self.done.set()
        self.ready.set()
        try:
            self.worker.result()
        finally:
            self.executor.shutdown()
            self.file.close()

    def update(self, frame, state, box, velocity, bounds):
        with self.lock:
            self.latest = frame, state, box.copy(), velocity.copy(), bounds, perf_counter()
        self.ready.set()

    def run(self):
        self.ready.wait()
        start = perf_counter()
        period = 1 / self.rate
        tick = 0
        while not self.done.is_set():
            with self.lock:
                frame, state, box, velocity, bounds, updated = self.latest
                now = perf_counter()
            age = now - updated
            predicted = box.copy()
            # Limit extrapolation to one input-frame interval during a pause or stall.
            predicted[:2] += velocity * min(1.0, age * self.source_fps)
            predicted = bounded(predicted, bounds)
            self.file.write(json.dumps({
                "tick": tick, "time_s": now - start, "source_frame": frame,
                "source_state": state, "source_age_ms": age * 1000,
                "prediction_xywh": predicted.tolist(),
            }, allow_nan=False) + "\n")
            tick = max(tick + 1, int((perf_counter() - start) / period) + 1)
            self.done.wait(max(0.0, start + tick * period - perf_counter()))
