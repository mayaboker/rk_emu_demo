"""Exclusive wall-clock stage timings for an optional replay profile."""
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter

_active = ContextVar("replay_profile", default=None)


class Profile:
    def __init__(self):
        self.rows = []
        self.totals = Counter()
        self.calls = Counter()
        self.children = []

    @contextmanager
    def activate(self):
        token = _active.set(self)
        try:
            yield
        finally:
            _active.reset(token)

    def call(self, stage, function, *args, **kwargs):
        start = perf_counter()
        self.children.append(0.0)
        try:
            return function(*args, **kwargs)
        finally:
            elapsed = perf_counter() - start
            self.totals[stage] += (elapsed - self.children.pop()) * 1000
            self.calls[stage] += 1
            if self.children:
                self.children[-1] += elapsed

    def finish_frame(self, number, state, start):
        total = (perf_counter() - start) * 1000
        self.rows.append({
            "frame": number, "state": state, "total_ms": total,
            "other_ms": max(0.0, total - sum(self.totals.values())),
            "stage_ms": dict(self.totals), "calls": dict(self.calls),
        })
        self.totals.clear()
        self.calls.clear()


def measure(stage, function, *args, **kwargs):
    profile = _active.get()
    if profile is None:
        return function(*args, **kwargs)
    return profile.call(stage, function, *args, **kwargs)
