"""Overlap ordered tracking with paced display on the HighGUI main thread."""

from concurrent.futures import ThreadPoolExecutor
from queue import Empty, Full, Queue
from threading import Event
from time import perf_counter

from nanotrack.viewer import PlaybackStopped


def pipelined_display(viewer, evaluate_with):
    frames = Queue(maxsize=1)
    cancelled = Event()

    class Sink:
        def show(self, *args):
            while not cancelled.is_set():
                try:
                    frames.put(args[:-1], timeout=0.05)
                    return
                except Full:
                    continue
            raise PlaybackStopped

    with ThreadPoolExecutor(max_workers=1) as worker:
        task = worker.submit(evaluate_with, Sink())
        deadline = None
        try:
            while not task.done() or not frames.empty():
                try:
                    frame = frames.get(timeout=0.01)
                except Empty:
                    continue
                now = perf_counter()
                # Avoid accumulating timing error from waitKey and X11 redraws.
                deadline = now if deadline is None else max(now - 1 / 30, deadline)
                viewer.show(*frame, deadline)
                deadline += 1 / 30
            return task.result()
        finally:
            cancelled.set()
