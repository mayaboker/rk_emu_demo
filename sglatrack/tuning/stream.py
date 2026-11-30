"""Sequential car1 decode with bounded prefetch and exact shared reset frames."""

from queue import Full, Queue
from threading import Event, Thread

import cv2

from nanotrack.data import TEST


class Car1Stream:
    def __init__(self, video):
        self.video = video
        self.pending = Queue(maxsize=2)
        self.stop = Event()
        self.thread = Thread(target=self._decode, name="car1-decoder")
        self.last_frame = None
        self.number = 0

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join()

    def _put(self, item):
        while not self.stop.is_set():
            try:
                self.pending.put(item, timeout=0.1)
                return
            except Full:
                continue

    def _decode(self):
        cap = None
        try:
            cap = cv2.VideoCapture(str(self.video))
            geometry = tuple(
                round(cap.get(key))
                for key in (
                    cv2.CAP_PROP_FRAME_COUNT,
                    cv2.CAP_PROP_FRAME_WIDTH,
                    cv2.CAP_PROP_FRAME_HEIGHT,
                )
            )
            if not cap.isOpened() or geometry != (877, 1280, 720):
                raise ValueError(f"Unexpected car1 geometry {geometry}")
            for number in range(1, 878):
                if self.stop.is_set():
                    return
                ok, frame = cap.read()
                if not ok:
                    raise OSError(f"Cannot decode car1 frame {number}")
                self._put(frame)
        except Exception as exc:  # noqa: BLE001 - deliver worker failures to the consumer
            self._put(exc)
        finally:
            if cap is not None:
                cap.release()

    def segment(self, root, video, name, start, end):
        if (name, start, end) not in TEST or start != max(1, self.number):
            raise ValueError(f"Unexpected sequential segment {name}: {start}..{end}")
        if self.number:
            # The viewer draws on its argument. Reuse the raw copy saved before drawing.
            yield self.last_frame
        while self.number < end:
            frame = self.pending.get()
            if isinstance(frame, Exception):
                raise frame
            self.number += 1
            if self.number == end:
                self.last_frame = frame.copy()
            yield frame
