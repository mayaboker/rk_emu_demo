"""UAV123_10fps splits. Frame IDs are one-based and segment ends are inclusive."""
import csv
import hashlib
import json
from contextlib import closing
from pathlib import Path
from time import perf_counter
import cv2
import numpy as np

from .tracker import Tracker, crop, context_size

DATA = Path("/home/user/datasets/Dataset_UAV123_10fps/UAV123_10fps")
VIDEO = Path("/home/user/projects/nano_tracker/data/car1.mp4")
CAL = ("car2", "car3", "car4")
DEV = (("car5", 1, 120), ("car7", 1, 120))
TEST = (("car1_1", 1, 251), ("car1_2", 251, 543), ("car1_3", 543, 877))


TOLERANCE = 0.02


def compare(results, reference):
    return {name: {"iou_drop": reference[name]["mean_iou"] - row["mean_iou"],
                   "passed": row["mean_iou"] >= reference[name]["mean_iou"] - TOLERANCE}
            for name, row in results.items()}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def labels(root, name):
    path = root / "anno/UAV123_10fps" / f"{name}.txt"
    data = np.loadtxt(path, delimiter=",", ndmin=2)
    if data.shape[1] != 4:
        raise ValueError(f"Expected xywh labels in {path}")
    data[:, :2] -= 1  # MATLAB/OTB one-based to OpenCV zero-based.
    return data


def read_image(root, name, number):
    path = root / "data_seq/UAV123_10fps" / name / f"{number:06}.jpg"
    frame = cv2.imread(str(path))
    if frame is None:
        raise OSError(f"Cannot decode {path}")
    return frame


def frames(root, video, name, start, end):
    if (name, start, end) in TEST:
        cap = cv2.VideoCapture(str(video))
        try:
            if not cap.isOpened() or not cap.set(cv2.CAP_PROP_POS_FRAMES, start - 1):
                raise OSError(f"Cannot open or seek {video}")
            geometry = tuple(round(cap.get(key)) for key in
                             (cv2.CAP_PROP_FRAME_COUNT, cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
            if geometry != (877, 1280, 720):
                raise ValueError(f"Expected the 877-frame 1280x720 car1 export, got {geometry}")
            for number in range(start, end + 1):
                ok, frame = cap.read()
                if not ok:
                    raise OSError(f"Cannot decode {video} frame {number}")
                yield frame
        finally:
            cap.release()
    else:
        for number in range(start, end + 1):
            yield read_image(root, name, number)


def visible(box):
    return np.isfinite(box).all() and (box[2:] > 0).all()


def calibrate(root, out, ref):
    folder = out / "calibration"
    folder.mkdir(parents=True, exist_ok=True)
    lists = {k: [] for k in ("template", "search", "head")}
    manifest = []
    for name in CAL:
        boxes = labels(root, name)
        valid = [i for i in range(len(boxes) - 5) if visible(boxes[i]) and visible(boxes[i + 5])]
        if len(valid) < 16:
            raise ValueError(f"Too few calibration pairs in {name}")
        for slot in np.linspace(0, len(valid) - 1, 16, dtype=int):
            i = valid[slot]
            zframe = read_image(root, name, i + 1)
            xframe = read_image(root, name, i + 6)
            # The search region uses the last known target, not the future label.
            box = boxes[i]
            center = box[:2] + (box[2:] - 1) / 2
            side = context_size(*box[2:])
            mean = tuple(map(int, cv2.mean(zframe)[:3]))
            prefix = f"{name}_{i+1:06}"
            pair = []
            for key, frame, size in (("template", zframe, 127), ("search", xframe, 255)):
                tensor = crop(frame, center, round(side * size / 127), size, mean)
                path = folder / f"{prefix}_{key}.npy"
                np.save(path, tensor)
                lists[key].append(str(path.resolve()))
                feature = folder / f"{prefix}_{key}_feature.npy"
                np.save(feature, ref.run(key, tensor)[0])
                pair.append(str(feature.resolve()))
            lists["head"].append(" ".join(pair))
            manifest.append(dict(sequence=name, template_frame=int(i+1), search_frame=int(i+6)))
    for name, lines in lists.items():
        (folder / f"{name}.txt").write_text("\n".join(lines) + "\n")
    write_json(folder / "pairs.json", manifest)


def overlap(a, b):
    extent = np.maximum(0, np.minimum(a[:2]+a[2:], b[:2]+b[2:]) - np.maximum(a[:2], b[:2]))
    intersection = extent.prod()
    return float(intersection / (a[2:].prod() + b[2:].prod() - intersection))


class ConfidenceMonitor:
    """Diagnostic only. Count consecutive NanoTrack updates with low foreground score."""

    threshold = 0.95
    warning_frames = 3

    def __init__(self):
        self.low_frames = 0

    def update(self, confidence):
        if confidence is None:
            self.low_frames = 0
            return "Initialized"
        self.low_frames = self.low_frames + 1 if confidence < self.threshold else 0
        if self.low_frames >= self.warning_frames:
            return "Possible loss"
        return "Score dip" if self.low_frames else "High score"


def annotation_status(iou, initialized):
    if initialized:
        return "Seed box"
    if iou is None:
        return "No visible label"
    if iou < 0.2:
        return "Poor overlap"
    return "Partial overlap" if iou < 0.5 else "On target"


def evaluate(backend, params, splits, root, video, dest, viewer=None, tracker_factory=Tracker, frame_source=frames):
    dest.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name, start, end in splits:
        truth = labels(root, name)
        if len(truth) < end-start+1 or not visible(truth[0]):
            raise ValueError(f"Incomplete annotations for {name}")
        tracker = tracker_factory(backend, params)
        monitor = ConfidenceMonitor() if isinstance(tracker, Tracker) else None
        times, scores, decode = [], [], []
        with closing(frame_source(root, video, name, start, end)) as stream, (dest / f"{name}.csv").open("w") as log:
            rows = csv.writer(log)
            columns = ["source_frame", "x", "y", "w", "h", "confidence", "iou", "decode_ms", "track_ms"]
            rows.writerow(columns + (["score_status", "annotation_status"] if monitor else []))
            for i in range(end-start+1):
                before = perf_counter()
                if i == 1:
                    replay_start = before
                frame = next(stream)
                ready = perf_counter()
                if i == 0:
                    box, confidence = truth[0], None
                    tracker.initialize(frame, box)
                else:
                    box, confidence = tracker.track(frame)
                elapsed = (perf_counter() - ready) * 1000
                read_ms = (ready - before) * 1000
                score = overlap(box, truth[i]) if i and visible(truth[i]) else None
                states = (monitor.update(confidence), annotation_status(score, i == 0)) if monitor else ()
                rows.writerow([start+i, *box, confidence, score, read_ms, elapsed, *states])
                if i:
                    times.append(elapsed)
                    decode.append(read_ms)
                    if score is not None:
                        scores.append(score)
                else:
                    init_ms = elapsed
                if viewer is not None:
                    args = (frame, name, start+i, box, truth[i] if visible(truth[i]) else None,
                            score, elapsed if i else None, before)
                    if monitor:
                        viewer.show(*args, diagnostics=(confidence, *states))
                    else:
                        viewer.show(*args)
            replay_seconds = perf_counter() - replay_start
        summary[name] = dict(replay_fps=len(times)/replay_seconds, mean_iou=float(np.mean(scores)), scored=len(scores), updates=len(times),
                             init_ms=init_ms, decode_mean_ms=float(np.mean(decode)),
                             host_p95_ms=float(np.percentile(times, 95)), host_fps=1000/float(np.mean(times)))
    write_json(dest / "summary.json", summary)
    return summary
