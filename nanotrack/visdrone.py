"""VisDrone detector for the RK3588 host simulator and car-box association."""

import argparse
import json
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .data import overlap

NAMES = {0: "pedestrian", 1: "people", 3: "car"}


def prepare(frame):
    h, w = frame.shape[:2]
    scale = min(640 / w, 384 / h)
    width, height = round(w * scale), round(h * scale)
    x, y = (640 - width) // 2, (384 - height) // 2
    canvas = np.full((384, 640, 3), 114, dtype=np.uint8)
    canvas[y : y + height, x : x + width] = cv2.resize(frame, (width, height))
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) / 255, (
        scale,
        x,
        y,
    )


def decode(output, transform, shape):
    if output.shape != (1, 14, 5040) or not np.isfinite(output).all():
        raise ValueError(f"Invalid detection output {output.shape}")
    rows = output[0].T
    classes = rows[:, 4:].argmax(axis=1)
    scores = rows[:, 4:].max(axis=1)
    scale, padx, pady = transform
    detections = []
    for cls, name in NAMES.items():
        select = (classes == cls) & (scores > 0.20)
        boxes = rows[select, :4].copy()
        if not len(boxes):
            continue
        boxes[:, :2] -= boxes[:, 2:] / 2
        conf = scores[select]
        keep = cv2.dnn.NMSBoxes(boxes.tolist(), conf.tolist(), 0.20, 0.50)
        for i in np.asarray(keep).flatten():
            x, y, w, h = boxes[i]
            coords = (np.array([x, y, x + w, y + h]) - [padx, pady, padx, pady]) / scale
            coords = np.clip(coords, 0, [shape[1], shape[0]] * 2)
            detections.append(
                {
                    "cls": cls,
                    "name": name,
                    "conf": float(conf[i]),
                    "xyxy": coords.tolist(),
                }
            )
    return detections


@contextmanager
def simulator(onnx, export=None):
    from rknn.api import RKNN

    from .backend import checked

    model = RKNN(verbose=False)
    try:
        checked(
            model.config(target_platform="rk3588", optimization_level=3),
            "configure detector",
        )
        checked(model.load_onnx(model=str(onnx)), "import detector")
        checked(model.build(do_quantization=False), "build detector")
        if export is not None:
            checked(model.export_rknn(str(export)), "export detector")
        checked(model.init_runtime(), "start detector simulator")
        yield model
    finally:
        model.release()


def detect(model, frame):
    tensor, transform = prepare(frame)
    outputs = model.inference(inputs=[tensor], data_format=["nchw"])
    if outputs is None or len(outputs) != 1:
        raise RuntimeError("Missing detector output")
    return decode(outputs[0], transform, frame.shape)


def detect_board(graph, name, frame):
    tensor, transform = prepare(frame)
    return decode(graph.run(name, tensor)[0], transform, frame.shape)


@dataclass
class Match:
    nano_box: np.ndarray
    measurement: np.ndarray
    nano_score: float
    iou: float = 0.0
    detection: dict | None = None
    product: float | None = None
    snapped: bool = False

    @property
    def supported(self):
        return self.product is None or self.product >= 0.25

    def record(self):
        return {
            "nanotrack_xywh": self.nano_box.tolist(),
            "nanotrack_score": self.nano_score,
            "detector": self.detection,
            "iou": self.iou,
            "product": self.product,
            "snapped": self.snapped,
            "supported": self.supported,
        }


def associate(box, score, detections):
    match = Match(box, box, score)
    best_box = None
    for detection in detections:
        if detection["cls"] != 3:
            continue
        candidate = np.asarray(detection["xyxy"], dtype=float).copy()
        candidate[2:] -= candidate[:2]
        iou = overlap(box, candidate)
        if iou >= 0.50 and iou > match.iou:
            best_box = candidate
            match.iou = float(iou)
            match.detection = detection
    if match.detection is not None:
        match.product = score * match.detection["conf"]
        if match.iou >= 0.85 and match.supported:
            match.measurement = best_box
            match.snapped = True
    return match


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("onnx", type=Path)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path, help="New output directory")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cap = cv2.VideoCapture(str(args.video))
    writer = None
    try:
        if not cap.isOpened():
            raise OSError(args.video)
        length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        size = tuple(
            int(cap.get(prop))
            for prop in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT)
        )
        writer = cv2.VideoWriter(
            str(args.output / "detections.mp4"),
            cv2.VideoWriter_fourcc(*"mp4v"),
            cap.get(cv2.CAP_PROP_FPS),
            size,
        )
        if not writer.isOpened():
            raise OSError("Could not open output video")
        artifact = args.output / "visdrone-rk3588-fp16.rknn"
        with (
            simulator(args.onnx, artifact) as model,
            (args.output / "detections.jsonl").open("x") as log,
        ):
            for number in range(1, length + 1):
                ok, frame = cap.read()
                if not ok:
                    raise OSError(f"Could not read frame {number}")
                dets = detect(model, frame)
                log.write(json.dumps({"frame": number, "detections": dets}) + "\n")
                for d in dets:
                    x, y, x2, y2 = np.rint(d["xyxy"]).astype(int)
                    color = (0, 180, 255) if d["cls"] == 3 else (255, 180, 0)
                    cv2.rectangle(frame, (x, y), (x2, y2), color, 2)
                    cv2.putText(
                        frame,
                        f"{d['name']} {d['conf']:.2f}",
                        (x, max(16, y - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.48,
                        color,
                        1,
                        cv2.LINE_AA,
                    )
                writer.write(frame)
                if number % 50 == 0 or number == length:
                    log.flush()
                    print(f"Simulated {number}/{length}", flush=True)
    finally:
        cap.release()
        if writer is not None:
            writer.release()


if __name__ == "__main__":
    main()
