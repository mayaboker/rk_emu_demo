"""Compare completed single-seed replays. Annotations are opened only in this offline command."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .data import TEST, labels, overlap, visible


def compare(baseline, feedback):
    def read(p):
        with (p / "blind.csv").open() as fp:
            rows = list(csv.DictReader(fp))
        if [int(r["frame"]) for r in rows] != list(range(1, 878)):
            raise ValueError(f"Incomplete car1 trajectory: {p}")
        return rows

    old, new = read(baseline), read(feedback)
    reports = [
        json.loads((p / "report.json").read_text()) for p in (baseline, feedback)
    ]
    if reports[0]["seed"] != reports[1]["seed"]:
        raise ValueError("Different starting boxes")
    result = {}
    all_iou = []
    for name, start, end in TEST:
        truth = labels(Path("data"), name)
        ious = []
        reacquired = []
        for frame in range(start + 1, end + 1):
            label = truth[frame - start]
            if not visible(label):
                continue
            values = []
            for row in (old[frame - 1], new[frame - 1]):
                box = np.array([float(row[f"filtered_{k}"]) for k in "xywh"])
                values.append(overlap(box, label))
            ious.append(values)
            if new[frame - 1]["tracking_state"] == "Reacquired":
                reacquired.append((frame, round(values[1], 4)))
        result[name] = {
            "visible_updates": len(ious),
            "mean_iou": np.mean(ious, axis=0).tolist(),
            "confirmed_returns_with_iou": reacquired,
        }
        all_iou.extend(ious)
    result["overall"] = {
        "visible_updates": len(all_iou),
        "mean_iou": np.mean(all_iou, axis=0).tolist(),
        "updates_with_iou_at_least_half": np.sum(
            np.array(all_iou) >= 0.5, axis=0
        ).tolist(),
    }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observer_run", type=Path)
    parser.add_argument("feedback_run", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.observer_run, args.feedback_run), indent=2))
