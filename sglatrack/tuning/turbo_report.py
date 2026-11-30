"""Join a turbo study with board utilization samples and both accuracy references."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from sglatrack.tuning.report import read_load


def summarize(folder, baseline, samples):
    load = read_load(samples)
    refs = [
        json.loads((baseline / name / "trial.json").read_text())["segments"]
        for name in ("baseline", "stream-c23")
    ]
    rows = []
    for run in json.loads((folder / "trials.json").read_text()):
        active = load[(load[:, 0] >= run["start"]) & (load[:, 0] <= run["end"])]
        if (
            len(active) < 2
            or np.diff(active[:, 0]).max() > 3
            or active[0, 0] - run["start"] > 1
            or run["end"] - active[-1, 0] > 1
        ):
            raise ValueError(f"Incomplete board samples for {run['name']}")
        means = active[:, 1:].mean(axis=0)
        ious = {k: v["mean_iou"] for k, v in run["segments"].items()}
        losses = [
            100 * max(1 - value / ref[k]["mean_iou"] for k, value in ious.items())
            for ref in refs
        ]
        passed = max(losses) <= 5
        if passed != run["passed"]:
            raise ValueError(f"Accuracy gate mismatch for {run['name']}")
        rows.append(
            dict(
                run=run["name"],
                candidate=run["candidate"],
                pipeline=run["pipeline"],
                full_fps=run["wall_fps"],
                tracking_fps=run["tracking_fps"],
                cpu_pct=means[0],
                npu0_pct=means[1],
                npu1_pct=means[2],
                npu2_pct=means[3],
                samples=len(active),
                loss_vs_original_pct=losses[0],
                loss_vs_c23_pct=losses[1],
                passed=passed,
                **ious,
            )
        )
        np.savetxt(
            folder / run["name"] / "load.csv",
            active,
            delimiter=",",
            fmt="%.2f",
            header="board_uptime_s,cpu_pct,npu0_pct,npu1_pct,npu2_pct",
            comments="",
        )
    with (folder / "comparison.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("samples", type=Path)
    args = parser.parse_args()
    for r in summarize(args.folder, args.baseline, args.samples):
        print(
            r["run"],
            *(
                round(r[k], 2)
                for k in (
                    "full_fps",
                    "tracking_fps",
                    "loss_vs_c23_pct",
                    "cpu_pct",
                    "npu0_pct",
                    "npu1_pct",
                    "npu2_pct",
                )
            ),
            r["passed"],
        )
