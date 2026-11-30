"""Join board-clock load samples with complete real-time playback trials."""

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from nanotrack.npu_monitor import cpu_counters, cpu_percent, parse_sample


def read_load(path):
    samples = []
    previous = None
    with path.open() as log:
        for line in log:
            fields = line.strip().partition(" | ")
            if not fields[1]:
                continue
            timestamp, cores = parse_sample(fields[0])
            counters = cpu_counters(fields[2])
            if previous is not None:
                percent = cpu_percent(previous, counters)
                if percent is not None:
                    samples.append((timestamp, percent, *cores))
            previous = counters
    if not samples:
        raise ValueError("No valid CPU/NPU utilization samples")
    return np.asarray(samples)


def summarize(results, loadfile, build_dir):
    trials = json.loads((results / "trials.json").read_text())
    samples = read_load(loadfile)
    reference = trials[0]["segments"]
    rows = []
    for trial in trials:
        name = trial["candidate"]
        # Board uptime timestamps exclude model compilation, loading and idle gaps between trials.
        active = samples[
            (samples[:, 0] >= trial["start"]) & (samples[:, 0] <= trial["end"])
        ]
        if (
            len(active) < 2
            or np.max(np.diff(active[:, 0])) > 3
            or active[0, 0] - trial["start"] > 1
            or trial["end"] - active[-1, 0] > 1
        ):
            raise ValueError(f"Incomplete utilization samples for {trial['name']}")
        np.savetxt(
            results / trial["name"] / "load.csv",
            active,
            delimiter=",",
            fmt="%.2f",
            header="board_uptime_s,cpu_pct,npu0_pct,npu1_pct,npu2_pct",
            comments="",
        )
        load = active[:, 1:].mean(axis=0)
        segments = trial["segments"]
        ratios = [v["mean_iou"] / reference[k]["mean_iou"] for k, v in segments.items()]
        row = {
            "trial": trial["name"],
            "candidate": name,
            "decoder": "sequential"
            if trial["name"].startswith(("stream-", "confirm-stream"))
            else "original",
            "fps": trial["fps"],
            "wall_fps": 876 / (trial["end"] - trial["start"]),
            "min_fps": trial["min_fps"],
            "tracking_fps": 876
            / sum(v["updates"] / v["host_fps"] for v in segments.values()),
            "max_relative_iou_loss_pct": 100 * (1 - min(ratios)),
            "passed": min(ratios) >= 0.95,
            "cpu_pct": load[0],
            "npu0_pct": load[1],
            "npu1_pct": load[2],
            "npu2_pct": load[3],
            "samples": len(active),
        }
        row.update({f"iou_{k}": v["mean_iou"] for k, v in segments.items()})
        if name != "baseline":
            config = json.loads((build_dir / name / "model.json").read_text())
            text = (build_dir / f"build-{int(name[1:])}.log").read_text()
            targets = Counter(
                re.findall(
                    r"(?m)^D RKNN: \[[^\]]+\]\s+\d+\s+\S+\s+\S+\s+(CPU|NPU|GPU)\s+",
                    text,
                )
            )
            row.update(
                search=config["search"],
                template=config["template"],
                precision="INT8" if config["int8"] else "FP16",
                npu_ops=targets["NPU"],
                cpu_ops=targets["CPU"],
                skipped_blocks=",".join(map(str, config.get("skipped_blocks", []))),
            )
        else:
            row.update(
                search=16,
                template=8,
                precision="FP16",
                npu_ops=106,
                cpu_ops=9,
                skipped_blocks="",
            )
        rows.append(row)
    with (results / "comparison.csv").open("w") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def select_confirmed(rows, results, build_dir):
    """Select only configurations that beat baseline and pass IoU twice in the same mode."""
    groups = {}
    for row in rows:
        groups.setdefault((row["candidate"], row["decoder"]), []).append(row)
    baseline = max(v["wall_fps"] for v in groups[("baseline", "original")])
    eligible = [
        (min(r["wall_fps"] for r in group), candidate, decoder)
        for (candidate, decoder), group in groups.items()
        if candidate != "baseline"
        and len(group) >= 2
        and all(r["passed"] for r in group)
    ]
    if not eligible:
        return
    fps, candidate, decoder = max(eligible)
    if fps <= baseline:
        return
    selected = build_dir / "selected-playback"
    tmp = selected.with_suffix(".tmp")
    tmp.write_text(f"{results.name} {candidate} {decoder}\n")
    tmp.replace(selected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("samples", type=Path)
    parser.add_argument("build_dir", type=Path)
    args = parser.parse_args()
    rows = summarize(args.results, args.samples, args.build_dir)
    if any(r["trial"] == "confirm-stream" for r in rows):
        select_confirmed(rows, args.results, args.build_dir)
    for row in rows:
        print(
            f"{row['trial']:16} {row['fps']:6.2f} FPS   worst relative IoU loss {row['max_relative_iou_loss_pct']:6.2f}%"
        )
