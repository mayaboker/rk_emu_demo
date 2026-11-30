"""Sequential playback trials on the board, with the production viewer and evaluator."""

import argparse
import json
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import CLOCK_BOOTTIME, clock_gettime

import cv2

from nanotrack.board import DATA, VIDEO, Board
from nanotrack.data import TEST, evaluate, write_json
from nanotrack.viewer import PlaybackStopped, playback
from sglatrack.board import open_graphs
from sglatrack.tracker import Tracker
from sglatrack.tuning.display import pipelined_display
from sglatrack.tuning.patches import pack_pixels
from sglatrack.tuning.stream import Car1Stream


class FusedTracker(Tracker):
    def predict(self, search):
        return self.backend.run("tracker", self.template, search)


class PackedTracker(FusedTracker):
    def __init__(self, backend, params=None, *, factor):
        super().__init__(backend, params)
        self.factor = factor

    def initialize(self, frame, box):
        super().initialize(frame, box)
        self.template = pack_pixels(self.template, 6, self.factor)

    def predict(self, search):
        return super().predict(pack_pixels(search, 12, self.factor))


def open_candidate(stack, candidate):
    from rknnlite.api import RKNNLite

    directory = Path("candidates") / candidate
    meta = json.loads((directory / "model.json").read_text())
    w = meta.get("output_width", 16)
    graphs = Board(
        stack,
        {"tracker": meta["sha256"]},
        directory=directory,
        shapes={"tracker": [(1, 1, w, w), (1, 2, w, w), (1, 2, w, w)]},
        core_mask=RKNNLite.NPU_CORE_0_1_2,
    )
    factor = meta.get("pack_factor", 1)
    factory = partial(PackedTracker, factor=factor) if factor > 1 else FusedTracker
    return graphs, factory


def trial(name, candidate, output=Path("results"), *, sequential=False, pipeline=False):
    dest = output / name
    with ExitStack() as stack:
        if candidate == "baseline":
            graphs = open_graphs(stack, "fp16", 3)
            factory = Tracker
        else:
            graphs, factory = open_candidate(stack, candidate)
        with playback(name, "SGLATrack-DeiT") as viewer:
            start = clock_gettime(CLOCK_BOOTTIME)
            options = {}
            if sequential:
                stream = stack.enter_context(Car1Stream(VIDEO))
                options["frame_source"] = stream.segment
            evaluate_with = partial(
                evaluate,
                graphs,
                None,
                TEST,
                DATA,
                VIDEO,
                dest,
                tracker_factory=factory,
                **options,
            )
            segments = (
                pipelined_display(viewer, evaluate_with)
                if pipeline
                else evaluate_with(viewer)
            )
            end = clock_gettime(CLOCK_BOOTTIME)
    updates = sum(v["updates"] for v in segments.values())
    assert updates == 876 and [v["scored"] for v in segments.values()] == [
        250,
        285,
        274,
    ]
    seconds = sum(v["updates"] / v["replay_fps"] for v in segments.values())
    row = {
        "name": name,
        "candidate": candidate,
        "start": start,
        "end": end,
        "segments": segments,
        "fps": updates / seconds,
        "min_fps": min(v["replay_fps"] for v in segments.values()),
    }
    write_json(dest / "trial.json", row)
    return row


def turbo_study(output):
    output.mkdir(parents=True, exist_ok=True)
    original = json.loads(Path("results/baseline/trial.json").read_text())
    control = json.loads(Path("results/stream-c23/trial.json").read_text())
    rows = []

    def run(name, candidate, pipeline):
        path = output / name / "trial.json"
        row = (
            json.loads(path.read_text())
            if path.exists()
            else trial(name, candidate, output, sequential=True, pipeline=pipeline)
        )
        seg = row["segments"]
        row.update(
            pipeline=pipeline,
            wall_fps=876 / (row["end"] - row["start"]),
            tracking_fps=876 / sum(v["updates"] / v["host_fps"] for v in seg.values()),
            passed=all(
                v["mean_iou"] >= 0.95 * ref["segments"][k]["mean_iou"]
                for k, v in seg.items()
                for ref in (original, control)
            ),
        )
        rows.append(row)
        write_json(output / "trials.json", rows)
        print(
            name,
            round(row["wall_fps"], 2),
            round(row["tracking_fps"], 2),
            row["passed"],
            flush=True,
        )

    for name, candidate, pipeline in [
        ("control", "c23", False),
        ("packed4", "c25", False),
        ("packed16", "c26", False),
        ("pipeline23", "c23", True),
        ("pipeline25", "c25", True),
        ("pipeline26", "c26", True),
        ("control-repeat", "c23", False),
        ("pipeline23-repeat", "c23", True),
    ]:
        run(name, candidate, pipeline)
    passed = [r for r in rows if r["passed"] and r["pipeline"]]
    peak = max(r["wall_fps"] for r in passed)
    winner = max(
        (r for r in passed if r["wall_fps"] >= peak - 0.5),
        key=lambda r: r["tracking_fps"],
    )["candidate"]
    run("confirm1", winner, True)
    run("confirm2", winner, True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidate", choices=[p.name for p in Path("candidates").iterdir()]
    )
    parser.add_argument(
        "--sequential",
        action="store_true",
        help="Use continuous car1 decode and bounded prefetch",
    )
    parser.add_argument(
        "--followup",
        action="store_true",
        help="Benchmark continuous decode for the best prior candidates",
    )
    parser.add_argument("--pipeline", action="store_true")
    parser.add_argument("--turbo-study", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.turbo_study:
        turbo_study(args.turbo_study)
        return
    if args.candidate:
        with TemporaryDirectory() as tmp:
            row = trial(
                args.candidate,
                args.candidate,
                Path(tmp),
                sequential=args.sequential,
                pipeline=args.pipeline,
            )
            segments = row["segments"].values()
            updates = sum(s["updates"] for s in segments)
            tracking_seconds = sum(s["updates"] / s["host_fps"] for s in segments)
            print(
                f"{updates} updates: {updates / (row['end'] - row['start']):.2f} "
                f"full-playback FPS, {updates / tracking_seconds:.2f} tracking FPS",
                flush=True,
            )
        return
    if args.followup:
        runs = json.loads(Path("results/trials.json").read_text())
        ranked = sorted(
            (r for r in runs if r.get("accuracy_pass")), key=lambda r: -r["fps"]
        )
        others = [r["candidate"] for r in ranked[:3]]
        measured = {r["candidate"] for r in runs}
        additional = [
            p.name
            for p in sorted(Path("candidates").iterdir())
            if p.name not in measured
        ]
        finished = {r["name"] for r in runs}
        for name in ["baseline", *others, *additional]:
            if "stream-" + name in finished:
                continue
            row = trial("stream-" + name, name, sequential=True)
            runs.append(row)
            write_json(Path("results/trials.json"), runs)
        valid = [
            r
            for r in runs
            if r["name"].startswith("stream-")
            and all(
                v["mean_iou"] >= 0.95 * runs[0]["segments"][k]["mean_iou"]
                for k, v in r["segments"].items()
            )
        ]
        best = max(valid, key=lambda r: 876 / (r["end"] - r["start"]))
        runs = [r for r in runs if r["name"] != "confirm-stream"]
        runs.append(trial("confirm-stream", best["candidate"], sequential=True))
        write_json(Path("results/trials.json"), runs)
        return
    runs = []
    baseline = trial("baseline", "baseline")
    runs.append(baseline)
    # The first stage tests 12 original-decoder exports; follow-ups test compact outputs.
    for directory in sorted(Path("candidates").iterdir())[:12]:
        row = trial(directory.name, directory.name)
        row["accuracy_pass"] = all(
            v["mean_iou"] >= 0.95 * baseline["segments"][key]["mean_iou"]
            for key, v in row["segments"].items()
        )
        runs.append(row)
        write_json(Path("results/trials.json"), runs)
        print(
            f"MEASURED {directory.name} {row['fps']:.2f} FPS  accuracy={row['accuracy_pass']}",
            flush=True,
        )
    valid = [baseline] + [r for r in runs[1:] if r["accuracy_pass"]]
    winner = max(valid, key=lambda r: r["fps"])["candidate"]
    for tag, candidate in (("repeat-baseline", "baseline"), ("repeat-winner", winner)):
        runs.append(trial(tag, candidate))
        write_json(Path("results/trials.json"), runs)


if __name__ == "__main__":
    try:
        main()
    except PlaybackStopped:
        pass
