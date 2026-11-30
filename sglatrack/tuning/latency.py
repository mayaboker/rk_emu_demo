"""Measure warm RKNNLite calls for the same car1 template and search image."""

import argparse
import json
from contextlib import ExitStack, closing
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from rknnlite.api import RKNNLite

from nanotrack.board import DATA, VIDEO, Board
from nanotrack.data import TEST, frames, labels, write_json
from sglatrack.tracker import crop
from sglatrack.tuning.patches import pack_pixels


def measure(output):
    name = TEST[0][0]
    box = labels(DATA, name)[0]
    with closing(frames(DATA, VIDEO, *TEST[0])) as source:
        inputs = [
            crop(next(source), box, factor, size)[0]
            for factor, size in ((2, 128), (4, 256))
        ]
    ids = ("c23", "c25", "c26")
    times = {key: [] for key in ids}
    with ExitStack() as stack:
        contexts = {}
        for key in ids:
            folder = Path("candidates") / key
            meta = json.loads((folder / "model.json").read_text())
            factor = meta.get("pack_factor", 1)
            board = Board(
                stack,
                {"tracker": meta["sha256"]},
                directory=folder,
                core_mask=RKNNLite.NPU_CORE_0_1_2,
                shapes={"tracker": [(1, 1, 12, 12), (1, 2, 12, 12), (1, 2, 12, 12)]},
            )
            tensors = [
                pack_pixels(x, w, factor) if factor > 1 else x
                for x, w in zip(inputs, (6, 12), strict=True)
            ]
            tensors = [np.ascontiguousarray(x.transpose(0, 2, 3, 1)) for x in tensors]
            contexts[key] = board.graphs["tracker"], tensors
        for round_id in range(6):
            for key in ids[round_id % 3 :] + ids[: round_id % 3]:
                graph, tensors = contexts[key]
                for i in range(25):
                    start = perf_counter_ns()
                    out = graph.inference(inputs=tensors, data_format=["nhwc", "nhwc"])
                    elapsed = (perf_counter_ns() - start) / 1e6
                    if out is None or out[0].shape != (1, 1, 12, 12):
                        raise RuntimeError(f"Invalid inference output for {key}")
                    if i >= 5:
                        times[key].append(elapsed)
    write_json(
        output,
        {
            key: {
                "p50_ms": float(np.median(v)),
                "p95_ms": float(np.percentile(v, 95)),
                "samples_ms": v,
            }
            for key, v in times.items()
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    measure(parser.parse_args().output)
