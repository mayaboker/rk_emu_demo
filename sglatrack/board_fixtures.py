"""Create profile-specific simulator reference tensors for ROCK 5B validation."""
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from nanotrack.data import digest, write_json
from .__main__ import Graphs

ROOT = Path("artifacts/sglatrack")


def main():
    dest = ROOT / "fixtures"
    dest.mkdir(exist_ok=True)
    prefix = ROOT / "calibration/car2_1"
    z, x = (np.load(f"{prefix}_{name}.npy") for name in ("template", "search"))
    hashes = {}
    for profile in ("fp16", "mixed"):
        with ExitStack() as stack:
            graphs = Graphs(ROOT, profile, stack, export=False)
            tokens, routes = graphs.run("router", z, x)
            arrays = dict(template=z, search=x, tokens=tokens, routes=routes)
            for i in range(6):
                for j, output in enumerate(graphs.run(f"tail{i}", tokens)):
                    arrays[f"tail{i}_{j}"] = output
            np.savez_compressed(dest / f"{profile}.npz", **arrays)
            hashes[profile] = {name: digest(ROOT / "models" / profile / f"{name}.rknn")
                               for name in graphs.sessions}
    write_json(dest / "models.json", hashes)


if __name__ == "__main__":
    main()
