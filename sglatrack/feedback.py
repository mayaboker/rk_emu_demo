"""SGLATrack candidate 25 adapter for the shared KalmanNet feedback replay."""
from contextlib import contextmanager

import numpy as np

from .tracker import Tracker
from .tuning.patches import pack_pixels


class FeedbackTracker(Tracker):
    name = "SGLATrack"
    tracking_threshold = 0.45
    recovery_threshold = 0.25
    refresh_threshold = 0.40

    def __init__(self, backend, params=None, diagnostics=False):
        super().__init__(backend, params)
        self.diagnostics = diagnostics

    def aim(self, box):
        self.box = np.asarray(box).copy()

    def initialize(self, frame, box):
        super().initialize(frame, box)
        self.template = pack_pixels(self.template, 6, 4)

    def predict(self, search):
        return self.backend.run("tracker", self.template, pack_pixels(search, 12, 4))

    def track(self, frame):
        box, _ = super().track(frame)
        score = float(np.clip(self.selected_score, 0, 1))
        # The response alert compares the center-head log odds over time.
        clipped = np.clip(score, 1e-6, 1 - 1e-6)
        self.margin = float(np.log(clipped / (1 - clipped)))
        self.last_diagnostic = None
        if self.diagnostics:
            self.last_diagnostic = {
                "head": "center",
                "selected_row_col": self.selected_cell,
                "center_scores": self.center_scores.tolist(),
                "selected_score": score,
                "selected_logit_margin": self.margin,
            }
        return box, score


@contextmanager
def simulator(directory):
    from rknn.api import RKNN

    from nanotrack.backend import checked

    class FusedGraph:
        def run(self, name, *inputs):
            outputs = model.inference(
                inputs=[np.ascontiguousarray(x) for x in inputs],
                data_format=["nchw"] * len(inputs),
            )
            if outputs is None or not all(np.isfinite(x).all() for x in outputs):
                raise RuntimeError(f"Invalid SGLATrack output for {name}")
            return outputs

    model = RKNN(verbose=False)
    try:
        checked(model.config(target_platform="rk3588", optimization_level=3,
                             quantized_method="channel", quantized_algorithm="normal"),
                "configure SGLATrack")
        checked(model.load_onnx(model=str(directory / "tracker.onnx")), "load SGLATrack")
        checked(model.build(do_quantization=True, dataset=str(directory / "calibration/pairs.txt")),
                "build SGLATrack")
        checked(model.init_runtime(), "start SGLATrack simulator")
        yield FusedGraph()
    finally:
        model.release()
