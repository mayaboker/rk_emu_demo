"""CPU reference and RK3588-targeted RKNN Toolkit2 software simulator."""
from contextlib import contextmanager
import ctypes
import hashlib
from datetime import datetime, timezone
import os
import sys
from pathlib import Path
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "template": ROOT / "models/nanotrack_backbone_template.onnx",
    "search": ROOT / "models/nanotrack_backbone.onnx",
    "head": ROOT / "models/nanotrack_head.onnx",
}


class Reference:
    def __init__(self):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.graphs = {k: ort.InferenceSession(str(p), options, providers=["CPUExecutionProvider"])
                       for k, p in MODELS.items()}

    def run(self, graph, *inputs):
        session = self.graphs[graph]
        return session.run(None, {meta.name: value for meta, value in
                                  zip(session.get_inputs(), inputs, strict=True)})


def checked(status, operation):
    if status != 0:
        raise RuntimeError(f"{operation} failed with RKNN status {status}")


@contextmanager
def conversion_report(directory, name, *, export):
    """Capture both Toolkit2 Python logs and native compiler writes on Linux."""
    if not export:
        yield
        return
    reports = directory / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    path = reports / f"{name}-{stamp}.log"
    print(f"RKNN conversion report: {path}", flush=True)

    def flush():
        sys.stdout.flush()
        sys.stderr.flush()
        ctypes.CDLL(None).fflush(None)

    with path.open("xb") as log:
        flush()
        stdout, stderr = os.dup(1), os.dup(2)
        try:
            os.dup2(log.fileno(), 1)
            os.dup2(log.fileno(), 2)
            yield
            artifact = directory / f"{name}.rknn"
            checksum = hashlib.sha256(artifact.read_bytes()).hexdigest()
            print(f"Exported RKNN SHA-256: {checksum}  {artifact.name}", flush=True)
        except Exception as exc:
            print(f"Conversion failed: {exc}", file=sys.stderr, flush=True)
            raise
        finally:
            try:
                flush()
            finally:
                os.dup2(stdout, 1)
                os.dup2(stderr, 2)
                os.close(stdout)
                os.close(stderr)


class Simulator:
    def __init__(self, profile, out, *, export=True):
        from rknn.api import RKNN
        self.graphs = {}
        build = out / "models" / profile
        if export:
            build.mkdir(parents=True, exist_ok=True)
        try:
            for name, source in MODELS.items():
                with conversion_report(build, name, export=export):
                    model = RKNN(verbose=export)
                    self.graphs[name] = model
                    quantize = profile == "int8" or (profile == "mixed" and name == "head")
                    checked(model.config(target_platform="rk3588", optimization_level=3,
                                         quantized_method="channel", quantized_algorithm="normal"), "config")
                    checked(model.load_onnx(model=str(source)), f"load {name}")
                    dataset = str(out / "calibration" / f"{name}.txt") if quantize else None
                    checked(model.build(do_quantization=quantize, dataset=dataset), f"build {name}")
                    if export:
                        checked(model.export_rknn(str(build / f"{name}.rknn")), f"export {name}")
                checked(model.init_runtime(), f"start simulator for {name}")
        except BaseException:
            self.close()
            raise

    def run(self, graph, *inputs):
        outputs = self.graphs[graph].inference(
            inputs=[np.ascontiguousarray(x) for x in inputs], data_format=["nchw"] * len(inputs))
        if outputs is None or not all(np.isfinite(x).all() for x in outputs):
            raise RuntimeError(f"Invalid simulator output for {graph}")
        return outputs

    def close(self):
        for model in self.graphs.values():
            model.release()
        self.graphs.clear()


class GainSimulator:
    """RK3588-targeted KalmanNet gain graph in the host software simulator."""

    def __init__(self, source):
        from rknn.api import RKNN

        self.model = RKNN(verbose=False)
        try:
            checked(self.model.config(target_platform="rk3588", optimization_level=3), "configure gain")
            checked(self.model.load_onnx(model=str(source)), "load gain")
            checked(self.model.build(do_quantization=False), "build gain")
            checked(self.model.init_runtime(), "start gain simulator")
        except BaseException:
            self.close()
            raise

    def run(self, graph, *inputs):
        if graph != "gain":
            raise KeyError(graph)
        outputs = self.model.inference(
            inputs=[np.ascontiguousarray(x) for x in inputs],
            data_format=["nchw"] * len(inputs),
        )
        if outputs is None or [x.shape for x in outputs] != [(1, 64, 1, 1)]:
            raise RuntimeError(f"Unexpected simulator gain outputs: {None if outputs is None else [x.shape for x in outputs]}")
        if not np.isfinite(outputs[0]).all():
            raise RuntimeError("Nonfinite simulator gain output")
        return outputs

    def close(self):
        self.model.release()
