"""Capture graph contracts and dataset lineage for reproducible comparisons."""
import json
import onnx

from .backend import MODELS, ROOT
from .data import CAL, DEV, TEST, digest, write_json


def tensor_info(value):
    tensor = value.type.tensor_type
    return dict(name=value.name, dtype=onnx.TensorProto.DataType.Name(tensor.elem_type),
                shape=[d.dim_value for d in tensor.shape.dim])


def record(data, video, out):
    graphs = {}
    for name, path in MODELS.items():
        model = onnx.load(path)
        graphs[name] = dict(file=path.name, sha256=digest(path),
                            opsets={op.domain or "ai.onnx":op.version for op in model.opset_import},
                            inputs=[tensor_info(v) for v in model.graph.input],
                            outputs=[tensor_info(v) for v in model.graph.output])
    samples = json.loads((out / "calibration/pairs.json").read_text())
    for sample in samples:
        sequence = sample["sequence"]
        folder = data / "data_seq/UAV123_10fps" / sequence
        for role in ("template", "search"):
            image = folder / f"{sample[role + '_frame']:06}.jpg"
            sample[role + "_sha256"] = digest(image)
    names = list(CAL) + [name for name, _, _ in DEV + TEST]
    write_json(out / "inventory.json", dict(graphs=graphs,
        input_contract="NCHW float32, BGR 0..255, batch 1, bilinear resize, initial-frame mean padding",
        dataset=str(data.resolve()), video=str(video.resolve()), video_sha256=digest(video),
        labels_sha256={n:digest(data / "anno/UAV123_10fps" / f"{n}.txt") for n in names},
        calibration_pairs=samples, wheel_sha256=digest(next((ROOT / "vendor").glob("*.whl"))),
        compiler=dict(target="rk3588", optimization_level=3, quantized_method="channel",
                      quantized_algorithm="normal", quantized_dtype="w8a8")))
