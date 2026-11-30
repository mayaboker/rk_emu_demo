# Convert pretrained NanoTrack V3 from ONNX to INT8 RKNN

NanoTrack V3 produces three RK3588 model files. The template backbone encodes the initial target once, the search backbone encodes a new crop each frame, and the head compares their features to estimate the target location. Each graph needs calibration samples that match what it receives during tracking.

## Reproduce the conversion on a PC

Run the following from the project root on x86-64 Linux with uv and Python 3.10. Set `--data` to the extracted UAV123 10fps dataset containing the labeled car sequences. The bundled `car1.mp4` is the evaluation movie. Calibration and development use additional sequences from the extracted dataset.

```bash
uv sync --frozen
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m nanotrack \
  --data /home/user/datasets/Dataset_UAV123_10fps/UAV123_10fps \
  --video data/car1.mp4 \
  --out artifacts/int8-experiment
```

This command prepares calibration tensors, builds all three precision profiles, and evaluates them. The full INT8 files are `template.rknn`, `search.rknn`, and `head.rknn` in `artifacts/int8-experiment/models/int8/`. All output paths below are relative to the selected output directory.

## Prepare representative calibration inputs

Post-training quantization keeps the pretrained weights and uses example inputs to estimate the activation ranges encountered during inference. The compiler maps floating-point values onto a finite set of integer levels. Too wide a range reduces precision for common values. Too narrow a range clips large responses. The annotations locate representative crops and support accuracy measurements. Calibration itself requires no weight training.

| Graph | Input to the ONNX graph, in NCHW order | One row of its calibration list |
| --- | --- | --- |
| Template backbone | BGR crop, 1 × 3 × 127 × 127 | One crop tensor path in `calibration/template.txt` |
| Search backbone | BGR crop, 1 × 3 × 255 × 255 | One crop tensor path in `calibration/search.txt` |
| Tracking head | Template features, 1 × 96 × 8 × 8, then search features, 1 × 96 × 16 × 16 | Two space-separated feature tensor paths from the same pair in `calibration/head.txt` |

The sampler selects 16 pairs each from **car2, car3, and car4**, for 48 pairs in total. Each search frame comes five frames after its template frame. Both need a valid target box. Both crops use the earlier box as their center, so the later crop preserves the displacement the tracker must handle. The pipeline uses the tracking crop function and saves float32 BGR pixels on the 0–255 scale. It then runs the two ONNX backbones to generate the paired head inputs. The lists contain absolute paths to the saved NumPy arrays. Regenerate them after moving the experiment. Frame identities are recorded in `calibration/pairs.json`. [Calibration implementation](../nanotrack/data.py) · [Pretrained model provenance](../models/SOURCE.md)

## Optimize, quantize, and export

For each graph, the converter creates an RKNN-Toolkit2 instance and runs these steps in order. [Converter implementation](../nanotrack/backend.py)

1. **Configure the compiler.** The project sets `target_platform="rk3588"`, `optimization_level=3`, `quantized_method="channel"`, and `quantized_algorithm="normal"`. The optimization level controls compiler transformations. Channel-wise weight quantization lets channels with different weight ranges use different scales.
2. **Import the graph.** `load_onnx()` reads the corresponding pretrained ONNX file. The template variant uses the search backbone weights with a fixed 127 × 127 input.
3. **Build with the matching list.** For full INT8, each graph calls `build(do_quantization=True, dataset=...)` with its own list. The FP16 comparison disables quantization on all three graphs. The mixed comparison quantizes only the head, which helps isolate the effect of quantizing the backbones.
4. **Export and simulate.** `export_rknn()` writes each compiled graph to disk. Calling `init_runtime()` without a target starts the PC simulator. Cropping, decoding boxes, and updating the tracker are host operations outside the three graphs.

## Check accuracy before measuring speed

Start with `dev/int8/graph-parity.json`. It compares ONNX and simulator outputs on identical inputs and reports mean and maximum absolute differences. This checks a single pair. The stronger accuracy check is tracking across frames, where one inaccurate box can shift every subsequent search crop.

The development gate permits a mean intersection-over-union (IoU) drop of at most **0.02 on each of car5 and car7** relative to the frozen ONNX tracker. Higher IoU means better overlap with the labeled box. When adjusting calibration coverage or compiler settings, compare the same development frames with the same tracker settings. Freeze the selection before evaluating car1.

| Held-out car1 segment | Recorded ONNX mean IoU | Recorded INT8 simulator mean IoU |
| --- | ---: | ---: |
| 1 | 0.8490 | 0.8456 |
| 2 | 0.7080 | 0.7779 |
| 3 | 0.5763 | 0.5785 |

These are the repository’s saved results. Inspect `acceptance.json` in your own output directory after rebuilding. For the **30 FPS** goal, measure the complete per-frame tracking loop on the ROCK 5B. Simulator FPS measures execution on the PC. [Saved evaluation](../artifacts/acceptance.json) · [Run the emulator and view the tracking overlay](run-emulator.md)

## Read the layer conversion report

Each exported graph gets a timestamped RKNN-Toolkit2 log alongside the model, under `models/<profile>/reports/` in the experiment directory. For the default runs, use `artifacts/models/` for NanoTrack or `artifacts/sglatrack/models/` for SGLATrack. New exports keep previous logs. Simulator-only builds with export disabled leave these reports alone.

Open a log in VS Code and search for **Network Layer Information Table**. Each compiled row lists its operation, data type, compiler-assigned target, input/output shapes, cycle estimates, and full name. Earlier entries describe graph rewrites and node fusions, which can combine several ONNX nodes into one compiled operation. Cycle estimates come from the compiler. Measure latency on the board for runtime performance.

To find the newest SGLATrack mixed-precision router report from the project root:

```bash
report=$(ls -t artifacts/sglatrack/models/mixed/reports/router-*.log | head -1)
less -R +'/Network Layer Information Table' "$report"
```

The footer identifies the exported binary by SHA-256. For previously built models, the reports generated retrospectively came from separate rebuilds with the same inputs and settings. Compare the footer with `sha256sum` of a model to check for an exact binary match.
