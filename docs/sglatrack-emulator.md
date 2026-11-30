# Run SGLATrack-DeiT on car1 with the RK3588 simulator

This experiment uses the authors’ pretrained epoch-297 DeiT tracker from the CVPR 2025 paper. It shares NanoTrack’s video, segment resets, ground-truth coordinates, scoring, and playback overlay. Each model has its own crops, normalization, calibration tensors, and tracking logic. [Paper](https://arxiv.org/abs/2503.06625) · [Upstream implementation at the tested revision](https://github.com/GXNU-ZhongLab/SGLATrack/tree/6eb0f977d3a5f6c080b8b2ec89c3e97705384afe)

## Play the existing export

From the project root on the Linux PC, run the following in a graphical desktop session. The exported ONNX graphs are already under `artifacts/sglatrack/onnx/`.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m sglatrack \
  --profile fp16 --split car1 --view
```

The toolkit builds all seven graphs and starts its software simulator before opening the window. Each frame shows the prediction in green, ground truth in orange, tracking FPS, and IoU. Press **Q** or **Esc** to exit. Omit `--view` to score the entire movie unattended. Windowed playback uses temporary results, so closing it early preserves your benchmark. Completed unattended runs write a CSV for each segment and a `summary.json` under `artifacts/sglatrack/car1/<profile>/`. Rerunning a split/profile writes to the same location.

## Reproduce the pretrained export on a fresh checkout

Run once from the project root. The exporter verifies the checkpoint SHA-256, loads the complete state dictionary, checks the selected path against the original PyTorch network, then checks every exported ONNX graph against PyTorch on fixed inputs.

```bash
uv sync --frozen --extra sgla-export
mkdir -p artifacts/sglatrack
git clone https://github.com/GXNU-ZhongLab/SGLATrack artifacts/sglatrack/upstream
git -C artifacts/sglatrack/upstream checkout --detach 6eb0f977d3a5f6c080b8b2ec89c3e97705384afe
curl -fL 'https://drive.usercontent.google.com/download?id=1drpP3afnTmAj4iASG-o300j0_NLiX1-d&export=download&confirm=t' \
  -o artifacts/sglatrack/sglatrack_ep0297.pth.tar
OMP_NUM_THREADS=1 uv run --frozen --extra sgla-export python -m sglatrack.export
```

The router processes a 128 × 128 template and a 256 × 256 search crop through six shared blocks. It returns the tokens and six route scores. The host selects the highest score for each frame and runs the corresponding tail. Each tail contains one candidate transformer block and the center prediction head. This split preserves the checkpoint’s input-dependent layer choice. The host also decodes the score, size, and offset maps and updates the box. [Exporter](../sglatrack/export.py) · [Tracking implementation](../sglatrack/tracker.py)

## Compare precision on the same data

On this PC the runner defaults to the extracted UAV123_10fps dataset and `data/car1.mp4`. Elsewhere pass `--data /path/to/UAV123_10fps --video /path/to/car1.mp4`. The extracted dataset supplies the car2–car4 calibration frames and car5/car7 development frames. For an FP16 or ONNX car1-only replay, `--data data` uses the bundled car1 annotations.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for profile in onnx fp16 mixed int8; do
  uv run --frozen python -m sglatrack --profile "$profile" --split dev || break
done
```

**FP16** disables build-time quantization for every graph. **Mixed** quantizes the six tails and keeps the router in floating point. **INT8** requests quantization for the router and all six tails. These names describe compiler settings. Hardware operator placement and throughput require a board run.

Calibration uses the same 48 frame pairs as NanoTrack. It creates SGLATrack-specific normalized RGB inputs and saves paired template/search paths in `calibration/router.txt`. All six tails use `calibration/tokens.txt`, containing floating-point router outputs for those pairs. These paths are under `artifacts/sglatrack/`. Run the ONNX reference first to generate automatic `gate.json` comparisons. Each development sequence permits a mean IoU drop of up to 0.02 from SGLATrack ONNX. [Runner and calibration code](../sglatrack/__main__.py)

| Development mean IoU | ONNX | FP16 | Mixed | INT8 |
| --- | ---: | ---: | ---: | ---: |
| car5 | 0.9339 | 0.9335 | 0.9327 | 0.9329 |
| car7 | 0.4616 | 0.4445 | 0.4511 | 0.4338 |

FP16 and mixed qualified for the held-out car1 replay. Full INT8 dropped 0.0278 on car7. Use simulator timings to characterize the PC run. The 30 FPS target refers to the complete tracking loop on the ROCK 5B.

## Held-out car1 results

Mean IoU excludes the initialization frame and frames without a visible ground-truth box. All three runs completed 876 tracking updates across the three segments.

| Segment | NanoTrack V3 FP16 | SGLATrack ONNX | SGLATrack FP16 | SGLATrack mixed |
| --- | ---: | ---: | ---: | ---: |
| car1_1 | 0.8512 | 0.8814 | 0.8816 | 0.8797 |
| car1_2 | 0.7084 | 0.7698 | 0.7783 | 0.7848 |
| car1_3 | 0.5783 | 0.6353 | 0.6338 | 0.6336 |

The compiler logged `Unkown op target: 0` during these builds. Export and simulator inference completed for all profiles. Operator placement and the 30 FPS goal remain unverified on hardware.

For the later car1 optimization experiment, see [SGLATrack live playback tuning](sglatrack-car1-tuning.md).

## Play on the ROCK 5B with a live utilization graph

From a graphical VS Code session, run **Tasks: Run Task → SGLATrack: Play car1 on ROCK 5B with live CPU and NPU utilization**. The equivalent terminal command is:

```bash
bash deploy/rock5b/sglatrack.sh
```

The first launch connects to `radxa@10.0.0.58` using your SSH key. It uses the existing board virtual environment in `~/projects/nanotracker`, transfers a checksum-verified release, and runs the headless benchmark. Benchmark progress appears in the terminal. A release includes the 14 FP16/mixed graph files, simulator reference tensors, SGLATrack ONNX accuracy baseline, runtime, and labeled car1 video.

Before timing each configuration, the runner checks router output shapes, the selected route, and both router outputs against the simulator. It checks all three outputs of each tail with the same reference tokens. The tensor check allows a normalized RMS error of 0.10. The full-video gate checks frame counts and permits at most a 0.02 mean IoU drop on each segment.

The runner benchmarks both precision profiles on core 0, adding cores 0+1 and then 0+1+2 only when needed. A passing configuration must deliver at least 30 end-to-end FPS and p95 tracking time of at most 33.3 ms on every segment. At the first passing core count, the smaller worst-segment p95 wins. If all core counts miss the timing target, playback uses the accurate configuration with the highest minimum segment FPS. The first launch prints the measured selection and the directory containing the hardware reports. Later launches reuse the selection for that release.

After benchmarking, enter the board sudo password in the task terminal for the utilization sampler. The video shows segment, predicted box, FPS, and IoU. Its title identifies the precision and cores. The separate PC window plots all three NPU core loads and aggregate board CPU usage (0–100% across all eight CPUs) at approximately 250 ms intervals, starting two seconds before playback. Press **Q** or **Esc** in either window to close both sessions.

### Measured ROCK 5B results

All six configurations completed 876 tracking updates and passed the per-segment IoU gate. The benchmark selected FP16 on cores 0+1+2. Its three segment rates were 15.31, 15.01 and 15.47 FPS. The 30 FPS target remains unmet.

| Requested cores | FP16 minimum FPS | Mixed minimum FPS | FP16 worst p95 (ms) | Mixed worst p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| 0 | 11.56 | 11.43 | 93.16 | 94.48 |
| 0+1 | 12.97 | 13.14 | 88.84 | 91.29 |
| 0+1+2 | 15.01 | 14.31 | 83.75 | 83.07 |

[All hardware benchmark results](../artifacts/sglatrack/board/candidates.json) · [Selected configuration](../artifacts/sglatrack/board/selected.json)
