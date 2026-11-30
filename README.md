# NanoTrack V3 on an RK3588 simulator

Run a pretrained single-object tracker on an x86-64 Linux PC using Rockchip RKNN-Toolkit2. All three networks target RK3588. The experiment uses labeled UAV123 car recordings to calibrate and select parameters, then replays the held-out car1 movie through ONNX Runtime and the RKNN software simulator.

For copy-and-run NanoTrack examples, including KalmanNet feedback in the RK3588 simulator, see [Run NanoTrack V3 in the RK3588 simulator](docs/run-emulator.md).
For a dual-core hardware test and a frame-by-frame score audit, see [NanoTrack with KalmanNet on core 1](docs/nanotrack-kalmannet.md).
For the conversion workflow, see [Convert pretrained NanoTrack V3 from ONNX to INT8 RKNN](docs/onnx-to-int8.md).
For the pretrained transformer experiment on the same car1 video, see [Run SGLATrack-DeiT in the RK3588 simulator](docs/sglatrack-emulator.md).
For live GUI throughput, accuracy, and per-core utilization measured on the ROCK 5B, see the [SGLATrack hardware optimization study](docs/sglatrack-turbo.md).
For a shareable technical explanation, see [Converting SGLATrack to RKNN (PDF)](output/pdf/sglatrack-rknn-conversion.pdf).

## Convert ONNX to RKNN and run the PC simulator

From the project root, with uv and CPython 3.10 available:

```bash
uv sync --frozen
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m nanotrack
```

The local defaults point to `/home/user/projects/nano_tracker/data/car1.mp4` and `/home/user/datasets/Dataset_UAV123_10fps/UAV123_10fps`. On another PC, supply the same export and extracted dataset using `--video PATH --data PATH`. Use `--out DIR` to keep an independent experiment. The run writes per-frame predictions, summary metrics and compiled RKNN files. Each RKNN export also saves a timestamped native compiler log in the profile’s `reports/` directory. See [layer conversion reports](docs/onnx-to-int8.md#read-the-layer-conversion-report).

The command above performs the full conversion and evaluation in one run:

1. **Prepare calibration inputs.** ONNX Runtime runs the pretrained backbones on labeled car crops. The project writes template and search crop lists to `artifacts/calibration/template.txt` and `search.txt`. Each row of `head.txt` pairs the corresponding template and search **feature tensors**, in that order.
2. **Build each graph for RK3588.** The converter creates a separate `RKNN` instance for each ONNX file in `models/`, calls `config(target_platform="rk3588", optimization_level=3, ...)`, then `load_onnx()` and `build()`. For INT8 it passes `do_quantization=True` and the matching calibration list for each graph. Mixed precision quantizes only the head. FP16 disables quantization for all three.
3. **Export and start the simulator.** The full run calls `export_rknn()` to save `template.rknn`, `search.rknn` and `head.rknn` under `artifacts/models/<profile>/`. It then calls `init_runtime()` on each in-memory graph. The toolkit message `Target is None, use simulator!` confirms PC execution. The earlier `target_platform="rk3588"` selected the chip for compilation.
4. **Run inference and check accuracy.** The tracker calls `inference()` once on the template at initialization, then runs the search backbone and head for each update. Profiles that pass the development check advance to the held-out car1 replay. Open `artifacts/acceptance.json` for each segment’s IoU and pass/fail result. Reported FPS measures tracking on the host PC.

The conversion calls are in [nanotrack/backend.py](nanotrack/backend.py).

## Replay a converted profile

Replay a single profile using an existing experiment's frozen settings and calibration data:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m nanotrack --replay int8
```

To watch the INT8 tracker on your desktop:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m nanotrack --replay int8 --show
```

The green box is the prediction and the orange box is ground truth. The window shows per-frame IoU and tracking FPS averaged over the latest 30 updates. Initialization and frames without a valid annotation show `--` for IoU. Playback targets the movie's 30 FPS. Press **Q** or **Esc** to close the window.

Replay accepts `onnx`, `fp16`, `mixed` and `int8`. Simulator replays build the graphs from ONNX in memory and call `init_runtime()`. Exported binaries live in `artifacts/models/<profile>/` for later board validation. Calibration input lists contain absolute paths. Regenerate them with the full command after moving the workspace.

## Project layout

| Path | Purpose |
| --- | --- |
| `models/` | Three fixed-shape ONNX graphs, pretrained weight provenance and license |
| `vendor/`, `uv.lock` | RKNN-Toolkit2 2.3.2 Linux x86-64 wheel and locked host dependencies |
| `nanotrack/backend.py` | ONNX CPU sessions, RKNN conversion and software simulation |
| `nanotrack/tracker.py` | Common crop, cached template, score decoding and box updates |
| `nanotrack/data.py` | Calibration pair generation, labeled sequence reader, per-frame evaluation |
| `nanotrack/__main__.py` | Development sweep, candidate freeze, acceptance and replay |
| `artifacts/inventory.json` | Graph I/O names, shapes, dtypes, opsets, build settings and input file hashes |
| `artifacts/calibration/` | Source frame pairs, image tensors, paired head features and toolkit input lists |
| `artifacts/dev/`, `artifacts/frozen.json` | Parameter trials, same-input graph errors, development gates and selected configuration |
| `artifacts/car1/`, `artifacts/acceptance.json` | Independent trajectories, mean IoU, timing, pass/fail by segment and compiled model hashes |

## Data and network contract

- **Template.** At initialization, crop a 127×127 patch around the labeled target and cache its 1×96×8×8 feature tensor for the entire segment.
- **Search.** At every update, crop a 255×255 patch around the previous prediction and compute 1×96×16×16 search features. Both backbones take batch-one float32 BGR, 0–255, NCHW. Use context 0.5, first-frame mean-color padding and bilinear resizing.
- **Head.** Pass template features first and search features second. Decode two-class logits and four edge distances on the 15×15 grid at stride 16. Apply softmax, scale/aspect penalties, a Hann window and size smoothing. Both backends use the same decoder.
- **Calibration.** Use 16 visible frame pairs apiece from car2, car3 and car4. Each search frame follows its template by five source frames. Center the search on the earlier box. Generate paired feature tensors with the pretrained reference. The manifest identifies the source image for each calibration input.
- **Parameter selection.** Compare window influences 0.40, 0.455 and 0.50 on frames 1–120 of car5 and car7. Maximize the mean of the two sequence means. Hold the penalty at 0.138 and size update rate at 0.348. Compare three precision profiles using the winning tracker parameters. FP16 disables quantization throughout. Mixed quantizes the head only. INT8 quantizes all three graphs.
- **Acceptance.** Initialize once at each segment start. Use inclusive one-based frame ranges 1–251, 251–543 and 543–877. The endpoint shared by adjacent segments serves as an update for the previous run and initialization for the next. Convert label origins to zero-based pixel coordinates while keeping width and height. Process all frames including occlusions. Exclude initialization and missing ground truth from mean IoU. Require candidate mean IoU to be within 0.02 of the reference or higher on **each** segment.
- **Timing.** Per-frame tracking spans decoded frame to output box and includes crop, model calls, transfers through the backend and box decoding. Report initialization and decoding separately. Host FPS is the reciprocal of mean update time. Host p95 includes the first update and any lazy backend initialization it triggers. The video plays 877 UAV123_10fps samples at 30 FPS.

## Data for hardware selection

The 8 GB RK3588 has a one-stream target of at least 30 sustained FPS and p95 at or below 33.3 ms with every frame processed. Use the passing profiles and the same labeled movie on the board. For each run record:

| Measurement | Required metadata |
| --- | --- |
| Deployment identity | Board model and RAM, OS and kernel, RKNPU driver, librknnrt or Lite2 version, model SHA-256 and frozen tracker parameters |
| Runtime I/O | Actual tensor names, layouts, native dtypes, scales and zero points for each graph, input conversion and output dequantization, NPU core mask and thread settings |
| Workload | Movie and annotation hashes, frame order, initialization boxes, resolution, playback and source rates, decoder and BGR conversion |
| Conditions | CPU and NPU governors and clocks, cooling and temperature over the run, other load, warm-up length, sustained run length and repeats |
| Results | Processed and dropped frame counts, wall-clock throughput across repeated sequential updates, decoded-frame-to-box p50/p95, initialization and decode time, per-segment mean IoU and trajectories |

On the board, validate the full pipeline including feature layout and quantization between graphs before comparing timings. Among profiles satisfying both the accuracy and speed thresholds, choose the one with the lowest measured p95. The host wheel and simulator are for the PC phase.

Dataset attribution: Matthias Mueller, Neil Smith and Bernard Ghanem, *A Benchmark and Simulator for UAV Tracking*, ECCV 2016. Model provenance and checksums are in [models/SOURCE.md](models/SOURCE.md).

## ROCK 5B hardware deployment

The deployed copy is at `radxa@10.0.0.58:~/projects/nanotracker`. Run these commands on the board for a core-0 smoke test, an unpaced accuracy and timing benchmark, and local desktop playback:

```bash
cd ~/projects/nanotracker
.venv/bin/python -m nanotrack.board --smoke
.venv/bin/python -m nanotrack.board
.venv/bin/python -m nanotrack.board --show
```

From an SSH session, launch playback through the logged-in desktop user's service manager to use its display and X authorization:

```bash
cd ~/projects/nanotracker
systemd-run --user --wait --pipe --collect --working-directory="$PWD" \
  "$PWD/.venv/bin/python" -m nanotrack.board --show
```

To see NPU utilization on the PC during playback, open **Tasks: Run Task** in VS Code and select **NanoTrack V3: Play car1 with live NPU utilization**. You can also start it from a desktop terminal in the project root:

```bash
uv run --frozen python -m nanotrack.npu_monitor
```

Enter the board sudo password in the task terminal. The sampler reads `/sys/kernel/debug/rknpu/load` about four times per second, displays a two-second baseline, then starts the video over SSH with X11 forwarding. The graph shows the last 30 seconds of board-wide busy percentages for cores 0, 1, and 2. NanoTrack uses core 0. Press **Q** or **Esc** in either window to stop both sessions. Use the unpaced board benchmark above to measure the 30 FPS target.

Hardware inference uses the INT8 RKNN files, frozen parameters, reference metrics, and the movie and labels under `data/`. The CPython 3.11 ARM64 Lite2 wheel and native library are in `deploy/rock5b/vendor/`. Lite2 2.3.2 resolves a fixed system library path, so the board entry point supplies a process-local runtime resolver and verifies the loaded path. It submits NHWC tensors to the runtime and checks the shapes of the returned tensors.

To reproduce the copy from the PC, run from this project root:

```bash
ssh radxa@10.0.0.58 'mkdir -p ~/projects/nanotracker'
set -o pipefail
tar --exclude='.git' --exclude='.venv' --exclude='__pycache__' \
  --exclude='artifacts/board' --exclude='rock-5b_bookworm_kde_b5*' -cf - . | \
  ssh radxa@10.0.0.58 'cd ~/projects/nanotracker && tar -xf -'
```

For a fresh board environment, run on the ROCK 5B:

```bash
cd ~/projects/nanotracker
curl -fsSL https://astral.sh/uv/0.9.25/install.sh -o /tmp/nanotrack-install-uv.sh
UV_UNMANAGED_INSTALL="$HOME/.local/bin" sh /tmp/nanotrack-install-uv.sh
UV_PROJECT_ENVIRONMENT="$PWD/.venv" ~/.local/bin/uv sync \
  --project deploy/rock5b --python /usr/bin/python3.11 --frozen
```

The hardware benchmark writes per-frame CSVs and `artifacts/board/benchmark/report.json`. In the segment summaries, `replay_fps` includes decoding, tracking and scoring after initialization. `host_fps` and `host_p95_ms` measure tracking from decoded frame to box on the board. The speed gate uses unpaced replay throughput and tracking p95. HDMI playback writes a separate report under `artifacts/board/hdmi/` and its frame pacing affects `replay_fps`.
