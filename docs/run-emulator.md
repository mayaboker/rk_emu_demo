# Run NanoTrack V3 in the RK3588 simulator

Run these commands on an **x86-64 Linux PC** with `uv`. The project's Python 3.10 environment uses Rockchip RKNN-Toolkit2 2.3.2. The simulator runs locally, including when the ROCK 5B is offline.

## Watch the existing INT8 example

From this workstation, open a desktop terminal and run:

```bash
cd /home/user/projects/rk_emu_demo
uv sync --frozen
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --frozen python -m nanotrack --replay int8 --video data/car1.mp4 --data data --show
```

This uses the bundled movie and its three annotation files. Replay also reads the frozen experiment settings and calibration tensors under `artifacts/`. It builds the template backbone, search backbone, and tracking head from ONNX in memory. The message `Target is None, use simulator!` confirms that the PC is executing the RK3588-targeted graphs.

The green box is the prediction. The orange box is the labeled car. **IoU** measures their overlap on the current frame, and **Tracking FPS** averages the last 30 updates on the PC. The window plays at up to 30 FPS. Press **Q** or **Esc** to close it.

## Watch NanoTrack with KalmanNet feedback

Run the VS Code task **NanoTrack V3 + KalmanNet: Play car1 in RK3588 emulator**, or use:

```bash
run="artifacts/kalmannet/runs/emu-$(date -u +%Y%m%dT%H%M%SZ)-$$"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python -m nanotrack.kalmannet \
  --runtime simulator --show --video data/car1.mp4 --output "$run"
```

The emulator builds the three INT8 NanoTrack graphs and the FP16 KalmanNet gain graph in memory. It checks the gain graph against the saved fixtures before playback. The first frame uses the bundled seed box. Magenta is the current NanoTrack proposal; green is the KalmanNet estimate or recovery forecast. The feedback controller steers the next search crop. It compares each proposal with trusted image patches, so a high network score alone cannot update KalmanNet during an appearance mismatch. Press **R** to request a search, or **Q** or **Esc** to close playback. A completed run saves `blind.csv` and `report.json` under the printed run path. The CSV includes `appearance_score`, a normalized patch correlation from -1 to 1. This is host simulation, so the window shows simulator labels and the report has no NPU core assignments.

## Reading NanoTrack's target score

**Target score** is the foreground softmax score of the selected box location. NanoTrack selects that location using size/aspect penalties and a spatial window. The displayed score is the original classifier output at that location. It is not calibrated as a probability that this is still the same car.

**Score dip** means one or two consecutive updates below 0.95. **Possible loss** starts on the third and clears when the score returns to 0.95 or higher. Each segment resets the counter. The warning uses only network output and leaves the tracker’s box and search crop unchanged. The separate annotation label shows **Poor overlap** for IoU below 0.20, **Partial overlap** from 0.20 to below 0.50, and **On target** from 0.50 upward. **No visible label** means IoU cannot be measured. The frame CSVs include `confidence`, `score_status`, `iou`, and `annotation_status`.

In the 876-update ROCK 5B INT8 playback, the target lacked visible annotations on frames 509–515 and 733–792. On its return, NanoTrack showed poor overlap on frames 516–543 and 793–877. Frame 543 ends the second segment and also seeds the next segment. The warning covered all 113 visible poor-overlap updates, but also flagged 82 of 693 on-target updates. At frame 407 it warned with IoU 0.612. At frame 793 the score was 0.922 with IoU zero. The threshold is a diagnostic default for this example; other models, runtimes, and footage can yield different score distributions. [Score and IoU by frame](../artifacts/board/nanotrack-score/confidence-and-iou.png)

## Save a benchmark without a window

From the same terminal, omit `--show` to write a summary and one CSV per segment:

```bash
uv run --frozen python -m nanotrack --replay int8 --video data/car1.mp4 --data data
cat artifacts/replay/int8/summary.json
```

Each CSV records the source frame, predicted box, confidence, IoU, decode time, and tracking time. Windowed playback uses temporary results. To compare accuracy against the pretrained ONNX CPU reference, repeat this command with `--replay onnx`. Simulator timings describe the host PC. Measure deployment FPS on the board.

## Prepare a fresh experiment

Run this once if `artifacts/frozen.json` is missing or the project moved and the calibration lists still reference the old directory. This step needs the **full extracted UAV123_10fps dataset**, including `anno/` and `data_seq/`. The bundled `data/` directory contains only the inputs needed for replay.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --frozen python -m nanotrack \
  --video data/car1.mp4 \
  --data /home/user/datasets/Dataset_UAV123_10fps/UAV123_10fps
```

On another PC, substitute the path to your extracted dataset. The experiment generates calibration inputs, builds FP16, mixed, and INT8 profiles, then evaluates qualifying profiles on the three car1 segments. Check `artifacts/acceptance.json` for results. To keep a separate experiment, pass `--out DIR` to both the preparation and replay commands.
