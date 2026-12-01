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
  --runtime simulator --show --gain-log --video data/car1.mp4 --output "$run"
```

The emulator builds the three INT8 NanoTrack graphs and the FP16 KalmanNet gain graph in memory. It checks the gain graph against the saved fixtures before playback. The first frame uses the bundled seed box. Magenta shows the current NanoTrack proposal. The topmost red outline shows the final estimate, including the predicted location during recovery. The feedback controller steers the next search crop. It compares each proposal with trusted image patches, so a high network score alone cannot update KalmanNet during an appearance mismatch. Press **R** to request a search, or **Q** or **Esc** to close playback. A completed run saves `blind.csv` and `report.json` under the printed run path. The CSV includes `appearance_score`, a normalized patch correlation from -1 to 1. This is host simulation, so the window shows simulator labels and the report has no NPU core assignments.

`--gain-log` also saves `gain.jsonl`, one JSON object per frame. Each update records the NanoTrack measurement, KalmanNet prediction, their difference in pixels and normalized coordinates, the 4×4 gain, and the resulting estimate. The `gain_coordinates` field names the rows and columns of the matrix. The gain log also gives the predicted, measured, and estimated width-to-height ratios. The `innovation_xywh` field uses pixel units and `innovation_normalized` uses the four gain coordinates. The `siamese` object saves all 225 background logits, foreground logits, softmax scores, size penalties, ranking values, and box offsets, plus the selected and runner-up locations. The runner-up excludes the 3×3 neighborhood around the selected location. The `controller` object records the motion forecast, velocity, distance gate, appearance candidate, verification, and overlap with a pending proposal. These are tracker outputs and decisions, not intermediate backbone feature tensors.

`applied` says whether the measurement actually updated the filter. On a rejected frame, the gain and `hypothetical_estimate_xywh` are computed for inspection without changing filter state; `displayed_xywh` remains the coasting forecast. For example, frame 511 in the emulator diagnostic run had network score 0.988, appearance score −0.025, and `applied: false` with reason `appearance_mismatch`. Its hypothetical gain was similar to nearby accepted frames, so the gain alone did not establish whether the measurement was trustworthy.

Add `--response-alerts` to test response verification during feedback playback. Each tracker compares the selected foreground-minus-background logit with half the median of its previous 30 accepted measurements. During an alert, the controller checks the proposed box against the motion forecast and requires patch correlation of at least 0.45 or agreement with a verified appearance-search candidate. It suspends routine template refreshes. A rejected proposal starts coasting, and two consecutive verified proposals can confirm a return and refresh the template. With `--gain-log`, inspect `response_alert` and the controller’s `initial_margin`, `alert_threshold` and `template_refreshed` fields.

After a long gap in alerts mode, the second sighting can also confirm a return by matching the previous frame’s pending patch. The same comparison runs when NanoTrack and the recovery scan agree immediately or when a second NanoTrack crop verifies the scan. Both paths require strong network and scan responses, an available camera-aligned motion map, overlap between consecutive boxes, and agreement with the motion forecast. The controller retains the confirmed patch for the next frame, including when the car is partly outside the image. The gain log records this decision in `controller.confirmed_by_previous_view`.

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

### Camera motion in the feedback replay

The yellow ring shows where the previous estimate would land if the car moved with the background. The white dot adds the estimated movement of the car relative to the background. During recovery the orange scan follows this forecast or a candidate awaiting confirmation. Press **N** in the paused viewer to compare successive frames.

Each feedback frame estimates a 2D rotation and translation from background feature tracks. The controller moves the KalmanNet state and its history into the new image coordinates before computing the prediction and innovation. Weak or poorly distributed feature matches skip the camera correction for that step. In the gain log, `camera_transform` maps previous-frame pixel coordinates into the current frame and is null when unavailable. The two overlay points are recorded as `camera_only_center_xy` and `forecast_center_xy`.

### VisDrone car detection and tracker fusion

Run **NanoTrack V3 + KalmanNet: Play car9 in RK3588 emulator with VisDrone fusion** to run the full-frame YOLOv8s detector once per video frame after initialization. The task uses the local FP16 conversion source at `artifacts/visdrone/visdrone.onnx`. The host simulator builds this static 384 × 640 RGB graph in memory. The corresponding board-format model is `artifacts/visdrone/car9/visdrone-rk3588-fp16.rknn`.

The detector applies a 0.20 confidence threshold and per-class NMS at IoU 0.50. For this car seed, the controller selects the car detection with the greatest IoU against each NanoTrack proposal. At IoU ≥ 0.50 it multiplies the two scores. A product below 0.25 rejects the matched measurement. At IoU ≥ 0.85 and product ≥ 0.25 it uses the detector coordinates as the candidate measurement. Appearance, motion and recovery confirmation still decide acceptance. With no associated car the controller follows normal NanoTrack feedback. The product is an agreement score with its own threshold.

The red outline is the final filtered or predicted box. The magenta outline and target score show the original NanoTrack proposal. The HUD shows the product for associated detections. With `--gain-log`, each measured frame includes `detector_fusion` with the original NanoTrack box, detector match, IoU, product and snap decision. The KalmanNet `measurement_xywh` is the proposed measurement after fusion and `applied` records acceptance.

The detector source checkout used commit `ad25d21eba9911614b37728aac091efcebcd118e` of [Aerial-Detection](https://github.com/armaghanrafique/Aerial-Detection/tree/ad25d21eba9911614b37728aac091efcebcd118e). The Git checkout omitted the checkpoint, so the conversion used the author's [pinned VisDrone weights](https://huggingface.co/mshamrai/yolov8s-visdrone/blob/996db9c3fbdf92ecdcf58411449a39232bfbcff6/best.pt). Ultralytics 8.3.199 exported ONNX with static shape 1 × 3 × 384 × 640, opset 12, and simplify disabled.

To build the RKNN and run detector-only playback to a new directory, use the existing ONNX file:

```bash
uv run --frozen python -m nanotrack.visdrone artifacts/visdrone/visdrone.onnx data/car9.avi artifacts/visdrone/car9-replay
```

### SGLATrack alternative

Run **SGLATrack + KalmanNet: Play car1 in RK3588 emulator with response alerts** for a single-seed replay with camera compensation, KalmanNet, and the recovery controller. The task selects `--tracker sgla` and builds the packed INT8 SGLATrack candidate 25 from `artifacts/sglatrack/tuning/c25`. Omitting `--tracker sgla` selects NanoTrack.

SGLATrack uses its raw center-head score at the location chosen by the windowed response. The initial SGLATrack thresholds are 0.45 for tracking, above 0.25 for recovery verification, and above 0.40 for routine template refresh. Response alerts compare the log odds of that center score over time. These thresholds are starting values for evaluation. The appearance, motion, two-sighting confirmation, and detector association checks are shared with NanoTrack.

For a physical ROCK 5B benchmark, copy the SGLATrack candidate 25 RKNN and manifest and the KalmanNet RKNN and fixtures into their project paths on the board. Run the benchmark from the board's project root:

```bash
.venv/bin/python -m nanotrack.kalmannet --tracker sgla --runtime board \
  --benchmark --response-alerts \
  --output artifacts/sglatrack/board-car1
```

The board assigns SGLATrack and KalmanNet to NPU cores 0 and 1. For a detector-on comparison, add `--detector-rknn artifacts/visdrone/car9/visdrone-rk3588-fp16.rknn` with the model present on the board. That option runs VisDrone on core 2. Benchmark mode runs without display or frame pacing. The replay FPS includes video decoding, and the per-frame `step_ms` in `blind.csv` covers the tracking pipeline after decoding.

Add `--profile` to write `profile.jsonl` with per-frame wall-clock timings and call counts. Timings inside an RKNN call are attributed to that model's runtime dispatch, input transfer, inference and output retrieval together. The surrounding stage accounts for the remaining host work. Each row includes video decoding, buffered CSV or enabled gain-log writes, and an unassigned remainder. Enable `--gain-log` separately to include diagnostic overhead. Run without `--show` for an unpaced benchmark.

**Medium recovery.** Add `--recovery-mode medium` or select the corresponding SGLATrack car1 VS Code task. When recovery starts, run a scan immediately, then scan every third frame while lost. A pending candidate triggers a scan on the next frame. The initial scans try the three most recent views. After three unsuccessful scans or while confirming a candidate, the search uses all retained views and the existing rotation and flip variants in long recovery.

During an ongoing loss, one CPU worker can scan the current frame while the first SGLATrack pass runs. The replay uses the worker result on that same frame. The recovery stage in `--profile` records synchronous scan time or time waiting for the worker. Work overlapped with SGLATrack is included once in frame wall time.

### VisDrone only during loss

Add `--detector-on-loss` to a feedback run with `--detector-rknn` on the ROCK 5B or `--detector-onnx` in the emulator. The board preloads VisDrone on NPU core 2 at startup. The controller calls it on the first frame where NanoTrack cannot supply an accepted measurement. In synchronous playback, it pauses NanoTrack inference and the saved-view recovery scan during loss. NanoTrack resumes on the frame after VisDrone confirms two consecutive detections.

In loss-only mode, the bright orange outline shows the VisDrone crop. It starts at the saved-view recovery bounds and expands by two pixels per side per miss after 16 misses, up to 128 extra pixels per side. Once there is a pending detector candidate, the crop follows it at the normal recovery size. Detections are mapped back to full-frame coordinates. The forecast keeps applying car velocity throughout loss. Velocity uses the median of up to five accepted camera-compensated displacements between boxes clear of the image edges. Reacquisition preserves velocity while resetting the box and starts a fresh set of displacements. Three clean displacements are needed before the new median replaces the preserved velocity. Only cars scoring at least 0.40 can become candidates. A detection must pass the forecast distance gate. Saved-view appearance is evaluated by the regular NanoTrack path. In synchronous playback, two consecutive passing detections must overlap by more than 0.35 IoU after camera and car motion compensation. The confirmed detector box resets KalmanNet, refreshes the tracker template, and clears the saved-view history before saving the confirmed patch. The gain log records `loss_detector_ran`, `detector_pending_xywh`, and `detector_confirmed_return`.

Loss-only VisDrone runs automatically write estimates to `predictions-30hz.jsonl` on a separate 30 Hz clock. Each tick uses the latest red box and can extrapolate it by at most one source-frame interval using the current velocity. The output includes the source frame and age, so consumers can distinguish new measurements from estimates between updates. The video viewer and detector keep their own processing rates. Use `--prediction-stream` to enable the same output in other modes.

### Independent 30 FPS playback

Add `--live-30` to `--show --detector-on-loss`. The display refreshes 30 times per second while honoring the source frame rate. A 10 FPS file such as car9 therefore displays each source frame for about three refreshes. The tracking worker uses the newest available frame and skips older inputs when it falls behind. The red box uses the latest estimate and advances it by the estimated velocity while waiting for a newer result.

Press **Space** to pause or resume. While paused, press **N** to advance one source frame. Wait for the Video and Estimate frame numbers to match before stepping again. VisDrone can finish an in-flight request while paused, and the tracker consumes its result on a subsequent frame. Press **Q** or **Esc** to close the viewer.

One VisDrone request can be in flight. A one-slot queue keeps the newest waiting crop, built from the forecast for that frame. Each request stores its source frame, crop origin, and motion state. The controller shifts delayed detections into the current tracking frame using accumulated camera and car motion, then checks confidence and distance. In live mode, the projected detector box centers a fresh NanoTrack search. When the fresh proposal meets the normal tracking score threshold, it supplies the accepted measurement and tracking resumes. The difference from the camera-only detector position gives a new velocity estimate when the result spans multiple frames. Results older than 0.75 seconds of source video or from a completed recovery are discarded. The gain log distinguishes the detector source frame from the tracking frame that consumed it.
