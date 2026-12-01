# NanoTrack + KalmanNet on the ROCK 5B

For the exact car1 replay command, core assignments, recovery thresholds and offline scoring procedure, use the [last-run reproduction plan](reproduce-car1-nanotrack-kalmannet.md).

Run **NanoTrack V3 + KalmanNet: Play car1 on NPU cores 0 and 1** in VS Code. Magenta shows the current NanoTrack box and the topmost red outline shows the final estimate. The displayed target score and three-frame loss warning come from NanoTrack. **Press R in the video window** to request a search if you see drift, even when the model score is high. The next updates require visual confirmation. **Q** or **Esc** closes playback. The standalone GUI has no annotation overlay.

The video shows **Playback FPS** from the last 30 frame intervals (including decoding, tracking, display and pacing), and **Tracking FPS** from the last 30 tracker updates. A second window plots overall board CPU and each NPU core over the last 30 seconds. Enter the board sudo password when prompted to read the NPU driver counters. The PC saves the board samples alongside the playback report in `artifacts/kalmannet/runs/<run>/load.log`.

To save the 4×4 Kalman gain, prediction, measurement difference, and acceptance decision for every frame, run the launcher with `NANOTRACK_GAIN_LOG=1`. The copied run will include `gain.jsonl`. Rejected measurements get a hypothetical gain calculation that does not change the filter state; its `applied` field is `false`.

Run **NanoTrack V3 + KalmanNet: Audit score independence on ROCK 5B** to replay twice without a window. The first pass reads only the video, models, runtime settings and supplied initial ROI. The second generates deliberately unrelated reference rectangles. After each inference and state update, the evaluator computes IoU with the decoy. The audit checks exact equality of all scores, warnings and both trajectories between passes. It also checks that the blind pass has empty review IoUs and the decoy pass has populated review IoUs. Reports and CSVs are copied to the PC under `artifacts/kalmannet/runs/`.

### What uses ground truth?

The demo needs one seed box to identify the object. Its default zero-based `x y width height` is `622 475 69 89`, the known first-frame annotation. No annotation file is opened during either replay. To supply your own seed, run:

```bash
bash deploy/rock5b/nanotrack-kalmannet.sh --audit --seed 622 475 69 89
```

NanoTrack computes the two-class foreground softmax from its classification-head logits, ranks locations using size/aspect penalties and the spatial window, and returns the foreground score at the selected location. KalmanNet updates from accepted NanoTrack measurements. Its filtered center and recent motion steer the next search crop. The tracker keeps state across all three annotation segments. The evaluation-only IoU is a separate quantity.

### Model and placement

The filter implements the three-GRU Kalman gain estimator of KalmanNet Architecture 2 for a four-dimensional box state. Its four coordinates are normalized center X, normalized center Y, log linear size, and log aspect ratio. Linear size is the square root of box area and aspect ratio is width divided by height. Both log coordinates are relative to the reference box at the last filter reset. The prior extrapolates the previous change with damping. Pixel boxes in the overlay and CSV use the usual top-left X, top-left Y, width and height. The GRU gates are expressed as dense and elementwise operations for RKNN. We trained only these new gain-network weights on synthetic noisy motion sequences, with no video or UAV123 annotations in the training pipeline. No upstream box checkpoint was available in the project. [Authors' Architecture 2 implementation](https://github.com/KalmanNet/KalmanNet_TSP/blob/828a2cf529bc84f43b37d543d916fe5858054457/KNet/KalmanNet_nn.py)

NanoTrack's three INT8 graphs use core 0. The FP16 gain graph uses core 1 and returns a 4×4 gain matrix and recurrent memory. The CPU normalizes four input differences and applies the matrix to the measurement residual. Inference is ordered within each frame because the filter consumes that frame's NanoTrack measurement. The pinned native profile attributes all 57 NPU operator rows to core 1, with two CPU entries for graph I/O. [Board layer profile](../artifacts/kalmannet/core1-profile.log)

Rebuild the filter on the PC with `uv run --frozen python -m nanotrack.build_kalmannet`. The build checks the ONNX outputs against PyTorch on 16 input fixtures. The launcher uses the existing NanoTrack board runtime and copies the filter model and fixtures. The board checks the filter checksum and compares all fixture outputs with PyTorch before playback.

### Feedback and recovery

Initially, the display uses a NanoTrack hypothesis with its original template. A second hypothesis uses the same loaded models to build a history of recent views and KalmanNet estimates. When the original score dips below 0.95 and the hypotheses overlap sufficiently, or the recovery hypothesis has reacquired the target during that dip, the controller switches to the adaptive tracker. If the hypotheses disagree through three consecutive weak seed scores, the controller rebuilds the recovery tracker from up to four confident seed views sampled eight frames apart. It estimates velocity from their box centers and requires visual confirmation before accepting a match. Pressing R requests a search immediately. Maintaining both hypotheses costs extra inference time until handoff.

A weak measurement or an appearance mismatch triggers an image search around the forecast, even if NanoTrack's foreground score is high. The controller compares the proposed crop with retained trusted patches using normalized correlation; a score below 0.25 starts recovery. During **Coasting**, the red box advances using velocity estimated from prior accepted KalmanNet boxes. Untrusted boxes do not update the filter or the appearance history. The controller searches up to five retained patches and verifies candidate locations with NanoTrack. After a loss it requires two consistent visual proposals, an appearance score of at least 0.10, and a plausible displacement from the forecast before reinitializing the estimator and refreshing the template. Longer searches also test rotated and scaled patches. When camera translation can be estimated reliably, residual motion helps suppress static lookalikes. The default motion horizon is 60 frames, up from 20. At a detected edge stall, the controller uses at least 80 frames. Once the horizon expires, the forecast stops moving and the appearance search continues. The red box during coasting is a prediction.

### Replay car9 with a longer horizon

Run **NanoTrack V3 + KalmanNet: Play car9 with extended coasting** in VS Code to see both boxes, FPS and the live CPU/NPU graph. The task uses the 60-frame default. To try a 90-frame motion horizon on the same clip and seed, run this from the project root.

```bash
NANOTRACK_CLIP=car9.avi NANOTRACK_COAST_FRAMES=90 \
  bash deploy/rock5b/nanotrack-kalmannet.sh --show --seed 439 438 99 169
```

For unattended replay, replace `--show` with `--benchmark` or `--audit`. Each run records the configured horizon in `report.json` and the recovery state for each frame in `blind.csv`.

With one initial seed on the ROCK 5B, this handoff raised mean green-box IoU on car9 from 0.353 to 0.805. It confirmed the car again at frame 275 and finished at IoU 0.785. Runs at 20 and 60 frames produced the same accuracy on this clip because confirmation came within both horizons. All 626 reference boxes used for scoring were read offline. [Offline comparison](../artifacts/kalmannet/runs/20261129T160937Z-1356261/offline-accuracy.json)

### Feedback results on car1

The original downstream-only filter and the feedback controller each received one identical starting box. All accuracy numbers below use visible annotations evaluated **after** replay. Hardware trials on car1 informed the selection of that controller, so these figures describe this clip. They predate the appearance gate described above; the updated board runtime needs a new hardware replay for comparable figures.

| Segment | Visible updates | Downstream-only mean IoU | Feedback mean IoU |
|---|---:|---:|---:|
| car1_1 | 250 | 0.828 | 0.828 |
| car1_2 | 285 | 0.473 | 0.681 |
| car1_3 | 274 | 0.000 | 0.715 |
| All | 809 | 0.422 | 0.738 |

The green box reached IoU 0.5 or better on 758 updates, versus 418 previously. The short-gap return was confirmed at frame 516 (IoU 0.428, increasing to 0.628 by frame 521). The long-gap return was confirmed at frame 798 (IoU 0.630). At frame 877 IoU was 0.565. The comparison measures the combined effects of feedback, motion and appearance search, and template updates. Identical objects and changes in camera motion can still cause a false match.

The deployed feedback mode passed the complete blind/decoy comparison across all 876 updates, including recovery states. The original seed remains the only annotated input. To repeat the older observer behavior use `NANOTRACK_OBSERVER=1 bash deploy/rock5b/nanotrack-kalmannet.sh --benchmark`. To score two finished runs offline use `uv run --frozen python -m nanotrack.recovery_report OBSERVER_RUN FEEDBACK_RUN`. [Frame-by-frame comparison](../artifacts/kalmannet/runs/20261129T154742Z-1338921/feedback-vs-observer.png) · [Feedback audit](../artifacts/kalmannet/runs/20261129T154742Z-1338921/report.json)

### Original observer results

Both passes completed 877 frames, including the initialization frame. All 876 scored updates were identical between the blind and decoy passes. Maximum absolute error on the 16 board fixtures was 0.00053. On the blind pass, the complete filter update took a median 1.03 ms and a 95th percentile of 2.44 ms. [Audit report](../artifacts/kalmannet/runs/20261129T153629Z-1327384/report.json)

In a separate offline comparison against 809 visible, non-segment-initialization frames, mean IoU was 0.445 for NanoTrack and 0.422 after filtering. Both trajectories had zero mean IoU in the last segment. This single-seed test demonstrates core placement and score independence; the synthetic-trained smoother did not improve car1 accuracy or recover the lost target.
