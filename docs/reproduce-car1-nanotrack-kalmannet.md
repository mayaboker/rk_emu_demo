# Reproduce the car1 NanoTrack V3 + KalmanNet run on the ROCK 5B

This document records the November 29 reference run. The current recovery controller includes an appearance gate added afterward, so a new run will not reproduce every saved box or score in this historical trace.

The reference is run `20261129T161838Z-1363252`. It played all 877 frames of `car1.mp4` at **22.87 FPS** with the video and live CPU/NPU graph open. Its green box achieved **0.737675 mean IoU** over 809 visible updates. Use the saved models and a single first-frame box to reproduce the trajectory. GUI throughput can vary between runs. [Reference report](../artifacts/kalmannet/runs/20261129T161838Z-1363252/report.json) · [Per-frame results](../artifacts/kalmannet/runs/20261129T161838Z-1363252/blind.csv)

## Abstract

The tracker combines two different kinds of information. NanoTrack looks at image pixels to find the car in the current frame. KalmanNet uses the recent sequence of bounding boxes to estimate how the car's position and size should evolve. NanoTrack supplies a measured box. KalmanNet supplies a learned correction to that measurement. The corrected box tells NanoTrack where to look in the next frame. This creates a feedback loop that can keep the search near a moving car when individual detections are noisy.

When the car is hidden, the controller keeps moving the search area using the last accepted box and its estimated velocity. It asks NanoTrack to inspect that area and accepts a return only after visual confirmation. The controller implements this loss and return logic on the CPU. The KalmanNet graph computes a gain when an observation is accepted. [Tracking loop](../nanotrack/kalmannet.py) · [Recovery controller](../nanotrack/recovery.py)

## Block diagram

```mermaid
flowchart LR
    V[Video frame] --> C[CPU crop using current box]
    C --> N[NPU core 0<br/>NanoTrack template, search, head]
    T[Stored target template] --> N
    N --> M[CPU decode<br/>proposal box and score]
    M --> G{CPU accepts<br/>measurement?}
    G -->|yes| K[NPU core 1<br/>KalmanNet learned gain]
    K --> U[CPU correct<br/>box estimate]
    G -->|no| P[CPU motion forecast<br/>and appearance search]
    U --> B[Next search box]
    P --> B
    B -->|next frame| C
```

The diagram follows the adaptive tracker. The first frame provides a user chosen target box and its image template. During normal tracking, NanoTrack returns a proposed box and a foreground score. A reliable proposal goes to KalmanNet as a measurement. The CPU applies KalmanNet's gain, producing the green filtered box. That box controls NanoTrack's next crop center and size. A rejected proposal leads to a motion forecast and visual search instead. The magenta GUI box shows NanoTrack's current proposal. [NanoTrack decoder](../nanotrack/tracker.py) · [Box feedback](../nanotrack/recovery.py)

## How the networks relate in one frame

1. **Position the search.** The CPU starts with the previous green box or a motion forecast. It places a 255×255 search crop around that position. NanoTrack's stored template represents a 127×127 crop of the target.
2. **Measure from pixels.** NanoTrack runs its search and head graphs on NPU core 0. The CPU selects one of the 225 grid locations using its foreground score, size and aspect penalty, and spatial window. It decodes the selected location into the magenta box.
3. **Decide whether to trust the measurement.** The CPU checks score, edge behavior, appearance match and recent recovery state. A high foreground score alone may still identify a distractor.
4. **Correct an accepted box.** The CPU forms a motion prior and the difference between that prior and NanoTrack's box. KalmanNet runs on NPU core 1 and outputs a learned 4×4 gain matrix. The CPU multiplies the gain by the difference and adds the correction to the prior.
5. **Steer the next frame.** The CPU writes the corrected box center and size to NanoTrack's tracker state. When a box is rejected, it uses its velocity forecast for the search instead. The template is refreshed from image pixels after a confirmed return or during reliable tracking at the configured interval.

Core 1 depends on core 0's accepted measurement for that frame, so these calls occur in order. The two NPU cores give each graph its own placement, while the CPU joins the outputs and maintains tracking state. The fixed model weights do not change during playback. The box passed back to NanoTrack changes where its next search crop is taken. [Core assignment and estimator](../nanotrack/kalmannet.py) · [Acceptance and crop placement](../nanotrack/recovery.py)

## Network sources

The NanoTrack ONNX graphs came from the [NanoTrack V3 model directory in HonglinChu/SiamTrackers](https://github.com/HonglinChu/SiamTrackers/tree/248663fde6bf7c40190cf10ee396d5662919ecd3/NanoTrack/models/nanotrackv3). Their file hashes and source revision are recorded locally. The KalmanNet gain network follows [KalmanNet Architecture 2 in the authors' repository](https://github.com/KalmanNet/KalmanNet_TSP/blob/828a2cf529bc84f43b37d543d916fe5858054457/KNet/KalmanNet_nn.py). This project's gain weights were trained locally on synthetic box trajectories, exported to ONNX, and converted to RKNN. [NanoTrack source manifest](../models/SOURCE.md) · [Local KalmanNet builder](../nanotrack/build_kalmannet.py)

## 1. Prepare the same inputs

Run the commands below in Bash on the PC. The existing setup uses SSH key access to `radxa@10.0.0.58`, X11 forwarding to the PC desktop, and the board project at `~/projects/nanotracker`. For a fresh ROCK 5B, first follow the project-copy and board virtual-environment instructions. The board uses Python 3.11, RKNN-Toolkit-Lite2 2.3.2 and the bundled ARM64 runtime. [Board deployment](../README.md#rock-5b-hardware-deployment)

```bash
cd /home/user/projects/rk_emu_demo
uv sync --frozen
ssh -o BatchMode=yes -X radxa@10.0.0.58 \
  'cd ~/projects/nanotracker && test -n "$DISPLAY" && .venv/bin/python --version && sha256sum data/car1.mp4'
```

The reference video's SHA-256 is `44ebb0ae423bec5191b2ed40930e35714a10af20d27aa4b6a487c0208e37cea8`. The board needs the three INT8 NanoTrack graphs in `artifacts/models/int8/`, their hashes in `artifacts/acceptance.json`, and the parameters in `artifacts/frozen.json`. The launcher copies the tracking code, FP16 KalmanNet gain graph, manifest and test fixtures from the PC. At startup the board checks the models and tests the gain outputs against 16 saved fixtures. The reference run's maximum absolute fixture error was 0.000525. [Gain manifest](../artifacts/kalmannet/model.json) · [NanoTrack parameters](../artifacts/frozen.json)

## 2. Replay and capture a run

In VS Code, select **Tasks → Run Task → NanoTrack V3 + KalmanNet: Play car1 on NPU cores 0 and 1** with the default environment. For an explicit reproduction, run the following from the PC project root. The seed is zero-based `x y width height` in pixels. It identifies the car on frame 1 and stays the only supplied target box throughout the movie.

```bash
export NANOTRACK_CLIP=car1.mp4 NANOTRACK_COAST_FRAMES=60 NANOTRACK_OBSERVER=0
set -o pipefail
replay_log=$(mktemp)
bash deploy/rock5b/nanotrack-kalmannet.sh --show --seed 622 475 69 89 | tee "$replay_log"
replay_dir=$(sed -n 's/^Local results: //p' "$replay_log")
cat "$replay_dir/report.json"
```

Enter the board sudo password when prompted for the NPU counters. Let the movie finish without pressing **R** (manual search), **Q** or **Esc**. Magenta shows the current NanoTrack proposal. Green shows the filtered box or its forecast during a loss. The launcher copies `blind.csv` and `report.json` to the PC and records the graph samples in `load.log`. The report's `replay_fps` divides the 876 updates by wall-clock time for the whole replay, including initialization, decoding and display. The on-screen FPS values use rolling windows. [Reference load samples](../artifacts/kalmannet/runs/20261129T161838Z-1363252/load.log)

## 3. How a box gets back to NanoTrack

**Core 0 answers “where does the car appear to be in this crop?” Core 1 answers “given this measurement and recent motion, how much should the box change?”** The CPU connects those answers. It decides whether to accept the visual measurement, computes the green box, and writes its center and size into NanoTrack's runtime state. Those two values determine which pixels NanoTrack sees on the next search. Both networks use fixed weights throughout playback.

![Flow diagram of the adaptive tracker. NanoTrack proposes a box. An accepted measurement goes through KalmanNet, while a rejected measurement keeps the CPU motion forecast. Both paths feed the next search crop.](figures/car1-flow.svg)

**What changes at handoff.** At startup, two tracker instances share the loaded graphs and keep separate histories. The seed tracker retains the first image template, follows its own NanoTrack proposals, and sends each proposal through its own filter for display. Meanwhile, the adaptive tracker builds its appearance history and uses box feedback. On this run, the GUI showed the seed trajectory through frame 320 and switched to the adaptive trajectory at frame 321. The diagram follows the adaptive tracker.

A seed score below 0.95 allows handoff when the two filtered boxes overlap by IoU above 0.35 or the adaptive tracker has just reacquired. If the seed tracker stays weak for three updates before that handoff, the controller rebuilds the adaptive search from up to four confident seed views and estimates velocity from their centers. [Replay and handoff](../nanotrack/kalmannet.py) · [Recovery controller](../nanotrack/recovery.py)

## 4. NanoTrack's network score

The stored template is an embedding of a 127×127 crop of the car. On each search, NanoTrack encodes a 255×255 crop and compares its features with the template. The head produces two classification logits and four box offsets at each of **225 locations** in a 15×15 grid. The logits express how strongly the crop features support foreground or background at that location.

| CPU decoding step | Calculation | What it determines |
|---|---|---|
| Score every location | `p = exp(fg) / (exp(fg) + exp(bg))` | The two-class softmax gives each location a foreground score between 0 and 1. |
| Rank the locations | `rank = 0.545 × penalty × p + 0.455 × window` | The penalty favors plausible changes in box size and aspect ratio. The Hann window favors locations near the search center. |
| Decode the winner | `i = argmax(rank)` | The four offsets at location `i` give the visual box proposal. The GUI and CSV report **`score = p[i]`** from the selected proposal. |

For example, if a candidate's foreground logit exceeds its background logit by 3, its foreground score is about **0.953**. Another location can still win the ranking if its geometry and position fit better. If recovery asks NanoTrack to verify a different crop and accepts that candidate, the logged score comes from that verification. [Decoder](../nanotrack/tracker.py) · [Frozen parameters](../artifacts/frozen.json)

**Reading the overlay.** The score describes the magenta visual proposal. One or two consecutive scores below 0.95 produce **Score dip**, and three produce **Possible loss**. Separately, `tracking_state` tells you what the controller did with the measurement. At frame 758 the magenta box scored **0.9874**, yet the controller reported **Coasting** because the box had stalled at the image edge. At frame 516 the score was also **0.9874**, and the recovered green box had **0.4276 IoU** against the annotation. Only the offline IoU measures geometric accuracy against the labeled car. [Confidence monitor](../nanotrack/data.py) · [Recorded scores and states](../artifacts/kalmannet/runs/20261129T161838Z-1363252/blind.csv)

## 5. KalmanNet and the box update

**What core 1 learns.** This project's FP16 KalmanNet was trained on synthetic noisy box trajectories. Its three recurrent units retain information across measurement updates. The 64 inputs consist of four normalized four-component differences and 48 memory values. Those differences describe the change in the measurement, the error between measurement and prediction, the change in the filtered estimate, and the previous correction. The image pixels and NanoTrack confidence go to the tracking and acceptance logic. The gain network uses the box history. [Gain network and training](../nanotrack/build_kalmannet.py)

**What happens to an accepted box.** The filter represents the box as `[x, y, width, height]`, relative to its initialization box and scaled by that box's dimensions. Core 1 returns a 4×4 gain matrix and updated memory. The CPU applies the matrix as follows, then converts the corrected estimate back to pixels.

```text
prior      = last_estimate + 0.7 × (last_estimate − previous_estimate)
residual   = measured_box − prior
correction = gain_matrix × residual
green_box  = prior + correction
```

The gain controls how a difference in any measured coordinate changes the four estimated coordinates. For example, at frame 517 NanoTrack proposed a left edge at **459.3 px**. The filtered left edge was **462.0 px**. The CPU uses the full filtered box to update motion and steer the next search. [Filter update](../nanotrack/kalmannet.py)

**When the adaptive tracker uses a new box**

| Situation | Measurement decision | Box and template used next |
|---|---|---|
| Tracking normally | Accept a score ≥ 0.95, or a score > 0.35 when an appearance match overlaps the visual box by IoU > 0.45. An edge stall triggers recovery. | Apply the gain update. Refresh the image template on accepted frames divisible by eight when the score is > 0.90. |
| Coasting or awaiting confirmation | Hold the last accepted filter state. The CPU advances the search box using velocity from recent filtered centers and keeps its size. | Aim NanoTrack at the forecast and keep the template. After 60 missed frames, hold position and continue searching. Edge recovery allows at least 80 frames. |
| Reacquired | Require two consecutive visually supported proposals. Each must score > 0.35 and overlap its appearance match by IoU > 0.45. The two proposals must overlap each other by IoU > 0.35. | Reset the filter at the confirmed measurement and apply the update. The reset makes the first residual zero, so green lands on magenta. Refresh the template from the confirmed crop and resume tracking. |

At the end of each adaptive step, `aim()` writes `size = [w, h]` and `center = [x + w/2, y + h/2]`. At the start of the next frame, the CPU projects that box forward within the horizon and aims the crop again. During a gap, it can also try a crop suggested by matching saved patches against the current image. This explains how recovery can bring a car back into NanoTrack's field of view. The overlap checks in the table use proposals derived from the video. [Crop placement and recovery gates](../nanotrack/recovery.py)

### Sequence through an actual loss and return

![Sequence diagram of car1 frames 515 through 517 showing the CPU retaining the forecast, confirming a second visual proposal, updating KalmanNet, refreshing the template and resuming ordinary tracking.](figures/car1-sequence.svg)

The arrows show logical calls. A visual verification can call core 0 again within the same frame. Core 1 receives the accepted measurement features only after the adaptive controller has decided to use that box.

| Frame and state | Target score | Magenta proposal → green output, in rounded pixels `(x, y, w, h)` |
|---|---:|---|
| 515 · Confirming | 0.9700 | `(470, 102, 41, 19) → (515, 95, 35, 22)`. The first match is pending. Green continues along the motion forecast. |
| 516 · Reacquired | 0.9874 | `(463, 101, 39, 20) → (463, 101, 39, 20)`. The second match confirms the return. |
| 517 · Tracking | 1.0000 rounded | `(459, 99, 38, 22) → (462, 100, 39, 20)`. The filter resumes correcting new measurements. |

The first gap lasted five updates. The second lasted 40 updates near the bottom edge and ended at frame 798. Both the 20- and 60-frame settings recovered at the same frames because the first gap fit both horizons and the edge rule covered the second. [Frame-by-frame trace](../artifacts/kalmannet/runs/20261129T161838Z-1363252/blind.csv) · [Horizon comparison](../artifacts/kalmannet/runs/20261129T161649Z-1361640/car1-horizon-comparison.json)

### Worked correction from frame 455

At frame 455 the car moved quickly up and left in the image. NanoTrack's selected proposal had a **0.99995 foreground score**, so the controller accepted it. The proposal's left edge was at **812.5 px**. KalmanNet received that measured box and recent box history, returned a gain matrix, and the CPU applied the gain to the difference between the measurement and its motion prior. The filtered left edge became **836.1 px**. The labeled car's left edge was **838.0 px**. [Recorded proposal and correction](../artifacts/kalmannet/runs/20261129T161838Z-1363252/blind.csv) · [KalmanNet update](../nanotrack/kalmannet.py)

```mermaid
flowchart LR
    A[Frame 455 image] --> N[Core 0 NanoTrack<br/>box x = 812.5<br/>score = 0.99995]
    N --> G[CPU accepts box and forms<br/>measurement minus motion prior]
    G --> K[Core 1 KalmanNet<br/>learned 4 by 4 gain]
    K --> F[CPU corrected box<br/>x = 836.1]
    F --> S[Frame 456 search crop<br/>positioned from corrected box]
```

| Frame 455 box | Rounded `(x, y, width, height)` | IoU with the labeled car |
|---|---|---:|
| NanoTrack proposal, magenta | `(812.5, 124.2, 47.6, 27.2)` | 0.191 |
| KalmanNet corrected box, green | `(836.1, 135.0, 47.9, 28.0)` | 0.764 |
| Offline reference box | `(838.0, 134.0, 46.0, 24.0)` | 1.000 |

The correction raised overlap by **0.572 IoU** on this frame. It changed the tracker's box state and next search location. It did not alter NanoTrack's weights. The reference box was used only to calculate these IoUs after the run. The 0.99995 score measured how strongly NanoTrack favored foreground at its selected location, while the IoU measured how closely each box matched the labeled car. [Offline IoU calculation](../nanotrack/recovery_report.py)

### What happens when the score falls

Frame 511 shows the low-score path. NanoTrack proposed `(517.3, 94.3, 34.9, 22.8)` with score **0.9472**. The controller rejected that proposal and kept the forecast `(515.3, 96.1, 34.9, 22.2)` as the green box. It wrote the forecast's center and size into NanoTrack's tracker state. On frame 512, NanoTrack searched around the next forecast and returned another proposal. The controller continued forecasting until a return was confirmed on frame 516. [Recorded frames 510–516](../artifacts/kalmannet/runs/20261129T161838Z-1363252/blind.csv) · [Forecast and tracker state](../nanotrack/recovery.py)

The forecast uses velocity estimated from the preceding accepted **KalmanNet-filtered boxes**. During coasting, the CPU advances that velocity. The core 1 gain graph waits for an accepted measurement, so it does not make a new gain update on frame 511. This keeps an unreliable proposal from changing the filter's recurrent state. The green forecast still changes NanoTrack's next search crop. The input box state changes, while the model weights and output head remain fixed. On reacquisition, the controller resets the filter at the confirmed box, runs the gain update, and refreshes NanoTrack's image template. [Filter update](../nanotrack/kalmannet.py) · [Acceptance rule](../nanotrack/recovery.py)

## 6. Verify the offline tracking accuracy

After playback, the evaluator reads the green `filtered_x/y/w/h` box and the UAV123 reference box for the same frame. It computes `IoU = intersection area / union area`. It skips the first annotation row of each segment and rows with nonfinite coordinates or nonpositive size. The tracker itself runs continuously across the boundaries. Mean IoU is the sum of the 809 included frame IoUs divided by 809. The count at IoU ≥ 0.5 was **758/809 (93.7%)**. Accuracy labels are read only on the PC during this evaluation. [Offline evaluator](../nanotrack/recovery_report.py)

Run this in the same shell as step 2. Each pair in the output lists the saved reference first and your replay second. You can also set `replay_dir="$reference_dir"` to verify the archived result without playing the movie.

```bash
reference_dir=artifacts/kalmannet/runs/20261129T161838Z-1363252
uv run --frozen python -m nanotrack.recovery_report "$reference_dir" "$replay_dir"
```

| Segment | Evaluated updates | Reference mean IoU |
|---|---:|---:|
| car1_1 | 250 | 0.827743 |
| car1_2 | 285 | 0.680677 |
| car1_3 | 274 | 0.714781 |
| All visible updates | 809 | 0.737675 |

**Audit score independence.** With the environment from step 2, run the following on the PC. The board runs a blind pass, then replays the same pixels with random reference boxes supplied to the evaluator after each update. The audit requires identical scores, warnings, tracking states and both box trajectories. A passing report contains `"identical_scored_updates": 876`. The blind CSV's `review_iou` column stays empty. The decoy pass fills that column using the raw proposal and random box.

```bash
bash deploy/rock5b/nanotrack-kalmannet.sh --audit --seed 622 475 69 89
```

The verification run passed all 876 updates. Its blind trajectory also matched the saved GUI run on every frame for both boxes, score, warning and recovery state. [Verification report](../artifacts/kalmannet/runs/20261129T162231Z-1365914/report.json)
