# SGLATrack live playback tuning on the ROCK 5B

The benchmark runs the VS Code task **SGLATrack: Play car1 on ROCK 5B with live CPU and NPU utilization**. The ROCK 5B tracks the target, draws the boxes and forwards the OpenCV window over X11. The PC displays the board's CPU and three NPU utilization traces. Every trial uses the same 877-frame video, 876 tracking updates, three labeled segment resets and 30 FPS display pacing.

## Measured result on car1

The ROCK 5B completed 32 full GUI playbacks across the original model and 24 conversions. Candidate 23 keeps all six shared blocks, specializes to tail 2, uses INT8 and processes a 12×12 search grid and a 6×6 template grid. This campaign selected candidate 23 and the continuous decoder. The [subsequent hardware study](sglatrack-turbo.md) compares it with two equivalent patch projections and pipelined display.

| Full playback | FPS | Board CPU | NPU 0 / 1 / 2 | Segment mean IoU (1 / 2 / 3) |
|---|---:|---:|---|---|
| Original FP16 | 13.29 | 14.2% | 39.3 / 12.2 / 12.4% | 0.8821 / 0.7808 / 0.6338 |
| Original FP16 repeat | 12.45 | 14.2% | 39.4 / 12.0 / 12.2% | 0.8821 / 0.7808 / 0.6338 |
| Candidate 23 | 24.21 | 26.2% | 25.9 / 8.0 / 8.1% | 0.8778 / 0.7856 / 0.6289 |
| Candidate 23 repeat | 22.98 | 20.7% | 28.8 / 8.5 / 8.6% | 0.8778 / 0.7856 / 0.6289 |

Candidate 23 averaged 23.60 full-playback FPS. Its worst relative IoU loss was 0.77%, on segment 3. The fastest run overall delivered 26.82 FPS and lost 21.65% relative mean IoU on segment 2. No run reached 30 FPS with this GUI benchmark. Results characterize this clip and X11 setup. [All 32 measurements](../artifacts/sglatrack/tuning/20261129T135905Z/comparison.csv) · [Throughput and accuracy](../artifacts/sglatrack/tuning/20261129T135905Z/throughput-accuracy.png)

The board runtime's per-layer profile for candidate 23 reports 103 NPU operators and five CPU entries (two input and three output operators). Video decoding, crops, box decoding and GUI rendering execute outside the model on the host. [Hardware layer table](../artifacts/sglatrack/tuning/20261129T135905Z/selected-layer-placement.log) · [Board software and governors](../artifacts/sglatrack/tuning/20261129T135905Z/board-environment.txt)

## What the benchmark measures

- **Full-playback FPS** divides 876 updates by board elapsed time from the start of the replay to the end of its last segment. It includes decoding, resets, cropping, inference, box decoding, display, and pacing. Model loading and graph conversion happen before the timer.
- **Replay FPS** combines the project's existing segment throughput measurements. It excludes segment initialization. **Tracking FPS** times the tracker call alone. The on-screen tracking FPS label can therefore be higher than full-playback throughput.
- **Accuracy** uses visible-frame mean intersection-over-union (IoU) per segment. A candidate must retain at least 95% of the initial FP16 three-core hardware baseline on *each* segment. The three scored-frame counts are 250, 285 and 274.
- **Utilization** uses the board's aggregate CPU tick deltas from `/proc/stat` and its three driver busy percentages from `/sys/kernel/debug/rknpu/load`. Samples use board uptime and are matched to each timed replay. Reported averages include all activity on the board.

## What changed in the network

The starting model uses six shared blocks, host route selection, and one of six tails. The ONNX router selected tail 2 on all 48 car2–car4 calibration pairs. The experimental exports specialize the checkpoint to that tail and fuse it with the shared blocks and prediction head. This removes one inference call per update and the token round trip through the host. A fixed tail changes SGLATrack's adaptive behavior on inputs that would select another route.

Each grid comparison operates on the original pretrained patch embeddings and matching position embeddings. Smaller central template/search grids reduce the number of tokens processed by attention while keeping the same pixel scale. Additional trials bypass selected shared blocks. The FP16 and INT8 builds use RKNN-Toolkit2, optimization level 3 and the original weights. INT8 uses the 48 calibration pairs. The exporter checks each ONNX candidate against its PyTorch wrapper before compiling.

The first cropped exports padded the output maps back to 16×16. A same-input comparison found a board score of 2.0625 in FP16 padding cells that were zero in ONNX. Compact controls c22 and c23 preserve the exact grid sizes of the fastest padded FP16 and INT8 exports. The compact exports return the actual grid and account for its center offset during box decoding. This eliminates three compiler-assigned CPU Pad operations. Raw tensor validation and closed-loop evaluation catch different errors.

## Why CPU usage rose when NPU usage fell

At the first segment boundary (frame 251), the original FP16 playback reopened the video and sought back to the initialization frame. Its decoder took 635.5 ms to deliver that frame. Board CPU peaked at 89% and NPU core 0 subsequently dropped from 42% to 15%. In a separate run with inference disabled, the same seek took 589.2 ms and consumed an average of 6.4 CPU cores. The decoder kept the NPU waiting for the next input.

Reading the same frames sequentially with a two-frame prefetch reduced the frame-251 handoff to 0.023 ms. Peak CPU within 1.2 seconds of that reset fell to 19%. All three segment IoUs matched the original FP16 run. The graph timestamps are board samples, so their resolution limits frame-level alignment. [Utilization traces](../artifacts/sglatrack/tuning/20261129T135905Z/reset-utilization.png) · [Isolated seek measurements](../artifacts/sglatrack/tuning/20261129T135905Z/seek-probe.json)

## How to reproduce

On the PC, start from the pretrained checkpoint, upstream source, calibration files and original hardware release described in the [setup guide](sglatrack-emulator.md). Build the candidates from the project root:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
study=artifacts/sglatrack/tuning
mkdir -p "$study"
for i in $(seq 1 24); do
  uv run --frozen --extra sgla-export python -m sglatrack.tuning.build "$i" "$study" \
    > "$study/build-$i.log" 2>&1 || break
done
```

Create `artifacts/sglatrack/tuning/request` and run the named VS Code task for the model sweep. Enter the board sudo password in the task terminal for sampling. The task runs unattended after authorization, saves each candidate's trajectories and segment metrics, and repeats the baseline and fastest passing candidate. To compare continuous decoding, create `artifacts/sglatrack/tuning/followup-request` and run the task again. The follow-up reuses the baseline and candidates on the board and confirms the fastest passing continuous-decode candidate.

The output directory under `artifacts/sglatrack/tuning/` uses the run's UTC timestamp. It contains `comparison.csv`, per-trial `load.csv`, frame-level CSVs, and `trials.json`. The selection file points the car1 playback task at a configuration validated twice. To run the original dynamically routed model explicitly, use `SGLATRACK_ORIGINAL=1 bash deploy/rock5b/sglatrack.sh`.
