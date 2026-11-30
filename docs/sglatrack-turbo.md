# SGLATrack patch projection and pipelined playback

## Measured outcome

The selected VS Code playback task now runs **candidate 25 with pipelined display**. Its three full car1 playbacks measured **29.82, 29.06 and 29.69 FPS**. The mean was **29.52 FPS**, compared with **22.69 FPS** for candidate 23 with the serial viewer in the same session. The experiment met the approximate 30 FPS target with the original frame count, overlays and pacing.

| Model and viewer | Runs | Mean full-playback FPS | Mean tracking FPS |
|---|---:|---:|---:|
| Candidate 23, serial | 2 | 22.69 | 28.16 |
| Candidate 25, serial | 1 | 24.60 | 32.18 |
| Candidate 26, serial | 1 | 24.52 | 31.74 |
| Candidate 23, pipelined | 2 | 29.51 | 31.17 |
| Candidate 25, pipelined | 3 | 29.52 | 33.09 |
| Candidate 26, pipelined | 1 | 29.69 | 33.28 |

Overlapping display accounted for most of the visible gain. At 30 FPS pacing the two repeated pipelined configurations were effectively tied on playback throughput. The patch rewrite provided extra inference headroom. Across 120 timed warm RKNNLite calls per graph, median / 95th percentile were **42.07 / 49.42 ms** for candidate 23, **32.66 / 37.45 ms** for candidate 25, and **32.08 / 38.26 ms** for candidate 26. These isolated timings use prepacked arrays from the same car1 frame, three resident contexts, rotated measurement order and five warm-up calls per burst. Compare those numbers within that test. Playback timings use a single context and include changing frame content.

Candidate 25 scored mean IoUs **0.8804 / 0.7889 / 0.6298**, slightly above candidate 23 on each segment. Mean board CPU ranged from **24.9% to 25.2%** across its three pipelined runs; the three NPU cores averaged about **25.6% / 4.5% / 4.5%**. RKNN's native profile shows 97 NPU operators and five CPU I/O entries, down from 103 NPU operators with the same five CPU entries. Lower utilization here accompanied less work per frame. Calibration and timing establish performance on this clip with the fixed tail; deployment on other footage warrants a separate accuracy test.

[Ten-run comparison](../artifacts/sglatrack/tuning/turbo-20261129T143617Z/comparison.csv) · [Individual RKNN call timings](../artifacts/sglatrack/tuning/turbo-20261129T143617Z/latency.json) · [Hardware layer profile](../artifacts/sglatrack/tuning/turbo-20261129T143617Z/profile-c25.log)

## Experiment

The control was the selected candidate 23 on the ROCK 5B. All ten runs used the same car1 video, 876 tracking updates, three segment initializations, 1280×720 source frames, X11 viewer, 30 FPS display target and live CPU/NPU graph. The accuracy gate required each segment to retain at least 95% of its mean IoU against **both** candidate 23 and the original FP16 model.

1. Compare the original 16×16 stride-16 patch projection against two equivalent projections with the serial viewer.
2. Play all three graphs with rendering overlapped. Repeat candidate 23 in both modes.
3. Among passing configurations within 0.5 playback FPS of the fastest pipelined run, repeat the one with the highest tracking FPS twice. Measure warm RKNNLite call latency separately for all three graphs.

## Network change

A 16×16 patch convolution projects 768 RGB values to 192 features. In the control, RKNN compiled the search projection into a convolution with a 45×45 intermediate followed by a reduction to 12×12. Candidate 25 packs each local 4×4 group of pixels into 48 channels on the CPU; its NPU projection uses a 4×4 kernel and writes the 12×12 output directly. Candidate 26 packs each entire patch into 768 channels and uses a 1×1 kernel. Both use the matching permutation of the original weights. Template packing happens once per segment. Search packing happens once per update.

Both graphs retain candidate 23's token grids, all six shared blocks, tail 2 and the box head. Export checks compare the floating-point outputs with the original projection on a calibration input, then compare ONNX Runtime with PyTorch. RKNN INT8 calibration uses all 48 transformed calibration pairs. Quantization can change a prediction even when the floating-point projections are equivalent.

## Playback change

The previous viewer performed tracking, overlay drawing, X11 rendering and pacing in sequence. The new viewer keeps OpenCV display on the main thread while a worker tracks the next frame. A queue holding one waiting frame limits buffering and preserves order. Decoding still uses the previous two-frame prefetch. The tracker uses the previous predicted box at every update. Full-playback time includes presentation of the last frame.

## Repeating the tests

From the PC project root, compile the two additional candidates with the original calibration files available.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
base=artifacts/sglatrack/tuning
for i in 25 26; do
  uv run --frozen --extra sgla-export python -m sglatrack.tuning.build "$i" "$base" || break
done
```

Use the board study deployment from the [car1 tuning guide](sglatrack-car1-tuning.md). It needs candidate 23 and the two additional model binaries with their matching model.json files in candidates/c25 and candidates/c26. The deployment also needs the updated board, display and patches modules in sglatrack/tuning. For an existing installation, the following commands update the selected study and launch the same playback task command in benchmark mode.

```bash
base=artifacts/sglatrack/tuning
read -r run candidate decoder < "$base/selected-playback"
host=radxa@10.0.0.58
remote=projects/nanotracker/$base/$run
scp sglatrack/tuning/{board,display,patches,latency}.py "$host:$remote/sglatrack/tuning/"
tar -C "$base" -cf - c{25,26}/{tracker.rknn,model.json} | ssh "$host" "tar -xf - -C $remote/candidates"
id=turbo-$(date -u +%Y%m%dT%H%M%SZ)
SGLATRACK_TURBO_STUDY="$id" bash deploy/rock5b/sglatrack.sh
scp -r "$host:$remote/$id" "$base/"
uv run --frozen python -m sglatrack.tuning.turbo_report "$base/$id" "$base/$run" "$base/$id.samples"
ssh "$host" "cd $remote && ~/projects/nanotracker/.venv/bin/python -m sglatrack.tuning.latency $id/latency.json"
```

## Three-box Kalman demo

Run the VS Code task **SGLATrack: Play car1 with raw, Kalman and ground-truth boxes on ROCK 5B**, or run `bash deploy/rock5b/sglatrack-kalman.sh` from the PC. It uses the selected RKNN model, X11 playback, and the live board utilization graph. The orange outline is the visible annotation, magenta is the current network measurement, and green is the filtered tracking box. The overlay reports each prediction's IoU against the visible annotation. At initialization only the seed and filtered boxes are available.

The filter tracks center, width, height and their velocities. It rejects a measurement when normalized center displacement exceeds 0.8 box units while tracking (1.25 during recovery), either dimension changes by a factor greater than 1.65, or squared Mahalanobis distance exceeds 18.5. During a short loss the green box keeps its last estimated center velocity and holds its size. It guides the next network search. The GUI shows **Coasting** for up to 15 source frames, then **Lost - holding** until a local match returns. Set the horizon in source frames at launch, e.g. `SGLATRACK_COAST_FRAMES=25 bash deploy/rock5b/sglatrack-kalman.sh`. A longer horizon extrapolates farther if the target turns or stops.

The demo also gates updates on tracker response (0.14 while tracking, 0.22 for recovery) and color similarity to the segment's initial target or its recent accepted appearance. Color uses the central 70% of the proposal and a maximum Bhattacharyya histogram distance of 0.80. These response thresholds use the windowed network score and are heuristic. After any missed update it takes two consecutive, mutually consistent proposals to move from **Confirming 1/2** to **Reacquired**. Neither the visibility labels nor the ground-truth boxes drive recovery. The segment initialization supplies the starting target. A long occlusion, a sharp turn, or a similar-looking distractor can still break identity continuity. After three misses, the demo also searches an expanding neighborhood around the estimate using a history of up to four trusted grayscale patches sampled eight frames apart. A distinct template match can seed a new network search crop. Relocation beyond the motion gate requires the network to agree with the patch location (IoU ≥ 0.5) and the two-frame confirmation to pass. The search radius is capped at 384 pixels per axis.
