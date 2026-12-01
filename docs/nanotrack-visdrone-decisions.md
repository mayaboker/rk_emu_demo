# How NanoTrack and VisDrone recover the car

In the **loss-only** mode, NanoTrack proposes measurements while the car is tracked. KalmanNet filters each accepted box. On the first rejected frame, VisDrone starts looking for cars inside the orange crop. During the loss, the red forecast keeps moving with camera motion and the last estimated car velocity. After VisDrone confirms two consecutive detections, NanoTrack takes over on the next frame. [Run instructions](run-emulator.md#visdrone-only-during-loss)

## What each color means

| Color | Box | Role |
|---|---|---|
| **Cyan** | NanoTrack search crop | The area NanoTrack examines while tracking. |
| **Magenta** | NanoTrack proposal | The box NanoTrack proposes as a measurement. |
| **Orange** | VisDrone crop | The area VisDrone examines during loss. It starts around the forecast and expands after 16 misses by 2 pixels per side per miss, up to 128 extra pixels per side. A pending detection moves the crop to that candidate's predicted position for confirmation. |
| **Yellow** | VisDrone car detection | A car box returned by the detector. A yellow box can appear even when its score is too low to become pending. |
| **Red** | Displayed estimate | The filtered box after an accepted measurement, or the forecast while the tracker waits for confirmation. |

Orange and red are from the recorded replay. Cyan is reconstructed from the forecast and the NanoTrack crop formula. Yellow boxes were reproduced by running VisDrone on the logged crops. In the annotated snapshots, red can cover part of yellow when the detection becomes the final estimate.

## How the orange crop gets its position and size

The orange box is an axis-aligned rectangle in the current video frame. Its position comes from an **anchor box**. Its width and height determine how much of the image VisDrone can search.

1. **Choose the anchor.** During loss, use the red forecast if there is no pending detection. The forecast moves the previous estimate with the estimated camera transform and adds the last estimated car movement. If a detection is pending, carry that candidate forward with the same camera and car motion and use its box as the anchor.
2. **Compute a search radius on each axis.** The center is the anchor's top-left plus half its width and height. For X use the anchor width, and for Y use its height. The base radius grows with missed frames, with the limits in the formula below. During edge recovery at 16 misses or more, the base radius is capped at **192 pixels per axis**.
3. **Expand while looking for a first sighting.** With no pending detection, add **2 pixels to each side per miss beyond 16**, capped at **128 pixels per side**. With a pending detection, use the base bounds for the confirmation frame.
4. **Clip to the video.** If part of the crop would extend beyond the image, use only its visible portion. This can move the visible rectangle's midpoint away from the anchor center. The pixel area is the clipped width multiplied by the clipped height.

```text
center = anchor_top_left + anchor_size / 2
radius = max(anchor_size * min(2 + 0.7 * misses, 12), 48)
radius = min(radius, max(3 * anchor_size, 4 * misses, 48))
```

The formula applies separately to X and Y. VisDrone resizes and pads the clipped crop to its fixed **640 × 384** input. Its detections then get mapped back to the original video coordinates. [Recovery bounds](../nanotrack/recovery.py#L112) · [VisDrone input preparation](../nanotrack/visdrone.py#L17)

| Frame | Anchor | Orange crop in video pixels |
|---|---|---|
| **794 · Finding a candidate** | Red forecast centered at about **(794, 710)**. At **62 misses**, the detector adds **92 pixels per side** beyond the base bounds. | Top-left **(509, 425)**, size **568 × 295**. The bottom is clipped by the video edge. |
| **795 · Confirming the candidate** | The yellow detection from frame 794, carried forward by camera and car motion. The crop uses the base bounds. | Top-left **(589, 517)**, size **384 × 203**. |

The crop shifts between these frames because it switches from the forecast to the pending detection. The crop also shrinks because the confirmation pass uses the base bounds around a more specific location. [Frame 794](#frame-794--confirming) · [Frame 795](#frame-795--reacquired)

## Decision flow

```mermaid
flowchart LR
    C["Cyan crop"] --> M["Magenta NanoTrack proposal"] --> T{"Accept the measurement?"}
    T -->|Yes| K["Update KalmanNet"] --> R["Red estimate"]
    T -->|No| O["Pause NanoTrack after this frame<br/>Search the orange crop with VisDrone"]
    O --> Y["Yellow car detection"] --> D{"Confidence ≥ 0.40<br/>and inside the motion gate?"}
    D -->|No passing box| F["Red stays on the forecast<br/>Clear pending candidate"]
    D -->|First passing box| P["Save yellow as pending<br/>Red stays on forecast"]
    P -->|Next frame| O
    D -->|Consecutive passing box overlaps pending by more than 0.35 IoU| U["Reset KalmanNet and NanoTrack<br/>Replace old views with the confirmed patch"]
    U --> R
    R -->|Next tracking frame| C
    F -->|Next loss frame| O
    classDef cyan fill:#bdf4f7,color:#123;
    classDef magenta fill:#fac4eb,color:#321;
    classDef orange fill:#ffd09b,color:#321;
    classDef yellow fill:#fff0a0,color:#321;
    classDef red fill:#ffc4c4,color:#321;
    class C cyan;
    class M magenta;
    class O orange;
    class Y,P yellow;
    class F,R red;
```

The second detection is compared with the pending box **after** moving it into the current frame using camera and car motion. VisDrone uses car confidence, distance to the forecast, and agreement across frames. Once the detector confirms the return, the tracker replaces the old saved views and resumes using appearance checks during normal NanoTrack tracking. [Recovery code](../nanotrack/recovery.py)

## How the red forecast gets its velocity

The controller takes the median of up to **five accepted displacements** measured after compensating for camera motion. Both boxes must be clear of the image edge for a displacement to count. A partly clipped box can update position while the velocity stays based on the cleaner measurements. On reacquisition, the controller preserves the current velocity, clears the displacement history, and waits for **three clean displacements** before replacing that velocity with a new median.

On frames **731–732**, the accepted boxes were clipped at the bottom. The velocity therefore stayed near **6.92 px right and 2.73 px down per frame**. After the next loss on **733**, red continued using that motion along with camera alignment and image-boundary clipping. The earlier estimator slowed to **3.02 px/frame horizontally**. The new forecast carried the orange crop farther right before the car returned.

The gain log records the incoming velocity in `velocity_xy_px_per_frame`, the velocity carried to the next frame in `next_velocity_xy_px_per_frame`, and the number of retained clean movements in `velocity_samples`.

## First loss after frame 500

### Frame 500 · Tracking

![Annotated car1 frame 500 in state Tracking](images/nano-visdrone/car1-500.jpg)

NanoTrack supplies the accepted box. VisDrone is idle. [Frame 500 log](../artifacts/visdrone/robust-velocity-car1-20261201T122501Z/gain.jsonl#L500)

### Frame 510 · Coasting

![Annotated car1 frame 510 in state Coasting](images/nano-visdrone/car1-510.jpg)

The first loss was on **509**. On 510, NanoTrack is paused and VisDrone searches orange. Red follows the forecast. [Frame 510 log](../artifacts/visdrone/robust-velocity-car1-20261201T122501Z/gain.jsonl#L510)

### Frame 517 · Confirming

![Annotated car1 frame 517 in state Confirming](images/nano-visdrone/car1-517.jpg)

The VisDrone detection scores **0.699** and becomes pending. Red stays on the forecast. [Frame 517 log](../artifacts/visdrone/robust-velocity-car1-20261201T122501Z/gain.jsonl#L517)

### Frame 518 · Reacquired

![Annotated car1 frame 518 in state Reacquired](images/nano-visdrone/car1-518.jpg)

The second passing box scores **0.646** and overlaps the pending box by **0.919 IoU** after motion compensation. The other yellow box scores **0.394**, below the cutoff. The confirmed measurement resets the filter and NanoTrack resumes on 519. [Frame 518 log](../artifacts/visdrone/robust-velocity-car1-20261201T122501Z/gain.jsonl#L518)

## The lower turn from frame 790

### Frame 790 · Coasting

![Annotated car1 frame 790 in state Coasting](images/nano-visdrone/car1-790.jpg)

NanoTrack is paused. The forecast carries orange rightward. VisDrone returns no car box. [Frame 790 log](../artifacts/visdrone/robust-velocity-car1-20261201T122501Z/gain.jsonl#L790)

### Frame 791 · Coasting

![Annotated car1 frame 791 in state Coasting](images/nano-visdrone/car1-791.jpg)

Orange widens around the forecast. VisDrone returns no car box. [Frame 791 log](../artifacts/visdrone/robust-velocity-car1-20261201T122501Z/gain.jsonl#L791)

### Frame 792 · Coasting

![Annotated car1 frame 792 in state Coasting](images/nano-visdrone/car1-792.jpg)

The forecast keeps moving right. VisDrone returns no car box. [Frame 792 log](../artifacts/visdrone/robust-velocity-car1-20261201T122501Z/gain.jsonl#L792)

### Frame 793 · Coasting

![Annotated car1 frame 793 in state Coasting](images/nano-visdrone/car1-793.jpg)

A yellow detection appears at **0.382 confidence**, below the **0.40** threshold. The tracker keeps coasting. [Frame 793 log](../artifacts/visdrone/robust-velocity-car1-20261201T122501Z/gain.jsonl#L793)

### Frame 794 · Confirming

![Annotated car1 frame 794 in state Confirming](images/nano-visdrone/car1-794.jpg)

VisDrone finds a car at **0.480 confidence**. The detection passes the distance gate and becomes pending. Red remains on the forecast. [Frame 794 log](../artifacts/visdrone/robust-velocity-car1-20261201T122501Z/gain.jsonl#L794)

### Frame 795 · Reacquired

![Annotated car1 frame 795 in state Reacquired](images/nano-visdrone/car1-795.jpg)

Orange follows the carried-forward candidate from 794. The new yellow box scores **0.746** and overlaps the candidate by **0.739 IoU**. Red moves onto the confirmed car, with **0.893 IoU** against the label. [Frame 795 log](../artifacts/visdrone/robust-velocity-car1-20261201T122501Z/gain.jsonl#L795)

### Frame 796 · Tracking

![Annotated car1 frame 796 in state Tracking](images/nano-visdrone/car1-796.jpg)

NanoTrack resumes with the new template. Cyan and magenta are active again, and VisDrone is idle. [Frame 796 log](../artifacts/visdrone/robust-velocity-car1-20261201T122501Z/gain.jsonl#L796)

### Frame 797 · Tracking

![Annotated car1 frame 797 in state Tracking](images/nano-visdrone/car1-797.jpg)

NanoTrack supplies an accepted box. KalmanNet updates red. [Frame 797 log](../artifacts/visdrone/robust-velocity-car1-20261201T122501Z/gain.jsonl#L797)

### Frame 798 · Tracking

![Annotated car1 frame 798 in state Tracking](images/nano-visdrone/car1-798.jpg)

NanoTrack continues following the partly visible car. No detector call is needed. [Frame 798 log](../artifacts/visdrone/robust-velocity-car1-20261201T122501Z/gain.jsonl#L798)

### Frame 799 · Tracking

![Annotated car1 frame 799 in state Tracking](images/nano-visdrone/car1-799.jpg)

The tracker keeps updating position. Boxes near the bottom still carry little usable information for rebuilding velocity. [Frame 799 log](../artifacts/visdrone/robust-velocity-car1-20261201T122501Z/gain.jsonl#L799)

### Frame 800 · Confirming

![Annotated car1 frame 800 in state Confirming](images/nano-visdrone/car1-800.jpg)

A rejected NanoTrack proposal starts another loss. VisDrone saves a detection with **0.920 confidence**. [Frame 800 log](../artifacts/visdrone/robust-velocity-car1-20261201T122501Z/gain.jsonl#L800)

### Frame 801 · Reacquired

![Annotated car1 frame 801 in state Reacquired](images/nano-visdrone/car1-801.jpg)

The next VisDrone detection scores **0.926** and overlaps the pending box by **0.837 IoU**. Tracking resumes on the next frame. [Frame 801 log](../artifacts/visdrone/robust-velocity-car1-20261201T122501Z/gain.jsonl#L801)

Across the full replay, mean IoU changed from **0.764 to 0.759**, and frames at IoU ≥ 0.50 rose from **801 to 804**. The lower-turn return moved from frame 796 to 795. [Quality comparison](../artifacts/visdrone/robust-velocity-car1-20261201T122501Z/quality-comparison.json)
