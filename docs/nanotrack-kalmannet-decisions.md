# When NanoTrack updates KalmanNet, coasts, and finds the car again

The **red box** is the final output. When the tracker trusts what it sees, the red box is the KalmanNet estimate after a measurement update. When it rejects the measurement or waits for confirmation, the red box shows its best prediction.

```mermaid
flowchart TD
    A["New frame"] --> B["Account for camera movement and predict the car box"]
    B --> C["NanoTrack proposes a box"]
    C --> D["Use a closely matching detector box if fusion qualifies"]
    D --> E{"Does the proposed measurement pass the checks?"}
    E -->|Yes, already tracking| F["Update KalmanNet and display the red estimate"]
    E -->|No or waiting for confirmation| G["Display the red prediction"]
    G --> H["Search for saved views of the car"]
    H --> I{"Do two consecutive candidates agree and pass the checks?"}
    I -->|Yes| J["Reset at the confirmed box, update KalmanNet, refresh the template"]
    I -->|Keep looking| G
```

## 1. Predict where the car should be

The controller estimates how the background shifts and rotates from one frame to the next. It carries the previous car position into the new frame, then adds estimated car motion from earlier accepted boxes. For example, if the background near the car moves 12 pixels right and the car moves another 3 pixels relative to the road, the expected position moves about 15 pixels right. The forecast aims the **cyan NanoTrack search crop**. [Camera compensation and forecast](../nanotrack/recovery.py#L251)

## 2. Choose a measurement

A **measurement** is a box proposed from the current frame. It supplies the car center, size, and width-to-height ratio to the filter.

| What the tracker sees | Proposed measurement |
|---|---|
| NanoTrack alone, or no associated detector car | The NanoTrack proposal, shown in magenta. |
| Detector fusion with overlap of at least 0.50 IoU | The best-overlapping car detection contributes its confidence. The joint score is NanoTrack score × detector confidence. Below 0.25, the controller rejects the matched measurement. |
| Detector fusion with overlap of at least 0.85 IoU and a passing joint score | The matched detector box supplies the coordinates. It still goes through the acceptance checks. |
| Recovery scan finds a candidate away from the initial NanoTrack proposal | An extra NanoTrack pass can verify the candidate. Its proposal can become the measurement. |

IoU measures how much two boxes overlap. A value of 1 means their outlines coincide. [Detector association](../nanotrack/visdrone.py#L119) · [Recovery verification](../nanotrack/recovery.py#L342)

## 3. Decide whether to update KalmanNet

During normal adaptive tracking, a NanoTrack score of **0.95 or higher** is the usual starting requirement. The candidate also needs a saved-view appearance score of **at least 0.25** and must pass the edge-stall and any applicable fusion checks. Agreement with the recovery scan can support a lower NanoTrack score above **0.35**. A response alert adds a distance check and requires stronger appearance evidence (**0.45**) or agreement with the scan. The initial seed-template path uses the same normal score and appearance thresholds and applies its own motion and appearance checks on an alert. [Adaptive acceptance](../nanotrack/recovery.py#L389) · [Seed-template checks](../nanotrack/kalmannet.py#L342)

If the measurement passes, KalmanNet computes the **innovation**, the measurement minus its prediction. The gain controls how much of that difference goes into the estimate.

```text
measurement − prediction = innovation
prediction + gain × innovation = updated estimate
```

If the controller rejects a proposal, it displays the motion forecast and skips the measurement correction. Camera compensation can still carry the position forward. **Coasting** means the controller is within its motion forecast window. **Searching** means that window has expired and the appearance search continues. The default window for extrapolating the car's own motion is 60 frames, extended for an edge stall. [KalmanNet correction](../nanotrack/kalmannet.py#L89) · [Prediction-only branch](../nanotrack/recovery.py#L452)

### What “No or waiting for confirmation” means

Both outcomes keep the **red box on the forecast** for this frame. They differ in what the tracker remembers for the next frame.

| Outcome on this frame | What the tracker does |
|---|---|
| **No usable candidate** | The proposal failed a check, such as appearance or distance from the forecast. The controller clears any waiting candidate during recovery, counts another miss, and shows **Coasting** or **Searching**. |
| **One usable candidate** | The proposal passes the recovery checks, so the controller saves its box as a **pending candidate**. The viewer shows **Confirming**. The red box stays on the forecast while the controller waits for another sighting. |
| **A usable candidate appears somewhere different** | If it overlaps the carried-forward pending box by **0.35 IoU or less**, the controller replaces the pending box with the new candidate and stays in **Confirming**. |
| **Two usable candidates agree** | If the second candidate overlaps the carried-forward pending box by **more than 0.35 IoU**, the controller confirms the return and shows **Reacquired**. |

Think of it as a three-frame sequence. On frame 1, a lookalike scores high in NanoTrack but fails the appearance check. The red box follows the predicted path. On frame 2, the car comes into view and passes the recovery checks. The controller remembers where it saw the car and still draws the prediction in red. On frame 3, a second passing box lines up with where the frame-2 candidate is expected to be after camera and car movement. KalmanNet can now reset at the confirmed box and use it for the update.

On prediction-only frames, the controller still uses camera movement to carry the forecast forward. The proposed box contributes no Kalman measurement correction and no template refresh. With gain logging enabled, `applied: false` means the measurement was skipped and `displayed_xywh` gives the forecast actually shown in red. [Pending-candidate and prediction logic](../nanotrack/recovery.py#L405)

## 4. Confirm the car across two frames

1. The **orange recovery scan** looks around the predicted position or an earlier candidate waiting for confirmation. It compares image patches with views saved when tracking was trusted. With more missed frames, it can search a wider area within limits.
2. The scan and NanoTrack must agree, either on the first proposal or after an extra NanoTrack verification crop. In recovery, the score must be above **0.35**, the candidate must be within the motion gate, and the saved-view score normally needs to reach **0.10**. A distant candidate after a long gap needs stronger saved-view agreement.
3. The first passing candidate puts the tracker in **Confirming**. The red box still shows the forecast. On the next frame, the controller moves the pending candidate forward with the camera and estimated car motion. The new passing candidate must overlap it by **more than 0.35 IoU**.
4. During a long gap with response alerts enabled, a partly visible car can still pass when it looks enough like the previous frame's pending patch. This path requires strong NanoTrack and recovery scan scores, a camera-aligned motion map, and agreement with the pending candidate.
5. Once confirmed, the state changes to **Reacquired**. The controller resets KalmanNet at the confirmed box, applies the measurement, and refreshes the NanoTrack template. The red box returns to an estimate based on current visual evidence. [Recovery checks and update](../nanotrack/recovery.py#L405)

### Example from car1

The **cyan** outline is the first NanoTrack crop and **magenta** is its proposal. **Orange** shows the recovery scan and **green** is its best saved-view match. **Blue** shows a second NanoTrack crop around that match and **white** is the proposal from that second pass. **Yellow** marks a pending box when one is saved. **Red** is the forecast displayed throughout frames 790–794. The search outlines are reconstructed from the replay log and tracker code.

#### Frames 787–789 · How the pending box was created

| Frame | What happened | What carried into the next frame |
|---|---|---|
| **787** | The white verification box overlapped the green search match by **0.370 IoU**, below the required **0.45**. | The red forecast. No pending candidate. |
| **788** | White and green overlapped by **0.876 IoU**. The white patch scored **−1.000** on the saved-view check. | The red forecast. No pending candidate. |
| **789** | White and green overlapped by **0.931 IoU**. The white patch scored **0.515** against the saved views and passed the recovery checks. | The red forecast and a pending candidate from the white box. The state changed to **Confirming**. |

[Frame 787 log](../artifacts/kalmannet/runs/recovery-agreement-20261130T134015Z/gain.jsonl#L787) · [Frame 788 log](../artifacts/kalmannet/runs/recovery-agreement-20261130T134015Z/gain.jsonl#L788) · [Frame 789 log](../artifacts/kalmannet/runs/recovery-agreement-20261130T134015Z/gain.jsonl#L789)

#### Frame 790 · Coasting

![Annotated car1 frame 790](images/car1-frame-790-all-boxes.jpg)

Read the diagram from left to right. Frame 790 starts with two locations: the main forecast for NanoTrack and the pending candidate for the recovery scan.

```mermaid
flowchart LR
    F["Main forecast"] --> C["Cyan crop<br/>First NanoTrack search"] --> M["Magenta box<br/>Initial proposal"]
    P["Pending box from 789<br/>Adjusted for camera and car motion"] --> O["Orange scan<br/>Search saved views"] --> G["Green box<br/>Best search match"]
    M --> A{"Magenta and green agree?<br/>0.000 IoU"}
    G --> A
    A -->|No| B["Blue crop<br/>Second NanoTrack search around green"] --> W["White box<br/>Verification proposal"]
    W --> D["White vs green<br/>0.929 IoU passes"]
    D --> E["White vs saved views<br/>Appearance −0.232 fails"]
    E --> R["Clear pending box<br/>Skip KalmanNet measurement update<br/>Red stays on forecast"]
    classDef cyan fill:#bdf4f7,color:#123;
    classDef orange fill:#ffd09b,color:#321;
    classDef green fill:#c6f3cd,color:#123;
    classDef magenta fill:#fac4eb,color:#321;
    classDef blue fill:#c6dcff,color:#123;
    classDef white fill:#fff,color:#222;
    classDef red fill:#ffc4c4,color:#321;
    class C cyan;
    class O orange;
    class G green;
    class M magenta;
    class B blue;
    class W white;
    class R red;
```

The white box nearly covers the green outline because the two boxes agree on **location**. The separate **appearance** check compares the pixels inside white with views saved when the tracker trusted the car. Its **−0.232** score falls below the **0.10** recovery threshold. The attempted verification is discarded, so the trace still reports the original magenta proposal's appearance score of **−0.052**. The controller clears the frame-789 pending candidate, shows **Coasting**, and uses the main forecast to center the next orange scan. [Frame 790 log](../artifacts/kalmannet/runs/recovery-agreement-20261130T134015Z/gain.jsonl#L790)

##### Frame 790 · Box sequence in time

| When | Box | Its role |
|---|---|---|
| Start of frame | 🟥 **Red forecast** | Carry the previous estimate forward using camera and car motion. This gives the tracker a place to search and a box to display if recovery fails. |
| First NanoTrack pass | 🟦 **Cyan crop** → 🟪 **Magenta proposal** | Look around the red forecast. NanoTrack proposes a car box from that crop. |
| Recovery scan | 🟧 **Orange scan** → 🟩 **Green match** | Search around the pending candidate from frame 789, carried into this frame. Sliding saved car patches inside orange produces the green match. |
| Second NanoTrack pass | 🔵 **Blue crop** → ⬜ **White proposal** | Magenta and green have zero overlap. NanoTrack takes a second look around green and produces white. |
| Final decision | 🟥 **Red displayed box** | White and green agree on location (**0.929 IoU**), but white scores **−0.232** against saved views, below **0.10**. Clear the pending candidate, skip the KalmanNet measurement update, and display the forecast in red. |

The red box appears twice in the sequence because the same forecast first aims the cyan crop and later becomes the displayed result. On frame 791, the orange scan returns to the forecast because the pending candidate was cleared.

##### How each box is calculated on frame 790

| Box | Where its position comes from | What shifts it |
|---|---|---|
| **Red · Forecast** | Previous frame's displayed estimate | Estimated camera movement and car motion. The box stays within the frame. |
| **Cyan · First NanoTrack crop** | Red forecast center | The crop shares that center. Its top-left starts half a crop width and height away. |
| **Magenta · First proposal** | Winning NanoTrack grid location inside cyan | NanoTrack's predicted box offsets refine the position. |
| **Orange · Recovery scan** | Pending candidate from frame 789 | Camera and car movement carry the candidate forward. Clipping at the frame edges can shift the visible scan's center. |
| **Green · Best saved-view match** | Top-left corner of orange | The best match's offset inside the scan places the box. The tracker converts the offset from half resolution back to video scale. |
| **Blue · Verification crop** | Green box center | The crop shares that center. Its top-left starts half a crop width and height away. |
| **White · Verification proposal** | Winning NanoTrack grid location inside blue | NanoTrack's predicted box offsets refine the position. |

[Forecast and recovery scan](../nanotrack/recovery.py#L251) · [NanoTrack crop and box decoding](../nanotrack/tracker.py#L52)

#### Frame 791 · Confirming

![Annotated car1 frame 791](images/car1-frame-791-all-boxes.jpg)

The orange scan returns to the forecast. White overlaps green by **0.924 IoU**. The selected proposal scores **0.508** against saved views, passes the checks, and becomes the **yellow pending box**. Red stays on the forecast while confirmation is pending. [Frame 791 log](../artifacts/kalmannet/runs/recovery-agreement-20261130T134015Z/gain.jsonl#L791)

#### Frame 792 · Coasting

![Annotated car1 frame 792](images/car1-frame-792-all-boxes.jpg)

The orange scan uses the pending box from frame 791 carried forward. White overlaps green by **0.945 IoU**, but the selected proposal scores **−0.046** against saved views. The controller clears the pending box. [Frame 792 log](../artifacts/kalmannet/runs/recovery-agreement-20261130T134015Z/gain.jsonl#L792)

#### Frame 793 · Coasting

![Annotated car1 frame 793](images/car1-frame-793-all-boxes.jpg)

The white verification box overlaps green by **0.602 IoU**. The selected proposal scores **0.005** against saved views, so the tracker still has no pending candidate. [Frame 793 log](../artifacts/kalmannet/runs/recovery-agreement-20261130T134015Z/gain.jsonl#L793)

#### Frame 794 · Coasting

![Annotated car1 frame 794](images/car1-frame-794-all-boxes.jpg)

The white verification box overlaps green by only **0.051 IoU**, below the **0.45** verification threshold. The selected proposal also scores **0.079** against saved views, below the **0.10** recovery threshold. [Frame 794 log](../artifacts/kalmannet/runs/recovery-agreement-20261130T134015Z/gain.jsonl#L794)

#### Frame 795 · Coasting after verification

![Frame 795 with the initial and verification crops, their proposals, the saved-view match, and the forecast](images/car1-frame-795-all-boxes.jpg)

**Cyan** is the initial NanoTrack crop and **magenta** is its proposal. **Orange** is the wider recovery scan and **green** is its best saved-view match. Magenta and green overlapped by only **0.317 IoU**, so NanoTrack ran again in the **blue** crop around green. The resulting **white** proposal scored **0.990** in NanoTrack but overlapped green by only **0.190 IoU**, below the **0.45** agreement threshold. The tracker stayed in Coasting. The **red** box shows the forecast. [Frame 795 log](../artifacts/kalmannet/runs/recovery-agreement-20261130T134015Z/gain.jsonl#L795)

#### Frame 796 · Coasting after an appearance mismatch

![Frame 796 with the search crop, recovery scan, NanoTrack proposal, saved-view match, and forecast](images/car1-frame-796-all-boxes.jpg)

**Cyan** is the new NanoTrack crop and **magenta** is its proposal. **Orange** is the recovery scan and **green** is its best match. This time magenta and green overlapped by **0.467 IoU**, enough for agreement on the first pass. The magenta box scored **−0.017** against the saved views, below the **0.10** recovery threshold. The controller saved no pending candidate and kept the **red** box on the forecast. [Frame 796 log](../artifacts/kalmannet/runs/recovery-agreement-20261130T134015Z/gain.jsonl#L796)

The proposal and forecast boxes come from the replay log. The search outlines are reconstructed from the logged positions and tracker code.

#### Frame 797 · Confirming

![Frame 797 of car1 with the NanoTrack crop, recovery scan, pending proposal, saved-view match, and displayed forecast](images/car1-frame-797-all-boxes.jpg)

| Outline | Meaning on frame 797 |
|---|---|
| **Cyan** | The image crop NanoTrack examined, centered on the forecast. |
| **Orange** | The wider area scanned against saved views of the car. |
| **Magenta** | NanoTrack's proposed box. The same coordinates were saved as the pending candidate. |
| **Green** | The best saved-view match inside the orange scan. Green is used here to distinguish this diagnostic box. |
| **Red** | The forecast shown as the final box while the tracker waited for confirmation. |

The magenta and green boxes overlapped by **0.463 IoU**, clearing the **0.45** agreement threshold. NanoTrack and the recovery scan agreed on the first pass, so the blue verification crop was unnecessary on this frame. The boxes for the forecast, proposal, and saved-view match come from the replay log. The two search regions are reconstructed from the recorded forecast and the tracker code.

#### Frame 798 · Reacquired

![Frame 798 with the search crop, recovery scan, saved-view match, and confirmed estimate](images/car1-frame-798-all-boxes.jpg)

- **Cyan** shows where NanoTrack looked around the motion forecast. **Orange** shows the recovery scan around the frame-797 candidate carried forward into frame 798.
- **Green** marks the best match in the recovery scan. It overlaps the **magenta NanoTrack proposal** by 0.479 IoU. The proposal also overlaps the carried-forward pending candidate by **0.955 IoU**, above the 0.35 confirmation threshold.
- **Red** shows the confirmed estimate. It sits directly on the magenta box because KalmanNet resets at those coordinates. The saved-view appearance score was **0.092**, but the match against the previous frame's pending patch scored **0.607**, above the 0.40 threshold. That allowed the measurement update and template refresh. [Frame 798 log](../artifacts/kalmannet/runs/recovery-agreement-20261130T134015Z/gain.jsonl#L798)

#### Frame 799 · Tracking

![Frame 799 with the normal search crop, NanoTrack proposal, and filtered estimate](images/car1-frame-799-all-boxes.jpg)

- **Cyan** shows the new search crop aimed near the confirmed position from frame 798, adjusted for camera movement.
- **Magenta** marks the new NanoTrack proposal, found using the refreshed template. It passed the normal tracking checks on this frame.
- **Red** shows the updated KalmanNet estimate. At the left edge, the forecast started at about **757 px**, NanoTrack proposed **760 px**, and the final estimate moved to about **758 px**. This is a normal correction using the new measurement.

The orange scan and green saved-view search match were absent on frame 799 because the tracker was back in normal tracking. Neither frame needed the blue verification crop. The search regions in these snapshots are reconstructed from the replay log and tracker code. [Frame 799 log](../artifacts/kalmannet/runs/recovery-agreement-20261130T134015Z/gain.jsonl#L799)

With `--gain-log`, read `applied` to see whether a measurement updated KalmanNet, `measurement_xywh` for the proposed box, and `displayed_xywh` for the red box. On a rejected frame, the log can show a hypothetical gain and estimate for comparison with the displayed forecast.

## Frames 818–823 · How the orange scan brought the car back

```mermaid
flowchart LR
    F["Motion forecast"] --> C["Cyan crop"] --> M["Magenta first proposal"]
    A["Forecast or pending candidate"] --> O["Orange recovery scan"] --> G["Green saved-view match"]
    M --> D{"Do magenta and green overlap by more than 0.45 IoU?"}
    G --> D
    D -->|No on 820 and 821| B["Blue crop around green"] --> W["White verification proposal"]
    D -->|Yes on 818 and 819| Q["Check appearance of magenta"]
    W --> P["820: save as pending"] --> R["821: confirm the next sighting"]
    Q -->|Appearance fails| S["Keep red on the forecast"]
    R --> U["Reset KalmanNet and refresh template<br/>Red moves to the confirmed car"]
    classDef cyan fill:#bdf4f7,color:#123;
    classDef orange fill:#ffd09b,color:#321;
    classDef green fill:#c6f3cd,color:#123;
    classDef magenta fill:#fac4eb,color:#321;
    classDef blue fill:#c6dcff,color:#123;
    classDef white fill:#fff,color:#222;
    classDef red fill:#ffc4c4,color:#321;
    class C cyan;
    class O orange;
    class G green;
    class M magenta;
    class B blue;
    class W white;
    class S,U red;
```

The **cyan crop** follows the main forecast and produces the **magenta proposal**. The **orange scan** searches around the forecast or the carried-forward pending candidate and produces the **green match**. If magenta and green disagree on location, the **blue crop** gives NanoTrack a second look around green and produces the **white proposal**. **Red** displays the forecast until a measurement passes. The search outlines are reconstructed from the tracker code and replay log.

### Frame 818 · Coasting

![Annotated car1 frame 818](images/car1-frame-818-all-boxes.jpg)

Magenta and green overlapped by **0.452 IoU**, just above the agreement threshold. Magenta's appearance score was **−0.047**, below the **0.10** recovery threshold. The controller saved no pending candidate and kept red on the forecast.

### Frame 819 · Coasting

![Annotated car1 frame 819](images/car1-frame-819-all-boxes.jpg)

Magenta and green again agreed on location at **0.520 IoU**. The appearance score of **−0.069** failed the check, so red stayed on the forecast.

### Frame 820 · Confirming

![Annotated car1 frame 820](images/car1-frame-820-all-boxes.jpg)

Magenta and green overlapped by only **0.348 IoU**. The orange scan gave NanoTrack a second place to look, so it took the blue crop around green. White overlapped green by **0.658 IoU** and scored **0.230** against saved views. The controller saved white as pending and kept red on the forecast.

### Frame 821 · Reacquired

![Annotated car1 frame 821](images/car1-frame-821-all-boxes.jpg)

Orange followed frame 820's pending box after adjusting it for camera and car movement. Magenta and green again disagreed at **0.367 IoU**. The new white proposal overlapped green by **0.663 IoU**, scored **0.217** against saved views, and overlapped the carried-forward pending box by **0.883 IoU**. That confirmed the second sighting. The tracker reset KalmanNet at white and refreshed the template, so red sits on top of white.

### Frame 822 · Tracking

![Annotated car1 frame 822](images/car1-frame-822-all-boxes.jpg)

Cyan now looks around the confirmed car position adjusted for camera movement. NanoTrack proposes magenta using the refreshed template. Its appearance score of **0.516** passes the normal **0.25** check, and KalmanNet updates red. The recovery scan is inactive.

### Frame 823 · Tracking

![Annotated car1 frame 823](images/car1-frame-823-all-boxes.jpg)

The new forecast aims cyan again. Magenta scores **0.456** against the saved views and passes the tracking checks. KalmanNet updates red from this frame's measurement, continuing normal tracking. [Replay log, starting at frame 818](../artifacts/kalmannet/runs/recovery-agreement-20261130T134015Z/gain.jsonl#L818)
