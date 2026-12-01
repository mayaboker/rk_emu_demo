# How NanoTrack looks for the car

NanoTrack compares a **saved view of the car** with a **search crop from the current frame**. The network produces two scores, called logits, at each location on a grid inside that crop.

```mermaid
flowchart LR
    A["Trusted car box"] --> B["127 × 127 template crop"]
    B --> C["Template encoder"]
    C --> D["Saved template features"]
    E["Predicted car location"] --> F["255 × 255 search crop"]
    F --> G["Search encoder"]
    G --> H["NanoTrack head"]
    D --> H
    H --> I["15 × 15 grid of foreground and background logits"]
    H --> J["Bounding-box offsets at each location"]
```

## 1. The saved template tells NanoTrack what to look for

The first car box comes from the seed you give the tracker. NanoTrack crops a square around that box, leaving some space around the car, and resizes it to **127 × 127**. The template encoder converts that crop into visual features. NanoTrack saves those features and reuses them when it processes new frames. The adaptive tracker can refresh the template using a trusted view. [Template initialization](../nanotrack/tracker.py#L44) · [Recovery and template refresh](../nanotrack/recovery.py)

```text
Trusted frame patch
┌─────────────────────┐
│   Surrounding road  │
│    ┌───────────┐    │     Resize and encode
│    │    CAR    │    │ ──────────────────────► Saved template features
│    └───────────┘    │
└─────────────────────┘
 Inner box = car
 Outer square = template crop
```

## 2. The search crop tells NanoTrack where to look

On a new frame, NanoTrack takes a square around its current search center and resizes it to **255 × 255**. In feedback mode, the forecast aims this crop using the estimated camera movement and the car's motion. The crop covers more image area than the template, giving the car room to move between frames. In the emulator, the **cyan outline** shows the first NanoTrack search crop. [Search crop code](../nanotrack/tracker.py#L52) · [Forecast and recovery](../nanotrack/recovery.py)

```text
Current video frame
┌──────────────────────────────────┐
│                                  │
│        ┌─────────────────┐       │
│        │       +    CAR? │       │
│        │                 │       │
│        └─────────────────┘       │
└──────────────────────────────────┘
         + = forecast center
         Inner square = search crop
```

During loss, the **orange outline** shows the region scanned for saved views of the car. A recovery candidate can trigger an extra NanoTrack crop, shown in **blue**.

## 3. The output logits tell NanoTrack how target-like each location looks

The head compares the saved template features with the search features. At each of **225 grid locations**, it produces a **foreground logit** for a target-like match and a **background logit** for the competing class. Logits are raw numbers. A two-class softmax turns their difference into a score between 0 and 1. [Head outputs and score calculation](../nanotrack/tracker.py#L58)

In this tracker, **foreground** means “this location looks like the car in the saved template.” **Background** is the competing answer, “this location looks like something else.” A road marking, a tree, or a different car can all be background for this tracking job. A different car can still fool the network if it looks similar to the saved car.

### One saved car, three places to look

```text
SAVED TEMPLATE                  CURRENT SEARCH CROP
┌─────────────┐                 ┌──────────────────────────────────┐
│  [our car]  │  compare with   │  A            B           C      │
│             │ ─────────────► │  road stripe  our car     similar│
└─────────────┘                 │                           car    │
                                └──────────────────────────────────┘

A  Road stripe   →  Background wins   →  Target score 0.047
B  Our car       →  Foreground wins   →  Target score 0.988
C  Similar car   →  Foreground wins   →  Target score 0.978
```

A, B, and C are three example positions on the 15 × 15 grid. The network compares **two logits at each position**. B and C can both score close to 1 because they each have their own foreground-versus-background comparison.

| Illustrative location | Background logit | Foreground logit | Foreground minus background | Foreground score |
|---|---:|---:|---:|---:|
| A · road | 2.0 | −1.0 | −3.0 | 0.047 |
| B · car-like patch | −1.4 | 3.0 | 4.4 | 0.988 |
| C · another car-like patch | −1.0 | 2.8 | 3.8 | 0.978 |

**An evenly split decision scores 0.50.** If both logits are 2, their difference is 0. If foreground is 3 and background is 2, the difference is +1 and the score rises to 0.73. If foreground is 3 and background is 4, the difference is −1 and the score drops to 0.27. The same foreground logit of 3 can give different scores because the background logit changes.

```python
bg, fg = cls.reshape(2, -1)
scores = np.exp(fg - np.logaddexp(bg, fg))
```

NanoTrack ranks the locations using the foreground scores, a penalty for changes in box size and shape, and a preference for the center of the crop. It uses the selected location's box offsets to update the proposal and reports that location's original foreground score as **Target score**. A similar-looking car can give a high score too, as locations B and C illustrate. With `--gain-log`, the `siamese` entry in `gain.jsonl` records the logits for all 225 locations, plus the selected and runner-up locations. [Ranking and diagnostics](../nanotrack/tracker.py#L64)

## 4. Follow one overlap event, one frame at a time

Imagine you picked a blue car in the first frame. A second blue car later crosses in front of it. The numbers below are examples made up to show how the tracker can get confused.

```text
BEFORE                 DURING                  AFTER
  [your car]             [lookalike]             [lookalike]
         [lookalike]      your car hidden                  [your car]
```

1. **Show NanoTrack the car once.** You draw a box around your blue car. NanoTrack saves features from that patch, such as patterns in its shape and appearance.
2. **Give it a place to look.** On the next frame, the tracker crops a square around the expected location. Only the pixels in that square go into NanoTrack for this pass.
3. **Ask the same question at each grid location.** At each spot, NanoTrack gives two raw numbers, called logits. The foreground number supports “this looks like my saved car.” The background number supports “this looks like something else.” These two labels describe possible answers about the same spot.
4. **Subtract to see which answer wins.** Suppose the foreground number is 3 and the background number is 2. The difference is +1, which softmax turns into 0.73. If the numbers are tied, the score is 0.50. A bigger positive difference pushes the score closer to 1.
5. **Watch what happens during the overlap.** The other blue car covers yours. NanoTrack can still see a blue car in the expected area, so it might give that spot foreground 3.0 and background −1.4. The difference is +4.4 and the displayed score is about 0.988. The visible car looks like the saved example, even though it is the other car.
6. **Keep track of the final decision.** The emulator can check appearance, predicted movement and agreement across frames before using a proposal. If it rejects the proposal, the **red box** shows the predicted location. It can confirm a return when the car becomes visible again and the recovery checks pass. [Recovery controller](../nanotrack/recovery.py)

| Moment | Visible at the selected spot | Example Target score |
|---|---|---:|
| Before the overlap | Your blue car | 0.995 |
| During the overlap | The other blue car | 0.988 |
| Looking at an empty road instead | Road surface | 0.047 |

## 5. Calculate the score yourself

### Step 1. Start with 225 locations

The head outputs a **15 × 15 grid** for the **255 × 255 search crop**. Each grid cell is a candidate location. The network uses image features around that location to estimate how target-like it is. The candidates are 16 pixels apart in the resized crop. The head also predicts four box offsets, so the final box can move away from its grid location and can span several cells.

```text
              column 0          column 7         column 14
row 0            0        …         7       …        14
  ⋮              ⋮                  ⋮                 ⋮
row 7          105        …       112       …       119
  ⋮              ⋮                  ⋮                 ⋮
row 14         210        …       217       …       224
```

The numbers in the diagram are **array indices**. Python starts counting at zero. When the grid is flattened row by row, the center cell is at index `7 * 15 + 7 = 112`. To go the other way, `divmod(112, 15)` gives `(7, 7)`. [Grid spacing and indexing](../nanotrack/tracker.py#L14)

### Step 2. Unpack the two logit grids

```python
bg, fg = cls.reshape(2, -1)
```

- `cls` holds the head's classification output. Each location has two **logits**, meaning raw scores produced by the neural network. They can be negative, zero, or positive.
- `reshape(2, -1)` asks NumPy for two rows and lets it work out the number of columns. With 450 values, you get an array of shape `(2, 225)`.
- Python assigns the first row to `bg` and the second to `fg`. Now `bg[112]` and `fg[112]` describe the same center location. A negative foreground logit can still win if its background logit is even lower.

### Step 3. Turn each pair into a score

```python
scores = np.exp(fg - np.logaddexp(bg, fg))
```

Try it with a small example containing just three locations.

```python
import numpy as np

cls = np.array([[2.0, -1.4, 3.0],   # background logits
                [-1.0, 3.0, 3.0]])  # foreground logits
bg, fg = cls.reshape(2, -1)
scores = np.exp(fg - np.logaddexp(bg, fg))
print(np.round(scores, 3))  # [0.047 0.988 0.500]
```

![Two graphs showing exp(x) and logaddexp(x, 3)](images/nanotrack-exp-logaddexp.png)

Read the **right graph first**. The foreground logit stays at 3 while the background logit moves along the horizontal axis. The gray line shows the larger of the two logits. The blue `logaddexp` curve stays close to that line and rises to about 3.69 when the logits are equal. After subtracting the right graph's output from the foreground logit, use the **left graph** to read the exponential. At zero, `exp(0) = 1`. Negative inputs give values between 0 and 1.

For the middle location, the foreground logit is **3.0** and the background logit is **−1.4**. Follow the calculation from the inside out.

1. `np.logaddexp(bg, fg)` computes `log(exp(bg) + exp(fg))` for each pair, using a numerically stable method. Here it gives about **3.012**.
2. Subtract that result from foreground. Here, `3.0 - 3.012` is about **−0.012**.
3. `np.exp(...)` turns that into about **0.988**. The same calculation written as a fraction is `exp(fg) / (exp(bg) + exp(fg))`.

The two class scores **at one location** add up to 1. The foreground scores **across all 225 locations** can add up to much more than 1. That is how two different cars can each score close to 1 in the same crop. [NumPy code in NanoTrack](../nanotrack/tracker.py#L58)

### Step 4. Choose one box and show its score

NanoTrack makes a separate array called `rank` using the foreground scores, the size and aspect-ratio penalty, and a preference for the crop center. `i = np.argmax(rank)` returns the index with the highest rank. If `i` is 112, the viewer gets `scores[112]` as the **Target score**. The response alert can also look at `fg[112] - bg[112]`, the raw difference before softmax. [Selection and returned score](../nanotrack/tracker.py#L64)
