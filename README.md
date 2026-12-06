# incremental-visual-tracking

A face/object tracker based on Ross et al., *Incremental Learning for Robust Visual Tracking*: an incremental-PCA appearance model with a particle filter. Added here: a recovery step that remembers past appearances, so the tracker can find the target again after it turns away and the box shrinks. CS663 course project (team).

![Tracker on four test videos](docs/demo_grid.gif)

## How it works

1. **Start.** Pick the target with four clicks on the first frame.
2. **Track.** 600 affine-state particles (position, rotation, scale, shape). Each candidate is warped to a 32x32 grayscale patch and scored against the PCA appearance model (16 components, forgetting factor 0.95, updated every 5 accepted frames).
3. **Remember.** Good appearances are saved: a few early "anchors" plus recent checkpoints, each with a full copy of the PCA state.
4. **Recover.** If the box area drops below 35% of the starting area, learning is frozen and the tracker searches for a saved appearance, first near the last position and then over the whole frame after 8 lost frames. A match must also have enough image detail, so flat floor or wall patches are rejected.
5. **Resume.** After a consistent match, the matching PCA state is restored at the new location.

Three changes on top of the base tracker (all in `ivt_tracker.py`): blurring before shrinking a large box to 32x32, size noise proportional to box size, and ranking recovery candidates by correlation. The full list of things tried and rejected is in [Experiments](#experiments).

## Results

Share of frames on target, per start box (tight / medium / loose), 3 seeds each, over the 6 test videos. "On target" means the box centre is near a reference track that was checked by eye. These are not hand labels. Data: `docs/`, scripts: `experiments/`.

| Start box | Mean % of frames on target |
|---|---|
| tight | 92.2 |
| medium | 87.4 |
| loose | 65.6 |
| **overall** | **81.7** |

![On target by start box](docs/fig_baseline_by_box.png)

- The start box matters more than any code change. A loose box often lets the box grow or slide instead of shrinking, so recovery never triggers.
- Ranking candidates by correlation cut wrong switch-backs from 129 of 212 to 6 of 78 on test1-4, with the overall on-target share about the same (see `docs/fig_ranking_change.png`).

## Experiments

| Change | Result | Decision |
|---|---|---|
| Blur before shrinking to 32x32 | Test6 (van) rose from about 37% to 100% (early comparison) | Kept |
| Size noise proportional to box size | Together with the blur, mean rose from about 80% to 87% (early comparison) | Kept |
| Rank candidates by correlation | Far fewer wrong switch-backs; test2 with a tight box fell from 99% to 91% | Kept |
| Position-relative motion noise | Lost the jar in test1 | Rejected |
| Lower rotation / aspect / skew noise, skew off, larger position steps | No improvement | Rejected |
| Brightness/contrast normalisation of patches | No improvement | Rejected |
| 1-pixel blur on every sampled patch | Test4 better, tests 2 and 6 much worse (mean 88% to 72%) | Rejected |
| The paper's squared within-subspace term | Tests 3, 4 up, test6 100% to 61% | Reverted |
| Recovery trigger relative to the newest checkpoint | Mean 84% vs 88% | Rejected |
| Correlation for both ranking and confidence | 81.4% vs 83.5% | Rejected |
