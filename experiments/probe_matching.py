"""Plan step 4, offline: is it better to match against stored PCA states or stored crops?

Usage: python experiments/probe_matching.py VIDEO BOX SEED [MAX_FRAMES]
Replays one baseline run exactly (it never touches the tracker's random numbers or state).
On frames where the target is visible at a known place (reference valid), it asks each
matching method the question the switch-back has to answer:

    does the TRUE location score higher than every OTHER place in the frame?

Candidates on such a frame:
  true         the reference location, with a small search in position and size
               (the reference is not pixel exact), best one kept
  distractors  a grid of same-shaped boxes over the whole frame that do not overlap the target
Methods (all use the same saved checkpoints the tracker has at that moment):
  pca       what the code does now: Gaussian fit to each checkpoint's PCA state
            (rank by its log score, accept by its confidence)
  ncc_mean  normalised cross-correlation with each checkpoint's mean image
  ncc_crop  normalised cross-correlation with the actual crop at the time of saving
  ssd_crop  exp(-mean squared difference / 2 / noise variance) with that crop
Frames are of two kinds: 'search' (the baseline run was in matching mode there; every
2nd one is probed) and 'normal' (it was tracking; every 25th is probed, as a control).
Writes experiments/probes/matching_test<V>_<box>_s<seed>.npz.
"""
import sys
import time

import numpy as np

from common import HERE, area, load_run, load_tracker, run_name, start_box, video_path
from reference import REFERENCE, reference

METHODS = ("pca", "ncc_mean", "ncc_crop", "ssd_crop")
SHIFTS = np.linspace(-0.15, 0.15, 5)
SCALES = (0.85, 1.0, 1.15)
MAX_DISTRACTORS = 1500


def ncc(patches: np.ndarray, templates: np.ndarray) -> np.ndarray:
    """Best normalised cross-correlation of each patch column with any template column."""
    p = patches - patches.mean(axis=0)
    t = templates - templates.mean(axis=0)
    p_norm, t_norm = np.linalg.norm(p, axis=0), np.linalg.norm(t, axis=0)
    values = (p.T @ t) / (np.maximum(p_norm, 1e-9)[:, None] * np.maximum(t_norm, 1e-9)[None, :])
    values[p_norm < 1e-6] = -1.0
    return values.max(axis=1)


def main() -> None:
    video, box, seed = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    max_frames = int(sys.argv[4]) if len(sys.argv) > 4 else None
    ns = load_tracker()
    config = ns["TrackerConfig"](enable_recovery=True, seed=seed)
    saved = load_run("base", video, box, seed)
    status = saved["status"].astype(str)
    ref, _, valid, _ = reference(video)
    ref_run = load_run("base", video, REFERENCE[video][0], REFERENCE[video][1])
    size_factor = np.sqrt(float(saved["start_area"]) / float(ref_run["start_area"]))  # this run's box tightness

    rng = np.random.default_rng(config.seed)
    frames = iter(ns["iter_video_frames"](video_path(video), max_frames=max_frames))
    first = ns["preprocess_frame"](next(frames))
    tracker = ns["initialize_tracker"](first, start_box(video, box), config)
    shape = config.patch_shape
    crops = {s.checkpoint_id: ns["warp_patch"](first, s.reference_state, shape).ravel() for s in tracker.memory}

    def patches_for(gray, states):
        columns, kept = [], []
        for i, state in enumerate(states):
            patch = ns["warp_patch"](gray, state, shape)
            if patch is not None:
                columns.append(patch.ravel()); kept.append(i)
        return (np.column_stack(columns) if columns else np.zeros((shape[0] * shape[1], 0))), np.array(kept, int)

    def score_all(patches):
        """Return {method: (rank score, accept value)} for each patch column."""
        usable = ns["usable_appearance_snapshots"](tracker, config)
        log_score, confidence, _ = ns["match_appearance_memory"](patches, tracker, config)
        informative = np.array([ns["information_is_sufficient"](ns["patch_information"](p.reshape(shape)), tracker.initial_information, config)
                                for p in patches.T], dtype=bool)
        out = {"pca": (log_score, np.where(np.isfinite(log_score), confidence, 0.0))}
        if usable and patches.shape[1]:
            means = np.column_stack([s.appearance.mean for s in usable])
            stored = np.column_stack([crops[s.checkpoint_id] for s in usable])
            ncc_mean, ncc_crop = ncc(patches, means), ncc(patches, stored)
            difference = ((patches[:, :, None] - stored[:, None, :]) ** 2).mean(axis=0)
            ssd = np.exp(-0.5 * difference / config.noise_variance).max(axis=1)
            for name, values in (("ncc_mean", ncc_mean), ("ncc_crop", ncc_crop), ("ssd_crop", ssd)):
                values = np.where(informative, values, -1.0)  # same information gate as the current method
                out[name] = (values, values)
        else:
            for name in METHODS[1:]:
                out[name] = (np.full(patches.shape[1], -1.0), np.full(patches.shape[1], -1.0))
        return out

    rows, searching, started = [], 0, time.time()
    for k, frame in enumerate(frames, start=1):
        if k >= len(status):
            break
        gray = ns["preprocess_frame"](frame)
        search = status[k] != "tracking"
        if valid[k] and ((search and (searching := searching + 1) % 2 == 1) or (not search and k % 25 == 0)):
            true = ref[k].copy(); true[3] *= size_factor
            width, height = true[3], true[3] * true[4]
            jitter = []
            for scale in SCALES:
                for dx in SHIFTS:
                    for dy in SHIFTS:
                        state = true.copy(); state[3] *= scale; state[0] += dx * width; state[1] += dy * height
                        jitter.append(state)
            frame_height, frame_width = gray.shape
            stride = max(4.0, 0.25 * min(width, height))
            while (frame_width / stride) * (frame_height / stride) > MAX_DISTRACTORS:
                stride *= 1.15
            grid = []
            for cy in np.arange(height / 2 + 1, frame_height - height / 2 - 1, stride):
                for cx in np.arange(width / 2 + 1, frame_width - width / 2 - 1, stride):
                    if abs(cx - true[0]) >= width or abs(cy - true[1]) >= height:  # no overlap with the target box
                        state = true.copy(); state[0], state[1] = cx, cy
                        grid.append(state)
            true_patches, _ = patches_for(gray, jitter)
            grid_patches, _ = patches_for(gray, grid)
            if true_patches.shape[1] and grid_patches.shape[1]:
                t, d = score_all(true_patches), score_all(grid_patches)
                row = [k, int(search), len(tracker.memory)]
                for method in METHODS:
                    best_true, best_other = int(np.argmax(t[method][0])), int(np.argmax(d[method][0]))
                    row += [t[method][0][best_true], d[method][0][best_other],      # rank scores
                            t[method][1][best_true], d[method][1][best_other],      # accept value of each side's pick
                            float(np.max(d[method][1]))]                            # highest accept value anywhere else
                rows.append(row)
        ns["track_frame"](gray, tracker, k, config, rng)
        for snapshot in tracker.memory:  # remember the actual crop of every new checkpoint
            if snapshot.checkpoint_id not in crops:
                crop = ns["warp_patch"](gray, snapshot.reference_state, shape)
                crops[snapshot.checkpoint_id] = (snapshot.appearance.mean if crop is None else crop.ravel()).copy()

    out = HERE / "probes"
    out.mkdir(exist_ok=True)
    np.savez(out / f"matching_{run_name(video, box, seed)}.npz", rows=np.array(rows, dtype=float).reshape(-1, 3 + 5 * len(METHODS)),
             methods=np.array(METHODS))
    print(f"matching probe {run_name(video, box, seed)}: {len(rows)} frames probed, {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
