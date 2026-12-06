"""Summarise experiments/probes/matching_*.npz (see probe_matching.py).

Usage: python experiments/analyse_matching.py
For each method it reports, per video and per kind of frame:
  wins     frames where the true location outranks every other place
  true     accept value at the true location (10th percentile / median)
  other    highest accept value anywhere else (median / 90th percentile)
and, pooled over all videos, what one fixed threshold could do:
  the threshold that still accepts 90% of true locations, and how often some OTHER
  place in the same frame would also pass it (false accepts).
"""
import glob
import re

import numpy as np

from common import BOX_SCALES, HERE, VIDEOS


def load():
    data = {}
    for path in sorted(glob.glob(str(HERE / "probes" / "matching_*.npz"))):
        video, box, seed = re.search(r"test(\d)_(\w+)_s(\d)", path).groups()
        loaded = np.load(path)
        data[(int(video), box, int(seed))] = loaded["rows"]
        methods = [str(m) for m in loaded["methods"]]
    return data, methods


def auc(positive, negative):
    """Chance that a true location's value is above an other-place value."""
    order = np.argsort(np.concatenate((positive, negative)), kind="mergesort")
    ranks = np.empty(len(order)); ranks[order] = np.arange(1, len(order) + 1)
    return (ranks[:len(positive)].sum() - len(positive) * (len(positive) + 1) / 2) / (len(positive) * len(negative))


def main() -> None:
    data, methods = load()
    for kind, flag in (("search frames (baseline was in matching mode, target visible)", 1), ("normal tracking frames (control)", 0)):
        print(f"\n=== {kind} ===")
        for video in VIDEOS:
            rows = [r[r[:, 1] == flag] for (v, _, _), r in data.items() if v == video and len(r)]
            rows = np.vstack(rows) if rows else np.zeros((0, 3 + 5 * len(methods)))
            if not len(rows):
                continue
            print(f"test{video}: {len(rows)} frames")
            for i, method in enumerate(methods):
                c = 3 + 5 * i
                true, other = rows[:, c + 2], rows[:, c + 4]
                print(f"   {method:9s} wins {np.mean(rows[:, c] > rows[:, c + 1]) * 100:3.0f}%   true {np.percentile(true, 10):5.2f} / {np.median(true):5.2f}"
                      f"   other {np.median(other):5.2f} / {np.percentile(other, 90):5.2f}")
    print("\n=== one fixed threshold for every video (all frames pooled; each video weighted equally) ===")
    everything = {v: np.vstack([r for (video, _, _), r in data.items() if video == v and len(r)]) for v in VIDEOS}
    for i, method in enumerate(methods):
        c = 3 + 5 * i
        weights = np.concatenate([np.full(len(r), 1 / len(r)) for r in everything.values()])
        true = np.concatenate([r[:, c + 2] for r in everything.values()])
        other = np.concatenate([r[:, c + 4] for r in everything.values()])
        order = np.argsort(true); cumulative = np.cumsum(weights[order]) / weights.sum()
        threshold = true[order][np.searchsorted(cumulative, 0.10)]
        per_video = "  ".join(f"t{v}:{np.mean(r[:, c + 4] >= threshold) * 100:.0f}%" for v, r in everything.items())
        accept = "  ".join(f"t{v}:{np.mean(r[:, c + 2] >= threshold) * 100:.0f}%" for v, r in everything.items())
        print(f"{method:9s} threshold {threshold:5.2f} accepts 90% of true locations overall (per video {accept})")
        print(f"{'':9s} frames where some other place also passes it: {per_video}   | AUC {auc(true, other):.3f}")
    print("\n=== by start box, search frames only: share of frames the true location wins ===")
    for box in BOX_SCALES:
        rows = [r[r[:, 1] == 1] for (_, b, _), r in data.items() if b == box and len(r)]
        rows = np.vstack(rows)
        print(f"{box:6s} ({len(rows)} frames)  " + "  ".join(f"{m}: {np.mean(rows[:, 3 + 5 * i] > rows[:, 4 + 5 * i]) * 100:.0f}%" for i, m in enumerate(methods)))


if __name__ == "__main__":
    main()
