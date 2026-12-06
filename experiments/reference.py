"""Reference tracks: baseline runs that were checked by eye to be on the target.

These are not hand labels. Each is one baseline run (experiments/runs/base) that stays on
the target, verified on a contact sheet and a zoomed dense view (experiments/sheets).
`valid` marks the frames where the reference can be trusted; other frames are not scored.

A run is compared with the reference by POSITION and by RELATIVE SIZE:
  centre ok: box centre within half a reference box size of the reference centre
  size ok:   (area / own starting area) is within x0.5..x2 of the reference's
Relative size is used because runs start from tight, medium and loose boxes on purpose.
"""
from __future__ import annotations

import numpy as np

from common import area, load_run

# video: (box, seed, rule for valid frames, note)
REFERENCE = {
    1: ("medium", 1, "tracking", "jar; on target in every sampled frame"),
    2: ("tight", 0, "tracking", "Chaplin's face; lost (correctly) while he is turned away"),
    3: ("medium", 1, (0, 191), "Bolt's head; verified to frame 191, camera cut afterwards"),
    4: ("tight", 1, "tracking", "face; frames ~450-515 are unscored (reference box was frozen there)"),
    5: ("tight", 0, "all", "night car; on target to the end"),
    6: ("medium", 0, "all", "van; on target to the end, box slightly wider than the van"),
}
# Spans where the target is not visible at all (test2: Chaplin facing away), trimmed by
# 10 frames at each end. A tracker should be in matching mode here and must not lock on.
ABSENT_MARGIN = 10


def reference(video: int):
    """Return (states, relative_area, valid, absent) arrays with one entry per frame."""
    box, seed, rule, _ = REFERENCE[video]
    run = load_run("base", video, box, seed)
    est, status = run["est"], run["status"].astype(str)
    relative = area(est) / float(run["start_area"])
    absent = np.zeros(len(est), bool)
    if rule == "tracking":
        valid = status == "tracking"
    elif rule == "all":
        valid = np.ones(len(est), bool)
    else:
        valid = np.zeros(len(est), bool)
        valid[rule[0]:rule[1] + 1] = True
    if video == 2:
        gone = status != "tracking"
        edges = np.flatnonzero(np.diff(np.concatenate(([0], gone.astype(int), [0]))))
        for start, stop in zip(edges[::2], edges[1::2]):
            absent[start + ABSENT_MARGIN:max(start + ABSENT_MARGIN, stop - ABSENT_MARGIN)] = True
    return est, relative, valid, absent


def compare(run, video: int):
    """Per-frame booleans for one run: (centre_ok, size_ok, valid, absent)."""
    ref, ref_relative, valid, absent = reference(video)
    est = run["est"]
    n = min(len(est), len(ref))
    size = np.sqrt(area(ref[:n]))
    centre_ok = np.linalg.norm(est[:n, :2] - ref[:n, :2], axis=1) <= 0.5 * size
    ratio = (area(est[:n]) / float(run["start_area"])) / ref_relative[:n]
    size_ok = (ratio > 0.5) & (ratio < 2.0)
    return centre_ok, size_ok, valid[:n], absent[:n]
