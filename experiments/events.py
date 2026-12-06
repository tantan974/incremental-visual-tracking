"""Step 1 report: what the two modes did in each run, judged against the reference tracks.

Usage: python experiments/events.py VARIANT [VIDEO ...]
Mode 1 = PCA tracking (status 'tracking', or 'recovered' on the frame it switches back);
mode 2 = matching saved checkpoints (status 'lost' / 'recovering').

Per video and start box (3 seeds each) it prints:
  on target  frames with the box centre on the target (of the scored frames); in brackets
             the stricter figure that also needs the relative size to be right
  drift      frames in mode 1 with the centre OFF the target (tracking the wrong thing)
  1->2       switches into matching: total, and how many happened while still on target
  2->1       switches back: total, how many landed on the target, and how many were
             followed by a switch into matching again within 5 frames (ping-pong)
  absent     (test2 only) share of target-absent frames spent wrongly in mode 1
  queue      checkpoints saved: total; saved with the box under 60% of its STARTING area;
             saved with the box under 60% of the TRUE size at that moment; saved off target
"""
import sys

import numpy as np

from common import BOX_SCALES, SEEDS, VIDEOS, load_run
from reference import REFERENCE, compare, reference

SMALL = 0.6  # a checkpoint saved below this fraction of the starting area counts as "shrunken"


def analyse(run, video: int) -> dict:
    centre_ok, size_ok, valid, absent = compare(run, video)
    n = len(centre_ok)
    status = run["status"].astype(str)[:n]
    tracking = (status == "tracking") | (status == "recovered")
    ratio = (run["est"][:n, 3] ** 2 * run["est"][:n, 4] / float(run["start_area"])) / reference(video)[1][:n]
    confidence = run["confidence"][:n]
    out = {
        "hit": float((centre_ok & size_ok)[valid].mean()),
        "centre": float(centre_ok[valid].mean()),
        "drift": float((tracking & ~centre_ok)[valid].mean()),
        "matching": float((~tracking).mean()),
        "absent_locked": float(tracking[absent].mean()) if absent.any() else np.nan,
    }
    # switches into matching: first frame of each non-tracking span
    into = np.flatnonzero(~tracking[1:] & tracking[:-1]) + 1
    on_target = [bool(centre_ok[max(k - 3, 0)]) for k in into if valid[max(k - 3, 0)]]
    out["into"], out["into_on_target"], out["into_judged"] = len(into), int(sum(on_target)), len(on_target)
    # switches back: frames with status 'recovered'; judged on the first scored frame within 10 frames
    back = np.flatnonzero(tracking[1:] & ~tracking[:-1]) + 1
    landed, back_confidence = [], []
    saved_frame = dict(zip(run["checkpoint_ids"].astype(int), run["checkpoints"]))
    for k in back:
        window = np.flatnonzero(valid[k:k + 10])
        if len(window):
            landed.append(bool(centre_ok[k + window[0]]))
            record = saved_frame.get(int(run["matched"][k]))
            back_confidence.append((float(confidence[k]), landed[-1], None if record is None else bool(record[2])))
    out["back"], out["back_on_target"], out["back_judged"] = len(back), int(sum(landed)), len(landed)
    out["pingpong"] = int(sum(any(abs(i - k) <= 5 and i > k for i in into) for k in back))
    out["back_confidence"] = back_confidence
    # the queue
    checkpoints = run["checkpoints"]  # [saved_at, area_ratio, is_anchor, left_at]
    saved_at = checkpoints[:, 0].astype(int)
    judged = [k for k in saved_at if k < n and valid[k]]
    out["saved"] = len(checkpoints)
    out["saved_small"] = int((checkpoints[:, 1] < SMALL).sum())
    out["saved_off_target"] = int(sum(not centre_ok[k] for k in judged))
    out["saved_shrunken"] = int(sum(ratio[k] < SMALL for k in judged))
    out["saved_judged"] = len(judged)
    out["smallest_saved"] = float(checkpoints[:, 1].min())
    return out


def main() -> None:
    variant = sys.argv[1]
    videos = [int(v) for v in sys.argv[2:]] or list(VIDEOS)
    all_back = []
    for video in videos:
        print(f"\ntest{video}  (reference: {REFERENCE[video][0]} box, seed {REFERENCE[video][1]}; {REFERENCE[video][3]})")
        for box in BOX_SCALES:
            rows = [analyse(load_run(variant, video, box, seed), video) for seed in SEEDS]
            s = lambda key: sum(r[key] for r in rows)
            per = lambda key: "/".join(f"{r[key] * 100:.0f}" for r in rows)
            line = (f"  {box:6s} on target {np.mean([r['centre'] for r in rows]) * 100:3.0f}% ({per('centre')}; with size {per('hit')})"
                    f"  drift {per('drift')}%"
                    f"  1->2: {s('into')} ({s('into_on_target')} of {s('into_judged')} judged were still on target)"
                    f"  2->1: {s('back')} ({s('back_on_target')} of {s('back_judged')} judged landed on target, {s('pingpong')} ping-pong)")
            if not np.isnan(rows[0]["absent_locked"]):
                line += f"  absent-but-tracking {per('absent_locked')}%"
            print(line)
            print(f"         queue: {s('saved')} saved, {s('saved_small')} under {SMALL:.0%} of start size "
                  f"(smallest {min(r['smallest_saved'] for r in rows):.2f}), "
                  f"{s('saved_shrunken')} under {SMALL:.0%} of the true size, {s('saved_off_target')} off target (of {s('saved_judged')} judged)")
            for r in rows:
                all_back += [(video, box, c, ok, anchor) for c, ok, anchor in r["back_confidence"]]
    if all_back:
        fmt = lambda values: "none" if not values else f"n={len(values)}, min {min(values):.2f}, median {np.median(values):.2f}, max {max(values):.2f}"
        print("\nConfidence at the switch back (2->1), and which kind of checkpoint it matched:")
        for video in videos:
            right = [c for v, _, c, ok, _ in all_back if ok and v == video]
            wrong = [c for v, _, c, ok, _ in all_back if not ok and v == video]
            if right or wrong:
                anchors = [a for v, _, _, ok, a in all_back if not ok and v == video and a is not None]
                extra = f"   wrong ones matched a permanent (first-frames) checkpoint: {sum(anchors)} of {len(anchors)}" if anchors else ""
                print(f"  test{video}: on target: {fmt(right)}   elsewhere: {fmt(wrong)}{extra}")


if __name__ == "__main__":
    main()
