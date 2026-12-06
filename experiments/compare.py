"""Side-by-side event summary of several variants. Usage: python experiments/compare.py VARIANT [VARIANT ...] [-- VIDEO ...]

Per video and start box (3 seeds): share of scored frames with the box centre on the
target, share spent tracking the wrong thing (drift), switches back that landed on the
target, and for test2 the share of target-absent frames wrongly spent in tracking mode.
"""
import sys

import numpy as np

from common import BOX_SCALES, SEEDS, VIDEOS, load_run
from events import analyse


def main() -> None:
    args = sys.argv[1:]
    variants = args[:args.index("--")] if "--" in args else args
    videos = [int(v) for v in args[args.index("--") + 1:]] if "--" in args else list(VIDEOS)
    totals = {v: [] for v in variants}
    for video in videos:
        print(f"\ntest{video}")
        for box in BOX_SCALES:
            for variant in variants:
                runs = [load_run(variant, video, box, seed) for seed in SEEDS]
                if any(r is None for r in runs):
                    continue
                rows = [analyse(r, video) for r in runs]
                per = lambda key: "/".join(f"{r[key] * 100:.0f}" for r in rows)
                s = lambda key: sum(r[key] for r in rows)
                totals[variant] += [r["centre"] for r in rows]
                line = (f"  {box:6s} {variant:6s} on target {np.mean([r['centre'] for r in rows]) * 100:3.0f}% ({per('centre'):>11s})"
                        f"  drift {per('drift'):>8s}%  1->2 {s('into'):3d}  2->1 landed {s('back_on_target'):3d}/{s('back_judged'):3d}"
                        f"  ping-pong {s('pingpong'):3d}  time in matching {per('matching'):>8s}%")
                if not np.isnan(rows[0]["absent_locked"]):
                    line += f"  absent-but-tracking {per('absent_locked')}%"
                print(line)
    print("\nMean on target over everything listed: " + "   ".join(f"{v}: {np.mean(x) * 100:.1f}% (worst run {min(x) * 100:.0f}%)" for v, x in totals.items() if x))


if __name__ == "__main__":
    main()
