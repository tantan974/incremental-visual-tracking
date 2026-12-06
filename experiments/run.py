"""Run the tracker on one test video and log what both modes do. No behaviour change.

Usage: python experiments/run.py VIDEO BOX SEED [VARIANT] [MAX_FRAMES]
  VIDEO 1-6, BOX tight|medium|loose, SEED integer.
  VARIANT is 'base' (the project code as it is) or 'fix-<keys>' (keys from fixes.py).
Writes experiments/runs/<VARIANT>/test<V>_<box>_s<seed>.npz with, per frame:
  est (6), status, confidence, matched checkpoint, memory size, mode
and the checkpoint log: for every checkpoint ever saved, when it was saved, the box
area then (as a fraction of the starting area), whether it is permanent, and the
frame it left the queue (-1 if it never left).

The loop below is run_tracker() from ivt_tracker.py, written out so the tracker
object can be inspected between frames. It draws the same random numbers.
"""
import sys
import time

import numpy as np

from common import RUNS, area, load_tracker, run_name, start_box, video_path


def main() -> None:
    video, box, seed = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    variant = sys.argv[4] if len(sys.argv) > 4 else "base"
    max_frames = int(sys.argv[5]) if len(sys.argv) > 5 else None
    ns = load_tracker("" if variant == "base" else variant.removeprefix("fix-"))
    config = ns["TrackerConfig"](enable_recovery=True, seed=seed)
    bbox = start_box(video, box)

    rng = np.random.default_rng(config.seed)
    frames = iter(ns["iter_video_frames"](video_path(video), max_frames=max_frames))
    tracker = ns["initialize_tracker"](ns["preprocess_frame"](next(frames)), bbox, config)
    start_area = float(area(tracker.initial_state)[0])

    est, status, confidence, matched, memory_size, mode = [tracker.estimate.copy()], ["tracking"], [1.0], [-1], [len(tracker.memory)], ["tracking"]
    checkpoints: dict[int, list] = {}  # id -> [saved_at, area_ratio, is_anchor, left_at]

    def note_memory(frame: int) -> None:
        present = {s.checkpoint_id for s in tracker.memory}
        for snapshot in tracker.memory:
            if snapshot.checkpoint_id not in checkpoints:
                ratio = float(area(snapshot.reference_state)[0]) / start_area
                checkpoints[snapshot.checkpoint_id] = [snapshot.frame_index, ratio, int(snapshot.is_anchor), -1]
        for key, record in checkpoints.items():
            if key not in present and record[3] == -1:
                record[3] = frame

    note_memory(0)
    started, error = time.time(), ""
    try:
        for index, frame in enumerate(frames, start=1):
            result = ns["track_frame"](ns["preprocess_frame"](frame), tracker, index, config, rng)
            est.append(result.estimate.copy()); status.append(result.status)
            confidence.append(np.nan if result.confidence is None else result.confidence)
            matched.append(-1 if result.matched_snapshot_id is None else result.matched_snapshot_id)
            memory_size.append(result.memory_size); mode.append(tracker.mode)
            note_memory(index)
    except Exception as exception:  # a crash is part of the result
        error = f"{type(exception).__name__}: {exception}"

    out = RUNS / variant
    out.mkdir(parents=True, exist_ok=True)
    ids = sorted(checkpoints)
    np.savez(
        out / f"{run_name(video, box, seed)}.npz",
        est=np.array(est), status=np.array(status), confidence=np.array(confidence),
        matched=np.array(matched), memory_size=np.array(memory_size), mode=np.array(mode),
        checkpoint_ids=np.array(ids), checkpoints=np.array([checkpoints[i] for i in ids], dtype=float).reshape(-1, 4),
        bbox=np.array(bbox), start_area=start_area, seconds=time.time() - started, error=error,
    )
    print(f"{variant} {run_name(video, box, seed)}: {len(est)} frames, {time.time() - started:.0f}s {error}")


if __name__ == "__main__":
    main()
