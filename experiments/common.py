"""Shared helpers for the experiment scripts. Nothing here changes the tracker.

The tracker is always the project's ivt_tracker.py, read as text and executed in
memory. Optional named text edits (experiments/fixes.py) are applied to that text
first, so a tested change is exactly the diff that would go into the file.
"""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
RUNS = HERE / "runs"
SHEETS = HERE / "sheets"
VIDEOS = range(1, 7)
SEEDS = (0, 1, 2)
# Each video is started from three boxes: the saved one, a tighter one and a looser one.
# Sizes are scaled about the box centre. 1.2 is about how loose a hand-drawn box was
# compared with the saved one on test4.
BOX_SCALES = {"tight": 0.9, "medium": 1.0, "loose": 1.2}


def load_tracker(fixes: str = "") -> dict:
    """Return the tracker's namespace; `fixes` is a string of keys from fixes.FIXES."""
    source = (PROJECT / "ivt_tracker.py").read_text()
    if fixes:
        sys.path.insert(0, str(HERE))
        import fixes as fix_module
        source = fix_module.apply(source, fixes)
    module = types.ModuleType(f"ivt_experiment_{fixes or 'base'}")
    sys.modules[module.__name__] = module  # dataclasses look their module up here
    exec(compile(source, "ivt_tracker.py", "exec"), module.__dict__)
    return module.__dict__


def video_path(video: int) -> Path:
    return PROJECT / "data" / f"test{video}.mp4"


def frame_size(video: int) -> tuple[int, int]:
    import cv2
    capture = cv2.VideoCapture(str(video_path(video)))
    size = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    capture.release()
    return size


def start_box(video: int, box: str) -> tuple[float, float, float, float]:
    """(left, top, width, height) for 'tight', 'medium' or 'loose', kept inside the frame."""
    left, top, width, height = json.loads((PROJECT / "data" / "boxes.json").read_text())[f"test{video}.mp4"]
    scale = BOX_SCALES[box]
    cx, cy = left + width / 2, top + height / 2
    width, height = width * scale, height * scale
    frame_width, frame_height = frame_size(video)
    left = min(max(cx - width / 2, 1.0), frame_width - 2.0 - width)
    top = min(max(cy - height / 2, 1.0), frame_height - 2.0 - height)
    return left, top, width, height


def run_name(video: int, box: str, seed: int) -> str:
    return f"test{video}_{box}_s{seed}"


def load_run(variant: str, video: int, box: str, seed: int):
    path = RUNS / variant / f"{run_name(video, box, seed)}.npz"
    return np.load(path, allow_pickle=True) if path.exists() else None


def corners(state) -> np.ndarray:
    """Image-space corners of an affine state (cx, cy, theta, scale, aspect, phi)."""
    cx, cy, theta, scale, aspect, phi = state
    rotation = lambda a: np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    matrix = scale * rotation(theta) @ rotation(phi) @ np.diag([1, aspect]) @ rotation(phi).T
    unit = np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]])
    return unit @ matrix.T + [cx, cy]


def area(states) -> np.ndarray:
    states = np.atleast_2d(states)
    return states[:, 3] ** 2 * states[:, 4]
