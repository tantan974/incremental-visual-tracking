"""Contact sheets: evenly spaced frames of one video with every run's box drawn on.

Usage: python experiments/sheet.py VARIANT VIDEO [COLUMNS]
One row per (box, seed) run. Box colour = status: green tracking, red lost,
yellow recovering, cyan recovered. Writes experiments/sheets/<VARIANT>_test<V>.jpg.
"""
import sys

import cv2
import numpy as np

from common import BOX_SCALES, SEEDS, SHEETS, corners, load_run, video_path

COLOURS = {"tracking": (0, 255, 0), "lost": (0, 0, 255), "recovering": (0, 255, 255), "recovered": (255, 255, 0)}


def read_frames(video: int, wanted: list[int]) -> dict[int, np.ndarray]:
    capture, found, index, remaining = cv2.VideoCapture(str(video_path(video))), {}, 0, set(wanted)
    while remaining:
        ok, frame = capture.read()
        if not ok:
            break
        if index in remaining:
            found[index] = frame
            remaining.discard(index)
        index += 1
    capture.release()
    return found


def main() -> None:
    variant, video = sys.argv[1], int(sys.argv[2])
    columns = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    total = int(cv2.VideoCapture(str(video_path(video))).get(cv2.CAP_PROP_FRAME_COUNT))
    wanted = [int(x) for x in np.linspace(0, total - 1, columns)]
    frames = read_frames(video, wanted)
    height, width = next(iter(frames.values())).shape[:2]
    tile_height = 150
    tile_width = int(width * tile_height / height)
    rows = []
    for box in BOX_SCALES:
        for seed in SEEDS:
            run = load_run(variant, video, box, seed)
            if run is None:
                continue
            tiles = []
            for k in wanted:
                frame = frames[k].copy()
                if k < len(run["est"]):
                    colour = COLOURS.get(str(run["status"][k]), (255, 0, 255))
                    cv2.polylines(frame, [np.rint(corners(run["est"][k])).astype(np.int32)], True, colour, max(2, width // 250), cv2.LINE_AA)
                frame = cv2.resize(frame, (tile_width, tile_height), interpolation=cv2.INTER_AREA)
                cv2.putText(frame, str(k), (3, 13), cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 255, 255), 1)
                tiles.append(frame)
            row = np.hstack(tiles)
            label = np.zeros((16, row.shape[1], 3), np.uint8)
            cv2.putText(label, f"{box} box, seed {seed}", (3, 12), cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 255, 255), 1)
            rows.append(np.vstack((label, row)))
    SHEETS.mkdir(exist_ok=True)
    path = SHEETS / f"{variant}_test{video}.jpg"
    cv2.imwrite(str(path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])
    print(path)


if __name__ == "__main__":
    main()
