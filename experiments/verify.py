"""Zoomed, dense view of ONE run, for checking by eye whether the box is on the target.

Usage: python experiments/verify.py VARIANT VIDEO BOX SEED [COUNT] [FIRST] [LAST]
Shows COUNT evenly spaced frames (default 40) between FIRST and LAST, each cropped to a
window around the box so small targets are visible. Box colour = status, as in sheet.py.
Writes experiments/sheets/verify_<VARIANT>_test<V>_<box>_s<seed>.jpg.
"""
import sys

import cv2
import numpy as np

from common import SHEETS, corners, load_run
from sheet import COLOURS, read_frames


def main() -> None:
    variant, video, box, seed = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
    count = int(sys.argv[5]) if len(sys.argv) > 5 else 40
    run = load_run(variant, video, box, seed)
    est, status = run["est"], run["status"].astype(str)
    first = int(sys.argv[6]) if len(sys.argv) > 6 else 0
    last = int(sys.argv[7]) if len(sys.argv) > 7 else len(est) - 1
    wanted = sorted({int(x) for x in np.linspace(first, last, count)})
    frames = read_frames(video, wanted)
    tile, tiles = 160, []
    for k in wanted:
        frame = frames[k].copy()
        height, width = frame.shape[:2]
        points = corners(est[k])
        colour = COLOURS.get(status[k], (255, 0, 255))
        cv2.polylines(frame, [np.rint(points).astype(np.int32)], True, colour, 1, cv2.LINE_AA)
        half = max(48.0, 1.6 * max(est[k][3], est[k][3] * est[k][4]))
        cx, cy = est[k][:2]
        x0, x1 = int(max(0, cx - half)), int(min(width, cx + half))
        y0, y1 = int(max(0, cy - half)), int(min(height, cy + half))
        crop = frame[y0:y1, x0:x1]
        canvas = np.zeros((tile, tile, 3), np.uint8)
        if crop.size:
            scale = tile / max(crop.shape[:2])
            small = cv2.resize(crop, (max(1, int(crop.shape[1] * scale)), max(1, int(crop.shape[0] * scale))), interpolation=cv2.INTER_LINEAR)
            canvas[:small.shape[0], :small.shape[1]] = small
        cv2.putText(canvas, str(k), (3, 13), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1)
        tiles.append(canvas)
    per_row = 10
    while len(tiles) % per_row:
        tiles.append(np.zeros((tile, tile, 3), np.uint8))
    SHEETS.mkdir(exist_ok=True)
    path = SHEETS / f"verify_{variant}_test{video}_{box}_s{seed}.jpg"
    cv2.imwrite(str(path), np.vstack([np.hstack(tiles[i:i + per_row]) for i in range(0, len(tiles), per_row)]), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(path)


if __name__ == "__main__":
    main()
