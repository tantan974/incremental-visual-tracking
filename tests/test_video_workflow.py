"""Four-click selection and actual encoded-video export checks (no GUI opened)."""

from contextlib import ExitStack
import csv
import json
import sys
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np


def load_workflow():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import ivt_tracker
    return vars(ivt_tracker)


API = load_workflow()
TrackerConfig = API["TrackerConfig"]
bbox_from_four_points = API["bbox_from_four_points"]
select_bbox_from_video = API["select_bbox_from_video"]
annotate_tracking_frame = API["annotate_tracking_frame"]
track_and_save_video = API["track_and_save_video"]


def make_video(path, count=6):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 12., (80, 64))
    if not writer.isOpened():
        raise RuntimeError("The test video encoder is unavailable.")
    y, x = np.indices((16, 16))
    try:
        for index in range(count):
            frame = np.zeros((64, 80, 3), dtype=np.uint8)
            texture = (80 + x + 2 * y + 15 * ((x // 4 + y // 4) % 2) + index).astype(np.uint8)
            frame[18:34, 20:36] = texture[:, :, None]
            writer.write(frame)
    finally:
        writer.release()


def decode_video(path):
    capture = cv2.VideoCapture(str(path))
    frames = []
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        capture.release()
    return frames, fps


class VideoWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.config = TrackerConfig(
            patch_shape=(8, 8), num_particles=8, batch_size=2,
            max_components=3, motion_std=(0.,) * 6,
        )
        self.bbox = (19.5, 17.5, 16., 16.)

    def test_four_points_can_be_in_any_order(self):
        points = np.array([[50, 60], [20, 30], [20, 60], [50, 30]])
        self.assertEqual(bbox_from_four_points(points, (100, 120, 3)), (20., 30., 30., 30.))

    def test_invalid_point_selections_are_rejected(self):
        for points in [
            [[0, 0], [1, 1], [2, 2]],
            [[1, 1], [1, 1], [3, 4], [3, 1]],
            [[1, 1], [1, 2], [1, 3], [1, 4]],
            [[-1, 1], [2, 1], [2, 3], [1, 3]],
            [[1, 1], [200, 1], [2, 3], [1, 3]],
            [[1, 1], [2, 1], [2, np.nan], [1, 3]],
        ]:
            with self.assertRaises(ValueError):
                bbox_from_four_points(points, (100, 120, 3))

    def mock_window(self, stack, events):
        frame = np.zeros((96, 160, 3), dtype=np.uint8)
        stack.enter_context(patch.dict(os.environ, {"DISPLAY": ":mock"}))
        stack.enter_context(patch.dict(API, {"read_first_video_frame": lambda _: (frame, 30.)}))
        callback = []
        stack.enter_context(patch.object(cv2, "namedWindow"))
        stack.enter_context(patch.object(cv2, "imshow"))
        stack.enter_context(patch.object(cv2, "getWindowProperty", return_value=1))
        destroyed = stack.enter_context(patch.object(cv2, "destroyWindow"))
        stack.enter_context(patch.object(cv2, "setMouseCallback", side_effect=lambda _, fn: callback.append(fn)))
        event_iterator = iter(events)

        def wait_key(_):
            event, x, y, key = next(event_iterator)
            if event is not None:
                callback[0](event, x, y, 0, None)
            return key

        stack.enter_context(patch.object(cv2, "waitKey", side_effect=wait_key))
        return destroyed

    def test_click_coordinates_are_mapped_back_from_resized_preview(self):
        events = [(cv2.EVENT_LBUTTONDOWN, x, y, -1)
                  for x, y in [(10, 10), (30, 10), (30, 30), (10, 30)]]
        with ExitStack() as stack:
            destroyed = self.mock_window(stack, events)
            bbox, points = select_bbox_from_video("mock.mp4", max_display_size=(80, 48))
            self.assertEqual(bbox, (20., 20., 40., 40.))
            np.testing.assert_allclose(points, [[20, 20], [60, 20], [60, 60], [20, 60]])
            destroyed.assert_called_once()

    def test_escape_cancels_and_closes_selection_window(self):
        with ExitStack() as stack:
            destroyed = self.mock_window(stack, [(None, 0, 0, 27)])
            with self.assertRaisesRegex(RuntimeError, "cancelled"):
                select_bbox_from_video("mock.mp4")
            destroyed.assert_called_once()

    def test_annotation_draws_a_box_without_mutating_the_source(self):
        frame = np.zeros((64, 80, 3), dtype=np.uint8)
        result = API["TrackingResult"](
            0, np.array([30., 40., 0., 20., 1., 0.]),
            np.array([[20., 30.], [40., 30.], [40., 50.], [20., 50.]]), None, 0,
        )
        annotated = annotate_tracking_frame(frame, result)
        self.assertTrue(np.all(frame == 0))
        self.assertFalse(np.shares_memory(frame, annotated))
        np.testing.assert_array_equal(annotated[40, 20], [0, 255, 0])

    def test_export_saves_all_boxed_frames_and_a_decodable_video(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.mp4"
            make_video(source)
            saved = track_and_save_video(
                source, self.bbox, self.config, root / "output", progress_every=0
            )
            self.assertEqual(len(saved.results), 6)
            self.assertTrue(saved.video_path.is_file())
            self.assertTrue(saved.video_path.is_relative_to(root / "output"))
            jpeg_paths = sorted(saved.frames_directory.glob("frame_*.jpg"))
            self.assertEqual(len(jpeg_paths), 6)
            self.assertEqual(jpeg_paths[0].name, "frame_000000.jpg")
            self.assertEqual(jpeg_paths[-1].name, "frame_000005.jpg")
            frames, fps = decode_video(saved.video_path)
            self.assertEqual(len(frames), 6)
            self.assertEqual(frames[0].shape, (64, 80, 3))
            self.assertAlmostEqual(fps, 12., places=2)
            self.assertTrue(saved.diagnostics_path.is_file())
            with saved.diagnostics_path.open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 6)
            self.assertEqual(rows[0]['status'], 'tracking')
            self.assertIn('snapshot_id', rows[0])
            self.assertIn('confidence', rows[0])
            first_jpeg = cv2.imread(str(jpeg_paths[0])).astype(int)
            # Check the left box edge, away from the frame-number label.
            edge = first_jpeg[26:32, 18:23]
            green = (edge[:, :, 1] - edge[:, :, 0] > 60) & (edge[:, :, 1] - edge[:, :, 2] > 60)
            self.assertTrue(green.any())

    def test_recovery_status_and_confidence_are_saved_with_the_video(self):
        from dataclasses import replace

        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'input.mp4'
            make_video(source)
            config = replace(self.config, enable_recovery=True)
            saved = track_and_save_video(source, self.bbox, config, root / 'output', progress_every=0)
            with saved.diagnostics_path.open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 6)
            self.assertTrue(all(row['status'] == 'tracking' for row in rows))
            self.assertTrue(all(float(row['confidence']) > 0 for row in rows))
            self.assertGreater(int(rows[-1]['memory_size']), 1)

    def test_frame_limit_and_repeated_exports_get_separate_folders(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.mp4"
            make_video(source)
            first = track_and_save_video(source, self.bbox, self.config, root / "output", max_frames=3, progress_every=0)
            second = track_and_save_video(source, self.bbox, self.config, root / "output", max_frames=2, save_frames=False, progress_every=0)
            self.assertNotEqual(first.video_path.parent, second.video_path.parent)
            self.assertEqual(len(decode_video(first.video_path)[0]), 3)
            self.assertEqual(len(decode_video(second.video_path)[0]), 2)
            self.assertEqual(len(list(first.frames_directory.glob("*.jpg"))), 3)
            self.assertIsNone(second.frames_directory)
            self.assertFalse((second.video_path.parent / "frames").exists())

    def test_odd_video_dimensions_are_padded_without_dropping_pixels(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            frame = np.zeros((65, 81, 3), dtype=np.uint8)
            frame[18:34, 20:36] = 100
            with patch.dict(API, {
                "read_first_video_frame": lambda _: (frame, 12.),
                "iter_video_frames": lambda *args, **kwargs: (frame.copy() for _ in range(2)),
            }):
                saved = track_and_save_video("mock.mp4", self.bbox, self.config, root, progress_every=0)
            frames, _ = decode_video(saved.video_path)
            self.assertEqual(len(frames), 2)
            self.assertEqual(frames[0].shape, (66, 82, 3))
            first_jpeg = cv2.imread(str(saved.frames_directory / "frame_000000.jpg"))
            self.assertEqual(first_jpeg.shape, frame.shape)

    def test_invalid_export_inputs_fail_before_processing(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.mp4"
            make_video(source)
            with self.assertRaises(FileNotFoundError):
                track_and_save_video(root / "missing.mp4", self.bbox, self.config, root / "output")
            for limit in [0, -1, 1.5, True]:
                with self.assertRaises(ValueError):
                    track_and_save_video(source, self.bbox, self.config, root / "output", max_frames=limit)
            with self.assertRaises(ValueError):
                track_and_save_video(source, (1000., 1000., 10., 10.), self.config, root / "output")


if __name__ == "__main__":
    unittest.main()
