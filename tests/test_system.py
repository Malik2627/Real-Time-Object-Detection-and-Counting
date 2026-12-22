"""
tests/test_system.py
--------------------
Lightweight, beginner-friendly automated tests using Python's built-in
unittest module (no extra dependencies required).

Covers:
- Object counting (single class, mixed classes, empty results, total count)
- Configuration and model path handling
- Invalid, missing, and corrupted video handling
- Webcam unavailable, disconnect, natural video end, and user stop handling
- YOLO prediction error handling
- Aspect-ratio-preserving frame resizing

Run from the project folder with:
    .\\.venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""

import os
import queue
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

# Allow importing project modules regardless of where the test is run from
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from counter import ObjectCounter
from detector import ObjectDetector
from gui import VideoDetectionWorker, resize_with_aspect_ratio


class FakeCapture:
    """Simple mock replacement for cv2.VideoCapture."""

    def __init__(self, opened=True, frames=None, fps=30.0):
        self._opened = opened
        self._frames = list(frames or [])
        self._fps = fps
        self.released = False

    def isOpened(self):
        return self._opened

    def set(self, *_args):
        return True

    def get(self, *_args):
        return self._fps

    def read(self):
        if self._frames:
            return True, self._frames.pop(0)
        return False, None

    def release(self):
        self.released = True


def _drain_queue(q):
    """Collect all items currently inside a queue."""
    items = []
    while True:
        try:
            items.append(q.get_nowait())
        except queue.Empty:
            return items


def _make_mock_detector(detections=None):
    """Create a lightweight fake ObjectDetector for fast unit tests."""
    det = MagicMock()
    det.detect_objects.return_value = detections if detections is not None else []
    det.draw_detections.side_effect = lambda frame, _dets: frame.copy()
    return det


class TestObjectCounter(unittest.TestCase):
    """Tests for per-frame object counting in counter.py."""

    def setUp(self):
        self.counter = ObjectCounter()

    def test_empty_detection_list(self):
        counts = self.counter.count_objects([])
        self.assertEqual(counts, {})
        self.assertEqual(self.counter.get_total_count(counts), 0)
        self.assertEqual(self.counter.last_total, 0)

    def test_none_detection_list(self):
        counts = self.counter.count_objects(None)
        self.assertEqual(counts, {})
        self.assertEqual(self.counter.get_total_count(counts), 0)

    def test_single_class_multiple_objects(self):
        detections = [
            {"class_name": "person"},
            {"class_name": "person"},
            {"class_name": "person"},
        ]
        counts = self.counter.count_objects(detections)
        self.assertEqual(counts, {"person": 3})
        self.assertEqual(self.counter.get_total_count(counts), 3)

    def test_mixed_class_counts_and_total(self):
        detections = [
            {"class_name": "person"},
            {"class_name": "bottle"},
            {"class_name": "person"},
            {"class_name": "cell phone"},
            {"class_name": "laptop"},
            {"class_name": "bottle"},
            {"class_name": "person"},
        ]
        counts = self.counter.count_objects(detections)
        self.assertEqual(
            counts,
            {"person": 3, "bottle": 2, "cell phone": 1, "laptop": 1},
        )
        self.assertEqual(self.counter.get_total_count(counts), 7)
        self.assertEqual(self.counter.last_total, 7)

    def test_updates_when_objects_leave_frame(self):
        self.counter.count_objects([{"class_name": "person"}, {"class_name": "cup"}])
        counts = self.counter.count_objects([])
        self.assertEqual(counts, {})
        self.assertEqual(self.counter.last_total, 0)

    def test_ignores_entries_without_class_name(self):
        detections = [{}, {"class_name": ""}, {"class_name": "book"}]
        counts = self.counter.count_objects(detections)
        self.assertEqual(counts, {"book": 1})
        self.assertEqual(self.counter.get_total_count(counts), 1)


class TestConfigAndPaths(unittest.TestCase):
    """Tests for configuration values and CWD-independent model path handling."""

    def test_required_config_values(self):
        self.assertEqual(config.MODEL_PATH, "models/yolov8n.pt")
        self.assertGreater(config.CONFIDENCE_THRESHOLD, 0.0)
        self.assertLessEqual(config.CONFIDENCE_THRESHOLD, 1.0)
        self.assertIsInstance(config.WEBCAM_INDEX, int)
        self.assertGreater(config.FRAME_WIDTH, 0)
        self.assertGreater(config.FRAME_HEIGHT, 0)

    def test_resolved_model_path_independent_of_cwd(self):
        old_cwd = Path.cwd()
        with tempfile.TemporaryDirectory() as tmpdir:
            try:
                os.chdir(tmpdir)
                self.assertTrue(config.RESOLVED_MODEL_PATH.is_absolute())
                self.assertTrue(config.RESOLVED_MODEL_PATH.exists())
                self.assertEqual(config.RESOLVED_MODEL_PATH.name, "yolov8n.pt")
            finally:
                # Leave tmpdir before TemporaryDirectory tries to remove it (Windows)
                os.chdir(old_cwd)


class TestDetectorErrorHandling(unittest.TestCase):
    """Tests for safe error handling inside ObjectDetector."""

    def test_prediction_error_returns_empty_list(self):
        # Build an ObjectDetector instance without loading real weights
        detector = ObjectDetector.__new__(ObjectDetector)
        detector.confidence_threshold = 0.4
        detector.model = MagicMock()
        detector.model.predict.side_effect = RuntimeError("Simulated inference error")

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        result = detector.detect_objects(frame)
        self.assertEqual(result, [])

    def test_none_frame_returns_empty_list(self):
        detector = ObjectDetector.__new__(ObjectDetector)
        detector.confidence_threshold = 0.4
        detector.model = MagicMock()
        self.assertEqual(detector.detect_objects(None), [])


class TestVideoWorkerAndErrorHandling(unittest.TestCase):
    """Tests for VideoDetectionWorker handling of videos, webcams, and errors."""

    def _run_worker(self, source, source_type, mock_det=None, pre_stop=False):
        frame_q = queue.Queue(maxsize=2)
        event_q = queue.Queue()
        stop_ev = threading.Event()
        if pre_stop:
            stop_ev.set()
        holder = {"detector": mock_det or _make_mock_detector()}
        worker = VideoDetectionWorker(frame_q, event_q, stop_ev, holder)
        worker.run(source, source_type)
        return _drain_queue(frame_q), _drain_queue(event_q)

    def test_missing_video_file(self):
        missing = str(PROJECT_ROOT / "sample_videos" / "does_not_exist.mp4")
        frames, events = self._run_worker(missing, "video")
        self.assertEqual(frames, [])
        event_types = [e[0] for e in events]
        self.assertIn("error", event_types)
        self.assertEqual(events[-1], ("stopped", "Error: Video not found"))

    def test_corrupted_video_file(self):
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp.write(b"this is not a real video file")
            bad_video = Path(tmp.name)
        try:
            frames, events = self._run_worker(str(bad_video), "video")
            self.assertEqual(frames, [])
            event_types = [e[0] for e in events]
            self.assertIn("error", event_types)
            self.assertTrue(events[-1][1].startswith("Error:"))
        finally:
            bad_video.unlink(missing_ok=True)

    def test_video_opens_but_first_frame_unreadable(self):
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp.write(b"stub")
            stub_video = Path(tmp.name)
        fake_cap = FakeCapture(opened=True, frames=[])
        try:
            with patch("gui.cv2.VideoCapture", return_value=fake_cap):
                frames, events = self._run_worker(str(stub_video), "video")
            self.assertTrue(fake_cap.released)
            self.assertEqual(frames, [])
            self.assertIn("error", [e[0] for e in events])
            self.assertEqual(events[-1], ("stopped", "Error: Corrupted video"))
        finally:
            stub_video.unlink(missing_ok=True)

    def test_video_ends_naturally_and_releases(self):
        sample_frames = [np.zeros((240, 320, 3), dtype=np.uint8) for _ in range(3)]
        fake_cap = FakeCapture(opened=True, frames=sample_frames, fps=30.0)
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp.write(b"stub")
            stub_video = Path(tmp.name)
        mock_det = _make_mock_detector(
            [{"bbox": (1, 1, 20, 20), "class_id": 0, "class_name": "person", "confidence": 0.9}]
        )
        try:
            with patch("gui.cv2.VideoCapture", return_value=fake_cap):
                frames, events = self._run_worker(str(stub_video), "video", mock_det)
            self.assertTrue(fake_cap.released)
            self.assertNotIn("error", [e[0] for e in events])
            self.assertEqual(events[-1], ("stopped", "Stopped (Video Finished)"))
            self.assertGreaterEqual(len(frames), 1)
            self.assertEqual(frames[-1]["total_count"], 1)
            self.assertEqual(frames[-1]["class_counts"], {"person": 1})
        finally:
            stub_video.unlink(missing_ok=True)

    def test_unavailable_webcam(self):
        fake_cap = FakeCapture(opened=False)
        with patch("gui.cv2.VideoCapture", return_value=fake_cap):
            frames, events = self._run_worker(99, "webcam")
        self.assertTrue(fake_cap.released)
        self.assertEqual(frames, [])
        self.assertIn("error", [e[0] for e in events])
        self.assertEqual(events[-1], ("stopped", "Error: Webcam unavailable"))

    def test_webcam_disconnects_mid_stream(self):
        two_frames = [np.zeros((480, 640, 3), dtype=np.uint8) for _ in range(2)]
        fake_cap = FakeCapture(opened=True, frames=two_frames)
        with patch("gui.cv2.VideoCapture", return_value=fake_cap):
            frames, events = self._run_worker(0, "webcam")
        self.assertTrue(fake_cap.released)
        self.assertIn("error", [e[0] for e in events])
        self.assertEqual(events[-1], ("stopped", "Error: Webcam disconnected"))
        self.assertGreaterEqual(len(frames), 1)

    def test_user_stop_releases_cleanly(self):
        fake_cap = FakeCapture(opened=True, frames=[])
        with patch("gui.cv2.VideoCapture", return_value=fake_cap):
            _frames, events = self._run_worker(0, "webcam", pre_stop=True)
        self.assertEqual(events[-1], ("stopped", "Stopped"))

    def test_aspect_ratio_resize_helper(self):
        wide = Image.new("RGB", (1280, 720))
        self.assertEqual(resize_with_aspect_ratio(wide, 640, 640).size, (640, 360))
        tall = Image.new("RGB", (480, 960))
        self.assertEqual(resize_with_aspect_ratio(tall, 640, 480).size, (240, 480))


if __name__ == "__main__":
    unittest.main()
