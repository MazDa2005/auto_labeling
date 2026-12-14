import importlib.util
import json
from pathlib import Path
import tempfile
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from backend.job_queue import JobQueue, QueueFull
from backend.review_store import ReviewError, ReviewStore


class AnnotationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        clean = self.root / "project" / "ann" / "clean"
        clean.mkdir(parents=True)
        (clean / "frame.json").write_text(json.dumps({
            "width": 100, "height": 80,
            "detections": [{"class": "person", "bbox": [1, 1, 8, 8], "qc_bucket": "accepted"}],
        }))
        self.store = ReviewStore(self.root)

    def test_edit_checked_frame_add_polygon_and_save(self):
        current = self.store.frame("project", "frame", "clean")
        self.store.reopen("project", "frame", current["revision"], request_recheck=False)
        review = self.store.frame("project", "frame", "review")
        self.assertEqual(review["detections"][0]["qc_bucket"], "accepted")
        polygon = [[15, 10], [30, 15], [20, 25]]
        self.store.save("project", "frame", review["revision"], [{
            "index": None, "status": "accepted", "label": "helmet", "bbox": None, "polygon": polygon,
        }], True)
        detections = self.store.frame("project", "frame", "clean")["detections"]
        self.assertEqual(detections[1]["polygon"], polygon)
        self.assertEqual(detections[1]["bbox"], [15, 10, 30, 25])

    def test_invalid_polygon_does_not_change_revision(self):
        clean = self.store.frame("project", "frame", "clean")
        self.store.reopen("project", "frame", clean["revision"], False)
        review = self.store.frame("project", "frame", "review")
        with self.assertRaises(ReviewError):
            self.store.save("project", "frame", review["revision"], [{
                "index": 0, "status": "accepted", "label": "person", "bbox": None,
                "polygon": [[1, 1], [20, 20], [20, 1], [1, 20]],
            }], False)
        self.assertEqual(self.store.frame("project", "frame", "review")["revision"], review["revision"])


class QueueTests(unittest.TestCase):
    def test_serial_and_bounded(self):
        queue = JobQueue(limit=2)
        release = Event()
        started = Event()
        order = []

        def first():
            started.set()
            release.wait(5)
            order.append(1)

        a = queue.submit(first)
        try:
            self.assertTrue(started.wait(2))
            b = queue.submit(lambda: order.append(2))
            with self.assertRaises(QueueFull):
                queue.submit(lambda: None)
            self.assertEqual(order, [])
        finally:
            release.set()
        a.result(2)
        b.result(2)
        self.assertEqual(order, [1, 2])


class FrameTests(unittest.TestCase):
    def test_requested_rate_above_source_and_repeat(self):
        class Capture:
            index = 0

            def isOpened(self): return True
            def get(self, _): return 15
            def grab(self):
                self.index += 1
                return self.index <= 3
            def retrieve(self): return True, object()
            def release(self): pass

        def write(path, frame):
            Path(path).touch()
            return True

        cv2 = SimpleNamespace(VideoCapture=lambda _: Capture(), CAP_PROP_FPS=0, imwrite=write)
        spec = importlib.util.spec_from_file_location("test_frame_out", Path("datasets/frame_out.py"))
        module = importlib.util.module_from_spec(spec)
        with patch.dict("sys.modules", {"cv2": cv2}):
            spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "clip.mp4"
            path.write_bytes(b"fixture")
            output = Path(temp) / "frames"
            self.assertEqual(module.save_video_frames_incremental(path, output, 30), 3)
            self.assertEqual(module.save_video_frames_incremental(path, output, 30), 0)
            self.assertEqual(len(list(output.glob("*.jpg"))), 3)
