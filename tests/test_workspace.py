import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from backend.review_store import ReviewError, ReviewStore
from backend.web_projects import upload_paths


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        mock = patch("config.paths.PROJECTS_DIR", self.root)
        mock.start()
        self.addCleanup(mock.stop)

    def test_upload_layout_and_unique_test_results(self):
        self.assertEqual(upload_paths("warehouse", "video", "clip.avi")[0], self.root / "warehouse" / "video.mp4")
        self.assertEqual(upload_paths("warehouse", "frames", "frame.jpg")[0], self.root / "warehouse" / "frames" / "frame.jpg")
        first, first_output = upload_paths("warehouse", "test", "clip.avi")
        second, _ = upload_paths("warehouse", "test", "clip.avi")
        self.assertNotEqual(first.parent, second.parent)
        self.assertEqual(first_output, first.parent / "result.mp4")
        with self.assertRaises(ValueError):
            upload_paths("warehouse", "frames", "../frame.jpg")

    def test_spot_check_returns_correct_revision_to_review(self):
        clean = self.root / "warehouse" / "ann" / "clean"
        clean.mkdir(parents=True)
        record = {"image": "frame.jpg", "detections": [{"class": "helmet", "bbox": [1, 2, 5, 6], "qc_bucket": "accepted"}]}
        (clean / "frame.json").write_text(json.dumps(record), encoding="utf-8")
        store = ReviewStore(self.root)
        with self.assertRaises(ReviewError):
            store.reopen("warehouse", "frame", "old")
        revision = store.frame("warehouse", "frame", "clean")["revision"]
        store.reopen("warehouse", "frame", revision)
        self.assertEqual(store.queue("warehouse"), {"review": ["frame"], "clean": []})
        detections = store.frame("warehouse", "frame", "review")["detections"]
        self.assertEqual(detections[0]["qc_bucket"], "needs_review")
