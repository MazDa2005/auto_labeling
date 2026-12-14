import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from backend.review_store import ReviewError, ReviewStore


class ReviewStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.projects = Path(self.temp.name)
        self.project = self.projects / "Камера 1"
        self.review = self.project / "ann" / "review"
        self.review.mkdir(parents=True)
        (self.review / "masks").mkdir()
        (self.review / "masks" / "frame_mask.png").touch()
        frames = self.project / "frames"
        frames.mkdir()
        (frames / "frame.JPG").touch()
        self.file = self.review / "frame.json"
        self.file.write_text(json.dumps({
            "image": "/old/server/frame.JPG",
            "detections": [{"class": "helmet", "bbox": [1, 2, 5, 6], "qc_bucket": "needs_review",
                            "mask_path": "/old/server/frame_mask.png", "legacy": 5}],
        }), encoding="utf-8")
        self.store = ReviewStore(self.projects)

    def data(self, bucket="review"):
        return self.store.frame("Камера 1", "frame", bucket)

    def apply_edit(self, status, finish=False, **kwargs):
        return self.store.save("Камера 1", "frame", self.data()["revision"], [
            {"index": 0, "status": status, "label": None, "bbox": None} | kwargs,
        ], finish)

    def test_existing_media(self):
        self.assertEqual(self.store.queue("Камера 1"), {"review": ["frame"], "clean": []})
        self.assertEqual(self.store.media("Камера 1", "frame", "review").name, "frame.JPG")
        self.assertEqual(self.store.media("Камера 1", "frame", "review", 0).name, "frame_mask.png")

    def test_accept_finish_preserves_legacy_fields_and_mask(self):
        self.apply_edit("accepted", finish=True)
        self.assertFalse(self.file.exists())
        self.assertTrue(self.data("clean")["detections"][0]["has_mask"])
        self.assertTrue(self.store.media("Камера 1", "frame", "clean", 0).exists())
        data = json.loads((self.project / "ann" / "clean" / "frame.json").read_bytes())
        self.assertEqual(data["detections"][0]["legacy"], 5)

    def test_edit_geometry_clears_mask_and_blocks_stale_write(self):
        revision = self.data()["revision"]
        self.apply_edit("accepted", bbox=[2, 2, 8, 8])
        self.assertFalse(self.data()["detections"][0]["has_mask"])
        with self.assertRaisesRegex(ReviewError, "изменился"):
            self.store.save("Камера 1", "frame", revision, [], False)

    def test_invalid_geometry_leaves_file_intact(self):
        before = self.file.read_bytes()
        with self.assertRaisesRegex(ReviewError, "рамка"):
            self.apply_edit("accepted", bbox=[8, 2, 2, 8])
        self.assertEqual(before, self.file.read_bytes())

    def test_new_box_and_existing_edit_in_one_request(self):
        self.store.save("Камера 1", "frame", self.data()["revision"], [
            {"index": None, "status": "accepted", "label": "orange_vest", "bbox": [2, 2, 8, 8]},
            {"index": 0, "status": "accepted", "label": "helmet", "bbox": None},
        ], True)
        self.assertEqual([det["class"] for det in self.data("clean")["detections"]], ["helmet", "orange_vest"])

    def test_finish_requires_review_decision_and_empty_confirmation(self):
        with self.assertRaisesRegex(ReviewError, "остались"):
            self.store.save("Камера 1", "frame", self.data()["revision"], [], True)
        with self.assertRaisesRegex(ReviewError, "Подтвердите"):
            self.apply_edit("rejected", finish=True)

    def test_paths_stay_under_project(self):
        with self.assertRaises(ReviewError):
            self.store.frame("..", "frame", "review")
        with self.assertRaises(ReviewError):
            self.store.frame("Камера 1", "../frame", "review")

    def test_finish_does_not_replace_existing_clean_annotation(self):
        clean = self.project / "ann" / "clean"
        clean.mkdir()
        existing = clean / "frame.json"
        existing.write_bytes(b"existing")
        previous = self.file.read_bytes()
        with self.assertRaisesRegex(ReviewError, "уже есть"):
            self.apply_edit("accepted", finish=True)
        self.assertEqual(existing.read_bytes(), b"existing")
        self.assertEqual(previous, self.file.read_bytes())
