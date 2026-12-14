import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from config import paths
from config.classes_schema import load_classes, names_and_colors


class ProjectLayoutTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.projects = self.root / "projects"
        self.classes = self.root / "config" / "classes"
        self.classes.mkdir(parents=True)
        overrides = patch.multiple(
            paths, ROOT=self.root, PROJECTS_DIR=self.projects, CONFIG_DIR=self.classes.parent,
            CLASSES_DIR=self.classes, DEFAULT_CLASSES=self.classes / "default.json",
        )
        overrides.start()
        self.addCleanup(overrides.stop)

    def test_project_list_and_paths(self):
        self.assertEqual(paths.project_names(), [])
        paths.project_path("Склад 02").mkdir(parents=True)
        (self.projects / ".temporary").mkdir()
        self.assertEqual(paths.project_names(), ["Склад 02"])
        for name in ("..", "../outside", "x/y", "x\\y", "C:outside", "x "):
            with self.subTest(name=name), self.assertRaises(ValueError):
                paths.project_path(name)

    def test_config_resolution_prefers_project_and_preserves_legacy(self):
        project = paths.project_path("warehouse")
        project.mkdir(parents=True)
        legacy = project / "classes.json"
        legacy.write_text("{}", encoding="utf-8")
        self.assertEqual(paths.default_classes_file("warehouse"), legacy)
        canonical = paths.project_classes_file("warehouse")
        canonical.write_text("{}", encoding="utf-8")
        self.assertEqual(paths.resolve_classes_file("classes.json", "warehouse"), canonical)
        self.assertEqual(paths.resolve_classes_file("warehouse.json"), canonical)
        self.assertEqual(paths.list_class_files("warehouse")[0], str(canonical))
        external = self.root / "external"
        external.mkdir()
        (external / "classes.json").touch()
        with self.assertRaises(ValueError):
            paths.resolve_classes_file(str(external / "classes.json"), "warehouse")

    def test_both_yolo_layouts_and_valid_alias(self):
        dataset = self.root / "dataset_yolo"
        old = dataset / "images" / "valid"
        old.mkdir(parents=True)
        self.assertEqual(paths.find_yolo_split_dir(dataset, "val"), (old, None))
        images, labels = dataset / "val" / "images", dataset / "val" / "labels"
        images.mkdir(parents=True)
        labels.mkdir()
        self.assertEqual(paths.find_yolo_split_dir(dataset, "val"), (images, labels))

    def test_example_preserves_object_indices_and_has_prompts(self):
        classes = load_classes(paths.EXAMPLE_CLASSES, require_prompts=True)
        names, colors = names_and_colors(paths.EXAMPLE_CLASSES)
        self.assertEqual(names, ["person", "helmet", "orange_vest"])
        self.assertEqual([item["name"] for item in classes], names)
        self.assertEqual(set(colors), set(names))

    def test_legacy_schema_and_invalid_indices(self):
        path = self.classes / "legacy.json"
        path.write_text(json.dumps({"classes ": [{"index ": "0", "name ": " helmet "}]}), encoding="utf-8")
        self.assertEqual(names_and_colors(path)[0], ["helmet"])
        path.write_text(json.dumps({"classes": [{"index": 2, "name": "helmet"}]}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "с нуля"):
            load_classes(path)
