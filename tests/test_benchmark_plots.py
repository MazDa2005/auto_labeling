import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch


class BenchmarkPlotsTests(unittest.TestCase):
    def setUp(self):
        class Matrix:
            shape = (2, 2)

            def __len__(self):
                return 2

            def astype(self, dtype):
                return self

            def tolist(self):
                return [[5, 2], [1, 0]]

        box = SimpleNamespace(
            ap_class_index=[0], p=[.8], r=[.7], ap50=[.9], ap=[.6], mp=.8, mr=.7, map50=.9, map=.6,
        )
        self.options = []

        def val(**options):
            self.options.append(options)
            return SimpleNamespace(box=box, confusion_matrix=SimpleNamespace(matrix=Matrix()))

        model = SimpleNamespace(names={0: "helmet"}, val=val)
        spec = importlib.util.spec_from_file_location("test_benchmark_student_module", Path("modeling/benchmark_student.py"))
        self.module = importlib.util.module_from_spec(spec)
        with patch.dict("sys.modules", {"ultralytics": SimpleNamespace(YOLO=lambda _: model)}):
            spec.loader.exec_module(self.module)

    def test_graphs_are_opt_in(self):
        report = self.module.benchmark_quality("best.pt", "data.yaml", 640, "cpu")
        self.assertNotIn("confusion_matrix", report)
        self.assertFalse(self.options[0]["plots"])
        self.assertNotIn("conf", self.options[0])

    def test_plot_directory_and_confusion_matrix(self):
        directory = Path("projects/demo/benchmarks/test/plots")
        report = self.module.benchmark_quality(
            "best.pt", "data.yaml", 1280, "0", plots=True, plots_dir=directory, val_conf=.25,
        )
        self.assertEqual(self.options[0]["project"], str(directory.resolve().parent))
        self.assertEqual(self.options[0]["name"], directory.name)
        self.assertEqual(self.options[0]["conf"], .25)
        self.assertEqual(report["confusion_matrix"]["counts"], [[5, 2], [1, 0]])
        self.assertEqual(report["confusion_matrix"]["labels"], ["helmet", "background"])
        self.assertEqual(report["confusion_matrix"]["axes"], ["predicted", "ground_truth"])
