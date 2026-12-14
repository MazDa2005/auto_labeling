"""Run Ultralytics validation and save metrics and confusion-matrix counts."""
import argparse
import json
from pathlib import Path

from modeling.benchmark_student import benchmark_quality


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data-yaml", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--conf", type=float, default=None, help="Override the validator confidence threshold")
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    report = benchmark_quality(
        args.weights, args.data_yaml, args.imgsz, args.device,
        plots=True, plots_dir=output / "plots", val_conf=args.conf,
    )
    matrix = report.get("confusion_matrix")
    if matrix is None:
        raise RuntimeError("The validator did not provide a confusion matrix")
    (output / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "cm_raw.json").write_text(json.dumps(matrix, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Results: {output}")


if __name__ == "__main__":
    main()
