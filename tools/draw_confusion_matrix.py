"""Render raw detection counts with predicted rows and ground-truth columns."""
import argparse
import json
from pathlib import Path


def load_matrix(path: Path, data_yaml: Path | None = None):
    import numpy as np

    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(payload, dict):
        rows = payload["counts"]
        labels = payload["labels"]
    else:
        if data_yaml is None:
            raise ValueError("Provide --data-yaml for a legacy matrix without labels")
        import yaml

        rows = payload
        names = yaml.safe_load(data_yaml.read_text(encoding="utf-8-sig"))["names"]
        labels = [names[key] for key in sorted(names, key=int)] if isinstance(names, dict) else list(names)
        if len(rows) == len(labels) + 1:
            labels.append("background")
    matrix = np.asarray(rows, dtype=float)
    if not labels or matrix.shape != (len(labels), len(labels)) or not np.isfinite(matrix).all():
        raise ValueError("Matrix dimensions must match the class labels")
    if (matrix < 0).any() or (matrix != np.floor(matrix)).any():
        raise ValueError("Expected raw nonnegative counts")
    return labels, matrix.astype(int)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-yaml", type=Path)
    parser.add_argument("--normalize", action="store_true", help="Normalize by ground-truth class")
    args = parser.parse_args()

    import matplotlib
    import numpy as np
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels, counts = load_matrix(args.matrix, args.data_yaml)
    values = counts
    if args.normalize:
        sums = counts.sum(axis=0, keepdims=True)
        values = np.divide(counts, sums, out=np.zeros_like(counts, dtype=float), where=sums != 0)

    size = min(22, max(7, len(labels) * 0.6))
    figure, axes = plt.subplots(figsize=(size, size))
    image = axes.imshow(values, cmap="Blues", **({"vmin": 0, "vmax": 1} if args.normalize else {}))
    figure.colorbar(image, ax=axes)
    axes.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    axes.set_yticks(range(len(labels)), labels)
    axes.set(xlabel="Ground truth", ylabel="Predicted")
    midpoint = float(values.max()) / 2
    for row, col in np.ndindex(values.shape):
        value = values[row, col]
        if value:
            text = f"{value:.2f}" if args.normalize else str(value)
            axes.text(col, row, text, ha="center", va="center", color="white" if value > midpoint else "black")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=150, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
