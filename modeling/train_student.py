"""
train_student.py — обучение student-модели (YOLO) на объединённом YOLO-датасете.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path
import yaml

from config.paths import find_yolo_split_dir
from ultralytics import YOLO
import gc
import torch

torch.multiprocessing.set_sharing_strategy('file_system')


class MemoryCallback:
    """Очистка памяти после каждой эпохи."""
    def on_train_epoch_end(self, trainer):
        gc.collect()
        torch.cuda.empty_cache()


def load_data_yaml(data_yaml_path: str) -> dict:
    path = Path(data_yaml_path)
    if not path.exists():
        raise FileNotFoundError(f"data.yaml не найден: {path}")

    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    if not isinstance(data, dict):
        raise ValueError(f"data.yaml должен быть словарём: {data_yaml_path}")

    return data


def get_class_names_from_yaml(data: dict) -> list[str]:
    """
    Поддерживает варианты:
      names: [class1, class2]
      names: {0: class1, 1: class2}
      classes: [class1, class2]
    """
    names = data.get("names", data.get("classes"))

    if names is None:
        raise ValueError("В data.yaml нет поля names или classes")

    if isinstance(names, dict):
        return [str(names[k]).strip() for k in sorted(names, key=lambda x: int(x))]

    if isinstance(names, list):
        return [str(x).strip() for x in names]

    raise ValueError("Поле names в data.yaml должно быть списком или словарём")


def merge_yolo_datasets(source_dirs: list[Path], target_dir: Path) -> None:
    """Объединяет несколько YOLO-датасетов в один с префиксами имён."""
    split_map = {
        "train": "train",
        "val": "val",
    }

    # Создаем структуру: target_dir/split/images и target_dir/split/labels
    for dst_split in set(split_map.values()):
        (target_dir / dst_split / "images").mkdir(parents=True, exist_ok=True)
        (target_dir / dst_split / "labels").mkdir(parents=True, exist_ok=True)

    for src in source_dirs:
        project_name = src.parent.name

        for src_split, dst_split in split_map.items():
            img_src_dir, lbl_src_dir = find_yolo_split_dir(src, src_split)
            if img_src_dir is None:
                continue

            for img_path in sorted(img_src_dir.glob("*")):
                if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                    continue

                new_stem = f"{project_name}_{img_path.stem}"

                # Копируем в target_dir/dst_split/images/
                shutil.copy(
                    img_path,
                    target_dir / dst_split / "images" / f"{new_stem}{img_path.suffix}"
                )

                if lbl_src_dir:
                    lbl_path = lbl_src_dir / f"{img_path.stem}.txt"
                    # Копируем в target_dir/dst_split/labels/
                    dst_lbl = target_dir / dst_split / "labels" / f"{new_stem}.txt"

                    if lbl_path.exists():
                        shutil.copy(lbl_path, dst_lbl)
                    else:
                        dst_lbl.touch()


def write_progress(progress_file: Path | None, payload: dict) -> None:
    if progress_file is None:
        return
    progress_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source-dirs", required=True)
    p.add_argument("--target-dir", required=True)
    p.add_argument("--runs-dir", required=True)
    p.add_argument("--run-name", required=True)
    p.add_argument("--data-yaml", required=True, help="data.yaml с names и опционально colors")
    p.add_argument("--base-model", default="yolo11n-seg.pt")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="0")
    p.add_argument("--progress-file", default=None)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--plots", type=lambda x: x.lower() == 'true', default=False)
    p.add_argument("--cache", type=lambda x: x.lower() == 'true', default=False)
    p.add_argument("--patience", type=int, default=50)

    args = p.parse_args()

    source_dirs = [Path(s.strip()) for s in args.source_dirs.split(",") if s.strip()]
    target_dir = Path(args.target_dir)
    runs_dir = Path(args.runs_dir)
    progress_file = Path(args.progress_file) if args.progress_file else None

    source_yaml = load_data_yaml(args.data_yaml)
    class_names = get_class_names_from_yaml(source_yaml)
    if len(source_dirs) == 1:
        dataset = source_dirs[0]
    else:
        write_progress(progress_file, {"stage": "merge", "progress": 0.0, "message": "Объединение датасетов…"})
        merge_yolo_datasets(source_dirs, target_dir)
        dataset = target_dir

    from pipeline.teachers.pipeline_utils import IMAGE_EXTENSIONS

    split_dirs = {}
    counts = {}
    for split in ("train", "val"):
        images, labels = find_yolo_split_dir(dataset, split)
        count = sum(
            path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS for path in images.iterdir()
        ) if images else 0
        if not count or labels is None:
            message = f"Выборка {split} должна содержать кадры и каталог меток"
            write_progress(progress_file, {"stage": "failed", "progress": 0.0, "message": message})
            raise SystemExit(message)
        split_dirs[split] = str(images.resolve())
        counts[split] = count
    n_train, n_val = counts["train"], counts["val"]

    data_yaml = {
        "path": str(dataset.resolve()),
        **split_dirs,
        "nc": len(class_names),
        "names": class_names,
    }
    if "colors" in source_yaml:
        data_yaml["colors"] = source_yaml["colors"]
    target_dir.mkdir(parents=True, exist_ok=True)
    data_yaml_path = target_dir / f"{args.run_name}_data.yaml"
    with data_yaml_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(data_yaml, file, allow_unicode=True, sort_keys=False)

    write_progress(progress_file, {
        "stage": "train",
        "progress": 0.05,
        "message": f"Старт: {n_train} train / {n_val} val | workers={args.workers}, cache={args.cache}"
    })

    model = YOLO(args.base_model)

    def on_epoch_end(trainer):
        current = trainer.epoch + 1
        total = trainer.epochs
        write_progress(progress_file, {
            "stage": "train",
            "progress": round(0.05 + 0.95 * current / max(total, 1), 4),
            "message": f"Эпоха {current}/{total}",
        })

    model.add_callback("on_train_epoch_end", on_epoch_end)

    results = model.train(
        data=str(data_yaml_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(runs_dir.resolve()),
        name=args.run_name,
        exist_ok=True,
        workers=args.workers,
        plots=args.plots,
        cache=args.cache,
        patience=args.patience,
        verbose=True,
    )

    best_weights = Path(results.save_dir) / "weights" / "best.pt"
    write_progress(progress_file, {
        "stage": "done",
        "progress": 1.0,
        "message": f"Готово. Веса: {best_weights}",
        "best_weights": str(best_weights)
    })


if __name__ == "__main__":
    main()
