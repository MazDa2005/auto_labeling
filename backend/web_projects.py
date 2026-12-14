"""Filesystem operations used by the browser workspace."""
import random
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from config.paths import find_yolo_split_dir, project_path

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_TYPES = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def upload_paths(project, kind, filename):
    root = project_path(project)
    suffix = Path(filename).suffix.lower()
    if kind == "video" and suffix in VIDEO_TYPES:
        return root / "video.mp4", None
    if kind == "frames" and suffix in IMAGE_TYPES:
        path = project_path(filename, root / "frames")
        return path, None
    if kind == "test" and suffix in IMAGE_TYPES | VIDEO_TYPES:
        directory = root / "test_uploads" / uuid4().hex
        return directory / ("input" + suffix), directory / ("result.mp4" if suffix in VIDEO_TYPES else "result.jpg")
    raise ValueError("Этот тип файла не поддерживается")


def merge_yolo_projects(projects, output_project, val_ratio, test_ratio):
    import yaml

    if len(set(projects)) < 2 or output_project in projects:
        raise ValueError("Выберите хотя бы два разных исходных проекта")
    if not (0 < val_ratio < 1 and 0 <= test_ratio < 1 - val_ratio):
        raise ValueError("Проверьте доли валидации и теста")
    output = project_path(output_project)
    if output.exists():
        raise ValueError("Проект с таким именем уже существует")
    names = None
    label_format = None
    colors = {}
    pairs = []
    for project in dict.fromkeys(projects):
        dataset = project_path(project) / "dataset_yolo"
        description = yaml.safe_load((dataset / "data.yaml").read_text(encoding="utf-8-sig"))
        dataset_names = description["names"]
        if isinstance(dataset_names, dict):
            indices = sorted(dataset_names, key=int)
            if list(map(int, indices)) != list(range(len(indices))):
                raise ValueError(f"{project}: индексы классов должны идти с нуля")
            dataset_names = [dataset_names[index] for index in indices]
        if not isinstance(dataset_names, list) or not dataset_names:
            raise ValueError(f"{project}: список классов пуст")
        source_format = description.get("label_format", "segment")
        if names is None:
            names, colors = dataset_names, description.get("colors", {})
            label_format = source_format
        elif source_format != label_format:
            raise ValueError(f"{project}: нельзя объединять рамки и сегментацию в один датасет")
        elif names != dataset_names:
            raise ValueError(f"{project}: отличается список или порядок классов")
        for split in ("train", "val", "test"):
            images, labels = find_yolo_split_dir(dataset, split)
            if images is None:
                continue
            for image in sorted(images.iterdir()):
                if image.is_file() and image.suffix.lower() in IMAGE_TYPES:
                    label = labels / f"{image.stem}.txt" if labels else None
                    pairs.append((image, label, f"{project}_{split}_{image.stem}"))

    total = len(pairs)
    val_count = max(1, int(total * val_ratio))
    test_count = int(total * test_ratio)
    if val_count + test_count >= total:
        raise ValueError("Недостаточно кадров для обучения и валидации")
    random.Random(42).shuffle(pairs)
    splits = {"val": pairs[:val_count], "train": pairs[val_count + test_count:]}
    if test_count:
        splits["test"] = pairs[val_count:val_count + test_count]

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".merge-", dir=output.parent) as temp:
        staging = Path(temp) / "project"
        dataset = staging / "dataset_yolo"
        for split, samples in splits.items():
            images = dataset / split / "images"
            labels = dataset / split / "labels"
            images.mkdir(parents=True)
            labels.mkdir()
            for image, label, stem in samples:
                result_label = labels / f"{stem}.txt"
                if result_label.exists():
                    raise ValueError(f"Дублирующееся имя кадра: {stem}")
                shutil.copyfile(image, images / f"{stem}{image.suffix}")
                if label and label.is_file():
                    shutil.copyfile(label, result_label)
                else:
                    result_label.touch()
        settings = {"path": str(output / "dataset_yolo"), "names": names, "nc": len(names), "label_format": label_format, **{
            split: f"{split}/images" for split in splits
        }}
        if colors:
            settings["colors"] = colors
        (dataset / "data.yaml").write_text(yaml.safe_dump(settings, allow_unicode=True, sort_keys=False), encoding="utf-8")
        staging.rename(output)
    return {split: len(items) for split, items in splits.items()}
