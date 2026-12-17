"""Общие утилиты для teacher-скриптов и оркестраторов — чтобы не дублировать код."""
from pathlib import Path

import numpy as np
from PIL import Image

from config.classes_schema import load_classes

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def list_images(images_dir: str) -> list[Path]:
    return sorted(
        p for p in Path(images_dir).iterdir()
        if p.suffix.lower() in IMAGE_EXTENSIONS
    )


def iou(box_a, box_b) -> float:
    """Проверяет насколько боксы совпадают"""
    xa1, ya1, xa2, ya2 = box_a
    xb1, yb1, xb2, yb2 = box_b
    inter_x1, inter_y1 = max(xa1, xb1), max(ya1, yb1)
    inter_x2, inter_y2 = min(xa2, xb2), min(ya2, yb2)
    inter_w, inter_h = max(0, inter_x2 - inter_x1), max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    area_a = (xa2 - xa1) * (ya2 - ya1)
    area_b = (xb2 - xb1) * (yb2 - yb1)
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0 else 0.0


def merge_new_detections(existing: list[dict], new: list[dict], iou_threshold: float = 0.5) -> list[dict]:
    """Prefer scored detections and keep nearby people with distinct boxes."""
    candidates = sorted(existing + new, key=lambda d: d.get("confidence") or 0, reverse=True)
    merged = []
    for detection in candidates:
        label = detection["class"]
        threshold = max(iou_threshold, 0.75) if label == "person" else iou_threshold
        if any(other["class"] == label and iou(other["bbox"], detection["bbox"]) > threshold
               for other in merged):
            continue
        merged.append(detection)
    return merged


def mask_to_bbox(mask):
    ys, xs = np.where(mask > 0.5)
    if len(xs) == 0 or len(ys) == 0:
        return None
    return [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]


def save_mask_png(mask, out_path: str, size: tuple[int, int] | None = None):
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    binary = (mask > 0.5).astype(np.uint8) * 255
    image = Image.fromarray(binary, mode="L")
    if size is not None and image.size != size:
        image = image.resize(size, Image.Resampling.NEAREST)
    image.save(out_path)

def load_classes_with_prompts(classes_file: str = "classes.json") -> list[dict]:
    """Читает classes.json целиком, возвращает список классов (отсортирован по index)."""
    classes = load_classes(classes_file)
    for record in classes:
        if not record["prompts"]:
            record["prompts"] = [record["name"].replace("_", " ")]
    return classes


def get_class_names(classes_file: str = "classes.json") -> list[str]:
    """Просто список имён классов, в порядке index."""
    return [c["name"] for c in load_classes_with_prompts(classes_file)]


def get_primary_prompts(classes_file: str = "classes.json") -> dict[str, str]:
    """name -> первый (основной, самый короткий) промпт."""
    return {c["name"]: c["prompts"][0] for c in load_classes_with_prompts(classes_file)}


def get_all_prompts(classes_file: str = "classes.json") -> dict[str, list[str]]:
    """name -> ВЕСЬ список промптов. Для мест с мульти-промпт агрегацией."""
    return {c["name"]: c["prompts"] for c in load_classes_with_prompts(classes_file)}


def build_reverse_prompt_lookup(classes_file: str = "classes.json") -> dict[str, str]:
    """Нужно, чтобы сопоставить текстовый ответ модели обратно с каноническим именем из classes.json"""
    classes = load_classes_with_prompts(classes_file)
    lookup = {}
    ambiguous = set()
    for record in classes:
        for prompt in record["prompts"]:
            key = prompt.lower().strip().replace("_", " ")
            if key in lookup and lookup[key] != record["name"]:
                ambiguous.add(key)
            lookup[key] = record["name"]
    lookup = {key: value for key, value in lookup.items() if key not in ambiguous}
    lookup.update({c["name"].lower().replace("_", " "): c["name"] for c in classes})
    return lookup
