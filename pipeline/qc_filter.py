"""
QC-фильтр — промежуточный этап между batch_label.py и convert_to_yolo_seg.py.

Разбивает ИЗОБРАЖЕНИЯ на две группы:
  - clean/   -> все обнаружения приняты/отклонены
  - review/  -> хотя бы одно требует проверки

У каждой группы есть своя папка masks/ с КОПИЯМИ масок.

Цвета рамок:
  green  = accepted
  orange  = needs_review
  red  = rejected
"""
import argparse
import json
import shutil
import sys
from pathlib import Path
from config.paths import manual_annotation_id
from tempfile import NamedTemporaryFile
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pipeline.teachers.pipeline_utils import iou

# ─────────────────────────────────────────────────────────────────────

MIN_CONFIDENCE = 0.5
MIN_BBOX_AREA_REL = 0.000025
LOW_REFINE_IOU = 0.6
CONFLICT_IOU_THRESHOLD = 0.7
DUPLICATE_IOU = 0.8

PERSON_CONTEXT_CONF_THRESHOLD = 0.8

COMPATIBLE_WITH_PERSON = {
    "helmet", "orange_vest", "gloves", "welding_gloves", "gas_mask",
    "mask", "welding_mask", "glasses", "protective_headphones",
}

MUTUALLY_EXCLUSIVE_GROUPS = [
    {"gloves", "welding_gloves"},
    {"mask", "gas_mask", "welding_mask"},
    {"car", "bus", "truck", "industrial_transport", "railcar"},
]

_BUCKET_PRIORITY = {"rejected": 2, "needs_review": 1, "accepted": 0}

CLASS_COLORS = {
    "person":              (200, 80, 80),
    "helmet":              (0, 180, 100),
    "orange_vest":         (255, 140, 0),
    "gas_mask":            (180, 150, 30),
    "mask":                (220, 80, 220),
    "welding_mask":        (170, 120, 20),
    "gloves":              (120, 30, 60),
    "welding_gloves":      (30, 100, 10),
    "welding":             (180, 50, 100),
    "glasses":             (80, 220, 200),
    "protective_headphones": (100, 200, 140),
    "railcar":             (100, 100, 100),
}

BUCKET_OUTLINE = {
    "accepted":     (0, 200, 0),
    "needs_review": (255, 140, 0),
    "rejected":     (200, 0, 0),
}
# ───────────────────────────────────────────────────────────────────────────────

def is_expected_overlap(class_a: str, class_b: str) -> bool:
    if class_a == class_b: return True
    if class_a == "person" and class_b in COMPATIBLE_WITH_PERSON: return True
    if class_b == "person" and class_a in COMPATIBLE_WITH_PERSON: return True
    return False

def is_exclusive_conflict(class_a: str, class_b: str) -> bool:
    for group in MUTUALLY_EXCLUSIVE_GROUPS:
        if class_a in group and class_b in group and class_a != class_b:
            return True
    return False

def bbox_area(bbox: list[float]) -> float:
    x1, y1, x2, y2 = bbox
    return max(0, x2 - x1) * max(0, y2 - y1)

def check_detection_level(det: dict, img_w: int, img_h: int) -> tuple[str, str] | None:
    img_area = img_w * img_h
    rel_area = bbox_area(det["bbox"]) / img_area if img_area > 0 else 0
    if rel_area < MIN_BBOX_AREA_REL:
        return ("rejected", f"вырожденный bbox (отн.площадь={rel_area*100:.4f}%)")

    conf = det.get("confidence")
    if conf is not None and conf < MIN_CONFIDENCE:
        return ("needs_review", f"низкая уверенность детектора ({conf:.2f} < {MIN_CONFIDENCE})")

    if "mask_confidence" in det and not det.get("mask_path"):
        return ("needs_review", "SAM3 не нашёл маску, согласованную с исходной рамкой")

    refine_iou = det.get("refine_iou")
    if refine_iou is not None and refine_iou < LOW_REFINE_IOU:
        return ("needs_review", f"расхождение detect/refine (IoU={refine_iou:.2f})")

    # CLIP-проверка (если есть)
    if det.get("clip_agrees") is False:
        clip_class = det.get("clip_predicted_class")
        clip_score = det.get("clip_predicted_score") or 0.0
        own_score = det.get("clip_own_class_score") or 0.0
        if clip_score >= 0.25 and (clip_score - own_score) > 0.15:
            return ("needs_review",
                    f"CLIP не согласен: '{clip_class}' ({clip_score:.2f}) vs '{det['class']}' ({own_score:.2f})")

    return None

def check_pairwise_conflicts(detections: list[dict]) -> dict[int, tuple[str, str]]:
    flagged: dict[int, tuple[str, str]] = {}
    for i in range(len(detections)):
        for j in range(i + 1, len(detections)):
            d1, d2 = detections[i], detections[j]
            box_iou = iou(d1["bbox"], d2["bbox"])
            if box_iou < CONFLICT_IOU_THRESHOLD: continue

            if d1["class"] == d2["class"] and box_iou > DUPLICATE_IOU:
                c1, c2 = d1.get("confidence") or 0.0, d2.get("confidence") or 0.0
                loser = i if c1 <= c2 else j
                reason = f"дубликат '{d1['class']}' (IoU={box_iou:.2f})"
                prev = flagged.get(loser)
                if prev is None or _BUCKET_PRIORITY["rejected"] > _BUCKET_PRIORITY[prev[0]]:
                    flagged[loser] = ("rejected", reason)
                continue

            if is_expected_overlap(d1["class"], d2["class"]): continue

            if is_exclusive_conflict(d1["class"], d2["class"]):
                reason = f"конфликт '{d1['class']}' vs '{d2['class']}' (IoU={box_iou:.2f})"
            else:
                reason = f"перекрытие '{d1['class']}'/'{d2['class']}' (IoU={box_iou:.2f})"

            for idx in (i, j):
                prev = flagged.get(idx)
                if prev is None or _BUCKET_PRIORITY["needs_review"] > _BUCKET_PRIORITY[prev[0]]:
                    flagged[idx] = ("needs_review", reason)
    return flagged

def check_person_context(detections: list[dict]) -> dict[int, str]:
    flagged = {}
    all_classes = {d["class"] for d in detections}
    has_ppe = bool(all_classes & COMPATIBLE_WITH_PERSON)
    if has_ppe: return flagged

    for idx, det in enumerate(detections):
        if det["class"] == "person" and (det.get("confidence") or 0) >= PERSON_CONTEXT_CONF_THRESHOLD:
            flagged[idx] = f"человек без СИЗ на кадре (conf={det['confidence']:.2f})"
    return flagged

def classify_detections(detections: list[dict], img_w: int, img_h: int) -> list[dict]:
    pairwise_flags = check_pairwise_conflicts(detections)
    context_flags = check_person_context(detections)
    result = []

    for idx, det in enumerate(detections):
        det = dict(det)
        single = check_detection_level(det, img_w, img_h)
        pair = pairwise_flags.get(idx)
        ctx = context_flags.get(idx)

        candidates = [c for c in (single, pair, (ctx and ("needs_review", ctx))) if c is not None]
        if not candidates:
            det["qc_bucket"] = "accepted"
            det["qc_reason"] = None
        else:
            bucket, reason = max(candidates, key=lambda c: _BUCKET_PRIORITY[c[0]])
            det["qc_bucket"] = bucket
            det["qc_reason"] = reason

        result.append(det)
    return result


def _resolve_existing_path(path_str: str | None, annotations_dir: str) -> Path | None:
    if not path_str:
        return None
    candidates = [
        Path(path_str),
        Path(annotations_dir) / path_str,
        Path.cwd() / path_str,
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def _copy_masks_for_image(detections: list[dict], image_stem: str, target_masks_dir: Path,
                           annotations_dir: str) -> list[dict]:
    result = []
    for det in detections:
        det = dict(det)
        old_mask_path = det.get("mask_path")
        resolved = _resolve_existing_path(old_mask_path, annotations_dir)

        if resolved is not None:
            new_name = f"{image_stem}_{resolved.name}"
            new_path = target_masks_dir / new_name
            shutil.copy(resolved, new_path)
            det["mask_path"] = str(new_path.resolve())
        elif old_mask_path:
            # Путь в JSON был, но файл не нашёлся ни одним из способов —
            # раньше это проходило молча и маска просто не рисовалась.
            print(
                f"[qc][WARN] {image_stem}: mask_path='{old_mask_path}' указан для "
                f"class='{det.get('class')}', но файл не найден (пробовал: as-is, "
                f"relative to '{annotations_dir}', relative to cwd='{Path.cwd()}'). "
                f"Маска НЕ будет нарисована и НЕ попадёт в датасет для этой детекции.",
                file=sys.stderr,
            )
            det["mask_path"] = None
        # если mask_path вообще не было в детекции — это ожидаемо (например,
        # для классов, где refine-этап не применяется), молчим.

        result.append(det)
    return result


def load_class_colors(classes_file: str) -> dict[str, tuple[int, int, int]]:
    """Загружает цвета классов из classes.json и конвертирует #RRGGBB -> (R, G, B)."""
    with open(classes_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    colors = {}
    for c in data["classes"]:
        hex_color = c.get("color", "#808080").lstrip("#")
        if len(hex_color) == 6:
            r = int(hex_color[0:2], 16)
            g = int(hex_color[2:4], 16)
            b = int(hex_color[4:6], 16)
            colors[c["name"]] = (r, g, b)
    return colors

def _label_rect_overlaps(rect, placed_rects) -> bool:
    rx1, ry1, rx2, ry2 = rect
    for px1, py1, px2, py2 in placed_rects:
        if rx1 < px2 and rx2 > px1 and ry1 < py2 and ry2 > py1:
            return True
    return False


def _find_free_label_pos(x1, y1, label_w, label_h, placed_rects, img_h, step):
    """Ищет свободное место для метки, сдвигаясь вниз вдоль левого края бокса."""
    y = y1 + 2
    for _ in range(20):  # ограничиваем число попыток
        rect = (x1 + 2, y, x1 + 2 + label_w, y + label_h)
        if not _label_rect_overlaps(rect, placed_rects) or y + label_h > img_h:
            return x1 + 2, y
        y += step
    return x1 + 2, y  # если совсем не нашли — рисуем как есть, дальше некуда
_FONT_CACHE = {}

def _get_font(size: int):
    if size in _FONT_CACHE:
        return _FONT_CACHE[size]

    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/opt/conda/envs/sam3/fonts/DejaVuSans-Bold.ttf",
        "DejaVuSans-Bold.ttf",
        "/opt/conda/envs/sam3/lib/python3.10/site-packages/matplotlib/mpl-data/fonts/ttf/DejaVuSans-Bold.ttf"
    ]
    font = None
    for path in candidates:
        try:
            font = ImageFont.truetype(path, size)
            break
        except (OSError, IOError):
            continue

    if font is None:
        # Pillow >= 10.1 умеет масштабировать даже дефолтный шрифт через size=
        try:
            font = ImageFont.load_default(size=size)
        except TypeError:
            # старые версии Pillow — size не поддерживается, дефолт останется мелким
            font = ImageFont.load_default()
            print(f"[qc][WARN] TTF-шрифт не найден нигде, используется нескейлящийся дефолт", file=sys.stderr)

    _FONT_CACHE[size] = font
    return font
def draw_qc_annotated(image_path: str, detections: list[dict], out_path: str,
                       class_colors: dict[str, tuple[int, int, int]] = None):
    if class_colors is None:
        class_colors = {}
    default_color = (150, 150, 150)
    img = Image.open(image_path).convert("RGB")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))

    MASK_ALPHA = 70  # 0-255, ниже = прозрачнее

    # масштаб относительно "эталонного" разрешения 1280px по большей стороне
    scale = max(img.size) / 1280
    scale = max(0.6, min(scale, 4.0))  # разумные пределы

    masks_drawn = 0
    masks_missing = 0

    for det in detections:
        mask_path = det.get("mask_path")
        if not mask_path:
            continue
        if not Path(mask_path).exists():
            masks_missing += 1
            continue
        cls = det["class"]
        rgb = class_colors.get(cls, default_color)
        mask_img = Image.open(mask_path).convert("L").resize(img.size, resample=Image.NEAREST)
        mask_np = np.array(mask_img)
        threshold = 127 if mask_np.max() > 1 else 0
        mask_array = mask_np > threshold
        colored = np.zeros((*mask_array.shape, 4), dtype=np.uint8)
        colored[mask_array] = (*rgb, MASK_ALPHA)
        overlay = Image.alpha_composite(overlay, Image.fromarray(colored, mode="RGBA"))
        masks_drawn += 1

    if masks_missing:
        print(f"[qc][WARN] {Path(out_path).stem}: {masks_missing} mask_path указаны, "
              f"но файлы уже отсутствуют на момент отрисовки", file=sys.stderr)

    img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    draw = ImageDraw.Draw(img)

    # шрифт, масштабируемый под разрешение — bitmap-дефолт PIL не масштабируется вообще
    font_size = int(16 * scale)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", font_size)
    except (OSError, IOError):
        font = ImageFont.load_default()  # fallback, если шрифта нет в системе

    placed_label_rects = []  # какие области под метки уже заняты на этой картинке

    for idx, det in enumerate(detections):
        bucket = det["qc_bucket"]
        cls = det["class"]
        x1, y1, x2, y2 = det["bbox"]

        outline_color = BUCKET_OUTLINE[bucket]
        base_width = 4 if bucket == "needs_review" else (2 if bucket == "accepted" else 1)
        width = max(1, int(base_width * scale))
        draw.rectangle([x1, y1, x2, y2], outline=outline_color, width=width)

        num_label = str(idx)
        try:
            nb = draw.textbbox((0, 0), num_label, font=font)
            nw, nh = nb[2] - nb[0], nb[3] - nb[1]
        except AttributeError:
            nw, nh = font_size, font_size

        pad = int(6 * scale)
        label_w = nw + pad * 2
        label_h = nh + pad * 2

        # ищем свободное место, чтобы не наложиться на уже нарисованные номера
        lx, ly = _find_free_label_pos(x1, y1, label_w, label_h, placed_label_rects, img.size[1], step=label_h + 2)
        placed_label_rects.append((lx, ly, lx + label_w, ly + label_h))

        draw.ellipse([lx, ly, lx + label_w, ly + label_h], fill=outline_color)
        draw.text((lx + pad, ly + pad // 2), num_label, fill=(255, 255, 255), font=font)
    img.save(out_path)
    return masks_drawn, masks_missing
def get_image_size(data: dict) -> tuple[int, int]:
    w, h = data.get("width"), data.get("height")
    if w and h: return int(w), int(h)
    image_path = data.get("image")
    if image_path and Path(image_path).exists():
        with Image.open(image_path) as im: return im.size
    raise ValueError(f"Cannot determine image size: {image_path}")


def process_annotations(annotations_dir: str, output_dir: str,
                        classes_file: str = "classes.json",
                        masks_root_to_delete: str = None):    # Загружаем цвета классов из classes.json
    class_colors = load_class_colors(classes_file)
    print(f"[qc] загружено {len(class_colors)} цветов классов из {classes_file}")

    out = Path(output_dir)
    (out / "clean").mkdir(parents=True, exist_ok=True)
    (out / "review").mkdir(parents=True, exist_ok=True)

    json_files = [p for p in Path(annotations_dir).glob("*.json") if not p.name.startswith("_")]
    if not json_files:
        print(f"Не найдено JSON-файлов в {annotations_dir}", file=sys.stderr)
        sys.exit(1)

    totals = {"clean": 0, "review": 0, "skipped": 0}
    bucket_totals = {"accepted": 0, "needs_review": 0, "rejected": 0}
    masks_expected = 0
    masks_copied = 0
    masks_drawn_total = 0
    summary = []

    for json_path in json_files:
        if any((out / bucket / json_path.name).exists() for bucket in ("review", "clean")):
            totals["skipped"] += 1
            continue
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            image_path = data.get("image")
            if not image_path:
                print(f"[WARN] {json_path.name}: нет пути к картинке")
                totals["skipped"] += 1
                continue

            image_file = _resolve_existing_path(image_path, annotations_dir)
            if image_file is None:
                print(f"[WARN] {json_path.name}: картинка не найдена ({image_path})")
                totals["skipped"] += 1
                continue

        manual_name = f"{manual_annotation_id(image_file.name)}.json"
        if any((out / bucket / manual_name).exists() for bucket in ("review", "clean")):
            totals["skipped"] += 1
            continue

        try:
            img_w, img_h = get_image_size(data)
        except ValueError as e:
            print(f"[WARN] {json_path.name}: {e}")
            totals["skipped"] += 1
            continue

        detections = classify_detections(data.get("detections", []) or [], img_w, img_h)
        errors = list(data.get("stage_errors") or [])
        if data.get("error"):
            errors.append(str(data["error"]))
        has_review = bool(errors) or any(d["qc_bucket"] in ("needs_review", "rejected") for d in detections)
        if errors:
            data["review_warning"] = "Этап авторазметки завершился с ошибкой. Проверьте кадр целиком."
            for detection in detections:
                if detection["qc_bucket"] == "accepted":
                    detection["qc_bucket"] = "needs_review"
                    detection["qc_reason"] = "Ошибка этапа авторазметки"
        for det in detections:
            bucket_totals[det["qc_bucket"]] += 1
        masks_expected += sum(1 for d in detections if d.get("mask_path"))

        target = out / ("review" if has_review else "clean")
        totals["review" if has_review else "clean"] += 1

        target_masks_dir = target / "masks"
        target_masks_dir.mkdir(parents=True, exist_ok=True)
        detections_with_masks = _copy_masks_for_image(detections, json_path.stem, target_masks_dir,
                                                        annotations_dir)
        masks_copied += sum(1 for d in detections_with_masks if d.get("mask_path"))

        out_data = dict(data)
        out_data["detections"] = detections_with_masks
        temporary = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=target, delete=False) as handle:
                temporary = Path(handle.name)
                json.dump(out_data, handle, indent=2, ensure_ascii=False)
            os.link(temporary, target / json_path.name)
        except FileExistsError:
            totals["skipped"] += 1
            continue
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

        drawn, missing = draw_qc_annotated(
            str(image_file), detections_with_masks,
            str(target / f"{json_path.stem}_annotated.jpg"),
            class_colors=class_colors,
        )
        masks_drawn_total += drawn

        s = {
            "image": json_path.stem,
            "status": "review" if has_review else "clean",
            "accepted": sum(1 for d in detections if d["qc_bucket"] == "accepted"),
            "needs_review": sum(1 for d in detections if d["qc_bucket"] == "needs_review"),
            "rejected": sum(1 for d in detections if d["qc_bucket"] == "rejected"),
            "masks_drawn": drawn,
        }
        summary.append(s)
        print(f"{json_path.stem}: {'REVIEW' if has_review else 'clean'} "
              f"(принято={s['accepted']}, на_проверке={s['needs_review']}, отклонено={s['rejected']}, масок={drawn})")

    with open(out / "_qc_summary.json", "w", encoding="utf-8") as f:
        json.dump({
            "images": totals,
            "detections": bucket_totals,
            "masks_expected": masks_expected,
            "masks_copied": masks_copied,
            "masks_drawn": masks_drawn_total,
            "per_image": summary,
        }, f, indent=2, ensure_ascii=False)
    print(f"\nИтого: clean={totals['clean']}, review={totals['review']}, пропущено={totals['skipped']}")
    print(f"Маски: ожидалось={masks_expected}, скопировано={masks_copied}, отрисовано={masks_drawn_total}")
    if masks_expected != masks_drawn_total:
        print(f"[qc][WARN] {masks_expected - masks_drawn_total} масок из {masks_expected} НЕ отрисовано — "
              f"смотри [qc][WARN] строки выше для конкретных путей.", file=sys.stderr)

    masks_root = Path(annotations_dir).parent / "masks"
    if masks_root.exists() and masks_root.is_dir():
        shutil.rmtree(masks_root)
    if masks_root_to_delete:
        masks_root = Path(masks_root_to_delete)
        if masks_root.exists():
            shutil.rmtree(masks_root)
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--annotations-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--classes-file", default="classes.json",
                   help="Путь к classes.json для загрузки цветов")
    p.add_argument("--masks-root", default=None,
                   help="Общая папка масок для удаления после фильтрации")
    args = p.parse_args()
    process_annotations(args.annotations_dir, args.output_dir,
                        args.classes_file, args.masks_root)
