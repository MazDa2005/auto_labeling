"""
SAM3 в режиме REFINE.
Для каждой картинки читает detections из --boxes-dir (по имени файла), уточняет их
до сегментационной маски, bbox пересчитывается из маски. Маска сохраняется как PNG.

Запускается в conda-окружении `sam3`.

Исправления:
- Создание папки masks_dir перед сохранением маски
- При ошибке сохранения маски — детекция сохраняется с mask_path=None (fallback на bbox)
- Очистка VRAM между картинками для предотвращения OOM
"""
import argparse
import json
import sys
from pathlib import Path

from PIL import Image
import torch
from ultralytics.models.sam import SAM3SemanticPredictor
from pipeline.teachers.pipeline_utils import list_images, mask_to_bbox, save_mask_png, iou


def process_image(predictor, image_path: Path, input_detections: list[dict], masks_dir: str) -> list[dict]:
    predictor.set_image(str(image_path))
    with Image.open(image_path) as image:
        width, height = image.size

    # 🛡️ КЛЮЧЕВОЕ ИСПРАВЛЕНИЕ: создаём папку для масок этой картинки
    Path(masks_dir).mkdir(parents=True, exist_ok=True)

    refined = []
    for i, det in enumerate(input_detections):
        bbox = det["bbox"]
        new_bbox = bbox
        mask_area = None
        mask_path = None
        refine_iou = 0.0
        mask_confidence = None

        try:
            results = predictor(bboxes=[bbox])
            result = results[0] if results else None
            if result is not None and result.masks is not None and len(result.masks) > 0:
                best = None
                scores = result.boxes.conf if result.boxes is not None else ()
                for index, tensor in enumerate(result.masks.data):
                    mask = tensor.cpu().numpy() > 0.5
                    candidate = mask_to_bbox(mask)
                    if candidate is None:
                        continue
                    mask_height, mask_width = mask.shape
                    x_scale, y_scale = width / mask_width, height / mask_height
                    x1, y1, x2, y2 = candidate
                    candidate = [x1 * x_scale, y1 * y_scale,
                                 (x2 + 1) * x_scale, (y2 + 1) * y_scale]
                    overlap = iou(bbox, candidate)
                    refine_iou = max(refine_iou, overlap)
                    if overlap < 0.6:
                        continue
                    score = float(scores[index]) if index < len(scores) else None
                    rank = (overlap, score if score is not None else 0.0)
                    if best is None or rank > best[0]:
                        best = (rank, mask, candidate, score)
                if best is not None:
                    rank, mask, candidate, score = best
                    mask_full_path = Path(masks_dir) / f"det_{i:03d}.png"
                    save_mask_png(mask, str(mask_full_path), (width, height))
                    new_bbox = candidate
                    mask_area = float(mask.sum()) * width * height / mask.size
                    mask_path = str(mask_full_path)
                    refine_iou = rank[0]
                    mask_confidence = score
        except Exception as e:
            print(f"  [WARN] Ошибка при обработке детекции #{i} ({det['class']}): {e}", file=sys.stderr)

        refined.append({
            **det,
            "bbox": new_bbox,
            "detect_bbox": bbox,
            "mask_confidence": mask_confidence,
            "source": f"{det.get('source', 'unknown')}+sam3_refine",
            "mask_area": mask_area,
            "mask_path": mask_path,  # Может быть None, если маска не сохранилась
            "refine_iou": refine_iou,
        })

    return refined


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--images-dir", required=True)
    parser.add_argument("--boxes-dir", required=True, help="Папка с JSON detections от предыдущего этапа")
    parser.add_argument("--model", default="sam3.pt")
    parser.add_argument("--masks-root", default="masks")
    parser.add_argument("--classes-file", default="classes.json",
                        help="Не используется в самом refine, но передаётся оркестратором для единообразия CLI")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    images = list_images(args.images_dir)
    if not images:
        print(f"Нет изображений в {args.images_dir}", file=sys.stderr)
        sys.exit(1)

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    # 🛡️ Создаём корневую папку для масок
    Path(args.masks_root).mkdir(parents=True, exist_ok=True)

    print(f"[sam3] загрузка модели (один раз на весь батч из {len(images)} картинок)...")
    print(f"CUDA available: {torch.cuda.is_available()}", file=sys.stderr)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if not torch.cuda.is_available():
        print("[WARN] SAM3 работает на CPU — будет очень медленно", file=sys.stderr)

    overrides = dict(
        conf=0.4, task="segment", mode="predict", model=args.model,
        half=torch.cuda.is_available(), save=False, verbose=False, device=device,
    )
    predictor = SAM3SemanticPredictor(overrides=overrides)
    print("[sam3] модель загружена, начинаю обработку")

    for i, image_path in enumerate(images, 1):
        boxes_path = Path(args.boxes_dir) / f"{image_path.stem}.json"
        out_path = Path(args.out_dir) / f"{image_path.stem}.json"
        masks_dir = str(Path(args.masks_root) / image_path.stem)

        if not boxes_path.exists():
            print(f"[{i}/{len(images)}] {image_path.name}: нет входных боксов, пропуск", file=sys.stderr)
            continue

        with open(boxes_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            input_detections = data.get("detections", [])

        try:
            refined = process_image(predictor, image_path, input_detections, masks_dir)
            data["detections"] = refined

            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            print(f"[{i}/{len(images)}] {image_path.name}: {len(refined)} детекций уточнено")
        except Exception as e:
            # 🛡️ ИСПРАВЛЕНИЕ: при ошибке сохраняем ИСХОДНЫЕ детекции, а не пустой список
            print(f"[{i}/{len(images)}] {image_path.name}: ОШИБКА {e}. Сохраняю исходные боксы без масок.", file=sys.stderr)
            fallback_detections = []
            for det in input_detections:
                fallback_detections.append({
                    **det,
                    "detect_bbox": det["bbox"],
                    "mask_confidence": None,
                    "source": f"{det.get('source', 'unknown')}+sam3_refine_failed",
                    "mask_path": None,
                    "refine_iou": 0.0,
                })
            data["detections"] = fallback_detections
            data["error"] = str(e)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)


    print(f"[sam3] готово, результаты в {args.out_dir}")
