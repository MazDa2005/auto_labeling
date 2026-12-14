"""
benchmark_student.py — оценка обученной student-модели по двум осям:

1. КАЧЕСТВО: precision/recall/mAP50/mAP50-95, общие и по каждому классу
   отдельно (через ultralytics model.val() на val-сплите датасета).

2. СКОРОСТЬ: FPS на одном потоке и при N параллельных потоках одновременно —
   симуляция нескольких камер. Каждый поток — ОТДЕЛЬНЫЙ ПРОЦЕСС со своим
   экземпляром модели (multiprocessing, не threading): так безопаснее
   (не шарим один объект YOLO между потоками) и реалистичнее отражает
   реальный деплой, где каждая камера — независимый воркер.

Пример запуска:
    python benchmark_student.py \
        --weights projects/my_project/runs/run_1/weights/best.pt \
        --data-yaml projects/my_project/dataset_yolo/data.yaml \
        --sample-images-dir projects/my_project/dataset_yolo/images/val \
        --streams 1,2,4,8 \
        --duration 15 \
        --output-json benchmark_result.json
"""
import argparse
import json
import multiprocessing as mp
from queue import Empty
import time
from pathlib import Path

from ultralytics import YOLO

def benchmark_quality(weights: str, data_yaml: str, imgsz: int, device: str, *,
                      plots: bool = False, plots_dir: Path | None = None,
                      val_conf: float | None = None) -> dict:
    model = YOLO(weights)
    options = {"data": data_yaml, "imgsz": imgsz, "device": device, "verbose": False, "plots": plots}
    if plots and plots_dir is not None:
        options.update(project=str(plots_dir.resolve().parent), name=plots_dir.name, exist_ok=True)
    if val_conf is not None:
        options["conf"] = val_conf
    metrics = model.val(**options)
    names = model.names
    has_seg = hasattr(metrics, "seg")

    try:
        class_indices = metrics.box.ap_class_index
    except Exception:
        class_indices = list(range(len(names)))

    per_class = {}
    for i, cls_id in enumerate(class_indices):
        cls_name = names[int(cls_id)]
        entry = {
            "precision": float(metrics.box.p[i]) if i < len(metrics.box.p) else None,
            "recall": float(metrics.box.r[i]) if i < len(metrics.box.r) else None,
            "mAP50": float(metrics.box.ap50[i]) if i < len(metrics.box.ap50) else None,
            "mAP50-95": float(metrics.box.ap[i]) if i < len(metrics.box.ap) else None,
        }
        if has_seg:
            entry.update({
                "mask_precision": float(metrics.seg.p[i]) if i < len(metrics.seg.p) else None,
                "mask_recall": float(metrics.seg.r[i]) if i < len(metrics.seg.r) else None,
                "mask_mAP50": float(metrics.seg.ap50[i]) if i < len(metrics.seg.ap50) else None,
                "mask_mAP50-95": float(metrics.seg.ap[i]) if i < len(metrics.seg.ap) else None,
            })
        per_class[cls_name] = entry

    overall = {
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "mAP50": float(metrics.box.map50),
        "mAP50-95": float(metrics.box.map),
    }
    if has_seg:
        overall.update({
            "mask_precision": float(metrics.seg.mp),
            "mask_recall": float(metrics.seg.mr),
            "mask_mAP50": float(metrics.seg.map50),
            "mask_mAP50-95": float(metrics.seg.map),
        })
    report = {"overall": overall, "per_class": per_class}
    if plots:
        confusion = getattr(metrics, "confusion_matrix", None)
        counts = getattr(confusion, "matrix", None)
        if counts is not None:
            labels = [names[index] for index in sorted(names)] if isinstance(names, dict) else list(names)
            if len(counts) == len(labels) + 1:
                labels.append("background")
            if counts.shape == (len(labels), len(labels)):
                report["confusion_matrix"] = {"labels": labels, "counts": counts.astype(int).tolist(),
                                              "axes": ["predicted", "ground_truth"]}
    return report

def _stream_worker(weights: str, sample_images: list[str], imgsz: int, device: str,
                    duration: float, conf: float, result_queue: mp.Queue) -> None:
    """Один 'поток камеры' — отдельный процесс со своим экземпляром модели."""
    import cv2

    model = YOLO(weights)
    images = [image for path in sample_images[:4] if (image := cv2.imread(path)) is not None]
    if not images:
        raise RuntimeError("Не удалось декодировать кадры для бенчмарка")
    frames = 0
    start = time.monotonic()
    while time.monotonic() - start < duration:
        model.predict(images[frames % len(images)], imgsz=imgsz, device=device, conf=conf, verbose=False)
        frames += 1
    elapsed = time.monotonic() - start

    result_queue.put({"frames": frames, "elapsed": elapsed})


def benchmark_speed(weights: str, sample_images_dir: str, imgsz: int, device: str,
                     stream_counts: list[int], duration: float, conf: float,
                     max_sample_images: int = 50, mode: str = "shared") -> dict:
    sample_images = sorted(
        str(p) for p in Path(sample_images_dir).glob("*")
        if p.suffix.lower() in (".jpg", ".jpeg", ".png")
    )[:max_sample_images]

    if not sample_images:
        raise ValueError(f"Нет картинок для бенчмарка в {sample_images_dir}")

    if not stream_counts or any(not 1 <= count <= 16 for count in stream_counts) or not 0 < duration <= 120:
        raise ValueError("Укажите 1–16 потоков и длительность до 120 секунд")
    model = YOLO(weights) if mode == "shared" else None
    if mode == "shared":
        import cv2

    results = {}
    for n_streams in stream_counts:
        if model is not None:
            batch = [cv2.imread(sample_images[index % len(sample_images)]) for index in range(n_streams)]
            if any(image is None for image in batch):
                raise RuntimeError("Не удалось декодировать кадр для бенчмарка")
            model.predict(batch, imgsz=imgsz, device=device, conf=conf, verbose=False)
            started = time.monotonic()
            total_frames = 0
            while time.monotonic() - started < duration:
                model.predict(batch, imgsz=imgsz, device=device, conf=conf, verbose=False)
                total_frames += len(batch)
            max_elapsed = time.monotonic() - started
        else:
            result_queue = mp.Queue()
            procs = []
            deadline = time.monotonic() + duration + 90
            try:
                for index in range(n_streams):
                    ordered = sample_images[index:] + sample_images[:index]
                    process = mp.Process(
                        target=_stream_worker,
                        args=(weights, ordered, imgsz, device, duration, conf, result_queue),
                    )
                    process.start()
                    procs.append(process)
                samples = []
                while len(samples) < len(procs):
                    if any(process.exitcode not in (0, None) for process in procs):
                        raise RuntimeError("Один из процессов бенчмарка завершился с ошибкой")
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Не получены результаты всех процессов бенчмарка")
                    try:
                        samples.append(result_queue.get(timeout=0.25))
                    except Empty:
                        if all(process.exitcode is not None for process in procs):
                            raise RuntimeError("Бенчмарк завершён без результатов всех потоков") from None
                total_frames = sum(sample["frames"] for sample in samples)
                max_elapsed = max(sample["elapsed"] for sample in samples)
            finally:
                for process in procs:
                    process.join(timeout=1)
                    if process.is_alive():
                        process.terminate()
                        process.join()
                result_queue.close()

        aggregate_fps = total_frames / max_elapsed if max_elapsed else 0.0
        per_stream_fps = aggregate_fps / n_streams if n_streams else 0.0

        results[str(n_streams)] = {
            "total_frames": total_frames,
            "aggregate_fps": round(aggregate_fps, 2),
            "per_stream_fps": round(per_stream_fps, 2),
        }
        print(f"[bench] {n_streams} поток(ов): суммарно {aggregate_fps:.1f} FPS "
              f"({per_stream_fps:.1f} FPS на поток)")

    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True, help="Путь к best.pt")
    p.add_argument("--data-yaml", required=True, help="data.yaml датасета (для метрик качества)")
    p.add_argument("--sample-images-dir", required=True,
                    help="Папка с картинками для бенчмарка скорости (например, images/val)")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="0", help="'0' для GPU, 'cpu' для CPU")
    p.add_argument("--streams", default="1,2,4,8",
                    help="Через запятую: сколько параллельных потоков тестировать")
    p.add_argument("--duration", type=float, default=15.0,
                    help="Секунд на каждую конфигурацию потоков")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--speed-mode", choices=("shared", "independent"), default="shared")
    p.add_argument("--plots", action="store_true", help="Save validation plots and raw confusion counts")
    p.add_argument("--plots-dir", type=Path, default=None)
    p.add_argument("--val-conf", type=float, default=None, help="Override validator confidence independently of the speed test")
    p.add_argument("--skip-quality", action="store_true", help="Пропустить метрики качества")
    p.add_argument("--skip-speed", action="store_true", help="Пропустить бенчмарк скорости")
    p.add_argument("--output-json", default=None)
    args = p.parse_args()

    result = {"weights": args.weights, "imgsz": args.imgsz, "device": args.device, "speed_mode": args.speed_mode}

    if not args.skip_quality:
        print("[bench] === Метрики качества ===")
        result["quality"] = benchmark_quality(
            args.weights, args.data_yaml, args.imgsz, args.device,
            plots=args.plots, plots_dir=args.plots_dir, val_conf=args.val_conf,
        )
        print(f"[bench] Общий mAP50={result['quality']['overall']['mAP50']:.3f}, "
              f"mAP50-95={result['quality']['overall']['mAP50-95']:.3f}")
        if "mask_mAP50" in result["quality"]["overall"]:
            print(f"[bench] Маски: mAP50={result['quality']['overall']['mask_mAP50']:.3f}, "
                  f"mAP50-95={result['quality']['overall']['mask_mAP50-95']:.3f}")
        print("[bench] По классам:")
        for cls_name, m in result["quality"]["per_class"].items():
            print(f"  {cls_name:24s} P={m['precision']:.3f} R={m['recall']:.3f} "
                  f"mAP50={m['mAP50']:.3f} mAP50-95={m['mAP50-95']:.3f}")

    if not args.skip_speed:
        print("\n[bench] === Скорость (FPS) ===")
        stream_counts = [int(s.strip()) for s in args.streams.split(",") if s.strip()]
        result["speed"] = benchmark_speed(
            args.weights, args.sample_images_dir, args.imgsz, args.device,
            stream_counts, args.duration, args.conf, mode=args.speed_mode,
        )

    if args.output_json:
        Path(args.output_json).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[bench] Результат сохранён: {args.output_json}")


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
