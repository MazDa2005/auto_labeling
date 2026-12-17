import time
import multiprocessing as mp
from pathlib import Path
from ultralytics import YOLO

def benchmark_quality(weights, data_yaml, imgsz, device):
    print("[bench] === Quality Metrics ===")
    model = YOLO(weights)
    metrics = model.val(data=data_yaml, imgsz=imgsz, device=device)
    
    print(f"[bench] Overall mAP50={metrics.box.map50:.3f}, mAP50-95={metrics.box.map:.3f}")
    if hasattr(metrics, "seg"):
        print(f"[bench] Masks: mAP50={metrics.seg.map50:.3f}, mAP50-95={metrics.seg.map:.3f}")
    
    print("\n[bench] Per-class metrics:")
    names = model.names
    for i, cls_id in enumerate(metrics.box.ap_class_index):
        cls_name = names[int(cls_id)]
        p = metrics.box.p[i] if i < len(metrics.box.p) else 0
        r = metrics.box.r[i] if i < len(metrics.box.r) else 0
        m50 = metrics.box.ap50[i] if i < len(metrics.box.ap50) else 0
        m5095 = metrics.box.ap[i] if i < len(metrics.box.ap) else 0
        print(f"  {cls_name:24s} P={p:.3f} R={r:.3f} mAP50={m50:.3f} mAP50-95={m5095:.3f}")

def _stream_worker(weights, sample_images, imgsz, device, duration, conf, result_queue):
    import cv2
    model = YOLO(weights)
    imgs = [cv2.imread(p) for p in sample_images]
    imgs = [im for im in imgs if im is not None]
    if not imgs:
        result_queue.put({"frames": 0, "elapsed": 0.0})
        return

    frames = 0
    idx = 0
    start = time.time()
    while time.time() - start < duration:
        img = imgs[idx % len(imgs)]
        model.predict(img, imgsz=imgsz, device=device, conf=conf, verbose=False)
        frames += 1
        idx += 1
    result_queue.put({"frames": frames, "elapsed": time.time() - start})

def benchmark_speed(weights, sample_images_dir, imgsz, device, stream_counts, duration, conf):
    print("\n[bench] === Speed (FPS) ===")
    sample_images = sorted(str(p) for p in Path(sample_images_dir).glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))[:50]
    if not sample_images:
        raise ValueError(f"No images found in {sample_images_dir}")

    for n_streams in stream_counts:
        result_queue = mp.Queue()
        procs = [mp.Process(target=_stream_worker, args=(weights, sample_images, imgsz, device, duration, conf, result_queue)) for _ in range(n_streams)]
        
        for p in procs: p.start()
        for p in procs: p.join()

        total_frames, max_elapsed = 0, 0.0
        while not result_queue.empty():
            r = result_queue.get()
            total_frames += r["frames"]
            max_elapsed = max(max_elapsed, r["elapsed"])

        fps = total_frames / max_elapsed if max_elapsed else 0
        print(f"[bench] {n_streams} stream(s): aggregate {fps:.1f} FPS ({fps/n_streams:.1f} FPS per stream)")

if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    
    # --- SETTINGS ---
    WEIGHTS = "/home/iet/iet-share/auto_labeling/projects/merged_v3/runs/run_2/weights/best.pt"
    DATA_YAML = "/home/iet/iet-share/auto_labeling/projects/merged_v3/runs/data.yaml"
    IMAGES_DIR = "/home/iet/iet-share/auto_labeling/projects/merged_v3/dataset_yolo/val/images"
    
    IMGSZ = 640
    DEVICE = "0" # '0' for GPU, 'cpu' for CPU
    STREAMS = [1, 2, 4, 8]
    DURATION = 10.0
    CONF = 0.25
    
    # Run
    benchmark_quality(WEIGHTS, DATA_YAML, IMGSZ, DEVICE)
    benchmark_speed(WEIGHTS, IMAGES_DIR, IMGSZ, DEVICE, STREAMS, DURATION, CONF)