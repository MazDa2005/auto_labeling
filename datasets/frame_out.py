"""Extract a repeatable sample of frames without duplicating an existing run."""
import argparse
import hashlib
import math
import os
from pathlib import Path

import cv2


def save_video_frames_incremental(video_path, output_folder, fps=1):
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Частота кадров должна быть положительной")
    video_path = Path(video_path)
    output = Path(output_folder)
    output.mkdir(parents=True, exist_ok=True)
    with video_path.open("rb") as source:
        digest = hashlib.sha256()
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
        video_id = digest.hexdigest()[:16]

    capture = cv2.VideoCapture(str(video_path))
    saved = 0
    existing = 0
    try:
        if not capture.isOpened():
            raise ValueError("Не удалось открыть видео")
        source_fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(source_fps) or source_fps <= 0:
            raise ValueError("Не удалось определить частоту исходного видео")
        frequency = min(fps, source_fps)
        next_sample = 0
        frame_index = 0
        while capture.grab():
            if frame_index * frequency >= next_sample * source_fps:
                target = output / f"frame_{video_id}_{frame_index:09d}.jpg"
                if target.is_file():
                    existing += 1
                else:
                    ok, frame = capture.retrieve()
                    temporary = target.with_name("." + target.name)
                    try:
                        if not ok or not cv2.imwrite(str(temporary), frame):
                            raise OSError(f"Не удалось сохранить кадр {frame_index}")
                        os.replace(temporary, target)
                    finally:
                        temporary.unlink(missing_ok=True)
                    saved += 1
                next_sample += 1
            frame_index += 1
        if not frame_index:
            raise ValueError("В видео нет доступных кадров")
    finally:
        capture.release()
    print(f"Добавлено кадров: {saved}. Уже извлечено: {existing}.")
    return saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, help="Путь к видеофайлу")
    parser.add_argument("--output", required=True, help="Папка для кадров")
    parser.add_argument("--fps", type=int, default=5, help="Кадров в секунду")
    args = parser.parse_args()
    save_video_frames_incremental(args.video, args.output, args.fps)
