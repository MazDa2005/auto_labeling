"""
Streamlit интерфейс для авто-разметки.
Запуск: streamlit run app.py

FastAPI бэкенд (server.py) поднимается автоматически в фоновом потоке
внутри этого же процесса
"""
import json
import random
import shutil
import socket
import threading
import time
from pathlib import Path

import requests
import streamlit as st
import uvicorn
import yaml
import pandas as pd
from backend.server import app as fastapi_app


# ── Настройки API ────────────────────────────────────────────────────────────
API_BASE = "http://localhost:8000"
from config.classes_schema import names_and_colors
from config.paths import (
    PROJECTS_DIR, default_classes_file, find_yolo_split_dir, list_class_files, project_names,
)
# Претрейны COCO как вариант «старой головы»
COCO_HEADS = {
    "COCO: yolo11n-seg (лёгкая)": "yolo11n-seg.pt",
    "COCO: yolo11s-seg (средняя)": "yolo11s-seg.pt",
    "COCO: yolo11m-seg (тяжёлая)": "yolo11m-seg.pt",
    "COCO: yolo11l-seg (тяжёлая)": "yolo11l-seg.pt",
}
def get_old_head_options(projects_with_runs: list[str]) -> dict[str, str]:
    """
    Единый список вариантов «старой головы»:
      - COCO-претрейны (yolo11*-seg.pt);
      - best.pt всех запусков всех проектов.
    Возвращает {отображаемая подпись: путь к весам}.
    """
    options: dict[str, str] = dict(COCO_HEADS)
    for proj in projects_with_runs:
        runs = api_get(f"/training-runs/{proj}").get("runs", [])
        for r in runs:
            options[f"{proj} / {r['name']}"] = r["weights_path"]
    return options

def _get_key(d: dict, key: str, default=None):
    """
    Поддержка ключей с пробелом:
    "classes" / "classes ", "name" / "name ", "index" / "index ".
    """
    if not isinstance(d, dict):
        return default

    if key in d:
        return d[key]

    if f"{key} " in d:
        return d[f"{key} "]

    return default


def load_class_names_from_file(path: str) -> list[str]:
    """
    Читает имена классов из classes.json или data.yaml.
    """
    p = Path(path)

    if not p.exists():
        raise FileNotFoundError(f"Файл классов не найден: {path}")

    if p.suffix.lower() in {".yaml", ".yml"}:
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}

        names = data.get("names", data.get("classes"))

        if isinstance(names, dict):
            return [
                str(names[k]).strip()
                for k in sorted(names, key=lambda x: int(str(x)))
            ]

        if isinstance(names, list):
            return [str(x).strip() for x in names]

        raise ValueError(f"В {path} нет поля names/classes")

    return names_and_colors(p)[0]


def load_class_colors_from_file(path: str) -> dict[str, str]:
    """
    Читает цвета классов из classes.json или data.yaml.
    """
    p = Path(path)

    if not p.exists():
        return {}

    if p.suffix.lower() in {".yaml", ".yml"}:
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}

        colors = data.get("colors")

        if isinstance(colors, dict):
            return {
                str(k).strip(): str(v).strip()
                for k, v in colors.items()
                if v
            }

        # Запасной вариант, если data.yaml хранит classes как список словарей
        classes = data.get("classes")
        if isinstance(classes, list):
            out = {}
            for c in classes:
                if isinstance(c, dict):
                    name = str(_get_key(c, "name", "")).strip()
                    color = str(_get_key(c, "color", "")).strip()
                    if name and color:
                        out[name] = color
            return out

        return {}

    return names_and_colors(p)[1]


def get_class_colors(project: str | None = None) -> dict[str, str]:
    """
    Возвращает цвета классов.
    Сначала пытается взять цвета из data.yaml проекта, потом из глобальных файлов.
    """
    candidates: list[Path] = []

    if project:
        candidates.append(PROJECTS_DIR / project / "dataset_yolo" / "data.yaml")
        candidates.append(default_classes_file(project))

    candidates.extend([
        default_classes_file(),
        Path("classes_master.json"),
        Path("data.yaml"),
    ])

    for path in candidates:
        colors = load_class_colors_from_file(str(path))
        if colors:
            return colors

    return {}

class _BackgroundUvicornServer(uvicorn.Server):
    def install_signal_handlers(self) -> None:
        pass


def _is_port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


@st.cache_resource(show_spinner=False)
def start_backend() -> bool:
    if _is_port_open("localhost", 8000):
        return True

    config = uvicorn.Config(fastapi_app, host="0.0.0.0", port=8000, log_level="warning")
    server = _BackgroundUvicornServer(config=config)
    thread = threading.Thread(target=server.run, daemon=True, name="fastapi-backend")
    thread.start()

    for _ in range(20):
        if _is_port_open("localhost", 8000):
            return True
        time.sleep(0.25)

    st.error("❌ Не удалось поднять встроенный FastAPI сервер за отведённое время.")
    return False



# Вспомогательные функции

def api_post(endpoint: str, data: dict) -> dict:
    """Отправить POST запрос к API."""
    try:
        response = requests.post(f"{API_BASE}{endpoint}", json=data, timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.ConnectionError:
        st.error("Не удалось подключиться к API серверу. Запустите: `python server.py`")
        st.stop()
    except requests.exceptions.HTTPError as e:
        st.error(f"HTTP ошибка: {e}")
        return {}


def api_get(endpoint: str) -> dict:
    """Отправить GET запрос к API."""
    try:
        response = requests.get(f"{API_BASE}{endpoint}", timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.ConnectionError:
        st.error("Не удалось подключиться к API серверу.")
        st.stop()


def get_projects() -> list[str]:
    """Получить список проектов."""
    return project_names()


def get_review_files(project: str) -> list[Path]:
    """Получить файлы для ручной проверки."""
    review_dir = PROJECTS_DIR / project / "ann" / "review"
    if review_dir.exists():
        return sorted([f for f in review_dir.glob("*.json") if not f.name.startswith("_")])
    return []


def get_project_stats(project: str) -> dict:
    """Подсчитывает статистику по проекту: сколько в review, clean, и детекций по статусам."""
    project_dir = PROJECTS_DIR / project

    review_dir = project_dir / "ann" / "review"
    clean_dir = project_dir / "ann" / "clean"

    review_files = []
    if review_dir.exists():
        review_files = [f for f in review_dir.glob("*.json") if not f.name.startswith("_")]

    clean_files = []
    if clean_dir.exists():
        clean_files = [f for f in clean_dir.glob("*.json") if not f.name.startswith("_")]

    total_images = len(review_files) + len(clean_files)

    total_accepted = 0
    total_needs_review = 0
    total_rejected = 0

    for json_file in review_files:
        with open(json_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        for det in data.get("detections", []):
            bucket = det.get("qc_bucket", "accepted")
            if bucket == "accepted":
                total_accepted += 1
            elif bucket == "needs_review":
                total_needs_review += 1
            elif bucket == "rejected":
                total_rejected += 1

    for json_file in clean_files:
        with open(json_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        for det in data.get("detections", []):
            bucket = det.get("qc_bucket", "accepted")
            if bucket == "accepted":
                total_accepted += 1
            elif bucket == "needs_review":
                total_needs_review += 1
            elif bucket == "rejected":
                total_rejected += 1

    return {
        "review_count": len(review_files),
        "clean_count": len(clean_files),
        "total_images": total_images,
        "accepted": total_accepted,
        "needs_review": total_needs_review,
        "rejected": total_rejected,
    }


def find_annotated_image(stem: str, project: str) -> Path | None:
    """Найти картинку с наложенными боксами/масками (после QC)."""
    project_dir = PROJECTS_DIR / project
    for bucket in ["review", "clean"]:
        annotated = project_dir / "ann" / bucket / f"{stem}_annotated.jpg"
        if annotated.exists():
            return annotated
    return None


def find_original_image(stem: str, project: str) -> Path | None:
    """Найти оригинальный кадр без разметки поверх."""
    frames_dir = PROJECTS_DIR / project / "frames"
    if frames_dir.exists():
        for ext in [".jpg", ".jpeg", ".png"]:
            candidate = frames_dir / f"{stem}{ext}"
            if candidate.exists():
                return candidate
    return None


def find_image(stem: str, project: str) -> Path | None:
    """Найти картинку для отображения (аннотированная в приоритете, иначе оригинал)."""
    return find_annotated_image(stem, project) or find_original_image(stem, project)


def move_to_clean(stem: str, project: str):
    """Перенести картинку из review в clean."""
    project_dir = PROJECTS_DIR / project
    review_dir = project_dir / "ann" / "review"
    clean_dir = project_dir / "ann" / "clean"
    clean_dir.mkdir(parents=True, exist_ok=True)
    (clean_dir / "masks").mkdir(parents=True, exist_ok=True)

    json_src = review_dir / f"{stem}.json"
    if json_src.exists():
        shutil.move(str(json_src), str(clean_dir / json_src.name))

    ann_src = review_dir / f"{stem}_annotated.jpg"
    if ann_src.exists():
        shutil.move(str(ann_src), str(clean_dir / ann_src.name))

    src_masks = review_dir / "masks"
    dst_masks = clean_dir / "masks"
    if src_masks.exists():
        for mask in src_masks.glob(f"{stem}_*"):
            shutil.move(str(mask), str(dst_masks / mask.name))

    # Обновляем mask_path в JSON — старый путь (review/masks/...) больше не существует
    dst_json = clean_dir / f"{stem}.json"
    if dst_json.exists():
        with open(dst_json, "r", encoding="utf-8") as f:
            data = json.load(f)
        changed = False
        for det in data.get("detections", []):
            mp = det.get("mask_path")
            if mp and not Path(mp).exists():
                cand = dst_masks / Path(mp).name
                if cand.exists():
                    det["mask_path"] = str(cand.resolve())
                    changed = True
        if changed:
            with open(dst_json, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)


def has_yolo_dataset(project: str) -> bool:
    """Есть ли у проекта готовый YOLO-датасет (в любом из двух макетов)."""
    dataset_dir = PROJECTS_DIR / project / "dataset_yolo"
    if not dataset_dir.exists():
        return False
    train_images, _ = find_yolo_split_dir(dataset_dir, "train")
    return train_images is not None


def load_class_colors() -> dict[str, str]:
    """Загрузить цвета классов из classes.json / data.yaml."""
    return get_class_colors(None)



# ── Навигация ────────────────────────────────────────────────────────────────
