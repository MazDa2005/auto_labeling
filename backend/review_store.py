"""Read and update existing review annotations without loading ML libraries."""
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import RLock

from config.paths import project_names, project_path

_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
_LOCK = RLock()


class ReviewError(ValueError):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def _inside(path, parent):
    try:
        resolved = path.resolve()
        resolved.relative_to(parent.resolve())
    except (ValueError, OSError):
        raise ReviewError(404, "Файл не найден") from None
    return resolved


def _child(parent, name):
    if not name or name in {".", ".."} or any(char in name for char in "/\\:"):
        raise ReviewError(404, "Файл не найден")
    return _inside(parent / name, parent)


class ReviewStore:
    def __init__(self, projects):
        self.projects = projects

    def projects_list(self):
        return project_names(self.projects)

    def project(self, name):
        try:
            path = project_path(name, self.projects)
        except ValueError as error:
            raise ReviewError(404, "Проект не найден") from error
        if not path.is_dir():
            raise ReviewError(404, "Проект не найден")
        return path

    def queue(self, project):
        root = self.project(project)
        return {
            bucket: [
                path.stem for path in sorted(_inside(root / "ann" / bucket, root).glob("*.json"))
                if path.is_file() and not path.name.startswith("_") and not path.is_symlink()
            ]
            for bucket in ("review", "clean")
        }

    def _read(self, project, frame, bucket):
        if bucket not in {"review", "clean"} or frame.startswith("_"):
            raise ReviewError(404, "Кадр не найден")
        folder = _inside(project / "ann" / bucket, project)
        path = _child(folder, frame + ".json")
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            raise ReviewError(404, "Кадр уже перенесён или не существует") from None
        try:
            data = json.loads(raw)
            if not isinstance(data, dict) or not isinstance(data.get("detections"), list):
                raise ValueError
        except ValueError:
            raise ReviewError(422, "Файл аннотаций повреждён") from None
        return path, data, hashlib.sha256(raw).hexdigest()

    def frame(self, project, frame, bucket):
        _, data, revision = self._read(self.project(project), frame, bucket)
        return {
            "revision": revision,
            "warning": data.get("review_warning"),
            "detections": [
                {key: det.get(key) for key in ("class", "bbox", "polygon", "confidence", "qc_bucket", "qc_reason")}
                | {"has_mask": bool(det.get("mask_path"))}
                for det in data["detections"]
            ],
        }

    def media(self, project, frame, bucket, mask_index=None):
        root = self.project(project)
        _, data, _ = self._read(root, frame, bucket)
        if mask_index is not None:
            detections = data["detections"]
            if not 0 <= mask_index < len(detections):
                raise ReviewError(404, "Маска не найдена")
            stored = detections[mask_index].get("mask_path")
            if not stored:
                raise ReviewError(404, "Маска не найдена")
            name = Path(stored.replace("\\", "/")).name
            for source in (bucket, "review", "clean"):
                parent = _inside(root / "ann" / source / "masks", root)
                candidate = _child(parent, name)
                if candidate.is_file() and candidate.suffix.lower() == ".png":
                    return candidate
            raise ReviewError(404, "Маска не найдена")
        frames = _inside(root / "frames", root)
        stored = str(data.get("image") or "").replace("\\", "/")
        filename = Path(stored).name
        candidates = [filename] if Path(filename).suffix.lower() in _IMAGE_EXTENSIONS else []
        candidates.extend(frame + ext for ext in sorted(_IMAGE_EXTENSIONS))
        for name in candidates:
            candidate = _child(frames, name)
            if candidate.is_file():
                return candidate
        raise ReviewError(404, "Исходный кадр не найден")

    def reopen(self, project, frame, revision, request_recheck=True):
        root = self.project(project)
        with _LOCK:
            path, data, current = self._read(root, frame, "clean")
            if revision != current:
                raise ReviewError(409, "Кадр изменился. Откройте его заново")
            destination = _child(_inside(root / "ann" / "review", root), path.name)
            if destination.exists():
                raise ReviewError(409, "Кадр уже есть в очереди проверки")
            destination.parent.mkdir(parents=True, exist_ok=True)
            for detection in data["detections"]:
                if request_recheck and detection.get("qc_bucket", "accepted") == "accepted":
                    detection["qc_bucket"] = "needs_review"
                    detection["qc_reason"] = "Возвращена выборочным контролем"
            revision = self._write_annotation(path, data, destination)
            return {"reopened": True, "revision": revision}

    @staticmethod
    def _write_annotation(path, data, destination=None):
        content = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
        temporary = None
        try:
            with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
                temporary = Path(handle.name)
                handle.write(content)
            os.replace(temporary, path)
            if destination is not None:
                os.replace(path, destination)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return hashlib.sha256(content).hexdigest()

    @staticmethod
    def _polygon_bbox(points):
        if not 3 <= len(points) <= 128 or any(
            len(point) != 2 or any(not math.isfinite(value) or value < 0 for value in point)
            for point in points
        ):
            raise ReviewError(422, "Укажите от 3 до 128 точек внутри кадра")
        if len(set(map(tuple, points))) != len(points):
            raise ReviewError(422, "Точки контура должны быть разными")
        xs, ys = zip(*points)
        edges = list(zip(points, points[1:] + points[:1]))

        def cross(a, b, c):
            return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

        for index, (a, b) in enumerate(edges):
            for other in range(index + 2, len(edges)):
                if index == 0 and other == len(edges) - 1:
                    continue
                c, d = edges[other]
                if cross(a, b, c) * cross(a, b, d) < 0 and cross(c, d, a) * cross(c, d, b) < 0:
                    raise ReviewError(422, "Контур не должен пересекать себя")
        area = abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in edges)) / 2
        if area < 1:
            raise ReviewError(422, "Контур должен охватывать объект")
        return [min(xs), min(ys), max(xs), max(ys)]

    def save(self, project, frame, revision, edits, finish, confirm_empty=False):
        root = self.project(project)
        with _LOCK:
            path, data, current = self._read(root, frame, "review")
            if current != revision:
                raise ReviewError(409, "Кадр изменился. Откройте его заново")
            detections = data["detections"]
            original_count = len(detections)
            seen = set()
            for edit in edits:
                index = edit["index"]
                status = edit["status"]
                if index is None:
                    if not edit["label"] or (edit.get("bbox") is None and edit.get("polygon") is None) or status != "accepted":
                        raise ReviewError(422, "Для нового объекта нужны класс и рамка")
                    detection = {"class": edit["label"], "source": "manual_review"}
                    detections.append(detection)
                else:
                    if index in seen or not 0 <= index < original_count:
                        raise ReviewError(422, "Некорректный номер детекции")
                    seen.add(index)
                    detection = detections[index]
                    if edit["label"]:
                        detection["class"] = edit["label"]
                polygon = edit.get("polygon")
                bbox = edit.get("bbox")
                if polygon is not None:
                    bbox = self._polygon_bbox(polygon)
                if bbox is not None:
                    if (
                        len(bbox) != 4 or any(not math.isfinite(value) for value in bbox)
                        or not (0 <= bbox[0] < bbox[2] and 0 <= bbox[1] < bbox[3])
                    ):
                        raise ReviewError(422, "Некорректная рамка")
                    width, height = data.get("width"), data.get("height")
                    if (width and bbox[2] > width) or (height and bbox[3] > height):
                        raise ReviewError(422, "Контур или рамка выходят за границы кадра")
                    if polygon is not None or bbox != detection.get("bbox") or edit.get("geometry") == "bbox":
                        detection["bbox"] = bbox
                        detection["mask_path"] = None
                        detection["mask_area"] = None
                        if polygon is None:
                            detection.pop("polygon", None)
                        else:
                            detection["polygon"] = polygon
                detection["qc_bucket"] = status
                detection["qc_reason"] = "решение ручной проверки"
            if finish:
                if any(det.get("qc_bucket") == "needs_review" for det in detections):
                    raise ReviewError(422, "На кадре остались объекты на проверку")
                if not any(det.get("qc_bucket", "accepted") == "accepted" for det in detections) and not confirm_empty:
                    raise ReviewError(422, "Подтвердите кадр без объектов")
                destination = _child(_inside(root / "ann" / "clean", root), path.name)
                if destination.exists():
                    raise ReviewError(409, "Кадр с таким именем уже есть среди проверенных")
                destination.parent.mkdir(parents=True, exist_ok=True)
            revision = self._write_annotation(path, data, destination if finish else None)
            return {"revision": revision, "finished": finish}
