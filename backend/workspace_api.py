"""Browser-only operations complementing the existing task API."""
import os
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile, mkdtemp

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel
from starlette.background import BackgroundTask

from backend.web_projects import merge_yolo_projects, upload_paths
from config.classes_schema import load_classes
from config.paths import PROJECTS_DIR, find_yolo_split_dir, list_class_files, project_names, project_path

router = APIRouter(prefix="/api/workspace", tags=["workspace"])


def validate(operation, *args):
    try:
        return operation(*args)
    except (OSError, ValueError, KeyError) as error:
        raise HTTPException(422, str(error)) from error


@router.get("/projects")
def projects():
    return [
        {
            "name": name,
            "review": len([p for p in (project_path(name) / "ann" / "review").glob("*.json") if not p.name.startswith("_")]),
            "clean": len([p for p in (project_path(name) / "ann" / "clean").glob("*.json") if not p.name.startswith("_")]),
            "dataset": (project_path(name) / "dataset_yolo" / "data.yaml").is_file(),
            "val_images": str(find_yolo_split_dir(project_path(name) / "dataset_yolo", "val")[0] or ""),
            "frames": (project_path(name) / "frames").is_dir(),
            "video": (project_path(name) / "video.mp4").is_file(),
        }
        for name in project_names()
    ]


@router.get("/classes")
def classes(project: str | None = None):
    files = validate(list_class_files, project)
    result = []
    for file in files:
        path = Path(file)
        try:
            records = load_classes(path)
        except (ValueError, OSError) as error:
            result.append({"path": file, "name": path.name, "error": str(error), "classes": []})
        else:
            result.append({
                "path": file, "name": path.name, "classes": [record["name"] for record in records],
                "colors": {record["name"]: record["color"] for record in records if isinstance(record.get("color"), str)},
            })
    if project and result:
        dataset_yaml = validate(project_path, project) / "dataset_yolo" / "data.yaml"
        if dataset_yaml.is_file():
            import yaml

            try:
                data = yaml.safe_load(dataset_yaml.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError, yaml.YAMLError):
                data = None
            if isinstance(data, dict) and isinstance(data.get("colors"), dict):
                result[0]["colors"] = {**data["colors"], **result[0].get("colors", {})}
    return result


@router.get("/project-path/{project}")
def location(project: str):
    return {"path": str(validate(project_path, project))}


@router.put("/upload/{project}/{kind}/{filename}")
async def upload(project: str, kind: str, filename: str, request: Request):
    path, result = validate(upload_paths, project, kind, filename)
    try:
        path.resolve().relative_to(PROJECTS_DIR.resolve())
    except ValueError as error:
        raise HTTPException(422, "Папка загрузки находится вне projects") from error
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            total = 0
            async for chunk in request.stream():
                total += len(chunk)
                if total > 2 * 1024**3:
                    raise HTTPException(413, "Файл больше 2 ГиБ")
                handle.write(chunk)
        if not total:
            raise HTTPException(422, "Пустой файл")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return {"path": str(path), "output": str(result) if result else None}


@router.get("/artifact")
def artifact(path: str):
    candidate = Path(path).resolve()
    try:
        parts = candidate.relative_to(PROJECTS_DIR.resolve()).parts
    except ValueError as error:
        raise HTTPException(404, "Результат не найден") from error
    if len(parts) < 3 or parts[1] not in {"test_uploads", "merged_models", "benchmarks"} or not candidate.is_file():
        raise HTTPException(404, "Результат не найден")
    if candidate.suffix.lower() not in {".jpg", ".png", ".mp4", ".avi", ".json", ".pt", ".onnx"}:
        raise HTTPException(404, "Результат не найден")
    return FileResponse(candidate)


@router.get("/dataset/{project}")
def dataset(project: str):
    root = validate(project_path, project) / "dataset_yolo"
    if not (root / "data.yaml").is_file():
        raise HTTPException(404, "Датасет не найден")
    temporary = mkdtemp(prefix="auto-labeling-dataset-")
    try:
        path = shutil.make_archive(str(Path(temporary) / "dataset"), "zip", root)
    except BaseException:
        shutil.rmtree(temporary)
        raise
    return FileResponse(path, filename=f"{project}_dataset.zip", background=BackgroundTask(shutil.rmtree, temporary))


class MergeDatasetsRequest(BaseModel):
    projects: list[str]
    output_project: str
    val_ratio: float = 0.2
    test_ratio: float = 0.0


@router.post("/merge-datasets")
def merge(request: MergeDatasetsRequest):
    return validate(merge_yolo_projects, request.projects, request.output_project, request.val_ratio, request.test_ratio)
