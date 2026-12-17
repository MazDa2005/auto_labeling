"""
FastAPI сервер для фоновых задач пайплайна.
Запуск: uvicorn server:app --host 0.0.0.0 --port 8000
"""
import json
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.job_queue import JobQueue, QueueFull
from backend.review_api import router as review_router
from backend.workspace_api import router as workspace_router
from config.classes_schema import load_classes
from config.paths import (
    PIPELINE_CONFIG, PROJECTS_DIR, ROOT, default_classes_file, project_names,
    project_path, remember_project_classes, resolve_classes_file,
)

app = FastAPI(title="Auto-Labeling Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

TASKS = {}
JOBS = JobQueue()
WEB_DIR = ROOT / "frontend" / "web"
app.include_router(review_router)
app.include_router(workspace_router)
app.mount("/review-assets", StaticFiles(directory=WEB_DIR), name="review-assets")


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(WEB_DIR / "workspace.html", headers={"Cache-Control": "no-store"})


@app.get("/review", include_in_schema=False)
def review_page():
    return FileResponse(WEB_DIR / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/health")
def health():
    return {"status": "ok"}



class TaskStatus(BaseModel):
    task_id: str
    status: str  #
    stage: Optional[str] = None
    progress: float = 0.0
    message: str = ""
    result: Optional[dict] = None


class ExtractFramesRequest(BaseModel):
    project: str
    fps: int = 5

class PipelineRequest(BaseModel):
    project: str
    classes: Optional[list[str]] = None
    classes_file: str | None = None

class MergeProjectsRequest(BaseModel):
    projects: list[str]
    output_project: str
    classes_file: Optional[str] = None

class ConvertRequest(BaseModel):
    project: str
    classes_file: str | None = None
    val_ratio: Optional[float] = None
    label_format: Literal["detect", "segment"] = "segment"

class TrainModelRequest(BaseModel):
    project: str
    run_name: str
    base_model: str = "yolo11n-seg.pt"
    epochs: int = 100
    imgsz: int = 640
    batch: int = 16
    device: str = "0"
    data_yaml: Optional[str] = None


class TrainHeadRequest(TrainModelRequest):
    patience: int = 50


class TestModelRequest(BaseModel):
    weights_path: str
    input_path: str
    output_path: str
    data_yaml: Optional[str] = None
    project: Optional[str] = None
    classes_file: str = Field(default_factory=lambda: str(default_classes_file()))
    conf: float = 0.25


class BenchmarkRequest(BaseModel):
    weights: str
    data_yaml: str
    images_dir: str
    streams: str = "1,2,4,8"
    duration: int = 15
    conf: float = 0.25
    imgsz: int = 640
    speed_mode: Literal["shared", "independent"] = "shared"
    plots: bool = False


class BuildMergedModelRequest(BaseModel):
    old_weights: str
    new_weights: str
    save_path: str
    data_yaml: Optional[str] = None
    export_onnx: Optional[str] = None


class TestMergedModelRequest(BaseModel):
    merged_weights: str
    input_path: str
    output_path: str
    conf: float = 0.25
    imgsz: int = 640


class TestDualModelRequest(BaseModel):
    weights_old: str
    weights_new: str
    input_path: str
    output_path: str
    conf: float = 0.25
    cross_model_dedup: bool = False


def run_extract_frames(task_id: str, project: str, fps: int):
    project_dir = project_path(project)
    video_path = project_dir / "video.mp4"

    TASKS[task_id].status = "running"
    TASKS[task_id].stage = "extract_frames"
    TASKS[task_id].message = "Извлечение кадров..."

    cmd = [sys.executable, "-m", "datasets.frame_out", "--video", str(video_path), "--output", str(project_dir / "frames"), "--fps", str(fps)]

    try:
        result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=1800)
        if result.returncode != 0:
            TASKS[task_id].status = "failed"
            TASKS[task_id].message = f"Ошибка: {result.stderr[:500]}"
        else:
            TASKS[task_id].status = "done"
            TASKS[task_id].progress = 1.0
            TASKS[task_id].message = "Кадры извлечены"
    except Exception as e:
        TASKS[task_id].status = "failed"
        TASKS[task_id].message = str(e)


def run_pipeline(task_id: str, project: str, classes: list[str], classes_file: str):
    project_dir = project_path(project)
    TASKS[task_id].status = "running"
    TASKS[task_id].stage = "batch_label"
    TASKS[task_id].message = "Запуск детекции..."

    cmd = [sys.executable, "-m", "pipeline.batch_label",
           "--images-dir", str(project_dir / "frames"),
           "--classes", ",".join(classes),
           "--classes-file", classes_file,     # ← добавлено
           "--out-dir", str(project_dir / "ann"),
           "--config", str(PIPELINE_CONFIG)]
    try:
        result = subprocess.run(cmd, cwd=ROOT, timeout=86400)
        if result.returncode != 0:
            TASKS[task_id].status = "failed"
            TASKS[task_id].message = "Ошибка (см. docker compose logs)"
        else:
            remember_project_classes(project, Path(classes_file))
            TASKS[task_id].status = "done"
            TASKS[task_id].progress = 1.0
            TASKS[task_id].message = "Пайплайн завершен"
    except Exception as e:
        TASKS[task_id].status = "failed"
        TASKS[task_id].message = str(e)


def run_merge_projects(task_id: str, req: MergeProjectsRequest):
    project_paths = [str(project_path(p)) for p in req.projects]
    output_path = project_path(req.output_project)

    TASKS[task_id].status = "running"
    TASKS[task_id].stage = "merge_projects"
    TASKS[task_id].message = "Объединение аннотаций проектов..."

    cmd = [
        sys.executable, "-m", "datasets.merge_project_annotations",
        "--projects", *project_paths,
        "--output-project", str(output_path),
    ]

    # Передаём --classes-file только если он реально указан и файл существует
    if req.classes_file:
        cmd += ["--classes-file", req.classes_file]
    # Иначе скрипт сам соберёт classes.json из детекций проектов

    try:
        result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=600)
        if result.returncode != 0:
            TASKS[task_id].status = "failed"
            # Показываем реальный stderr вместо общей фразы
            err = result.stderr.strip().split("\n")[-3:] if result.stderr else ["без вывода"]
            TASKS[task_id].message = "Ошибка: " + " | ".join(err)
        else:
            TASKS[task_id].status = "done"
            TASKS[task_id].progress = 1.0
            TASKS[task_id].message = f"Объединено в {output_path}"
    except subprocess.TimeoutExpired:
        TASKS[task_id].status = "failed"
        TASKS[task_id].message = "Превышено время ожидания (10 минут)"
    except Exception as e:
        TASKS[task_id].status = "failed"
        TASKS[task_id].message = str(e)


def run_convert(task_id: str, req: ConvertRequest):
    project_dir = project_path(req.project)

    ann_dir = project_dir / "ann" / "clean"
    if not ann_dir.exists() and not (project_dir / "ann" / "review").exists():
        ann_dir = project_dir / "ann"

    TASKS[task_id].status = "running"
    TASKS[task_id].stage = "convert"
    TASKS[task_id].message = "Конвертация в YOLO..."

    cmd = [
        sys.executable,
        "-m", "datasets.convert_to_yolo_seg",
        "--annotations-dir", str(ann_dir),
        "--classes-file", req.classes_file,
        "--output-dir", str(project_dir / "dataset_yolo"),
        "--format", req.label_format
    ]

    # Если твой convert_to_yolo_seg.py поддерживает --val-ratio
    if req.val_ratio is not None:
        cmd += ["--val-ratio", str(req.val_ratio)]
    try:
        result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=600)
        if result.returncode != 0:
            TASKS[task_id].status = "failed"
            TASKS[task_id].message = f"Ошибка: {result.stderr[:500]}"
        else:
            TASKS[task_id].status = "done"
            TASKS[task_id].progress = 1.0
            TASKS[task_id].message = "Конвертация завершена"
    except Exception as e:
        TASKS[task_id].status = "failed"
        TASKS[task_id].message = str(e)

def run_train_model(task_id: str, req: TrainModelRequest):
    """
    Фоновая задача: обучение student-модели.
    """
    project_dir = project_path(req.project)
    dataset_dir = project_dir / "dataset_yolo"
    runs_dir = project_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    if req.data_yaml:
        data_yaml_path = Path(req.data_yaml)
    else:
        data_yaml_path = dataset_dir / "data.yaml"

    if not data_yaml_path.exists():
        TASKS[task_id].status = "failed"
        TASKS[task_id].message = f"data.yaml не найден: {data_yaml_path}"
        return

    progress_file = runs_dir / f"{req.run_name}_progress.json"
    log_file = runs_dir / f"{req.run_name}.log"

    TASKS[task_id].status = "running"
    TASKS[task_id].stage = "train_student"
    TASKS[task_id].message = "Запуск обучения..."

    cmd = [
        "conda", "run", "-n", "sam3", "--no-capture-output", "python", "-m", "modeling.train_student",
        "--source-dirs", str(dataset_dir),
        "--target-dir", str(runs_dir),
        "--runs-dir", str(runs_dir),
        "--run-name", req.run_name,
        "--data-yaml", str(data_yaml_path),
        "--base-model", req.base_model,
        "--epochs", str(req.epochs),
        "--imgsz", str(req.imgsz),
        "--batch", str(req.batch),
        "--device", req.device,
        "--progress-file", str(progress_file),
        "--workers", "0",
        "--plots", "false",
        "--cache", "false",
        "--patience", "50"
    ]

    try:
        with open(log_file, "w", encoding="utf-8") as log_f:
            proc = subprocess.Popen(
                cmd, cwd=ROOT,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                text=True
            )

            while proc.poll() is None:
                if progress_file.exists():
                    try:
                        data = json.loads(progress_file.read_text(encoding="utf-8"))
                        TASKS[task_id].progress = data.get("progress", 0.0)
                        TASKS[task_id].message = data.get("message", "")
                        TASKS[task_id].stage = data.get("stage", "train")
                    except (json.JSONDecodeError, OSError):
                        pass
                time.sleep(3)

        if proc.returncode != 0:
            TASKS[task_id].status = "failed"
            try:
                log_tail = log_file.read_text(encoding="utf-8")[-1000:]
                TASKS[task_id].message = f"Ошибка обучения: {log_tail}"
            except Exception:
                TASKS[task_id].message = f"Ошибка обучения (код {proc.returncode})"
        else:
            TASKS[task_id].status = "done"
            TASKS[task_id].progress = 1.0
            if progress_file.exists():
                data = json.loads(progress_file.read_text(encoding="utf-8"))
                TASKS[task_id].message = data.get("message", "Обучение завершено")
            else:
                TASKS[task_id].message = "Обучение завершено"
    except Exception as e:
        TASKS[task_id].status = "failed"
        TASKS[task_id].message = str(e)


def run_train_head(task_id: str, req: TrainHeadRequest, classes_file: str):
    status = TASKS[task_id]
    status.status = "running"
    status.stage = "train_new_head"
    status.message = "Обучение новой головы…"
    project = project_path(req.project)
    command = [
        "conda", "run", "-n", "sam3", "--no-capture-output", "python", "-m", "modeling.train_new_head",
        "--old-weights", req.base_model, "--dataset-dir", str(project / "dataset_yolo"),
        "--classes-file", classes_file, "--runs-dir", str(project / "runs"), "--run-name", req.run_name,
        "--epochs", str(req.epochs), "--imgsz", str(req.imgsz), "--batch", str(req.batch),
        "--device", req.device, "--patience", str(req.patience),
    ]
    try:
        log = project / "runs" / f"{req.run_name}_head.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("ab") as output:
            result = subprocess.run(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT)
        if result.returncode:
            status.status = "failed"
            status.message = f"Ошибка обучения. Журнал: {log.name}"
        else:
            status.status = "done"
            status.progress = 1.0
            status.message = "Голова обучена"
    except (OSError, ValueError) as error:
        status.status = "failed"
        status.message = str(error)


def run_test_model(task_id: str, req: TestModelRequest):
    TASKS[task_id].status = "running"
    TASKS[task_id].stage = "test_student"
    TASKS[task_id].message = "Инференс..."

    # Пытаемся понять, какой data.yaml использовать
    data_yaml_path = None

    if req.data_yaml:
        data_yaml_path = Path(req.data_yaml)
    elif req.project:
        data_yaml_path = project_path(req.project) / "dataset_yolo" / "data.yaml"

    result_json_path = Path(req.output_path).with_suffix(".json")

    cmd = [
        "conda", "run", "-n", "sam3", "--no-capture-output", "python", "-m", "modeling.test_student",
        "--weights", req.weights_path,
        "--input", req.input_path,
        "--output", req.output_path,
        "--conf", str(req.conf),
        "--result-json", str(result_json_path),
    ]

    # Если test_student.py уже переведён на data.yaml
    if data_yaml_path and data_yaml_path.exists():
        cmd += ["--data-yaml", str(data_yaml_path)]

    try:
        result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=600)
        if result.returncode != 0:
            TASKS[task_id].status = "failed"
            TASKS[task_id].message = f"Ошибка: {result.stderr[:500]}"
        else:
            TASKS[task_id].status = "done"
            TASKS[task_id].progress = 1.0
            TASKS[task_id].message = "Готово"
    except Exception as e:
        TASKS[task_id].status = "failed"
        TASKS[task_id].message = str(e)



def run_benchmark_task(task_id: str, req: BenchmarkRequest):
    """Фоновая задача: запуск бенчмарка модели."""
    TASKS[task_id].status = "running"
    TASKS[task_id].stage = "benchmark"
    TASKS[task_id].message = "Запуск бенчмарка..."
    TASKS[task_id].progress = 0.1

    output_json = str(ROOT / f"benchmark_{task_id}.json")
    cmd = [
        sys.executable, "-m", "modeling.benchmark_student",
        "--weights", req.weights,
        "--data-yaml", req.data_yaml,
        "--sample-images-dir", req.images_dir,
        "--streams", req.streams,
        "--duration", str(req.duration),
        "--conf", str(req.conf),
        "--imgsz", str(req.imgsz),
        "--speed-mode", req.speed_mode,
        "--output-json", output_json
    ]

    plots_dir = None
    if req.plots:
        try:
            relative = Path(req.data_yaml).resolve().relative_to(PROJECTS_DIR.resolve())
            if len(relative.parts) != 3 or relative.parts[1:] != ("dataset_yolo", "data.yaml"):
                raise ValueError
            plots_dir = project_path(relative.parts[0]) / "benchmarks" / task_id
        except ValueError:
            TASKS[task_id].status = "failed"
            TASKS[task_id].message = "Для графиков выберите датасет проекта"
            return
        cmd.extend(["--plots", "--plots-dir", str(plots_dir)])

    try:
        result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=600)
        if result.returncode == 0 and Path(output_json).exists():
            with open(output_json, "r", encoding="utf-8") as f:
                report = json.load(f)
            if plots_dir is not None:
                report["plots"] = {
                    name: str(plots_dir / name)
                    for name in ("confusion_matrix.png", "confusion_matrix_normalized.png")
                    if (plots_dir / name).is_file()
                }
            TASKS[task_id].result = report
            TASKS[task_id].status = "done"
            TASKS[task_id].progress = 1.0
            TASKS[task_id].message = "Бенчмарк завершён"
        else:
            TASKS[task_id].status = "failed"
            TASKS[task_id].message = f"Ошибка: {result.stderr[:500] if result.stderr else 'Неизвестная ошибка'}"
    except subprocess.TimeoutExpired:
        TASKS[task_id].status = "failed"
        TASKS[task_id].message = "Превышено время ожидания (10 минут)"
    except Exception as e:
        TASKS[task_id].status = "failed"
        TASKS[task_id].message = str(e)


def run_build_merged_model(task_id: str, req: BuildMergedModelRequest):
    """Фоновая задача: сборка merged-модели из двух чекпоинтов."""
    TASKS[task_id].status = "running"
    TASKS[task_id].stage = "build_merged"
    TASKS[task_id].message = "Сборка merged-модели..."
    TASKS[task_id].progress = 0.1

    cmd = [
        "conda", "run", "-n", "sam3", "--no-capture-output",
        "python", "-m", "modeling.build_merged_model",
        "--old-weights", req.old_weights,
        "--new-weights", req.new_weights,
        "--save-merged", req.save_path,
    ]
    if req.data_yaml:
        cmd += ["--data-yaml", req.data_yaml]
    if req.export_onnx:
        cmd += ["--export-onnx", req.export_onnx]

    try:
        Path(req.save_path).parent.mkdir(parents=True, exist_ok=True)
        result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=300)
        if result.returncode == 0 and Path(req.save_path).exists():
            TASKS[task_id].status = "done"
            TASKS[task_id].progress = 1.0
            TASKS[task_id].message = f"Модель сохранена: {req.save_path}"
            TASKS[task_id].result = {"save_path": req.save_path}
        else:
            TASKS[task_id].status = "failed"
            TASKS[task_id].message = f"Ошибка: {(result.stderr or result.stdout)[:500]}"
    except subprocess.TimeoutExpired:
        TASKS[task_id].status = "failed"
        TASKS[task_id].message = "Превышено время ожидания (5 минут)"
    except Exception as e:
        TASKS[task_id].status = "failed"
        TASKS[task_id].message = str(e)


def run_test_merged_model(task_id: str, req: TestMergedModelRequest):
    """Фоновая задача: инференс сохранённой merged_model.pt."""
    TASKS[task_id].status = "running"
    TASKS[task_id].stage = "test_merged"
    TASKS[task_id].message = "Инференс merged-модели..."

    result_json_path = Path(req.output_path).with_suffix(".json")
    cmd = [
        "conda", "run", "-n", "sam3", "--no-capture-output",
        "python", "-m", "modeling.run_merged_model",
        "--model", req.merged_weights,
        "--input", req.input_path,
        "--output", req.output_path,
        "--conf", str(req.conf),
        "--imgsz", str(req.imgsz),
    ]

    try:
        result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=300)
        if result.returncode == 0:
            TASKS[task_id].status = "done"
            TASKS[task_id].progress = 1.0
            TASKS[task_id].message = "Готово"
            if result_json_path.exists():
                with open(result_json_path, "r", encoding="utf-8") as f:
                    TASKS[task_id].result = json.load(f)
        else:
            TASKS[task_id].status = "failed"
            TASKS[task_id].message = f"Ошибка: {result.stderr[:500]}"
    except Exception as e:
        TASKS[task_id].status = "failed"
        TASKS[task_id].message = str(e)


def run_test_dual_model(task_id: str, req: TestDualModelRequest):
    """Фоновая задача: dual-инференс (старая + новая модель параллельно)."""
    TASKS[task_id].status = "running"
    TASKS[task_id].stage = "test_dual"
    TASKS[task_id].message = "Dual-инференс..."

    result_json_path = Path(req.output_path).with_suffix(".json")
    cmd = [
        "conda", "run", "-n", "sam3", "--no-capture-output",
        "python", "-m", "modeling.dual_model_infer",
        "--weights-old", req.weights_old,
        "--weights-new", req.weights_new,
        "--input", req.input_path,
        "--output", req.output_path,
        "--conf", str(req.conf),
        "--result-json", str(result_json_path),
    ]
    if req.cross_model_dedup:
        cmd.append("--cross-model-dedup")

    try:
        result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=300)
        if result.returncode == 0:
            TASKS[task_id].status = "done"
            TASKS[task_id].progress = 1.0
            TASKS[task_id].message = "Готово"
            if result_json_path.exists():
                with open(result_json_path, "r", encoding="utf-8") as f:
                    TASKS[task_id].result = json.load(f)
        else:
            TASKS[task_id].status = "failed"
            TASKS[task_id].message = f"Ошибка: {result.stderr[:500]}"
    except Exception as e:
        TASKS[task_id].status = "failed"
        TASKS[task_id].message = str(e)


#  Эндпоинты

def require_project(name: str, *, must_exist: bool = True) -> Path:
    try:
        path = project_path(name)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    if must_exist and not path.is_dir():
        raise HTTPException(404, "Проект не найден")
    return path


def class_config(value, project, *, require_prompts=False):
    try:
        path = resolve_classes_file(value, project)
        return path, load_classes(path, require_prompts=require_prompts)
    except (OSError, ValueError) as error:
        raise HTTPException(422, str(error)) from error


def enqueue(operation, *args):
    task_id = str(uuid.uuid4())[:8]
    status = TaskStatus(task_id=task_id, status="pending", message="В очереди")
    TASKS[task_id] = status

    def execute():
        try:
            operation(task_id, *args)
        except Exception as error:
            status.status = "failed"
            status.message = str(error)

    try:
        JOBS.submit(execute)
    except QueueFull as error:
        TASKS.pop(task_id, None)
        raise HTTPException(429, str(error)) from error
    while len(TASKS) > 200:
        finished = next((key for key, value in TASKS.items() if value.status in {"done", "failed"}), None)
        if finished is None:
            break
        TASKS.pop(finished)
    return status


@app.post("/extract-frames", response_model=TaskStatus)
async def extract_frames(req: ExtractFramesRequest):
    require_project(req.project)
    return enqueue(run_extract_frames, req.project, req.fps)

@app.post("/run-pipeline", response_model=TaskStatus)
async def run_pipeline_endpoint(req: PipelineRequest):
    require_project(req.project)
    path, records = class_config(req.classes_file, req.project)
    allowed = {record["name"] for record in records}
    classes = req.classes if req.classes is not None else [record["name"] for record in records]
    if not classes or any(name not in allowed for name in classes):
        raise HTTPException(422, "Выберите классы из указанного конфига")
    return enqueue(run_pipeline, req.project, classes, str(path))


@app.post("/merge-projects", response_model=TaskStatus)
async def merge_projects(req: MergeProjectsRequest):
    if not req.projects:
        raise HTTPException(422, "Укажите исходные проекты")
    for project in req.projects:
        require_project(project)
    if require_project(req.output_project, must_exist=False).exists():
        raise HTTPException(409, "Проект с таким именем уже существует")
    if req.classes_file:
        path, _ = class_config(req.classes_file, req.projects[0])
        req.classes_file = str(path)
    return enqueue(run_merge_projects, req)

@app.post("/convert-to-yolo", response_model=TaskStatus)
async def convert_to_yolo(req: ConvertRequest):
    require_project(req.project)
    path, _ = class_config(req.classes_file, req.project)
    req.classes_file = str(path)
    return enqueue(run_convert, req)


@app.post("/train-model", response_model=TaskStatus)
async def train_model(req: TrainModelRequest):
    require_project(req.project)
    return enqueue(run_train_model, req)


@app.post("/train-head", response_model=TaskStatus)
async def train_head(req: TrainHeadRequest):
    project = require_project(req.project)
    try:
        project_path(req.run_name, project / "runs")
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    if not (project / "dataset_yolo" / "data.yaml").is_file():
        raise HTTPException(422, "Сначала подготовьте YOLO-датасет")
    classes_file, _ = class_config(None, req.project)
    return enqueue(run_train_head, req, str(classes_file))


@app.post("/test-model", response_model=TaskStatus)
async def test_model(req: TestModelRequest):
    return enqueue(run_test_model, req)


@app.post("/build-merged-model", response_model=TaskStatus)
async def build_merged_model_endpoint(req: BuildMergedModelRequest):
    return enqueue(run_build_merged_model, req)


@app.post("/test-merged-model", response_model=TaskStatus)
async def test_merged_model_endpoint(req: TestMergedModelRequest):
    return enqueue(run_test_merged_model, req)


@app.post("/test-model-dual", response_model=TaskStatus)
async def test_model_dual_endpoint(req: TestDualModelRequest):
    return enqueue(run_test_dual_model, req)


@app.get("/merged-models")
async def list_merged_models():
    """Возвращает список сохранённых merged_model.pt (ищет в projects/ и корне)."""
    models = []
    search_dirs = list(PROJECTS_DIR.glob("*/merged_models")) + [ROOT]
    for d in search_dirs:
        if not d.exists():
            continue
        for pt in d.glob("*.pt"):
            if "merged" in pt.name.lower():
                models.append({"name": pt.name, "path": str(pt.resolve())})
    return {"models": models}


@app.post("/benchmark", response_model=TaskStatus)
async def start_benchmark(req: BenchmarkRequest):
    return enqueue(run_benchmark_task, req)


@app.get("/training-runs/{project}")
async def list_training_runs(project: str):
    runs_dir = require_project(project, must_exist=False) / "runs"
    if not runs_dir.exists():
        return {"runs": []}
    result = []
    for run_dir in sorted(runs_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        best = run_dir / "weights" / "best.pt"
        if best.exists():
            result.append({"name": run_dir.name, "weights_path": str(best.resolve())})
    return {"runs": result}


@app.get("/benchmark/models")
async def get_benchmark_models():
    models = []
    for project_name in project_names():
        proj_dir = project_path(project_name)
        if proj_dir.is_dir():
            runs_dir = proj_dir / "runs"
            if runs_dir.exists():
                for run_dir in runs_dir.iterdir():
                    best_pt = run_dir / "weights" / "best.pt"
                    if best_pt.exists():
                        models.append({"name": f"{proj_dir.name} / {run_dir.name}", "path": str(best_pt.resolve())})
    return {"models": models}


@app.get("/benchmark/datasets")
async def get_benchmark_datasets():
    datasets = []
    for project_name in project_names():
        proj_dir = project_path(project_name)
        if proj_dir.is_dir():
            ds_dir = proj_dir / "dataset_yolo"
            if ds_dir.exists() and (ds_dir / "data.yaml").exists():
                datasets.append({
                    "name": proj_dir.name,
                    "data_yaml": str((ds_dir / "data.yaml").resolve()),
                })
    return {"datasets": datasets}


@app.get("/task/{task_id}", response_model=TaskStatus)
async def get_task_status(task_id: str):
    if task_id not in TASKS:
        raise HTTPException(404, "Задача не найдена")
    return TASKS[task_id]


@app.get("/tasks")
async def list_tasks():
    return {"tasks": list(TASKS.values())}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
