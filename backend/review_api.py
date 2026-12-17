from typing import Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from backend.review_store import ReviewError, ReviewStore
from config.paths import PROJECTS_DIR

router = APIRouter(prefix="/api/review", tags=["review"])
store = ReviewStore(PROJECTS_DIR)


class Edit(BaseModel):
    index: int | None = None
    status: Literal["accepted", "rejected", "needs_review"]
    label: str | None = Field(default=None, max_length=120)
    bbox: list[float] | None = None
    polygon: list[list[float]] | None = None
    geometry: Literal["bbox", "polygon"] | None = None


class ReviewUpdate(BaseModel):
    revision: str
    edits: list[Edit]
    finish: bool = False
    confirm_empty: bool = False


def call(operation, *args):
    try:
        return operation(*args)
    except ReviewError as error:
        raise HTTPException(error.status, str(error)) from error


@router.get("/projects")
def projects():
    return store.projects_list()


@router.get("/projects/{project}")
def queue(project: str):
    return call(store.queue, project)


@router.get("/projects/{project}/reasons")
def review_reasons(project: str, frame_id: str | None = None):
    reasons = {}
    frames = [frame_id] if frame_id else call(store.queue, project)["review"]
    for frame in frames:
        try:
            data = store.frame(project, frame, "review")
        except ReviewError as error:
            if error.status == 404:
                continue
            reasons.setdefault("Ошибка чтения кадра", []).append(frame)
            continue
        tags = {"Ошибка этапа авторазметки"} if data.get("warning") else set()
        for det in data["detections"]:
            if det.get("qc_bucket") not in {"needs_review", "rejected"}:
                continue
            reason = (det.get("qc_reason") or "Без указанной причины").split(" (", 1)[0]
            if reason == "решение ручной проверки" and det["qc_bucket"] == "rejected":
                continue
            tags.add(reason)
            for prefix, group in (("конфликт", "Все конфликты классов"), ("перекрытие", "Все перекрытия"),
                                  ("дубликат", "Все дубликаты")):
                if reason.startswith(prefix):
                    tags.add(group)
            if det.get("class") in {"gloves", "welding_gloves"}:
                tags.add("Перчатки · все замечания")
            if det.get("class") in {"mask", "gas_mask", "welding_mask"}:
                tags.add("Маски СИЗ · все замечания")
            if not det.get("has_mask") and not det.get("polygon"):
                tags.add("Объекты без контура на проверке")
        for reason in sorted(tags):
            reasons.setdefault(reason, []).append(frame)
    return reasons


@router.get("/projects/{project}/frames")
def all_frames(project: str):
    return call(store.all_frames, project)


@router.post("/projects/{project}/raw/{frame}/start")
def start_manual(project: str, frame: str):
    return call(store.start_manual, project, frame)


@router.get("/projects/{project}/{bucket}/{frame}")
def frame(project: str, bucket: str, frame: str):
    return call(store.frame, project, frame, bucket)


@router.get("/projects/{project}/{bucket}/{frame}/image")
def image(project: str, bucket: str, frame: str):
    return FileResponse(call(store.media, project, frame, bucket))


@router.get("/projects/{project}/{bucket}/{frame}/mask/{index}")
def mask(project: str, bucket: str, frame: str, index: int):
    return FileResponse(call(store.media, project, frame, bucket, index))


@router.put("/projects/{project}/review/{frame}")
def save(project: str, frame: str, update: ReviewUpdate):
    return call(
        store.save, project, frame, update.revision,
        [edit.model_dump() for edit in update.edits], update.finish, update.confirm_empty,
    )


class ReopenReview(BaseModel):
    revision: str
    request_recheck: bool = True


@router.post("/projects/{project}/clean/{frame}/reopen")
def reopen(project: str, frame: str, update: ReopenReview):
    return call(store.reopen, project, frame, update.revision, update.request_recheck)
