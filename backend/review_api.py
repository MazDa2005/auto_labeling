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
