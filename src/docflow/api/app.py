# No `from __future__ import annotations` here: FastAPI resolves the real annotations of route functions.
"""FastAPI service.  Run:  uvicorn docflow.api.app:create_app --factory --port 8000   (docs at /docs)"""
from typing import Any, Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from docflow.engine.examples import LabelledExample
from docflow.engine.models import (
    ConcurrentModification, CreateRunRequest, InvalidReview, InvalidTransition, RunNotFound,
    RunRecord, RunStatus,
)
from docflow.engine.queue import QueueItem
from docflow.engine.service import RunService, build_service


class ReviewRequest(BaseModel):
    action: Literal["approve", "correct", "reject"]
    reviewer: str = Field(min_length=1)
    corrections: dict[str, dict[str, Any]] = {}   # {doc_id: {field: corrected_value}}
    note: str = ""


def create_app(service: Optional[RunService] = None) -> FastAPI:
    svc = service or build_service()
    app = FastAPI(title="DocFlow", version="0.8.0")
    app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                       allow_methods=["*"], allow_headers=["*"])
    app.state.service = svc

    @app.get("/health")
    def health():
        return {"status": "ok", "workflow": svc.plan.name, "spec_hash": svc.plan.spec_hash}

    @app.get("/workflow")
    def workflow():
        return svc.plan.model_dump()

    @app.get("/queue", response_model=list[QueueItem])
    def queue(limit: int = 100):
        """Runs awaiting human review, least confident first."""
        return svc.queue(min(max(limit, 1), 500))

    @app.get("/stats")
    def stats():
        return svc.stats()

    @app.get("/examples", response_model=list[LabelledExample])
    def examples(limit: int = 1000):
        """Labelled examples created from reviewer corrections."""
        return svc.examples(min(max(limit, 1), 5000))

    @app.post("/runs", response_model=RunRecord, status_code=201)
    def create_run(body: CreateRunRequest):
        return svc.start_run(body.documents)

    @app.get("/runs", response_model=list[RunRecord])
    def list_runs(status: Optional[RunStatus] = None, limit: int = 100):
        return svc.list_runs(status, min(max(limit, 1), 500))

    @app.get("/runs/{run_id}", response_model=RunRecord)
    def get_run(run_id: str):
        try:
            return svc.get_run(run_id)
        except RunNotFound:
            raise HTTPException(404, f"run {run_id} not found")

    @app.post("/runs/{run_id}/review", response_model=RunRecord)
    def review_run(run_id: str, body: ReviewRequest):
        try:
            return svc.submit_review(run_id, body.action, body.reviewer, body.corrections, body.note)
        except RunNotFound:
            raise HTTPException(404, f"run {run_id} not found")
        except (InvalidTransition, ConcurrentModification) as e:
            raise HTTPException(409, str(e))
        except InvalidReview as e:
            raise HTTPException(422, str(e))

    return app
