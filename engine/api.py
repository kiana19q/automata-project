import json
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from core.dispatcher import HANDLERS, dispatch_raw_request
from engine.manager import SessionManager

app = FastAPI(
    title="Formal Languages & Automata Workbench API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "*",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

manager = SessionManager()


class CreateSessionRequest(BaseModel):
    operation: str
    input: dict[str, Any]
    options: dict[str, Any] | None = None
    request_id: str | None = None


class GoToStepRequest(BaseModel):
    index: int


class SelectBranchRequest(BaseModel):
    branch_id: str | None = None


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    return {
        "status": "ok",
        "supported_operations": sorted(HANDLERS.keys()),
    }


@app.post("/api/execute")
def execute_raw(payload: dict[str, Any]) -> dict[str, Any]:
    """Direct one-shot execution through the JSON contract dispatcher."""
    raw = dispatch_raw_request(json.dumps(payload))
    return json.loads(raw) if isinstance(raw, str) else raw


@app.post("/api/sessions")
def create_session(body: CreateSessionRequest) -> dict[str, Any]:
    session = manager.create_session(
        operation=body.operation,
        inp=body.input,
        options=body.options,
        request_id=body.request_id,
    )
    return session.get_state()


@app.get("/api/sessions/{session_id}")
def get_session(session_id: str) -> dict[str, Any]:
    try:
        return manager.get_session(session_id).get_state()
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/sessions/{session_id}/next")
def next_step(session_id: str) -> dict[str, Any]:
    try:
        return manager.get_session(session_id).next_step()
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/sessions/{session_id}/prev")
def prev_step(session_id: str) -> dict[str, Any]:
    try:
        return manager.get_session(session_id).previous_step()
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/sessions/{session_id}/reset")
def reset_session(session_id: str) -> dict[str, Any]:
    try:
        return manager.get_session(session_id).reset()
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/sessions/{session_id}/goto")
def goto_step(session_id: str, body: GoToStepRequest) -> dict[str, Any]:
    try:
        return manager.get_session(session_id).go_to_step(body.index)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except IndexError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/sessions/{session_id}/branch")
def select_branch(session_id: str, body: SelectBranchRequest) -> dict[str, Any]:
    try:
        return manager.get_session(session_id).select_branch(body.branch_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/api/sessions/{session_id}")
def delete_session(session_id: str) -> dict[str, str]:
    manager.delete_session(session_id)
    return {"status": "deleted", "session_id": session_id}
