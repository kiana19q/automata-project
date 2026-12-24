from fastapi.testclient import TestClient

from engine.api import app

client = TestClient(app)


def _sample_dfa() -> dict:
    return {
        "type": "DFA",
        "states": ["q0", "q1"],
        "alphabet": ["a", "b"],
        "start_state": "q0",
        "accept_states": ["q1"],
        "transitions": [
            {"id": "t1", "from": "q0", "symbol": "a", "to": "q1"},
            {"id": "t2", "from": "q0", "symbol": "b", "to": "q0"},
            {"id": "t3", "from": "q1", "symbol": "a", "to": "q0"},
            {"id": "t4", "from": "q1", "symbol": "b", "to": "q1"},
        ],
    }


def test_api_health():
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "fa.simulate" in data["supported_operations"]
    assert "tm.simulate" in data["supported_operations"]


def test_api_session_step_lifecycle():
    create = client.post(
        "/api/sessions",
        json={
            "operation": "fa.simulate",
            "input": {"machine": _sample_dfa(), "word": "a"},
        },
    )
    assert create.status_code == 200
    s0 = create.json()
    sid = s0["session_id"]
    assert s0["ok"] is True
    assert s0["current_index"] == 0
    assert s0["status"] == "running"

    s1 = client.post(f"/api/sessions/{sid}/next").json()
    assert s1["current_index"] == 1
    assert s1["status"] == "accepted"

    s_back = client.post(f"/api/sessions/{sid}/prev").json()
    assert s_back["current_index"] == 0

    s_jump = client.post(f"/api/sessions/{sid}/goto", json={"index": 1}).json()
    assert s_jump["current_index"] == 1

    s_reset = client.post(f"/api/sessions/{sid}/reset").json()
    assert s_reset["current_index"] == 0

    deleted = client.delete(f"/api/sessions/{sid}")
    assert deleted.status_code == 200
    assert client.get(f"/api/sessions/{sid}").status_code == 404


def test_api_execute_raw():
    resp = client.post(
        "/api/execute",
        json={
            "schema_version": "1.0",
            "request_id": "API-RAW-1",
            "operation": "fa.simulate",
            "input": {"machine": _sample_dfa(), "word": "a"},
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is True
    assert body["result"]["accepted"] is True
