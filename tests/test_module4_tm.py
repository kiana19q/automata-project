import json
from typing import Any

from core.dispatcher import dispatch_raw_request


def call_tm(
    machine: dict[str, Any],
    word: str | list[str],
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "request_id": "T-TM",
        "operation": "tm.simulate",
        "input": {"machine": machine, "word": word},
    }
    if options is not None:
        payload["options"] = options
    raw = dispatch_raw_request(json.dumps(payload))
    return json.loads(raw) if isinstance(raw, str) else raw


def make_replace_a_with_b_dtm() -> dict[str, Any]:
    """Replaces all 'a' with 'b' and accepts on blank; rejects if 'b' is seen initially."""
    return {
        "type": "TM",
        "deterministic": True,
        "states": ["q0", "q_acc", "q_rej"],
        "alphabet": ["a", "b"],
        "tape_alphabet": ["a", "b", "_"],
        "blank_symbol": "_",
        "start_state": "q0",
        "accept_states": ["q_acc"],
        "reject_states": ["q_rej"],
        "transitions": [
            {"id": "t1", "from": "q0", "read": "a", "write": "b", "move": "R", "to": "q0"},
            {"id": "t2", "from": "q0", "read": "_", "write": "_", "move": "S", "to": "q_acc"},
            {"id": "t3", "from": "q0", "read": "b", "write": "b", "move": "S", "to": "q_rej"},
        ],
    }


def test_dtm_accept_and_sparse_tape_contract():
    resp = call_tm(make_replace_a_with_b_dtm(), "aaa")
    assert resp["ok"] is True
    res = resp["result"]
    assert res["status"] == "accepted"
    assert res["accepted"] is True
    assert res["steps_executed"] == 4
    assert res["configurations_explored"] == 5
    assert res["applied_limits"] == {
        "max_steps": 10000,
        "max_configurations": 10000,
        "strategy": "bfs",
    }
    assert len(res["final_configurations"]) == 1
    final_cfg = res["final_configurations"][0]
    assert final_cfg["state"] == "q_acc"
    assert final_cfg["head_position"] == 3
    assert final_cfg["tape"] == [
        {"position": 0, "symbol": "b"},
        {"position": 1, "symbol": "b"},
        {"position": 2, "symbol": "b"},
    ]
    assert resp["trace"][0]["branch_id"] == "b0"
    assert resp["trace"][-1]["parent_branch_id"] == "b3"
    assert resp["trace"][-1]["transition_id"] == "t2"


def test_dtm_explicit_reject():
    resp = call_tm(make_replace_a_with_b_dtm(), "ab")
    assert resp["ok"] is True
    res = resp["result"]
    assert res["status"] == "rejected"
    assert res["accepted"] is False
    assert len(res["final_configurations"]) == 1
    assert res["final_configurations"][0]["state"] == "q_rej"


def test_dtm_left_move_negative_position_and_stay():
    tm = {
        "type": "TM",
        "deterministic": True,
        "states": ["q0", "q1", "q_acc", "q_rej"],
        "alphabet": ["a"],
        "tape_alphabet": ["a", "x", "_"],
        "blank_symbol": "_",
        "start_state": "q0",
        "accept_states": ["q_acc"],
        "reject_states": ["q_rej"],
        "transitions": [
            {"id": "t1", "from": "q0", "read": "a", "write": "a", "move": "L", "to": "q1"},
            {"id": "t2", "from": "q1", "read": "_", "write": "x", "move": "S", "to": "q_acc"},
        ],
    }
    resp = call_tm(tm, "a")
    assert resp["ok"] is True
    final_cfg = resp["result"]["final_configurations"][0]
    assert final_cfg["head_position"] == -1
    assert final_cfg["tape"] == [
        {"position": -1, "symbol": "x"},
        {"position": 0, "symbol": "a"},
    ]


def test_dtm_infinite_loop_hits_max_steps_incomplete():
    loop_tm = {
        "type": "TM",
        "deterministic": True,
        "states": ["q0", "q_acc", "q_rej"],
        "alphabet": ["a"],
        "tape_alphabet": ["a", "_"],
        "blank_symbol": "_",
        "start_state": "q0",
        "accept_states": ["q_acc"],
        "reject_states": ["q_rej"],
        "transitions": [
            {"id": "t1", "from": "q0", "read": "a", "write": "a", "move": "R", "to": "q0"},
            {"id": "t2", "from": "q0", "read": "_", "write": "_", "move": "R", "to": "q0"},
        ],
    }
    resp = call_tm(loop_tm, "a", options={"max_steps": 15})
    assert resp["ok"] is True
    res = resp["result"]
    assert res["status"] == "incomplete"
    assert res["accepted"] is None
    assert res["steps_executed"] == 15
    assert res["configurations_explored"] == 16
    assert len(res["final_configurations"]) == 1


def test_ntm_bfs_finds_accepting_branch_despite_looping_branch():
    ntm = {
        "type": "TM",
        "deterministic": False,
        "states": ["q0", "q_loop", "q_acc", "q_rej"],
        "alphabet": ["a"],
        "tape_alphabet": ["a", "_"],
        "blank_symbol": "_",
        "start_state": "q0",
        "accept_states": ["q_acc"],
        "reject_states": ["q_rej"],
        "transitions": [
            {"id": "t_loop1", "from": "q0", "read": "a", "write": "a", "move": "R", "to": "q_loop"},
            {"id": "t_loop2", "from": "q_loop", "read": "_", "write": "_", "move": "R", "to": "q_loop"},
            {"id": "t_win", "from": "q0", "read": "a", "write": "a", "move": "S", "to": "q_acc"},
        ],
    }
    resp = call_tm(ntm, "a", options={"max_steps": 50, "max_configurations": 100})
    assert resp["ok"] is True
    res = resp["result"]
    assert res["status"] == "accepted"
    assert res["accepted"] is True
    assert res["steps_executed"] == 2  # t_loop1 then t_win in input order
    assert resp["trace"][-1]["transition_id"] == "t_win"
    assert resp["trace"][-1]["parent_branch_id"] == "b0"
