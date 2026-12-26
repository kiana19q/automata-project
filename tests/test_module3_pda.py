
import json
from typing import Any

from core.dispatcher import dispatch_raw_request


def call_pda(
    operation: str,
    machine: dict[str, Any],
    word: str | list[str] | None = None,
    options: dict[str, Any] | None = None,
    acceptance: str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "request_id": "T-PDA",
        "operation": operation,
        "input": {"machine": machine},
    }

    if word is not None:
        payload["input"]["word"] = word

    if acceptance is not None:
        payload["input"]["acceptance"] = acceptance

    if options is not None:
        payload["options"] = options

    raw = dispatch_raw_request(json.dumps(payload))
    return json.loads(raw) if isinstance(raw, str) else raw


def make_final_state_pda() -> dict[str, Any]:
    return {
        "type": "PDA",
        "states": ["q0", "q1"],
        "alphabet": ["a"],
        "stack_alphabet": ["Z"],
        "start_state": "q0",
        "initial_stack_symbol": "Z",
        "accept_states": ["q1"],
        "acceptance": "final_state",
        "transitions": [
            {
                "id": "t1",
                "from": "q0",
                "input_symbol": "a",
                "pop": "Z",
                "push": ["Z"],
                "to": "q1",
            }
        ],
    }


def make_empty_stack_pda() -> dict[str, Any]:
    return {
        "type": "PDA",
        "states": ["q0"],
        "alphabet": ["a"],
        "stack_alphabet": ["Z"],
        "start_state": "q0",
        "initial_stack_symbol": "Z",
        "accept_states": [],
        "acceptance": "empty_stack",
        "transitions": [
            {
                "id": "t1",
                "from": "q0",
                "input_symbol": "a",
                "pop": "Z",
                "push": [],
                "to": "q0",
            }
        ],
    }


def test_pda_simulate_accepts_by_final_state():
    resp = call_pda(
        "pda.simulate",
        make_final_state_pda(),
        word="a",
    )

    assert resp["ok"] is True
    assert resp["result"]["status"] == "accepted"
    assert resp["result"]["accepted"] is True
    assert resp["trace"]


def test_pda_membership_accepts_word():
    resp = call_pda(
        "pda.membership",
        make_final_state_pda(),
        word="a",
    )

    assert resp["ok"] is True
    assert resp["result"]["accepted"] is True


def test_pda_to_cfg_through_dispatcher():
    resp = call_pda(
        "pda.to_cfg",
        make_empty_stack_pda(),
    )

    assert resp["ok"] is True

    grammar = resp["result"]["grammar"]

    assert grammar["type"] == "CFG"
    assert grammar["variables"]
    assert grammar["start_symbol"] in grammar["variables"]
    assert grammar["terminals"] == ["a"]
    assert grammar["productions"]
    assert resp["trace"]


def test_pda_convert_final_state_to_empty_stack():
    resp = call_pda(
        "pda.convert_acceptance",
        make_final_state_pda(),
        acceptance="empty_stack",
    )

    assert resp["ok"] is True

    converted = resp["result"]["machine"]

    assert converted["acceptance"] == "empty_stack"
    assert converted["accept_states"] == []

    simulation = call_pda(
        "pda.simulate",
        converted,
        word="a",
    )

    assert simulation["ok"] is True
    assert simulation["result"]["accepted"] is True


def test_pda_convert_empty_stack_to_final_state():
    resp = call_pda(
        "pda.convert_acceptance",
        make_empty_stack_pda(),
        acceptance="final_state",
    )

    assert resp["ok"] is True

    converted = resp["result"]["machine"]

    assert converted["acceptance"] == "final_state"
    assert converted["accept_states"]

    simulation = call_pda(
        "pda.simulate",
        converted,
        word="a",
    )

    assert simulation["ok"] is True
    assert simulation["result"]["accepted"] is True
