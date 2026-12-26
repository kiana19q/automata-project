import pytest

from engine.manager import SessionManager
from engine.session import ExecutionSession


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


def _sample_ntm() -> dict:
    return {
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


def test_engine_fa_step_navigation_and_reset():
    sess = ExecutionSession("fa.simulate", {"machine": _sample_dfa(), "word": "ab"})
    s0 = sess.get_state()
    assert s0["ok"] is True
    assert s0["status"] == "running"
    assert s0["current_index"] == 0
    assert s0["total_frames"] == 3
    assert s0["can_step_forward"] is True
    assert s0["can_step_backward"] is False

    s1 = sess.next_step()
    assert s1["current_index"] == 1
    assert s1["status"] == "running"
    assert s1["current_frame"]["transition_id"] == "t1"
    assert s1["previous_frame"]["step"] == 0

    s2 = sess.next_step()
    assert s2["current_index"] == 2
    assert s2["status"] == "accepted"
    assert s2["can_step_forward"] is False

    # Step backward and reset
    s_back = sess.previous_step()
    assert s_back["current_index"] == 1
    assert s_back["status"] == "running"

    s_reset = sess.reset()
    assert s_reset["current_index"] == 0

    s_jump = sess.go_to_step(2)
    assert s_jump["current_index"] == 2
    assert s_jump["status"] == "accepted"


def test_engine_transformation_trace():
    nfa = {
        "type": "NFA",
        "states": ["q0", "q1"],
        "alphabet": ["a"],
        "start_state": "q0",
        "accept_states": ["q1"],
        "transitions": [{"id": "t1", "from": "q0", "symbol": "a", "to": "q1"}],
    }
    sess = ExecutionSession("fa.determinize", {"machine": nfa})
    st = sess.get_state()
    assert st["ok"] is True
    assert st["mode"] == "transformation"
    assert st["current_frame"]["action"] == "initialize"

    end = sess.go_to_step(st["total_frames"] - 1)
    assert end["status"] == "completed"
    assert end["current_frame"]["action"] == "finish"


def test_engine_tm_branch_listing_and_selection():
    sess = ExecutionSession(
        "tm.simulate",
        {"machine": _sample_ntm(), "word": "a"},
        options={"max_steps": 20, "max_configurations": 50},
    )
    st = sess.get_state()
    assert st["ok"] is True
    assert st["mode"] == "branching_simulation"
    branches = st["branches"]
    assert len(branches) == 2

    acc_branches = [b for b in branches if b["is_accepting"]]
    assert len(acc_branches) == 1
    acc_bid = acc_branches[0]["branch_id"]

    # Switch timeline to the accepting branch only
    b_start = sess.select_branch(acc_bid)
    assert b_start["active_branch_id"] == acc_bid
    assert b_start["total_frames"] == 2  # b0 -> accepting child
    assert b_start["current_frame"]["branch_id"] == "b0"

    b_end = sess.next_step()
    assert b_end["current_frame"]["branch_id"] == acc_bid
    assert b_end["current_frame"]["transition_id"] == "t_win"
    assert b_end["status"] == "accepted"

    # Switch back to full BFS trace
    full = sess.select_branch(None)
    assert full["active_branch_id"] is None
    assert full["total_frames"] == 3


def test_engine_handles_contract_error_gracefully():
    sess = ExecutionSession("fa.simulate", {"machine": _sample_dfa(), "word": "z"})
    st = sess.get_state()
    assert st["ok"] is False
    assert st["status"] == "error"
    assert st["error"]["code"] == "INVALID_WORD"
    assert st["can_step_forward"] is False


def test_session_manager_lifecycle():
    mgr = SessionManager()
    sess = mgr.create_session("fa.simulate", {"machine": _sample_dfa(), "word": "a"})
    assert sess.session_id in mgr.list_sessions()
    assert mgr.get_session(sess.session_id) is sess

    mgr.delete_session(sess.session_id)
    with pytest.raises(KeyError):
        mgr.get_session(sess.session_id)
