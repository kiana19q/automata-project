import json
from typing import Any

import pytest

from core.dispatcher import dispatch_raw_request


def call_op(operation: str, inp: dict[str, Any], req_id: str = "T-AUTO") -> dict[str, Any]:
    payload = {
        "schema_version": "1.0",
        "request_id": req_id,
        "operation": operation,
        "input": inp,
    }
    raw = dispatch_raw_request(json.dumps(payload))
    return json.loads(raw) if isinstance(raw, str) else raw


def sim_accepts(machine: dict[str, Any], word: str | list[str]) -> bool:
    resp = call_op("fa.simulate", {"machine": machine, "word": word})
    assert resp["ok"] is True, resp
    return resp["result"]["accepted"]


def make_odd_a_dfa() -> dict[str, Any]:
    """DFA over {a, b} accepting strings with an odd number of 'a's."""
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


def make_finite_nfa(words: list[str], alphabet: list[str]) -> dict[str, Any]:
    """Builds a small ENFA accepting exactly the given finite set of strings."""
    states = ["s0"]
    accept_states: list[str] = []
    transitions: list[dict[str, Any]] = []
    t_idx = 1
    s_idx = 1

    for w in words:
        curr = "s0"
        if not w:
            if "s0" not in accept_states:
                accept_states.append("s0")
            continue
        for ch in w:
            nxt = f"s{s_idx}"
            s_idx += 1
            states.append(nxt)
            transitions.append({"id": f"t{t_idx}", "from": curr, "symbol": ch, "to": nxt})
            t_idx += 1
            curr = nxt
        accept_states.append(curr)

    return {
        "type": "NFA",
        "states": states,
        "alphabet": alphabet,
        "start_state": "s0",
        "accept_states": accept_states,
        "transitions": transitions,
    }


SAMPLE_WORDS_AB = ["", "a", "b", "aa", "ab", "ba", "bb", "aaa", "aab", "aba", "abb", "baa", "bab", "bba", "bbb"]


# ---------------------------------------------------------------------------
# 1. fa.simulate
# ---------------------------------------------------------------------------

def test_fa_simulate_doc_example_test009():
    resp = call_op("fa.simulate", {"machine": make_odd_a_dfa(), "word": "a"}, req_id="TEST-009")
    assert resp["ok"] is True
    assert resp["result"]["accepted"] is True
    assert resp["result"]["final_states"] == ["q1"]
    assert resp["result"]["accepting_path"] == ["t1"]
    assert len(resp["trace"]) == 2
    assert resp["trace"][0]["step"] == 0
    assert resp["trace"][0]["remaining_input"] == "a"
    assert resp["trace"][1]["remaining_input"] == ""


def test_fa_simulate_enfa_with_epsilon_cycle():
    enfa = {
        "type": "ENFA",
        "states": ["q0", "q1", "q2"],
        "alphabet": ["a"],
        "start_state": "q0",
        "accept_states": ["q2"],
        "transitions": [
            {"id": "e1", "from": "q0", "symbol": None, "to": "q1"},
            {"id": "e2", "from": "q1", "symbol": None, "to": "q0"},
            {"id": "t1", "from": "q1", "symbol": "a", "to": "q2"},
        ],
    }
    resp_ok = call_op("fa.simulate", {"machine": enfa, "word": "a"})
    assert resp_ok["ok"] is True
    assert resp_ok["result"]["accepted"] is True
    assert resp_ok["result"]["accepting_path"] == ["e1", "t1"]

    resp_no = call_op("fa.simulate", {"machine": enfa, "word": ""})
    assert resp_no["ok"] is True
    assert resp_no["result"]["accepted"] is False
    assert resp_no["result"]["accepting_path"] is None


def test_fa_simulate_multichar_tokens_preserve_list_remaining():
    dfa = {
        "type": "DFA",
        "states": ["q0", "q1", "q2"],
        "alphabet": ["ab", "cd"],
        "start_state": "q0",
        "accept_states": ["q2"],
        "transitions": [
            {"id": "t1", "from": "q0", "symbol": "ab", "to": "q1"},
            {"id": "t2", "from": "q1", "symbol": "cd", "to": "q2"},
        ],
    }
    resp = call_op("fa.simulate", {"machine": dfa, "word": ["ab", "cd"]})
    assert resp["ok"] is True
    assert resp["result"]["accepted"] is True
    assert resp["trace"][0]["remaining_input"] == ["ab", "cd"]
    assert resp["trace"][1]["remaining_input"] == ["cd"]
    assert resp["trace"][2]["remaining_input"] == []


# ---------------------------------------------------------------------------
# 2. fa.remove_epsilon
# ---------------------------------------------------------------------------

def test_fa_remove_epsilon_equivalence():
    enfa = {
        "type": "ENFA",
        "states": ["q0", "q1", "q2"],
        "alphabet": ["a", "b"],
        "start_state": "q0",
        "accept_states": ["q2"],
        "transitions": [
            {"id": "e1", "from": "q0", "symbol": None, "to": "q1"},
            {"id": "e2", "from": "q1", "symbol": None, "to": "q2"},
            {"id": "t1", "from": "q1", "symbol": "a", "to": "q1"},
            {"id": "t2", "from": "q2", "symbol": "b", "to": "q2"},
        ],
    }
    resp = call_op("fa.remove_epsilon", {"machine": enfa})
    assert resp["ok"] is True
    nfa = resp["result"]["machine"]
    assert nfa["type"] == "NFA"
    assert all(t["symbol"] is not None for t in nfa["transitions"])

    for w in SAMPLE_WORDS_AB:
        assert sim_accepts(nfa, w) == sim_accepts(enfa, w), f"Mismatch on '{w}'"


# ---------------------------------------------------------------------------
# 3. fa.determinize
# ---------------------------------------------------------------------------

def test_fa_determinize_complete_and_equivalent():
    nfa = {
        "type": "NFA",
        "states": ["q0", "q1", "q2"],
        "alphabet": ["a", "b"],
        "start_state": "q0",
        "accept_states": ["q2"],
        "transitions": [
            {"id": "t1", "from": "q0", "symbol": "a", "to": "q0"},
            {"id": "t2", "from": "q0", "symbol": "b", "to": "q0"},
            {"id": "t3", "from": "q0", "symbol": "a", "to": "q1"},
            {"id": "t4", "from": "q1", "symbol": "b", "to": "q2"},
        ],
    }
    resp = call_op("fa.determinize", {"machine": nfa})
    assert resp["ok"] is True
    dfa = resp["result"]["machine"]
    assert dfa["type"] == "DFA"
    assert "state_mapping" in resp["result"]
    # Complete DFA check
    assert len(dfa["transitions"]) == len(dfa["states"]) * len(dfa["alphabet"])

    for w in SAMPLE_WORDS_AB:
        assert sim_accepts(dfa, w) == w.endswith("ab"), f"Mismatch on '{w}'"


# ---------------------------------------------------------------------------
# 4. fa.minimize
# ---------------------------------------------------------------------------

def test_fa_minimize_merges_equivalent_and_drops_unreachable():
    # Equivalent to odd number of 'a's, with duplicate states + unreachable state
    redundant_dfa = {
        "type": "DFA",
        "states": ["q0", "q1", "q2", "q3", "q_dead_unreach"],
        "alphabet": ["a", "b"],
        "start_state": "q0",
        "accept_states": ["q1", "q3"],
        "transitions": [
            {"id": "t1", "from": "q0", "symbol": "a", "to": "q1"},
            {"id": "t2", "from": "q0", "symbol": "b", "to": "q2"},
            {"id": "t3", "from": "q2", "symbol": "a", "to": "q3"},
            {"id": "t4", "from": "q2", "symbol": "b", "to": "q0"},
            {"id": "t5", "from": "q1", "symbol": "a", "to": "q0"},
            {"id": "t6", "from": "q1", "symbol": "b", "to": "q3"},
            {"id": "t7", "from": "q3", "symbol": "a", "to": "q2"},
            {"id": "t8", "from": "q3", "symbol": "b", "to": "q1"},
            {"id": "t9", "from": "q_dead_unreach", "symbol": "a", "to": "q_dead_unreach"},
            {"id": "t10", "from": "q_dead_unreach", "symbol": "b", "to": "q_dead_unreach"},
        ],
    }
    resp = call_op("fa.minimize", {"machine": redundant_dfa})
    assert resp["ok"] is True
    min_dfa = resp["result"]["machine"]
    assert len(min_dfa["states"]) == 2
    assert len(min_dfa["transitions"]) == 4

    for w in SAMPLE_WORDS_AB:
        assert sim_accepts(min_dfa, w) == (w.count("a") % 2 == 1), f"Mismatch on '{w}'"


# ---------------------------------------------------------------------------
# 5. fa.to_regex
# ---------------------------------------------------------------------------

def test_fa_to_regex_roundtrip_and_empty_language():
    dfa = make_odd_a_dfa()
    resp = call_op("fa.to_regex", {"machine": dfa})
    assert resp["ok"] is True
    pattern = resp["result"]["regex"]

    for w in SAMPLE_WORDS_AB:
        mem = call_op("regex.membership", {"regex": pattern, "alphabet": ["a", "b"], "word": w})
        assert mem["ok"] is True
        assert mem["result"]["accepted"] == (w.count("a") % 2 == 1), f"Mismatch on '{w}' with regex {pattern}"

    empty_dfa = {
        "type": "DFA",
        "states": ["q0"],
        "alphabet": ["a"],
        "start_state": "q0",
        "accept_states": [],
        "transitions": [{"id": "t1", "from": "q0", "symbol": "a", "to": "q0"}],
    }
    empty_resp = call_op("fa.to_regex", {"machine": empty_dfa})
    assert empty_resp["ok"] is True
    assert empty_resp["result"]["regex"] == "∅"


# ---------------------------------------------------------------------------
# 6 & 7. regex.to_enfa & regex.membership
# ---------------------------------------------------------------------------

def test_regex_operators_and_multichar():
    # (a|b)*abb
    for w, expected in [("", False), ("abb", True), ("ababb", True), ("abba", False)]:
        r = call_op("regex.membership", {"regex": "(a|b)*abb", "alphabet": ["a", "b"], "word": w})
        assert r["ok"] is True
        assert r["result"]["accepted"] is expected
        assert (r["result"]["witness"] is not None) is expected

    # +, ?, ε, ∅
    assert call_op("regex.membership", {"regex": "a+", "alphabet": ["a"], "word": ""})["result"]["accepted"] is False
    assert call_op("regex.membership", {"regex": "a+", "alphabet": ["a"], "word": "aa"})["result"]["accepted"] is True
    assert call_op("regex.membership", {"regex": "a?", "alphabet": ["a"], "word": ""})["result"]["accepted"] is True
    assert call_op("regex.membership", {"regex": "a?", "alphabet": ["a"], "word": "aa"})["result"]["accepted"] is False
    assert call_op("regex.membership", {"regex": "ε", "alphabet": ["a"], "word": ""})["result"]["accepted"] is True
    assert call_op("regex.membership", {"regex": "∅", "alphabet": ["a"], "word": ""})["result"]["accepted"] is False

    # Multi-char token
    mc = call_op("regex.membership", {"regex": "'ab'+", "alphabet": ["ab"], "word": ["ab", "ab"]})
    assert mc["ok"] is True and mc["result"]["accepted"] is True


@pytest.mark.parametrize("bad_regex", ["", "()", "(a|b", "a|b)", "c", "'unclosed", "*a"])
def test_regex_invalid_returns_contract_error(bad_regex: str):
    resp = call_op("regex.to_enfa", {"regex": bad_regex, "alphabet": ["a", "b"]})
    assert resp["ok"] is False
    assert resp["error"]["code"] == "INVALID_REGEX"


# ---------------------------------------------------------------------------
# 8. fa.language_operation (all 8 kinds)
# ---------------------------------------------------------------------------

def test_fa_language_operations_all_8_kinds():
    m1 = make_finite_nfa(["a", "ab"], ["a", "b"])
    m2 = make_finite_nfa(["ab", "b"], ["a", "b"])
    alpha = ["a", "b"]

    # complement
    comp = call_op("fa.language_operation", {"kind": "complement", "machines": [m1], "alphabet": alpha})["result"]["machine"]
    assert sim_accepts(comp, "a") is False
    assert sim_accepts(comp, "b") is True
    assert sim_accepts(comp, "") is True

    # star
    star = call_op("fa.language_operation", {"kind": "star", "machines": [m1], "alphabet": alpha})["result"]["machine"]
    assert sim_accepts(star, "") is True
    assert sim_accepts(star, "aab") is True
    assert sim_accepts(star, "b") is False

    # reversal
    rev = call_op("fa.language_operation", {"kind": "reversal", "machines": [m1], "alphabet": alpha})["result"]["machine"]
    assert sim_accepts(rev, "ba") is True
    assert sim_accepts(rev, "a") is True
    assert sim_accepts(rev, "ab") is False

    # union
    uni = call_op("fa.language_operation", {"kind": "union", "machines": [m1, m2], "alphabet": alpha})["result"]["machine"]
    for w in ["a", "ab", "b"]:
        assert sim_accepts(uni, w) is True
    assert sim_accepts(uni, "ba") is False

    # intersection
    inter = call_op("fa.language_operation", {"kind": "intersection", "machines": [m1, m2], "alphabet": alpha})["result"]["machine"]
    assert sim_accepts(inter, "ab") is True
    assert sim_accepts(inter, "a") is False
    assert sim_accepts(inter, "b") is False

    # difference (L1 \ L2 = {"a"})
    diff = call_op("fa.language_operation", {"kind": "difference", "machines": [m1, m2], "alphabet": alpha})["result"]["machine"]
    assert sim_accepts(diff, "a") is True
    assert sim_accepts(diff, "ab") is False
    assert sim_accepts(diff, "b") is False

    # symmetric_difference ({"a", "b"})
    sdiff = call_op("fa.language_operation", {"kind": "symmetric_difference", "machines": [m1, m2], "alphabet": alpha})["result"]["machine"]
    assert sim_accepts(sdiff, "a") is True
    assert sim_accepts(sdiff, "b") is True
    assert sim_accepts(sdiff, "ab") is False

    # concat ({"aab", "ab", "abab", "abb"})
    cat = call_op("fa.language_operation", {"kind": "concat", "machines": [m1, m2], "alphabet": alpha})["result"]["machine"]
    for w in ["aab", "ab", "abab", "abb"]:
        assert sim_accepts(cat, w) is True
    assert sim_accepts(cat, "a") is False
    assert sim_accepts(cat, "b") is False


# ---------------------------------------------------------------------------
# 9 & 10. regular_grammar.to_fa & fa.to_regular_grammar
# ---------------------------------------------------------------------------

def test_regular_grammar_right_and_left_linear():
    # Right-linear: S -> a b S | c  ==> (ab)* c
    right_g = {
        "type": "CFG",
        "variables": ["S"],
        "terminals": ["a", "b", "c"],
        "start_symbol": "S",
        "productions": [
            {"id": "p1", "lhs": "S", "rhs": ["a", "b", "S"]},
            {"id": "p2", "lhs": "S", "rhs": ["c"]},
        ],
    }
    fa_r = call_op("regular_grammar.to_fa", {"grammar": right_g, "orientation": "right"})["result"]["machine"]
    assert sim_accepts(fa_r, "c") is True
    assert sim_accepts(fa_r, "abc") is True
    assert sim_accepts(fa_r, "ababc") is True
    assert sim_accepts(fa_r, "ab") is False

    # Left-linear: S -> S a | b ==> b a*
    left_g = {
        "type": "CFG",
        "variables": ["S"],
        "terminals": ["a", "b"],
        "start_symbol": "S",
        "productions": [
            {"id": "p1", "lhs": "S", "rhs": ["S", "a"]},
            {"id": "p2", "lhs": "S", "rhs": ["b"]},
        ],
    }
    fa_l = call_op("regular_grammar.to_fa", {"grammar": left_g, "orientation": "left"})["result"]["machine"]
    assert sim_accepts(fa_l, "b") is True
    assert sim_accepts(fa_l, "baaa") is True
    assert sim_accepts(fa_l, "ab") is False

    # Invalid non-regular production: S -> a S b
    bad_g = {
        "type": "CFG",
        "variables": ["S"],
        "terminals": ["a", "b"],
        "start_symbol": "S",
        "productions": [{"id": "p1", "lhs": "S", "rhs": ["a", "S", "b"]}],
    }
    bad_resp = call_op("regular_grammar.to_fa", {"grammar": bad_g, "orientation": "right"})
    assert bad_resp["ok"] is False
    assert bad_resp["error"]["code"] == "INVALID_GRAMMAR"


def test_fa_to_regular_grammar_roundtrip():
    dfa = make_odd_a_dfa()
    g_resp = call_op("fa.to_regular_grammar", {"machine": dfa})
    assert g_resp["ok"] is True
    grammar = g_resp["result"]["grammar"]

    back_fa = call_op("regular_grammar.to_fa", {"grammar": grammar, "orientation": "right"})["result"]["machine"]
    for w in SAMPLE_WORDS_AB:
        assert sim_accepts(back_fa, w) == (w.count("a") % 2 == 1), f"Round-trip mismatch on '{w}'"
