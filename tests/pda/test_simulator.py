
from core.models import PDA, PDATransition
from core.pda.simulator import simulate_pda


def make_pda(
    *,
    states,
    alphabet,
    stack_alphabet,
    start_state,
    initial_stack_symbol,
    accept_states,
    acceptance,
    transitions,
):
    return PDA(
        type="PDA",
        states=states,
        alphabet=alphabet,
        stack_alphabet=stack_alphabet,
        start_state=start_state,
        initial_stack_symbol=initial_stack_symbol,
        accept_states=accept_states,
        acceptance=acceptance,
        transitions=transitions,
    )


def test_accepts_by_final_state():
    machine = make_pda(
        states=["q0", "q1"],
        alphabet=["a"],
        stack_alphabet=["Z", "X"],
        start_state="q0",
        initial_stack_symbol="Z",
        accept_states=["q1"],
        acceptance="final_state",
        transitions=[
            PDATransition("t1", "q0", "a", "Z", ["Z"], "q1"),
        ],
    )

    result, trace = simulate_pda(machine, ["a"])

    assert result["status"] == "accepted"
    assert result["accepted"] is True
    assert trace[-1]["state"] == "q1"
    assert trace[-1]["input_index"] == 1


def test_does_not_accept_if_input_is_not_fully_consumed():
    machine = make_pda(
        states=["q0", "q1"],
        alphabet=["a", "b"],
        stack_alphabet=["Z"],
        start_state="q0",
        initial_stack_symbol="Z",
        accept_states=["q1"],
        acceptance="final_state",
        transitions=[
            PDATransition("t1", "q0", "a", "Z", ["Z"], "q1"),
        ],
    )

    result, _ = simulate_pda(machine, ["a", "b"])

    assert result["status"] == "rejected"
    assert result["accepted"] is False


def test_accepts_by_empty_stack():
    machine = make_pda(
        states=["q0"],
        alphabet=["a"],
        stack_alphabet=["Z"],
        start_state="q0",
        initial_stack_symbol="Z",
        accept_states=[],
        acceptance="empty_stack",
        transitions=[
            PDATransition("t1", "q0", "a", "Z", [], "q0"),
        ],
    )

    result, trace = simulate_pda(machine, ["a"])

    assert result["status"] == "accepted"
    assert result["accepted"] is True
    assert trace[-1]["stack"] == []


def test_supports_epsilon_transition():
    machine = make_pda(
        states=["q0", "q1", "q2"],
        alphabet=["a"],
        stack_alphabet=["Z", "X"],
        start_state="q0",
        initial_stack_symbol="Z",
        accept_states=["q2"],
        acceptance="final_state",
        transitions=[
            PDATransition("t1", "q0", None, "Z", ["X", "Z"], "q1"),
            PDATransition("t2", "q1", "a", "Z", [], "q2"),
        ],
    )

    result, trace = simulate_pda(machine, ["a"])

    assert result["status"] == "accepted"
    assert result["accepted"] is True
    assert trace[1]["input_index"] == 0
    assert trace[1]["stack"] == ["X", "Z"]
    assert trace[2]["input_index"] == 1


def test_epsilon_cycle_does_not_loop_forever():
    machine = make_pda(
        states=["q0", "q1"],
        alphabet=[],
        stack_alphabet=["Z"],
        start_state="q0",
        initial_stack_symbol="Z",
        accept_states=[],
        acceptance="final_state",
        transitions=[
            PDATransition("t1", "q0", None, "Z", ["Z"], "q1"),
            PDATransition("t2", "q1", None, "Z", ["Z"], "q0"),
        ],
    )

    result, trace = simulate_pda(
        machine,
        [],
        max_steps=20,
        max_configurations=20,
    )

    assert result["status"] == "rejected"
    assert result["accepted"] is False
    assert result["configurations_explored"] == 2
    assert len(trace) == 2


def test_rejects_when_no_transition_is_applicable():
    machine = make_pda(
        states=["q0"],
        alphabet=["a"],
        stack_alphabet=["Z"],
        start_state="q0",
        initial_stack_symbol="Z",
        accept_states=["q0"],
        acceptance="final_state",
        transitions=[],
    )

    result, _ = simulate_pda(machine, ["a"])

    # Being in an accepting state is not enough while input remains.
    assert result["status"] == "rejected"
    assert result["accepted"] is False


def test_returns_incomplete_when_step_limit_is_reached():
    machine = make_pda(
        states=["q0", "q1", "q2"],
        alphabet=["a"],
        stack_alphabet=["Z"],
        start_state="q0",
        initial_stack_symbol="Z",
        accept_states=["q2"],
        acceptance="final_state",
        transitions=[
            PDATransition("t1", "q0", "a", "Z", ["Z"], "q1"),
            PDATransition("t2", "q1", None, "Z", ["Z"], "q2"),
        ],
    )

    result, _ = simulate_pda(
        machine,
        ["a"],
        max_steps=1,
        max_configurations=10,
    )

    assert result["status"] == "incomplete"
    assert result["accepted"] is None
    assert result["steps_executed"] == 1


def test_push_order_places_last_symbol_on_top():
    machine = make_pda(
        states=["q0", "q1"],
        alphabet=[],
        stack_alphabet=["Z", "A", "B"],
        start_state="q0",
        initial_stack_symbol="Z",
        accept_states=["q1"],
        acceptance="final_state",
        transitions=[
            PDATransition("t1", "q0", None, "Z", ["A", "B"], "q1"),
        ],
    )

    result, trace = simulate_pda(machine, [])

    assert result["status"] == "accepted"
    assert trace[-1]["stack"] == ["A", "B"]
