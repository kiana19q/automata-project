
from itertools import product

from core.models import PDA, PDATransition, CFG, CFGProduction
from core.pda.conversions import pda_to_cfg, convert_pda_acceptance
from core.pda.simulator import simulate_pda
from core.cfg.algorithms import generate_strings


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


def cfg_from_dict(grammar):
    return CFG(
        type=grammar["type"],
        variables=grammar["variables"],
        terminals=grammar["terminals"],
        start_symbol=grammar["start_symbol"],
        productions=[
            CFGProduction(**production)
            for production in grammar["productions"]
        ],
    )


def pda_from_dict(machine):
    return PDA(
        type=machine["type"],
        states=machine["states"],
        alphabet=machine["alphabet"],
        stack_alphabet=machine["stack_alphabet"],
        start_state=machine["start_state"],
        initial_stack_symbol=machine["initial_stack_symbol"],
        accept_states=machine["accept_states"],
        acceptance=machine["acceptance"],
        transitions=[
            PDATransition(
                id=transition["id"],
                src=transition["from"],
                input_symbol=transition["input_symbol"],
                pop=transition["pop"],
                push=transition["push"],
                dst=transition["to"],
            )
            for transition in machine["transitions"]
        ],
    )


def compare_languages(machine, grammar, max_length=3):
    generated = generate_strings(
        grammar,
        max_length=max_length,
        max_depth=30,
        max_steps=10000,
    )

    cfg_language = {tuple(word) for word in generated}
    pda_language = set()

    for length in range(max_length + 1):
        for word in product(machine.alphabet, repeat=length):
            result, _ = simulate_pda(machine, list(word))

            if result["accepted"] is True:
                pda_language.add(tuple(word))

    assert cfg_language == pda_language


def compare_pda_languages(original, converted, max_length=3):
    assert original.alphabet == converted.alphabet

    for length in range(max_length + 1):
        for word in product(original.alphabet, repeat=length):
            original_result, _ = simulate_pda(original, list(word))
            converted_result, _ = simulate_pda(converted, list(word))

            assert original_result["accepted"] == converted_result["accepted"], (
                f"Language mismatch for word {word}: "
                f"original={original_result['accepted']}, "
                f"converted={converted_result['accepted']}"
            )


def test_pda_to_cfg_empty_stack_acceptance():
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

    result, trace = pda_to_cfg(machine)
    grammar = result["grammar"]

    assert grammar["type"] == "CFG"
    assert grammar["start_symbol"] in grammar["variables"]
    assert grammar["terminals"] == ["a"]
    assert grammar["productions"]
    assert trace


def test_pda_to_cfg_final_state_acceptance():
    machine = make_pda(
        states=["q0", "q1"],
        alphabet=["a"],
        stack_alphabet=["Z"],
        start_state="q0",
        initial_stack_symbol="Z",
        accept_states=["q1"],
        acceptance="final_state",
        transitions=[
            PDATransition("t1", "q0", "a", "Z", ["Z"], "q1"),
        ],
    )

    result, _ = pda_to_cfg(machine)
    grammar = cfg_from_dict(result["grammar"])

    assert grammar.type == "CFG"
    assert grammar.productions

    compare_languages(machine, grammar, max_length=2)


def test_pda_to_cfg_preserves_push_order():
    machine = make_pda(
        states=["q0", "q1", "q2", "q3"],
        alphabet=["a"],
        stack_alphabet=["Z", "A", "B"],
        start_state="q0",
        initial_stack_symbol="Z",
        accept_states=[],
        acceptance="empty_stack",
        transitions=[
            PDATransition("t1", "q0", "a", "Z", ["A", "B"], "q1"),
            PDATransition("t2", "q1", None, "B", [], "q2"),
            PDATransition("t3", "q2", None, "A", [], "q3"),
        ],
    )

    result, _ = pda_to_cfg(machine)
    grammar = cfg_from_dict(result["grammar"])

    compare_languages(machine, grammar, max_length=1)


def test_pda_to_cfg_epsilon_language():
    machine = make_pda(
        states=["q0"],
        alphabet=[],
        stack_alphabet=["Z"],
        start_state="q0",
        initial_stack_symbol="Z",
        accept_states=[],
        acceptance="empty_stack",
        transitions=[
            PDATransition("t1", "q0", None, "Z", [], "q0"),
        ],
    )

    result, _ = pda_to_cfg(machine)
    grammar = cfg_from_dict(result["grammar"])

    compare_languages(machine, grammar, max_length=0)


def test_convert_final_state_to_empty_stack():
    machine = make_pda(
        states=["q0", "q1"],
        alphabet=["a"],
        stack_alphabet=["Z"],
        start_state="q0",
        initial_stack_symbol="Z",
        accept_states=["q1"],
        acceptance="final_state",
        transitions=[
            PDATransition("t1", "q0", "a", "Z", ["Z"], "q1"),
        ],
    )

    result, trace = convert_pda_acceptance(machine, "empty_stack")
    converted = pda_from_dict(result["machine"])

    assert converted.acceptance == "empty_stack"
    assert converted.accept_states == []
    assert len(converted.states) > len(machine.states)
    assert trace

    compare_pda_languages(machine, converted, max_length=3)


def test_convert_empty_stack_to_final_state():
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

    result, trace = convert_pda_acceptance(machine, "final_state")
    converted = pda_from_dict(result["machine"])

    assert converted.acceptance == "final_state"
    assert len(converted.accept_states) > 0
    assert len(converted.states) > len(machine.states)
    assert trace

    compare_pda_languages(machine, converted, max_length=3)


def test_convert_acceptance_same_mode():
    machine = make_pda(
        states=["q0", "q1"],
        alphabet=["a"],
        stack_alphabet=["Z"],
        start_state="q0",
        initial_stack_symbol="Z",
        accept_states=["q1"],
        acceptance="final_state",
        transitions=[
            PDATransition("t1", "q0", "a", "Z", ["Z"], "q1"),
        ],
    )

    result, trace = convert_pda_acceptance(machine, "final_state")
    converted = pda_from_dict(result["machine"])

    assert converted.acceptance == machine.acceptance
    assert converted.states == machine.states
    assert converted.accept_states == machine.accept_states
    assert trace

    compare_pda_languages(machine, converted, max_length=3)
