
from itertools import product
from typing import Any

from core.models import CFG, CFGProduction, PDA, PDATransition


def _fresh_name(existing: set[str], base: str) -> str:
    name = base
    index = 1

    while name in existing:
        name = f"{base}_{index}"
        index += 1

    existing.add(name)
    return name


def _fresh_transition_id(existing: set[str], base: str) -> str:
    return _fresh_name(existing, base)


def convert_pda_acceptance(
    machine: PDA,
    acceptance: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """
    Convert a PDA between final-state and empty-stack acceptance.

    The stack is stored bottom-to-top, and the last pushed
    symbol is the top of the stack.
    """

    if acceptance not in {"final_state", "empty_stack"}:
        raise ValueError(
            "Acceptance must be 'final_state' or 'empty_stack'."
        )

    trace: list[dict[str, Any]] = []

    def add_trace(action: str, data: dict[str, Any]) -> None:
        trace.append({
            "step": len(trace),
            "action": action,
            "data": data,
        })

    add_trace("initialize", {
        "machine": machine.to_dict(),
        "target_acceptance": acceptance,
    })

    # No conversion is needed.
    if machine.acceptance == acceptance:
        result = {"machine": machine.to_dict()}
        add_trace("no_conversion_needed", {
            "acceptance": acceptance,
        })
        add_trace("finish", {"result": result})
        return result, trace

    states = list(machine.states)
    stack_alphabet = list(machine.stack_alphabet)
    transitions = list(machine.transitions)
    accept_states: list[str] = []
    start_state = machine.start_state
    initial_stack_symbol = machine.initial_stack_symbol

    state_names = set(states)
    stack_symbols = set(stack_alphabet)
    transition_ids = {t.id for t in transitions}

    if machine.acceptance == "final_state":
        # Convert final-state acceptance to empty-stack acceptance.
        drain_state = _fresh_name(
            state_names,
            "__PDA_DRAIN__",
        )
        states.append(drain_state)

        # From every original accepting state, the PDA may
        # nondeterministically start removing the remaining stack.
        for accepting_state in machine.accept_states:
            for stack_symbol in stack_alphabet:
                transition_id = _fresh_transition_id(
                    transition_ids,
                    f"convert_drain_{len(transitions) + 1}",
                )

                transitions.append(
                    PDATransition(
                        id=transition_id,
                        src=accepting_state,
                        input_symbol=None,
                        pop=stack_symbol,
                        push=[],
                        dst=drain_state,
                    )
                )

        # Continue removing stack symbols in the drain state.
        for stack_symbol in stack_alphabet:
            transition_id = _fresh_transition_id(
                transition_ids,
                f"convert_drain_{len(transitions) + 1}",
            )

            transitions.append(
                PDATransition(
                    id=transition_id,
                    src=drain_state,
                    input_symbol=None,
                    pop=stack_symbol,
                    push=[],
                    dst=drain_state,
                )
            )

        # Empty-stack acceptance does not use final states.
        accept_states = []

        add_trace("convert_acceptance", {
            "from": "final_state",
            "to": "empty_stack",
            "drain_state": drain_state,
            "added_transitions": len(transitions) - len(machine.transitions),
        })

    else:
        # Convert empty-stack acceptance to final-state acceptance.
        # Introduce a fresh bottom marker that original transitions
        # cannot pop.
        new_start_state = _fresh_name(
            state_names,
            "__PDA_NEW_START__",
        )
        new_final_state = _fresh_name(
            state_names,
            "__PDA_NEW_FINAL__",
        )
        bottom_marker = _fresh_name(
            stack_symbols,
            "__PDA_BOTTOM__",
        )

        states = [
            new_start_state,
            *states,
            new_final_state,
        ]
        stack_alphabet.append(bottom_marker)

        # Replace the initial stack with:
        # bottom_marker (bottom), original initial symbol (top).
        start_transition_id = _fresh_transition_id(
            transition_ids,
            "convert_start",
        )

        transitions.append(
            PDATransition(
                id=start_transition_id,
                src=new_start_state,
                input_symbol=None,
                pop=bottom_marker,
                push=[bottom_marker, machine.initial_stack_symbol],
                dst=machine.start_state,
            )
        )

        # When the original stack is empty, the bottom marker
        # becomes the top symbol and can be removed to enter
        # the new final state.
        for state in machine.states:
            transition_id = _fresh_transition_id(
                transition_ids,
                f"convert_accept_{len(transitions) + 1}",
            )

            transitions.append(
                PDATransition(
                    id=transition_id,
                    src=state,
                    input_symbol=None,
                    pop=bottom_marker,
                    push=[],
                    dst=new_final_state,
                )
            )

        start_state = new_start_state
        initial_stack_symbol = bottom_marker
        accept_states = [new_final_state]

        add_trace("convert_acceptance", {
            "from": "empty_stack",
            "to": "final_state",
            "new_start_state": new_start_state,
            "new_final_state": new_final_state,
            "bottom_marker": bottom_marker,
            "added_transitions": len(transitions) - len(machine.transitions),
        })

    converted = PDA(
        type="PDA",
        states=states,
        alphabet=list(machine.alphabet),
        stack_alphabet=stack_alphabet,
        start_state=start_state,
        initial_stack_symbol=initial_stack_symbol,
        accept_states=accept_states,
        acceptance=acceptance,
        transitions=transitions,
    )

    result = {
        "machine": converted.to_dict(),
    }

    add_trace("finish", {"result": result})

    return result, trace


def handle_pda_convert_acceptance(
    validated_inp: dict[str, Any],
    _validated_opts: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    return convert_pda_acceptance(
        validated_inp["machine"],
        validated_inp["acceptance"],
    )


def pda_to_cfg(
    machine: PDA,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """
    Convert a PDA into an equivalent CFG.

    Variables [p, A, q] represent computations that start
    in state p with A on top of the stack and finish in q
    after removing A.
    """

    trace: list[dict[str, Any]] = []

    def add_trace(action: str, data: dict[str, Any]) -> None:
        trace.append({
            "step": len(trace),
            "action": action,
            "data": data,
        })

    add_trace("initialize", {"machine": machine.to_dict()})

    states = list(machine.states)
    stack_alphabet = list(machine.stack_alphabet)

    transitions = [
        (
            t.src,
            t.input_symbol,
            t.pop,
            list(t.push),
            t.dst,
        )
        for t in machine.transitions
    ]

    if machine.acceptance == "final_state":
        existing_states = set(states)
        drain_state = _fresh_name(
            existing_states,
            "__PDA_DRAIN__",
        )
        states.append(drain_state)

        for accepting_state in machine.accept_states:
            for stack_symbol in stack_alphabet:
                transitions.append((
                    accepting_state,
                    None,
                    stack_symbol,
                    [],
                    drain_state,
                ))

        for stack_symbol in stack_alphabet:
            transitions.append((
                drain_state,
                None,
                stack_symbol,
                [],
                drain_state,
            ))

        target_states = list(machine.accept_states) + [drain_state]

        add_trace("convert_acceptance", {
            "from": "final_state",
            "to": "empty_stack",
            "drain_state": drain_state,
        })
    else:
        target_states = list(states)

    existing_symbols = set(machine.alphabet)
    variables: list[str] = []
    variable_names: dict[tuple[str, str, str], str] = {}

    for state_from in states:
        for stack_symbol in stack_alphabet:
            for state_to in states:
                variable = _fresh_name(
                    existing_symbols,
                    f"__PDA_VAR_{len(variables)}__",
                )
                variables.append(variable)
                variable_names[
                    (state_from, stack_symbol, state_to)
                ] = variable

    start_symbol = _fresh_name(
        existing_symbols,
        "__PDA_START__",
    )
    variables.insert(0, start_symbol)

    productions: list[CFGProduction] = []
    production_ids: set[str] = set()

    def add_production(lhs: str, rhs: list[str]) -> None:
        production_id = _fresh_name(
            production_ids,
            f"pda_to_cfg_{len(productions) + 1}",
        )

        production = CFGProduction(
            id=production_id,
            lhs=lhs,
            rhs=list(rhs),
        )
        productions.append(production)

        add_trace("add_production", {
            "production": production.to_dict(),
        })

    for target_state in target_states:
        add_production(
            start_symbol,
            [
                variable_names[
                    (
                        machine.start_state,
                        machine.initial_stack_symbol,
                        target_state,
                    )
                ]
            ],
        )

    for src, input_symbol, pop_symbol, push_symbols, dst in transitions:
        push_count = len(push_symbols)

        for final_state in states:
            lhs = variable_names[
                (src, pop_symbol, final_state)
            ]

            if push_count == 0:
                if final_state != dst:
                    continue

                rhs = (
                    [input_symbol]
                    if input_symbol is not None
                    else []
                )
                add_production(lhs, rhs)
                continue

            for intermediate_states in product(
                states,
                repeat=push_count - 1,
            ):
                state_sequence = [
                    dst,
                    *intermediate_states,
                    final_state,
                ]

                rhs = []

                if input_symbol is not None:
                    rhs.append(input_symbol)

                for index in range(push_count):
                    stack_index = push_count - 1 - index

                    variable = variable_names[
                        (
                            state_sequence[index],
                            push_symbols[stack_index],
                            state_sequence[index + 1],
                        )
                    ]
                    rhs.append(variable)

                add_production(lhs, rhs)

    grammar = CFG(
        type="CFG",
        variables=variables,
        terminals=list(machine.alphabet),
        start_symbol=start_symbol,
        productions=productions,
    )

    result = {"grammar": grammar.to_dict()}

    add_trace("finish", {"result": result})

    return result, trace


def handle_pda_to_cfg(
    validated_inp: dict[str, Any],
    _validated_opts: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    return pda_to_cfg(validated_inp["machine"])
