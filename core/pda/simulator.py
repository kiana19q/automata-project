
from collections import deque
from dataclasses import dataclass
from typing import Any

from core.models import PDA, PDATransition


@dataclass(frozen=True)
class _PDAConfig:
    state: str
    input_index: int
    stack: tuple[str, ...]
    branch_id: str


def _config_key(
    cfg: _PDAConfig,
) -> tuple[str, int, tuple[str, ...]]:
    """Return the configuration identity used for duplicate detection."""
    return cfg.state, cfg.input_index, cfg.stack


def _config_to_dict(
    cfg: _PDAConfig,
    word: list[str],
) -> dict[str, Any]:
    return {
        "state": cfg.state,
        "input_index": cfg.input_index,
        "remaining_input": word[cfg.input_index:],
        "stack": list(cfg.stack),
        "branch_id": cfg.branch_id,
    }


def _is_accepting(
    machine: PDA,
    cfg: _PDAConfig,
    word_length: int,
) -> bool:
    """Check acceptance after the entire input has been consumed."""
    if cfg.input_index != word_length:
        return False

    if machine.acceptance == "final_state":
        return cfg.state in machine.accept_states

    if machine.acceptance == "empty_stack":
        return len(cfg.stack) == 0

    return False


def _applicable_transitions(
    cfg: _PDAConfig,
    word: list[str],
    adjacency: dict[tuple[str, str], list[PDATransition]],
) -> list[PDATransition]:
    """Find transitions matching the current state, stack top and input."""
    if not cfg.stack:
        return []

    stack_top = cfg.stack[-1]
    candidates = adjacency.get((cfg.state, stack_top), [])

    applicable = []

    for transition in candidates:
        if transition.input_symbol is None:
            applicable.append(transition)
        elif (
            cfg.input_index < len(word)
            and word[cfg.input_index] == transition.input_symbol
        ):
            applicable.append(transition)

    return applicable


def _apply_transition(
    cfg: _PDAConfig,
    transition: PDATransition,
) -> tuple[str, int, tuple[str, ...]]:
    """
    Apply a transition.

    Stack convention:
    - Stack is stored from bottom to top.
    - The last element is the top.
    - The top symbol is popped.
    - Push symbols are appended in the given order.
    """
    new_stack = list(cfg.stack)
    new_stack.pop()
    new_stack.extend(transition.push)

    new_input_index = cfg.input_index

    if transition.input_symbol is not None:
        new_input_index += 1

    return (
        transition.dst,
        new_input_index,
        tuple(new_stack),
    )


def simulate_pda(
    machine: PDA,
    word: list[str],
    max_steps: int = 10000,
    max_configurations: int = 10000,
    strategy: str = "bfs",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """
    Simulate a nondeterministic PDA using breadth-first search.

    Acceptance is checked only after consuming the entire input.
    Repeated configurations are skipped to prevent infinite loops
    caused by epsilon transitions.
    """
    if strategy != "bfs":
        raise ValueError("Only the 'bfs' strategy is supported.")

    applied_limits = {
        "max_steps": max_steps,
        "max_configurations": max_configurations,
        "strategy": strategy,
    }

    adjacency: dict[
        tuple[str, str],
        list[PDATransition],
    ] = {}

    for transition in machine.transitions:
        key = (transition.src, transition.pop)
        adjacency.setdefault(key, []).append(transition)

    root = _PDAConfig(
        state=machine.start_state,
        input_index=0,
        stack=(machine.initial_stack_symbol,),
        branch_id="b0",
    )

    trace: list[dict[str, Any]] = [
        {
            "step": 0,
            **_config_to_dict(root, word),
        }
    ]

    steps_executed = 0
    configurations_explored = 1

    def make_result(
        status: str,
        accepted: bool | None,
        final_configs: list[_PDAConfig],
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        result = {
            "status": status,
            "accepted": accepted,
            "final_configurations": [
                _config_to_dict(cfg, word)
                for cfg in final_configs
            ],
            "applied_limits": applied_limits,
            "steps_executed": steps_executed,
            "configurations_explored": configurations_explored,
        }

        return result, trace

    if _is_accepting(machine, root, len(word)):
        return make_result("accepted", True, [root])

    queue: deque[_PDAConfig] = deque([root])
    visited = {_config_key(root)}

    rejected_finals: list[_PDAConfig] = []

    while queue:
        parent = queue.popleft()

        transitions = _applicable_transitions(
            parent,
            word,
            adjacency,
        )

        generated_child = False

        for transition in transitions:
            next_state, next_index, next_stack = _apply_transition(
                parent,
                transition,
            )

            child_key = (
                next_state,
                next_index,
                next_stack,
            )

            if child_key in visited:
                continue

            if (
                steps_executed + 1 > max_steps
                or configurations_explored + 1 > max_configurations
            ):
                pending = [parent, *queue]
                return make_result("incomplete", None, pending)

            visited.add(child_key)

            steps_executed += 1
            configurations_explored += 1
            generated_child = True

            child = _PDAConfig(
                state=next_state,
                input_index=next_index,
                stack=next_stack,
                branch_id=f"b{configurations_explored - 1}",
            )

            trace.append(
                {
                    "step": len(trace),
                    **_config_to_dict(child, word),
                    "transition_id": transition.id,
                    "parent_branch_id": parent.branch_id,
                }
            )

            if _is_accepting(machine, child, len(word)):
                return make_result("accepted", True, [child])

            queue.append(child)

        if not generated_child:
            rejected_finals.append(parent)

    return make_result(
        "rejected",
        False,
        rejected_finals,
    )


def handle_pda_simulate(
    validated_inp: dict[str, Any],
    validated_opts: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    return simulate_pda(
        machine=validated_inp["machine"],
        word=validated_inp["word"],
        max_steps=validated_opts["max_steps"],
        max_configurations=validated_opts["max_configurations"],
        strategy=validated_opts["strategy"],
    )


def handle_pda_membership(
    validated_inp: dict[str, Any],
    validated_opts: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Check whether a word belongs to the language of a PDA."""
    return simulate_pda(
        machine=validated_inp["machine"],
        word=validated_inp["word"],
        max_steps=10000,
        max_configurations=10000,
        strategy="bfs",
    )
