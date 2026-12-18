from collections import deque
from dataclasses import dataclass
from typing import Any

from core.models import TM, TMTransition


@dataclass
class _TMConfig:
    state: str
    head_position: int
    tape: dict[int, str]
    branch_id: str


def _render_sparse_tape(tape: dict[int, str]) -> list[dict[str, Any]]:
    """Returns only non-blank cells as [{'position': int, 'symbol': str}, ...]."""
    return [{"position": pos, "symbol": tape[pos]} for pos in sorted(tape.keys())]


def _config_to_dict(cfg: _TMConfig) -> dict[str, Any]:
    return {
        "state": cfg.state,
        "head_position": cfg.head_position,
        "tape": _render_sparse_tape(cfg.tape),
        "branch_id": cfg.branch_id,
    }


def _apply_transition(
    tape: dict[int, str],
    head: int,
    tr: TMTransition,
    blank: str,
) -> tuple[dict[int, str], int]:
    new_tape = dict(tape)
    if tr.write == blank:
        new_tape.pop(head, None)
    else:
        new_tape[head] = tr.write

    if tr.move == "L":
        new_head = head - 1
    elif tr.move == "R":
        new_head = head + 1
    else:  # "S"
        new_head = head

    return new_tape, new_head


def simulate_tm(
    machine: TM,
    word: list[str],
    max_steps: int = 10000,
    max_configurations: int = 10000,
    strategy: str = "bfs",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    accept_set = set(machine.accept_states)
    reject_set = set(machine.reject_states)
    applied_limits = {
        "max_steps": max_steps,
        "max_configurations": max_configurations,
        "strategy": strategy,
    }

    adj: dict[tuple[str, str], list[TMTransition]] = {}
    for tr in machine.transitions:
        adj.setdefault((tr.src, tr.read), []).append(tr)

    init_tape: dict[int, str] = {}
    for idx, sym in enumerate(word):
        if sym != machine.blank_symbol:
            init_tape[idx] = sym

    root = _TMConfig(
        state=machine.start_state,
        head_position=0,
        tape=init_tape,
        branch_id="b0",
    )

    steps_executed = 0
    configurations_explored = 1
    trace: list[dict[str, Any]] = [
        {
            "step": 0,
            **_config_to_dict(root),
        }
    ]

    if root.state in accept_set:
        return (
            {
                "status": "accepted",
                "accepted": True,
                "final_configurations": [_config_to_dict(root)],
                "applied_limits": applied_limits,
                "steps_executed": steps_executed,
                "configurations_explored": configurations_explored,
            },
            trace,
        )

    if root.state in reject_set:
        return (
            {
                "status": "rejected",
                "accepted": False,
                "final_configurations": [_config_to_dict(root)],
                "applied_limits": applied_limits,
                "steps_executed": steps_executed,
                "configurations_explored": configurations_explored,
            },
            trace,
        )

    queue: deque[_TMConfig] = deque([root])
    rejected_finals: list[_TMConfig] = []

    while queue:
        parent = queue.popleft()
        curr_sym = parent.tape.get(parent.head_position, machine.blank_symbol)
        transitions = adj.get((parent.state, curr_sym), [])

        # No valid transition from a non-accepting state => branch rejects immediately
        if not transitions:
            rejected_finals.append(parent)
            continue

        for tr in transitions:
            # Check both limits before creating a child configuration
            if steps_executed + 1 > max_steps or configurations_explored + 1 > max_configurations:
                incomplete_finals = [_config_to_dict(parent)] + [_config_to_dict(c) for c in queue]
                return (
                    {
                        "status": "incomplete",
                        "accepted": None,
                        "final_configurations": incomplete_finals,
                        "applied_limits": applied_limits,
                        "steps_executed": steps_executed,
                        "configurations_explored": configurations_explored,
                    },
                    trace,
                )

            steps_executed += 1
            configurations_explored += 1
            child_branch_id = f"b{configurations_explored - 1}"
            next_tape, next_head = _apply_transition(
                parent.tape, parent.head_position, tr, machine.blank_symbol
            )
            child = _TMConfig(
                state=tr.dst,
                head_position=next_head,
                tape=next_tape,
                branch_id=child_branch_id,
            )

            trace.append(
                {
                    "step": len(trace),
                    **_config_to_dict(child),
                    "transition_id": tr.id,
                    "parent_branch_id": parent.branch_id,
                }
            )

            if child.state in accept_set:
                return (
                    {
                        "status": "accepted",
                        "accepted": True,
                        "final_configurations": [_config_to_dict(child)],
                        "applied_limits": applied_limits,
                        "steps_executed": steps_executed,
                        "configurations_explored": configurations_explored,
                    },
                    trace,
                )

            if child.state in reject_set:
                rejected_finals.append(child)
            else:
                queue.append(child)

    return (
        {
            "status": "rejected",
            "accepted": False,
            "final_configurations": [_config_to_dict(c) for c in rejected_finals],
            "applied_limits": applied_limits,
            "steps_executed": steps_executed,
            "configurations_explored": configurations_explored,
        },
        trace,
    )


def handle_tm_simulate(
    validated_inp: dict[str, Any],
    validated_opts: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    return simulate_tm(
        machine=validated_inp["machine"],
        word=validated_inp["word"],
        max_steps=validated_opts["max_steps"],
        max_configurations=validated_opts["max_configurations"],
        strategy=validated_opts["strategy"],
    )
