from collections import deque
from dataclasses import dataclass
from typing import Any

from core.models import TM, TMTransition


def _render_tape(
    tape: dict[int, str],
    head: int,
    blank: str,
) -> tuple[list[str], int, int]:
    """Returns (tape_window, head_index_in_window, left_offset)."""
    if tape:
        min_pos = min(head, min(tape.keys()))
        max_pos = max(head, max(tape.keys()))
    else:
        min_pos = head
        max_pos = head

    window = [tape.get(pos, blank) for pos in range(min_pos, max_pos + 1)]
    return window, head - min_pos, min_pos


def _freeze_tape(tape: dict[int, str]) -> tuple[tuple[int, str], ...]:
    return tuple(sorted(tape.items()))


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


def _make_step_entry(
    step: int,
    state: str,
    tape: dict[int, str],
    head: int,
    blank: str,
    tr: TMTransition | None = None,
) -> dict[str, Any]:
    window, rel_head, offset = _render_tape(tape, head, blank)
    entry: dict[str, Any] = {
        "step": step,
        "state": state,
        "head": rel_head,
        "tape_offset": offset,
        "tape": window,
    }
    if tr is not None:
        entry["transition_id"] = tr.id
        entry["read"] = tr.read
        entry["write"] = tr.write
        entry["move"] = tr.move
    return entry


def _build_result(
    status: str,
    accepted: bool | None,
    halted: bool,
    final_state: str,
    tape: dict[int, str],
    head: int,
    blank: str,
    steps: int,
    explored_configurations: int,
    limit_reached: str | None = None,
) -> dict[str, Any]:
    window, rel_head, offset = _render_tape(tape, head, blank)
    return {
        "status": status,  # "accepted" | "rejected" | "undecided"
        "accepted": accepted,
        "halted": halted,
        "final_state": final_state,
        "final_head": rel_head,
        "tape_offset": offset,
        "final_tape": window,
        "steps": steps,
        "explored_configurations": explored_configurations,
        "limit_reached": limit_reached,
    }


def _simulate_dtm(
    machine: TM,
    init_tape: dict[int, str],
    max_steps: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    accept_set = set(machine.accept_states)
    reject_set = set(machine.reject_states)
    adj: dict[tuple[str, str], TMTransition] = {}
    for tr in machine.transitions:
        adj[(tr.src, tr.read)] = tr

    state = machine.start_state
    tape = dict(init_tape)
    head = 0
    trace = [_make_step_entry(0, state, tape, head, machine.blank_symbol)]

    if state in accept_set:
        return (
            _build_result("accepted", True, True, state, tape, head, machine.blank_symbol, 0, 1),
            trace,
        )
    if state in reject_set:
        return (
            _build_result("rejected", False, True, state, tape, head, machine.blank_symbol, 0, 1),
            trace,
        )

    for step in range(1, max_steps + 1):
        curr_sym = tape.get(head, machine.blank_symbol)
        tr = adj.get((state, curr_sym))
        if tr is None:
            return (
                _build_result("rejected", False, True, state, tape, head, machine.blank_symbol, step - 1, step),
                trace,
            )

        tape, head = _apply_transition(tape, head, tr, machine.blank_symbol)
        state = tr.dst
        trace.append(_make_step_entry(step, state, tape, head, machine.blank_symbol, tr))

        if state in accept_set:
            return (
                _build_result("accepted", True, True, state, tape, head, machine.blank_symbol, step, step + 1),
                trace,
            )
        if state in reject_set:
            return (
                _build_result("rejected", False, True, state, tape, head, machine.blank_symbol, step, step + 1),
                trace,
            )

    return (
        _build_result(
            "undecided",
            None,
            False,
            state,
            tape,
            head,
            machine.blank_symbol,
            max_steps,
            max_steps + 1,
            limit_reached="max_steps",
        ),
        trace,
    )


@dataclass
class _BFSNode:
    state: str
    head: int
    tape: dict[int, str]
    depth: int
    parent_idx: int | None
    via_transition: TMTransition | None


def _reconstruct_trace(nodes: list[_BFSNode], target_idx: int, blank: str) -> list[dict[str, Any]]:
    chain: list[_BFSNode] = []
    curr: int | None = target_idx
    while curr is not None:
        node = nodes[curr]
        chain.append(node)
        curr = node.parent_idx
    chain.reverse()
    return [
        _make_step_entry(node.depth, node.state, node.tape, node.head, blank, node.via_transition)
        for node in chain
    ]


def _simulate_ntm_bfs(
    machine: TM,
    init_tape: dict[int, str],
    max_steps: int,
    max_configurations: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    accept_set = set(machine.accept_states)
    reject_set = set(machine.reject_states)
    adj: dict[tuple[str, str], list[TMTransition]] = {}
    for tr in machine.transitions:
        adj.setdefault((tr.src, tr.read), []).append(tr)

    start_node = _BFSNode(
        state=machine.start_state,
        head=0,
        tape=dict(init_tape),
        depth=0,
        parent_idx=None,
        via_transition=None,
    )
    nodes: list[_BFSNode] = [start_node]
    visited: set[tuple[str, int, tuple[tuple[int, str], ...]]] = {
        (start_node.state, start_node.head, _freeze_tape(start_node.tape))
    }

    if start_node.state in accept_set:
        return (
            _build_result("accepted", True, True, start_node.state, start_node.tape, 0, machine.blank_symbol, 0, 1),
            _reconstruct_trace(nodes, 0, machine.blank_symbol),
        )
    if start_node.state in reject_set:
        return (
            _build_result("rejected", False, True, start_node.state, start_node.tape, 0, machine.blank_symbol, 0, 1),
            _reconstruct_trace(nodes, 0, machine.blank_symbol),
        )

    queue: deque[int] = deque([0])
    hit_step_limit = False
    hit_config_limit = False
    last_idx = 0

    while queue:
        curr_idx = queue.popleft()
        curr = nodes[curr_idx]
        last_idx = curr_idx

        curr_sym = curr.tape.get(curr.head, machine.blank_symbol)
        transitions = adj.get((curr.state, curr_sym), [])
        if not transitions:
            continue

        if curr.depth >= max_steps:
            hit_step_limit = True
            continue

        for tr in transitions:
            next_tape, next_head = _apply_transition(curr.tape, curr.head, tr, machine.blank_symbol)
            next_state = tr.dst
            next_depth = curr.depth + 1
            sig = (next_state, next_head, _freeze_tape(next_tape))

            if sig in visited:
                continue

            if len(visited) >= max_configurations:
                hit_config_limit = True
                break

            visited.add(sig)
            next_idx = len(nodes)
            nodes.append(
                _BFSNode(
                    state=next_state,
                    head=next_head,
                    tape=next_tape,
                    depth=next_depth,
                    parent_idx=curr_idx,
                    via_transition=tr,
                )
            )

            if next_state in accept_set:
                trace = _reconstruct_trace(nodes, next_idx, machine.blank_symbol)
                return (
                    _build_result(
                        "accepted",
                        True,
                        True,
                        next_state,
                        next_tape,
                        next_head,
                        machine.blank_symbol,
                        next_depth,
                        len(visited),
                    ),
                    trace,
                )

            if next_state not in reject_set:
                queue.append(next_idx)

        if hit_config_limit:
            break

    last_node = nodes[last_idx]
    trace = _reconstruct_trace(nodes, last_idx, machine.blank_symbol)

    if hit_config_limit:
        return (
            _build_result(
                "undecided",
                None,
                False,
                last_node.state,
                last_node.tape,
                last_node.head,
                machine.blank_symbol,
                last_node.depth,
                len(visited),
                limit_reached="max_configurations",
            ),
            trace,
        )

    if hit_step_limit:
        return (
            _build_result(
                "undecided",
                None,
                False,
                last_node.state,
                last_node.tape,
                last_node.head,
                machine.blank_symbol,
                max_steps,
                len(visited),
                limit_reached="max_steps",
            ),
            trace,
        )

    return (
        _build_result(
            "rejected",
            False,
            True,
            last_node.state,
            last_node.tape,
            last_node.head,
            machine.blank_symbol,
            last_node.depth,
            len(visited),
        ),
        trace,
    )


def simulate_tm(
    machine: TM,
    word: list[str],
    max_steps: int = 10000,
    max_configurations: int = 1000,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    init_tape: dict[int, str] = {}
    for idx, sym in enumerate(word):
        if sym != machine.blank_symbol:
            init_tape[idx] = sym

    if machine.deterministic:
        return _simulate_dtm(machine, init_tape, max_steps=max_steps)

    return _simulate_ntm_bfs(
        machine,
        init_tape,
        max_steps=max_steps,
        max_configurations=max_configurations,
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
    )
