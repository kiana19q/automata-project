from collections import deque
from typing import Any

from core.models import FA, FATransition


def format_remaining(tokens: list[str], index: int, is_str: bool) -> str | list[str]:
    remaining = tokens[index:]
    return "".join(remaining) if is_str else remaining


def epsilon_closure(
    states: list[str] | set[str],
    eps_adj: dict[str, list[FATransition]],
    state_order: dict[str, int],
) -> tuple[list[str], list[str]]:
    """Computes epsilon-closure and returns (ordered_states, traversed_epsilon_transition_ids)."""
    visited: set[str] = set(states)
    queue: deque[str] = deque(sorted(visited, key=lambda s: state_order[s]))
    traversed_ids: list[str] = []
    seen_tids: set[str] = set()

    while queue:
        curr = queue.popleft()
        for t in eps_adj.get(curr, []):
            if t.dst not in visited:
                visited.add(t.dst)
                queue.append(t.dst)
                if t.id not in seen_tids:
                    seen_tids.add(t.id)
                    traversed_ids.append(t.id)

    ordered_states = sorted(visited, key=lambda s: state_order[s])
    return ordered_states, traversed_ids


def find_accepting_path(machine: FA, word: list[str]) -> list[str] | None:
    """Finds a valid accepting path (list of transition IDs) using BFS, safe against epsilon cycles."""
    accept_set = set(machine.accept_states)
    adj: dict[tuple[str, str | None], list[FATransition]] = {}
    for t in machine.transitions:
        adj.setdefault((t.src, t.symbol), []).append(t)

    start_node = (machine.start_state, 0)
    queue: deque[tuple[str, int, list[str]]] = deque([(machine.start_state, 0, [])])
    visited: set[tuple[str, int]] = {start_node}

    while queue:
        state, idx, path = queue.popleft()
        if idx == len(word) and state in accept_set:
            return path

        if machine.type == "ENFA":
            for t in adj.get((state, None), []):
                nxt = (t.dst, idx)
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append((t.dst, idx, path + [t.id]))

        if idx < len(word):
            sym = word[idx]
            for t in adj.get((state, sym), []):
                nxt = (t.dst, idx + 1)
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append((t.dst, idx + 1, path + [t.id]))

    return None


def simulate_fa(
    machine: FA,
    word: list[str],
    word_is_str: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    state_order = {s: idx for idx, s in enumerate(machine.states)}
    sym_adj: dict[tuple[str, str], list[FATransition]] = {}
    eps_adj: dict[str, list[FATransition]] = {}

    for t in machine.transitions:
        if t.symbol is None:
            eps_adj.setdefault(t.src, []).append(t)
        else:
            sym_adj.setdefault((t.src, t.symbol), []).append(t)

    trace: list[dict[str, Any]] = []

    # Step 0: initial configuration
    if machine.type == "ENFA":
        active_states, init_eps_ids = epsilon_closure({machine.start_state}, eps_adj, state_order)
        trace.append({
            "step": 0,
            "active_states": active_states,
            "remaining_input": format_remaining(word, 0, word_is_str),
            "epsilon_transition_ids": init_eps_ids,
        })
    else:
        active_states = [machine.start_state]
        trace.append({
            "step": 0,
            "active_states": active_states,
            "remaining_input": format_remaining(word, 0, word_is_str),
        })

    # Consume each symbol one by one
    for idx, sym in enumerate(word):
        step_num = idx + 1
        rem = format_remaining(word, idx + 1, word_is_str)

        if machine.type == "DFA":
            taken_id: str | None = None
            next_states: list[str] = []
            if active_states:
                matches = sym_adj.get((active_states[0], sym), [])
                if matches:
                    taken_id = matches[0].id
                    next_states = [matches[0].dst]

            active_states = next_states
            trace.append({
                "step": step_num,
                "transition_id": taken_id,
                "read": sym,
                "active_states": active_states,
                "remaining_input": rem,
            })
        else:
            moved_states: set[str] = set()
            used_tids: list[str] = []
            seen_tids: set[str] = set()

            for st in active_states:
                for t in sym_adj.get((st, sym), []):
                    moved_states.add(t.dst)
                    if t.id not in seen_tids:
                        seen_tids.add(t.id)
                        used_tids.append(t.id)

            if machine.type == "ENFA":
                active_states, eps_ids = epsilon_closure(moved_states, eps_adj, state_order)
                trace.append({
                    "step": step_num,
                    "transition_ids": used_tids,
                    "epsilon_transition_ids": eps_ids,
                    "read": sym,
                    "active_states": active_states,
                    "remaining_input": rem,
                })
            else:
                active_states = sorted(moved_states, key=lambda s: state_order[s])
                trace.append({
                    "step": step_num,
                    "transition_ids": used_tids,
                    "read": sym,
                    "active_states": active_states,
                    "remaining_input": rem,
                })

    accept_set = set(machine.accept_states)
    accepted = any(st in accept_set for st in active_states)
    accepting_path = find_accepting_path(machine, word) if accepted else None

    result = {
        "accepted": accepted,
        "final_states": active_states,
        "accepting_path": accepting_path,
    }
    return result, trace


def handle_fa_simulate(
    validated_inp: dict[str, Any],
    _validated_opts: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    return simulate_fa(
        machine=validated_inp["machine"],
        word=validated_inp["word"],
        word_is_str=validated_inp["word_is_str"],
    )
