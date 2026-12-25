from collections import deque
from typing import Any

from core.models import FA, FATransition
from core.regular.simulator import epsilon_closure

REGEX_EMPTY = "∅"
REGEX_EPS = "ε"
SPECIAL_REGEX_CHARS = set("|*+?()'\\")


class TraceBuilder:
    def __init__(self, initial_input: dict[str, Any]) -> None:
        self._events: list[dict[str, Any]] = []
        self.add("initialize", {"input": initial_input})

    def add(self, action: str, data: dict[str, Any]) -> None:
        self._events.append({
            "step": len(self._events),
            "action": action,
            "data": data,
        })

    def finish(self, result: dict[str, Any]) -> list[dict[str, Any]]:
        self.add("finish", {"result": result})
        return self._events


def _build_adj(machine: FA) -> tuple[dict[tuple[str, str], list[str]], dict[str, list[FATransition]]]:
    sym_adj: dict[tuple[str, str], list[str]] = {}
    eps_adj: dict[str, list[FATransition]] = {}
    for t in machine.transitions:
        if t.symbol is None:
            eps_adj.setdefault(t.src, []).append(t)
        else:
            sym_adj.setdefault((t.src, t.symbol), []).append(t.dst)
    return sym_adj, eps_adj


# ---------------------------------------------------------------------------
# 1. fa.remove_epsilon (ENFA -> NFA)
# ---------------------------------------------------------------------------

def remove_epsilon(machine: FA) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    trace = TraceBuilder({"machine": machine.to_dict()})
    state_order = {s: idx for idx, s in enumerate(machine.states)}
    sym_adj, eps_adj = _build_adj(machine)
    accept_set = set(machine.accept_states)

    closures: dict[str, list[str]] = {}
    for st in machine.states:
        cl, _ = epsilon_closure({st}, eps_adj, state_order)
        closures[st] = cl
        trace.add("epsilon_closure", {"source_states": [st], "closure": cl})

    new_accepts = [st for st in machine.states if any(c in accept_set for c in closures[st])]

    new_transitions: list[FATransition] = []
    t_counter = 1
    for st in machine.states:
        for sym in machine.alphabet:
            targets: set[str] = set()
            for c in closures[st]:
                for dst in sym_adj.get((c, sym), []):
                    targets.add(dst)
            for dst in sorted(targets, key=lambda s: state_order[s]):
                tr = FATransition(id=f"t{t_counter}", src=st, symbol=sym, dst=dst)
                t_counter += 1
                new_transitions.append(tr)
                trace.add("add_transition", {"transition": tr.to_dict()})

    nfa = FA(
        type="NFA",
        states=list(machine.states),
        alphabet=list(machine.alphabet),
        start_state=machine.start_state,
        accept_states=new_accepts,
        transitions=new_transitions,
    )
    result = {"machine": nfa.to_dict()}
    return result, trace.finish(result)


# ---------------------------------------------------------------------------
# 2. fa.determinize (NFA / ENFA -> Complete DFA)
# ---------------------------------------------------------------------------

def determinize_fa(machine: FA) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    trace = TraceBuilder({"machine": machine.to_dict()})
    state_order = {s: idx for idx, s in enumerate(machine.states)}
    sym_adj, eps_adj = _build_adj(machine)
    accept_set = set(machine.accept_states)
    is_enfa = machine.type == "ENFA"

    if is_enfa:
        start_list, _ = epsilon_closure({machine.start_state}, eps_adj, state_order)
        trace.add("epsilon_closure", {"source_states": [machine.start_state], "closure": start_list})
    else:
        start_list = [machine.start_state]

    start_subset = tuple(start_list)
    subset_to_id: dict[tuple[str, ...], str] = {start_subset: "D0"}
    state_mapping: dict[str, list[str]] = {"D0": list(start_subset)}
    dfa_states: list[str] = ["D0"]
    trace.add("add_state", {"state_id": "D0", "subset": list(start_subset)})

    queue: deque[tuple[str, ...]] = deque([start_subset])
    dfa_transitions: list[FATransition] = []
    t_counter = 1

    while queue:
        curr_subset = queue.popleft()
        curr_id = subset_to_id[curr_subset]

        for sym in machine.alphabet:
            moved: set[str] = set()
            for st in curr_subset:
                for dst in sym_adj.get((st, sym), []):
                    moved.add(dst)

            if is_enfa and moved:
                target_list, _ = epsilon_closure(moved, eps_adj, state_order)
                trace.add(
                    "epsilon_closure",
                    {
                        "source_states": sorted(moved, key=lambda s: state_order[s]),
                        "closure": target_list,
                    },
                )
            else:
                target_list = sorted(moved, key=lambda s: state_order[s])

            target_subset = tuple(target_list)
            if target_subset not in subset_to_id:
                new_id = f"D{len(subset_to_id)}"
                subset_to_id[target_subset] = new_id
                state_mapping[new_id] = list(target_subset)
                dfa_states.append(new_id)
                queue.append(target_subset)
                trace.add("add_state", {"state_id": new_id, "subset": list(target_subset)})

            dst_id = subset_to_id[target_subset]
            tr = FATransition(id=f"t{t_counter}", src=curr_id, symbol=sym, dst=dst_id)
            t_counter += 1
            dfa_transitions.append(tr)
            trace.add("add_transition", {"transition": tr.to_dict()})

    dfa_accepts = [
        sid for sid in dfa_states if any(orig in accept_set for orig in state_mapping[sid])
    ]

    dfa = FA(
        type="DFA",
        states=dfa_states,
        alphabet=list(machine.alphabet),
        start_state="D0",
        accept_states=dfa_accepts,
        transitions=dfa_transitions,
    )
    result = {
        "machine": dfa.to_dict(),
        "state_mapping": state_mapping,
    }
    return result, trace.finish(result)


# ---------------------------------------------------------------------------
# 3. fa.minimize (DFA -> Complete, Reachable, Minimal DFA)
# ---------------------------------------------------------------------------

def _fresh_state_name(existing: set[str], base: str = "__DEAD__") -> str:
    name = base
    idx = 0
    while name in existing:
        name = f"{base}{idx}"
        idx += 1
    return name


def minimize_dfa(machine: FA) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    trace = TraceBuilder({"machine": machine.to_dict()})
    delta: dict[tuple[str, str], str] = {}
    for t in machine.transitions:
        if t.symbol is not None:
            delta[(t.src, t.symbol)] = t.dst

    # Step 1: Reachability BFS
    reachable_set: set[str] = {machine.start_state}
    queue: deque[str] = deque([machine.start_state])
    while queue:
        curr = queue.popleft()
        for sym in machine.alphabet:
            nxt = delta.get((curr, sym))
            if nxt is not None and nxt not in reachable_set:
                reachable_set.add(nxt)
                queue.append(nxt)

    reachable = [st for st in machine.states if st in reachable_set]
    for st in machine.states:
        if st not in reachable_set:
            trace.add("remove_state", {"state_id": st})

    # Step 2: Explicitly complete the DFA if any transition is missing
    synthetic_dead: str | None = None
    needs_dead = any((st, sym) not in delta for st in reachable for sym in machine.alphabet)
    if needs_dead:
        synthetic_dead = _fresh_state_name(set(machine.states))
        reachable.append(synthetic_dead)
        trace.add("add_state", {"state_id": synthetic_dead})
        for st in reachable:
            for sym in machine.alphabet:
                if (st, sym) not in delta:
                    delta[(st, sym)] = synthetic_dead

    # Step 3: Initial partition (accepting vs non-accepting)
    accept_set = set(machine.accept_states)
    accept_block = [st for st in reachable if st in accept_set]
    non_accept_block = [st for st in reachable if st not in accept_set]
    partition: list[list[str]] = [b for b in (accept_block, non_accept_block) if b]

    trace.add("compute", {"name": "initial_partition", "value": [list(b) for b in partition]})

    # Step 4: Partition refinement until fixed point
    while True:
        state_to_block: dict[str, int] = {}
        for idx, block in enumerate(partition):
            for st in block:
                state_to_block[st] = idx

        new_partition: list[list[str]] = []
        for block in partition:
            groups: dict[tuple[int, ...], list[str]] = {}
            for st in block:
                sig = tuple(state_to_block[delta[(st, sym)]] for sym in machine.alphabet)
                groups.setdefault(sig, []).append(st)
            new_partition.extend(groups.values())

        if len(new_partition) == len(partition):
            break

        trace.add(
            "refine_partition",
            {
                "before": [list(b) for b in partition],
                "after": [list(b) for b in new_partition],
            },
        )
        partition = new_partition

    # Put the start state's equivalence class first (M0)
    start_idx = next(i for i, b in enumerate(partition) if machine.start_state in b)
    ordered_blocks = [partition[start_idx]] + [b for i, b in enumerate(partition) if i != start_idx]

    block_ids: list[str] = []
    state_to_min_id: dict[str, str] = {}
    state_mapping: dict[str, list[str]] = {}
    min_accepts: list[str] = []

    for idx, block in enumerate(ordered_blocks):
        mid = f"M{idx}"
        block_ids.append(mid)
        for st in block:
            state_to_min_id[st] = mid
        orig_members = [st for st in block if st != synthetic_dead]
        state_mapping[mid] = orig_members
        if any(st in accept_set for st in block):
            min_accepts.append(mid)
        trace.add("add_state", {"state_id": mid, "merged_states": orig_members})

    min_transitions: list[FATransition] = []
    t_counter = 1
    for mid, block in zip(block_ids, ordered_blocks):
        rep = block[0]
        for sym in machine.alphabet:
            dst_min = state_to_min_id[delta[(rep, sym)]]
            tr = FATransition(id=f"t{t_counter}", src=mid, symbol=sym, dst=dst_min)
            t_counter += 1
            min_transitions.append(tr)
            trace.add("add_transition", {"transition": tr.to_dict()})

    min_dfa = FA(
        type="DFA",
        states=block_ids,
        alphabet=list(machine.alphabet),
        start_state=block_ids[0],
        accept_states=min_accepts,
        transitions=min_transitions,
    )
    result = {
        "machine": min_dfa.to_dict(),
        "state_mapping": state_mapping,
    }
    return result, trace.finish(result)


# ---------------------------------------------------------------------------
# 4. fa.to_regex (DFA -> Equivalent Regex via State Elimination)
# ---------------------------------------------------------------------------

def _format_regex_token(sym: str) -> str:
    if len(sym) == 1 and sym not in SPECIAL_REGEX_CHARS and not sym.isspace():
        return sym
    if len(sym) == 1 and sym in SPECIAL_REGEX_CHARS:
        return f"\\{sym}"
    escaped = sym.replace("\\", "\\\\").replace("'", "\\'")
    return f"'{escaped}'"


def _has_top_level_union(expr: str) -> bool:
    depth = 0
    in_quote = False
    i = 0
    while i < len(expr):
        ch = expr[i]
        if ch == "\\":
            i += 2
            continue
        if in_quote:
            if ch == "'":
                in_quote = False
        else:
            if ch == "'":
                in_quote = True
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            elif ch == "|" and depth == 0:
                return True
        i += 1
    return False


def _is_atomic(expr: str) -> bool:
    if expr in (REGEX_EMPTY, REGEX_EPS):
        return True
    if len(expr) == 1 and expr not in SPECIAL_REGEX_CHARS:
        return True
    if len(expr) == 2 and expr[0] == "\\":
        return True
    # Single quoted token
    if len(expr) >= 3 and expr[0] == "'" and expr[-1] == "'":
        i = 1
        while i < len(expr) - 1:
            if expr[i] == "\\":
                i += 2
                continue
            if expr[i] == "'":
                return False
            i += 1
        return i == len(expr) - 1
    # Balanced outer parentheses covering the entire expression
    if len(expr) >= 2 and expr[0] == "(" and expr[-1] == ")":
        depth = 0
        in_quote = False
        i = 0
        while i < len(expr):
            ch = expr[i]
            if ch == "\\":
                i += 2
                continue
            if in_quote:
                if ch == "'":
                    in_quote = False
            else:
                if ch == "'":
                    in_quote = True
                elif ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0 and i < len(expr) - 1:
                        return False
            i += 1
        return depth == 0
    return False


def _r_union(a: str, b: str) -> str:
    if a == REGEX_EMPTY:
        return b
    if b == REGEX_EMPTY or a == b:
        return a
    return f"{a}|{b}"


def _r_concat(a: str, b: str) -> str:
    if a == REGEX_EMPTY or b == REGEX_EMPTY:
        return REGEX_EMPTY
    if a == REGEX_EPS:
        return b
    if b == REGEX_EPS:
        return a
    left = f"({a})" if _has_top_level_union(a) else a
    right = f"({b})" if _has_top_level_union(b) else b
    return f"{left}{right}"


def _r_star(a: str) -> str:
    if a in (REGEX_EMPTY, REGEX_EPS):
        return REGEX_EPS
    return f"{a}*" if _is_atomic(a) else f"({a})*"


def dfa_to_regex(machine: FA) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    trace = TraceBuilder({"machine": machine.to_dict()})
    existing = set(machine.states)
    g_start = _fresh_state_name(existing, "__GNFA_START__")
    existing.add(g_start)
    g_accept = _fresh_state_name(existing, "__GNFA_ACCEPT__")

    active_states = [g_start] + list(machine.states) + [g_accept]
    edges: dict[tuple[str, str], str] = {}

    def get_edge(u: str, v: str) -> str:
        return edges.get((u, v), REGEX_EMPTY)

    def set_edge(u: str, v: str, expr: str) -> None:
        if expr == REGEX_EMPTY:
            edges.pop((u, v), None)
        else:
            edges[(u, v)] = expr

    trace.add("add_state", {"state_id": g_start})
    trace.add("add_state", {"state_id": g_accept})

    set_edge(g_start, machine.start_state, REGEX_EPS)
    for acc in machine.accept_states:
        set_edge(acc, g_accept, REGEX_EPS)

    for t in machine.transitions:
        if t.symbol is not None:
            tok = _format_regex_token(t.symbol)
            set_edge(t.src, t.dst, _r_union(get_edge(t.src, t.dst), tok))

    # Eliminate original states one by one
    remaining = set(active_states)
    for k in machine.states:
        loop_star = _r_star(get_edge(k, k))
        incoming = [u for u in active_states if u in remaining and u != k and get_edge(u, k) != REGEX_EMPTY]
        outgoing = [v for v in active_states if v in remaining and v != k and get_edge(k, v) != REGEX_EMPTY]

        for u in incoming:
            for v in outgoing:
                before = get_edge(u, v)
                via_k = _r_concat(_r_concat(get_edge(u, k), loop_star), get_edge(k, v))
                after = _r_union(before, via_k)
                if after != before:
                    set_edge(u, v, after)
                    trace.add(
                        "update_regex",
                        {"from": u, "to": v, "before": before, "after": after},
                    )

        remaining.remove(k)
        for u in list(remaining) + [k]:
            edges.pop((u, k), None)
            edges.pop((k, u), None)
        trace.add("remove_state", {"state_id": k})

    final_regex = get_edge(g_start, g_accept)
    result = {
        "regex": final_regex,
        "alphabet": list(machine.alphabet),
    }
    return result, trace.finish(result)


# ---------------------------------------------------------------------------
# Dispatcher Handlers
# ---------------------------------------------------------------------------

def handle_fa_remove_epsilon(
    validated_inp: dict[str, Any],
    _validated_opts: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    return remove_epsilon(validated_inp["machine"])


def handle_fa_determinize(
    validated_inp: dict[str, Any],
    _validated_opts: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    return determinize_fa(validated_inp["machine"])


def handle_fa_minimize(
    validated_inp: dict[str, Any],
    _validated_opts: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    return minimize_dfa(validated_inp["machine"])


def handle_fa_to_regex(
    validated_inp: dict[str, Any],
    _validated_opts: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    return dfa_to_regex(validated_inp["machine"])
