from collections import deque
from typing import Any

from core.errors import ContractError
from core.models import FA, FATransition
from core.regular.transforms import TraceBuilder, determinize_fa


def _lift_alphabet(machine: FA, alphabet: list[str]) -> FA:
    """Returns a copy of the machine with its alphabet expanded to the common alphabet."""
    return FA(
        type=machine.type,
        states=list(machine.states),
        alphabet=list(alphabet),
        start_state=machine.start_state,
        accept_states=list(machine.accept_states),
        transitions=list(machine.transitions),
    )


def _to_complete_dfa(machine: FA, alphabet: list[str]) -> FA:
    """Converts any FA (DFA/NFA/ENFA) into a complete DFA over the common alphabet."""
    lifted = _lift_alphabet(machine, alphabet)
    det_result, _ = determinize_fa(lifted)
    m_dict = det_result["machine"]
    return FA(
        type=m_dict["type"],
        states=m_dict["states"],
        alphabet=m_dict["alphabet"],
        start_state=m_dict["start_state"],
        accept_states=m_dict["accept_states"],
        transitions=[
            FATransition(id=t["id"], src=t["from"], symbol=t["symbol"], dst=t["to"])
            for t in m_dict["transitions"]
        ],
    )


def _rename_machine(machine: FA, prefix: str) -> tuple[list[str], str, list[str], list[tuple[str, str | None, str]]]:
    """Renames all states of a machine with a prefix to avoid collisions."""
    mapping = {s: f"{prefix}{s}" for s in machine.states}
    states = [mapping[s] for s in machine.states]
    start = mapping[machine.start_state]
    accepts = [mapping[s] for s in machine.accept_states]
    transitions = [(mapping[t.src], t.symbol, mapping[t.dst]) for t in machine.transitions]
    return states, start, accepts, transitions


def _build_fa(
    fa_type: str,
    states: list[str],
    alphabet: list[str],
    start_state: str,
    accept_states: list[str],
    raw_transitions: list[tuple[str, str | None, str]],
    trace: TraceBuilder,
) -> FA:
    for st in states:
        trace.add("add_state", {"state_id": st})

    transitions: list[FATransition] = []
    for idx, (src, sym, dst) in enumerate(raw_transitions, start=1):
        tr = FATransition(id=f"t{idx}", src=src, symbol=sym, dst=dst)
        transitions.append(tr)
        trace.add("add_transition", {"transition": tr.to_dict()})

    return FA(
        type=fa_type,
        states=states,
        alphabet=list(alphabet),
        start_state=start_state,
        accept_states=accept_states,
        transitions=transitions,
    )


def _product_dfa(m1: FA, m2: FA, alphabet: list[str], mode: str, trace: TraceBuilder) -> FA:
    """Product construction over two complete DFAs for intersection, difference, and symmetric_difference."""
    d1 = _to_complete_dfa(m1, alphabet)
    d2 = _to_complete_dfa(m2, alphabet)

    delta1 = {(t.src, t.symbol): t.dst for t in d1.transitions if t.symbol is not None}
    delta2 = {(t.src, t.symbol): t.dst for t in d2.transitions if t.symbol is not None}
    acc1 = set(d1.accept_states)
    acc2 = set(d2.accept_states)

    start_pair = (d1.start_state, d2.start_state)
    pair_to_id: dict[tuple[str, str], str] = {start_pair: "P0"}
    states: list[str] = ["P0"]
    trace.add("add_state", {"state_id": "P0", "pair": list(start_pair)})

    queue: deque[tuple[str, str]] = deque([start_pair])
    transitions: list[FATransition] = []
    t_counter = 1

    while queue:
        s1, s2 = queue.popleft()
        src_id = pair_to_id[(s1, s2)]
        for sym in alphabet:
            nxt_pair = (delta1[(s1, sym)], delta2[(s2, sym)])
            if nxt_pair not in pair_to_id:
                new_id = f"P{len(pair_to_id)}"
                pair_to_id[nxt_pair] = new_id
                states.append(new_id)
                queue.append(nxt_pair)
                trace.add("add_state", {"state_id": new_id, "pair": list(nxt_pair)})

            tr = FATransition(id=f"t{t_counter}", src=src_id, symbol=sym, dst=pair_to_id[nxt_pair])
            t_counter += 1
            transitions.append(tr)
            trace.add("add_transition", {"transition": tr.to_dict()})

    accept_states: list[str] = []
    for (s1, s2), pid in pair_to_id.items():
        in1, in2 = s1 in acc1, s2 in acc2
        if mode == "intersection" and (in1 and in2):
            accept_states.append(pid)
        elif mode == "difference" and (in1 and not in2):
            accept_states.append(pid)
        elif mode == "symmetric_difference" and (in1 != in2):
            accept_states.append(pid)

    return FA(
        type="DFA",
        states=states,
        alphabet=list(alphabet),
        start_state="P0",
        accept_states=accept_states,
        transitions=transitions,
    )


def language_operation(
    kind: str,
    machines: list[FA],
    alphabet: list[str],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    trace = TraceBuilder({
        "kind": kind,
        "machines": [m.to_dict() for m in machines],
        "alphabet": list(alphabet),
    })

    if kind == "complement":
        dfa = _to_complete_dfa(machines[0], alphabet)
        old_accepts = set(dfa.accept_states)
        new_accepts = [st for st in dfa.states if st not in old_accepts]
        out_fa = FA(
            type="DFA",
            states=dfa.states,
            alphabet=list(alphabet),
            start_state=dfa.start_state,
            accept_states=new_accepts,
            transitions=dfa.transitions,
        )
        trace.add("compute", {"name": "flipped_accept_states", "value": new_accepts})

    elif kind == "star":
        sub_states, sub_start, sub_accepts, sub_trs = _rename_machine(machines[0], "A_")
        new_start = "S0"
        new_accept = "F0"
        states = [new_start] + sub_states + [new_accept]
        raw_trs: list[tuple[str, str | None, str]] = list(sub_trs)
        raw_trs.append((new_start, None, sub_start))
        raw_trs.append((new_start, None, new_accept))
        for acc in sub_accepts:
            raw_trs.append((acc, None, sub_start))
            raw_trs.append((acc, None, new_accept))
        out_fa = _build_fa("ENFA", states, alphabet, new_start, [new_accept], raw_trs, trace)

    elif kind == "reversal":
        sub_states, sub_start, sub_accepts, sub_trs = _rename_machine(machines[0], "A_")
        new_start = "S0"
        states = [new_start] + sub_states
        raw_trs = [(dst, sym, src) for (src, sym, dst) in sub_trs]
        for acc in sub_accepts:
            raw_trs.append((new_start, None, acc))
        out_fa = _build_fa("ENFA", states, alphabet, new_start, [sub_start], raw_trs, trace)

    elif kind == "union":
        s1, st1, acc1, trs1 = _rename_machine(machines[0], "A_")
        s2, st2, acc2, trs2 = _rename_machine(machines[1], "B_")
        new_start = "S0"
        states = [new_start] + s1 + s2
        raw_trs = list(trs1) + list(trs2) + [(new_start, None, st1), (new_start, None, st2)]
        out_fa = _build_fa("ENFA", states, alphabet, new_start, acc1 + acc2, raw_trs, trace)

    elif kind == "concat":
        s1, st1, acc1, trs1 = _rename_machine(machines[0], "A_")
        s2, st2, acc2, trs2 = _rename_machine(machines[1], "B_")
        states = s1 + s2
        raw_trs = list(trs1) + list(trs2) + [(acc, None, st2) for acc in acc1]
        out_fa = _build_fa("ENFA", states, alphabet, st1, acc2, raw_trs, trace)

    elif kind in ("intersection", "difference", "symmetric_difference"):
        out_fa = _product_dfa(machines[0], machines[1], alphabet, kind, trace)

    else:
        raise ContractError("INTERNAL_ERROR", f"Unsupported language operation '{kind}'.")

    result = {"machine": out_fa.to_dict()}
    return result, trace.finish(result)


def handle_fa_language_operation(
    validated_inp: dict[str, Any],
    _validated_opts: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    return language_operation(
        kind=validated_inp["kind"],
        machines=validated_inp["machines"],
        alphabet=validated_inp["alphabet"],
    )
