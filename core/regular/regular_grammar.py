from typing import Any

from core.errors import ContractError
from core.models import CFG, CFGProduction, FA, FATransition
from core.regular.transforms import TraceBuilder


def _fresh_name(existing: set[str], base: str) -> str:
    name = base
    idx = 0
    while name in existing:
        name = f"{base}{idx}"
        idx += 1
    existing.add(name)
    return name


def _validate_regular_production(
    prod: CFGProduction,
    var_set: set[str],
    term_set: set[str],
    orientation: str,
) -> tuple[list[str], str | None]:
    """
    Validates a single production against right-linear or left-linear form.
    Returns (terminal_sequence, target_variable_or_None).
    """
    rhs = prod.rhs
    if not rhs:
        return [], None

    if all(sym in term_set for sym in rhs):
        return list(rhs), None

    if orientation == "right":
        if rhs[-1] in var_set and all(sym in term_set for sym in rhs[:-1]):
            return list(rhs[:-1]), rhs[-1]
        raise ContractError(
            "INVALID_GRAMMAR",
            f"Production '{prod.id}' ({prod.lhs} -> {' '.join(rhs)}) is not right-linear.",
        )

    # orientation == "left"
    if rhs[0] in var_set and all(sym in term_set for sym in rhs[1:]):
        return list(rhs[1:]), rhs[0]
    raise ContractError(
        "INVALID_GRAMMAR",
        f"Production '{prod.id}' ({prod.lhs} -> {' '.join(rhs)}) is not left-linear.",
    )


# ---------------------------------------------------------------------------
# 1. regular_grammar.to_fa (Right/Left-Linear Grammar -> ENFA)
# ---------------------------------------------------------------------------

def regular_grammar_to_fa(
    grammar: CFG,
    orientation: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    trace = TraceBuilder({
        "grammar": grammar.to_dict(),
        "orientation": orientation,
    })

    var_set = set(grammar.variables)
    term_set = set(grammar.terminals)

    # Validate all productions before constructing the automaton
    parsed_prods: list[tuple[CFGProduction, list[str], str | None]] = []
    for prod in grammar.productions:
        terms, ref_var = _validate_regular_production(prod, var_set, term_set, orientation)
        parsed_prods.append((prod, terms, ref_var))

    states: list[str] = list(grammar.variables)
    used_names: set[str] = set(states)
    transitions: list[FATransition] = []

    for st in states:
        trace.add("add_state", {"state_id": st})

    def add_state(base: str) -> str:
        sid = _fresh_name(used_names, base)
        states.append(sid)
        trace.add("add_state", {"state_id": sid})
        return sid

    def add_tr(src: str, symbol: str | None, dst: str) -> None:
        tr = FATransition(id=f"t{len(transitions) + 1}", src=src, symbol=symbol, dst=dst)
        transitions.append(tr)
        trace.add("add_transition", {"transition": tr.to_dict()})

    def add_chain(src: str, symbols: list[str], dst: str) -> None:
        """Connects src to dst along a sequence of terminal symbols (or epsilon if empty)."""
        if not symbols:
            add_tr(src, None, dst)
            return
        curr = src
        for sym in symbols[:-1]:
            mid = add_state("q_mid")
            add_tr(curr, sym, mid)
            curr = mid
        add_tr(curr, symbols[-1], dst)

    if orientation == "right":
        start_state = grammar.start_symbol
        accept_state = add_state("q_accept")
        accept_states = [accept_state]

        for prod, terms, ref_var in parsed_prods:
            dst = ref_var if ref_var is not None else accept_state
            add_chain(prod.lhs, terms, dst)
    else:
        # Direct left-linear construction:
        # Derivation S => ... => B w => ... => w0 w reads left-to-right from q_start to S
        start_state = add_state("q_start")
        accept_states = [grammar.start_symbol]

        for prod, terms, ref_var in parsed_prods:
            src = ref_var if ref_var is not None else start_state
            add_chain(src, terms, prod.lhs)

    enfa = FA(
        type="ENFA",
        states=states,
        alphabet=list(grammar.terminals),
        start_state=start_state,
        accept_states=accept_states,
        transitions=transitions,
    )
    result = {"machine": enfa.to_dict()}
    return result, trace.finish(result)


# ---------------------------------------------------------------------------
# 2. fa.to_regular_grammar (FA -> Right-Linear Regular Grammar)
# ---------------------------------------------------------------------------

def fa_to_regular_grammar(machine: FA) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    trace = TraceBuilder({"machine": machine.to_dict()})
    term_set = set(machine.alphabet)

    # Ensure variables are disjoint from terminals
    used_vars: set[str] = set(term_set)
    state_to_var: dict[str, str] = {}
    variables: list[str] = []

    for st in machine.states:
        if st not in used_vars:
            vname = st
            used_vars.add(vname)
        else:
            vname = _fresh_name(used_vars, f"V_{st}")
        state_to_var[st] = vname
        variables.append(vname)

    trace.add("compute", {"name": "state_to_variable_mapping", "value": dict(state_to_var)})

    productions: list[CFGProduction] = []
    seen_rules: set[tuple[str, tuple[str, ...]]] = set()

    def add_prod(lhs: str, rhs: list[str]) -> None:
        key = (lhs, tuple(rhs))
        if key in seen_rules:
            return
        seen_rules.add(key)
        prod = CFGProduction(id=f"p{len(productions) + 1}", lhs=lhs, rhs=rhs)
        productions.append(prod)
        trace.add("add_production", {"production": prod.to_dict()})

    for t in machine.transitions:
        lhs = state_to_var[t.src]
        dst_var = state_to_var[t.dst]
        if t.symbol is None:
            add_prod(lhs, [dst_var])
        else:
            add_prod(lhs, [t.symbol, dst_var])

    for acc in machine.accept_states:
        add_prod(state_to_var[acc], [])

    cfg = CFG(
        type="CFG",
        variables=variables,
        terminals=list(machine.alphabet),
        start_symbol=state_to_var[machine.start_state],
        productions=productions,
    )
    result = {"grammar": cfg.to_dict()}
    return result, trace.finish(result)


# ---------------------------------------------------------------------------
# Dispatcher Handlers
# ---------------------------------------------------------------------------

def handle_regular_grammar_to_fa(
    validated_inp: dict[str, Any],
    _validated_opts: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    return regular_grammar_to_fa(
        grammar=validated_inp["grammar"],
        orientation=validated_inp["orientation"],
    )


def handle_fa_to_regular_grammar(
    validated_inp: dict[str, Any],
    _validated_opts: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    return fa_to_regular_grammar(validated_inp["machine"])
