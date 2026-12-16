
from __future__ import annotations

from collections import deque

from core.models import CFG, CFGProduction


def _fresh_variable(existing: set[str], base: str = "X") -> str:
    """Return a variable name that does not already exist."""
    candidate = base
    index = 0

    while candidate in existing:
        index += 1
        candidate = f"{base}{index}"

    return candidate


def _fresh_production_id(existing: set[str], base: str) -> str:
    """Return a unique production ID."""
    candidate = base
    index = 1

    while candidate in existing:
        candidate = f"{base}_{index}"
        index += 1

    existing.add(candidate)
    return candidate


def generating_variables(grammar: CFG) -> set[str]:
    """Find variables that can derive strings of terminals."""
    generating: set[str] = set()

    changed = True
    while changed:
        changed = False

        for production in grammar.productions:
            if all(
                symbol in grammar.terminals or symbol in generating
                for symbol in production.rhs
            ):
                if production.lhs not in generating:
                    generating.add(production.lhs)
                    changed = True

    return generating


def reachable_variables(grammar: CFG) -> set[str]:
    """Find variables reachable from the start symbol."""
    reachable = {grammar.start_symbol}
    queue = deque([grammar.start_symbol])

    productions_by_lhs: dict[str, list[CFGProduction]] = {}

    for production in grammar.productions:
        productions_by_lhs.setdefault(production.lhs, []).append(production)

    while queue:
        current = queue.popleft()

        for production in productions_by_lhs.get(current, []):
            for symbol in production.rhs:
                if (
                    symbol in grammar.variables
                    and symbol not in reachable
                ):
                    reachable.add(symbol)
                    queue.append(symbol)

    return reachable


def nullable_variables(grammar: CFG) -> set[str]:
    """Find variables that can derive epsilon."""
    nullable: set[str] = set()

    changed = True
    while changed:
        changed = False

        for production in grammar.productions:
            if all(symbol in nullable for symbol in production.rhs):
                if production.lhs not in nullable:
                    nullable.add(production.lhs)
                    changed = True

    return nullable


def remove_non_generating(grammar: CFG) -> CFG:
    """Remove non-generating variables and productions."""
    generating = generating_variables(grammar)

    if grammar.start_symbol not in generating:
        return CFG(
            type="CFG",
            variables=[grammar.start_symbol],
            terminals=[],
            start_symbol=grammar.start_symbol,
            productions=[],
        )

    productions = [
        production
        for production in grammar.productions
        if production.lhs in generating
        and all(
            symbol in grammar.terminals or symbol in generating
            for symbol in production.rhs
        )
    ]

    used_terminals = {
        symbol
        for production in productions
        for symbol in production.rhs
        if symbol in grammar.terminals
    }

    return CFG(
        type="CFG",
        variables=[v for v in grammar.variables if v in generating],
        terminals=[t for t in grammar.terminals if t in used_terminals],
        start_symbol=grammar.start_symbol,
        productions=productions,
    )


def remove_unreachable(grammar: CFG) -> CFG:
    """Remove variables and productions unreachable from start."""
    reachable = reachable_variables(grammar)

    productions = [
        production
        for production in grammar.productions
        if production.lhs in reachable
    ]

    used_terminals = {
        symbol
        for production in productions
        for symbol in production.rhs
        if symbol in grammar.terminals
    }

    return CFG(
        type="CFG",
        variables=[v for v in grammar.variables if v in reachable],
        terminals=[t for t in grammar.terminals if t in used_terminals],
        start_symbol=grammar.start_symbol,
        productions=productions,
    )


def simplify_basic(grammar: CFG) -> CFG:
    """Remove non-generating and unreachable grammar components."""
    grammar = remove_non_generating(grammar)

    if grammar.productions:
        grammar = remove_unreachable(grammar)

    return grammar


def remove_epsilon_productions(grammar: CFG) -> CFG:
    """Remove epsilon productions while preserving the language."""
    nullable = nullable_variables(grammar)

    variables = list(grammar.variables)
    start_symbol = grammar.start_symbol
    new_productions = []

    used_ids = {p.id for p in grammar.productions}

    preserve_epsilon = start_symbol in nullable

    if preserve_epsilon:
        new_start = _fresh_variable(set(variables), "S0")
        variables.append(new_start)

        new_productions.append(
            CFGProduction(
                id=_fresh_production_id(used_ids, "p_new_start"),
                lhs=new_start,
                rhs=[start_symbol],
            )
        )

        start_symbol = new_start

    seen = set()

    for production in grammar.productions:
        if not production.rhs:
            continue

        positions = [
            i
            for i, symbol in enumerate(production.rhs)
            if symbol in nullable
        ]

        for mask in range(1 << len(positions)):
            removed = {
                positions[i]
                for i in range(len(positions))
                if mask & (1 << i)
            }

            rhs = [
                symbol
                for i, symbol in enumerate(production.rhs)
                if i not in removed
            ]

            if not rhs:
                continue

            key = (production.lhs, tuple(rhs))

            if key in seen:
                continue

            seen.add(key)

            production_id = (
                production.id
                if not removed
                else _fresh_production_id(
                    used_ids,
                    f"{production.id}_e{mask}",
                )
            )

            new_productions.append(
                CFGProduction(
                    id=production_id,
                    lhs=production.lhs,
                    rhs=rhs,
                )
            )

    if preserve_epsilon:
        new_productions.append(
            CFGProduction(
                id=_fresh_production_id(used_ids, "p_new_epsilon"),
                lhs=start_symbol,
                rhs=[],
            )
        )

    return CFG(
        type="CFG",
        variables=variables,
        terminals=list(grammar.terminals),
        start_symbol=start_symbol,
        productions=new_productions,
    )


def remove_unit_productions(grammar: CFG) -> CFG:
    """Remove unit productions such as A -> B."""
    variables = set(grammar.variables)

    unit_graph: dict[str, set[str]] = {
        variable: set() for variable in grammar.variables
    }

    for production in grammar.productions:
        if (
            len(production.rhs) == 1
            and production.rhs[0] in variables
        ):
            unit_graph[production.lhs].add(production.rhs[0])

    unit_closure: dict[str, set[str]] = {}

    for variable in grammar.variables:
        reachable = {variable}
        queue = deque([variable])

        while queue:
            current = queue.popleft()

            for target in sorted(unit_graph.get(current, set())):
                if target not in reachable:
                    reachable.add(target)
                    queue.append(target)

        unit_closure[variable] = reachable

    non_unit = [
        production
        for production in grammar.productions
        if not (
            len(production.rhs) == 1
            and production.rhs[0] in variables
        )
    ]

    used_ids = set()
    new_productions = []
    seen = set()

    for variable in grammar.variables:
        for reachable_variable in sorted(unit_closure[variable]):
            for production in non_unit:
                if production.lhs != reachable_variable:
                    continue

                key = (variable, tuple(production.rhs))

                if key in seen:
                    continue

                seen.add(key)

                base_id = (
                    production.id
                    if variable == production.lhs
                    else f"{production.id}_unit_{variable}"
                )

                production_id = _fresh_production_id(
                    used_ids,
                    base_id,
                )

                new_productions.append(
                    CFGProduction(
                        id=production_id,
                        lhs=variable,
                        rhs=list(production.rhs),
                    )
                )

    return CFG(
        type="CFG",
        variables=list(grammar.variables),
        terminals=list(grammar.terminals),
        start_symbol=grammar.start_symbol,
        productions=new_productions,
    )


def simplify_cfg(grammar: CFG) -> CFG:
    """
    Perform complete CFG simplification:
    1. Remove non-generating symbols.
    2. Remove unreachable symbols.
    3. Remove epsilon productions.
    4. Remove unit productions.
    5. Clean up the resulting grammar again.
    """
    grammar = simplify_basic(grammar)

    if not grammar.productions:
        return grammar

    grammar = remove_epsilon_productions(grammar)
    grammar = remove_unit_productions(grammar)
    grammar = simplify_basic(grammar)

    return grammar
