
from __future__ import annotations

from collections import deque
from copy import deepcopy

from core.models import CFG, CFGProduction


def _fresh_variable(existing: set[str], base: str = "X") -> str:
    candidate = base
    index = 0

    while candidate in existing:
        index += 1
        candidate = f"{base}{index}"

    return candidate


def _fresh_production_id(existing: set[str], base: str) -> str:
    candidate = base
    index = 1

    while candidate in existing:
        candidate = f"{base}_{index}"
        index += 1

    existing.add(candidate)
    return candidate


def generating_variables(grammar: CFG) -> set[str]:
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
    reachable = {grammar.start_symbol}
    queue = deque([grammar.start_symbol])

    productions_by_lhs: dict[str, list[CFGProduction]] = {}

    for production in grammar.productions:
        productions_by_lhs.setdefault(production.lhs, []).append(production)

    while queue:
        current = queue.popleft()

        for production in productions_by_lhs.get(current, []):
            for symbol in production.rhs:
                if symbol in grammar.variables and symbol not in reachable:
                    reachable.add(symbol)
                    queue.append(symbol)

    return reachable


def nullable_variables(grammar: CFG) -> set[str]:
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
    grammar = remove_non_generating(grammar)

    if grammar.productions:
        grammar = remove_unreachable(grammar)

    return grammar


def remove_epsilon_productions(grammar: CFG) -> CFG:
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
            i for i, symbol in enumerate(production.rhs)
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
                    used_ids, f"{production.id}_e{mask}"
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
    variables = set(grammar.variables)

    unit_graph = {
        variable: set() for variable in grammar.variables
    }

    for production in grammar.productions:
        if (
            len(production.rhs) == 1
            and production.rhs[0] in variables
        ):
            unit_graph[production.lhs].add(production.rhs[0])

    unit_closure = {}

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
                    used_ids, base_id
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
    grammar = simplify_basic(grammar)

    if not grammar.productions:
        return grammar

    grammar = remove_epsilon_productions(grammar)
    grammar = remove_unit_productions(grammar)
    grammar = simplify_basic(grammar)

    return grammar


def _derive(
    grammar: CFG,
    target: list[str],
    strategy: str,
) -> list[list[str]] | None:
    if strategy not in {"leftmost", "rightmost"}:
        raise ValueError("Invalid derivation strategy")

    productions_by_lhs = {}

    for production in grammar.productions:
        productions_by_lhs.setdefault(production.lhs, []).append(production)

    start = [grammar.start_symbol]
    queue = deque([(start, [start])])
    visited = {tuple(start)}

    while queue:
        current, history = queue.popleft()

        if current == target:
            return history

        positions = [
            i for i, symbol in enumerate(current)
            if symbol in grammar.variables
        ]

        if not positions:
            continue

        index = positions[0] if strategy == "leftmost" else positions[-1]
        variable = current[index]

        for production in productions_by_lhs.get(variable, []):
            next_form = (
                current[:index]
                + production.rhs
                + current[index + 1:]
            )

            if len(next_form) > len(target):
                continue

            key = tuple(next_form)

            if key in visited:
                continue

            visited.add(key)
            queue.append((next_form, history + [next_form]))

    return None


def leftmost_derivation(
    grammar: CFG,
    target: list[str],
) -> list[list[str]] | None:
    return _derive(grammar, target, "leftmost")


def rightmost_derivation(
    grammar: CFG,
    target: list[str],
) -> list[list[str]] | None:
    return _derive(grammar, target, "rightmost")


def build_parse_tree(
    grammar: CFG,
    target: list[str],
    max_steps: int = 1000,
    max_symbols: int | None = None,
) -> dict | None:
    """
    Build a parse tree for a target string.

    Returns a nested dictionary with symbol and children keys.
    Returns None if no derivation is found within the limits.
    """
    if max_steps < 0:
        raise ValueError("max_steps must be non-negative")

    if max_symbols is None:
        max_symbols = max(20, len(target) * 2 + 10)

    if max_symbols < 1:
        raise ValueError("max_symbols must be positive")

    productions_by_lhs = {}

    for production in grammar.productions:
        productions_by_lhs.setdefault(production.lhs, []).append(production)

    start_tree = {
        "symbol": grammar.start_symbol,
        "children": [],
    }

    queue = deque([
        ([grammar.start_symbol], start_tree, 0)
    ])

    visited = {(grammar.start_symbol,)}

    while queue:
        current, tree, steps = queue.popleft()

        if current == target:
            return tree

        if steps >= max_steps:
            continue

        positions = [
            i for i, symbol in enumerate(current)
            if symbol in grammar.variables
        ]

        if not positions:
            continue

        index = positions[0]
        variable = current[index]

        for production in productions_by_lhs.get(variable, []):
            next_form = (
                current[:index]
                + production.rhs
                + current[index + 1:]
            )

            if len(next_form) > max_symbols:
                continue

            key = tuple(next_form)

            if key in visited:
                continue

            visited.add(key)

            next_tree = deepcopy(tree)

            # Locate the corresponding leftmost unexpanded variable node.
            pending = [next_tree]
            target_node = None

            while pending:
                node = pending.pop(0)

                if (
                    node["symbol"] == variable
                    and not node["children"]
                ):
                    target_node = node
                    break

                pending.extend(
                    child
                    for child in node["children"]
                    if child["symbol"] in grammar.variables
                    and not child["children"]
                )

            if target_node is None:
                continue

            target_node["children"] = [
                {"symbol": symbol, "children": []}
                for symbol in production.rhs
            ]

            queue.append((next_form, next_tree, steps + 1))

    return None
