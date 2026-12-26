
from __future__ import annotations

from collections import deque
from itertools import product
from typing import Any

from core.models import CFG, CFGProduction
from core.cfg.grammar import (
    simplify_cfg,
    remove_epsilon_productions,
    remove_unit_productions,
)


def _fresh_name(existing: set[str], base: str) -> str:
    """Generate a name that does not collide with existing symbols."""
    candidate = base
    index = 0

    while candidate in existing:
        index += 1
        candidate = f"{base}{index}"

    existing.add(candidate)
    return candidate


def _fresh_id(existing: set[str], base: str) -> str:
    """Generate a unique production ID."""
    candidate = base
    index = 1

    while candidate in existing:
        candidate = f"{base}_{index}"
        index += 1

    existing.add(candidate)
    return candidate


def _copy_production(
    production_id: str,
    lhs: str,
    rhs: list[str],
) -> CFGProduction:
    return CFGProduction(
        id=production_id,
        lhs=lhs,
        rhs=list(rhs),
    )


def to_cnf(grammar: CFG) -> CFG:
    """
    Convert a CFG to Chomsky Normal Form.

    Allowed production forms:
        A -> B C
        A -> a
        S -> epsilon (only for the start symbol)
    """
    grammar = simplify_cfg(grammar)

    variables = list(grammar.variables)
    terminals = list(grammar.terminals)
    start = grammar.start_symbol
    productions = list(grammar.productions)

    if not productions:
        return CFG(
            type="CFG",
            variables=variables,
            terminals=terminals,
            start_symbol=start,
            productions=[],
        )

    existing_variables = set(variables)
    existing_ids = {p.id for p in productions}

    # The start symbol must not occur on any right-hand side.
    if any(start in p.rhs for p in productions):
        new_start = _fresh_name(existing_variables, "S0")
        variables.append(new_start)

        productions.append(
            _copy_production(
                _fresh_id(existing_ids, "cnf_start"),
                new_start,
                [start],
            )
        )
        start = new_start

    # Eliminate epsilon and unit productions.
    current = CFG(
        type="CFG",
        variables=variables,
        terminals=terminals,
        start_symbol=start,
        productions=productions,
    )
    current = remove_epsilon_productions(current)
    current = remove_unit_productions(current)

    variables = list(current.variables)
    terminals = list(current.terminals)
    start = current.start_symbol
    existing_variables = set(variables)
    existing_ids = {p.id for p in current.productions}

    # If epsilon belongs to the language, preserve it only at the start.
    nullable_start = any(
        p.lhs == start and not p.rhs
        for p in current.productions
    )

    terminal_variables: dict[str, str] = {}
    new_productions: list[CFGProduction] = []

    def terminal_variable(symbol: str) -> str:
        if symbol not in terminal_variables:
            name = _fresh_name(existing_variables, "T")
            terminal_variables[symbol] = name
            variables.append(name)

            new_productions.append(
                _copy_production(
                    _fresh_id(existing_ids, "cnf_terminal"),
                    name,
                    [symbol],
                )
            )

        return terminal_variables[symbol]

    # Replace terminals in right-hand sides of length >= 2.
    for production in current.productions:
        rhs = list(production.rhs)

        if len(rhs) >= 2:
            rhs = [
                terminal_variable(symbol)
                if symbol in terminals
                else symbol
                for symbol in rhs
            ]

        new_productions.append(
            _copy_production(
                production.id,
                production.lhs,
                rhs,
            )
        )

    # Break long right-hand sides into binary productions.
    binary_productions: list[CFGProduction] = []

    for production in new_productions:
        rhs = production.rhs

        if len(rhs) <= 2:
            binary_productions.append(production)
            continue

        current_lhs = production.lhs

        for index in range(len(rhs) - 2):
            helper = _fresh_name(existing_variables, "X")
            variables.append(helper)

            binary_productions.append(
                _copy_production(
                    _fresh_id(existing_ids, "cnf_binary"),
                    current_lhs,
                    [rhs[index], helper],
                )
            )
            current_lhs = helper

        binary_productions.append(
            _copy_production(
                _fresh_id(existing_ids, "cnf_binary"),
                current_lhs,
                rhs[-2:],
            )
        )

    # Keep epsilon only as S -> epsilon.
    if nullable_start and not any(
        p.lhs == start and not p.rhs
        for p in binary_productions
    ):
        binary_productions.append(
            _copy_production(
                _fresh_id(existing_ids, "cnf_epsilon"),
                start,
                [],
            )
        )

    return CFG(
        type="CFG",
        variables=variables,
        terminals=terminals,
        start_symbol=start,
        productions=binary_productions,
    )


def _terminal_prefix_matches(
    form: list[str],
    target: list[str],
    variables: set[str],
) -> bool:
    """Check the fixed terminal prefix before the first variable."""
    prefix: list[str] = []

    for symbol in form:
        if symbol in variables:
            break
        prefix.append(symbol)

    return target[:len(prefix)] == prefix


def _terminal_suffix_matches(
    form: list[str],
    target: list[str],
    variables: set[str],
) -> bool:
    """Check the fixed terminal suffix after the last variable."""
    suffix: list[str] = []

    for symbol in reversed(form):
        if symbol in variables:
            break
        suffix.append(symbol)

    suffix.reverse()

    if not suffix:
        return True

    return target[len(target) - len(suffix):] == suffix


def _derive(
    grammar: CFG,
    word: str | list[str],
    mode: str,
    max_steps: int = 10000,
) -> list[list[str]] | None:
    """
    Find a derivation using breadth-first search.

    Returns the derivation as a list of sentential forms.
    Returns None if no derivation is found within max_steps.
    """
    if mode not in {"leftmost", "rightmost"}:
        raise ValueError("mode must be 'leftmost' or 'rightmost'")

    if max_steps < 1:
        raise ValueError("max_steps must be positive")

    target = list(word) if isinstance(word, str) else list(word)

    variables = set(grammar.variables)
    terminals = set(grammar.terminals)

    if any(symbol not in terminals for symbol in target):
        return None

    productions_by_lhs: dict[str, list[CFGProduction]] = {}
    for production in grammar.productions:
        productions_by_lhs.setdefault(
            production.lhs, []
        ).append(production)

    initial = (grammar.start_symbol,)
    queue = deque([(initial, [list(initial)], 0)])
    visited = {initial}

    while queue:
        form, history, steps = queue.popleft()

        if all(symbol not in variables for symbol in form):
            if list(form) == target:
                return history
            continue

        if steps >= max_steps:
            continue

        if sum(symbol in terminals for symbol in form) > len(target):
            continue

        if not _terminal_prefix_matches(
            list(form), target, variables
        ):
            continue

        if not _terminal_suffix_matches(
            list(form), target, variables
        ):
            continue

        variable_positions = [
            index
            for index, symbol in enumerate(form)
            if symbol in variables
        ]

        if not variable_positions:
            continue

        position = (
            variable_positions[0]
            if mode == "leftmost"
            else variable_positions[-1]
        )

        variable = form[position]

        for production in productions_by_lhs.get(variable, []):
            next_form = (
                form[:position]
                + tuple(production.rhs)
                + form[position + 1:]
            )

            if next_form in visited:
                continue

            if sum(
                symbol in terminals
                for symbol in next_form
            ) > len(target):
                continue

            visited.add(next_form)

            queue.append(
                (
                    next_form,
                    history + [list(next_form)],
                    steps + 1,
                )
            )

    return None


def leftmost_derivation(
    grammar: CFG,
    word: str | list[str],
    max_steps: int = 10000,
) -> list[list[str]] | None:
    """Find a leftmost derivation for a word."""
    return _derive(grammar, word, "leftmost", max_steps)


def rightmost_derivation(
    grammar: CFG,
    word: str | list[str],
    max_steps: int = 10000,
) -> list[list[str]] | None:
    """Find a rightmost derivation for a word."""
    return _derive(grammar, word, "rightmost", max_steps)



def build_parse_tree(
    grammar: CFG,
    word: str | list[str],
    max_steps: int = 10000,
) -> dict[str, Any] | None:
    """
    Build a parse tree using a leftmost derivation.
    Each node contains:
        symbol: grammar symbol
        children: child nodes
    """
    history = leftmost_derivation(
        grammar,
        word,
        max_steps=max_steps,
    )

    if history is None:
        return None

    variables = set(grammar.variables)
    productions_by_lhs: dict[str, list[CFGProduction]] = {}

    for production in grammar.productions:
        productions_by_lhs.setdefault(production.lhs, []).append(production)

    root: dict[str, Any] = {
        "symbol": grammar.start_symbol,
        "children": [],
    }

    frontier = [root]

    for current_form, next_form in zip(history, history[1:]):
        variable_positions = [
            i for i, symbol in enumerate(current_form)
            if symbol in variables
        ]

        if not variable_positions:
            return None

        position = variable_positions[0]
        variable = current_form[position]

        selected = None

        for production in productions_by_lhs.get(variable, []):
            candidate = (
                current_form[:position]
                + list(production.rhs)
                + current_form[position + 1:]
            )

            if candidate == next_form:
                selected = production
                break

        if selected is None:
            return None

        if not frontier:
            return None

        node = frontier.pop(0)
        if node["symbol"] != variable:
            return None

        children = [
            {"symbol": symbol, "children": []}
            for symbol in selected.rhs
        ]

        if not children:
            children = [{"symbol": "ε", "children": []}]

        node["children"] = children

        for child in children:
            if child["symbol"] in variables:
                frontier.append(child)

    return root

def generate_strings(
    grammar: CFG,
    max_length: int,
    max_depth: int,
    max_steps: int,
) -> list[list[str]]:
    """
    Generate terminal strings within explicit resource limits.

    max_length: maximum number of terminal tokens.
    max_depth: maximum production applications in one derivation.
    max_steps: maximum number of configurations explored.
    """
    if min(max_length, max_depth, max_steps) < 0:
        raise ValueError("Generation limits cannot be negative")

    variables = set(grammar.variables)
    terminals = set(grammar.terminals)

    productions_by_lhs: dict[str, list[CFGProduction]] = {}
    for production in grammar.productions:
        productions_by_lhs.setdefault(
            production.lhs, []
        ).append(production)

    initial = (grammar.start_symbol,)
    queue = deque([(initial, 0)])
    visited = {(initial, 0)}

    generated: set[tuple[str, ...]] = set()
    explored = 0

    while queue and explored < max_steps:
        form, depth = queue.popleft()
        explored += 1

        if all(symbol not in variables for symbol in form):
            if len(form) <= max_length:
                generated.add(form)
            continue

        if depth >= max_depth:
            continue

        if sum(symbol in terminals for symbol in form) > max_length:
            continue

        for position, symbol in enumerate(form):
            if symbol not in variables:
                continue

            for production in productions_by_lhs.get(symbol, []):
                next_form = (
                    form[:position]
                    + tuple(production.rhs)
                    + form[position + 1:]
                )

                if sum(
                    item in terminals for item in next_form
                ) > max_length:
                    continue

                state = (next_form, depth + 1)

                if state in visited:
                    continue

                visited.add(state)
                queue.append(state)

    return [
        list(item)
        for item in sorted(generated)
    ]
