
from core.models import CFG, CFGProduction
from core.cfg.algorithms import to_gnf, generate_strings


def make_grammar(variables, terminals, start, productions):
    return CFG(
        type="CFG",
        variables=variables,
        terminals=terminals,
        start_symbol=start,
        productions=[
            CFGProduction(id=f"p{i}", lhs=lhs, rhs=rhs)
            for i, (lhs, rhs) in enumerate(productions)
        ],
    )


def assert_gnf(grammar):
    variables = set(grammar.variables)
    terminals = set(grammar.terminals)

    for production in grammar.productions:
        rhs = production.rhs

        if not rhs:
            assert production.lhs == grammar.start_symbol
            continue

        assert rhs[0] in terminals, (
            f"Production does not start with terminal: "
            f"{production.lhs} -> {rhs}"
        )

        assert all(
            symbol in variables for symbol in rhs[1:]
        ), (
            f"Symbols after the first terminal must be variables: "
            f"{production.lhs} -> {rhs}"
        )

    assert all(
        grammar.start_symbol not in production.rhs
        for production in grammar.productions
    )


def assert_language_preserved(grammar, max_length=4):
    original = generate_strings(
        grammar,
        max_length=max_length,
        max_depth=12,
        max_steps=20000,
    )

    converted = to_gnf(grammar)

    generated = generate_strings(
        converted,
        max_length=max_length,
        max_depth=20,
        max_steps=50000,
    )

    assert_gnf(converted)
    assert set(map(tuple, original)) == set(map(tuple, generated))


def test_gnf_simple_grammar():
    grammar = make_grammar(
        ["S", "A"],
        ["a", "b"],
        "S",
        [
            ("S", ["a", "A"]),
            ("A", ["b"]),
        ],
    )

    result = to_gnf(grammar)

    assert_gnf(result)
    assert ["a", "b"] in generate_strings(
        result, 2, 5, 1000
    )


def test_gnf_direct_left_recursion():
    grammar = make_grammar(
        ["S"],
        ["a", "b"],
        "S",
        [
            ("S", ["S", "a"]),
            ("S", ["b"]),
        ],
    )

    assert_language_preserved(grammar, max_length=4)


def test_gnf_indirect_left_recursion():
    grammar = make_grammar(
        ["S", "A"],
        ["a", "b"],
        "S",
        [
            ("S", ["A", "a"]),
            ("S", ["b"]),
            ("A", ["S", "b"]),
            ("A", ["a"]),
        ],
    )

    assert_language_preserved(grammar, max_length=4)


def test_gnf_preserves_epsilon():
    grammar = make_grammar(
        ["S"],
        ["a"],
        "S",
        [
            ("S", ["a", "S"]),
            ("S", []),
        ],
    )

    result = to_gnf(grammar)

    assert_gnf(result)
    assert any(
        p.lhs == result.start_symbol and not p.rhs
        for p in result.productions
    )

    assert_language_preserved(grammar, max_length=4)


def test_gnf_multichar_terminals():
    grammar = make_grammar(
        ["S", "A"],
        ["id", "+"],
        "S",
        [
            ("S", ["A", "+"]),
            ("A", ["id"]),
        ],
    )

    result = to_gnf(grammar)

    assert_gnf(result)
    assert ["id", "+"] in generate_strings(
        result, 2, 10, 5000
    )


def test_gnf_empty_language():
    grammar = make_grammar(
        ["S", "A"],
        ["a"],
        "S",
        [
            ("S", ["A"]),
            ("A", ["A"]),
        ],
    )

    result = to_gnf(grammar)

    assert result.productions == []
    assert_gnf(result)
