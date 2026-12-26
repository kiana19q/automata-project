
from core.models import CFG, CFGProduction
from core.cfg.algorithms import (
    to_cnf,
    leftmost_derivation,
    rightmost_derivation,
    build_parse_tree,
    generate_strings,
)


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


class TestCFGAlgorithms:

    def test_leftmost_derivation(self):
        grammar = make_grammar(
            ["S"],
            ["a", "b"],
            "S",
            [
                ("S", ["a", "S", "b"]),
                ("S", []),
            ],
        )

        result = leftmost_derivation(grammar, "aabb")

        assert result is not None
        assert result[0] == ["S"]
        assert result[-1] == ["a", "a", "b", "b"]
        assert all(
            len(form) > 0 or index == len(result) - 1
            for index, form in enumerate(result)
        )

    def test_rightmost_derivation(self):
        grammar = make_grammar(
            ["S"],
            ["a", "b"],
            "S",
            [
                ("S", ["a", "S", "b"]),
                ("S", []),
            ],
        )

        result = rightmost_derivation(grammar, "aabb")

        assert result is not None
        assert result[0] == ["S"]
        assert result[-1] == ["a", "a", "b", "b"]

    def test_derivation_rejects_invalid_word(self):
        grammar = make_grammar(
            ["S"],
            ["a", "b"],
            "S",
            [
                ("S", ["a", "S", "b"]),
                ("S", []),
            ],
        )

        assert leftmost_derivation(grammar, "abab") is None
        assert rightmost_derivation(grammar, "ab") is not None
        assert leftmost_derivation(grammar, "ac") is None

    def test_derivation_with_multichar_terminals(self):
        grammar = make_grammar(
            ["S"],
            ["id", "+"],
            "S",
            [
                ("S", ["id", "+", "id"]),
            ],
        )

        result = leftmost_derivation(grammar, ["id", "+", "id"])

        assert result is not None
        assert result[-1] == ["id", "+", "id"]

    def test_derivation_respects_max_steps(self):
        grammar = make_grammar(
            ["S"],
            ["a"],
            "S",
            [
                ("S", ["a", "S"]),
                ("S", []),
            ],
        )

        result = leftmost_derivation(grammar, "aaa", max_steps=1)

        assert result is None

    def test_build_parse_tree(self):
        grammar = make_grammar(
            ["S"],
            ["a", "b"],
            "S",
            [
                ("S", ["a", "S", "b"]),
                ("S", []),
            ],
        )

        tree = build_parse_tree(grammar, "ab")

        assert tree is not None
        assert isinstance(tree, dict)
        assert tree["symbol"] == "S"
        assert isinstance(tree["children"], list)

    def test_build_parse_tree_invalid_word(self):
        grammar = make_grammar(
            ["S"],
            ["a", "b"],
            "S",
            [
                ("S", ["a", "S", "b"]),
                ("S", []),
            ],
        )

        assert build_parse_tree(grammar, "ba") is None

    def test_generate_strings(self):
        grammar = make_grammar(
            ["S"],
            ["a", "b"],
            "S",
            [
                ("S", ["a", "S"]),
                ("S", ["b"]),
            ],
        )

        result = generate_strings(
            grammar,
            max_length=3,
            max_depth=5,
            max_steps=1000,
        )

        assert ["b"] in result
        assert ["a", "b"] in result
        assert ["a", "a", "b"] in result

    def test_generate_strings_respects_max_length(self):
        grammar = make_grammar(
            ["S"],
            ["a", "b"],
            "S",
            [
                ("S", ["a", "S"]),
                ("S", ["b"]),
            ],
        )

        result = generate_strings(
            grammar,
            max_length=2,
            max_depth=10,
            max_steps=1000,
        )

        assert all(len(word) <= 2 for word in result)

    def test_generate_epsilon(self):
        grammar = make_grammar(
            ["S"],
            ["a"],
            "S",
            [
                ("S", []),
            ],
        )

        result = generate_strings(
            grammar,
            max_length=0,
            max_depth=2,
            max_steps=100,
        )

        assert [] in result

    def test_to_cnf(self):
        grammar = make_grammar(
            ["S", "A", "B"],
            ["a", "b"],
            "S",
            [
                ("S", ["A", "B"]),
                ("A", ["a"]),
                ("B", ["b"]),
            ],
        )

        result = to_cnf(grammar)

        assert isinstance(result, CFG)
        assert result.start_symbol in result.variables

        for production in result.productions:
            rhs = production.rhs

            if not rhs:
                assert production.lhs == result.start_symbol
            elif len(rhs) == 1:
                assert rhs[0] in result.terminals
            else:
                assert len(rhs) == 2
                assert all(
                    symbol in result.variables
                    for symbol in rhs
                )

    def test_to_cnf_preserves_epsilon_language(self):
        grammar = make_grammar(
            ["S"],
            ["a"],
            "S",
            [
                ("S", ["a", "S"]),
                ("S", []),
            ],
        )

        result = to_cnf(grammar)

        assert isinstance(result, CFG)
        assert any(
            production.lhs == result.start_symbol
            and production.rhs == []
            for production in result.productions
        )
