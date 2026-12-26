
import unittest

from core.models import CFG, CFGProduction
from core.cfg.grammar import (
    generating_variables,
    reachable_variables,
    nullable_variables,
    simplify_basic,
    remove_epsilon_productions,
    remove_unit_productions,
    simplify_cfg,
    leftmost_derivation,
    rightmost_derivation,
    build_parse_tree,
)


class TestGrammarSimplification(unittest.TestCase):

    def setUp(self):
        self.grammar = CFG(
            type="CFG",
            variables=["S", "A", "B", "C", "D"],
            terminals=["a", "b"],
            start_symbol="S",
            productions=[
                CFGProduction(id="p1", lhs="S", rhs=["a", "A"]),
                CFGProduction(id="p2", lhs="A", rhs=["b"]),
                CFGProduction(id="p3", lhs="B", rhs=["C"]),
                CFGProduction(id="p4", lhs="C", rhs=["B"]),
                CFGProduction(id="p5", lhs="D", rhs=["a"]),
            ],
        )

    def test_generating_variables(self):
        result = generating_variables(self.grammar)
        self.assertEqual(result, {"S", "A", "D"})

    def test_reachable_variables(self):
        result = reachable_variables(self.grammar)
        self.assertEqual(result, {"S", "A"})

    def test_simplify_basic(self):
        result = simplify_basic(self.grammar)

        self.assertEqual(set(result.variables), {"S", "A"})
        self.assertEqual(
            {p.id for p in result.productions},
            {"p1", "p2"},
        )

    def test_nullable_variables(self):
        grammar = CFG(
            type="CFG",
            variables=["S", "A", "B", "C"],
            terminals=["a"],
            start_symbol="S",
            productions=[
                CFGProduction(id="p1", lhs="S", rhs=["A", "B"]),
                CFGProduction(id="p2", lhs="A", rhs=[]),
                CFGProduction(id="p3", lhs="B", rhs=["C"]),
                CFGProduction(id="p4", lhs="C", rhs=[]),
            ],
        )

        result = nullable_variables(grammar)
        self.assertEqual(result, {"S", "A", "B", "C"})

    def test_remove_epsilon(self):
        grammar = CFG(
            type="CFG",
            variables=["S", "A"],
            terminals=["a"],
            start_symbol="S",
            productions=[
                CFGProduction(id="p1", lhs="S", rhs=["A", "a"]),
                CFGProduction(id="p2", lhs="A", rhs=[]),
            ],
        )

        result = remove_epsilon_productions(grammar)

        resulting_rules = {
            (p.lhs, tuple(p.rhs))
            for p in result.productions
        }

        self.assertIn(("S", ("a",)), resulting_rules)
        self.assertFalse(
            any(not p.rhs for p in result.productions)
        )

    def test_preserve_start_epsilon(self):
        grammar = CFG(
            type="CFG",
            variables=["S", "A"],
            terminals=["a"],
            start_symbol="S",
            productions=[
                CFGProduction(id="p1", lhs="S", rhs=["A"]),
                CFGProduction(id="p2", lhs="A", rhs=[]),
                CFGProduction(id="p3", lhs="A", rhs=["a"]),
            ],
        )

        result = remove_epsilon_productions(grammar)

        self.assertNotEqual(result.start_symbol, "S")
        self.assertTrue(
            any(
                p.lhs == result.start_symbol and not p.rhs
                for p in result.productions
            )
        )

    def test_remove_unit_productions(self):
        grammar = CFG(
            type="CFG",
            variables=["S", "A", "B"],
            terminals=["a"],
            start_symbol="S",
            productions=[
                CFGProduction(id="p1", lhs="S", rhs=["A"]),
                CFGProduction(id="p2", lhs="A", rhs=["B"]),
                CFGProduction(id="p3", lhs="B", rhs=["a"]),
            ],
        )

        result = remove_unit_productions(grammar)

        rules = {
            (p.lhs, tuple(p.rhs))
            for p in result.productions
        }

        self.assertIn(("S", ("a",)), rules)
        self.assertIn(("A", ("a",)), rules)
        self.assertIn(("B", ("a",)), rules)

        self.assertFalse(
            any(
                len(p.rhs) == 1
                and p.rhs[0] in grammar.variables
                for p in result.productions
            )
        )

    def test_simplify_cfg(self):
        grammar = CFG(
            type="CFG",
            variables=["S", "A", "B", "C"],
            terminals=["a"],
            start_symbol="S",
            productions=[
                CFGProduction("p1", "S", ["A"]),
                CFGProduction("p2", "A", ["B"]),
                CFGProduction("p3", "B", ["a"]),
                CFGProduction("p4", "C", ["a"]),
            ],
        )

        result = simplify_cfg(grammar)

        rules = {
            (p.lhs, tuple(p.rhs))
            for p in result.productions
        }

        self.assertIn(("S", ("a",)), rules)
        self.assertNotIn(("S", ("A",)), rules)
        self.assertNotIn(("A", ("B",)), rules)
        self.assertNotIn(("C", ("a",)), rules)

    def test_leftmost_derivation(self):
        grammar = CFG(
            type="CFG",
            variables=["S", "A", "B"],
            terminals=["a", "b"],
            start_symbol="S",
            productions=[
                CFGProduction("p1", "S", ["A", "B"]),
                CFGProduction("p2", "A", ["a"]),
                CFGProduction("p3", "B", ["b"]),
            ],
        )

        result = leftmost_derivation(grammar, ["a", "b"])

        self.assertEqual(
            result,
            [["S"], ["A", "B"], ["a", "B"], ["a", "b"]],
        )

    def test_rightmost_derivation(self):
        grammar = CFG(
            type="CFG",
            variables=["S", "A", "B"],
            terminals=["a", "b"],
            start_symbol="S",
            productions=[
                CFGProduction("p1", "S", ["A", "B"]),
                CFGProduction("p2", "A", ["a"]),
                CFGProduction("p3", "B", ["b"]),
            ],
        )

        result = rightmost_derivation(grammar, ["a", "b"])

        self.assertEqual(
            result,
            [["S"], ["A", "B"], ["A", "b"], ["a", "b"]],
        )

    def test_build_parse_tree(self):
        grammar = CFG(
            type="CFG",
            variables=["S", "A", "B"],
            terminals=["a", "b"],
            start_symbol="S",
            productions=[
                CFGProduction("p1", "S", ["A", "B"]),
                CFGProduction("p2", "A", ["a"]),
                CFGProduction("p3", "B", ["b"]),
            ],
        )

        tree = build_parse_tree(grammar, ["a", "b"])

        self.assertIsNotNone(tree)
        self.assertEqual(tree["symbol"], "S")

        self.assertEqual(
            [child["symbol"] for child in tree["children"]],
            ["A", "B"],
        )

        self.assertEqual(
            tree["children"][0]["children"][0]["symbol"],
            "a",
        )

        self.assertEqual(
            tree["children"][1]["children"][0]["symbol"],
            "b",
        )

    def test_build_parse_tree_invalid_string(self):
        grammar = CFG(
            type="CFG",
            variables=["S"],
            terminals=["a"],
            start_symbol="S",
            productions=[
                CFGProduction("p1", "S", ["a"]),
            ],
        )

        tree = build_parse_tree(grammar, ["b"])

        self.assertIsNone(tree)


if __name__ == "__main__":
    unittest.main()
