"""Edge cases a real user can hit: unparseable files, empty inputs,
unknown operations. Each test pins behaviour that used to crash or
silently claim success."""
import ast
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from selflearn.agent import (MUTATION_KINDS, attempt, candidates,
                             context_of, features_of, order_candidates)
from selflearn.cleaning import apply_pipeline, attempt_clean
from selflearn.learner import evaluate, select_active, uncertainty
from selflearn.tasks import generate


class TestUnparseableCode(unittest.TestCase):
    BAD = "def f(:\n    return 1\n"

    def test_context_and_features_do_not_crash(self):
        self.assertEqual(context_of(self.BAD), "unknown")
        self.assertIn("unparseable", features_of(self.BAD))

    def test_no_candidates_for_unparseable_code(self):
        # Every repair is an AST mutation; there is no AST to mutate.
        self.assertEqual(candidates(self.BAD), ())

    def test_attempt_fails_cleanly_instead_of_crashing(self):
        att = attempt(self.BAD, [("f()", 1)], {}, budget=40)
        self.assertFalse(att.success)
        self.assertEqual(att.tried, [])


class TestCleaningGuards(unittest.TestCase):
    def test_no_examples_is_not_a_learned_rule(self):
        att = attempt_clean([], [], {}, budget=900)
        self.assertFalse(att.success)
        self.assertIsNone(att.pipeline)
        self.assertEqual(att.tried, [])

    def test_unknown_operation_names_itself(self):
        with self.assertRaises(ValueError) as ctx:
            apply_pipeline(("strip", "nope"), " x ")
        self.assertIn("nope", str(ctx.exception))

    def test_zero_budget_tries_nothing(self):
        att = attempt_clean([(" a ", "a")], [], {}, budget=0)
        self.assertFalse(att.success)
        self.assertEqual(att.tried, [])


class TestLearnerEdges(unittest.TestCase):
    def test_evaluate_no_tasks_is_zero_not_a_crash(self):
        result = evaluate([], {})
        self.assertEqual(result["tasks"], 0)
        self.assertEqual(result["solved"], 0)
        self.assertEqual(result["success_rate"], 0.0)

    def test_select_active_clamps_negative_count(self):
        pool = generate("train", 10, seed=1)
        selected, stats = select_active(pool, -3, {})
        self.assertEqual(selected, [])
        self.assertEqual(stats["active_picked"], 0)

    def test_select_active_more_than_pool_takes_all(self):
        pool = generate("train", 10, seed=1)
        selected, stats = select_active(pool, 99, {})
        self.assertEqual(len(selected), len(pool))
        self.assertEqual(stats["selected"], len(pool))

    def test_uncertainty_drops_when_policy_has_a_favourite(self):
        code = ("def f(price, qty):\n    total = price * qty\n"
                "    return total\n")
        fresh = uncertainty(code, {})
        weighted = uncertainty(code, {"bias": {"var_swap": 3.0}})
        self.assertLess(weighted, fresh)


class TestCandidateInvariants(unittest.TestCase):
    CODE = ("def f(price, qty):\n    total = price * qty\n"
            "    if total > 100:\n        return total - 10\n"
            "    return total\n")

    def test_every_candidate_parses_and_differs_from_original(self):
        for cand in candidates(self.CODE):
            ast.parse(cand.code)   # a repair that does not parse is junk
            self.assertNotEqual(cand.code.strip(), self.CODE.strip())

    def test_candidate_kinds_are_known_mutation_kinds(self):
        kinds = {c.kind for c in candidates(self.CODE)}
        self.assertTrue(kinds <= set(MUTATION_KINDS), kinds)

    def test_candidates_are_deterministic(self):
        self.assertEqual(candidates(self.CODE), candidates(self.CODE))

    def test_ordering_caps_one_kind_in_the_head(self):
        # Round 12 anti-flooding: even if one kind is weighted far
        # above the rest, at most 3 of it may sit in the first 24.
        # A bigger program: 134 candidates, 104 of them var_swap, so
        # without the cap the head would be nothing but var_swap.
        code = ("def bill(price, qty, discount, tax, tip, fee):\n"
                "    subtotal = price * qty\n"
                "    after = subtotal - discount\n"
                "    total = after + tax + tip + fee\n"
                "    if total > 1000:\n        total = total - 50\n"
                "    if qty > 10:\n        total = total - 20\n"
                "    return total\n")
        scores = {"bias": {"var_swap": 100.0}}
        ordered = order_candidates(candidates(code),
                                   features_of(code), scores)
        head_kinds = [c.kind for c in ordered[:24]]
        self.assertLessEqual(head_kinds.count("var_swap"), 3)
        self.assertEqual(len(ordered), len(candidates(code)))


if __name__ == "__main__":
    unittest.main()
