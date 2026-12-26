import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from selflearn.agent import Policy, attempt, candidates, context_of
from selflearn.learner import evaluate, train
from selflearn.tasks import generate, generate_hard


class TestSelfLearn(unittest.TestCase):
    def test_candidates_include_real_fix(self):
        code = "def f(x):\n    return x >= 18\n"
        kinds = {c.kind for c in candidates(code)}
        self.assertIn("compare_flip", kinds)
        self.assertIn("const_plus1", kinds)

    def test_context_hides_bug_label(self):
        self.assertEqual(context_of("def f(a, b):\n    return a and b\n"), "bool")
        self.assertEqual(context_of("def f(n):\n    return n * 2 + 1\n"), "arith")

    def test_agent_fixes_boundary_bug(self):
        buggy = "def is_adult(age):\n    return age > 18\n"
        checks = [("is_adult(17)", False), ("is_adult(18)", True),
                  ("is_adult(30)", True)]
        self.assertTrue(attempt(buggy, checks, {}, budget=40).success)

    def test_learning_improves_heldout(self):
        heldout = generate("heldout", 120, seed=2007)
        fresh = evaluate(heldout, {})
        with tempfile.TemporaryDirectory() as tmp:
            policy = Policy(Path(tmp) / "policy.json")
            train(policy, rounds=3, train_count=60,
                 archive_dir=Path(tmp) / "archive")
            trained = evaluate(heldout, policy.scores)
            self.assertGreater(trained["solved"], fresh["solved"])
            self.assertGreaterEqual(policy.generation, 1)

    def test_two_bug_repair_needs_beam_search(self):
        # Arithmetic bug (// instead of *) AND boundary bug (> instead
        # of >=): no single fix passes, beam search must combine two.
        buggy = ("def payout(hours):\n    base = hours // 5\n"
                 "    if hours > 10:\n        return base + 100\n"
                 "    return base\n")
        checks = [("payout(0)", 0), ("payout(2)", 10), ("payout(10)", 150),
                  ("payout(11)", 155), ("payout(20)", 200)]
        self.assertFalse(attempt(buggy, checks, {}, budget=6).success)
        att = attempt(buggy, checks, {}, budget=40)
        self.assertTrue(att.success)
        self.assertEqual(len(att.winning_kinds), 2)

    def test_wrong_variable_repair(self):
        buggy = ("def total(price, qty, discount):\n"
                 "    subtotal = price * qty\n"
                 "    return subtotal - price\n")
        checks = [("total(10, 3, 5)", 25), ("total(20, 2, 0)", 40),
                  ("total(5, 4, 3)", 17)]
        att = attempt(buggy, checks, {}, budget=40)
        self.assertTrue(att.success)
        self.assertEqual(att.winning_kinds, ["var_swap"])

    def test_nested_negated_condition_repair(self):
        buggy = ("def grade(score, attendance):\n"
                 "    if not score >= 40:\n"
                 "        if attendance >= 75:\n            return 2\n"
                 "        return 1\n    return 0\n")
        checks = [("grade(50, 80)", 2), ("grade(50, 50)", 1),
                  ("grade(30, 90)", 0), ("grade(40, 75)", 2)]
        att = attempt(buggy, checks, {}, budget=40)
        self.assertTrue(att.success)
        self.assertEqual(att.winning_kinds, ["negate_condition"])

    def test_hard_tasks_cover_two_bug_family(self):
        hard = generate_hard("heldout", 30, seed=3007)
        kinds = {t.bug_kind for t in hard}
        self.assertIn("var_swap", kinds)
        self.assertIn("negate_condition", kinds)
        self.assertTrue(any("+" in k for k in kinds))

    def test_splits_are_disjoint(self):
        train_names = {t.name for t in generate("train", 40, seed=8)}
        heldout_names = {t.name for t in generate("heldout", 40, seed=2007)}
        self.assertTrue(train_names.isdisjoint(heldout_names))


if __name__ == "__main__":
    unittest.main()
