import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from selflearn.agent import Policy, attempt, candidates, context_of
from selflearn.learner import evaluate, train
from selflearn.tasks import generate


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
            train(policy, rounds=3, archive_dir=Path(tmp) / "archive")
            trained = evaluate(heldout, policy.scores)
            self.assertGreater(trained["solved"], fresh["solved"])
            self.assertGreaterEqual(policy.generation, 1)

    def test_splits_are_disjoint(self):
        train_names = {t.name for t in generate("train", 40, seed=8)}
        heldout_names = {t.name for t in generate("heldout", 40, seed=2007)}
        self.assertTrue(train_names.isdisjoint(heldout_names))


if __name__ == "__main__":
    unittest.main()
