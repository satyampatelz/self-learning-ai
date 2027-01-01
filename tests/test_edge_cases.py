"""Edge cases a real user can hit: unparseable files, empty inputs,
unknown operations. Each test pins behaviour that used to crash or
silently claim success."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from selflearn.agent import attempt, candidates, context_of, features_of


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


if __name__ == "__main__":
    unittest.main()
