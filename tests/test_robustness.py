import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from selflearn.agent import attempt, candidates, features_of
from selflearn.robustness import (assess_fix, cross_seed_benchmark,
                                  failure_analysis, passing_single_fixes,
                                  selective_prediction)


class TestRobustness(unittest.TestCase):
    def test_single_fixes_are_not_starved_by_beam(self):
        # Round 5 regression: every var_swap candidate outranks the
        # rest, so the winning fix sits at rank 23 of 30. The old
        # schedule let beam pair expansions eat the budget and never
        # reached it within 40 tries; finishing the singles first does.
        buggy = ("def total(price, qty, discount):\n"
                 "    subtotal = price * qty\n"
                 "    tax = qty * 3\n"
                 "    return subtotal + discount - discount\n")
        checks = [("total(98, 2, 3)", 199), ("total(10, 3, 5)", 34),
                  ("total(20, 1, 0)", 23), ("total(5, 4, 3)", 29),
                  ("total(98, 1, 98)", 3)]
        scores = {"bias": {"var_swap": 5.0}}
        att = attempt(buggy, checks, scores, budget=40)
        self.assertTrue(att.success)
        self.assertEqual(att.winning_kinds, ["var_swap"])

    def test_second_beam_reaches_late_half_fix(self):
        # Round 6 regression: wrong variable in the condition plus a
        # flipped boundary. The policy ranks var_swap in assignments
        # and returns far above var_swap in the condition, so the
        # correct half-fix sits at rank 29 of 30 (the round-12
        # anti-flooding cap pushed the flooded var_swap kind into
        # the tail) -- below the first beam's
        # 10-single slice, so it never entered that beam. It passes
        # 4/5 checks, so the second beam (built after all singles,
        # near-complete half-fixes only) must pick it up.
        buggy = ("def final(price, qty, discount):\n"
                 "    subtotal = price * qty\n"
                 "    if price > 97:\n"
                 "        return subtotal - discount\n"
                 "    return subtotal\n")
        checks = [("final(97, 1, 10)", 87), ("final(96, 1, 10)", 96),
                  ("final(10, 2, 5)", 20), ("final(50, 3, 20)", 130),
                  ("final(1, 1, 0)", 1)]
        scores = {"bias": {"compare_flip": 10.0, "var_swap": 5.0},
                  "loc:in_assign": {"var_swap": 3.0},
                  "loc:in_return": {"var_swap": 3.0},
                  "loc:in_condition": {"var_swap": -3.0}}
        att = attempt(buggy, checks, scores, budget=40)
        self.assertTrue(att.success)
        self.assertEqual(sorted(att.winning_kinds),
                         ["compare_flip", "var_swap"])
        self.assertLessEqual(len(att.tried), 40)

    def test_var_swap_name_use_features(self):
        # `discount` is never read and `subtotal - subtotal` repeats
        # one name in a single expression: both fingerprints of a
        # wrong-variable bug must show up as candidate features, and
        # the program features must flag the unused name.
        buggy = ("def final(price, qty, discount):\n"
                 "    subtotal = price * qty\n"
                 "    if subtotal >= 100:\n"
                 "        return subtotal - subtotal\n"
                 "    return subtotal\n")
        self.assertIn("has_unused_var", features_of(buggy))
        self.assertIn("has_duplicated_load", features_of(buggy))
        winners = [c for c in candidates(buggy)
                   if c.detail == "use discount instead of subtotal"]
        self.assertTrue(winners)
        feats = set().union(*(c.features for c in winners))
        self.assertIn("loc:var_replacement_unused", feats)
        self.assertIn("loc:var_same_expr_duplicate", feats)
        self.assertIn("loc:var_original_duplicated", feats)

    def test_abstains_when_checks_are_too_weak(self):
        # One weak check at the boundary: flipping the comparison or
        # nudging any of the constants all pass it, so the agent must
        # abstain instead of guessing which one is really right.
        buggy = "def f(x):\n    y = x + 5 + 1 + 2\n    return y > 20\n"
        weak = [("f(12)", True)]
        result = assess_fix(buggy, weak, {}, budget=40)
        self.assertEqual(result.status, "abstained")
        self.assertLess(result.confidence, 0.25)
        self.assertGreaterEqual(len(result.alternatives), 4)

    def test_confident_when_checks_pin_down_the_fix(self):
        buggy = ("def final_price(price, is_member):\n"
                 "    discount = 0\n"
                 "    if is_member and price > 500:\n"
                 "        discount = 50\n"
                 "    return price + discount\n")
        checks = [("final_price(1000, True)", 950),
                  ("final_price(1000, False)", 1000),
                  ("final_price(300, True)", 300)]
        result = assess_fix(buggy, checks, {}, budget=40)
        self.assertEqual(result.status, "solved")
        self.assertGreaterEqual(result.confidence, 0.25)

    def test_assess_reports_failure(self):
        buggy = "def f(x):\n    return x + 1\n"
        checks = [("f(1)", 100)]   # no single/double fix reaches this
        result = assess_fix(buggy, checks, {}, budget=6)
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.confidence, 0.0)

    def test_cross_seed_structure_and_summary(self):
        result = cross_seed_benchmark(seeds=[7], easy_count=24,
                                      hard_count=18, expert_count=18,
                                      clean_count=32)
        self.assertEqual(result["seeds"], [7])
        for name in ("easy", "hard", "expert", "cleaning"):
            summary = result["summary"][name]["trained"]
            self.assertEqual(summary["seeds"], 1)
            self.assertEqual(summary["solved_total"],
                             result["per_seed"]["7"][name]["trained"]["solved"])
            self.assertLessEqual(summary["solved_min"],
                                 summary["solved_max"])

    def test_failure_analysis_accounts_for_every_task(self):
        result = failure_analysis(seeds=[7], easy_count=24, hard_count=18,
                                  expert_count=18)
        total = sum(b["tasks"] for b in result["per_bug_kind"].values())
        self.assertEqual(total, 60)
        solved = sum(b["solved"] for b in result["per_bug_kind"].values())
        self.assertEqual(solved + len(result["failures"]), 60)
        for failure in result["failures"]:
            self.assertIn("reason", failure)

    def test_selective_prediction_coverage_shrinks_with_threshold(self):
        result = selective_prediction("heldout", seeds=[7], checks_shown=1,
                                      easy_count=24, hard_count=18)
        thresholds = result["thresholds"]
        self.assertGreaterEqual(thresholds["0.0"]["coverage"],
                                thresholds["0.25"]["coverage"])
        self.assertGreaterEqual(thresholds["0.25"]["coverage"],
                                thresholds["1.0"]["coverage"])
        for row in thresholds.values():
            self.assertLessEqual(row["wrong"], row["coverage"])


class TestAssessmentEdges(unittest.TestCase):
    def test_already_correct_code_is_solved_with_full_confidence(self):
        result = assess_fix("def f(x):\n    return x + 1\n",
                            [("f(1)", 2), ("f(5)", 6)], {}, budget=6)
        self.assertEqual(result.status, "solved")
        self.assertEqual(result.confidence, 1.0)
        self.assertEqual(result.alternatives, [])

    def test_unparseable_code_is_failed_not_a_crash(self):
        result = assess_fix("def f(:\n", [("f()", 1)], {}, budget=6)
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.confidence, 0.0)

    def test_passing_single_fixes_can_exclude_the_winner(self):
        buggy = "def is_adult(age):\n    return age > 18\n"
        checks = [("is_adult(17)", False), ("is_adult(18)", True),
                  ("is_adult(30)", True)]
        passing = passing_single_fixes(buggy, checks, {})
        self.assertTrue(passing)
        rest = passing_single_fixes(buggy, checks, {},
                                    exclude_code=passing[0].code)
        self.assertNotIn(passing[0].code, [c.code for c in rest])
        self.assertEqual(len(rest), len(passing) - 1)


if __name__ == "__main__":
    unittest.main()
