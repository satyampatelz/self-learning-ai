import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from selflearn.agent import Policy
from selflearn.cleaning import (apply_pipeline, attempt_clean,
                                evaluate_clean, features_of_examples,
                                generate_clean, train_cleaning)


class TestCleaning(unittest.TestCase):
    def test_learns_name_rule_from_examples(self):
        examples = [("  aSHISH   kumar ", "Ashish Kumar"),
                    ("  priya   SHARMA", "Priya Sharma"),
                    ("rohan  verma  ", "Rohan Verma")]
        att = attempt_clean(examples, [], {}, budget=900)
        self.assertTrue(att.success)
        self.assertEqual(apply_pipeline(att.pipeline, "  meera   GUPTA "),
                         "Meera Gupta")

    def test_learns_phone_rule_and_generalises(self):
        examples = [("+91 98765-43210", "9876543210"),
                    ("+916123456789", "6123456789"),
                    ("07012345678", "7012345678")]
        hidden = [("+91 80000-11111", "8000011111")]
        att = attempt_clean(examples, hidden, {}, budget=900)
        self.assertTrue(att.success)

    def test_false_rule_is_not_a_success(self):
        # "strip" fits these examples but not the unseen value, which
        # also needs lower-casing: counted as a false rule, and the
        # search must not use the hidden label to keep looking.
        examples = [(" abc ", "abc"), (" def ", "def")]
        hidden = [(" GHI ", "ghi")]
        att = attempt_clean(examples, hidden, {}, budget=900)
        self.assertFalse(att.success)
        self.assertTrue(att.false_rule)

    def test_features_hide_family_label(self):
        feats = features_of_examples([(" ₹1,250.50 ", "1250.50")])
        self.assertIn("in:has_currency", feats)
        self.assertIn("out:decimal", feats)
        self.assertFalse(any("currency" == f or "family" in f
                             for f in feats))

    def test_splits_use_disjoint_value_pools(self):
        train_raw = {raw for t in generate_clean("train", 128, seed=8)
                     for raw, _ in t.examples}
        held_raw = {raw for t in generate_clean("heldout", 128, seed=2007)
                    for raw, _ in t.examples}
        self.assertTrue(train_raw.isdisjoint(held_raw))

    def test_learning_improves_heldout_cleaning(self):
        heldout = generate_clean("heldout", 128, seed=2007)
        fresh = evaluate_clean(heldout, {})
        with tempfile.TemporaryDirectory() as tmp:
            policy = Policy(Path(tmp) / "cleaning_policy.json")
            log = train_cleaning(policy, rounds=3,
                                 archive_dir=Path(tmp) / "archive")
            trained = evaluate_clean(heldout, policy.scores)
            self.assertGreater(trained["solved"], fresh["solved"])
            self.assertLess(trained["avg_tries"], fresh["avg_tries"])
            self.assertGreaterEqual(policy.generation, 1)
            # The validation gate is real: at least the kept generation
            # must not be worse than what it replaced.
            for entry in log:
                if entry["kept"]:
                    self.assertGreaterEqual(
                        entry["validation_after"]["solved"],
                        entry["validation_before"]["solved"])


class TestOperationEdgeCases(unittest.TestCase):
    """Each operation on the inputs most likely to break it: empty
    strings, already-clean values, and look-alikes it must not touch."""

    def test_percent_to_fraction(self):
        self.assertEqual(apply_pipeline(("percent_to_fraction",), "0%"), "0")
        self.assertEqual(apply_pipeline(("percent_to_fraction",), "100%"), "1")
        self.assertEqual(apply_pipeline(("percent_to_fraction",), "12.5%"),
                         "0.125")
        # Not a percent: left alone rather than mangled.
        self.assertEqual(apply_pipeline(("percent_to_fraction",), "50"), "50")

    def test_date_conversion(self):
        self.assertEqual(apply_pipeline(("date_dmy_to_iso",), "1/2/2026"),
                         "2026-02-01")
        self.assertEqual(apply_pipeline(("date_dmy_to_iso",), "27/12/2026"),
                         "2026-12-27")
        # Already ISO, and garbage: unchanged.
        self.assertEqual(apply_pipeline(("date_dmy_to_iso",), "2026-12-27"),
                         "2026-12-27")
        self.assertEqual(apply_pipeline(("date_dmy_to_iso",), "soon"), "soon")

    def test_leading_zeros_keep_a_single_zero(self):
        self.assertEqual(apply_pipeline(("strip_leading_zeros",), "0007"), "7")
        self.assertEqual(apply_pipeline(("strip_leading_zeros",), "000"), "0")
        self.assertEqual(apply_pipeline(("strip_leading_zeros",), ""), "")

    def test_bool_words_and_unknown_words(self):
        self.assertEqual(apply_pipeline(("bool_to_true_false",), " Yes "), "true")
        self.assertEqual(apply_pipeline(("bool_to_true_false",), "n"), "false")
        self.assertEqual(apply_pipeline(("bool_to_true_false",), "maybe"),
                         "maybe")

    def test_initials_and_reverse_words_on_empty(self):
        self.assertEqual(apply_pipeline(("initials",), "ashish kumar"), "A. K.")
        self.assertEqual(apply_pipeline(("initials",), "   "), "")
        self.assertEqual(apply_pipeline(("reverse_words",), "kumar ashish"),
                         "ashish kumar")
        self.assertEqual(apply_pipeline(("reverse_words",), ""), "")

    def test_last10_digits_shorter_number_unchanged(self):
        self.assertEqual(apply_pipeline(("last10_digits",), "12345"), "12345")
        self.assertEqual(apply_pipeline(("last10_digits",), "+91 98765 43210"),
                         "9876543210")


if __name__ == "__main__":
    unittest.main()
