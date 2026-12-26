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


if __name__ == "__main__":
    unittest.main()
