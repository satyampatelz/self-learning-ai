"""Policy persistence: the learned brain must survive a save/load
round trip, legacy files must migrate, and saving must not corrupt
the previous policy if it is interrupted."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from selflearn.agent import Attempt, Policy


class TestPolicyPersistence(unittest.TestCase):
    def test_save_load_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "policy.json"
            policy = Policy(path)
            policy.generation = 4
            policy.learn_from(
                ("bias", "ctx:compare"),
                Attempt(success=True, code="x", tried=["compare_flip"],
                        winning_kind="compare_flip",
                        winning_kinds=["compare_flip"],
                        winning_features=[("loc:in_condition",)]))
            policy.save()
            loaded = Policy(path)
            self.assertEqual(loaded.generation, 4)
            self.assertEqual(loaded.scores, policy.scores)
            self.assertGreater(
                loaded.scores["ctx:compare"]["compare_flip"], 0)

    def test_save_creates_parent_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "deeper" / "policy.json"
            Policy(path).save()
            self.assertTrue(path.exists())
            # Atomic replace leaves no temporary file behind.
            self.assertFalse(path.with_suffix(".json.tmp").exists())

    def test_legacy_context_scores_migrate_and_clamp(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "policy.json"
            path.write_text(json.dumps({
                "generation": 2,
                "scores": {"bool": {"bool_swap": 10.0},
                           "has_loop": {"const_plus1": -9.0}},
                "history": []}))
            policy = Policy(path)
            # Legacy coarse context becomes a ctx: feature, weights
            # clamped to the same cap every other feature uses.
            self.assertEqual(policy.scores["ctx:bool"]["bool_swap"], 3.0)
            self.assertEqual(policy.scores["has_loop"]["const_plus1"], -1.5)

    def test_missing_file_starts_fresh(self):
        with tempfile.TemporaryDirectory() as tmp:
            policy = Policy(Path(tmp) / "nope.json")
            self.assertEqual(policy.generation, 0)
            self.assertEqual(policy.scores, {})

    def test_snapshot_restore_is_a_deep_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            policy = Policy(Path(tmp) / "policy.json")
            policy.scores = {"bias": {"var_swap": 1.0}}
            snap = policy.snapshot()
            policy.scores["bias"]["var_swap"] = 3.0
            policy.restore(snap)
            self.assertEqual(policy.scores["bias"]["var_swap"], 1.0)


if __name__ == "__main__":
    unittest.main()
