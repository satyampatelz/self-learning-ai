"""CLI behaviour a user actually sees: clear errors and exit codes
instead of tracebacks, and the clean command end to end."""
import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from selflearn.cli import main


def run_cli(argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = main(argv)
    return code, out.getvalue()


class TestCliErrors(unittest.TestCase):
    def test_fix_missing_file_is_a_clear_error(self):
        code, out = run_cli(["fix", "no_such_file.py",
                             "--tests", "also_missing.py"])
        self.assertEqual(code, 2)
        self.assertIn("No such file: no_such_file.py", out)

    def test_fix_missing_tests_is_a_clear_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            buggy = Path(tmp) / "buggy.py"
            buggy.write_text("def f(x):\n    return x + 1\n")
            code, out = run_cli(["fix", str(buggy),
                                 "--tests", str(Path(tmp) / "nope.py")])
            self.assertEqual(code, 2)
            self.assertIn("No such tests:", out)

    def test_clean_rejects_malformed_example(self):
        code, out = run_cli(["clean", "--example", "no arrow here",
                             "--apply", "x"])
        self.assertEqual(code, 2)
        self.assertIn("raw => cleaned", out)

    def test_clean_learns_and_applies_a_rule(self):
        # Run in a temp directory so the learned cleaning policy is
        # written there, not into the repository.
        with tempfile.TemporaryDirectory() as tmp:
            cwd = os.getcwd()
            os.chdir(tmp)
            try:
                code, out = run_cli([
                    "clean",
                    "--example", "  aSHISH   kumar  => Ashish Kumar",
                    "--example", "  priya   SHARMA => Priya Sharma",
                    "--apply", "  meera   GUPTA "])
            finally:
                os.chdir(cwd)
            self.assertEqual(code, 0)
            self.assertIn("'Meera Gupta'", out)
            self.assertTrue((Path(tmp) / "cleaning_policy.json").exists())


if __name__ == "__main__":
    unittest.main()
