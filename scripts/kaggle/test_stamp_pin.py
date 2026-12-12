#!/usr/bin/env python3
"""Tests for stamp_pin.py, using a fake git and a throwaway kernel tree.

The real helper talks to the real repository; these tests must not. They build
`scripts/kaggle/<name>/train_frs_s_pretrain.py` fixtures and a fake `git`
executable that answers exactly the two questions the helper asks:

    git cat-file -e <sha>^{commit}
    git merge-base --is-ancestor <sha> origin/main

Run with: python3 scripts/kaggle/test_stamp_pin.py
"""

import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().with_name("stamp_pin.py")
GOOD_ON_MAIN = "a" * 40
GOOD_OFF_MAIN = "b" * 40
OLD_PIN = "c" * 40
FAKE_GIT = """#!/usr/bin/env python3
import os, sys
args = sys.argv[1:]
with open(os.environ["FAKE_GIT_LOG"], "a") as handle:
    handle.write(" ".join(args) + "\\n")
if len(args) >= 3 and args[0] == "-C":
    args = args[2:]
if args[:2] == ["cat-file", "-e"] and args[2].endswith("^{commit}"):
    sys.exit(0 if args[2][:-9] in (os.environ["GOOD_ON_MAIN"], os.environ["GOOD_OFF_MAIN"]) else 1)
if args[:2] == ["merge-base", "--is-ancestor"]:
    sys.exit(0 if args[2] == os.environ["GOOD_ON_MAIN"] else 1)
sys.exit(1)
"""


def kernel_text(pin=OLD_PIN, name="alpha"):
    return (
        "#!/usr/bin/env python3\n"
        f'"""fixture {name}"""\n'
        f'DEFAULT_COMMIT = "{pin}"  # pre-merge pin, do not guess\n'
        "\n"
        "def main():\n"
        "    return 0\n"
    )


class StampPinTest(unittest.TestCase):
    def setUp(self):
        parent = os.environ.get("TMPDIR")
        if parent is None and Path("/tmp/opencode").is_dir():
            parent = "/tmp/opencode"
        self.tmp = tempfile.TemporaryDirectory(dir=parent)
        self.root = Path(self.tmp.name)
        self.log = self.root / "git.log"
        self.fake = self.root / "fake-git"
        self.fake.write_text(FAKE_GIT)
        self.fake.chmod(self.fake.stat().st_mode | stat.S_IXUSR)
        self.env = {
            **os.environ,
            "STAMP_PIN_GIT": str(self.fake),
            "FAKE_GIT_LOG": str(self.log),
            "GOOD_ON_MAIN": GOOD_ON_MAIN,
            "GOOD_OFF_MAIN": GOOD_OFF_MAIN,
        }
        self.add_kernel("alpha")
        self.add_kernel("beta")
        (self.root / "scripts/kaggle/gamma").mkdir(parents=True)
        (self.root / "scripts/kaggle/gamma/train_attention_ab.py").write_text(
            kernel_text()
        )

    def tearDown(self):
        self.tmp.cleanup()

    def add_kernel(self, name, pin=OLD_PIN):
        path = self.root / "scripts/kaggle" / name / "train_frs_s_pretrain.py"
        path.parent.mkdir(parents=True)
        path.write_text(kernel_text(pin, name))
        return path

    def run_stamp(self, *args):
        return subprocess.run(
            [sys.executable, str(SCRIPT), "--root", str(self.root), *args],
            capture_output=True,
            text=True,
            env=self.env,
        )

    def alpha(self):
        return (self.root / "scripts/kaggle/alpha/train_frs_s_pretrain.py").read_text()

    def test_short_sha_is_refused_without_touching_files(self):
        before = self.alpha()
        result = self.run_stamp(GOOD_ON_MAIN[:7])
        self.assertEqual(result.returncode, 2)
        self.assertIn("short or non-hex", result.stderr)
        self.assertEqual(self.alpha(), before)
        self.assertFalse(self.log.exists())

    def test_unknown_sha_is_refused(self):
        before = self.alpha()
        unknown = "d" * 40
        result = self.run_stamp(unknown)
        self.assertEqual(result.returncode, 3)
        self.assertIn("no such commit object", result.stderr)
        self.assertEqual(self.alpha(), before)

    def test_sha_not_on_origin_main_is_refused(self):
        before = self.alpha()
        result = self.run_stamp(GOOD_OFF_MAIN)
        self.assertEqual(result.returncode, 3)
        self.assertIn("not on origin/main", result.stderr)
        self.assertEqual(self.alpha(), before)

    def test_good_sha_updates_every_kernel_and_prints_a_diff(self):
        result = self.run_stamp(GOOD_ON_MAIN)
        self.assertEqual(result.returncode, 0, result.stderr)
        for name in ("alpha", "beta"):
            path = self.root / "scripts/kaggle" / name / "train_frs_s_pretrain.py"
            text = path.read_text()
            self.assertIn(f'DEFAULT_COMMIT = "{GOOD_ON_MAIN}"', text)
            self.assertIn("# pre-merge pin, do not guess", text)
        self.assertIn("+++ b/scripts/kaggle/alpha/train_frs_s_pretrain.py", result.stdout)
        self.assertIn("+++ b/scripts/kaggle/beta/train_frs_s_pretrain.py", result.stdout)
        self.assertIn(f"pinned 2 kernel(s) at {GOOD_ON_MAIN}", result.stdout)
        gamma = (self.root / "scripts/kaggle/gamma/train_attention_ab.py").read_text()
        self.assertIn(OLD_PIN, gamma)

    def test_uppercase_sha_is_normalised(self):
        result = self.run_stamp(GOOD_ON_MAIN.upper())
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f'DEFAULT_COMMIT = "{GOOD_ON_MAIN}"', self.alpha())

    def test_second_run_is_idempotent(self):
        first = self.run_stamp(GOOD_ON_MAIN)
        self.assertEqual(first.returncode, 0, first.stderr)
        before = self.alpha()
        second = self.run_stamp(GOOD_ON_MAIN)
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertIn("already pinned", second.stdout)
        self.assertNotIn("+++", second.stdout)
        self.assertEqual(self.alpha(), before)

    def test_no_kernel_directory_is_an_error(self):
        empty = self.root / "empty"
        (empty / "scripts/kaggle").mkdir(parents=True)
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "--root", str(empty), GOOD_ON_MAIN],
            capture_output=True,
            text=True,
            env=self.env,
        )
        self.assertEqual(result.returncode, 4)
        self.assertIn("no scripts/kaggle/*/train_frs_s_pretrain.py", result.stderr)

    def test_legacy_kernel_is_skipped_with_a_warning(self):
        broken = self.root / "scripts/kaggle/broken/train_frs_s_pretrain.py"
        broken.parent.mkdir()
        broken.write_text("#!/usr/bin/env python3\nPINNED_COMMIT = 'x'\n")
        result = self.run_stamp(GOOD_ON_MAIN)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("skipping scripts/kaggle/broken/train_frs_s_pretrain.py", result.stderr)
        self.assertIn("no DEFAULT_COMMIT", result.stderr)
        self.assertIn(f'DEFAULT_COMMIT = "{GOOD_ON_MAIN}"', self.alpha())
        self.assertIn("PINNED_COMMIT = 'x'", broken.read_text())

    def test_tree_with_only_legacy_kernels_is_refused(self):
        broken_root = self.root / "legacy"
        broken = broken_root / "scripts/kaggle/old/train_frs_s_pretrain.py"
        broken.parent.mkdir(parents=True)
        broken.write_text("#!/usr/bin/env python3\nPINNED_COMMIT = 'x'\n")
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "--root", str(broken_root), GOOD_ON_MAIN],
            capture_output=True,
            text=True,
            env=self.env,
        )
        self.assertEqual(result.returncode, 5)
        self.assertIn("no kernel has a DEFAULT_COMMIT line", result.stderr)
        self.assertIn("PINNED_COMMIT = 'x'", broken.read_text())


if __name__ == "__main__":
    unittest.main(verbosity=2)
