#!/usr/bin/env python3
"""Wall-time accounting, budget and background-upload tests for the campaign kernel.

`train_frs_s_pretrain.py` starts training when it is imported, so these tests
extract the shipped module constants and functions with `ast` and execute them
against a fake `kaggle` CLI, the same way `test_ckpt_dataset_isolation.py` and
`test_barrier_skew.py` do.

Run with: python3 scripts/kaggle/test_campaign_wall_overhead.py
"""

import ast
import json
import os
import shutil
import stat
import statistics
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
CAMPAIGN = HERE / "frs_45h_campaign" / "train_frs_s_pretrain.py"

FAKE_KAGGLE = '''#!/usr/bin/env python3
import os
import sys
from pathlib import Path

state = Path(os.environ["FAKE_KAGGLE_STATE"])
args = sys.argv[1:]
with (state / "calls").open("a") as handle:
    handle.write(" ".join(args) + "\\n")
if args[:2] == ["datasets", "version"]:
    if (state / "fail_version").exists():
        print("404 Not Found - Dataset missing", file=sys.stderr)
        sys.exit(1)
    sys.exit(0)
if args[:2] == ["datasets", "create"]:
    if (state / "fail_create").exists():
        print("403 Forbidden - create failed", file=sys.stderr)
        sys.exit(1)
    sys.exit(0)
sys.exit(9)
'''


def top_level_function(source, name):
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(source, node)
    raise AssertionError(f"{name} is missing from the kernel")


def module_value(source, name, names=None):
    tree = ast.parse(source)
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if any(getattr(target, "id", None) == name for target in node.targets):
            expression = ast.Expression(body=node.value)
            ast.fix_missing_locations(expression)
            return eval(compile(expression, "<kernel>", "eval"), dict(names or {}))
    raise AssertionError(f"{name} is missing from the kernel")


def fake_os(environ):
    class FakeEnv:
        def get(self, key, default=None):
            return environ.get(key, default)

    return type("FakeOS", (), {"environ": FakeEnv()})


REQUIRED_TIMER_KEYS = (
    "setup_seconds",
    "clone_seconds",
    "build_seconds",
    "parity_seconds",
    "dataload_seconds",
    "training_seconds",
    "validation_seconds",
    "checkpoint_seconds",
    "exchange_seconds",
    "upload_seconds",
    "upload_blocked_seconds",
    "final_upload_seconds",
    "other_seconds",
    "total_seconds",
    "validation_count",
    "checkpoint_count",
    "exchange_count",
    "upload_count",
    "upload_failure_count",
    "upload_skipped_count",
)


class CampaignTimersAndBudgetTest(unittest.TestCase):
    def timer_namespace(self):
        source = CAMPAIGN.read_text()
        namespace = {
            "statistics": statistics,
            "time": time,
            "T0": 0.0,
        }
        namespace["WALL_TIMER_COUNT_KEYS"] = module_value(
            source, "WALL_TIMER_COUNT_KEYS")
        exec(top_level_function(source, "initial_wall_timers"), namespace)
        namespace["WALL"] = namespace["initial_wall_timers"]()
        exec(top_level_function(source, "wall_timers_snapshot"), namespace)
        return namespace

    def test_timer_keys_present_and_accounting_closes(self):
        ns = self.timer_namespace()
        snapshot = ns["wall_timers_snapshot"](now=1000.0, t0=0.0)
        for key in REQUIRED_TIMER_KEYS:
            self.assertIn(key, snapshot, key)
        self.assertEqual(snapshot["total_seconds"], 1000.0)
        self.assertIsInstance(snapshot["validation_count"], int)
        wall = ns["WALL"]
        wall["setup_seconds"] = 10.0
        wall["build_seconds"] = 20.0
        wall["parity_seconds"] = 30.0
        wall["dataload_seconds"] = 40.0
        wall["training_seconds"] = 800.0
        wall["final_upload_seconds"] = 25.0
        wall["upload_count"] = 2
        snapshot = ns["wall_timers_snapshot"](now=1000.0, t0=0.0)
        self.assertEqual(snapshot["other_seconds"], 75.0)
        self.assertEqual(snapshot["upload_count"], 2)
        self.assertEqual(snapshot["validation_seconds_source"],
                         "not yet derived")

    def test_step_timers_attribute_checkpoint_exchange_and_validation(self):
        source = CAMPAIGN.read_text()
        ns = {"statistics": statistics}
        exec(top_level_function(source, "derive_step_wall_timers"), ns)
        rows = [
            {"total_ms": 26000.0, "ckpt_ms": 0.0, "exchange_ms": 0.0,
             "has_val": False},
            {"total_ms": 26000.0, "ckpt_ms": 0.0, "exchange_ms": 0.0,
             "has_val": False},
            {"total_ms": 41000.0, "ckpt_ms": 0.0, "exchange_ms": 0.0,
             "has_val": True},
            {"total_ms": 36700.0, "ckpt_ms": 10700.0, "exchange_ms": 0.0,
             "has_val": False},
            {"total_ms": 27000.0, "ckpt_ms": 0.0, "exchange_ms": 1000.0,
             "has_val": False},
            {"total_ms": 43000.0, "ckpt_ms": 10700.0, "exchange_ms": 1000.0,
             "has_val": True},
        ]
        derived = ns["derive_step_wall_timers"](rows)
        self.assertEqual(derived["step_baseline_ms"], 26000.0)
        self.assertEqual(derived["validation_seconds"], 20.3)
        self.assertEqual(derived["checkpoint_seconds"], 21.4)
        self.assertEqual(derived["exchange_seconds"], 2.0)
        self.assertEqual(derived["validation_count"], 2)
        self.assertEqual(derived["checkpoint_count"], 2)
        self.assertEqual(derived["exchange_count"], 2)
        self.assertIn("derived", derived["validation_seconds_source"])

    def test_budget_deadline_caps_training_before_total_budget(self):
        source = CAMPAIGN.read_text()
        defaults = {
            name: module_value(source, name, {"os": fake_os({})})
            for name in ("TOTAL_BUDGET_SEC", "EXPORT_RESERVE_SEC")
        }
        self.assertEqual(defaults["TOTAL_BUDGET_SEC"], 39600.0)
        self.assertEqual(defaults["EXPORT_RESERVE_SEC"], 900.0)
        ns = {}
        exec(top_level_function(source, "budget_deadline"), ns)
        deadline = ns["budget_deadline"](
            1000.0, defaults["TOTAL_BUDGET_SEC"], defaults["EXPORT_RESERVE_SEC"])
        self.assertEqual(deadline, 1000.0 + 38700.0)
        self.assertLessEqual(deadline, 1000.0 + defaults["TOTAL_BUDGET_SEC"])

    def test_new_upload_and_validation_knobs_have_expected_defaults(self):
        source = CAMPAIGN.read_text()
        defaults = {
            name: module_value(source, name, {"os": fake_os({})})
            for name in ("VAL_EVERY", "VAL_WINDOWS", "BACKGROUND_UPLOAD",
                         "UPLOAD_TIMEOUT_SEC")
        }
        self.assertEqual(defaults["VAL_EVERY"], 180)
        self.assertEqual(defaults["VAL_WINDOWS"], 16)
        self.assertEqual(defaults["BACKGROUND_UPLOAD"], 1)
        self.assertEqual(defaults["UPLOAD_TIMEOUT_SEC"], 1200.0)
        overridden = {
            name: module_value(source, name, {"os": fake_os({
                "VAL_EVERY": "90", "VAL_WINDOWS": "32",
                "BACKGROUND_UPLOAD": "0", "UPLOAD_TIMEOUT_SEC": "60",
            })})
            for name in ("VAL_EVERY", "VAL_WINDOWS", "BACKGROUND_UPLOAD",
                         "UPLOAD_TIMEOUT_SEC")
        }
        self.assertEqual(overridden, {
            "VAL_EVERY": 90, "VAL_WINDOWS": 32,
            "BACKGROUND_UPLOAD": 0, "UPLOAD_TIMEOUT_SEC": 60.0,
        })


class BackgroundUploadTest(unittest.TestCase):
    def setUp(self):
        parent = os.environ.get("TMPDIR")
        if parent is None and Path("/tmp/opencode").is_dir():
            parent = "/tmp/opencode"
        self.tmp = tempfile.TemporaryDirectory(dir=parent)
        self.root = Path(self.tmp.name)
        self.work = self.root / "work"
        self.work.mkdir()
        self.log_dir = self.work / "logs"
        self.log_dir.mkdir()
        self.fake_bin = self.root / "bin"
        self.fake_bin.mkdir()
        fake = self.fake_bin / "kaggle"
        fake.write_text(FAKE_KAGGLE)
        fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
        self.state_dir = self.root / "fake-state"
        self.state_dir.mkdir()
        (self.state_dir / "calls").touch()
        self.original_path = os.environ.get("PATH", "")
        self.original_user = os.environ.get("KAGGLE_USERNAME")
        self.original_key = os.environ.get("KAGGLE_KEY")
        os.environ["PATH"] = f"{self.fake_bin}:{self.original_path}"
        os.environ["KAGGLE_USERNAME"] = "u"
        os.environ["KAGGLE_KEY"] = "k"
        self.source = CAMPAIGN.read_text()

    def tearDown(self):
        os.environ["PATH"] = self.original_path
        for key, value in (("KAGGLE_USERNAME", self.original_user),
                           ("KAGGLE_KEY", self.original_key)):
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        self.tmp.cleanup()

    def stage_namespace(self):
        ckpt = self.work / "frs-s-pretrain-fullattn.ckpt"
        ckpt.write_bytes(b"FRTRAIN1 old checkpoint")
        summary = self.work / "frs-s-pretrain-fullattn-summary.json"
        summary.write_text("{}")
        ns = {
            "WORK": self.work,
            "CKPT": ckpt,
            "SUMMARY": summary,
            "CKPT_DATASET_SLUG": "owner/slug",
            "STATE": {"checkpoint_header": {"step": 7}, "resumed_from": 3},
            "Path": Path,
            "os": os,
            "shutil": shutil,
            "json": json,
        }
        exec(top_level_function(self.source, "stage_checkpoint_dataset"), ns)
        return ns

    def test_staged_checkpoint_survives_atomic_rename(self):
        ns = self.stage_namespace()
        dataset_dir, published, message = ns["stage_checkpoint_dataset"]()
        self.assertIn("step 7", message)
        self.assertEqual(published.read_bytes(), b"FRTRAIN1 old checkpoint")
        self.assertTrue(os.path.samefile(ns["CKPT"], published))
        # Simulate the trainer's atomic save: new temp file then rename over CKPT.
        tmp = self.work / ".new.ckpt"
        tmp.write_bytes(b"FRTRAIN1 new checkpoint")
        tmp.replace(ns["CKPT"])
        self.assertEqual(ns["CKPT"].read_bytes(), b"FRTRAIN1 new checkpoint")
        self.assertEqual(published.read_bytes(), b"FRTRAIN1 old checkpoint")
        # A second stage replaces the uploaded snapshot with the new inode.
        ns["stage_checkpoint_dataset"]()
        self.assertEqual(published.read_bytes(), b"FRTRAIN1 new checkpoint")

    def upload_namespace(self, fail_version=False, fail_create=False):
        if fail_version:
            (self.state_dir / "fail_version").touch()
        if fail_create:
            (self.state_dir / "fail_create").touch()
        ns = self.stage_namespace()
        logs = []
        writes = []
        ns.update({
            "LOG_DIR": self.log_dir,
            "ENV": {**os.environ, "FAKE_KAGGLE_STATE": str(self.state_dir)},
            "WALL": {
                "upload_seconds": 0.0,
                "upload_blocked_seconds": 0.0,
                "upload_count": 0,
                "upload_failure_count": 0,
                "upload_skipped_count": 0,
            },
            "UPLOAD_TIMEOUT_SEC": 1200.0,
            "_BG_UPLOAD": None,
            "log": logs.append,
            "write_state": lambda: writes.append(1),
            "maybe_publish_checkpoint": lambda: None,
            "subprocess": subprocess,
            "time": time,
        })
        ns["STATE"].update({
            "checkpoint_upload": None,
            "wall_timers": {},
        })
        for name in ("timed_publish_checkpoint", "stage_checkpoint_dataset",
                     "_spawn_background_phase", "_finish_background_upload",
                     "start_background_upload", "background_upload_poll",
                     "finish_background_upload"):
            exec(top_level_function(self.source, name), ns)
        return ns, logs, writes

    def run_upload_to_completion(self, ns, now=1000.0):
        started = ns["start_background_upload"](now)
        if started is None:
            deadline = time.time() + 10
            while ns["_BG_UPLOAD"] is not None and time.time() < deadline:
                result = ns["background_upload_poll"](time.time())
                if result is not None:
                    return result
                time.sleep(0.01)
            return ns["finish_background_upload"]()
        return started

    def test_background_upload_success_uses_staged_snapshot(self):
        ns, logs, _ = self.upload_namespace()
        upload = self.run_upload_to_completion(ns)
        self.assertIsNotNone(upload)
        self.assertTrue(upload["ok"], upload)
        self.assertEqual(upload["version_rc"], 0)
        self.assertEqual(upload["mode"], "background")
        self.assertEqual(ns["WALL"]["upload_count"], 1)
        self.assertEqual(ns["WALL"]["upload_failure_count"], 0)
        self.assertIsNone(ns["_BG_UPLOAD"])
        self.assertEqual(ns["STATE"]["checkpoint_upload"], upload)
        calls = (self.state_dir / "calls").read_text().splitlines()
        self.assertEqual(len(calls), 1)
        self.assertIn("datasets version", calls[0])
        self.assertIn("--delete-old-versions", calls[0])
        self.assertTrue(any("periodic upload started in background" in line
                            for line in logs))
        self.assertTrue(any("checkpoint published to Kaggle dataset" in line
                            for line in logs))

    def test_background_upload_failure_falls_back_and_is_counted(self):
        ns, logs, _ = self.upload_namespace(fail_version=True)
        upload = self.run_upload_to_completion(ns)
        self.assertIsNotNone(upload)
        self.assertTrue(upload["ok"], upload)
        self.assertEqual(upload["version_rc"], 1)
        self.assertEqual(upload["create_rc"], 0)
        calls = (self.state_dir / "calls").read_text().splitlines()
        self.assertEqual([call.split()[1] for call in calls],
                         ["version", "create"])

        shutil.rmtree(self.state_dir)
        self.state_dir.mkdir()
        (self.state_dir / "calls").touch()
        ns2, logs2, _ = self.upload_namespace(
            fail_version=True, fail_create=True)
        upload2 = self.run_upload_to_completion(ns2)
        self.assertFalse(upload2["ok"])
        self.assertEqual(upload2["version_rc"], 1)
        self.assertEqual(upload2["create_rc"], 1)
        self.assertEqual(ns2["WALL"]["upload_count"], 1)
        self.assertEqual(ns2["WALL"]["upload_failure_count"], 1)
        self.assertTrue(any(line.startswith("upload failed: datasets version")
                            for line in logs2))
        self.assertTrue(any(line.startswith("upload failed: datasets create")
                            for line in logs2))


if __name__ == "__main__":
    unittest.main(verbosity=2)
