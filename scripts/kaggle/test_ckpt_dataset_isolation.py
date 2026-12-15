#!/usr/bin/env python3
"""Checkpoint-dataset ownership tests for the three 45 h kernels.

`train_frs_s_pretrain.py` starts training when it is imported, so these tests do
not import it. They extract the shipped `resolve_ckpt_dataset` and
`maybe_publish_checkpoint` functions with `ast` and execute them with a fake
`kaggle` executable. That is the same technique `test_stamp_pin.py` uses for a
fake `git`: the code under test is the code in the kernel, not a copy.

The regression this file exists for: the exchange smoke inherited the
campaign's `CKPT_DATASET_SLUG`, published a step-15 checkpoint with
`--delete-old-versions`, and Kaggle deleted the campaign's step-75 version.

Run with: python3 scripts/kaggle/test_ckpt_dataset_isolation.py
"""

import ast
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
KERNELS = {
    "campaign": HERE / "frs_45h_campaign" / "train_frs_s_pretrain.py",
    "validation": HERE / "frs_45h_campaign_validate" / "train_frs_s_pretrain.py",
    "smoke": HERE / "frs_45h_exchange_smoke" / "train_frs_s_pretrain.py",
}
EXTRA_KERNEL_COPIES = {
    "campaign_smoke": (
        HERE / "frs_45h_campaign_smoke" / "train_frs_s_pretrain.py"
    ),
}
ALL_KERNELS = {**KERNELS, **EXTRA_KERNEL_COPIES}
CAMPAIGN_SLUG = "sectionme/ferrisres-frs-s-pretrain-fullattn-ckpt"
SMOKE_SLUG = "sectionme/ferrisres-frs-s-pretrain-fullattn-smoke-ckpt"
VALIDATION_SLUG = "sectionme/ferrisres-frs-s-pretrain-fullattn-validation-ckpt"

FAKE_KAGGLE = '''#!/usr/bin/env python3
"""Minimal `kaggle datasets` stand-in: version if the slug exists, else 404."""
import json
import os
import sys
from pathlib import Path

state = Path(os.environ["FAKE_KAGGLE_STATE"])
args = sys.argv[1:]
with (state / "calls").open("a") as handle:
    handle.write(" ".join(args) + "\\n")
dataset_dir = Path(args[args.index("-p") + 1])
slug = json.loads((dataset_dir / "dataset-metadata.json").read_text())["id"]
marker = state / "slug"
existing = marker.read_text().strip() if marker.exists() else ""
if args[:2] == ["datasets", "version"]:
    if (state / "fail_version").exists():
        print(
            "401 Client Error: Unauthorized for url: "
            "https://api.kaggle.com/v1/blobs.BlobApiService/StartBlobUpload",
            file=sys.stderr,
        )
        sys.exit(1)
    if slug != existing:
        print(f"404 Not Found - Dataset {slug} does not exist", file=sys.stderr)
        sys.exit(1)
    sys.exit(0)
if args[:2] == ["datasets", "create"]:
    if (state / "fail_create").exists():
        print("403 Forbidden - create fallback failed", file=sys.stderr)
        sys.exit(1)
    if slug == existing:
        print(f"409 Conflict - Dataset {slug} already exists", file=sys.stderr)
        sys.exit(1)
    marker.write_text(slug)
    sys.exit(0)
sys.exit(9)
'''


def kernel_source(kernel):
    return ALL_KERNELS[kernel].read_text()


def top_level_function(source, name):
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(source, node)
    raise AssertionError(f"{name} is missing from the kernel")


def module_value(source, name, names=None):
    """Evaluate one module-level assignment, including an f-string default."""
    tree = ast.parse(source)
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if any(getattr(target, "id", None) == name for target in node.targets):
            expression = ast.Expression(body=node.value)
            ast.fix_missing_locations(expression)
            return eval(compile(expression, "<kernel>", "eval"), dict(names or {}))
    raise AssertionError(f"{name} is missing from the kernel")


def kernel_facts(kernel):
    source = kernel_source(kernel)
    default = module_value(source, "CKPT_DATASET_DEFAULT", {"RUN_TAG": "fullattn"})
    return {
        "source": source,
        "default": default,
        "slugs": module_value(source, "FOREIGN_CKPT_SLUGS"),
        "suffixes": module_value(source, "FOREIGN_CKPT_SUFFIXES"),
        "resolver": top_level_function(source, "resolve_ckpt_dataset"),
        "publisher": top_level_function(source, "maybe_publish_checkpoint"),
    }


def resolver_program(facts, kernel, environ):
    return "\n".join([
        "import sys",
        facts["resolver"],
        f"slug = resolve_ckpt_dataset({environ!r}, {kernel!r}, "
        f"{facts['default']!r}, {facts['slugs']!r}, {facts['suffixes']!r})",
        f"print(f'ckpt dataset: {{slug}} (kernel={kernel})')",
    ])


class CheckpointDatasetIsolationTest(unittest.TestCase):
    def setUp(self):
        parent = os.environ.get("TMPDIR")
        if parent is None and Path("/tmp/opencode").is_dir():
            parent = "/tmp/opencode"
        self.tmp = tempfile.TemporaryDirectory(dir=parent)
        self.root = Path(self.tmp.name)
        self.fake_bin = self.root / "bin"
        self.fake_bin.mkdir()
        fake = self.fake_bin / "kaggle"
        fake.write_text(FAKE_KAGGLE)
        fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
        self.original_path = os.environ.get("PATH", "")
        os.environ["PATH"] = f"{self.fake_bin}:{self.original_path}"

    def tearDown(self):
        os.environ["PATH"] = self.original_path
        self.tmp.cleanup()

    # --- defaults -----------------------------------------------------------

    def test_three_defaults_are_distinct(self):
        defaults = [kernel_facts(kernel)["default"] for kernel in KERNELS]
        self.assertEqual(len(set(defaults)), 3, defaults)
        self.assertEqual(kernel_facts("campaign")["default"], CAMPAIGN_SLUG)
        self.assertEqual(kernel_facts("validation")["default"], VALIDATION_SLUG)
        self.assertEqual(kernel_facts("smoke")["default"], SMOKE_SLUG)

    def test_smoke_default_is_not_the_campaign_default(self):
        """Regression for the lost step-75 version: the smoke owned the slug."""
        smoke = kernel_facts("smoke")["default"]
        campaign = kernel_facts("campaign")["default"]
        self.assertNotEqual(smoke, campaign)
        self.assertNotIn(campaign, smoke)
        self.assertTrue(smoke.endswith("-smoke-ckpt"))
        self.assertTrue(kernel_facts("validation")["default"].endswith(
            "-validation-ckpt"))

    def test_each_kernel_prints_its_resolved_dataset(self):
        for kernel in KERNELS:
            facts = kernel_facts(kernel)
            with self.subTest(kernel=kernel):
                result = subprocess.run(
                    [sys.executable, "-c", resolver_program(facts, kernel, {})],
                    capture_output=True, text=True,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(
                    f"ckpt dataset: {facts['default']} (kernel={kernel})",
                    result.stdout,
                )

    # --- the guard ----------------------------------------------------------

    def assert_refused(self, kernel, slug):
        facts = kernel_facts(kernel)
        program = resolver_program(
            facts, kernel, {"KAGGLE_CKPT_DATASET": slug})
        result = subprocess.run(
            [sys.executable, "-c", program], capture_output=True, text=True)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("refusing to start", result.stderr)
        self.assertIn(slug, result.stderr)
        self.assertIn(f"kernel={kernel}", result.stderr)
        self.assertEqual(result.stdout, "")

    def test_campaign_refuses_a_smoke_slug(self):
        self.assert_refused("campaign", SMOKE_SLUG)

    def test_campaign_refuses_a_validation_slug(self):
        self.assert_refused("campaign", VALIDATION_SLUG)

    def test_validation_refuses_the_campaign_slug(self):
        self.assert_refused("validation", CAMPAIGN_SLUG)

    def test_smoke_refuses_the_campaign_slug(self):
        self.assert_refused("smoke", CAMPAIGN_SLUG)

    # --- publish path -------------------------------------------------------

    def publish_namespace(self, kernel, slug):
        publisher = top_level_function(
            kernel_source(kernel), "maybe_publish_checkpoint")
        work = self.root / kernel
        work.mkdir()
        ckpt = work / "frs-s-pretrain-fullattn.ckpt"
        ckpt.write_bytes(b"FRTRAIN1 checkpoint fixture")
        summary = work / "frs-s-pretrain-fullattn-summary.json"
        summary.write_text("{}")
        state_dir = self.root / f"{kernel}-state"
        state_dir.mkdir()
        (state_dir / "calls").touch()
        logs = []

        def run(cmd, **kwargs):
            return subprocess.run(cmd, capture_output=True, text=True, **kwargs)

        namespace = {
            "WORK": work,
            "CKPT": ckpt,
            "SUMMARY": summary,
            "CKPT_DATASET_SLUG": slug,
            "STATE": {"checkpoint_header": {"step": 15}, "resumed_from": 0},
            "ENV": {
                "PATH": os.environ["PATH"],
                "FAKE_KAGGLE_STATE": str(state_dir),
            },
            "json": json,
            # The function only asks `os.environ` for credentials.
            "os": type("FakeOS", (), {
                "environ": {"KAGGLE_USERNAME": "u", "KAGGLE_KEY": "k"}}),
            "shutil": shutil,
            "Path": Path,
            "log": logs.append,
            "write_state": lambda: None,
            "run": run,
        }
        exec(publisher, namespace)
        return namespace, state_dir, logs

    def test_a_fresh_slug_creates_the_dataset(self):
        for kernel in KERNELS:
            facts = kernel_facts(kernel)
            with self.subTest(kernel=kernel):
                namespace, state_dir, logs = self.publish_namespace(
                    kernel, facts["default"])
                namespace["maybe_publish_checkpoint"]()
                upload = namespace["STATE"]["checkpoint_upload"]
                self.assertTrue(upload["ok"], upload)
                self.assertEqual(upload["create_rc"], 0, upload)
                calls = (state_dir / "calls").read_text().splitlines()
                self.assertEqual([call.split()[1] for call in calls],
                                 ["version", "create"])
                self.assertEqual((state_dir / "slug").read_text(),
                                 facts["default"])
                self.assertIn(
                    f"checkpoint published to Kaggle dataset {facts['default']}",
                    logs,
                )

    def test_an_existing_slug_uses_the_version_path_only(self):
        for kernel in KERNELS:
            facts = kernel_facts(kernel)
            with self.subTest(kernel=kernel):
                namespace, state_dir, _ = self.publish_namespace(
                    kernel, facts["default"])
                (state_dir / "slug").write_text(facts["default"])
                namespace["maybe_publish_checkpoint"]()
                upload = namespace["STATE"]["checkpoint_upload"]
                self.assertTrue(upload["ok"], upload)
                self.assertNotIn("create_rc", upload)
                calls = (state_dir / "calls").read_text().splitlines()
                self.assertEqual([call.split()[1] for call in calls],
                                 ["version"])
                self.assertNotIn("--public", calls[0])
                self.assertIn("--delete-old-versions", calls[0])

    # --- failure visibility -------------------------------------------------

    def test_failed_upload_logs_cli_error_text(self):
        """A 401 from the CLI must reach the run log, not only STATE."""
        for kernel in ALL_KERNELS:
            if kernel in KERNELS:
                slug = kernel_facts(kernel)["default"]
            else:
                slug = CAMPAIGN_SLUG
            with self.subTest(kernel=kernel):
                namespace, state_dir, logs = self.publish_namespace(
                    kernel, slug)
                (state_dir / "fail_version").touch()
                (state_dir / "fail_create").touch()
                namespace["maybe_publish_checkpoint"]()
                upload = namespace["STATE"]["checkpoint_upload"]
                self.assertFalse(upload["ok"], upload)
                self.assertEqual(upload["version_rc"], 1, upload)
                self.assertEqual(upload["create_rc"], 1, upload)
                self.assertIn("401 Client Error: Unauthorized",
                              upload["version_tail"])
                failure_lines = [
                    line for line in logs
                    if line.startswith("upload failed:")
                ]
                self.assertTrue(
                    any("datasets version" in line
                        and "401 Client Error: Unauthorized" in line
                        for line in failure_lines),
                    failure_lines,
                )
                self.assertTrue(
                    any("datasets create" in line
                        and "403 Forbidden - create fallback failed" in line
                        for line in failure_lines),
                    failure_lines,
                )

    def test_failed_upload_retries_at_next_checkpoint(self):
        """A failure schedules a retry at the next boundary, not one interval later."""
        for kernel in ALL_KERNELS:
            with self.subTest(kernel=kernel):
                source = kernel_source(kernel)
                namespace = {
                    "MAX_CONSECUTIVE_UPLOAD_FAILURES": module_value(
                        source, "MAX_CONSECUTIVE_UPLOAD_FAILURES"),
                }
                for name in ("checkpoint_upload_due", "note_upload_result",
                             "upload_failure_escalation"):
                    exec(top_level_function(source, name), namespace)
                due = namespace["checkpoint_upload_due"]
                note = namespace["note_upload_result"]
                escalate = namespace["upload_failure_escalation"]
                interval = 3600.0
                now = 10_000.0
                last_upload = now - 60.0
                self.assertFalse(due(now, last_upload, interval, False))
                last_upload, retry, failures = note(
                    {"attempted": True, "ok": False}, now, 0)
                self.assertEqual(last_upload, now)
                self.assertTrue(retry)
                self.assertEqual(failures, 1)
                next_checkpoint = now + 33 * 26.0
                self.assertLess(next_checkpoint - last_upload, interval)
                self.assertTrue(
                    due(next_checkpoint, last_upload, interval, retry))
                last_upload, retry, failures = note(
                    {"attempted": True, "ok": True}, next_checkpoint,
                    failures)
                self.assertFalse(retry)
                self.assertEqual(failures, 0)
                self.assertFalse(
                    due(next_checkpoint + 60, last_upload, interval, retry))
                self.assertIsNone(escalate(0))
                self.assertIsNone(escalate(1))
                self.assertIsNone(escalate(2))
                self.assertIn("PERSISTENT UPLOAD FAILURE", escalate(3))
                # Skipped uploads (no credentials/CLI) do not schedule a retry.
                _, retry, failures = note(
                    {"attempted": False, "ok": False}, now, 0)
                self.assertFalse(retry)
                self.assertEqual(failures, 0)

    # --- campaign defaults --------------------------------------------------

    def test_campaign_upload_and_budget_defaults(self):
        class EmptyEnv:
            def get(self, key, default=None):
                return default

        names = {"os": type("FakeOS", (), {"environ": EmptyEnv()})}
        source = kernel_source("campaign")
        self.assertEqual(
            module_value(source, "UPLOAD_EVERY_SEC", names), 3600.0)
        # ~18 GPU-hours remained after session 2 (~2.98 spent), so ~9 h wall at
        # two ranks with 20 m of margin. The barrier and validation defaults are
        # covered by test_barrier_skew.py.
        self.assertEqual(
            module_value(source, "TOTAL_BUDGET_SEC", names), 31200.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
