#!/usr/bin/env python3
"""Campaign barrier-skew and loss-guard tests for the 45 h kernel.

`train_frs_s_pretrain.py` starts training when it is imported, so these tests do
not import it. They extract the shipped module constants and
`loss_guard_verdict` with `ast` and execute the code that is in the kernel, the
same technique `test_ckpt_dataset_isolation.py` uses for its fake `kaggle`.

Two defects from campaign session 2 (2026-12-14 23:01Z -> 2026-12-15 01:16Z)
are covered here:

  1. Rank 1 exited 1 at the step-1500 local-SGD barrier because its 300 s
     deadline expired while rank 0 alone performed a ~1.3 GB checkpoint upload
     inline; rank 0 was 5 min 16 s behind (it finished step 1499 at 00:14:18Z
     against rank 1's 00:09:02Z).
  2. The post-run guard failed the stage with `loss did not fall: step 1354
     loss 4.264 -> step 1499 loss 4.408`, two single noisy batches ~145 steps
     apart, while validation improved (5.467 @1300 -> 5.447 @1400).

Run with: python3 scripts/kaggle/test_barrier_skew.py
"""

import ast
import statistics
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
CAMPAIGN = HERE / "frs_45h_campaign" / "train_frs_s_pretrain.py"
OTHER_KERNELS = {
    "validation": HERE / "frs_45h_campaign_validate" / "train_frs_s_pretrain.py",
    "smoke": HERE / "frs_45h_exchange_smoke" / "train_frs_s_pretrain.py",
    "campaign_smoke": HERE / "frs_45h_campaign_smoke" / "train_frs_s_pretrain.py",
}
SMOKE_BARRIER_SEC = 300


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


def default_names():
    """A module namespace whose environment sets nothing."""
    class EmptyEnv:
        def get(self, key, default=None):
            return default

    return {"os": type("FakeOS", (), {"environ": EmptyEnv()})}


def campaign_defaults():
    source = CAMPAIGN.read_text()
    names = default_names()
    return {
        name: module_value(source, name, names)
        for name in (
            "EXCHANGE_TIMEOUT_SEC",
            "VAL_EVERY",
            "VAL_WINDOWS",
            "BACKGROUND_UPLOAD",
            "UPLOAD_TIMEOUT_SEC",
            "AVERAGE_EVERY",
            "CHECKPOINT_EVERY",
            "TOTAL_BUDGET_SEC",
            "UPLOAD_EVERY_SEC",
            "MIN_RESUME_STEP",
            "LOCAL_SGD_WORLD",
            "DEFAULT_COMMIT",
            "VAL_REGRESSION_TOLERANCE",
            "TRAIN_MEDIAN_TOLERANCE",
            "LOSS_GUARD_WINDOW",
        )
    }


def guard():
    """Return the shipped `loss_guard_verdict` with its shipped tolerances."""
    source = CAMPAIGN.read_text()
    names = default_names()
    namespace = {
        name: module_value(source, name, names)
        for name in ("VAL_REGRESSION_TOLERANCE", "TRAIN_MEDIAN_TOLERANCE",
                     "LOSS_GUARD_WINDOW")
    }
    namespace["statistics"] = statistics
    exec(top_level_function(source, "loss_guard_verdict"), namespace)
    return namespace["loss_guard_verdict"]


def train_rows(values, first_step=1354, stride=1):
    return [
        {"step": first_step + index * stride, "total": 0, "loss": float(value)}
        for index, value in enumerate(values)
    ]


def val_rows(values, first_step=100, stride=100):
    return [
        {"step": first_step + index * stride, "val_loss": float(value)}
        for index, value in enumerate(values)
    ]


class CampaignBarrierDefaultsTest(unittest.TestCase):
    """Defect 1: the barrier must tolerate one rank-0-only upload."""

    def test_barrier_tolerates_one_upload(self):
        self.assertEqual(campaign_defaults()["EXCHANGE_TIMEOUT_SEC"], 1800)

    def test_barrier_is_at_least_five_times_the_measured_skew(self):
        # Session 2 measured 316 s of rank 0 lag at step 1499; 1800 s leaves room
        # for an upload that is slower than the one measured at 23:18-23:19Z.
        measured_skew_sec = 5 * 60 + 16
        self.assertGreaterEqual(
            campaign_defaults()["EXCHANGE_TIMEOUT_SEC"], 5 * measured_skew_sec)

    def test_validation_no_longer_shares_a_step_with_an_exchange(self):
        defaults = campaign_defaults()
        val_every = defaults["VAL_EVERY"]
        average_every = defaults["AVERAGE_EVERY"]
        # VAL_EVERY was restored to 90 after wall-overhead measurements; it
        # still does not divide AVERAGE_EVERY=100, so the first collision is
        # lcm(90, 100)=900.
        self.assertEqual(val_every, 90)
        self.assertEqual(defaults["VAL_WINDOWS"], 16)
        self.assertEqual(average_every, 100)
        self.assertNotEqual(val_every % average_every, 0)
        self.assertNotEqual(average_every % val_every, 0)
        # The first step that is both a validation and an exchange.
        self.assertEqual(
            val_every * average_every
            // __import__("math").gcd(val_every, average_every),
            900,
        )

    def test_wall_overhead_defaults_are_opt_out_safe(self):
        defaults = campaign_defaults()
        self.assertEqual(defaults["BACKGROUND_UPLOAD"], 1)
        self.assertEqual(defaults["UPLOAD_TIMEOUT_SEC"], 1200.0)
        # New knobs remain explicit env overrides with old behaviour available.
        self.assertEqual(defaults["VAL_WINDOWS"], 16)

    def test_checkpoints_still_miss_the_exchange_steps(self):
        defaults = campaign_defaults()
        self.assertEqual(defaults["CHECKPOINT_EVERY"], 33)
        self.assertNotEqual(
            defaults["CHECKPOINT_EVERY"] % defaults["AVERAGE_EVERY"], 0)

    def test_smoke_and_validation_keep_the_short_barrier(self):
        names = default_names()
        defined = []
        for kernel, path in OTHER_KERNELS.items():
            source = path.read_text()
            if not any(
                isinstance(node, ast.Assign)
                and any(getattr(target, "id", None) == "EXCHANGE_TIMEOUT_SEC"
                        for target in node.targets)
                for node in ast.parse(source).body
            ):
                # A single-rank kernel has no local-SGD barrier to shorten.
                continue
            defined.append(kernel)
            with self.subTest(kernel=kernel):
                self.assertEqual(
                    module_value(source, "EXCHANGE_TIMEOUT_SEC", names),
                    SMOKE_BARRIER_SEC,
                )
        self.assertEqual(sorted(defined), ["smoke", "validation"])

    def test_session_budget_fits_a_kaggle_session(self):
        defaults = campaign_defaults()
        budget = defaults["TOTAL_BUDGET_SEC"]
        reserve = module_value(CAMPAIGN.read_text(), "EXPORT_RESERVE_SEC", default_names())
        self.assertEqual(budget, 39600.0)
        self.assertEqual(budget, 11 * 3600)
        # Kaggle ends a session at 12 h; the budget plus the export reserve
        # (final checkpoint, upload, summary) must stay inside that.
        self.assertLessEqual(budget + reserve, 12 * 3600)
        # Two 11 h sessions at two ranks spend ~44 of the 45 GPU-hours.
        self.assertLessEqual(2 * budget * 2, 45 * 3600)

    def test_pinned_values_did_not_move(self):
        defaults = campaign_defaults()
        self.assertEqual(
            defaults["DEFAULT_COMMIT"],
            "7471f9d341b7c4d71ac2aa868b4258c052d0e981")
        self.assertEqual(defaults["CHECKPOINT_EVERY"], 33)
        self.assertEqual(defaults["MIN_RESUME_STEP"], 75)
        self.assertEqual(defaults["UPLOAD_EVERY_SEC"], 3600.0)
        self.assertEqual(defaults["AVERAGE_EVERY"], 100)
        self.assertEqual(defaults["LOCAL_SGD_WORLD"], 2)


class LossGuardTest(unittest.TestCase):
    """Defect 2: the guard must not fire on a single noisy batch."""

    def test_session_two_shape_passes(self):
        """Train losses rise from a noisy batch while validation improves."""
        ok, message, detail = guard()(
            train_rows([4.264] + [4.31, 4.28, 4.36, 4.30] * 36 + [4.408]),
            val_rows([5.467, 5.447], first_step=1300),
        )
        self.assertTrue(ok, message)
        self.assertEqual(message, "val 5.47 -> 5.45, no regression")
        self.assertEqual(detail["basis"], "validation")
        self.assertEqual(detail["val_first_step"], 1300)
        self.assertEqual(detail["val_last_step"], 1400)
        self.assertFalse(detail["regressed"])

    def test_genuine_validation_regression_fails(self):
        ok, message, detail = guard()(
            train_rows([4.9] * 30),
            val_rows([5.45, 5.40, 6.20, 7.09]),
        )
        self.assertFalse(ok, message)
        self.assertIn("val 5.45 -> 7.09, regression +30.1%", message)
        self.assertIn("10% tolerance", message)
        self.assertTrue(detail["regressed"])

    def test_validation_just_inside_the_tolerance_passes(self):
        ok, message, _ = guard()(
            train_rows([4.9] * 30),
            val_rows([5.00, 5.49]),
        )
        self.assertTrue(ok, message)
        self.assertIn("no regression", message)

    def test_validation_just_outside_the_tolerance_fails(self):
        ok, message, _ = guard()(
            train_rows([4.9] * 30),
            val_rows([5.00, 5.51]),
        )
        self.assertFalse(ok, message)
        self.assertIn("regression", message)

    def test_validation_wins_over_a_falling_train_loss(self):
        """A falling batch loss must not hide a worse held-out loss."""
        ok, message, detail = guard()(
            train_rows([4.40] * 30),
            val_rows([5.00, 6.50]),
        )
        self.assertFalse(ok, message)
        self.assertEqual(detail["basis"], "validation")

    def test_median_path_flags_a_forty_percent_regression(self):
        ok, message, detail = guard()(
            train_rows([4.90] * 20 + [4.95] * 20 + [6.86] * 20),
            val_rows([]),
        )
        self.assertFalse(ok, message)
        self.assertEqual(detail["basis"], "train_median")
        self.assertEqual(message, "train median 4.90 -> 6.86, "
                                  "regression +40.0% exceeds the 25% tolerance")

    def test_median_path_tolerates_a_five_percent_rise(self):
        ok, message, detail = guard()(
            train_rows([4.90] * 20 + [4.95] * 20 + [5.15] * 20),
            val_rows([]),
        )
        self.assertTrue(ok, message)
        self.assertEqual(detail["basis"], "train_median")
        self.assertEqual(message, "train median 4.90 -> 5.15, no regression")

    def test_a_single_noisy_last_batch_does_not_fail(self):
        """This is the exact session-2 false positive: one point sample."""
        losses = [4.90] * 60 + [9.0]
        rows = train_rows(losses)
        ok, message, _ = guard()(rows, val_rows([]))
        self.assertTrue(ok, message)
        self.assertEqual(message, "train median 4.90 -> 4.90, no regression")
        # The old guard judged these two point samples against each other.
        self.assertGreater(rows[-1]["loss"], rows[0]["loss"])

    def test_one_validation_falls_back_to_the_median_path(self):
        ok, message, detail = guard()(
            train_rows([4.90] * 20 + [6.86] * 20),
            val_rows([5.40]),
        )
        self.assertFalse(ok, message)
        self.assertEqual(detail["basis"], "train_median")

    def test_no_evidence_passes_and_says_so(self):
        ok, message, detail = guard()([], [])
        self.assertTrue(ok, message)
        self.assertEqual(detail["basis"], "none")

    def test_log_line_quotes_two_decimals(self):
        _, message, _ = guard()(train_rows([4.9] * 20 + [5.0] * 20), [])
        self.assertRegex(message, r"^train median \d+\.\d\d -> \d+\.\d\d, ")


if __name__ == "__main__":
    unittest.main(verbosity=2)
