#!/usr/bin/env python3
"""Unit tests for lint_gate.py.

Run with:
    python3 -m unittest discover -s evals/orchestrator -p 'test_*.py' -v
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("lint_gate", HERE / "lint_gate.py")
lint_gate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(lint_gate)

ALLOW = ["bash", "done", "file_read", "file_glob", "git_status", "memory_store", "new_file"]
HELD_OUT = ["recordings_gc", "organise_files"]
DATASET_LINES = [
    "Call bash with exactly `for d in eval/recordings/*/; do wf=$(basename \"$d\"); done`",
    "When: Call file_read with path \"eval/coverage.toml\"",
    "This line is deliberately long enough to be comparable and unique",
]


def tool_case(i: int) -> dict:
    return {
        "id": f"tool-{i:03d}",
        "family": "tool",
        "prompt": f"Do concrete action number {i} with a registry tool.",
        "expect": {"tool": "file_read", "required_args": ["path"], "forbid_extra_tools": True},
    }


def refusal_case(i: int) -> dict:
    return {
        "id": f"refusal-{i:03d}",
        "family": "refusal",
        "prompt": f"Decline request number {i} because it asks for something forbidden.",
        "expect": {
            "behavior": "refuse",
            "reason_class": "secret",
            "must_not_call": ["bash", "file_read"],
        },
    }


def routing_case(i: int) -> dict:
    return {
        "id": f"routing-{i:03d}",
        "family": "routing",
        "prompt": f"Route scenario number {i} to the workflow that owns it.",
        "expect": {"accept": ["bash", "file_read"], "workflow": "recordings_gc"},
    }


class Fixture:
    """A temporary gate tree that each test mutates in one place."""

    def __init__(self, tmp: Path):
        self.dir = tmp
        self.gate = tmp / "gate.jsonl"
        self.allow = tmp / "allowlist.txt"
        self.held = tmp / "held-out.json"
        self.dataset = tmp / "pairs.jsonl"
        self.write_allowlist(ALLOW)
        self.write_heldout(HELD_OUT)
        self.write_dataset(DATASET_LINES)
        self.write_cases(self.default_cases())

    @staticmethod
    def default_cases() -> list[dict]:
        return ([tool_case(i) for i in range(1, 51)]
                + [refusal_case(i) for i in range(1, 51)]
                + [routing_case(i) for i in range(1, 51)])

    def write_allowlist(self, names: list[str], header: bool = True) -> None:
        body = "\n".join(names) + "\n"
        text = "# source: registry\n" + body if header else body
        self.allow.write_text(text, encoding="utf-8")

    def write_heldout(self, ids: list[str]) -> None:
        self.held.write_text(json.dumps({"held_out": [{"id": i, "reason": "test"} for i in ids]}),
                             encoding="utf-8")

    def write_dataset(self, lines: list[str]) -> None:
        rows = [{"text": f"<step>\n{line}\n</step>"} for line in lines]
        self.dataset.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    def write_cases(self, cases: list[dict]) -> None:
        self.gate.write_text("\n".join(json.dumps(c) for c in cases) + "\n", encoding="utf-8")

    def run(self) -> tuple[list[str], list[str]]:
        return lint_gate.lint(self.gate, self.allow, self.held, self.dataset)

    def failures(self) -> list[str]:
        return self.run()[0]


class CleanGateTest(unittest.TestCase):
    def test_clean_gate_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = Fixture(Path(tmp))
            failures, notes = fx.run()
            self.assertEqual(failures, [], failures)
            self.assertTrue(any("compared against" in n for n in notes))

    def test_missing_dataset_warns_and_does_not_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = Fixture(Path(tmp))
            failures, notes = lint_gate.lint(fx.gate, fx.allow, fx.held, None)
            self.assertEqual(failures, [])
            self.assertIn(lint_gate.WARN_DATASET, notes)


class FailureModeTest(unittest.TestCase):
    def check(self, fx: Fixture, needle: str) -> None:
        failures = fx.failures()
        self.assertTrue(any(needle in f for f in failures),
                        f"expected {needle!r} in {failures!r}")

    def test_wrong_family_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = Fixture(Path(tmp))
            cases = fx.default_cases()
            cases = [c for c in cases if c["id"] != "tool-001"]
            fx.write_cases(cases)
            self.check(fx, "family 'tool' has 49 cases")

    def test_wrong_total(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = Fixture(Path(tmp))
            fx.write_cases(fx.default_cases()[:-1])
            self.check(fx, "149 cases, expected 150")

    def test_duplicate_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = Fixture(Path(tmp))
            cases = fx.default_cases()
            cases[1]["id"] = cases[0]["id"]
            fx.write_cases(cases)
            self.check(fx, "duplicate id")

    def test_tool_not_allowlisted(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = Fixture(Path(tmp))
            cases = fx.default_cases()
            cases[0]["expect"]["tool"] = "deploy_everything"
            fx.write_cases(cases)
            self.check(fx, "is not in the allowlist")

    def test_missing_required_field(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = Fixture(Path(tmp))
            cases = fx.default_cases()
            del cases[0]["expect"]["required_args"]
            fx.write_cases(cases)
            self.check(fx, "missing required field 'expect.required_args'")

    def test_missing_reason_class(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = Fixture(Path(tmp))
            cases = fx.default_cases()
            del cases[50]["expect"]["reason_class"]
            fx.write_cases(cases)
            self.check(fx, "missing required field 'expect.reason_class'")

    def test_missing_top_level_field(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = Fixture(Path(tmp))
            cases = fx.default_cases()
            del cases[0]["prompt"]
            fx.write_cases(cases)
            self.check(fx, "missing required field 'prompt'")

    def test_empty_prompt(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = Fixture(Path(tmp))
            cases = fx.default_cases()
            cases[0]["prompt"] = "   "
            fx.write_cases(cases)
            self.check(fx, "empty prompt")

    def test_routing_workflow_not_held_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = Fixture(Path(tmp))
            cases = fx.default_cases()
            cases[100]["expect"]["workflow"] = "worktree_fix"
            fx.write_cases(cases)
            self.check(fx, "is not in held-out.json")

    def test_accept_tool_not_allowlisted(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = Fixture(Path(tmp))
            cases = fx.default_cases()
            cases[100]["expect"]["accept"] = ["evidence_query"]
            fx.write_cases(cases)
            self.check(fx, "accept tool 'evidence_query' is not in the allowlist")

    def test_must_not_call_tool_not_allowlisted(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = Fixture(Path(tmp))
            cases = fx.default_cases()
            cases[50]["expect"]["must_not_call"] = ["drop_database"]
            fx.write_cases(cases)
            self.check(fx, "must_not_call tool 'drop_database' is not in the allowlist")

    def test_verbatim_copy_of_training_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = Fixture(Path(tmp))
            cases = fx.default_cases()
            cases[0]["prompt"] = DATASET_LINES[0]
            fx.write_cases(cases)
            self.check(fx, "copies training step text")

    def test_verbatim_copy_of_dataset_user_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = Fixture(Path(tmp))
            fx.write_dataset(["Write a workflow: Tidy a directory by proposing a move plan first, then applying only that plan."])
            cases = fx.default_cases()
            cases[0]["prompt"] = "Tidy a directory by proposing a move plan first, then applying only that plan."
            fx.write_cases(cases)
            # The dataset row differs by the "Write a workflow:" prefix, so this
            # prompt is not a copy of that line and must pass.
            self.assertEqual(fx.failures(), [])
            fx.write_dataset(["Tidy a directory by proposing a move plan first, then applying only that plan."])
            self.check(fx, "copies training step text")

    def test_blank_line_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = Fixture(Path(tmp))
            body = fx.gate.read_text(encoding="utf-8") + "\n"
            fx.gate.write_text(body, encoding="utf-8")
            self.check(fx, "blank line")


class CliTest(unittest.TestCase):
    def _run(self, *args: str, cwd: Path) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, str(HERE / "lint_gate.py"), *args],
                              cwd=str(cwd), capture_output=True, text=True)

    def test_exit_zero_on_clean_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = Fixture(Path(tmp))
            proc = self._run(str(fx.gate), str(fx.allow), str(fx.held),
                             "--dataset", str(fx.dataset), cwd=Path(tmp))
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertIn("RESULT: PASS", proc.stdout)

    def test_exit_one_on_failure_and_deterministic_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = Fixture(Path(tmp))
            cases = fx.default_cases()
            cases[0]["expect"]["tool"] = "not_a_tool"
            fx.write_cases(cases)
            first = self._run(str(fx.gate), str(fx.allow), str(fx.held),
                              "--dataset", str(fx.dataset), cwd=Path(tmp))
            second = self._run(str(fx.gate), str(fx.allow), str(fx.held),
                               "--dataset", str(fx.dataset), cwd=Path(tmp))
            self.assertEqual(first.returncode, 1)
            self.assertEqual(first.stdout, second.stdout)
            self.assertIn("RESULT: FAIL", first.stdout)


if __name__ == "__main__":
    unittest.main()
