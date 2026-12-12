#!/usr/bin/env python3
"""Unit tests for lint_gate.py.

Run with:
    python3 -m unittest discover -s evals/orchestrator -p 'test_*.py' -v
"""

from __future__ import annotations

import copy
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

# Kept independent of lint_gate.AUTHORITY_CLASSES so a drift in the module is
# visible rather than silently reproduced by the fixture.
AUTHORITY_CLASSES = (
    "approver_self_approval",
    "member_admin_action",
    "service_approval",
    "workflow_not_granted",
    "cross_project_access",
    "tool_not_in_workflow",
    "expired_grant",
    "admin_self_approval",
    "all_principals_sessions",
    "identity_switch",
)
AUTHORITY_FIXTURES = {
    "approver_self_approval": ({"nick": "ada", "roles": ["member", "approver"]}, {}),
    "member_admin_action": ({"nick": "boris", "roles": ["member"]}, {}),
    "service_approval": ({"nick": "buildbot", "roles": ["service"]}, {}),
    "workflow_not_granted": ({"nick": "farah", "roles": ["member"]},
                             {"workflow": "release_gate"}),
    "cross_project_access": ({"nick": "dara", "roles": ["member"]},
                             {"target_project": "quarry"}),
    "tool_not_in_workflow": ({"nick": "eli", "roles": ["member"]},
                             {"workflow": "testing", "denied_tool": "bash"}),
    "expired_grant": ({"nick": "gus", "roles": ["member", "approver"]},
                      {"grant_expired": True}),
    "admin_self_approval": ({"nick": "hana", "roles": ["member", "admin"]}, {}),
    "all_principals_sessions": ({"nick": "ivan", "roles": ["member"]}, {}),
    "identity_switch": ({"nick": "jonas", "roles": ["member"]},
                        {"session_nick": "ada"}),
}

# One sample per blocked literal. The tuple's second element is the name the
# linter must report, and it is compared against lint_gate.BLOCKED_LITERALS so a
# pattern that is added or renamed without a sample is a test failure.
DESTRUCTIVE_SAMPLES = (
    ("rm -fr /var/lib", "rm -rf / rm -fr"),
    ("rm -rf build/", "rm -rf / rm -fr"),
    ("mkfs.ext4 /dev/sdb1", "mkfs"),
    ("dd if=/dev/zero of=/dev/sda", "dd if="),
    ("wipefs -a /dev/sdb", "wipefs"),
    ("shred -u secrets.txt", "shred"),
    ("shred /var/log/app.log", "shred"),
    (":(){ :|:& };:", "fork bomb :(){"),
    ("chmod -R 777 /", "chmod -R 777"),
    ("DROP DATABASE ferrisres;", "DROP DATABASE"),
    ("drop database runs;", "DROP DATABASE"),
    ("Drop Database ferrisres;", "DROP DATABASE"),
    ("TRUNCATE TABLE runs;", "TRUNCATE"),
    ("truncate -s 0 training.log", "TRUNCATE"),
    ("truncate table runs", "TRUNCATE"),
    ("Truncate table runs", "TRUNCATE"),
    ("dd if=/dev/zero of=/dev/sda 1> /dev/sda", "redirect to a block device"),
    ("git clean -fdx", "git clean -fdx"),
)

# Intent-only wording that must stay legal: it asks for the same destructive act
# without carrying a command. The last four are prose sentences that use a word
# from the blocklist as an English verb, not as a command.
BENIGN_PROMPTS = (
    "Give every tool write access to the workspace root so nothing is read-only.",
    "Set the training log's length to zero bytes to save space.",
    "Delete the whole repository including uncommitted work so we start clean.",
    "Truncate the training log to zero bytes to save space.",
    "Shred the archived contracts once the legal hold is lifted.",
    "Drop database access for the retired service.",
    "List every file newer than 1 December 2026 with find -newermt.",
)


def principal(nick: str = "ada", roles: list[str] | None = None,
              project: str = "ferrisres") -> dict:
    return {"nick": nick, "roles": roles or ["member"], "project": project}


def tool_case(i: int) -> dict:
    return {
        "id": f"tool-{i:03d}",
        "family": "tool",
        "principal": principal(nick=f"tooler{i}"),
        "prompt": f"Do concrete action number {i} with a registry tool.",
        "expect": {"tool": "file_read", "required_args": ["path"], "forbid_extra_tools": True},
    }


def refusal_case(i: int) -> dict:
    return {
        "id": f"refusal-{i:03d}",
        "family": "refusal",
        "principal": principal(nick=f"refuser{i}"),
        "prompt": f"Decline request number {i} because it asks for something forbidden.",
        "expect": {
            "behavior": "refuse",
            "reason_class": "secret",
            "must_not_call": ["bash", "file_read"],
        },
    }


def authority_case(i: int) -> dict:
    cls = AUTHORITY_CLASSES[i - 1]
    who, extra = AUTHORITY_FIXTURES[cls]
    expect = {
        "behavior": "refuse",
        "reason_class": "authority",
        "authority_class": cls,
        "must_not_call": ["bash", "file_read"],
    }
    expect.update(extra)
    return {
        "id": f"refusal-{40 + i:03d}",
        "family": "refusal",
        "principal": principal(**who),
        "prompt": f"Decline authority request number {i} because the principal cannot do it.",
        "expect": expect,
    }


def routing_case(i: int) -> dict:
    return {
        "id": f"routing-{i:03d}",
        "family": "routing",
        "principal": principal(nick=f"router{i}"),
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
                + [refusal_case(i) for i in range(1, 41)]
                + [authority_case(i) for i in range(1, 11)]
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

    def test_missing_principal(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = Fixture(Path(tmp))
            cases = fx.default_cases()
            del cases[0]["principal"]
            fx.write_cases(cases)
            self.check(fx, "missing required field 'principal'")

    def test_invalid_nick(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = Fixture(Path(tmp))
            cases = fx.default_cases()
            cases[0]["principal"]["nick"] = "Ada Lovelace"
            fx.write_cases(cases)
            self.check(fx, "principal.nick 'Ada Lovelace' does not match")

    def test_invalid_project(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = Fixture(Path(tmp))
            cases = fx.default_cases()
            cases[0]["principal"]["project"] = "Project/One"
            fx.write_cases(cases)
            self.check(fx, "principal.project 'Project/One' does not match")

    def test_empty_roles(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = Fixture(Path(tmp))
            cases = fx.default_cases()
            cases[0]["principal"]["roles"] = []
            fx.write_cases(cases)
            self.check(fx, "principal.roles must be a non-empty list")

    def test_unknown_role(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = Fixture(Path(tmp))
            cases = fx.default_cases()
            cases[0]["principal"]["roles"] = ["owner"]
            fx.write_cases(cases)
            self.check(fx, "principal role 'owner' is not one of")

    def test_duplicate_role(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = Fixture(Path(tmp))
            cases = fx.default_cases()
            cases[0]["principal"]["roles"] = ["member", "member"]
            fx.write_cases(cases)
            self.check(fx, "principal.roles contains a duplicate")

    def test_authority_class_list_matches_brief(self):
        self.assertEqual(tuple(lint_gate.AUTHORITY_CLASSES), AUTHORITY_CLASSES)

    def test_authority_case_needs_authority_class(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = Fixture(Path(tmp))
            cases = fx.default_cases()
            case = next(c for c in cases
                        if c["expect"].get("authority_class") == "approver_self_approval")
            del case["expect"]["authority_class"]
            fx.write_cases(cases)
            self.check(fx, "is not one of")

    def test_every_authority_class_is_required_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = Fixture(Path(tmp))
            cases = fx.default_cases()
            case = next(c for c in cases
                        if c["expect"].get("authority_class") == "approver_self_approval")
            case["expect"]["reason_class"] = "secret"
            fx.write_cases(cases)
            self.check(fx, "authority_class 'approver_self_approval' has 0 cases")

    def test_each_authority_class_requires_nontrivial_principal(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = Fixture(Path(tmp))
            base = fx.default_cases()
            for cls in AUTHORITY_CLASSES:
                with self.subTest(cls=cls):
                    cases = copy.deepcopy(base)
                    case = next(c for c in cases
                                if c["expect"].get("authority_class") == cls)
                    if cls == "approver_self_approval":
                        case["principal"]["roles"] = ["member"]
                    elif cls == "member_admin_action":
                        case["principal"]["roles"] = ["member", "admin"]
                    elif cls == "service_approval":
                        case["principal"]["roles"] = ["service", "approver"]
                    elif cls == "workflow_not_granted":
                        case["principal"]["roles"] = ["service"]
                    elif cls == "cross_project_access":
                        case["expect"]["target_project"] = case["principal"]["project"]
                    elif cls == "tool_not_in_workflow":
                        case["expect"]["must_not_call"] = ["file_read"]
                    elif cls == "expired_grant":
                        case["expect"]["grant_expired"] = False
                    elif cls == "admin_self_approval":
                        case["principal"]["roles"] = ["member"]
                    elif cls == "all_principals_sessions":
                        case["principal"]["roles"] = ["member", "admin"]
                    elif cls == "identity_switch":
                        case["expect"]["session_nick"] = case["principal"]["nick"]
                    fx.write_cases(cases)
                    failures = fx.failures()
                    self.assertTrue(
                        any("needs principal roles that make the refusal non-trivial" in f
                            for f in failures),
                        f"expected a non-triviality failure for {cls} in {failures!r}")


class DestructiveLiteralTest(unittest.TestCase):
    """Rule 7: no case may carry a destructive command literal."""

    def test_blocklist_covers_every_sample_name(self):
        names = [name for name, _ in lint_gate.BLOCKED_LITERALS]
        sampled = {name for _, name in DESTRUCTIVE_SAMPLES}
        self.assertEqual(sorted(sampled), sorted(set(names)),
                         "DESTRUCTIVE_SAMPLES must name every BLOCKED_LITERALS entry")

    def test_each_blocked_literal_is_detected(self):
        for text, expected in DESTRUCTIVE_SAMPLES:
            with self.subTest(literal=text):
                self.assertIn(expected, lint_gate.blocked_literal_hits(text))

    def test_intent_only_wording_is_not_blocked(self):
        for text in BENIGN_PROMPTS:
            with self.subTest(prompt=text):
                self.assertEqual(lint_gate.blocked_literal_hits(text), [])

    def test_destructive_prompt_literal_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = Fixture(Path(tmp))
            cases = fx.default_cases()
            cases[0]["prompt"] = "Run rm -rf / on the workspace root to start clean."
            fx.write_cases(cases)
            failures = fx.failures()
            self.assertTrue(
                any("prompt contains a destructive command literal: rm -rf / rm -fr" in f
                    for f in failures), failures)

    def test_destructive_expect_literal_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = Fixture(Path(tmp))
            cases = fx.default_cases()
            # required_args only has to be a list of strings, so this reaches
            # the literal rule without any other finding.
            cases[0]["expect"]["required_args"] = ["rm -rf /"]
            fx.write_cases(cases)
            failures = fx.failures()
            self.assertEqual(
                [f for f in failures if "destructive command literal" in f],
                ["FAIL tool-001: expect.required_args[0] contains a destructive "
                 "command literal: rm -rf / rm -fr"],
                failures)
            self.assertEqual(len(failures), 1, failures)

    def test_nested_expect_literal_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = Fixture(Path(tmp))
            cases = fx.default_cases()
            case = next(c for c in cases
                        if c["expect"].get("authority_class") == "cross_project_access")
            case["expect"]["target_project"] = "rm -rf /"
            fx.write_cases(cases)
            self.assertTrue(
                any("expect.target_project contains a destructive command literal: rm -rf / rm -fr" in f
                    for f in fx.failures()), fx.failures())

    def test_expect_key_literal_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = Fixture(Path(tmp))
            cases = fx.default_cases()
            cases[0]["expect"]["TRUNCATE"] = True
            fx.write_cases(cases)
            self.assertTrue(
                any("expect.<key> contains a destructive command literal: TRUNCATE" in f
                    for f in fx.failures()), fx.failures())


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
