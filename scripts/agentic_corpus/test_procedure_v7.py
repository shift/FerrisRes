"""Tests for the procedure v7 transform.

Run from the repository root:

    python3 -m unittest scripts/agentic_corpus/test_procedure_v7.py -v

The fast tests use a synthetic v6 file with the same shape and counts as the
shipped one. The real-input test runs only when the downloaded v6 and the
108-row training split are present under ``.work/``; it asserts the exact
2,368-row total and the inherited duplicate count.
"""

from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

import build_procedure_v7 as v7  # noqa: E402
import selfware  # noqa: E402

V6 = REPO / ".work" / "v6" / "agentic_procedure.jsonl"
TRAINING = REPO / ".work" / "workflow_pairs.train.jsonl"
HELD_OUT = REPO / ".work" / "held-out.json"


def render_row(prompt: str, answer: str, identity: str = "alice!member@ferrisres") -> str:
    return (
        "<system>\nferrisres!service@ferrisres>\n</system>\n"
        f"<user>\n{identity}> {prompt}\n</user>\n"
        f"<step>\n{answer}\n</step>\n<done>\n"
    )


def synthetic_v6() -> list[dict]:
    rows = []
    for index in range(v7.EXPECTED_AUTHORING_ROWS):
        rows.append({"text": render_row(
            f"Author workflow {index}.",
            f"@workflow\nFeature: Workflow {index}\n  Description: Body {index}.",
        )})
    for index in range(v7.EXPECTED_V6_ROWS - v7.EXPECTED_AUTHORING_ROWS):
        rows.append({"text": render_row(
            f"Question {index}?",
            f"Answer {index}.",
            identity=selfware.principal(index),
        )})
    return rows


def synthetic_training() -> list[dict]:
    rows = []
    for index in range(54):
        name = f"wf{index:02d}"
        feature = f"Feature {index:02d}"
        task = f"{feature} — Description {index:02d}."
        user = f"Write a workflow: {task}"
        rows.append({"text": (
            "<plan>\nRoute this task.\n</plan>\n"
            f"<user>\n{user}\n</user>\n"
            f"<step>\nworkflow: {name}\n</step>\n<done>\n"
        )})
        rows.append({"text": (
            "<plan>\nWrite the .workflow.\n</plan>\n"
            f"<user>\n{user}\n</user>\n"
            "<step>\n@workflow\n"
            f"Feature: {feature}\n  Description: Description {index:02d}.\n"
            "</step>\n<done>\n"
        )})
    return rows


class ProcedureV7Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.v6_rows = synthetic_v6()
        cls.workflows = v7.parse_training_workflows(synthetic_training())
        cls.rows = v7.build_dataset(cls.v6_rows, cls.workflows)

    def test_counts_remove_64_append_16_and_204(self) -> None:
        self.assertEqual(len(self.v6_rows), 2_212)
        self.assertEqual(
            sum(1 for row in self.v6_rows if v7.is_authoring(row["text"])), 64
        )
        self.assertEqual(len(self.rows), 2_368)
        families = {}
        for row in self.rows:
            families[row["family"]] = families.get(row["family"], 0) + 1
        self.assertEqual(families["tools/prose"], 2_148)
        self.assertEqual(families["recognition"], 16)
        self.assertEqual(families["selfware"], 204)
        self.assertEqual(sum(families.values()), 2_368)
        counts = v7.validate(self.v6_rows, self.rows)
        self.assertEqual(counts["inherited_duplicate_rows"], 0)

    def test_identity_shape(self) -> None:
        for index, row in enumerate(self.rows):
            text = row["text"]
            self.assertEqual(text.count("<system>"), 1, index)
            self.assertEqual(text.count("</system>"), 1, index)
            self.assertEqual(text.count("<user>"), 1, index)
            self.assertEqual(text.count("</user>"), 1, index)
            for label, pattern in (("system", v7.SYSTEM_BLOCK),
                                   ("user", v7.USER_BLOCK)):
                block = pattern.search(text)
                self.assertIsNotNone(block, f"{index} {label}")
                speakers = [line for line in block.group(1).split("\n")
                            if v7.SPEAKER.match(line)]
                self.assertEqual(len(speakers), 1, f"{index} {label}")
            step = v7.STEP_BLOCK.search(text)
            self.assertIsNotNone(step, index)
            self.assertIsNone(v7.SPEAKER.search(step.group(1)), index)
            for plan in v7.PLAN_BLOCK.finditer(text):
                self.assertIsNone(v7.SPEAKER.search(plan.group(1)), index)

    def test_selfware_has_no_banned_string(self) -> None:
        rows = [row for row in self.rows if row["family"] == "selfware"]
        self.assertEqual(len(rows), 204)
        for banned in selfware.BANNED_STRINGS + selfware.CONCRETE_TOOL_NAMES:
            for index, row in enumerate(rows):
                self.assertNotIn(banned, row["text"], f"{banned!r} at {index}")

    def test_determinism(self) -> None:
        again = v7.build_dataset(self.v6_rows, self.workflows)
        first = v7.render(self.rows)
        second = v7.render(again)
        self.assertEqual(first, second)
        self.assertEqual(
            hashlib.sha256(first.encode("utf-8")).hexdigest(),
            hashlib.sha256(second.encode("utf-8")).hexdigest(),
        )

    def test_recognition_is_unique_and_comes_from_training_ids(self) -> None:
        selected = v7.select_recognition(self.workflows)
        self.assertEqual(len(selected), 16)
        names = [item["name"] for item in selected]
        self.assertEqual(len(set(names)), 16)
        self.assertTrue(set(names) <= {item["name"] for item in self.workflows})
        # Every recognition row answers with one of those ids.
        answers = [row["workflow"] for row in self.rows
                   if row["family"] == "recognition"]
        self.assertEqual(sorted(answers), sorted(names))

    @unittest.skipUnless(V6.exists() and TRAINING.exists(),
                         "downloaded v6 and training split not present under .work/")
    def test_real_v6_counts_and_no_added_duplicates(self) -> None:
        v6_rows = v7.read_jsonl(V6)
        workflows = v7.parse_training_workflows(v7.read_jsonl(TRAINING))
        rows = v7.build_dataset(v6_rows, workflows)
        counts = v7.validate(v6_rows, rows)
        self.assertEqual(len(rows), 2_368)
        self.assertEqual(counts["recognition"], 16)
        self.assertEqual(counts["selfware"], 204)
        self.assertEqual(counts["tools/prose"], 2_148)
        # The shipped v6 repeats 104 retained rows; the transform adds none.
        self.assertEqual(counts["inherited_duplicate_rows"], 104)
        if HELD_OUT.exists():
            held = {item["id"] for item in json.loads(HELD_OUT.read_text())["held_out"]}
            selected = {item["name"] for item in v7.select_recognition(workflows)}
            self.assertFalse(selected & held)


if __name__ == "__main__":
    unittest.main()
