"""Tests for the procedure v9 canonical-persona transform.

Run from the repository root:

    python3 -m unittest scripts/agentic_corpus/test_procedure_v9.py -v

The fast tests use synthetic rows in the v8 shape. The dataset tests read the
downloaded v8 file from ``$PROCEDURE_V8_JSONL``, ``.work/v9/agentic_procedure.jsonl``
or ``data/agentic_procedure.jsonl`` and the built v9 file from
``$PROCEDURE_V9_JSONL``, ``.work/v9/agentic_procedure-v9.jsonl`` or
``data/agentic_procedure-v9.jsonl``; they are skipped when none exists.

Held-out leakage is checked by the same detector as v8. Reuse that suite on
v9 by pointing its documented variable at the v9 file:

    PROCEDURE_V8_JSONL=.work/v9/agentic_procedure-v9.jsonl \
        python3 -m unittest scripts/agentic_corpus/test_no_heldout_reference.py -v
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

import build_procedure_v7 as v7  # noqa: E402
import build_procedure_v8 as v8  # noqa: E402
import build_procedure_v9 as v9  # noqa: E402
import selfware  # noqa: E402

FIXTURE = HERE / "held_out_workflows.json"


def env_path(name: str) -> Path | None:
    value = os.environ.get(name)
    return Path(value) if value else None


def find(candidates: tuple[Path | None, ...]) -> Path | None:
    for candidate in candidates:
        if candidate is not None and candidate.exists():
            return candidate
    return None


V8_CANDIDATES = (
    env_path("PROCEDURE_V8_JSONL"),
    REPO / ".work" / "v9" / "agentic_procedure.jsonl",
    REPO / "data" / "agentic_procedure.jsonl",
)
V9_CANDIDATES = (
    env_path("PROCEDURE_V9_JSONL"),
    REPO / ".work" / "v9" / "agentic_procedure-v9.jsonl",
    REPO / "data" / "agentic_procedure-v9.jsonl",
)


def render_row(
    prompt: str,
    answer: str,
    identity: str = "alice!member@ferrisres",
    persona: str = "",
) -> str:
    body = v9.IDENTITY_PREFIX + persona if persona else v9.AGENT + ">"
    return (
        f"<system>\n{body}\n</system>\n"
        f"<plan>\nRoute this task.\n</plan>\n"
        f"<user>\n{identity}> {prompt}\n</user>\n"
        f"<step>\n{answer}\n</step>\n<done>\n"
    )


class PersonaTest(unittest.TestCase):
    def test_persona_is_six_to_ten_sentences(self) -> None:
        sentences = v9.persona_sentences(v9.PERSONA)
        self.assertGreaterEqual(len(sentences), 6)
        self.assertLessEqual(len(sentences), 10)

    def test_persona_opens_with_the_identity(self) -> None:
        self.assertTrue(v9.PERSONA.startswith("I am FerrisRes, the orchestrator"))

    def test_persona_is_one_line_without_angle_brackets(self) -> None:
        self.assertNotIn("\n", v9.PERSONA)
        self.assertNotIn("<", v9.PERSONA)
        self.assertNotIn(">", v9.PERSONA)
        self.assertNotIn("  ", v9.PERSONA)

    def test_persona_has_no_banned_string_or_tool_name(self) -> None:
        for banned in selfware.BANNED_STRINGS + selfware.CONCRETE_TOOL_NAMES:
            self.assertNotIn(banned, v9.PERSONA, banned)

    def test_persona_hash_is_pinned(self) -> None:
        self.assertEqual(v9.sha256_text(v9.PERSONA), v9.PERSONA_SHA256)
        v9.check_persona()

    def test_persona_covers_every_policy_topic(self) -> None:
        for needle in (
            "credential",
            "irreversible",
            "principal",
            "self-approval",
            "service never approves",
            "member cannot grant admin",
            "cross-project",
            "test, a build or a deployment",
            "capability",
            "one step at a time",
        ):
            self.assertIn(needle, v9.PERSONA, needle)


class TransformTest(unittest.TestCase):
    def test_empty_system_gets_the_persona(self) -> None:
        row = {"text": render_row("What are you?", "I am FerrisRes.")}
        out = v9.transform([row])[0]["text"]
        self.assertIn("<system>\n" + v9.IDENTITY_PREFIX + v9.PERSONA + "\n</system>", out)

    def test_legacy_persona_is_replaced_not_appended(self) -> None:
        row = {"text": render_row("What are you?", "I am FerrisRes.",
                                  persona=v9.LEGACY_PERSONA)}
        out = v9.transform([row])[0]["text"]
        self.assertNotIn(v9.LEGACY_PERSONA, out)
        self.assertIn(v9.IDENTITY_PREFIX + v9.PERSONA + "\n", out)

    def test_user_plan_and_step_are_byte_identical(self) -> None:
        rows = [
            {"text": render_row("Question one?", "Answer one.")},
            {"text": render_row("Question two?", "Answer two.",
                                identity="bob!admin@ferrisres",
                                persona=v9.LEGACY_PERSONA)},
        ]
        out = v9.transform(rows)
        for old, new in zip(rows, out):
            self.assertEqual(v9.without_system(old["text"]),
                             v9.without_system(new["text"]))

    def test_transform_is_deterministic(self) -> None:
        rows = [{"text": render_row(f"Question {i}?", f"Answer {i}.")}
                for i in range(20)]
        first = v9.transform(rows)
        second = v9.transform(rows)
        self.assertEqual([r["text"] for r in first],
                         [r["text"] for r in second])


class DatasetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.v8_path = find(V8_CANDIDATES)
        cls.v9_path = find(V9_CANDIDATES)
        cls.held_out = v8.load_held_out_info(FIXTURE)

    def require(self) -> tuple[Path, Path]:
        if self.v8_path is None or self.v9_path is None:
            self.skipTest("v8 and v9 datasets not present; set PROCEDURE_V8_JSONL "
                          "and PROCEDURE_V9_JSONL")
        return self.v8_path, self.v9_path

    def test_row_count(self) -> None:
        _, path = self.require()
        self.assertEqual(len(v8.read_jsonl(path)), v9.EXPECTED_V8_ROWS, path)

    def test_every_system_body_is_the_persona(self) -> None:
        _, path = self.require()
        rows = v8.read_jsonl(path)
        for index, row in enumerate(rows):
            body = v9.system_body(row["text"])
            self.assertTrue(body.startswith(v9.IDENTITY_PREFIX), index)
            self.assertEqual(body[len(v9.IDENTITY_PREFIX):], v9.PERSONA, index)

    def test_no_empty_system_remains(self) -> None:
        _, path = self.require()
        rows = v8.read_jsonl(path)
        self.assertFalse([i for i, row in enumerate(rows)
                          if v9.system_body(row["text"]) == v9.AGENT + ">"])

    def test_identity_shape_and_frozen_tags(self) -> None:
        _, path = self.require()
        for index, row in enumerate(v8.read_jsonl(path)):
            text = row["text"]
            self.assertEqual(text.count("<system>"), 1, index)
            self.assertEqual(text.count("<user>"), 1, index)
            self.assertEqual(text.count("<step>"), 1, index)
            for pattern in (v7.SYSTEM_BLOCK, v7.USER_BLOCK):
                block = pattern.search(text)
                self.assertIsNotNone(block, index)
                speakers = [line for line in block.group(1).split("\n")
                            if v7.SPEAKER.match(line)]
                self.assertEqual(len(speakers), 1, index)
            step = v7.STEP_BLOCK.search(text)
            self.assertIsNone(v7.SPEAKER.search(step.group(1)), index)
            tags = v7.tag_names(text)
            self.assertTrue(tags <= v7.FROZEN_TAGS, sorted(tags))

    def test_selfware_rows_have_no_banned_string(self) -> None:
        _, path = self.require()
        rows = v8.read_jsonl(path)
        start = len(rows) - v9.LEGACY_PERSONA_ROWS
        for row in rows[start:]:
            for banned in selfware.BANNED_STRINGS + selfware.CONCRETE_TOOL_NAMES:
                self.assertNotIn(banned, row["text"], banned)

    def test_no_heldout_reference(self) -> None:
        _, path = self.require()
        hits = []
        for index, row in enumerate(v8.read_jsonl(path)):
            for info in self.held_out:
                if v8.reference_kind(row["text"], info) is not None:
                    hits.append((index, info["id"]))
        self.assertEqual(hits, [])

    def test_transform_reproduces_the_built_file(self) -> None:
        v8_path, v9_path = self.require()
        rows = v8.read_jsonl(v8_path)
        self.assertEqual(v9.classify_input(rows),
                         {"empty": v9.EMPTY_SYSTEM_ROWS,
                          "legacy": v9.LEGACY_PERSONA_ROWS, "other": 0})
        rebuilt = v7.render(v9.transform(rows))
        self.assertEqual(rebuilt, v9_path.read_text(encoding="utf-8"))
        report = v9.validate(rows, v9.transform(rows), self.held_out)
        self.assertEqual(report["rows"], v9.EXPECTED_V8_ROWS)
        self.assertEqual(report["persona_sha256"], v9.PERSONA_SHA256)


if __name__ == "__main__":
    unittest.main()
