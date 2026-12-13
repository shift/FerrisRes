"""Tests for procedure dataset v12: dedupe v11 and add workflow traces.

Version 12 removes the 104 duplicate extra rows inherited from v6 (keeping the
first occurrence of each identical text) and appends the verified workflow
traces, excluding the ten held-out workflows and one trace whose answer names
a non-frozen tag.

Run from the repository root:

    python3 -m unittest scripts.agentic_corpus.test_procedure_v12.py -v

The dataset tests read the v11 input from ``$PROCEDURE_V12_V11_JSONL`` or
``.work/v12/agentic_procedure-v11.jsonl``, the trace input from
``$PROCEDURE_V12_TRACES`` or the teacher worktree's ``.teacher`` file, and the
v12 build from ``$PROCEDURE_V12_JSONL`` or
``.work/v12/agentic_procedure-v12.jsonl``.  They are skipped when a file is
absent.
"""

from __future__ import annotations

import hashlib
import os
import re
import sys
import unittest
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

import build_procedure_v7 as v7  # noqa: E402
import build_procedure_v8 as v8  # noqa: E402
import build_procedure_v11 as v11  # noqa: E402
import build_procedure_v12 as v12  # noqa: E402
import selfware  # noqa: E402

FIXTURE = HERE / "held_out_workflows.json"

# Final build, pinned so a silent drift fails here as well as in the generator.
V12_SHA256 = "0c16a2a1102b784381c505ebf6d782b3cb2a6daa541fa0abf75bd3e3ea72e672"
V12_BYTES = 4_047_036
V12_ROWS = 2_466
V12_TRACE_ROWS = 269
V12_RETAINED_ROWS = 2_197


def env_path(name: str) -> Path | None:
    value = os.environ.get(name)
    return Path(value) if value else None


def find(candidates: tuple[Path | None, ...]) -> Path | None:
    for candidate in candidates:
        if candidate is not None and candidate.exists():
            return candidate
    return None


V11_CANDIDATES = (
    env_path("PROCEDURE_V12_V11_JSONL"),
    REPO / ".work" / "v12" / "agentic_procedure-v11.jsonl",
)
TRACES_CANDIDATES = (
    env_path("PROCEDURE_V12_TRACES"),
    Path("/home/shift/.local/share/opencode/worktree/cd1838/"
         "teacher-ollama/.teacher/workflow_verified.jsonl"),
)
V12_CANDIDATES = (
    env_path("PROCEDURE_V12_JSONL"),
    REPO / ".work" / "v12" / "agentic_procedure-v12.jsonl",
)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class PersonaTest(unittest.TestCase):
    def test_persona_is_the_v11_persona(self) -> None:
        self.assertEqual(v12.PERSONA, v11.PERSONA)
        self.assertEqual(sha256_text(v12.PERSONA), v11.PERSONA_SHA256)

    def test_persona_has_no_banned_string(self) -> None:
        for banned in selfware.BANNED_STRINGS + selfware.CONCRETE_TOOL_NAMES:
            self.assertNotIn(banned, v12.PERSONA, banned)


class DedupeTest(unittest.TestCase):
    def test_keeps_the_first_occurrence(self) -> None:
        rows = [{"text": "a"}, {"text": "b"}, {"text": "a"}, {"text": "c"},
                {"text": "b"}]
        kept, removed = v12.dedupe(rows)
        self.assertEqual([row["text"] for row in kept], ["a", "b", "c"])
        self.assertEqual([row["text"] for row in removed], ["a", "b"])

    def test_no_unique_row_is_lost(self) -> None:
        rows = [{"text": "a"}, {"text": "a"}, {"text": "b"}]
        kept, removed = v12.dedupe(rows)
        self.assertEqual(len(kept), 2)
        self.assertEqual(len(removed), 1)
        self.assertEqual({row["text"] for row in kept},
                         {row["text"] for row in rows})

    def test_v11_has_exactly_104_duplicate_extra_rows(self) -> None:
        path = find(V11_CANDIDATES)
        if path is None:
            self.skipTest("v11 input absent")
        rows = v12.read_jsonl(path)
        kept, removed = v12.dedupe(v12.label_v11(rows))
        self.assertEqual(len(rows), 2_301)
        self.assertEqual(len(removed), 104)
        self.assertEqual(len(kept), 2_197)
        hashes = [sha256_text(row["text"]) for row in rows]
        self.assertEqual(len(hashes) - len(set(hashes)), 104)
        self.assertEqual(len({sha256_text(row["text"]) for row in kept}),
                         len(set(hashes)))


class RenderTest(unittest.TestCase):
    def test_envelope_is_exact(self) -> None:
        trace = {
            "id": "workflow-001",
            "prompt": "Write a workflow that does nothing.",
            "output": "@workflow\nFeature: Nothing\n\n@state.done\nScenario: End.\nTools: none\n",
        }
        text = v12.render_trace(trace)
        self.assertEqual(text, (
            "<system>\n"
            f"{v12.IDENTITY_PREFIX}{v12.PERSONA}\n"
            "</system>\n"
            "<user>\n"
            "alice!member@ferrisres> Write a workflow that does nothing.\n"
            "</user>\n"
            "<step>\n"
            "@workflow\nFeature: Nothing\n\n@state.done\nScenario: End.\n"
            "Tools: none\n"
            "</step>\n"
            "<done>\n"
        ))

    def test_principal_is_deterministic_from_the_trace_id(self) -> None:
        trace = {"id": "workflow-009", "prompt": "p", "output": "a"}
        self.assertEqual(v12.render_trace(trace), v12.render_trace(trace))
        self.assertIn("alice!member@ferrisres> p", v12.render_trace(trace))

    def test_answer_with_done_is_refused(self) -> None:
        trace = {"id": "workflow-001", "prompt": "p", "output": "a<done>"}
        with self.assertRaises(AssertionError):
            v12.render_trace(trace)

    def test_trace_with_a_non_frozen_tag_is_rejected(self) -> None:
        text = v12.render_trace({
            "id": "workflow-001", "prompt": "p",
            "output": "@workflow\nFeature: x\n@state.<name>\n",
        })
        self.assertEqual(v12.non_frozen_tags(text), {"name"})

    def test_trace_with_only_frozen_tags_passes(self) -> None:
        text = v12.render_trace({
            "id": "workflow-001", "prompt": "p",
            "output": "@workflow\nFeature: x\n\n@state.done\nScenario: y\n",
        })
        self.assertEqual(v12.non_frozen_tags(text), set())


class HeldOutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.held_out = v8.load_held_out_info(FIXTURE)

    def test_feature_reference_is_detected(self) -> None:
        text = "<step>\nFeature: Testing Workflow\n</step>\n"
        self.assertEqual(v12.held_out_hits(text, self.held_out), ["testing"])

    def test_id_reference_is_detected(self) -> None:
        text = "<step>\nworkflow: organise_files\n</step>\n"
        self.assertIn("organise_files", v12.held_out_hits(text, self.held_out))

    def test_ambiguous_word_alone_is_not_a_reference(self) -> None:
        text = "<step>\nWe are testing the parser.\n</step>\n"
        self.assertEqual(v12.held_out_hits(text, self.held_out), [])


class DatasetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.v11_path = find(V11_CANDIDATES)
        cls.traces_path = find(TRACES_CANDIDATES)
        cls.v12_path = find(V12_CANDIDATES)
        if None in (cls.v11_path, cls.traces_path, cls.v12_path):
            raise unittest.SkipTest("v12 build inputs or output absent")
        cls.v11_rows = v12.read_jsonl(cls.v11_path)
        cls.traces = v12.read_jsonl(cls.traces_path)
        cls.rows = v12.read_jsonl(cls.v12_path)
        cls.held_out = v8.load_held_out_info(FIXTURE)

    def test_file_hash_and_size_are_pinned(self) -> None:
        data = self.v12_path.read_bytes()
        self.assertEqual(len(data), V12_BYTES)
        self.assertEqual(hashlib.sha256(data).hexdigest(), V12_SHA256)

    def test_counts(self) -> None:
        self.assertEqual(len(self.v11_rows), 2_301)
        self.assertEqual(len(self.traces), 319)
        self.assertEqual(len(self.rows), V12_ROWS)
        self.assertEqual(len(self.rows[:V12_RETAINED_ROWS]), V12_RETAINED_ROWS)
        self.assertEqual(len(self.rows[V12_RETAINED_ROWS:]), V12_TRACE_ROWS)

    def test_one_system_body(self) -> None:
        bodies = {v11.system_body(row["text"]) for row in self.rows}
        self.assertEqual(bodies, {v12.IDENTITY_PREFIX + v12.PERSONA})

    def test_identity_lines_are_exactly_one_per_system_and_user(self) -> None:
        for index, row in enumerate(self.rows):
            text = row["text"]
            for pattern in (v7.SYSTEM_BLOCK, v7.USER_BLOCK):
                speakers = [line for line in pattern.search(text).group(1)
                            .split("\n") if v7.SPEAKER.match(line)]
                self.assertEqual(len(speakers), 1, index)
            self.assertIsNone(v7.SPEAKER.search(
                v7.STEP_BLOCK.search(text).group(1)), index)
            for plan in v7.PLAN_BLOCK.finditer(text):
                self.assertIsNone(v7.SPEAKER.search(plan.group(1)), index)

    def test_no_content_after_done(self) -> None:
        for index, row in enumerate(self.rows):
            self.assertFalse(v11.has_trailing_content(row["text"]), index)

    def test_frozen_tags_only(self) -> None:
        for index, row in enumerate(self.rows):
            self.assertEqual(
                v7.tag_names(row["text"]) - v7.FROZEN_TAGS, set(), index)

    def test_no_held_out_reference(self) -> None:
        for index, row in enumerate(self.rows):
            self.assertEqual(v12.held_out_hits(row["text"], self.held_out),
                             [], index)

    def test_no_duplicate_hash(self) -> None:
        hashes = [sha256_text(row["text"]) for row in self.rows]
        self.assertEqual(len(hashes), len(set(hashes)))
        self.assertEqual(len(hashes) - len(set(hashes)), 0)
        self.assertEqual(Counter(hashes).most_common(1)[0][1], 1)

    def test_retained_rows_are_byte_identical(self) -> None:
        labelled = v12.label_v11(self.v11_rows)
        kept, removed = v12.dedupe(labelled)
        self.assertEqual(len(removed), 104)
        self.assertEqual([row["text"] for row in kept],
                         [row["text"] for row in self.rows[:V12_RETAINED_ROWS]])
        for index, row in enumerate(kept):
            source = self.v11_rows[row["source_index"]]["text"]
            self.assertEqual(self.rows[index]["text"], source, index)

    def test_added_rows_are_the_expected_traces(self) -> None:
        trace_rows, report = v12.build_trace_rows(self.traces, self.held_out)
        self.assertEqual(len(report["held_out_excluded"]), 49)
        self.assertEqual(len(report["tag_rejected"]), 1)
        self.assertEqual([row["text"] for row in trace_rows],
                         [row["text"] for row in self.rows[V12_RETAINED_ROWS:]])
        self.assertEqual(v12.sha256_text(
            "".join(row["text"] for row in trace_rows)),
            v12.ADDED_ROWS_SHA256)

    def test_trace_prompts_and_persona_have_no_banned_string(self) -> None:
        for banned in selfware.BANNED_STRINGS + selfware.CONCRETE_TOOL_NAMES:
            self.assertNotIn(banned, v12.PERSONA, banned)
        for row in self.rows[V12_RETAINED_ROWS:]:
            user = v7.USER_BLOCK.search(row["text"]).group(1)
            for banned in (selfware.BANNED_STRINGS
                           + selfware.CONCRETE_TOOL_NAMES):
                self.assertNotIn(banned, user, row["text"][:80])

    def test_trace_rows_have_no_plan(self) -> None:
        for row in self.rows[V12_RETAINED_ROWS:]:
            self.assertNotIn("<plan>", row["text"])
            self.assertTrue(row["text"].endswith("<done>\n"))


class FamilyTokensTest(unittest.TestCase):
    def test_estimate_is_one_token_per_four_bytes(self) -> None:
        self.assertEqual(v7.token_estimate("abcd"), 1)
        self.assertEqual(v7.token_estimate("abcde"), 2)


if __name__ == "__main__":
    unittest.main()
