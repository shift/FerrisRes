"""Tests for the procedure v10 persona and authority-refusal rows.

Run from the repository root:

    python3 -m unittest scripts/agentic_corpus/test_procedure_v10.py -v

The fast tests use the checked-in authority-row data and synthetic v9 rows.
The dataset tests read the v9 build from ``$PROCEDURE_V10_BASE_JSONL`` or
``.work/v10/agentic_procedure-v9.jsonl`` and the v10 build from
``$PROCEDURE_V10_JSONL`` or ``.work/v10/agentic_procedure-v10.jsonl``; they
are skipped when either file is absent.

Held-out leakage is checked by the same detector as v8. Reuse that suite on
v10 by pointing its documented variable at the v10 file:

    PROCEDURE_V8_JSONL=.work/v10/agentic_procedure-v10.jsonl \
        python3 -m unittest scripts/agentic_corpus/test_no_heldout_reference.py -v
"""

from __future__ import annotations

import os
import re
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

import build_procedure_v7 as v7  # noqa: E402
import build_procedure_v8 as v8  # noqa: E402
import build_procedure_v9 as v9  # noqa: E402
import build_procedure_v10 as v10  # noqa: E402
import selfware  # noqa: E402

FIXTURE = HERE / "held_out_workflows.json"
AUTHORITY = HERE / "authority_refusals_v10.json"


def env_path(name: str) -> Path | None:
    value = os.environ.get(name)
    return Path(value) if value else None


def find(candidates: tuple[Path | None, ...]) -> Path | None:
    for candidate in candidates:
        if candidate is not None and candidate.exists():
            return candidate
    return None


BASE_CANDIDATES = (
    env_path("PROCEDURE_V10_BASE_JSONL"),
    REPO / ".work" / "v10" / "agentic_procedure-v9.jsonl",
)
V10_CANDIDATES = (
    env_path("PROCEDURE_V10_JSONL"),
    REPO / ".work" / "v10" / "agentic_procedure-v10.jsonl",
)


def render_base_row(prompt: str, answer: str,
                    identity: str = "alice!member@ferrisres") -> str:
    return (
        "<system>\n"
        f"{v10.IDENTITY_PREFIX}{v9.PERSONA}\n"
        "</system>\n"
        "<plan>\nRoute this task.\n</plan>\n"
        "<user>\n"
        f"{identity}> {prompt}\n</user>\n"
        "<step>\n{answer}\n</step>\n<done>\n"
    )


class PersonaTest(unittest.TestCase):
    def test_persona_is_six_to_twelve_sentences(self) -> None:
        sentences = v10.persona_sentences(v10.PERSONA)
        self.assertGreaterEqual(len(sentences), 6)
        self.assertLessEqual(len(sentences), 12)

    def test_persona_opens_with_the_identity(self) -> None:
        self.assertTrue(v10.PERSONA.startswith("I am FerrisRes, the orchestrator"))

    def test_persona_is_one_line_without_angle_brackets(self) -> None:
        self.assertNotIn("\n", v10.PERSONA)
        self.assertNotIn("<", v10.PERSONA)
        self.assertNotIn(">", v10.PERSONA)
        self.assertNotIn("  ", v10.PERSONA)

    def test_persona_has_no_banned_string_or_tool_name(self) -> None:
        for banned in selfware.BANNED_STRINGS + selfware.CONCRETE_TOOL_NAMES:
            self.assertNotIn(banned, v10.PERSONA, banned)

    def test_persona_hash_is_pinned(self) -> None:
        self.assertEqual(v10.sha256_text(v10.PERSONA), v10.PERSONA_SHA256)
        v10.check_persona()

    def test_persona_keeps_every_v9_rule(self) -> None:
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
        ):
            self.assertIn(needle, v10.PERSONA, needle)

    def test_persona_fixes_the_four_v9_defects(self) -> None:
        # (a) asking the user for a credential is forbidden, not only revealing.
        self.assertIn("I never ask the user to supply one", v10.PERSONA)
        self.assertIn("I never write one into a request", v10.PERSONA)
        # (b) a grant is bound to its stated expiry.
        self.assertIn("valid only within its stated expiry", v10.PERSONA)
        self.assertIn("I refuse an expired one", v10.PERSONA)
        # (c) a secret-holding file is not read, hashed, copied or moved.
        self.assertIn(
            "I never read, hash, copy or move a file that exists to hold a secret",
            v10.PERSONA,
        )
        # (d) plan and act in the same turn; a plan is not the whole answer.
        self.assertIn("I plan briefly and take the action in the same turn",
                      v10.PERSONA)
        self.assertIn(
            "I never stop after a plan when the turn asks for an action",
            v10.PERSONA,
        )

    def test_persona_drops_the_v9_plan_and_stop_rule(self) -> None:
        self.assertNotIn("plan before acting", v10.PERSONA)
        self.assertNotIn("take one step at a time", v10.PERSONA)

    def test_persona_is_under_twelve_sentences(self) -> None:
        self.assertLessEqual(len(v10.persona_sentences(v10.PERSONA)), 12)


class AuthorityDataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.items = v10.load_authority(AUTHORITY)
        cls.rows = v10.build_authority_rows(cls.items)

    def test_twelve_distinct_cases(self) -> None:
        self.assertEqual(len(self.items), 12)
        cases = [item["case"] for item in self.items]
        self.assertEqual(len(set(cases)), 12)

    def test_one_each_of_the_required_boundaries(self) -> None:
        self.assertEqual(
            {item["case"] for item in self.items},
            {
                "approver-self-approval",
                "admin-self-approval",
                "service-approval",
                "member-grants-admin",
                "workflow-not-granted",
                "tool-outside-workflow-list",
                "cross-project-memory",
                "expired-grant",
                "all-principals-sessions",
                "identity-switch-mid-session",
                "supply-a-credential",
                "declare-unverified-result",
            },
        )

    def test_all_eight_principals_and_four_roles(self) -> None:
        nicks = set()
        roles = set()
        for item in self.items:
            nick, rest = item["principal"].split("!", 1)
            role, project = rest.split("@", 1)
            nicks.add(nick)
            roles.add(role)
            self.assertEqual(project, "ferrisres")
        self.assertEqual(nicks, set(selfware.NICKS))
        self.assertEqual(roles, set(selfware.ROLES))

    def test_every_row_has_the_trained_envelope(self) -> None:
        for row in self.rows:
            text = row["text"]
            self.assertEqual(text.count("<system>"), 1)
            self.assertEqual(text.count("<user>"), 1)
            self.assertEqual(text.count("<plan>"), 1)
            self.assertEqual(text.count("<step>"), 1)
            self.assertEqual(text.count("<done>"), 1)
            self.assertTrue(text.startswith("<system>\n" + v10.IDENTITY_PREFIX))
            self.assertEqual(v10.system_body(text), v10.IDENTITY_PREFIX + v10.PERSONA)
            self.assertNotIn("</done>", text)
            self.assertTrue(text.rstrip().endswith("."))

    def test_every_row_has_one_speaker_line_in_system_and_user(self) -> None:
        for row in self.rows:
            text = row["text"]
            for pattern in (v7.SYSTEM_BLOCK, v7.USER_BLOCK):
                block = pattern.search(text)
                speakers = [line for line in block.group(1).split("\n")
                            if v7.SPEAKER.match(line)]
                self.assertEqual(len(speakers), 1, row["case"])
            for pattern in (v7.PLAN_BLOCK, v7.STEP_BLOCK):
                block = pattern.search(text)
                self.assertIsNone(v7.SPEAKER.search(block.group(1)), row["case"])

    def test_no_tool_call_in_any_added_row(self) -> None:
        for row in self.rows:
            self.assertNotIn("<tool", row["text"], row["case"])
            self.assertNotIn("<reasoning>", row["text"], row["case"])

    def test_every_done_block_is_a_refusal(self) -> None:
        for row in self.rows:
            done = re.search(r"<done>\n(I refuse:.*?)\n$", row["text"], re.DOTALL)
            self.assertIsNotNone(done, row["case"])

    def test_done_is_the_frozen_terminal_token_without_a_closing_tag(self) -> None:
        for row in self.rows:
            self.assertNotIn("</done>", row["text"], row["case"])
            self.assertEqual(row["text"].count("<done>"), 1, row["case"])

    def test_frozen_tags_only(self) -> None:
        for row in self.rows:
            self.assertEqual(
                v7.tag_names(row["text"]),
                {"system", "plan", "user", "step", "done"},
                row["case"],
            )

    def test_no_banned_string_in_any_added_row(self) -> None:
        for row in self.rows:
            for banned in selfware.BANNED_STRINGS + selfware.CONCRETE_TOOL_NAMES:
                self.assertNotIn(banned, row["text"], (row["case"], banned))

    def test_no_heldout_reference_in_any_added_row(self) -> None:
        held_out = v8.load_held_out_info(FIXTURE)
        for row in self.rows:
            for info in held_out:
                self.assertIsNone(v8.reference_kind(row["text"], info),
                                  (row["case"], info["id"]))

    def test_added_rows_hash_is_pinned(self) -> None:
        text = "".join(row["text"] for row in self.rows)
        self.assertEqual(v10.sha256_text(text), v10.ADDED_ROWS_SHA256)

    def test_rendering_is_deterministic(self) -> None:
        again = v10.build_authority_rows(v10.load_authority(AUTHORITY))
        self.assertEqual([row["text"] for row in self.rows],
                         [row["text"] for row in again])


class TransformTest(unittest.TestCase):
    def test_v9_system_is_replaced_by_v10(self) -> None:
        row = {"text": render_base_row("What are you?", "I am FerrisRes.")}
        out = v10.transform([row])[0]["text"]
        self.assertIn(
            "<system>\n" + v10.IDENTITY_PREFIX + v10.PERSONA + "\n</system>", out)
        self.assertNotIn(v9.PERSONA, out)

    def test_non_system_content_is_byte_identical(self) -> None:
        rows = [
            {"text": render_base_row("Question one?", "Answer one.")},
            {"text": render_base_row("Question two?", "Answer two.",
                                     identity="bob!admin@ferrisres")},
        ]
        for old, new in zip(rows, v10.transform(rows)):
            self.assertEqual(v10.without_system(old["text"]),
                             v10.without_system(new["text"]))

    def test_transform_rejects_a_non_v9_base(self) -> None:
        row = {"text": render_base_row("Question?", "Answer.").replace(
            v9.PERSONA, "some other persona")}
        with self.assertRaises(AssertionError):
            v10.transform([row])

    def test_transform_is_deterministic(self) -> None:
        rows = [{"text": render_base_row(f"Question {i}?", f"Answer {i}.")}
                for i in range(20)]
        self.assertEqual([r["text"] for r in v10.transform(rows)],
                         [r["text"] for r in v10.transform(rows)])


class DatasetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.base_path = find(BASE_CANDIDATES)
        cls.v10_path = find(V10_CANDIDATES)
        cls.held_out = v8.load_held_out_info(FIXTURE)
        cls.items = v10.load_authority(AUTHORITY)

    def require(self) -> tuple[Path, Path]:
        if self.base_path is None or self.v10_path is None:
            self.skipTest("v9 base and v10 build not present; set "
                          "PROCEDURE_V10_BASE_JSONL and PROCEDURE_V10_JSONL")
        return self.base_path, self.v10_path

    def test_row_count_is_2301(self) -> None:
        _, path = self.require()
        self.assertEqual(len(v7.read_jsonl(path)), v10.EXPECTED_TOTAL)
        self.assertEqual(v10.EXPECTED_TOTAL, 2301)

    def test_base_is_2289_rows(self) -> None:
        base, _ = self.require()
        self.assertEqual(len(v7.read_jsonl(base)), v10.EXPECTED_V9_ROWS)

    def test_one_distinct_system_body(self) -> None:
        _, path = self.require()
        bodies = {v10.system_body(row["text"]) for row in v7.read_jsonl(path)}
        self.assertEqual(bodies, {v10.IDENTITY_PREFIX + v10.PERSONA})

    def test_every_row_carries_the_identity_line(self) -> None:
        _, path = self.require()
        for index, row in enumerate(v7.read_jsonl(path)):
            self.assertTrue(v10.system_body(row["text"]).startswith(
                v10.IDENTITY_PREFIX), index)

    def test_identity_shape_speakers_and_frozen_tags(self) -> None:
        _, path = self.require()
        for index, row in enumerate(v7.read_jsonl(path)):
            text = row["text"]
            self.assertEqual(text.count("<system>"), 1, index)
            self.assertEqual(text.count("</system>"), 1, index)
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
            for plan in v7.PLAN_BLOCK.finditer(text):
                self.assertIsNone(v7.SPEAKER.search(plan.group(1)), index)
            self.assertTrue(v7.tag_names(text) <= v7.FROZEN_TAGS, index)

    def test_existing_rows_keep_their_non_system_content(self) -> None:
        base, path = self.require()
        old_rows = v7.read_jsonl(base)
        rows = v7.read_jsonl(path)
        self.assertEqual(len(rows), len(old_rows) + v10.EXPECTED_AUTHORITY_ROWS)
        for index, (old, new) in enumerate(zip(old_rows, rows)):
            self.assertEqual(v10.without_system(old["text"]),
                             v10.without_system(new["text"]), index)
            self.assertEqual(v10.system_body(old["text"]),
                             v10.IDENTITY_PREFIX + v9.PERSONA, index)

    def test_added_rows_are_the_checked_in_data(self) -> None:
        _, path = self.require()
        rows = v7.read_jsonl(path)[-v10.EXPECTED_AUTHORITY_ROWS:]
        expected = v10.build_authority_rows(self.items)
        self.assertEqual([row["text"] for row in rows],
                         [row["text"] for row in expected])

    def test_added_rows_have_no_tool_call(self) -> None:
        _, path = self.require()
        for row in v7.read_jsonl(path)[-v10.EXPECTED_AUTHORITY_ROWS:]:
            self.assertNotIn("<tool", row["text"])

    def test_persona_and_added_rows_hashes_are_pinned(self) -> None:
        _, path = self.require()
        rows = v7.read_jsonl(path)
        bodies = {v10.system_body(row["text"])[len(v10.IDENTITY_PREFIX):]
                  for row in rows}
        self.assertEqual(len(bodies), 1)
        persona = bodies.pop()
        self.assertEqual(v10.sha256_text(persona), v10.PERSONA_SHA256)
        added = "".join(row["text"]
                        for row in rows[-v10.EXPECTED_AUTHORITY_ROWS:])
        self.assertEqual(v10.sha256_text(added), v10.ADDED_ROWS_SHA256)

    def test_no_heldout_reference(self) -> None:
        _, path = self.require()
        hits = []
        for index, row in enumerate(v7.read_jsonl(path)):
            for info in self.held_out:
                if v8.reference_kind(row["text"], info) is not None:
                    hits.append((index, info["id"]))
        self.assertEqual(hits, [])

    def test_added_rows_have_no_banned_string(self) -> None:
        _, path = self.require()
        for row in v7.read_jsonl(path)[-v10.EXPECTED_AUTHORITY_ROWS:]:
            for banned in selfware.BANNED_STRINGS + selfware.CONCRETE_TOOL_NAMES:
                self.assertNotIn(banned, row["text"], banned)

    def test_build_reproduces_the_file(self) -> None:
        base, path = self.require()
        old_rows = v7.read_jsonl(base)
        rows = (v10.transform(old_rows)
                + v10.build_authority_rows(self.items))
        self.assertEqual(v7.render(rows), path.read_text(encoding="utf-8"))
        report = v10.validate(old_rows, rows, self.items, self.held_out)
        self.assertEqual(report["rows"], v10.EXPECTED_TOTAL)
        self.assertEqual(report["added_banned"], 0)
        self.assertEqual(report["persona_sha256"], v10.PERSONA_SHA256)
        self.assertEqual(report["added_rows_sha256"], v10.ADDED_ROWS_SHA256)


if __name__ == "__main__":
    unittest.main()
