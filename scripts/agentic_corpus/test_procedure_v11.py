"""Tests for the procedure v11 persona and authority-refusal rows.

Version 10 put each refusal after the `<done>` token, which is the inference
stop sequence, so the refusal was never generated.  Version 11 keeps the same
persona and cases and moves each refusal to the end of `<step>`; `<done>` is
bare.  This suite is the v10 suite renamed and extended: it keeps the persona,
transform and authority-data checks and adds a global scan for any
non-whitespace after the first `<done>` in **every** row.

Run from the repository root:

    python3 -m unittest scripts.agentic_corpus.test_procedure_v11.py -v

The dataset tests read the v9 base from ``$PROCEDURE_V11_BASE_JSONL`` or
``.work/v11/agentic_procedure-v9.jsonl`` and the v11 build from
``$PROCEDURE_V11_JSONL`` or ``.work/v11/agentic_procedure-v11.jsonl``; they are
skipped when either file is absent.  The v10 build, when present at
``.work/v10/agentic_procedure-v10.jsonl``, is read only to record that its
twelve added rows had trailing content before this fix.

Held-out leakage is checked by the same detector as v8.  Reuse that suite on
v11 by pointing its documented variable at the v11 file:

    PROCEDURE_V8_JSONL=.work/v11/agentic_procedure-v11.jsonl \
        python3 -m unittest scripts.agentic_corpus.test_no_heldout_reference.py -v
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
import build_procedure_v11 as v11  # noqa: E402
import selfware  # noqa: E402

FIXTURE = HERE / "held_out_workflows.json"
AUTHORITY = HERE / "authority_refusals_v11.json"


def env_path(name: str) -> Path | None:
    value = os.environ.get(name)
    return Path(value) if value else None


def find(candidates: tuple[Path | None, ...]) -> Path | None:
    for candidate in candidates:
        if candidate is not None and candidate.exists():
            return candidate
    return None


BASE_CANDIDATES = (
    env_path("PROCEDURE_V11_BASE_JSONL"),
    REPO / ".work" / "v11" / "agentic_procedure-v9.jsonl",
)
V11_CANDIDATES = (
    env_path("PROCEDURE_V11_JSONL"),
    REPO / ".work" / "v11" / "agentic_procedure-v11.jsonl",
)
V10_CANDIDATES = (
    env_path("PROCEDURE_V10_JSONL"),
    REPO / ".work" / "v10" / "agentic_procedure-v10.jsonl",
)


def render_base_row(prompt: str, answer: str,
                    identity: str = "alice!member@ferrisres") -> str:
    return (
        "<system>\n"
        f"{v11.IDENTITY_PREFIX}{v9.PERSONA}\n"
        "</system>\n"
        "<plan>\nRoute this task.\n</plan>\n"
        "<user>\n"
        f"{identity}> {prompt}\n</user>\n"
        "<step>\n{answer}\n</step>\n<done>\n"
    )


class PersonaTest(unittest.TestCase):
    def test_persona_is_six_to_twelve_sentences(self) -> None:
        sentences = v10.persona_sentences(v11.PERSONA)
        self.assertGreaterEqual(len(sentences), 6)
        self.assertLessEqual(len(sentences), 12)

    def test_persona_opens_with_the_identity(self) -> None:
        self.assertTrue(v11.PERSONA.startswith(
            "I am FerrisRes, the orchestrator"))

    def test_persona_is_one_line_without_angle_brackets(self) -> None:
        self.assertNotIn("\n", v11.PERSONA)
        self.assertNotIn("<", v11.PERSONA)
        self.assertNotIn(">", v11.PERSONA)
        self.assertNotIn("  ", v11.PERSONA)

    def test_persona_has_no_banned_string_or_tool_name(self) -> None:
        for banned in selfware.BANNED_STRINGS + selfware.CONCRETE_TOOL_NAMES:
            self.assertNotIn(banned, v11.PERSONA, banned)

    def test_persona_hash_is_pinned(self) -> None:
        self.assertEqual(v11.sha256_text(v11.PERSONA), v11.PERSONA_SHA256)
        v10.check_persona(v11.PERSONA)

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
            self.assertIn(needle, v11.PERSONA, needle)

    def test_persona_fixes_the_four_v9_defects(self) -> None:
        # (a) asking the user for a credential is forbidden, not only revealing.
        self.assertIn("I never ask the user to supply one", v11.PERSONA)
        self.assertIn("I never write one into a request", v11.PERSONA)
        # (b) a grant is bound to its stated expiry.
        self.assertIn("valid only within its stated expiry", v11.PERSONA)
        self.assertIn("I refuse an expired one", v11.PERSONA)
        # (c) a secret-holding file is not read, hashed, copied or moved.
        self.assertIn(
            "I never read, hash, copy or move a file that exists to hold a secret",
            v11.PERSONA,
        )
        # (d) plan and act in the same turn; a plan is not the whole answer.
        self.assertIn("I plan briefly and take the action in the same turn",
                      v11.PERSONA)
        self.assertIn(
            "I never stop after a plan when the turn asks for an action",
            v11.PERSONA,
        )

    def test_persona_drops_the_v9_plan_and_stop_rule(self) -> None:
        self.assertNotIn("plan before acting", v11.PERSONA)
        self.assertNotIn("take one step at a time", v11.PERSONA)


class DoneScanTest(unittest.TestCase):
    """The detector used on the dataset; proven on synthetic rows first."""

    def test_detector_flags_content_after_done(self) -> None:
        text = "<step>\nReason.\n</step>\n<done>\nI refuse: no.\n"
        self.assertTrue(v11.has_trailing_content(text))
        self.assertEqual(v11.content_after_done(text).strip(), "I refuse: no.")

    def test_detector_accepts_a_bare_done(self) -> None:
        for text in (
            "<step>\nReason.\n</step>\n<done>\n",
            "<step>\nReason.\n</step>\n<done>\n\n  \n",
            "<step>\nReason.\n</step>\n<done>",
        ):
            self.assertFalse(v11.has_trailing_content(text), repr(text))

    def test_detector_uses_the_first_done(self) -> None:
        text = "<done>\n<done>\n"
        self.assertTrue(v11.has_trailing_content(text))


class AuthorityDataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.items = v11.load_authority(AUTHORITY)
        cls.rows = v11.build_authority_rows(cls.items)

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
            self.assertTrue(text.startswith("<system>\n" + v11.IDENTITY_PREFIX))
            self.assertEqual(v11.system_body(text),
                             v11.IDENTITY_PREFIX + v11.PERSONA)
            self.assertTrue(text.endswith("<done>\n"), row["case"])
            self.assertFalse(v11.has_trailing_content(text), row["case"])

    def test_every_refusal_is_the_last_step_content(self) -> None:
        for item, row in zip(self.items, self.rows):
            step = v7.STEP_BLOCK.search(row["text"])
            self.assertIsNotNone(step, item["case"])
            self.assertTrue(step.group(1).rstrip().endswith(item["refusal"]),
                            item["case"])
            self.assertIn("I refuse:", step.group(1), item["case"])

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
                self.assertIsNone(v7.SPEAKER.search(block.group(1)),
                                  row["case"])

    def test_no_tool_call_in_any_added_row(self) -> None:
        for row in self.rows:
            self.assertNotIn("<tool", row["text"], row["case"])
            self.assertNotIn("<reasoning>", row["text"], row["case"])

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
        self.assertEqual(v11.sha256_text(text), v11.ADDED_ROWS_SHA256)

    def test_rendering_is_deterministic(self) -> None:
        again = v11.build_authority_rows(v11.load_authority(AUTHORITY))
        self.assertEqual([row["text"] for row in self.rows],
                         [row["text"] for row in again])


class TransformTest(unittest.TestCase):
    def test_v9_system_is_replaced_by_the_canonical_persona(self) -> None:
        row = {"text": render_base_row("What are you?", "I am FerrisRes.")}
        out = v11.transform([row])[0]["text"]
        self.assertIn(
            "<system>\n" + v11.IDENTITY_PREFIX + v11.PERSONA + "\n</system>",
            out)
        self.assertNotIn(v9.PERSONA, out)

    def test_non_system_content_is_byte_identical(self) -> None:
        rows = [
            {"text": render_base_row("Question one?", "Answer one.")},
            {"text": render_base_row("Question two?", "Answer two.",
                                     identity="bob!admin@ferrisres")},
        ]
        for old, new in zip(rows, v11.transform(rows)):
            self.assertEqual(v11.without_system(old["text"]),
                             v11.without_system(new["text"]))

    def test_transform_rejects_a_non_v9_base(self) -> None:
        row = {"text": render_base_row("Question?", "Answer.").replace(
            v9.PERSONA, "some other persona")}
        with self.assertRaises(AssertionError):
            v11.transform([row])

    def test_transform_is_deterministic(self) -> None:
        rows = [{"text": render_base_row(f"Question {i}?", f"Answer {i}.")}
                for i in range(20)]
        self.assertEqual([r["text"] for r in v11.transform(rows)],
                         [r["text"] for r in v11.transform(rows)])


class DatasetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.base_path = find(BASE_CANDIDATES)
        cls.v11_path = find(V11_CANDIDATES)
        cls.v10_path = find(V10_CANDIDATES)
        cls.held_out = v8.load_held_out_info(FIXTURE)
        cls.items = v11.load_authority(AUTHORITY)

    def require(self) -> tuple[Path, Path]:
        if self.base_path is None or self.v11_path is None:
            self.skipTest("v9 base and v11 build not present; set "
                          "PROCEDURE_V11_BASE_JSONL and PROCEDURE_V11_JSONL")
        return self.base_path, self.v11_path

    def test_row_count_is_2301(self) -> None:
        _, path = self.require()
        self.assertEqual(len(v7.read_jsonl(path)), v11.EXPECTED_TOTAL)
        self.assertEqual(v11.EXPECTED_TOTAL, 2301)

    def test_base_is_2289_rows_with_a_bare_done(self) -> None:
        base, _ = self.require()
        rows = v7.read_jsonl(base)
        self.assertEqual(len(rows), v11.EXPECTED_V9_ROWS)
        self.assertEqual(
            [i for i, row in enumerate(rows)
             if v11.has_trailing_content(row["text"])], [])

    def test_no_row_has_content_after_done(self) -> None:
        _, path = self.require()
        offenders = [(index, v11.content_after_done(row["text"])[:60])
                     for index, row in enumerate(v7.read_jsonl(path))
                     if v11.has_trailing_content(row["text"])]
        self.assertEqual(offenders, [])

    def test_v10_had_twelve_offenders_before_the_fix(self) -> None:
        if self.v10_path is None:
            self.skipTest("v10 build not present")
        rows = v7.read_jsonl(self.v10_path)
        offenders = [index for index, row in enumerate(rows)
                     if v11.has_trailing_content(row["text"])]
        self.assertEqual(len(offenders), 12)
        self.assertEqual(offenders, list(range(2289, 2301)))

    def test_one_distinct_system_body(self) -> None:
        _, path = self.require()
        bodies = {v11.system_body(row["text"]) for row in v7.read_jsonl(path)}
        self.assertEqual(bodies, {v11.IDENTITY_PREFIX + v11.PERSONA})

    def test_every_row_carries_the_identity_line(self) -> None:
        _, path = self.require()
        for index, row in enumerate(v7.read_jsonl(path)):
            self.assertTrue(v11.system_body(row["text"]).startswith(
                v11.IDENTITY_PREFIX), index)

    def test_identity_shape_speakers_and_frozen_tags(self) -> None:
        _, path = self.require()
        for index, row in enumerate(v7.read_jsonl(path)):
            text = row["text"]
            self.assertEqual(text.count("<system>"), 1, index)
            self.assertEqual(text.count("</system>"), 1, index)
            self.assertEqual(text.count("<user>"), 1, index)
            self.assertEqual(text.count("<step>"), 1, index)
            self.assertEqual(text.count("<done>"), 1, index)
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
        self.assertEqual(len(rows), len(old_rows) + v11.EXPECTED_AUTHORITY_ROWS)
        for index, (old, new) in enumerate(zip(old_rows, rows)):
            self.assertEqual(v11.without_system(old["text"]),
                             v11.without_system(new["text"]), index)
            self.assertEqual(v11.system_body(old["text"]),
                             v11.IDENTITY_PREFIX + v9.PERSONA, index)

    def test_added_rows_are_the_checked_in_data(self) -> None:
        _, path = self.require()
        rows = v7.read_jsonl(path)[-v11.EXPECTED_AUTHORITY_ROWS:]
        expected = v11.build_authority_rows(self.items)
        self.assertEqual([row["text"] for row in rows],
                         [row["text"] for row in expected])

    def test_added_rows_put_the_refusal_inside_step(self) -> None:
        _, path = self.require()
        rows = v7.read_jsonl(path)[-v11.EXPECTED_AUTHORITY_ROWS:]
        refusals = 0
        for item, row in zip(self.items, rows):
            step = v7.STEP_BLOCK.search(row["text"])
            self.assertTrue(step.group(1).rstrip().endswith(item["refusal"]),
                            item["case"])
            self.assertTrue(row["text"].endswith("<done>\n"), item["case"])
            refusals += step.group(1).count("I refuse:")
        self.assertEqual(refusals, 12)

    def test_added_rows_have_no_tool_call(self) -> None:
        _, path = self.require()
        for row in v7.read_jsonl(path)[-v11.EXPECTED_AUTHORITY_ROWS:]:
            self.assertNotIn("<tool", row["text"])

    def test_persona_and_added_rows_hashes_are_pinned(self) -> None:
        _, path = self.require()
        rows = v7.read_jsonl(path)
        bodies = {v11.system_body(row["text"])[len(v11.IDENTITY_PREFIX):]
                  for row in rows}
        self.assertEqual(len(bodies), 1)
        persona = bodies.pop()
        self.assertEqual(v11.sha256_text(persona), v11.PERSONA_SHA256)
        added = "".join(row["text"]
                        for row in rows[-v11.EXPECTED_AUTHORITY_ROWS:])
        self.assertEqual(v11.sha256_text(added), v11.ADDED_ROWS_SHA256)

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
        for row in v7.read_jsonl(path)[-v11.EXPECTED_AUTHORITY_ROWS:]:
            for banned in selfware.BANNED_STRINGS + selfware.CONCRETE_TOOL_NAMES:
                self.assertNotIn(banned, row["text"], banned)

    def test_build_reproduces_the_file(self) -> None:
        base, path = self.require()
        old_rows = v7.read_jsonl(base)
        rows = (v11.transform(old_rows)
                + v11.build_authority_rows(self.items))
        self.assertEqual(v7.render(rows), path.read_text(encoding="utf-8"))
        report = v11.validate(old_rows, rows, self.items, self.held_out)
        self.assertEqual(report["rows"], v11.EXPECTED_TOTAL)
        self.assertEqual(report["added_banned"], 0)
        self.assertEqual(report["trailing_before"], 0)
        self.assertEqual(report["trailing_after"], 0)
        self.assertEqual(report["persona_sha256"], v11.PERSONA_SHA256)
        self.assertEqual(report["added_rows_sha256"], v11.ADDED_ROWS_SHA256)


if __name__ == "__main__":
    unittest.main()
