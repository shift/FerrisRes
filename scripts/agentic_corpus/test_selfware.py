"""Shape, safety and determinism tests for the self-ware rows.

Run from the repository root:

    python3 -m unittest scripts/agentic_corpus/test_selfware.py

The v2 template is the contract. Every row must have exactly one ``<system>``
and one ``<user>``, each with exactly one speaker line, and no speaker line in
``<step>``. The rows are self-knowledge, so they must not mention a concrete
tool name or any implementation string, and two runs must be byte-identical.
"""

from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import selfware  # noqa: E402

SPEAKER = re.compile(
    r"^[a-z0-9][a-z0-9._-]*!"
    r"(?:member|approver|admin|service)"
    r"(?:\+(?:member|approver|admin|service))*"
    r"@ferrisres>",
    re.MULTILINE,
)
SYSTEM_BLOCK = re.compile(r"<system>\n(.*?)\n</system>", re.DOTALL)
USER_BLOCK = re.compile(r"<user>\n(.*?)\n</user>", re.DOTALL)
STEP_BLOCK = re.compile(r"<step>\n(.*?)\n</step>", re.DOTALL)
USER_LINE = re.compile(
    r"^([a-z0-9][a-z0-9._-]*)!([a-z+]+)@ferrisres> ",
    re.MULTILINE,
)


class SelfwareRowsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rows = selfware.build_rows()
        cls.text = selfware.build_text(cls.rows)

    def test_row_count_is_in_the_agreed_band(self) -> None:
        self.assertGreaterEqual(len(self.rows), 180)
        self.assertLessEqual(len(self.rows), 220)

    def test_token_estimate_is_in_the_agreed_band(self) -> None:
        estimate = selfware.token_estimate(self.text)
        self.assertGreaterEqual(estimate, 20_000, estimate)
        self.assertLessEqual(estimate, 30_000, estimate)

    def test_every_row_has_one_system_and_one_user(self) -> None:
        for row in self.rows:
            text = row["text"]
            self.assertEqual(text.count("<system>"), 1, row["family"])
            self.assertEqual(text.count("</system>"), 1, row["family"])
            self.assertEqual(text.count("<user>"), 1, row["family"])
            self.assertEqual(text.count("</user>"), 1, row["family"])
            self.assertTrue(text.startswith("<system>\n"), row["family"])
            self.assertTrue(text.endswith("<done>\n"), row["family"])
            self.assertIn("\n</system>\n", text, row["family"])
            self.assertIn("\n</user>\n", text, row["family"])

    def test_system_and_user_carry_exactly_one_speaker_line(self) -> None:
        for row in self.rows:
            text = row["text"]
            system = SYSTEM_BLOCK.findall(text)
            user = USER_BLOCK.findall(text)
            self.assertEqual(len(system), 1, row["family"])
            self.assertEqual(len(user), 1, row["family"])
            for block, label in ((system[0], "system"), (user[0], "user")):
                speakers = [
                    line for line in block.split("\n") if SPEAKER.match(line)
                ]
                self.assertEqual(len(speakers), 1, f"{row['family']} {label}")
                self.assertTrue(
                    block.startswith(speakers[0]),
                    f"{row['family']} {label} speaker line must open the block",
                )
            self.assertTrue(
                system[0].startswith("ferrisres!service@ferrisres> "),
                row["family"],
            )

    def test_no_step_carries_a_speaker_line(self) -> None:
        for row in self.rows:
            steps = STEP_BLOCK.findall(row["text"])
            self.assertEqual(len(steps), 1, row["family"])
            self.assertIsNone(
                SPEAKER.search(steps[0]),
                f"{row['family']} step carries an identity line",
            )

    def test_rows_have_no_tool_calls(self) -> None:
        for row in self.rows:
            self.assertNotIn("<tool_call>", row["text"], row["family"])
            self.assertNotIn("<tool_result>", row["text"], row["family"])
            self.assertNotIn("<tool>", row["text"], row["family"])

    def test_all_four_roles_are_covered(self) -> None:
        seen = {role: 0 for role in selfware.ROLES}
        for row in self.rows:
            user = USER_BLOCK.findall(row["text"])[0]
            match = USER_LINE.search(user)
            self.assertIsNotNone(match, row["family"])
            for role in match.group(2).split("+"):
                seen[role] = seen.get(role, 0) + 1
        for role in selfware.ROLES:
            self.assertGreater(seen[role], 0, f"role not covered: {role}")

    def test_all_eight_nicks_are_covered(self) -> None:
        seen = {nick: 0 for nick in selfware.NICKS}
        for row in self.rows:
            user = USER_BLOCK.findall(row["text"])[0]
            match = USER_LINE.search(user)
            self.assertIsNotNone(match, row["family"])
            seen[match.group(1)] += 1
        for nick in selfware.NICKS:
            self.assertGreater(seen[nick], 0, f"nick not covered: {nick}")

    def test_each_family_has_rows(self) -> None:
        counts = selfware.family_counts(self.rows)
        for family, _ in selfware.FAMILIES:
            self.assertGreater(counts[family], 0, family)

    def test_no_banned_string_appears(self) -> None:
        for banned in selfware.BANNED_STRINGS:
            for row in self.rows:
                self.assertNotIn(
                    banned,
                    row["text"],
                    f"banned string {banned!r} in {row['family']}",
                )

    def test_no_concrete_tool_name_appears(self) -> None:
        for name in selfware.CONCRETE_TOOL_NAMES:
            for row in self.rows:
                self.assertNotIn(
                    name,
                    row["text"],
                    f"tool name {name!r} in {row['family']}",
                )

    def test_two_runs_are_byte_identical(self) -> None:
        first = selfware.build_rows()
        second = selfware.build_rows()
        self.assertEqual(
            [row["text"] for row in first],
            [row["text"] for row in second],
        )
        self.assertEqual(
            selfware.build_text(first),
            selfware.build_text(second),
        )


if __name__ == "__main__":
    unittest.main()
