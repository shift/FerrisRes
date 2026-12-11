"""Unit tests for the v2 principal-identity transform.

Run from the repository root:

    python3 -m unittest discover -s scripts/agentic_corpus -p 'test_add_identity.py'

The transform must be idempotent, must never produce a second ``<system>``
block, and must assign the same principal to the same row content regardless of
where the row sits in the file.
"""

from __future__ import annotations

import random
import re
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import add_identity as ai  # noqa: E402

NO_SYSTEM = (
    "<plan>\nRoute this task to the shipped workflow.\n</plan>\n"
    "<user>\nWrite a workflow: Adversarial Review.\n</user>\n"
    "<step>\nworkflow: adversarial_review\n</step>\n<done>\n"
)

WITH_SYSTEM = (
    "<system>\nYou are FerrisRes. Reply in British English.\n</system>\n"
    "<user>\nWhat is 2+3*4?\n</user>\n"
    "<step>\n4\n</step>\n<done>\n"
)

TOOL_ROW = (
    "<user>\nFind the official page for the Berlin weather forecast.\n</user>\n"
    '<step>\n<tool>{"arguments":{"query":"Berlin"},"name":"web_search"}</tool>\n</step>\n'
    "<done>\n"
)


class TransformTests(unittest.TestCase):
    def test_idempotent(self) -> None:
        """A second pass changes nothing beyond the first pass."""
        for row in (NO_SYSTEM, WITH_SYSTEM, TOOL_ROW):
            with self.subTest(row=row[:40]):
                once = ai.transform(row)
                twice = ai.transform(once)
                self.assertEqual(twice, once)

    def test_no_double_system(self) -> None:
        """Every output has exactly one system block, even if the input had one."""
        for row in (NO_SYSTEM, WITH_SYSTEM, TOOL_ROW):
            with self.subTest(row=row[:40]):
                output = ai.transform(row)
                self.assertEqual(output.count("<system>"), 1)
                self.assertEqual(output.count("</system>"), 1)
                self.assertIsNone(
                    re.search(r"</system>.*?<system>", output, re.DOTALL),
                    "two system blocks",
                )

    def test_determinism(self) -> None:
        """Same content gives the same identity, even after a reorder."""
        rows = [NO_SYSTEM, WITH_SYSTEM, TOOL_ROW]
        first = [ai.transform(row) for row in rows]
        second = [ai.transform(row) for row in rows]
        self.assertEqual(first, second)

        shuffled = rows[:]
        random.Random(1234).shuffle(shuffled)
        by_row = {row: ai.transform(row) for row in shuffled}
        for row, expected in zip(rows, first):
            self.assertEqual(by_row[row], expected)

        # The principal is a pure function of the row text.
        self.assertEqual(ai.principal_for(NO_SYSTEM), ai.principal_for(NO_SYSTEM))

    def test_existing_system_keeps_persona_on_agent_line(self) -> None:
        output = ai.transform(WITH_SYSTEM)
        principal = ai.principal_for(WITH_SYSTEM)
        expected = (
            f"<system>\n{ai.DEFAULT_AGENT}> You are FerrisRes. Reply in British English.\n"
            f"</system>\n<user>\n{principal}> What is 2+3*4?\n</user>\n"
            "<step>\n4\n</step>\n<done>\n"
        )
        self.assertEqual(output, expected)

    def test_synthetic_system_has_no_persona(self) -> None:
        output = ai.transform(NO_SYSTEM)
        self.assertTrue(
            output.startswith(f"<system>\n{ai.DEFAULT_AGENT}>\n</system>\n"),
            output[:80],
        )

    def test_identity_never_enters_plan_or_step(self) -> None:
        for row in (NO_SYSTEM, WITH_SYSTEM, TOOL_ROW):
            with self.subTest(row=row[:40]):
                output = ai.transform(row)
                for tag in ("plan", "step"):
                    if f"<{tag}>" not in output:
                        continue
                    inner = ai._block_inner(output, tag)
                    self.assertEqual(ai._speaker_lines(inner), [])

    def test_strip_identity_recovers_input(self) -> None:
        for row in (NO_SYSTEM, WITH_SYSTEM, TOOL_ROW):
            with self.subTest(row=row[:40]):
                self.assertEqual(ai.strip_identity(ai.transform(row)), row)


if __name__ == "__main__":
    unittest.main()
