"""Parity and shape tests for the agentic corpus generator.

Run from the repository root:

    python3 -m unittest discover -s scripts/agentic_corpus -p 'test_*.py'

The golden fixture is the contract. `test_fixture_is_byte_identical` uses the
same input as the Rust test `golden_principal_fixture_is_the_contract` in
`src/training/dataset.rs` and compares the **complete rendered string**,
including JSON key order, newlines and the trailing newline. The Python
renderer deliberately sorts JSON keys and uses compact separators, the same
rule serde_json follows, so no span-only fallback is needed today.

If that ever stops being true, replace this test with a span comparison and
state here exactly what is compared (system/user blocks, speaker lines, step
counts) and which byte differed, rather than loosening the assertion silently.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import generate  # noqa: E402

FIXTURE = REPO_ROOT / "tests" / "fixtures" / "agentic-principal.golden.txt"


def fixture_input() -> dict:
    """The exact input of the Rust golden test, identity included."""
    return {
        "messages": [
            {
                "role": "system",
                "content": "You are FerrisRes. Reply in British English.",
            },
            {"role": "user", "content": "What is 2+3*4?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "name": "math_eval",
                        "arguments": {"expression": "2+3*4"},
                    }
                ],
            },
            {"role": "tool", "content": "14"},
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "math_eval",
                    "parameters": {"type": "object"},
                },
            }
        ],
        "agent": "ferrisres!service@ferrisres",
        "principal": "alice!approver+admin@ferrisres",
    }


class GoldenParityTest(unittest.TestCase):
    def test_fixture_is_byte_identical(self) -> None:
        expected = FIXTURE.read_text(encoding="utf-8")
        data = fixture_input()
        rendered = generate.render_agentic(
            data["messages"],
            tools=data["tools"],
            reasoning=None,
            agent=data["agent"],
            principal=data["principal"],
        )
        self.assertEqual(rendered, expected)

    def test_renderer_places_identity_on_system_and_user_only(self) -> None:
        data = fixture_input()
        rendered = generate.render_agentic(
            data["messages"],
            tools=data["tools"],
            agent=data["agent"],
            principal=data["principal"],
        )
        self.assertTrue(
            rendered.startswith(
                "<system>\nferrisres!service@ferrisres> You are FerrisRes."
            )
        )
        self.assertIn(
            "<user>\nalice!approver+admin@ferrisres> What is 2+3*4?\n</user>",
            rendered,
        )
        step = rendered[rendered.index("<step>") : rendered.index("</step>")]
        self.assertNotIn("ferrisres!", step)
        self.assertNotIn("alice!", step)

    def test_renderer_synthesises_identity_only_system_without_a_persona(self) -> None:
        rendered = generate.render_agentic(
            [{"role": "user", "content": "Hi."}],
            agent="ferrisres!service@ferrisres",
            principal="bob!member@ferrisres",
        )
        self.assertTrue(
            rendered.startswith(
                "<system>\nferrisres!service@ferrisres>\n</system>\n"
            ),
            rendered,
        )


class CorpusShapeTest(unittest.TestCase):
    def test_every_agentic_record_has_exactly_one_v2_system_and_user(self) -> None:
        records = generate.build_templates()
        report = generate.verify_agentic_records(records)
        self.assertEqual(report["errors"], [], "\n".join(report["errors"]))
        self.assertGreater(report["records"], 0)

    def test_principals_cycle_the_closed_role_set(self) -> None:
        records = generate.build_templates()
        report = generate.verify_agentic_records(records)
        for role in generate.ROLE_ORDER:
            self.assertGreater(
                report["roles"][role],
                0,
                f"no agentic record uses the `{role}` role",
            )

    def test_agentic_records_use_only_frozen_tags(self) -> None:
        records = generate.build_templates()
        report = generate.verify_agentic_records(records)
        unknown = set(report["tags"]) - generate.ALLOWED_TAGS
        self.assertEqual(unknown, set())

    def test_each_seed_gets_a_stable_principal(self) -> None:
        first = generate.build_templates()
        second = generate.build_templates()
        self.assertEqual(
            [generate.jcs(record) for record in first],
            [generate.jcs(record) for record in second],
        )

    def test_persona_records_teach_the_no_self_prefix_rule(self) -> None:
        checked = 0
        for record in generate.build_templates():
            if "messages" not in record:
                continue
            system = next(
                message
                for message in record["messages"]
                if message.get("role") == "system"
            )
            content = system.get("content") or ""
            self.assertEqual(
                content.count(generate.NO_SELF_PREFIX),
                1,
                f"{record['source']} must teach the rule exactly once",
            )
            self.assertNotIn("<plan>", content, record["source"])
            checked += 1
        self.assertGreater(checked, 0)


if __name__ == "__main__":
    unittest.main()
