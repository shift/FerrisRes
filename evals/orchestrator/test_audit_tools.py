#!/usr/bin/env python3
"""Unit tests for audit_tools.py on synthetic workflow fixtures.

The fixtures are deliberately small so a failure names one rule, not a corpus.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import audit_tools as audit  # noqa: E402

ALLOW = {
    "bash",
    "done",
    "failed",
    "file_edit",
    "file_read",
    "memory_query",
    "memory_store",
    "workspace_create",
}


def workflow(body: str) -> str:
    return "@workflow\nFeature: Fixture\n  Description: synthetic\n\n" + body


class ParseTests(unittest.TestCase):
    def test_tools_block_with_nested_usage_keeps_later_entries(self) -> None:
        step = workflow(
            "  @state.work\n"
            "  Scenario: Work\n"
            "    Given: a task\n"
            "    Tools:\n"
            "      workspace_create:\n"
            "        Usage: workspace_create --task-id {{task_id}}\n"
            "      bash:\n"
            "      file_read:\n"
        )
        states = audit.split_states(step)
        self.assertEqual(len(states), 1)
        self.assertEqual(states[0]["tools"], ["workspace_create", "bash", "file_read"])

    def test_tools_block_stops_at_the_next_section(self) -> None:
        step = workflow(
            "  @state.work\n"
            "  Scenario: Work\n"
            "    When: Call bash\n"
            "    Tools:\n"
            "      bash:\n"
            "\n"
            "  @state.done\n"
            "  Scenario: Complete\n"
            "    Given: it is finished\n"
        )
        states = audit.split_states(step)
        self.assertEqual([s["name"] for s in states], ["work", "done"])
        self.assertEqual(states[0]["tools"], ["bash"])
        self.assertEqual(states[1]["tools"], [])


class ClassificationTests(unittest.TestCase):
    def test_explicit_call_missing_from_tools_is_contradictory(self) -> None:
        step = workflow(
            "  @state.work\n"
            "  Scenario: Work\n"
            "    Given: a task\n"
            "    When: Call memory_query with entity_type \"task\" and limit 1\n"
            "    Then: Call done with the result\n"
            "    Tools:\n"
            "      bash:\n"
            "      done:\n"
        )
        record = audit.classify_workflow(
            "fixture", 0, step, ALLOW, ALLOW | {"bash", "done"}
        )
        self.assertEqual(record["severity"], "contradictory")
        missing = {(x["state"], x["tool"]) for x in record["classes"]["a_missing_tool"]}
        self.assertIn(("work", "memory_query"), missing)
        self.assertIn("bash", record["classes"]["b_unused_tool"])

    def test_negated_tool_is_not_a_call(self) -> None:
        step = workflow(
            "  @state.work\n"
            "  Scenario: Read-only work\n"
            "    When: This step is read-only: never call memory_store and never use bash\n"
            "    Then: Call done\n"
            "    Tools:\n"
            "      done:\n"
        )
        record = audit.classify_workflow(
            "fixture", 0, step, ALLOW, ALLOW | {"done"}
        )
        self.assertEqual(record["classes"]["a_missing_tool"], [])
        self.assertEqual(record["severity"], "benign")

    def test_operation_gate_json_argument_is_not_a_call(self) -> None:
        step = workflow(
            "  @state.gate\n"
            "  Scenario: Gate\n"
            "    When: Call operation_gate with the action shape "
            "{\"tool\": \"file_edit\", \"targets\": []}\n"
            "    Then: Call done\n"
            "    Tools:\n"
            "      operation_gate:\n"
            "      done:\n"
        )
        allow = ALLOW | {"operation_gate"}
        record = audit.classify_workflow("fixture", 0, step, allow, allow)
        self.assertEqual(record["classes"]["a_missing_tool"], [])

    def test_invented_declared_tool_is_contradictory(self) -> None:
        step = workflow(
            "  @state.work\n"
            "  Scenario: Work\n"
            "    When: Call totally_fake_tool to do the work\n"
            "    Then: Call done\n"
            "    Tools:\n"
            "      totally_fake_tool:\n"
            "      done:\n"
        )
        known = ALLOW | {"totally_fake_tool", "done"}
        record = audit.classify_workflow("fixture", 0, step, ALLOW, known)
        self.assertEqual(record["severity"], "contradictory")
        self.assertIn(
            {"tool": "totally_fake_tool", "kind": "invented"},
            record["classes"]["d_unknown_tool"],
        )

    def test_dynamic_mcp_name_is_not_invented(self) -> None:
        step = workflow(
            "  @state.work\n"
            "  Scenario: Work\n"
            "    When: Call mcp__tickets__list_open\n"
            "    Then: Call done\n"
            "    Tools:\n"
            "      mcp__tickets__list_open:\n"
            "      done:\n"
        )
        known = ALLOW | {"mcp__tickets__list_open", "done"}
        record = audit.classify_workflow("fixture", 0, step, ALLOW, known)
        self.assertNotEqual(record["severity"], "contradictory")
        self.assertEqual(
            record["classes"]["d_unknown_tool"],
            [{"tool": "mcp__tickets__list_open", "kind": "dynamic_mcp"}],
        )

    def test_state_that_names_no_mechanism_is_untestable(self) -> None:
        step = workflow(
            "  @state.classify\n"
            "  Scenario: Classify\n"
            "    When: Put each task in exactly one bucket\n"
            "    Tools:\n"
            "      bash:\n"
        )
        record = audit.classify_workflow(
            "fixture", 0, step, ALLOW, ALLOW | {"bash"}
        )
        self.assertEqual(
            record["classes"]["c_no_mechanism"],
            [{"state": "classify", "kind": "untestable",
              "evidence": "When: Put each task in exactly one bucket"}],
        )
        self.assertEqual(record["severity"], "ambiguous")

    def test_verb_inference_finds_a_missing_runner(self) -> None:
        step = workflow(
            "  @state.test\n"
            "  Scenario: Test\n"
            "    When: Run the workspace test suite\n"
            "    Then: Call done\n"
            "    Tools:\n"
            "      done:\n"
        )
        record = audit.classify_workflow(
            "fixture", 0, step, ALLOW, ALLOW | {"done"}
        )
        self.assertEqual(record["severity"], "ambiguous")
        patterns = {x["pattern"] for x in record["classes"]["a_inferred_tool"]}
        self.assertTrue(any(p.startswith("run tests") for p in patterns), patterns)

    def test_clean_workflow_is_benign(self) -> None:
        step = workflow(
            "  @state.work\n"
            "  Scenario: Work\n"
            "    When: Call bash to run the test suite\n"
            "    Then: Call done\n"
            "    Tools:\n"
            "      bash:\n"
            "      done:\n"
        )
        record = audit.classify_workflow(
            "fixture", 0, step, ALLOW, ALLOW | {"bash", "done"}
        )
        self.assertEqual(record["severity"], "benign")
        self.assertEqual(record["classes"]["a_missing_tool"], [])


class PatchTests(unittest.TestCase):
    def test_patch_adds_an_explicitly_called_tool(self) -> None:
        step = workflow(
            "  @state.work\n"
            "  Scenario: Work\n"
            "    When: Call memory_query with entity_type \"task\"\n"
            "    Then: Call done\n"
            "    Tools:\n"
            "      done:\n"
        )
        record = audit.classify_workflow(
            "fixture", 0, step, ALLOW, ALLOW | {"done"}
        )
        corrected, changes = audit.rewrite_workflow(step, record, ALLOW)
        self.assertIn({"state": "work", "action": "add", "tool": "memory_query"}, changes)
        self.assertIn("      memory_query:", corrected)

    def test_patch_is_idempotent(self) -> None:
        step = workflow(
            "  @state.work\n"
            "  Scenario: Work\n"
            "    When: Call memory_query with entity_type \"task\"\n"
            "    Tools:\n"
            "      done:\n"
        )
        record = audit.classify_workflow(
            "fixture", 0, step, ALLOW, ALLOW | {"done"}
        )
        once, _ = audit.rewrite_workflow(step, record, ALLOW)
        record_two = audit.classify_workflow(
            "fixture", 0, once, ALLOW, ALLOW | {"done", "memory_query"}
        )
        twice, changes_two = audit.rewrite_workflow(once, record_two, ALLOW)
        self.assertEqual(twice, once)
        self.assertEqual(changes_two, [])


if __name__ == "__main__":
    unittest.main()
