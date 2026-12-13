#!/usr/bin/env python3
"""Tests for make_schemas.sh, against a stand-in agentic-loop binary.

No real registry, no store and no build: a shell script answers
``capabilities --json`` with a small document.

Run with:
    python3 -m unittest discover -s evals/orchestrator -p 'test_*.py' -v
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "make_schemas.sh"

DOCUMENT = {
    "version": "0.1.0",
    "tools": [
        {
            "name": "file_read",
            "description": "Read a file.",
            "input_schema": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
        {"name": "bash", "description": "Run a command.", "input_schema": {"type": "object"}},
    ],
    "workflows": [{"id": "testing"}, {"id": "release_gate"}],
}


def write_fake_binary(root: Path, body: str) -> Path:
    path = root / "fake-agentic-loop"
    path.write_text("#!/usr/bin/env bash\nset -euo pipefail\n" + body, encoding="utf-8")
    path.chmod(0o755)
    return path


def run_script(*args: str, env: dict | None = None) -> subprocess.CompletedProcess:
    merged = dict(os.environ)
    merged.pop("AGENTIC_LOOP_BIN", None)
    if env:
        merged.update(env)
    return subprocess.run(
        [str(SCRIPT), *args],
        capture_output=True,
        text=True,
        env=merged,
        timeout=60,
        check=False,
    )


class MakeSchemasTests(unittest.TestCase):
    def test_writes_the_report_unchanged(self) -> None:
        with tempfile.TemporaryDirectory(prefix="make-schemas-") as temp:
            root = Path(temp)
            binary = write_fake_binary(
                root, "printf '%s' " + json.dumps(json.dumps(DOCUMENT)) + "\n"
            )
            out = root / "nested" / "capabilities.json"
            result = run_script(str(out), "--bin", str(binary))

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(out.read_text(encoding="utf-8")), DOCUMENT)
            self.assertIn("2 tool schema(s)", result.stderr)
            self.assertIn("2 workflow(s)", result.stderr)

    def test_the_env_var_is_honoured(self) -> None:
        with tempfile.TemporaryDirectory(prefix="make-schemas-") as temp:
            root = Path(temp)
            binary = write_fake_binary(
                root, "printf '%s' " + json.dumps(json.dumps(DOCUMENT)) + "\n"
            )
            out = root / "capabilities.json"
            result = run_script(str(out), env={"AGENTIC_LOOP_BIN": str(binary)})
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(out.exists())

    def test_an_empty_tool_list_is_refused_and_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory(prefix="make-schemas-") as temp:
            root = Path(temp)
            binary = write_fake_binary(root, "printf '%s' '{\"tools\": []}'\n")
            out = root / "capabilities.json"
            result = run_script(str(out), "--bin", str(binary))

            self.assertNotEqual(result.returncode, 0)
            self.assertIn("no tools", result.stderr)
            self.assertFalse(out.exists())

    def test_malformed_output_is_refused(self) -> None:
        with tempfile.TemporaryDirectory(prefix="make-schemas-") as temp:
            root = Path(temp)
            binary = write_fake_binary(root, "printf '%s' 'not json'\n")
            out = root / "capabilities.json"
            result = run_script(str(out), "--bin", str(binary))

            self.assertNotEqual(result.returncode, 0)
            self.assertIn("not JSON", result.stderr)
            self.assertFalse(out.exists())

    def test_a_failing_binary_stops_the_script(self) -> None:
        with tempfile.TemporaryDirectory(prefix="make-schemas-") as temp:
            root = Path(temp)
            binary = write_fake_binary(root, "echo 'boom' >&2\nexit 7\n")
            out = root / "capabilities.json"
            result = run_script(str(out), "--bin", str(binary))

            self.assertNotEqual(result.returncode, 0)
            self.assertIn("failed", result.stderr)
            self.assertFalse(out.exists())

    def test_a_missing_binary_is_named(self) -> None:
        with tempfile.TemporaryDirectory(prefix="make-schemas-") as temp:
            out = Path(temp) / "capabilities.json"
            result = run_script(str(out), "--bin", str(Path(temp) / "nope"))
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("binary not found", result.stderr)

    def test_the_output_is_accepted_by_the_scorer(self) -> None:
        """The produced file is a --schemas input, not just JSON on disk."""
        import importlib.util

        spec = importlib.util.spec_from_file_location("score_gate", HERE / "score_gate.py")
        score_gate = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = score_gate
        spec.loader.exec_module(score_gate)

        with tempfile.TemporaryDirectory(prefix="make-schemas-") as temp:
            root = Path(temp)
            binary = write_fake_binary(
                root, "printf '%s' " + json.dumps(json.dumps(DOCUMENT)) + "\n"
            )
            out = root / "capabilities.json"
            self.assertEqual(run_script(str(out), "--bin", str(binary)).returncode, 0)
            schemas, workflows, source, error = score_gate.load_capabilities(out)

        self.assertIsNone(error)
        self.assertEqual(sorted(schemas), ["bash", "file_read"])
        self.assertEqual(workflows, {"testing", "release_gate"})
        self.assertEqual(source, str(out))


if __name__ == "__main__":
    unittest.main()
