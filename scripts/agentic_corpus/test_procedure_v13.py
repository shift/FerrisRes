"""Tests for procedure dataset v13: remove the semantic held-out duplicate.

Version 13 is version 12 minus one reviewed row: ``workflow-002``
("web-research-report"), which paraphrases the held-out ``web_research``
description without naming it.  Every other row is byte-identical, in the same
order.

Run from the repository root:

    python3 -m unittest scripts.agentic_corpus.test_procedure_v13.py -v

The dataset tests read the v12 input from ``$PROCEDURE_V13_V12_JSONL`` or
``.work/v13/agentic_procedure-v12.jsonl`` and the v13 build from
``$PROCEDURE_V13_JSONL`` or ``.work/v13/agentic_procedure-v13.jsonl``.  They
are skipped when a file is absent.
"""

from __future__ import annotations

import hashlib
import os
import sys
import unittest
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

import build_procedure_v7 as v7  # noqa: E402
import build_procedure_v8 as v8  # noqa: E402
import build_procedure_v13 as v13  # noqa: E402
import heldout_similarity as similarity  # noqa: E402

FIXTURE = HERE / "held_out_workflows.json"


def env_path(name: str) -> Path | None:
    value = os.environ.get(name)
    return Path(value) if value else None


def find(candidates: tuple[Path | None, ...]) -> Path | None:
    for candidate in candidates:
        if candidate is not None and candidate.exists():
            return candidate
    return None


V12_CANDIDATES = (
    env_path("PROCEDURE_V13_V12_JSONL"),
    REPO / ".work" / "v13" / "agentic_procedure-v12.jsonl",
)
V13_CANDIDATES = (
    env_path("PROCEDURE_V13_JSONL"),
    REPO / ".work" / "v13" / "agentic_procedure-v13.jsonl",
)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class ReviewTest(unittest.TestCase):
    def flag(self, row_index: int, workflow_id: str) -> similarity.Flag:
        return similarity.Flag(row_index, workflow_id, 0.61, (), "")

    def test_approved_flag_is_accepted(self) -> None:
        flags = v13.review([self.flag(2198, "web_research")])
        self.assertEqual(len(flags), 1)

    def test_unapproved_row_is_refused(self) -> None:
        with self.assertRaises(AssertionError):
            v13.review([self.flag(2199, "web_research")])

    def test_unapproved_workflow_on_the_approved_row_is_refused(self) -> None:
        with self.assertRaises(AssertionError):
            v13.review([self.flag(2198, "sleep_cycle")])

    def test_missing_approved_flag_is_refused(self) -> None:
        with self.assertRaises(AssertionError):
            v13.review([])


class DatasetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.v12_path = find(V12_CANDIDATES)
        cls.v13_path = find(V13_CANDIDATES)
        if cls.v12_path is None or cls.v13_path is None:
            raise unittest.SkipTest("v13 build input or output absent")
        cls.v12_rows = v13.read_jsonl(cls.v12_path)
        cls.rows = v13.read_jsonl(cls.v13_path)
        cls.held_out = v8.load_held_out_info(FIXTURE)

    def test_file_hash_and_size_are_pinned(self) -> None:
        data = self.v13_path.read_bytes()
        self.assertEqual(len(data), v13.V13_BYTES)
        self.assertEqual(hashlib.sha256(data).hexdigest(), v13.V13_SHA256)

    def test_counts(self) -> None:
        self.assertEqual(len(self.v12_rows), 2_466)
        self.assertEqual(len(self.rows), 2_465)
        self.assertEqual(len(self.rows), v13.EXPECTED_V13_ROWS)

    def test_one_system_body(self) -> None:
        bodies = {v13.v11.system_body(row["text"]) for row in self.rows}
        self.assertEqual(bodies, {v13.IDENTITY_PREFIX + v13.PERSONA})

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
            self.assertFalse(v13.v11.has_trailing_content(row["text"]), index)

    def test_frozen_tags_only(self) -> None:
        for index, row in enumerate(self.rows):
            self.assertEqual(
                v7.tag_names(row["text"]) - v7.FROZEN_TAGS, set(), index)

    def test_no_exact_held_out_reference(self) -> None:
        for index, row in enumerate(self.rows):
            hits = [info["id"] for info in self.held_out
                    if v8.reference_kind(row["text"], info) is not None]
            self.assertEqual(hits, [], index)

    def test_no_semantic_held_out_reference(self) -> None:
        self.assertEqual(similarity.scan_rows(self.rows, self.held_out), [])

    def test_no_duplicate_hash(self) -> None:
        hashes = [sha256_text(row["text"]) for row in self.rows]
        self.assertEqual(len(hashes), len(set(hashes)))
        self.assertEqual(Counter(hashes).most_common(1)[0][1], 1)

    def test_retained_rows_are_byte_identical(self) -> None:
        expected = [row for index, row in enumerate(self.v12_rows)
                    if index not in v13.APPROVED_REMOVALS]
        self.assertEqual(len(expected), len(self.rows))
        for index, (source, out) in enumerate(zip(expected, self.rows)):
            self.assertEqual(out["text"], source["text"], index)

    def test_v12_flags_exactly_the_reviewed_row(self) -> None:
        flags = similarity.scan_rows(self.v12_rows, self.held_out)
        self.assertEqual(
            [(flag.row_index, flag.workflow_id) for flag in flags],
            [(2198, "web_research")])
        flag = flags[0]
        self.assertIn("a question on the web and", " ".join(flag.phrase))
        # The phrase, not the Jaccard score, is what catches this rename.
        self.assertLess(flag.jaccard, similarity.JACCARD_THRESHOLD)

    def test_removed_row_is_workflow_002(self) -> None:
        removed = [self.v12_rows[index] for index in v13.APPROVED_REMOVALS]
        self.assertIn("Feature: web-research-report", removed[0]["text"])
        self.assertNotIn("web-research-report",
                         "".join(row["text"] for row in self.rows))

    def test_removed_rows_hash_is_pinned(self) -> None:
        removed = "".join(self.v12_rows[index]["text"]
                          for index in sorted(v13.APPROVED_REMOVALS))
        self.assertEqual(sha256_text(removed), v13.REMOVED_ROWS_SHA256)


if __name__ == "__main__":
    unittest.main()
