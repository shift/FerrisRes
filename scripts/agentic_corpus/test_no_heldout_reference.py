"""Tests for held-out workflow leakage in the procedure dataset.

Run from the repository root:

    python3 -m unittest scripts/agentic_corpus/test_no_heldout_reference.py -v

The detector tests always run.  The dataset test reads the built v8 file from
``$PROCEDURE_V8_JSONL``, ``.work/v8/agentic_procedure.jsonl`` or
``data/agentic_procedure.jsonl`` and is skipped when none exists.

A row fails when it contains one of the ten held-out ``Feature:`` names, the
full held-out ``Description:`` text, or a held-out id used as a workflow
answer/tool argument.  A bare ordinary word is explicitly exempt: ``testing``
as a verb and ``research`` as a topic are not workflow references.

``SemanticDetectorTest`` covers the paraphrase the name detector cannot see:
token-set Jaccard and a shared distinctive phrase, with a fixture that must be
rejected and generic rows that must be kept.  The thresholds are recorded in
``heldout_similarity`` and pinned here.
"""

from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

import build_procedure_v8 as v8  # noqa: E402
import heldout_similarity as similarity  # noqa: E402

FIXTURE = HERE / "held_out_workflows.json"
SEMANTIC_FIXTURES = HERE / "heldout_semantic_fixtures.json"

CANDIDATES = (
    Path(os.environ["PROCEDURE_V8_JSONL"])
    if os.environ.get("PROCEDURE_V8_JSONL")
    else None,
    REPO / ".work" / "v8" / "agentic_procedure.jsonl",
    REPO / "data" / "agentic_procedure.jsonl",
)


def dataset_path() -> Path | None:
    for candidate in CANDIDATES:
        if candidate is not None and candidate.exists():
            return candidate
    return None


class DetectorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.held_out = {item["id"]: item
                        for item in v8.load_held_out_info(FIXTURE)}

    def assert_reference(self, text: str, workflow_id: str) -> None:
        self.assertIsNotNone(
            v8.reference_kind(text, self.held_out[workflow_id]),
            f"{workflow_id} not detected in {text!r}",
        )

    def assert_clean(self, text: str, workflow_id: str) -> None:
        self.assertIsNone(
            v8.reference_kind(text, self.held_out[workflow_id]),
            f"{workflow_id} falsely detected in {text!r}",
        )

    def test_heldout_feature_name_is_rejected(self) -> None:
        for workflow_id in ("organise_files", "testing", "release_gate"):
            feature = self.held_out[workflow_id]["feature"]
            self.assert_reference(f"Route this task: {feature}.", workflow_id)

    def test_heldout_id_as_answer_is_rejected(self) -> None:
        for workflow_id in ("adversarial_review", "testing", "recordings_gc"):
            self.assert_reference(
                f"<step>\nworkflow: {workflow_id}\n</step>", workflow_id)

    def test_heldout_id_in_workflow_tool_argument_is_rejected(self) -> None:
        for workflow_id in ("conflict_resolution", "testing"):
            self.assert_reference(
                f'{{"workflow":"{workflow_id}"}}', workflow_id)

    def test_heldout_description_is_rejected(self) -> None:
        for workflow_id in ("organise_files", "recordings_gc", "sleep_cycle"):
            description = self.held_out[workflow_id]["description"]
            self.assert_reference(description, workflow_id)

    def test_ambiguous_ordinary_words_are_exempt(self) -> None:
        # "testing" as a verb, with no workflow noun and no answer.
        self.assert_clean("The engineer is testing the parser.", "testing")
        self.assert_clean("Start testing the build after lunch.", "testing")
        # "research" as an ordinary topic, not the "Web research" feature.
        self.assert_clean("Research topics and gather information.",
                          "web_research")

    def test_ambiguous_id_is_rejected_in_workflow_context(self) -> None:
        self.assert_reference("Queue the testing workflow to the diff.",
                              "testing")
        self.assert_reference("Delegate a testing task for the build.",
                              "testing")


class SemanticDetectorTest(unittest.TestCase):
    """The name detector cannot see a paraphrase; this one must."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.held_out = {item["id"]: item
                        for item in v8.load_held_out_info(FIXTURE)}
        cls.fixtures = json.loads(
            SEMANTIC_FIXTURES.read_text(encoding="utf-8"))["rows"]

    def test_fixture_scores_match_the_decision(self) -> None:
        for fixture in self.fixtures:
            workflow = self.held_out[fixture["workflow"]]
            score, phrase, _ = similarity.score_row(fixture["text"], workflow)
            flagged = similarity.is_flagged(score, phrase)
            self.assertEqual(flagged, fixture["expect_flag"],
                             f"{fixture['id']}: score {score:.3f}, "
                             f"phrase {phrase}")
            if fixture["reason"] == "jaccard":
                self.assertGreaterEqual(score, similarity.JACCARD_THRESHOLD)
            if fixture["reason"] == "phrase":
                self.assertTrue(phrase)

    def test_paraphrased_description_is_rejected(self) -> None:
        fixture = next(item for item in self.fixtures
                       if item["id"] == "paraphrased-description")
        score, _, _ = similarity.score_row(
            fixture["text"], self.held_out[fixture["workflow"]])
        self.assertGreaterEqual(score, similarity.JACCARD_THRESHOLD)

    def test_renamed_workflow_002_is_rejected_by_phrase(self) -> None:
        fixture = next(item for item in self.fixtures
                       if item["id"] == "renamed-workflow-002")
        _, phrase, _ = similarity.score_row(
            fixture["text"], self.held_out[fixture["workflow"]])
        self.assertGreaterEqual(len(phrase), similarity.MIN_PHRASE_WORDS)

    def test_generic_words_are_not_flagged(self) -> None:
        for fixture in self.fixtures:
            if fixture["expect_flag"]:
                continue
            workflow = self.held_out[fixture["workflow"]]
            score, phrase, _ = similarity.score_row(fixture["text"], workflow)
            self.assertFalse(similarity.is_flagged(score, phrase),
                             fixture["id"])

    def test_threshold_is_documented_and_fixed(self) -> None:
        self.assertEqual(similarity.JACCARD_THRESHOLD, 0.55)
        self.assertEqual(similarity.MIN_PHRASE_WORDS, 6)


class DatasetTest(unittest.TestCase):
    def test_no_heldout_reference_in_v8(self) -> None:
        path = dataset_path()
        if path is None:
            self.skipTest("v8 dataset not present; set PROCEDURE_V8_JSONL")
        held_out = v8.load_held_out_info(FIXTURE)
        rows = v8.read_jsonl(path)
        self.assertEqual(len(rows), v8.EXPECTED_V8_ROWS, path)
        hits = []
        for index, row in enumerate(rows):
            for info in held_out:
                kind = v8.reference_kind(row["text"], info)
                if kind is not None:
                    hits.append((index, info["id"], kind,
                                 row["text"][:160]))
        self.assertEqual(hits, [], f"{len(hits)} held-out references in {path}")

    def test_generic_research_rows_are_still_present(self) -> None:
        path = dataset_path()
        if path is None:
            self.skipTest("v8 dataset not present; set PROCEDURE_V8_JSONL")
        info = next(item for item in v8.load_held_out_info(FIXTURE)
                    if item["id"] == "web_research")
        rows = v8.read_jsonl(path)
        generic = [row for row in rows
                   if "research" in row["text"].lower()
                   and v8.reference_kind(row["text"], info) is None]
        self.assertTrue(generic, "the transform removed ordinary research rows")


if __name__ == "__main__":
    unittest.main()
