#!/usr/bin/env python3
"""Build procedure dataset v8 by removing held-out workflow leakage from v7.

Version 7 still contained 79 rows that reference one of the ten workflows the
routing gate holds out.  They are of two shapes:

* the ten ``Write a workflow: <Feature> — <Description>`` routing rows, one per
  shipped workflow, whose prompt names the held-out workflow and whose answer
  is its id; and
* 69 ``Queue`` / ``Delegate`` / ``Start`` delegate rows whose prompt or tool
  arguments name a held-out workflow id (``organise_files`` and friends, or
  the plain word ``testing`` in a workflow context).

This transform reads the v7 file and removes exactly those rows.  Everything
else is copied byte for byte.  There is no clock, no random source and no
network, so two runs on the same input are byte-identical.

The held-out ids, ``Feature:`` names and ``Description:`` texts come from
``held_out_workflows.json``, which was copied from the routing gate's
``held-out.json`` and the shipped ``examples/workflows/<id>.workflow`` corpus.

Usage:
    python3 scripts/agentic_corpus/build_procedure_v8.py \
        --v7 .work/v8/agentic_procedure-v7.jsonl \
        --held-out-info scripts/agentic_corpus/held_out_workflows.json \
        --out .work/v8/agentic_procedure.jsonl

Run the checks:
    python3 -m unittest scripts/agentic_corpus/test_no_heldout_reference.py -v
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import selfware  # noqa: E402
import build_procedure_v7 as v7  # noqa: E402

EXPECTED_V7_ROWS = 2_368
V7_RETAINED = 2_148
V7_RECOGNITION = 16
V7_SELFWARE = 204
EXPECTED_V8_ROWS = 2_289
EXPECTED_REMOVALS = {
    "adversarial_review": 19,
    "conflict_resolution": 19,
    "organise_files": 19,
    "recordings_gc": 1,
    "release_gate": 1,
    "sleep_cycle": 1,
    "staged_handoff": 1,
    "stale_build_artifact": 1,
    "testing": 16,
    "web_research": 1,
}

# Ids that are also ordinary English words.  A bare occurrence is not a
# workflow reference: "testing the parser" must stay.  These ids are flagged
# only when the text names a workflow, a workflow task, or an answer.
AMBIGUOUS_WORD_IDS = {"testing"}

WORKFLOW_CONTEXT_PATTERNS = (
    # <step>\nworkflow: testing\n</step>
    r"workflow:\s*{id}\b",
    # {"name":"delegate_workflow","arguments":{"workflow":"testing"}}
    r'"workflow"\s*:\s*"{id}"',
    # "the testing workflow", "a testing task", "testing_workflow"
    r"\b{id}(?:_workflow|\s+workflow|\s+task)\b",
)


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_held_out_info(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    workflows = data["workflows"] if isinstance(data, dict) else data
    required = {"id", "feature", "description"}
    for item in workflows:
        missing = required - item.keys()
        if missing:
            raise ValueError(f"held-out entry missing {sorted(missing)}: {item}")
    return workflows


def reference_kind(text: str, info: dict) -> str | None:
    """Return the kind of held-out reference in ``text``, or ``None``.

    The Feature name, the full Description and a workflow-context id are
    specific.  A bare id that is also an ordinary word (``testing``) is not,
    and is exempt unless it appears next to a workflow noun or tool argument.
    """
    feature = info["feature"]
    if feature in text or feature.lower() in text.lower():
        return "feature"
    description = info["description"]
    if description and description in text:
        return "description"

    workflow_id = info["id"]
    if workflow_id in AMBIGUOUS_WORD_IDS:
        for pattern in WORKFLOW_CONTEXT_PATTERNS:
            if re.search(pattern.format(id=re.escape(workflow_id)), text,
                         re.IGNORECASE):
                return "id-in-workflow-context"
        return None

    if re.search(r"(?<![A-Za-z0-9_])" + re.escape(workflow_id) +
                 r"(?![A-Za-z0-9_])", text):
        return "id"
    return None


def classify_v7_rows(rows: list[dict]) -> list[dict]:
    """Attach the v7 family label to each row from its shipped position."""
    if len(rows) != EXPECTED_V7_ROWS:
        raise AssertionError(f"v7 rows: {len(rows)} != {EXPECTED_V7_ROWS}")
    labelled = []
    for index, row in enumerate(rows):
        if index < V7_RETAINED:
            family = "tools/prose"
        elif index < V7_RETAINED + V7_RECOGNITION:
            family = "recognition"
        else:
            family = "selfware"
        labelled.append({"family": family, "text": row["text"]})
    counts = {name: 0 for name in ("tools/prose", "recognition", "selfware")}
    for row in labelled:
        counts[row["family"]] += 1
    if counts != {"tools/prose": V7_RETAINED,
                  "recognition": V7_RECOGNITION,
                  "selfware": V7_SELFWARE}:
        raise AssertionError(f"v7 family counts: {counts}")
    return labelled


def find_leaks(rows: list[dict], held_out: list[dict]) -> list[dict]:
    leaks = []
    for index, row in enumerate(rows):
        hits = [info["id"] for info in held_out
                if reference_kind(row["text"], info) is not None]
        if hits:
            leaks.append({"index": index, "ids": hits, "text": row["text"]})
    return leaks


def build_dataset(rows: list[dict], held_out: list[dict]) -> tuple[list[dict], list[dict]]:
    """Return the retained rows and the leaks, in v7 order."""
    leaks = find_leaks(rows, held_out)
    removed = {leak["index"] for leak in leaks}
    kept = [row for index, row in enumerate(rows) if index not in removed]
    return kept, leaks


def tag_names(text: str) -> set[str]:
    return set(v7.TAG_RE.findall(text))


def duplicate_hashes(rows: list[dict]) -> set[str]:
    """Hashes that occur more than once."""
    hashes = [v7.sha256_text(row["text"]) for row in rows]
    return {digest for digest, count in Counter(hashes).items() if count > 1}


def duplicate_extra_rows(rows: list[dict]) -> int:
    """Rows beyond the first in each duplicate group."""
    hashes = [v7.sha256_text(row["text"]) for row in rows]
    return len(hashes) - len(set(hashes))


def validate(v7_rows: list[dict], rows: list[dict], leaks: list[dict],
             held_out: list[dict]) -> dict:
    """Check the v7 invariants on the v8 output.  Raise on the first violation."""
    if len(leaks) != sum(EXPECTED_REMOVALS.values()):
        raise AssertionError(
            f"removed {len(leaks)} rows != {sum(EXPECTED_REMOVALS.values())}"
        )
    if len(rows) != EXPECTED_V8_ROWS:
        raise AssertionError(f"v8 rows: {len(rows)} != {EXPECTED_V8_ROWS}")
    if {row["family"] for row in rows} - {"tools/prose", "recognition", "selfware"}:
        raise AssertionError("unexpected family in v8")

    removed_indexes = {leak["index"] for leak in leaks}
    if any(index >= V7_RETAINED for index in removed_indexes):
        raise AssertionError("removed a recognition or self-ware row")

    per_workflow = {item["id"]: 0 for item in held_out}
    for leak in leaks:
        if len(leak["ids"]) != 1:
            raise AssertionError(f"row {leak['index']} matches {leak['ids']}")
        per_workflow[leak["ids"][0]] += 1
    # Every removed row must actually contain a held-out reference.
    for leak in leaks:
        text = leak["text"]
        info = next(item for item in held_out if item["id"] == leak["ids"][0])
        if reference_kind(text, info) is None:
            raise AssertionError(f"row {leak['index']} removed without a reference")
    if per_workflow != EXPECTED_REMOVALS:
        raise AssertionError(f"per-workflow removals {per_workflow} != {EXPECTED_REMOVALS}")

    # No retained row changed and no retained row disappeared.
    expected = [row["text"] for index, row in enumerate(v7_rows)
                if index not in removed_indexes]
    if [row["text"] for row in rows] != expected:
        raise AssertionError("a retained row changed or disappeared")

    seen_tags: set[str] = set()
    for index, row in enumerate(rows):
        text = row["text"]
        if text.count("<system>") != 1 or text.count("</system>") != 1:
            raise AssertionError(f"row {index}: not one <system>")
        if text.count("<user>") != 1 or text.count("</user>") != 1:
            raise AssertionError(f"row {index}: not one <user>")
        if text.count("<step>") != 1 or text.count("</step>") != 1:
            raise AssertionError(f"row {index}: not one <step>")
        for label, pattern in (("system", v7.SYSTEM_BLOCK), ("user", v7.USER_BLOCK)):
            block = pattern.search(text)
            if block is None:
                raise AssertionError(f"row {index}: no {label} block")
            speakers = [line for line in block.group(1).split("\n")
                        if v7.SPEAKER.match(line)]
            if len(speakers) != 1:
                raise AssertionError(
                    f"row {index}: {label} has {len(speakers)} speaker lines")
        step = v7.STEP_BLOCK.search(text)
        if step is None or v7.SPEAKER.search(step.group(1)):
            raise AssertionError(f"row {index}: speaker line in <step>")
        for plan in v7.PLAN_BLOCK.finditer(text):
            if v7.SPEAKER.search(plan.group(1)):
                raise AssertionError(f"row {index}: speaker line in <plan>")
        tags = tag_names(text)
        if not tags <= v7.FROZEN_TAGS:
            raise AssertionError(
                f"row {index}: non-frozen tags {sorted(tags - v7.FROZEN_TAGS)}")
        seen_tags |= tags
        if row["family"] == "selfware":
            for banned in selfware.BANNED_STRINGS + selfware.CONCRETE_TOOL_NAMES:
                if banned in text:
                    raise AssertionError(
                        f"row {index}: self-ware banned string {banned!r}")
        for info in held_out:
            if reference_kind(text, info) is not None:
                raise AssertionError(
                    f"row {index}: held-out reference {info['id']} survived")

    # Removal cannot introduce a duplicate.  Every duplicate hash in v8 must
    # already have been duplicated in v7.
    old_dupes = duplicate_hashes(v7_rows)
    new_dupes = duplicate_hashes(rows)
    if new_dupes - old_dupes:
        raise AssertionError("transform introduced a duplicate row")

    return {
        "rows": len(rows),
        "removed": len(leaks),
        "per_workflow": per_workflow,
        "duplicate_extra_rows": duplicate_extra_rows(rows),
        "observed_tags": sorted(seen_tags),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v7", required=True, type=Path)
    parser.add_argument("--held-out-info", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)

    v7_rows = classify_v7_rows(read_jsonl(args.v7))
    held_out = load_held_out_info(args.held_out_info)
    rows, leaks = build_dataset(v7_rows, held_out)
    report = validate(v7_rows, rows, leaks, held_out)

    text = v7.render(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")

    print(f"v7 rows: {len(v7_rows)}")
    print(f"removed: {report['removed']}")
    for workflow_id, count in report["per_workflow"].items():
        print(f"  {workflow_id:24} {count}")
    print(f"v8 rows: {report['rows']}")
    print(f"inherited duplicate extra rows: {report['duplicate_extra_rows']}")
    print(f"observed tags: {report['observed_tags']}")
    print(f"sha256: {v7.sha256_text(text)}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
