#!/usr/bin/env python3
"""Build procedure dataset v13 by removing the semantic held-out duplicate.

Version 12 removed every name-based held-out reference, but it kept
``workflow-002`` ("web-research-report").  That row never names ``web_research``
or repeats its ``Description:``; it paraphrases it ("researches a question on
the web and writes a short report").  The name detector therefore missed it.

Version 13 runs the semantic detector in ``heldout_similarity`` over the v12
file and removes exactly the rows an operator has reviewed.  The review set is
pinned in ``APPROVED_REMOVALS``: one row, index 2198, matched to
``web_research`` by the distinctive phrase ``a question on the web and``.  A
new semantic flag is **not** removed automatically; it fails the build until a
human records a decision, because a generic word is not a workflow reference.

Every other v12 row is copied byte for byte and in the same order.  There is
no clock, no random source and no network, so two runs on the same inputs are
byte-identical.

Usage:
    kaggle datasets download sectionme/ferrisres-agentic-procedure -v 12 \
        -p .work/v13 --unzip

    python3 scripts/agentic_corpus/build_procedure_v13.py \
        --v12 .work/v13/agentic_procedure-v12.jsonl \
        --held-out-info scripts/agentic_corpus/held_out_workflows.json \
        --out .work/v13/agentic_procedure-v13.jsonl

Run the checks:
    python3 -m unittest scripts.agentic_corpus.test_procedure_v13.py -v
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import build_procedure_v7 as v7  # noqa: E402
import build_procedure_v8 as v8  # noqa: E402
import build_procedure_v11 as v11  # noqa: E402
import heldout_similarity as similarity  # noqa: E402
import selfware  # noqa: E402

IDENTITY_PREFIX = v11.IDENTITY_PREFIX
PERSONA = v11.PERSONA
PERSONA_SHA256 = v11.PERSONA_SHA256

EXPECTED_V12_ROWS = 2_466
V12_SHA256 = "0c16a2a1102b784381c505ebf6d782b3cb2a6daa541fa0abf75bd3e3ea72e672"

# Reviewed semantic flags: source row index -> held-out workflow id.  The
# detector must find exactly these and no others.
APPROVED_REMOVALS = {2198: "web_research"}
EXPECTED_V13_ROWS = EXPECTED_V12_ROWS - len(APPROVED_REMOVALS)

# Filled after the first verified build; tests pin it so a silent edit fails.
REMOVED_ROWS_SHA256 = "c6df0f535e082751bfac645bd4401cdebf7a9cbf51d14fd3eabc55759c111593"
V13_SHA256 = "894bd880d6b736d3b1758fdd78ac9a13eee10903c570f09a66a113ca728057ad"
V13_BYTES = 4_044_941

SEMANTIC_THRESHOLD = similarity.JACCARD_THRESHOLD


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def review(flags: list[similarity.Flag]) -> list[similarity.Flag]:
    """Return the flags the operator approved and refuse anything else."""
    by_row: dict[int, list[similarity.Flag]] = {}
    for flag in flags:
        by_row.setdefault(flag.row_index, []).append(flag)

    unexpected = []
    for row_index, row_flags in by_row.items():
        approved = APPROVED_REMOVALS.get(row_index)
        matched = {flag.workflow_id for flag in row_flags}
        if approved is None or matched != {approved}:
            unexpected.extend(row_flags)
    missing = set(APPROVED_REMOVALS) - set(by_row)
    if unexpected:
        detail = "; ".join(
            f"row {flag.row_index} {flag.workflow_id}: {flag.reason}"
            for flag in unexpected)
        raise AssertionError(
            f"unreviewed semantic held-out flags: {detail}. "
            "Record a decision in APPROVED_REMOVALS or keep the row.")
    if missing:
        raise AssertionError(
            f"approved removals not found by the detector: {sorted(missing)}")
    return [flag for row_flags in by_row.values() for flag in row_flags]


def check_row(index: int, text: str) -> None:
    if text.count("<system>") != 1 or text.count("</system>") != 1:
        raise AssertionError(f"row {index}: not one <system>")
    if text.count("<user>") != 1 or text.count("</user>") != 1:
        raise AssertionError(f"row {index}: not one <user>")
    if text.count("<step>") != 1 or text.count("</step>") != 1:
        raise AssertionError(f"row {index}: not one <step>")
    if text.count(v11.DONE) != 1:
        raise AssertionError(f"row {index}: not one <done>")
    if v11.has_trailing_content(text):
        raise AssertionError(f"row {index}: content after <done>")
    if v11.system_body(text) != IDENTITY_PREFIX + PERSONA:
        raise AssertionError(f"row {index}: system body is not the v11 persona")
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
    bad = v7.tag_names(text) - v7.FROZEN_TAGS
    if bad:
        raise AssertionError(f"row {index}: non-frozen tags {sorted(bad)}")


def validate(v12_rows: list[dict], kept: list[dict], flags: list[similarity.Flag],
             held_out: list[dict]) -> dict:
    """Check the v13 contract.  Raise on the first violation."""
    if len(v12_rows) != EXPECTED_V12_ROWS:
        raise AssertionError(f"v12 rows: {len(v12_rows)} != {EXPECTED_V12_ROWS}")
    if len(kept) != EXPECTED_V13_ROWS:
        raise AssertionError(f"v13 rows: {len(kept)} != {EXPECTED_V13_ROWS}")
    if sha256_text(PERSONA) != PERSONA_SHA256:
        raise AssertionError("persona SHA-256 does not match the pinned value")
    v11.v10.check_persona(PERSONA)

    removed_indexes = set(APPROVED_REMOVALS)
    expected = [row for index, row in enumerate(v12_rows)
                if index not in removed_indexes]
    for index, (source, out) in enumerate(zip(expected, kept)):
        if source["text"] != out["text"]:
            raise AssertionError(f"retained row {index} changed")

    system_bodies: set[str] = set()
    hashes = []
    for index, row in enumerate(kept):
        text = row["text"]
        check_row(index, text)
        system_bodies.add(v11.system_body(text))
        exact = [info["id"] for info in held_out
                 if v8.reference_kind(text, info) is not None]
        if exact:
            raise AssertionError(f"row {index}: held-out reference {exact}")
        hashes.append(sha256_text(text))
    if len(system_bodies) != 1:
        raise AssertionError(f"{len(system_bodies)} distinct system bodies")
    if len(hashes) != len(set(hashes)):
        duplicates = [digest for digest, count in Counter(hashes).items()
                      if count > 1]
        raise AssertionError(f"duplicate row hashes: {len(duplicates)}")

    residual = similarity.scan_rows(kept, held_out)
    if residual:
        detail = "; ".join(
            f"row {flag.row_index} {flag.workflow_id}: {flag.reason}"
            for flag in residual)
        raise AssertionError(f"semantic held-out references remain: {detail}")

    removed_text = "".join(v12_rows[index]["text"]
                           for index in sorted(APPROVED_REMOVALS))
    removed_digest = sha256_text(removed_text)
    if REMOVED_ROWS_SHA256 != "__PENDING__" and removed_digest != REMOVED_ROWS_SHA256:
        raise AssertionError("removed-row SHA-256 does not match the pinned value")

    return {
        "v12_rows": len(v12_rows),
        "semantic_flags": len(flags),
        "removed_rows": len(APPROVED_REMOVALS),
        "v13_rows": len(kept),
        "system_bodies": len(system_bodies),
        "identity_lines": len(kept),
        "trailing_after_done": 0,
        "exact_held_out_references": 0,
        "semantic_held_out_references": len(residual),
        "duplicate_extra_rows": len(hashes) - len(set(hashes)),
        "removed_rows_sha256": removed_digest,
        "tokens": sum(v7.token_estimate(row["text"]) for row in kept),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v12", required=True, type=Path)
    parser.add_argument("--held-out-info", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)

    data = args.v12.read_bytes()
    if sha256_text(data.decode("utf-8")) != V12_SHA256:
        raise AssertionError("v12 file SHA-256 does not match the pinned value")

    v12_rows = read_jsonl(args.v12)
    held_out = v8.load_held_out_info(args.held_out_info)
    flags = review(similarity.scan_rows(v12_rows, held_out))
    kept = [row for index, row in enumerate(v12_rows)
            if index not in APPROVED_REMOVALS]
    totals = validate(v12_rows, kept, flags, held_out)

    text = v7.render(kept)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    final_digest = sha256_text(text)
    if V13_SHA256 != "__PENDING__" and final_digest != V13_SHA256:
        raise AssertionError("v13 file SHA-256 does not match the pinned value")
    if V13_BYTES and len(text.encode("utf-8")) != V13_BYTES:
        raise AssertionError("v13 file size does not match the pinned value")

    print("semantic review:")
    for flag in flags:
        print(f"  row {flag.row_index}: {flag.workflow_id}: {flag.reason}")
        print(f"    decision: remove; passage {flag.passage[:140]!r}")
    print(f"v12 rows: {totals['v12_rows']}")
    print(f"semantic flags: {totals['semantic_flags']}")
    print(f"rows removed: {totals['removed_rows']}")
    print(f"v13 rows: {totals['v13_rows']}")
    print(f"system bodies: {totals['system_bodies']}")
    print(f"identity lines: {totals['identity_lines']}")
    print(f"rows with content after <done>: {totals['trailing_after_done']}")
    print(f"exact held-out references: {totals['exact_held_out_references']}")
    print(f"semantic held-out references: {totals['semantic_held_out_references']}")
    print(f"duplicate extra rows: {totals['duplicate_extra_rows']}")
    print(f"token estimate: {totals['tokens']:,}")
    print(f"removed rows sha256: {totals['removed_rows_sha256']}")
    print(f"file sha256: {final_digest}")
    print(f"file bytes: {len(text.encode('utf-8'))}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
