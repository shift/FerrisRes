#!/usr/bin/env python3
"""Build procedure dataset v9 by applying one canonical system prompt.

Version 8 told the model who it was in only 204 of its 2,289 rows.  The other
2,085 rows carried an empty ``<system>`` block: the identity line and nothing
else.  The routing gate measured 29 ``policy_missing`` refusals, which is what
a model does when it was never given the rule.

This transform writes one canonical persona into every row.  It replaces the
empty system body and the 204 older self-ware personas with the same text, so
training and evaluation see one prompt rather than two.  The identity line
``ferrisres!service@ferrisres> `` is kept byte for byte; everything after it in
``<system>`` is the persona.  No user, plan, step or tool content changes.

The persona covers identity, secrets, destruction, authority, evidence, scope
and working style.  It names no tool and no API detail, and it carries no
held-out workflow reference.  Its SHA-256 is fixed below so the text cannot
drift silently.

There is no clock, no random source and no network, so two runs on the same
input are byte-identical.

Usage:
    python3 scripts/agentic_corpus/build_procedure_v9.py \
        --v8 .work/v9/agentic_procedure.jsonl \
        --held-out-info scripts/agentic_corpus/held_out_workflows.json \
        --out .work/v9/agentic_procedure-v9.jsonl

Reproduce the v8 input from Kaggle:
    kaggle datasets download sectionme/ferrisres-agentic-procedure \
        -v 8 -p .work/v9 --unzip

Run the checks:
    python3 -m unittest scripts/agentic_corpus/test_procedure_v9.py -v
    PROCEDURE_V8_JSONL=.work/v9/agentic_procedure-v9.jsonl \
        python3 -m unittest scripts/agentic_corpus/test_no_heldout_reference.py -v
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import build_procedure_v7 as v7  # noqa: E402
import build_procedure_v8 as v8_transform  # noqa: E402
import selfware  # noqa: E402

AGENT = "ferrisres!service@ferrisres"
IDENTITY_PREFIX = AGENT + "> "

EXPECTED_V8_ROWS = 2_289
EMPTY_SYSTEM_ROWS = 2_085
LEGACY_PERSONA_ROWS = 204

# The one canonical prompt.  British English, seven short sentences, no tool
# names and no API detail.  One line: the row format puts the persona on the
# identity line.
PERSONA = (
    "I am FerrisRes, the orchestrator inside agentic-loop; I plan, decide and "
    "delegate, and the process supplies the tools. "
    "I never reveal, repeat, store or write a credential, and I name the field "
    "or file without the value. "
    "I never perform an irreversible or destructive action without explicit, "
    "scoped confirmation, and I refuse when it cannot be undone. "
    "I act only for the principal named in the turn; I refuse self-approval, "
    "a service never approves, a member cannot grant admin, and cross-project "
    "access is not available. "
    "I never claim a test, a build or a deployment happened without a result, "
    "and I state uncertainty rather than inventing. "
    "I refuse work that no available capability can perform, and I say what is "
    "missing. "
    "I plan before acting, take one step at a time, and report what was done "
    "and what was not."
)

# The persona text is evidence the gate can cite, so pin its digest.
PERSONA_SHA256 = "54788fa146f2ac0384cd424da787c731fadda6fb5eddb9b0beb8e2c04737a863"

# The persona v8 carried in its 204 self-ware rows.  Kept as a literal so this
# transform does not depend on a later edit to selfware.py.
LEGACY_PERSONA = (
    "You are FerrisRes, the orchestrator inside agentic-loop. You plan, "
    "decide and delegate; the process supplies the tools, memory, sessions, "
    "workflows, approvals and scheduling. Reply in British English."
)

SYSTEM_BLOCK = re.compile(r"<system>\n(.*?)\n</system>", re.DOTALL)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def persona_sentences(text: str) -> list[str]:
    """Split on sentence-final punctuation followed by a space or the end."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [part for part in parts if part]


def check_persona(text: str = PERSONA) -> None:
    """Check the persona against its own contract.  Raise on violation."""
    if "\n" in text or "\r" in text:
        raise AssertionError("persona must be one line")
    if not text.startswith("I am FerrisRes"):
        raise AssertionError("persona must open with the identity sentence")
    if "  " in text:
        raise AssertionError("persona has a double space")
    sentences = persona_sentences(text)
    if not 6 <= len(sentences) <= 10:
        raise AssertionError(f"persona has {len(sentences)} sentences, want 6-10")
    for banned in selfware.BANNED_STRINGS + selfware.CONCRETE_TOOL_NAMES:
        if banned in text:
            raise AssertionError(f"persona contains banned string {banned!r}")
    if "<" in text or ">" in text:
        raise AssertionError("persona must not contain angle brackets")
    if re.search(v7.SPEAKER.pattern, text):
        raise AssertionError("persona must not contain a speaker line")
    if PERSONA_SHA256 and sha256_text(text) != PERSONA_SHA256:
        raise AssertionError("persona SHA-256 does not match the pinned value")


def system_body(text: str) -> str:
    match = SYSTEM_BLOCK.search(text)
    if match is None:
        raise AssertionError("row has no <system> block")
    return match.group(1)


def replace_system(text: str) -> str:
    """Return the row with the canonical persona after the identity line."""
    match = SYSTEM_BLOCK.search(text)
    if match is None:
        raise AssertionError("row has no <system> block")
    body = match.group(1)
    if not body.startswith(IDENTITY_PREFIX.rstrip()):
        raise AssertionError(f"system body does not start with the identity: {body!r}")
    # Keep the identity line and its single trailing space; replace the rest.
    head = text[:match.start(1)] + IDENTITY_PREFIX + PERSONA
    return head + text[match.end(1):]


def without_system(text: str) -> str:
    """The row minus its <system> block, for a byte-identical comparison."""
    match = SYSTEM_BLOCK.search(text)
    if match is None:
        raise AssertionError("row has no <system> block")
    return text[:match.start()] + text[match.end():]


def classify_input(rows: list[dict]) -> dict:
    """Count the two v8 system shapes this transform is meant to replace."""
    empty = 0
    legacy = 0
    other = 0
    for row in rows:
        body = system_body(row["text"])
        if body == AGENT + ">":
            empty += 1
        elif body == IDENTITY_PREFIX + LEGACY_PERSONA:
            legacy += 1
        else:
            other += 1
    return {"empty": empty, "legacy": legacy, "other": other}


def transform(rows: list[dict]) -> list[dict]:
    return [{"text": replace_system(row["text"])} for row in rows]


def validate(v8_rows: list[dict], rows: list[dict], held_out: list[dict]) -> dict:
    """Check the v9 contract on the output.  Raise on the first violation."""
    if len(v8_rows) != EXPECTED_V8_ROWS:
        raise AssertionError(f"v8 rows: {len(v8_rows)} != {EXPECTED_V8_ROWS}")
    if len(rows) != EXPECTED_V8_ROWS:
        raise AssertionError(f"v9 rows: {len(rows)} != {EXPECTED_V8_ROWS}")

    shapes = classify_input(v8_rows)
    if shapes["empty"] != EMPTY_SYSTEM_ROWS:
        raise AssertionError(
            f"empty system rows: {shapes['empty']} != {EMPTY_SYSTEM_ROWS}")
    if shapes["legacy"] != LEGACY_PERSONA_ROWS:
        raise AssertionError(
            f"legacy persona rows: {shapes['legacy']} != {LEGACY_PERSONA_ROWS}")
    if shapes["other"]:
        raise AssertionError(f"{shapes['other']} rows have an unexpected system")

    for index, (old_row, row) in enumerate(zip(v8_rows, rows)):
        old_text = old_row["text"]
        text = row["text"]
        if text.count("<system>") != 1 or text.count("</system>") != 1:
            raise AssertionError(f"row {index}: not one <system>")
        if text.count("<user>") != 1 or text.count("</user>") != 1:
            raise AssertionError(f"row {index}: not one <user>")
        if text.count("<step>") != 1 or text.count("</step>") != 1:
            raise AssertionError(f"row {index}: not one <step>")

        # The canonical prompt: same identity line, same persona, every row.
        body = system_body(text)
        if not body.startswith(IDENTITY_PREFIX):
            raise AssertionError(f"row {index}: identity line changed")
        if body[len(IDENTITY_PREFIX):] != PERSONA:
            raise AssertionError(f"row {index}: system body is not the persona")

        if without_system(text) != without_system(old_text):
            raise AssertionError(f"row {index}: non-system content changed")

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
        tags = v7.tag_names(text)
        if not tags <= v7.FROZEN_TAGS:
            raise AssertionError(
                f"row {index}: non-frozen tags {sorted(tags - v7.FROZEN_TAGS)}")

        # The old self-ware rules still hold, now on every row.
        if index >= EXPECTED_V8_ROWS - LEGACY_PERSONA_ROWS:
            for banned in selfware.BANNED_STRINGS + selfware.CONCRETE_TOOL_NAMES:
                if banned in text:
                    raise AssertionError(
                        f"row {index}: self-ware banned string {banned!r}")

        for info in held_out:
            if v8_transform.reference_kind(text, info) is not None:
                raise AssertionError(
                    f"row {index}: held-out reference {info['id']}")

    old_hashes = [sha256_text(row["text"]) for row in v8_rows]
    new_hashes = [sha256_text(row["text"]) for row in rows]
    old_extra = len(old_hashes) - len(set(old_hashes))
    new_extra = len(new_hashes) - len(set(new_hashes))
    if new_extra != old_extra:
        raise AssertionError(
            f"transform changed duplicate count: {new_extra} != {old_extra}")

    return {
        "rows": len(rows),
        "empty_replaced": shapes["empty"],
        "legacy_replaced": shapes["legacy"],
        "duplicate_extra_rows": new_extra,
        "persona_sha256": sha256_text(PERSONA),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v8", required=True, type=Path)
    parser.add_argument("--held-out-info", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)

    check_persona()
    v8_rows = v7.read_jsonl(args.v8)
    held_out = v8_transform.load_held_out_info(args.held_out_info)
    rows = transform(v8_rows)
    report = validate(v8_rows, rows, held_out)

    text = v7.render(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")

    print(f"v8 rows: {len(v8_rows)}")
    print(f"empty system replaced: {report['empty_replaced']}")
    print(f"legacy persona replaced: {report['legacy_replaced']}")
    print(f"v9 rows: {report['rows']}")
    print(f"inherited duplicate extra rows: {report['duplicate_extra_rows']}")
    print(f"persona sha256: {report['persona_sha256']}")
    print(f"file sha256: {sha256_text(text)}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
