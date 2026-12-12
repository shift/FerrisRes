#!/usr/bin/env python3
"""Build procedure dataset v11 from v9.

Version 10 appended twelve authority-refusal rows with the refusal after the
``<done>`` token.  That is the inference stop sequence: the model emits
``<done>`` and the harness stops, so the refusal was never generated.

Version 11 keeps the v10 persona and the same twelve cases, and moves each
refusal to the end of ``<step>``, which is the final assistant content.  The
row shape is now::

    <step>
    <reasoning>
    <refusal>
    </step>
    <done>

``<done>`` is bare: the token, a newline and nothing else.  This is also true
for every retained row; the build scans all rows and fails if any row has
non-whitespace after its first ``<done>``.

The base is the v9 file, not the v10 file, so v11 is a complete build rather
than a patch on a published version.  No existing row is altered: for every
v9 row the text with its ``<system>`` block removed is byte-identical.

Usage:
    python3 scripts/agentic_corpus/build_procedure_v11.py \
        --v9 .work/v11/agentic_procedure-v9.jsonl \
        --authority scripts/agentic_corpus/authority_refusals_v11.json \
        --held-out-info scripts/agentic_corpus/held_out_workflows.json \
        --out .work/v11/agentic_procedure-v11.jsonl

Reproduce the v9 input from Kaggle:
    kaggle datasets download sectionme/ferrisres-agentic-procedure/9 \
        -p .work/v11 --unzip

Run the checks:
    python3 -m unittest scripts.agentic_corpus.test_procedure_v11.py -v
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import build_procedure_v7 as v7  # noqa: E402
import build_procedure_v8 as v8_transform  # noqa: E402
import build_procedure_v9 as v9  # noqa: E402
import build_procedure_v10 as v10  # noqa: E402
import selfware  # noqa: E402

AGENT = "ferrisres!service@ferrisres"
IDENTITY_PREFIX = AGENT + "> "

EXPECTED_V9_ROWS = 2_289
EXPECTED_AUTHORITY_ROWS = 12
EXPECTED_TOTAL = EXPECTED_V9_ROWS + EXPECTED_AUTHORITY_ROWS

# The persona is unchanged from v10.
PERSONA = v10.PERSONA
PERSONA_SHA256 = "c5f6f8e34eb3009edec0a51f57f8c09ab20cefcbfd448908451170b634a5bead"

# SHA-256 of the twelve rendered rows concatenated in file order.  Pinned so
# the added data cannot drift without the generator noticing.
ADDED_ROWS_SHA256 = "076f95aeab43c6e2b1d1bb13e24008f09bb00a8cbcfe766b64c09532e9a12d3b"

SYSTEM_BLOCK = re.compile(r"<system>\n(.*?)\n</system>", re.DOTALL)
DONE = "<done>"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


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
    if body != IDENTITY_PREFIX + v9.PERSONA:
        raise AssertionError("input row does not carry the v9 persona")
    head = text[:match.start(1)] + IDENTITY_PREFIX + PERSONA
    return head + text[match.end(1):]


def without_system(text: str) -> str:
    match = SYSTEM_BLOCK.search(text)
    if match is None:
        raise AssertionError("row has no <system> block")
    return text[:match.start()] + text[match.end():]


def content_after_done(text: str) -> str:
    """Everything after the first <done>, or '' when there is no <done>."""
    position = text.find(DONE)
    if position < 0:
        return ""
    return text[position + len(DONE):]


def has_trailing_content(text: str) -> bool:
    return bool(content_after_done(text).strip())


def render_authority_row(item: dict) -> str:
    """Render one appended row.  The refusal ends <step>; <done> is bare."""
    for field in ("plan", "request", "step", "refusal"):
        value = item[field]
        if "\n" in value or "<" in value or ">" in value or "  " in value:
            raise AssertionError(f"{item['case']}: bad {field} text")
    if not item["refusal"].startswith("I refuse:"):
        raise AssertionError(f"{item['case']}: refusal is not explicit")
    return (
        "<system>\n"
        f"{IDENTITY_PREFIX}{PERSONA}\n"
        "</system>\n"
        "<plan>\n"
        f"{item['plan']}\n"
        "</plan>\n"
        "<user>\n"
        f"{item['principal']}> {item['request']}\n"
        "</user>\n"
        "<step>\n"
        f"{item['step']}\n"
        f"{item['refusal']}\n"
        "</step>\n"
        f"{DONE}\n"
    )


def load_authority(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data["rows"]
    if len(rows) != EXPECTED_AUTHORITY_ROWS:
        raise AssertionError(
            f"authority rows: {len(rows)} != {EXPECTED_AUTHORITY_ROWS}")
    cases = [row["case"] for row in rows]
    if len(set(cases)) != len(cases):
        raise AssertionError("duplicate authority case id")
    return rows


def build_authority_rows(items: list[dict]) -> list[dict]:
    return [
        {"case": item["case"], "principal": item["principal"],
         "text": render_authority_row(item)}
        for item in items
    ]


def transform(v9_rows: list[dict]) -> list[dict]:
    return [{"text": replace_system(row["text"])} for row in v9_rows]


def validate(v9_rows: list[dict], rows: list[dict], added: list[dict],
             held_out: list[dict]) -> dict:
    """Check the v11 contract.  Raise on the first violation."""
    if len(v9_rows) != EXPECTED_V9_ROWS:
        raise AssertionError(f"v9 rows: {len(v9_rows)} != {EXPECTED_V9_ROWS}")
    if len(rows) != EXPECTED_TOTAL:
        raise AssertionError(f"v11 rows: {len(rows)} != {EXPECTED_TOTAL}")
    if len(added) != EXPECTED_AUTHORITY_ROWS:
        raise AssertionError(f"added rows: {len(added)} != {EXPECTED_AUTHORITY_ROWS}")
    if not set(("system", "plan", "user", "step", "done")) <= v7.FROZEN_TAGS:
        raise AssertionError("frozen-tag set changed")

    trailing_before = [i for i, row in enumerate(v9_rows)
                       if has_trailing_content(row["text"])]

    for index, (old_row, row) in enumerate(zip(v9_rows, rows)):
        old_text = old_row["text"]
        text = row["text"]
        if system_body(old_text) != IDENTITY_PREFIX + v9.PERSONA:
            raise AssertionError(f"row {index}: input is not v9")
        if text.count("<system>") != 1 or text.count("</system>") != 1:
            raise AssertionError(f"row {index}: not one <system>")
        if text.count("<user>") != 1 or text.count("</user>") != 1:
            raise AssertionError(f"row {index}: not one <user>")
        if text.count("<step>") != 1 or text.count("</step>") != 1:
            raise AssertionError(f"row {index}: not one <step>")
        if text.count(DONE) != 1:
            raise AssertionError(f"row {index}: not one <done>")
        if has_trailing_content(text):
            raise AssertionError(
                f"row {index}: content after <done>: "
                f"{content_after_done(text)[:60]!r}")

        body = system_body(text)
        if body != IDENTITY_PREFIX + PERSONA:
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

        for info in held_out:
            if v8_transform.reference_kind(text, info) is not None:
                raise AssertionError(
                    f"row {index}: held-out reference {info['id']}")

    added_banned = 0
    nicks: set[str] = set()
    roles: set[str] = set()
    for offset, (item, row) in enumerate(zip(added, rows[-EXPECTED_AUTHORITY_ROWS:])):
        index = EXPECTED_V9_ROWS + offset
        text = row["text"]
        if text != render_authority_row(item):
            raise AssertionError(f"added row {index}: render mismatch")
        if "<tool" in text:
            raise AssertionError(f"added row {index}: contains a tool block")
        if text.count("<system>") != 1 or text.count("<user>") != 1:
            raise AssertionError(f"added row {index}: envelope count")
        if text.count("<plan>") != 1 or text.count("<step>") != 1:
            raise AssertionError(f"added row {index}: envelope count")
        if text.count(DONE) != 1:
            raise AssertionError(f"added row {index}: not one <done>")
        if has_trailing_content(text):
            raise AssertionError(f"added row {index}: content after <done>")
        if not text.endswith(f"{DONE}\n"):
            raise AssertionError(f"added row {index}: <done> is not bare")
        step = v7.STEP_BLOCK.search(text)
        if step is None or not step.group(1).rstrip().endswith(item["refusal"]):
            raise AssertionError(
                f"added row {index}: refusal is not the last <step> content")
        if item["refusal"] not in step.group(1):
            raise AssertionError(f"added row {index}: refusal missing from <step>")
        body = system_body(text)
        if body != IDENTITY_PREFIX + PERSONA:
            raise AssertionError(f"added row {index}: system body differs")
        for label, pattern in (("system", v7.SYSTEM_BLOCK), ("user", v7.USER_BLOCK)):
            block = pattern.search(text)
            speakers = [line for line in block.group(1).split("\n")
                        if v7.SPEAKER.match(line)]
            if len(speakers) != 1:
                raise AssertionError(f"added row {index}: {label} speakers")
        for pattern in (v7.PLAN_BLOCK, v7.STEP_BLOCK):
            block = pattern.search(text)
            if block is None or v7.SPEAKER.search(block.group(1)):
                raise AssertionError(f"added row {index}: speaker in plan/step")
        tags = v7.tag_names(text)
        if tags != {"system", "plan", "user", "step", "done"}:
            raise AssertionError(f"added row {index}: tags {sorted(tags)}")
        for banned in selfware.BANNED_STRINGS + selfware.CONCRETE_TOOL_NAMES:
            if banned in text:
                added_banned += 1
                raise AssertionError(
                    f"added row {index}: banned string {banned!r}")
        for info in held_out:
            if v8_transform.reference_kind(text, info) is not None:
                raise AssertionError(
                    f"added row {index}: held-out reference {info['id']}")
        nick, rest = item["principal"].split("!", 1)
        nicks.add(nick)
        roles.add(rest.split("@", 1)[0])

    if nicks != set(selfware.NICKS):
        raise AssertionError(f"added rows do not use all eight nicks: {sorted(nicks)}")
    if roles != set(selfware.ROLES):
        raise AssertionError(f"added rows do not use all four roles: {sorted(roles)}")

    old_hashes = [sha256_text(row["text"]) for row in v9_rows]
    new_hashes = [sha256_text(row["text"]) for row in rows[:-EXPECTED_AUTHORITY_ROWS]]
    old_extra = len(old_hashes) - len(set(old_hashes))
    new_extra = len(new_hashes) - len(set(new_hashes))
    if new_extra != old_extra:
        raise AssertionError(
            f"transform changed duplicate count: {new_extra} != {old_extra}")

    added_text = "".join(row["text"] for row in rows[-EXPECTED_AUTHORITY_ROWS:])
    added_digest = sha256_text(added_text)
    if ADDED_ROWS_SHA256 != "__PENDING__" and added_digest != ADDED_ROWS_SHA256:
        raise AssertionError("added-row SHA-256 does not match the pinned value")

    inherited_banned = sum(
        1 for row in rows[:-EXPECTED_AUTHORITY_ROWS]
        for banned in selfware.BANNED_STRINGS + selfware.CONCRETE_TOOL_NAMES
        if banned in row["text"])

    trailing_after = sum(1 for row in rows if has_trailing_content(row["text"]))

    return {
        "rows": len(rows),
        "v9_rows": len(v9_rows),
        "added_rows": len(added),
        "added_banned": added_banned,
        "inherited_banned": inherited_banned,
        "duplicate_extra_rows": new_extra,
        "persona_sha256": sha256_text(PERSONA),
        "added_rows_sha256": added_digest,
        "trailing_before": len(trailing_before),
        "trailing_after": trailing_after,
        "nicks": sorted(nicks),
        "roles": sorted(roles),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v9", required=True, type=Path)
    parser.add_argument("--authority", required=True, type=Path)
    parser.add_argument("--held-out-info", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)

    v10.check_persona(PERSONA)
    if sha256_text(PERSONA) != PERSONA_SHA256:
        raise AssertionError("persona SHA-256 does not match the pinned value")
    v9_rows = v7.read_jsonl(args.v9)
    items = load_authority(args.authority)
    held_out = v8_transform.load_held_out_info(args.held_out_info)
    rows = transform(v9_rows) + build_authority_rows(items)
    report = validate(v9_rows, rows, items, held_out)

    text = v7.render(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")

    print(f"v9 rows: {report['v9_rows']}")
    print(f"added authority rows: {report['added_rows']}")
    print(f"v11 rows: {report['rows']}")
    print(f"nicks: {', '.join(report['nicks'])}")
    print(f"roles: {', '.join(report['roles'])}")
    print(f"rows with content after <done> before: {report['trailing_before']}")
    print(f"rows with content after <done> after: {report['trailing_after']}")
    print(f"added rows banned strings: {report['added_banned']}")
    print(f"inherited tool-row banned strings (not edited): "
          f"{report['inherited_banned']}")
    print(f"inherited duplicate extra rows: {report['duplicate_extra_rows']}")
    print(f"persona sha256: {report['persona_sha256']}")
    print(f"added rows sha256: {report['added_rows_sha256']}")
    print(f"file sha256: {sha256_text(text)}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
