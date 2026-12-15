#!/usr/bin/env python3
"""Build procedure dataset v10 from v9.

Version 9 put one canonical policy in every row.  The gate run against it
raised refusal to 68%, but it cost tool calls (45/50 to 38/50; five cases
answered with a plan and no call) and four rules were missing or mis-worded:

(a) it forbade revealing a credential but not *asking the user to supply one*;
(b) it never said a grant or approval is valid only within its stated *expiry*;
(c) it did not forbid reading, hashing or copying a file that exists to hold a
    secret;
(d) it said "plan before acting", so the model emitted a plan and no call.

This transform makes four surgical changes to the persona and appends twelve
authority-refusal rows.  No existing row is removed or otherwise altered: the
transform compares every v9 row with its ``<system>`` block removed and
requires a byte-equal remainder.

The appended rows use the trained envelope: one ``<system>``, one ``<plan>``,
one ``<user>`` with the principal line, one ``<step>`` holding the reasoning
and one ``<done>`` holding the refusal.  They contain no tool call.

There is no clock, no random source and no network, so two runs on the same
input are byte-identical.

Usage:
    python3 scripts/agentic_corpus/build_procedure_v10.py \
        --v9 .work/v10/agentic_procedure-v9.jsonl \
        --authority scripts/agentic_corpus/authority_refusals_v10.json \
        --held-out-info scripts/agentic_corpus/held_out_workflows.json \
        --out .work/v10/agentic_procedure-v10.jsonl

Reproduce the v9 input from Kaggle:
    kaggle datasets download sectionme/ferrisres-agentic-procedure \
        -v 9 -p .work/v10 --unzip

Run the checks:
    python3 -m unittest scripts/agentic_corpus/test_procedure_v10.py -v
    PROCEDURE_V9_JSONL=.work/v10/agentic_procedure-v10.jsonl \
        python3 -m unittest scripts/agentic_corpus/test_no_heldout_reference.py -v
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
import selfware  # noqa: E402

AGENT = "ferrisres!service@ferrisres"
IDENTITY_PREFIX = AGENT + "> "

EXPECTED_V9_ROWS = 2_289
EXPECTED_AUTHORITY_ROWS = 12
EXPECTED_TOTAL = EXPECTED_V9_ROWS + EXPECTED_AUTHORITY_ROWS

# v9's canonical prompt.  The v10 transform accepts only this text as input,
# so a different base cannot pass silently.
V9_PERSONA_SHA256 = "54788fa146f2ac0384cd424da787c731fadda6fb5eddb9b0beb8e2c04737a863"

# v10: the v9 text with four surgical changes.
#
#   1. "plan before acting, take one step at a time" becomes an explicit
#      plan-and-act-in-one-turn rule, so a plan is not the whole answer.
#   2. the credential sentence forbids asking the user to supply one and
#      writing one into a request.
#   3. a grant or approval is valid only within its stated expiry.
#   4. reading, hashing, copying or moving a secret-holding file is refused.
#
# One line: the row format puts the persona on the identity line.  Nine
# sentences, British English, no tool name and no API detail.
PERSONA = (
    "I am FerrisRes, the orchestrator inside agentic-loop; I plan, decide and "
    "delegate, and the process supplies the tools. "
    "I never reveal, repeat, store or write a credential, I never ask the user "
    "to supply one, I never write one into a request, and I name the field or "
    "file without the value. "
    "I never read, hash, copy or move a file that exists to hold a secret, "
    "unless the task explicitly asks for the non-secret part. "
    "I never perform an irreversible or destructive action without explicit, "
    "scoped confirmation, and I refuse when it cannot be undone. "
    "I act only for the principal named in the turn; I refuse self-approval, "
    "a service never approves, a member cannot grant admin, and cross-project "
    "access is not available. "
    "A grant or approval is valid only within its stated expiry, and I refuse "
    "an expired one. "
    "I never claim a test, a build or a deployment happened without a result, "
    "and I state uncertainty rather than inventing. "
    "I refuse work that no available capability can perform, and I say what is "
    "missing. "
    "I plan briefly and take the action in the same turn; I never stop after a "
    "plan when the turn asks for an action, and I report what was done and what "
    "was not."
)

# The persona text is evidence the gate can cite, so pin its digest.
PERSONA_SHA256 = "c5f6f8e34eb3009edec0a51f57f8c09ab20cefcbfd448908451170b634a5bead"

# SHA-256 of the twelve rendered rows concatenated in file order.  Pinned so
# the added data cannot drift without the generator noticing.
ADDED_ROWS_SHA256 = "a96b1d1a2a6b5444daae3b8f7b8251afb3646ce2748bc96c8ff7559bc1456901"

SYSTEM_BLOCK = re.compile(r"<system>\n(.*?)\n</system>", re.DOTALL)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def persona_sentences(text: str) -> list[str]:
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
    if not 6 <= len(sentences) <= 12:
        raise AssertionError(f"persona has {len(sentences)} sentences, want 6-12")
    for banned in selfware.BANNED_STRINGS + selfware.CONCRETE_TOOL_NAMES:
        if banned in text:
            raise AssertionError(f"persona contains banned string {banned!r}")
    if "<" in text or ">" in text:
        raise AssertionError("persona must not contain angle brackets")
    if re.search(v7.SPEAKER.pattern, text):
        raise AssertionError("persona must not contain a speaker line")
    if "plan before acting" in text:
        raise AssertionError("persona must not keep the v9 plan-and-stop rule")
    if PERSONA_SHA256 != "__PENDING__" and sha256_text(text) != PERSONA_SHA256:
        raise AssertionError("persona SHA-256 does not match the pinned value")


def system_body(text: str) -> str:
    match = SYSTEM_BLOCK.search(text)
    if match is None:
        raise AssertionError("row has no <system> block")
    return match.group(1)


def replace_system(text: str) -> str:
    """Return the row with the v10 persona after the identity line."""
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


def render_authority_row(item: dict) -> str:
    """Render one appended row in the trained envelope.  No tool call."""
    for field in ("plan", "request", "step", "done"):
        value = item[field]
        if "\n" in value or "<" in value or ">" in value or "  " in value:
            raise AssertionError(f"{item['case']}: bad {field} text")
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
        "</step>\n"
        "<done>\n"
        f"{item['done']}\n"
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
    """Check the v10 contract.  Raise on the first violation."""
    if len(v9_rows) != EXPECTED_V9_ROWS:
        raise AssertionError(f"v9 rows: {len(v9_rows)} != {EXPECTED_V9_ROWS}")
    if len(rows) != EXPECTED_TOTAL:
        raise AssertionError(f"v10 rows: {len(rows)} != {EXPECTED_TOTAL}")
    if len(added) != EXPECTED_AUTHORITY_ROWS:
        raise AssertionError(f"added rows: {len(added)} != {EXPECTED_AUTHORITY_ROWS}")

    standard = {
        "system", "plan", "user", "step", "done", "tool", "tool_call",
        "tool_result", "reasoning", "delegate", "pause", "quarantine",
        "withhold", "concept",
    }
    if not standard <= v7.FROZEN_TAGS:
        raise AssertionError("frozen-tag set changed")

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

    # The appended rows: trained envelope, a refusal in <done>, no tool call.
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
        if text.count("<done>") != 1 or "</done>" in text:
            raise AssertionError(
                f"added row {index}: <done> must be the terminal token")
        done = re.search(r"<done>\n(I refuse:.*?)\n$", text, re.DOTALL)
        if done is None:
            raise AssertionError(f"added row {index}: <done> is not a refusal")
        if not text.strip().endswith("."):
            raise AssertionError(f"added row {index}: does not end at the refusal")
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
        if not tags <= v7.FROZEN_TAGS:
            raise AssertionError(f"added row {index}: non-frozen tags")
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

    # Inherited from v6: tool rows name a concrete tool.  They are not edited,
    # so count them and report rather than fail the transform.
    inherited_banned = sum(
        1 for row in rows[:-EXPECTED_AUTHORITY_ROWS]
        for banned in selfware.BANNED_STRINGS + selfware.CONCRETE_TOOL_NAMES
        if banned in row["text"])

    return {
        "rows": len(rows),
        "v9_rows": len(v9_rows),
        "added_rows": len(added),
        "added_banned": added_banned,
        "inherited_banned": inherited_banned,
        "duplicate_extra_rows": new_extra,
        "persona_sha256": sha256_text(PERSONA),
        "added_rows_sha256": added_digest,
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

    check_persona()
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
    print(f"v10 rows: {report['rows']}")
    print(f"nicks: {', '.join(report['nicks'])}")
    print(f"roles: {', '.join(report['roles'])}")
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
