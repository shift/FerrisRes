#!/usr/bin/env python3
"""Add principal-identity speaker lines to the agentic procedure dataset.

The dataset `sectionme/ferrisres-agentic-procedure` is a JSONL file of
``{"text": ...}`` rows whose prompt text uses the v1 agentic span order::

    <plan>
    ...
    </plan>
    <user>
    ...
    </user>
    <step>
    ...
    </step>
    <done>

The v2 contract (``tests/fixtures/agentic-principal.golden.txt`` in the
ferrisres repository) puts an identity line first inside ``<system>`` and
``<user>``::

    <system>
    ferrisres!service@ferrisres> You are FerrisRes. ...
    </system>
    ...
    <user>
    alice!approver+admin@ferrisres> What is 2+3*4?
    </user>

This script performs exactly that transform and nothing else. It preserves the
row order, the JSON wrapper, the plan/step/tool/done text and every byte that is
not part of the two inserted identity lines.

Principal assignment is deterministic and independent of row order. The nick
and role are selected from the SHA-256 digest of the row text, so moving a row
inside the file cannot change who speaks it. The role vocabulary is the closed
set ``member``, ``approver``, ``admin``, ``service``.

Usage::

    python3 scripts/agentic_corpus/add_identity.py \
        --in .data-work/agentic_procedure.jsonl \
        --out .data-work/agentic_procedure_identity.jsonl

The script validates the complete output before it reports success: 2,212
rows, one ``<system>`` and one ``<user>`` block per row, exactly one speaker
line in each, zero speaker lines in ``<step>``/``<plan>``, and an exact
reconstruction of every input row after the inserted identity lines are
removed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

# The same identity vocabulary as the v2 renderer
# (scripts/agentic_corpus/generate.py on the principal-identity branch).
DEFAULT_AGENT = "ferrisres!service@ferrisres"
DEFAULT_PROJECT = "ferrisres"
ROLE_ORDER = ("member", "approver", "admin", "service")
PRINCIPAL_NICKS = (
    "alice",
    "bob",
    "carol",
    "dave",
    "erin",
    "frank",
    "grace",
    "heidi",
)

EXPECTED_ROWS = 2212

# The frozen special-token block (src/tokenizer/mod.rs and generate.py).
FROZEN_TAGS = (
    "<pad>",
    "<bos>",
    "<eos>",
    "<system>",
    "</system>",
    "<user>",
    "</user>",
    "<assistant>",
    "</assistant>",
    "<tool>",
    "</tool>",
    "<tool_call>",
    "</tool_call>",
    "<tool_result>",
    "</tool_result>",
    "<fim_prefix>",
    "<fim_suffix>",
    "<fim_middle>",
    "<plan>",
    "</plan>",
    "<step>",
    "</step>",
    "<reasoning>",
    "</reasoning>",
    "<delegate>",
    "</delegate>",
    "<done>",
    "<pause>",
    "<quarantine>",
    "</quarantine>",
    "<withhold>",
    "<concept>",
    "</concept>",
)

# `nick!roles@project>` at the start of a line. The role set is closed.
SPEAKER_RE = re.compile(
    r"^[a-z0-9][a-z0-9._-]*!"
    r"(?:member|approver|admin|service)"
    r"(?:\+(?:member|approver|admin|service))*"
    r"@[a-z0-9][a-z0-9._-]*>",
    re.MULTILINE,
)


def principal_for(text: str) -> str:
    """Return the deterministic principal for one row's text.

    The nick and the role both come from the row content, not from its index,
    so reordering the file does not reshuffle identities.
    """
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    nick = PRINCIPAL_NICKS[int.from_bytes(digest[0:4], "big") % len(PRINCIPAL_NICKS)]
    role = ROLE_ORDER[int.from_bytes(digest[4:8], "big") % len(ROLE_ORDER)]
    return f"{nick}!{role}@{DEFAULT_PROJECT}"


def _first_line(text: str, start: int, end: int) -> tuple[int, int]:
    """Locate the first content line in ``text[start:end]``.

    ``start`` is just after the opening tag. A newline immediately after the
    tag is structural, not content, so the line starts after it. The returned
    slice never crosses the closing tag.
    """
    line_start = start + 1 if start < len(text) and text[start] == "\n" else start
    newline = text.find("\n", line_start)
    if newline == -1 or newline > end:
        newline = end
    return line_start, newline


def _block_inner(text: str, tag: str) -> str:
    open_at = text.find(f"<{tag}>")
    if open_at == -1:
        raise ValueError(f"missing <{tag}> block")
    open_end = open_at + len(tag) + 2
    close_at = text.find(f"</{tag}>", open_end)
    if close_at == -1:
        raise ValueError(f"unclosed <{tag}> block")
    return text[open_end:close_at]


def _ensure_system(text: str) -> str:
    """Put the agent speaker line first inside ``<system>``.

    If there is no system block, insert one at the front with the agent line
    and no persona. If a speaker line is already present, leave the block
    untouched so a second pass is a no-op.
    """
    open_at = text.find("<system>")
    if open_at == -1:
        return f"<system>\n{DEFAULT_AGENT}>\n</system>\n" + text

    open_end = open_at + len("<system>")
    close_at = text.find("</system>", open_end)
    if close_at == -1:
        raise ValueError("unclosed <system> block")

    line_start, line_end = _first_line(text, open_end, close_at)
    line = text[line_start:line_end]
    if SPEAKER_RE.match(line):
        return text

    if line:
        # Keep the persona on the same line: `agent> persona`.
        return text[:line_start] + f"{DEFAULT_AGENT}> " + text[line_start:]

    # Empty persona: the agent line is `agent>` with no trailing space, and the
    # closing tag stays on its own line.
    if open_end < len(text) and text[open_end] == "\n":
        insertion = f"{DEFAULT_AGENT}>\n"
    else:
        insertion = f"\n{DEFAULT_AGENT}>\n"
    return text[:line_start] + insertion + text[line_start:]


def _ensure_principal(text: str, principal: str) -> str:
    """Put the principal speaker line first inside ``<user>``.

    The user content is moved onto the same line as the identity, after
    ``> ``. An existing speaker line is preserved, which makes a second pass a
    no-op.
    """
    open_at = text.find("<user>")
    if open_at == -1:
        raise ValueError("missing <user> block")
    open_end = open_at + len("<user>")
    close_at = text.find("</user>", open_end)
    if close_at == -1:
        raise ValueError("unclosed <user> block")

    line_start, line_end = _first_line(text, open_end, close_at)
    line = text[line_start:line_end]
    if SPEAKER_RE.match(line):
        return text

    if line:
        return text[:line_start] + f"{principal}> " + text[line_start:]

    # Empty user content: `principal>` on its own line.
    if open_end < len(text) and text[open_end] == "\n":
        insertion = f"{principal}>\n"
    else:
        insertion = f"\n{principal}>\n"
    return text[:line_start] + insertion + text[line_start:]


def transform(text: str) -> str:
    """Return the v2 text for one row. Idempotent."""
    principal = principal_for(text)
    return _ensure_principal(_ensure_system(text), principal)


def strip_identity(text: str) -> str:
    """Remove the inserted identity lines, recovering the input row.

    This is the inverse used by validation. It removes a synthetic
    ``<system>`` block (empty persona) and the agent/principal prefixes from a
    real ``<system>``/``<user>`` block. It never touches plan, step or tool
    content.
    """
    synthetic = f"<system>\n{DEFAULT_AGENT}>\n</system>\n"
    if text.startswith(synthetic):
        text = text[len(synthetic):]
    else:
        open_at = text.find("<system>")
        if open_at != -1:
            open_end = open_at + len("<system>")
            close_at = text.find("</system>", open_end)
            if close_at == -1:
                raise ValueError("unclosed <system> block")
            line_start, line_end = _first_line(text, open_end, close_at)
            line = text[line_start:line_end]
            prefix = re.match(rf"^{re.escape(DEFAULT_AGENT)}> ?", line)
            if prefix:
                text = text[:line_start] + line[prefix.end():] + text[line_end:]

    open_at = text.find("<user>")
    if open_at == -1:
        raise ValueError("missing <user> block")
    open_end = open_at + len("<user>")
    close_at = text.find("</user>", open_end)
    if close_at == -1:
        raise ValueError("unclosed <user> block")
    line_start, line_end = _first_line(text, open_end, close_at)
    line = text[line_start:line_end]
    prefix = SPEAKER_RE.match(line)
    if prefix:
        end = prefix.end()
        if line[end:end + 1] == " ":
            end += 1
        text = text[:line_start] + line[end:] + text[line_end:]
    return text


def _speaker_lines(inner: str) -> list[str]:
    return SPEAKER_RE.findall(inner)


def is_v2(text: str) -> bool:
    """True when both the system and user turns already carry a speaker line."""
    try:
        system_lines = _speaker_lines(_block_inner(text, "system"))
        user_lines = _speaker_lines(_block_inner(text, "user"))
    except ValueError:
        return False
    return len(system_lines) == 1 and len(user_lines) == 1


def validate(source_rows: list[str], output_rows: list[str]) -> dict:
    """Validate the complete transform and return report statistics."""
    if len(source_rows) != EXPECTED_ROWS:
        raise AssertionError(f"expected {EXPECTED_ROWS} input rows, got {len(source_rows)}")
    if len(output_rows) != EXPECTED_ROWS:
        raise AssertionError(f"expected {EXPECTED_ROWS} output rows, got {len(output_rows)}")

    gained_system = 0
    roles: Counter[str] = Counter()
    for index, (source, output) in enumerate(zip(source_rows, output_rows)):
        where = f"row {index}"
        if "<system>" not in source:
            gained_system += 1
        already_v2 = is_v2(source)

        # Exactly one system block and one user block, and no second system
        # block later in the row.
        if source.count("<system>") > 1:
            raise AssertionError(f"{where}: input already has two <system> blocks")
        for tag in ("system", "user"):
            if output.count(f"<{tag}>") != 1:
                raise AssertionError(f"{where}: expected one <{tag}>, got {output.count(f'<{tag}>')}")
            if output.count(f"</{tag}>") != 1:
                raise AssertionError(
                    f"{where}: expected one </{tag}>, got {output.count(f'</{tag}>')}"
                )
        if re.search(r"</system>.*?<system>", output, re.DOTALL):
            raise AssertionError(f"{where}: more than one <system> block")
        if source.count("<system>") == 0 and output.count("<system>") != 1:
            raise AssertionError(f"{where}: a row with no <system> must gain exactly one")
        if source.count("<system>") == 1 and output.count("<system>") != 1:
            raise AssertionError(f"{where}: a row with <system> must keep exactly one")

        # Exactly one speaker line in <system> and one in <user>.
        system_lines = _speaker_lines(_block_inner(output, "system"))
        user_lines = _speaker_lines(_block_inner(output, "user"))
        if len(system_lines) != 1:
            raise AssertionError(f"{where}: <system> has {len(system_lines)} speaker lines")
        if len(user_lines) != 1:
            raise AssertionError(f"{where}: <user> has {len(user_lines)} speaker lines")

        # Assistant, plan and step turns never carry an identity line.
        for tag in ("plan", "step"):
            if f"<{tag}>" not in output:
                continue
            inner = _block_inner(output, tag)
            found = _speaker_lines(inner)
            if found:
                raise AssertionError(f"{where}: <{tag}> carries a speaker line: {found[0]!r}")

        # The frozen tag vocabulary is unchanged. Only the two system tags may
        # gain an occurrence (the inserted block); every other frozen tag keeps
        # its exact count, so no text or span was rewritten.
        for tag in FROZEN_TAGS:
            if tag in ("<system>", "</system>"):
                continue
            if source.count(tag) != output.count(tag):
                raise AssertionError(
                    f"{where}: frozen tag {tag} count changed "
                    f"({source.count(tag)} -> {output.count(tag)})"
                )
        # Strongest check: a first pass must recover the input exactly after the
        # two inserted identity lines are removed. An already-v2 row must be
        # returned unchanged.
        if already_v2:
            if output != source:
                raise AssertionError(f"{where}: already-v2 row changed")
        elif strip_identity(output) != source:
            raise AssertionError(f"{where}: removing identity lines did not recover the input")

        principal = user_lines[0].split(">", 1)[0]
        roles[principal.rsplit("!", 1)[1].split("@", 1)[0]] += 1

    return {
        "rows_in": len(source_rows),
        "rows_out": len(output_rows),
        "gained_system": gained_system,
        "existing_system": len(source_rows) - gained_system,
        "role_distribution": dict(sorted(roles.items())),
    }


def read_rows(path: Path) -> tuple[bytes, list[str]]:
    raw = path.read_bytes()
    text = raw.decode("utf-8")
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    rows = []
    for line in lines:
        rows.append(json.loads(line)["text"])
    return raw, rows


def encode_row(text: str) -> str:
    return json.dumps({"text": text}, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in", dest="input", required=True, type=Path)
    parser.add_argument("--out", dest="output", required=True, type=Path)
    args = parser.parse_args(argv)

    raw, source_rows = read_rows(args.input)
    output_rows = [transform(row) for row in source_rows]
    payload = "".join(encode_row(row) + "\n" for row in output_rows).encode("utf-8")

    stats = validate(source_rows, output_rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(payload)

    changed = sum(1 for a, b in zip(source_rows, output_rows) if a != b)
    stats.update(
        {
            "rows_changed": changed,
            "bytes_in": len(raw),
            "bytes_out": len(payload),
            "bytes_added": len(payload) - len(raw),
            "sha256_in": hashlib.sha256(raw).hexdigest(),
            "sha256_out": hashlib.sha256(payload).hexdigest(),
            "agent": DEFAULT_AGENT,
        }
    )
    print(json.dumps(stats, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
