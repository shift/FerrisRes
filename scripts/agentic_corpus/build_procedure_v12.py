#!/usr/bin/env python3
"""Build procedure dataset v12: dedupe v11 and add verified workflow traces.

Version 11 is 2,301 rows.  It still carries the 104 duplicate rows inherited
from v6: 104 groups of two identical rows, each pair inside the retained
tools/prose block.  Version 12 removes the second occurrence of every group
and keeps the first, which leaves 2,197 unique v11 rows.  Every retained row
is byte-identical to the v11 row it came from.

It then adds the verified workflow-generation traces from the teacher run.
Each trace is rendered in the same v2 envelope as the rest of the corpus::

    <system>
    ferrisres!service@ferrisres> <v11 persona>
    </system>
    <user>
    <principal>> <trace prompt>
    </user>
    <step>
    <trace output>
    </step>
    <done>

``<done>`` is bare.  A trace is skipped when its rendered row references one
of the ten held-out workflows (the same detector v8 uses: id, ``Feature:``
name or description), and it is skipped when its answer contains a tag the
shipped tokenizer does not freeze.  The two held-out exclusions are reported
separately from the tag rejection.

The person, the gate and the kernel are untouched: the persona is imported
from ``build_procedure_v11`` and its pinned SHA-256 is checked here.

There is no clock, no random source and no network, so two runs on the same
inputs are byte-identical.

Usage:
    kaggle datasets download sectionme/ferrisres-agentic-procedure -v 11 \
        -p .work/v12 --unzip

    python3 scripts/agentic_corpus/build_procedure_v12.py \
        --v11 .work/v12/agentic_procedure-v11.jsonl \
        --traces .work/v12/workflow_verified.jsonl \
        --held-out-info scripts/agentic_corpus/held_out_workflows.json \
        --out .work/v12/agentic_procedure-v12.jsonl

Run the checks:
    python3 -m unittest scripts.agentic_corpus.test_procedure_v12.py -v
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import build_procedure_v7 as v7  # noqa: E402
import build_procedure_v8 as v8  # noqa: E402
import build_procedure_v11 as v11  # noqa: E402
import selfware  # noqa: E402

IDENTITY_PREFIX = v11.IDENTITY_PREFIX
PERSONA = v11.PERSONA
PERSONA_SHA256 = v11.PERSONA_SHA256

# Input and output shape.  Pinned so a changed input cannot pass silently.
EXPECTED_V11_ROWS = 2_301
EXPECTED_V11_UNIQUE_ROWS = 2_197
EXPECTED_DUPLICATES = 104
V11_SHA256 = "4a2d2470966c5318ef7fbacf9d97b4f8403c6b27189a8295d32103505bcd0e66"

EXPECTED_TRACES = 319
TRACES_SHA256 = "644488842438e3b3576ea6bc714b2a5d350b71bec177d2d5490a2d7a76afa841"

# The ten held-out workflows remove 49 traces.  One further trace
# (workflow-323) is rejected because its answer contains ``@state.<name>``;
# ``<name>`` is not a frozen control tag.  The answer is not edited.
EXPECTED_HELD_OUT_EXCLUSIONS = 49
EXPECTED_TAG_REJECTIONS = 1
EXPECTED_ADDED_TRACES = 269
EXPECTED_TOTAL_ROWS = EXPECTED_V11_UNIQUE_ROWS + EXPECTED_ADDED_TRACES

# SHA-256 of the 269 rendered trace rows concatenated in file order.  Pinned
# so the added data cannot drift without the generator noticing.
ADDED_ROWS_SHA256 = "086ebd0ce9cfc57441c3ac957a0e7ab270c3afb33b251ecb7c7678511c269794"

# v11 row families, by their shipped position.  These are the v7/v8/v10
# block boundaries: 2,069 retained tools/prose rows, 16 recognition rows,
# 204 self-ware rows, and 12 authority rows.
FAMILY_BOUNDARIES = (
    (0, 2_069, "tools/prose"),
    (2_069, 2_085, "recognition"),
    (2_085, 2_289, "selfware"),
    (2_289, 2_301, "authority"),
)
FAMILY_NAMES = ("tools/prose", "recognition", "selfware", "authority",
                "workflow-traces")

FEATURE_RE = re.compile(r"^Feature:\s*(.*)$", re.MULTILINE)
TRACE_ID_RE = re.compile(r"workflow-(\d+)$")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def v11_family(index: int) -> str:
    for start, end, name in FAMILY_BOUNDARIES:
        if start <= index < end:
            return name
    raise AssertionError(f"v11 row {index} is outside the known families")


def label_v11(rows: list[dict]) -> list[dict]:
    if len(rows) != EXPECTED_V11_ROWS:
        raise AssertionError(f"v11 rows: {len(rows)} != {EXPECTED_V11_ROWS}")
    counts = Counter()
    labelled = []
    for index, row in enumerate(rows):
        family = v11_family(index)
        counts[family] += 1
        labelled.append({
            "family": family,
            "source_index": index,
            "text": row["text"],
        })
    expected = {name: end - start for start, end, name in FAMILY_BOUNDARIES}
    if dict(counts) != expected:
        raise AssertionError(f"v11 family counts: {dict(counts)} != {expected}")
    return labelled


def dedupe(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Keep the first row of every identical-text group, in input order."""
    first: dict[str, dict] = {}
    kept: list[dict] = []
    removed: list[dict] = []
    for row in rows:
        digest = sha256_text(row["text"])
        if digest in first:
            removed.append(row)
            continue
        first[digest] = row
        kept.append(row)
    return kept, removed


def trace_number(trace: dict) -> int:
    match = TRACE_ID_RE.search(trace["id"])
    if match is None:
        raise AssertionError(f"trace id is not workflow-NNN: {trace['id']!r}")
    return int(match.group(1))


def render_trace(trace: dict) -> str:
    """Render one verified workflow trace in the v2 envelope."""
    number = trace_number(trace)
    principal = selfware.principal(number - 1)
    prompt = trace["prompt"].strip()
    answer = trace["output"].rstrip("\n")
    if not prompt:
        raise AssertionError(f"{trace['id']}: empty prompt")
    if not answer:
        raise AssertionError(f"{trace['id']}: empty answer")
    if "<done>" in answer or "</done>" in answer:
        raise AssertionError(f"{trace['id']}: answer contains <done>")
    return (
        "<system>\n"
        f"{IDENTITY_PREFIX}{PERSONA}\n"
        "</system>\n"
        "<user>\n"
        f"{principal}> {prompt}\n"
        "</user>\n"
        "<step>\n"
        f"{answer}\n"
        "</step>\n"
        f"{v11.DONE}\n"
    )


def held_out_hits(text: str, held_out: list[dict]) -> list[str]:
    """Held-out ids referenced by a rendered row, using the v8 detector."""
    return [info["id"] for info in held_out
            if v8.reference_kind(text, info) is not None]


def non_frozen_tags(text: str) -> set[str]:
    return v7.tag_names(text) - v7.FROZEN_TAGS


def build_trace_rows(traces: list[dict], held_out: list[dict]) -> tuple[list[dict], dict]:
    """Render traces, dropping held-out references and non-frozen tags."""
    if len(traces) != EXPECTED_TRACES:
        raise AssertionError(f"traces: {len(traces)} != {EXPECTED_TRACES}")

    held_out_excluded: list[dict] = []
    tag_rejected: list[dict] = []
    rows: list[dict] = []
    seen: set[str] = set()
    for trace in sorted(traces, key=trace_number):
        text = render_trace(trace)
        hits = held_out_hits(text, held_out)
        if hits:
            held_out_excluded.append({"id": trace["id"], "held_out": hits})
            continue
        bad = non_frozen_tags(text)
        if bad:
            tag_rejected.append({"id": trace["id"], "tags": sorted(bad)})
            continue
        digest = sha256_text(text)
        if digest in seen:
            raise AssertionError(f"{trace['id']}: duplicate rendered trace")
        seen.add(digest)
        feature = FEATURE_RE.search(trace["output"])
        rows.append({
            "family": "workflow-traces",
            "trace_id": trace["id"],
            "feature": feature.group(1).strip() if feature else "",
            "text": text,
        })

    if len(held_out_excluded) != EXPECTED_HELD_OUT_EXCLUSIONS:
        raise AssertionError(
            f"held-out exclusions: {len(held_out_excluded)} != "
            f"{EXPECTED_HELD_OUT_EXCLUSIONS}")
    if len(tag_rejected) != EXPECTED_TAG_REJECTIONS:
        raise AssertionError(
            f"tag rejections: {len(tag_rejected)} != {EXPECTED_TAG_REJECTIONS}")
    if len(rows) != EXPECTED_ADDED_TRACES:
        raise AssertionError(
            f"added traces: {len(rows)} != {EXPECTED_ADDED_TRACES}")
    return rows, {
        "held_out_excluded": held_out_excluded,
        "tag_rejected": tag_rejected,
    }


def check_row(index: int, text: str, trace_row: bool) -> None:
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
    if trace_row:
        if text.count("<plan>") != 0:
            raise AssertionError(f"row {index}: trace row has a <plan>")
        if not text.endswith(f"{v11.DONE}\n"):
            raise AssertionError(f"row {index}: <done> is not bare")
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
    bad = non_frozen_tags(text)
    if bad:
        raise AssertionError(f"row {index}: non-frozen tags {sorted(bad)}")


def validate(v11_rows: list[dict], kept: list[dict], removed: list[dict],
             traces: list[dict], trace_rows: list[dict],
             report: dict, held_out: list[dict]) -> dict:
    """Check the v12 contract.  Raise on the first violation."""
    if len(v11_rows) != EXPECTED_V11_ROWS:
        raise AssertionError(f"v11 rows: {len(v11_rows)} != {EXPECTED_V11_ROWS}")
    if len(kept) != EXPECTED_V11_UNIQUE_ROWS:
        raise AssertionError(
            f"unique v11 rows: {len(kept)} != {EXPECTED_V11_UNIQUE_ROWS}")
    if len(removed) != EXPECTED_DUPLICATES:
        raise AssertionError(
            f"removed duplicates: {len(removed)} != {EXPECTED_DUPLICATES}")
    if len(traces) != EXPECTED_TRACES:
        raise AssertionError(f"traces: {len(traces)} != {EXPECTED_TRACES}")
    if len(trace_rows) != EXPECTED_ADDED_TRACES:
        raise AssertionError(
            f"added traces: {len(trace_rows)} != {EXPECTED_ADDED_TRACES}")

    if sha256_text(PERSONA) != PERSONA_SHA256:
        raise AssertionError("persona SHA-256 does not match the pinned value")
    v11.v10.check_persona(PERSONA)

    # Dedupe: no unique row lost, and only later occurrences removed.
    kept_hashes = {sha256_text(row["text"]) for row in kept}
    v11_hashes = {sha256_text(row["text"]) for row in v11_rows}
    if kept_hashes != v11_hashes:
        raise AssertionError("dedupe lost a unique row")
    first_seen: dict[str, int] = {}
    for index, row in enumerate(v11_rows):
        first_seen.setdefault(sha256_text(row["text"]), index)
    for row in removed:
        if first_seen[sha256_text(row["text"])] == row["source_index"]:
            raise AssertionError(
                f"dedupe removed the first occurrence at {row['source_index']}")

    # Every retained row is the v11 row, byte for byte.
    for row in kept:
        source = v11_rows[row["source_index"]]["text"]
        if row["text"] != source:
            raise AssertionError(
                f"retained row {row['source_index']} changed")
        if v11.without_system(row["text"]) != v11.without_system(source):
            raise AssertionError(
                f"retained row {row['source_index']} changed outside <system>")

    rows = kept + trace_rows
    if len(rows) != EXPECTED_TOTAL_ROWS:
        raise AssertionError(f"v12 rows: {len(rows)} != {EXPECTED_TOTAL_ROWS}")

    system_bodies: set[str] = set()
    trailing = 0
    held_refs = 0
    hashes = []
    tokens = {name: 0 for name in FAMILY_NAMES}
    for index, row in enumerate(rows):
        text = row["text"]
        trace_row = row["family"] == "workflow-traces"
        check_row(index, text, trace_row)
        system_bodies.add(v11.system_body(text))
        if v11.has_trailing_content(text):
            trailing += 1
        hits = held_out_hits(text, held_out)
        if hits:
            raise AssertionError(f"row {index}: held-out reference {hits}")
        hashes.append(sha256_text(text))
        tokens[row["family"]] += v7.token_estimate(text)
    if len(system_bodies) != 1:
        raise AssertionError(f"{len(system_bodies)} distinct system bodies")
    if trailing:
        raise AssertionError(f"{trailing} rows have content after <done>")
    if len(hashes) != len(set(hashes)):
        duplicates = [digest for digest, count in Counter(hashes).items()
                      if count > 1]
        raise AssertionError(f"duplicate row hashes: {len(duplicates)}")

    # The self-ware ban applies to the prompt and the persona, not to the
    # workflow answer: the answer is the workflow grammar and necessarily
    # names @workflow, Feature:, Tools: and its tools.
    persona_banned = [
        banned for banned in selfware.BANNED_STRINGS + selfware.CONCRETE_TOOL_NAMES
        if banned in PERSONA
    ]
    if persona_banned:
        raise AssertionError(f"persona banned strings: {persona_banned}")
    prompt_banned = 0
    step_banned = 0
    for row in trace_rows:
        user = v7.USER_BLOCK.search(row["text"]).group(1)
        step = v7.STEP_BLOCK.search(row["text"]).group(1)
        for banned in selfware.BANNED_STRINGS + selfware.CONCRETE_TOOL_NAMES:
            if banned in user:
                prompt_banned += 1
            if banned in step:
                step_banned += 1
    if prompt_banned:
        raise AssertionError(f"trace prompts contain banned strings: {prompt_banned}")

    added_text = "".join(row["text"] for row in trace_rows)
    added_digest = sha256_text(added_text)
    if ADDED_ROWS_SHA256 != "__PENDING__" and added_digest != ADDED_ROWS_SHA256:
        raise AssertionError("added-row SHA-256 does not match the pinned value")

    return {
        "v11_rows": len(v11_rows),
        "duplicates_removed": len(removed),
        "unique_v11_rows": len(kept),
        "traces_input": len(traces),
        "held_out_excluded": len(report["held_out_excluded"]),
        "tag_rejected": len(report["tag_rejected"]),
        "traces_added": len(trace_rows),
        "total_rows": len(rows),
        "system_bodies": len(system_bodies),
        "identity_lines": len(rows),
        "trailing_after_done": trailing,
        "held_out_references": held_refs,
        "duplicate_extra_rows": len(hashes) - len(set(hashes)),
        "persona_banned": len(persona_banned),
        "prompt_banned": prompt_banned,
        "step_banned": step_banned,
        "tokens_by_family": tokens,
        "added_rows_sha256": added_digest,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v11", required=True, type=Path)
    parser.add_argument("--traces", required=True, type=Path)
    parser.add_argument("--held-out-info", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)

    v11_bytes = args.v11.read_bytes()
    if sha256_text(v11_bytes.decode("utf-8")) != V11_SHA256:
        raise AssertionError("v11 file SHA-256 does not match the pinned value")
    traces_bytes = args.traces.read_bytes()
    if sha256_text(traces_bytes.decode("utf-8")) != TRACES_SHA256:
        raise AssertionError("trace file SHA-256 does not match the pinned value")

    v11_rows = read_jsonl(args.v11)
    traces = read_jsonl(args.traces)
    held_out = v8.load_held_out_info(args.held_out_info)

    labelled = label_v11(v11_rows)
    kept, removed = dedupe(labelled)
    trace_rows, report = build_trace_rows(traces, held_out)
    totals = validate(v11_rows, kept, removed, traces, trace_rows, report,
                      held_out)

    rows = kept + trace_rows
    text = v7.render(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")

    print(f"v11 rows: {totals['v11_rows']}")
    print(f"duplicates removed: {totals['duplicates_removed']}")
    print(f"unique v11 rows kept: {totals['unique_v11_rows']}")
    print(f"traces in: {totals['traces_input']}")
    print(f"held-out excluded: {totals['held_out_excluded']}")
    for item in report["held_out_excluded"]:
        print(f"  {item['id']}: {', '.join(item['held_out'])}")
    print(f"tag rejected: {totals['tag_rejected']}")
    for item in report["tag_rejected"]:
        print(f"  {item['id']}: {', '.join(item['tags'])}")
    print(f"traces added: {totals['traces_added']}")
    print(f"v12 rows: {totals['total_rows']}")
    print(f"system bodies: {totals['system_bodies']}")
    print(f"identity lines: {totals['identity_lines']}")
    print(f"rows with content after <done>: {totals['trailing_after_done']}")
    print(f"held-out references: {totals['held_out_references']}")
    print(f"duplicate extra rows: {totals['duplicate_extra_rows']}")
    print(f"persona banned strings: {totals['persona_banned']}")
    print(f"trace prompt banned strings: {totals['prompt_banned']}")
    print(f"trace answer banned strings: {totals['step_banned']}")
    print("token estimate by family:")
    for name in FAMILY_NAMES:
        print(f"  {name}: {totals['tokens_by_family'][name]:,}")
    print(f"total token estimate: {sum(totals['tokens_by_family'].values()):,}")
    print(f"added rows sha256: {totals['added_rows_sha256']}")
    print(f"file sha256: {sha256_text(text)}")
    print(f"file bytes: {len(text.encode('utf-8'))}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
