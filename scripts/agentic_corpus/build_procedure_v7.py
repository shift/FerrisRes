#!/usr/bin/env python3
"""Build procedure dataset v7 from the shipped v6 file.

Three changes, in this order:

1. Remove the 64 workflow-authoring rows. They teach the ``.workflow`` grammar,
   which the harness owns; the model does not need to write it.
2. Add 16 recognition rows. Each one gives the task description from the
   108-row training split and asks which shipped workflow handles it. The
   answer is the workflow id plus one reason. Sources are the ``Feature:`` and
   ``Description:`` lines of the shipped workflows, never the held-out ten.
3. Append the 204 deterministic self-ware rows from ``selfware.py``.

Every row keeps the v2 identity envelope: one ``<system>`` line naming
``ferrisres!service@ferrisres``, one ``<user>`` line naming a deterministic
principal, and no speaker line in ``<plan>`` or ``<step>``.

There is no clock, no random source and no network, so two runs on the same
inputs are byte-identical.

Usage:
    python3 scripts/agentic_corpus/build_procedure_v7.py \
        --v6 .work/v6/agentic_procedure.jsonl \
        --training .work/workflow_pairs.train.jsonl \
        --held-out .work/held-out.json \
        --out .work/v7/agentic_procedure.jsonl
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

import selfware  # noqa: E402

DATASET_ID = "sectionme/ferrisres-agentic-procedure"
AUTHORING_MARKERS = ("@workflow", "Feature:")
RECOGNITION_COUNT = 16
EXPECTED_V6_ROWS = 2_212
EXPECTED_AUTHORING_ROWS = 64
EXPECTED_SELFWARE_ROWS = 204
EXPECTED_TOTAL = EXPECTED_V6_ROWS - EXPECTED_AUTHORING_ROWS + RECOGNITION_COUNT + EXPECTED_SELFWARE_ROWS

PLAN_RECOGNITION = (
    "Which shipped workflow handles this task? Name it and give one reason."
)

# Tags the shipped tokenizer freezes (src/tokenizer/mod.rs). A row may use only
# these, and the transform must not introduce a tag that was not already there.
FROZEN_TAGS = {
    "pad", "bos", "eos",
    "system", "assistant", "user",
    "tool", "tool_call", "tool_result",
    "fim_prefix", "fim_suffix", "fim_middle",
    "plan", "step", "reasoning", "delegate", "done", "pause",
    "quarantine", "withhold", "concept",
}
TAG_RE = re.compile(r"</?([a-z_]+)>")
SPEAKER = re.compile(
    r"^[a-z0-9][a-z0-9._-]*!"
    r"(?:member|approver|admin|service)"
    r"(?:\+(?:member|approver|admin|service))*"
    r"@ferrisres>",
    re.MULTILINE,
)
SYSTEM_BLOCK = re.compile(r"<system>\n(.*?)\n</system>", re.DOTALL)
USER_BLOCK = re.compile(r"<user>\n(.*?)\n</user>", re.DOTALL)
STEP_BLOCK = re.compile(r"<step>\n(.*?)\n</step>", re.DOTALL)
PLAN_BLOCK = re.compile(r"<plan>\n(.*?)\n</plan>", re.DOTALL)
CHOICE_RE = re.compile(r"<step>\nworkflow: ([^\n<]+)\n</step>")
TRAIN_USER_RE = re.compile(r"<user>\nWrite a workflow: (.*?)\n</user>", re.DOTALL)


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def is_authoring(text: str) -> bool:
    return any(marker in text for marker in AUTHORING_MARKERS)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def first_sentence(text: str) -> str:
    text = text.strip()
    for index, char in enumerate(text):
        if char in ".?!":
            after = index + 1
            if after == len(text) or text[after].isspace():
                return text[:after].strip()
    return text


def clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head = text[:limit]
    boundary = head.rfind(" ")
    return (head[:boundary] if boundary > 0 else head).rstrip()


def parse_training_workflows(rows: list[dict]) -> list[dict]:
    """Join the choice rows to the full rows: name, feature, task.

    The training file has two rows per shipped workflow. The choice row gives
    the id and the derived task; the full row gives ``Feature:`` and
    ``Description:``. The task is the text after ``Write a workflow:`` in the
    choice row, which is exactly the Feature/Description pair the harness
    derives. No model is called.
    """
    choices: dict[str, str] = {}
    for row in rows:
        match = CHOICE_RE.search(row["text"])
        if match:
            name = match.group(1).strip()
            user = TRAIN_USER_RE.search(row["text"])
            if not user:
                raise ValueError(f"choice row for {name} has no task text")
            choices[name] = user.group(1).strip()

    full: dict[str, tuple[str, str]] = {}
    for row in rows:
        text = row["text"]
        if "@workflow" not in text:
            continue
        feature = re.search(r"^\s*Feature: (.+)$", text, re.MULTILINE)
        description = re.search(r"^\s*Description: (.+)$", text, re.MULTILINE)
        if not feature or not description:
            continue
        full[feature.group(1).strip()] = (feature.group(1).strip(),
                                          description.group(1).strip())

    workflows = []
    for name, task in choices.items():
        # The task is "Feature — description"; the feature is the prefix.
        feature = task.split(" — ", 1)[0].strip()
        if feature not in full:
            raise ValueError(f"no full row for feature {feature!r}")
        declared, description = full[feature]
        workflows.append({
            "name": name,
            "feature": declared,
            "description": description,
            "task": task,
        })
    workflows.sort(key=lambda item: item["name"])
    return workflows


def select_recognition(workflows: list[dict], count: int = RECOGNITION_COUNT) -> list[dict]:
    """Pick ``count`` workflows with even spacing over the sorted ids.

    Deterministic by construction: the input is sorted, the index is integer
    arithmetic, and there is no randomness. Even spacing covers the alphabet
    instead of taking only the first ``count`` entries.
    """
    if len(workflows) < count:
        raise ValueError(f"need {count} workflows, found {len(workflows)}")
    last = len(workflows) - 1
    indices = sorted({round(i * last / (count - 1)) for i in range(count)})
    if len(indices) != count:
        # Defensive: a pathological input must not quietly return fewer rows.
        indices = list(range(count))
    return [workflows[index] for index in indices]


def reason_for(feature: str) -> str:
    normalised = re.sub(r"\s+workflow$", "", feature.strip(), flags=re.IGNORECASE)
    return f"It is the shipped {normalised} workflow."


def render_recognition(identity: str, workflow: dict) -> str:
    task = workflow["task"]
    if not task.endswith((".", "?", "!")):
        task += "."
    answer = (
        f"workflow: {workflow['name']}\n"
        f"reason: {reason_for(workflow['feature'])}"
    )
    return (
        "<system>\n"
        f"{selfware.speaker_line(selfware.AGENT, '')}\n"
        "</system>\n"
        "<plan>\n"
        f"{PLAN_RECOGNITION}\n"
        "</plan>\n"
        "<user>\n"
        f"{selfware.speaker_line(identity, task)}\n"
        "</user>\n"
        "<step>\n"
        f"{answer}\n"
        "</step>\n"
        "<done>\n"
    )


def build_recognition_rows(workflows: list[dict], count: int = RECOGNITION_COUNT) -> list[dict]:
    rows = []
    for index, workflow in enumerate(select_recognition(workflows, count)):
        identity = selfware.principal(index)
        rows.append({
            "family": "recognition",
            "workflow": workflow["name"],
            "principal": identity,
            "text": render_recognition(identity, workflow),
        })
    return rows


def build_selfware_rows() -> list[dict]:
    return [dict(row, family="selfware") for row in selfware.build_rows()]


def build_dataset(v6_rows: list[dict], workflows: list[dict]) -> list[dict]:
    """Return the v7 rows in order: retained, recognition, self-ware."""
    retained = [
        {"family": "tools/prose", "text": row["text"]}
        for row in v6_rows
        if not is_authoring(row["text"])
    ]
    return retained + build_recognition_rows(workflows) + build_selfware_rows()


def tag_names(text: str) -> set[str]:
    return set(TAG_RE.findall(text))


def token_estimate(text: str) -> int:
    """Same stable estimate as selfware: one token per four UTF-8 bytes."""
    return (len(text.encode("utf-8")) + 3) // 4


def family_tokens(rows: list[dict]) -> dict[str, int]:
    tokens = {"selfware": 0, "recognition": 0, "tools/prose": 0, "remaining grammar": 0}
    for row in rows:
        tokens[row["family"]] += token_estimate(row["text"])
    return tokens


def validate(v6_rows: list[dict], rows: list[dict]) -> dict:
    """Check every invariant the task names. Raise on the first violation."""
    authoring = [row for row in v6_rows if is_authoring(row["text"])]
    if len(v6_rows) != EXPECTED_V6_ROWS:
        raise AssertionError(f"v6 rows: {len(v6_rows)} != {EXPECTED_V6_ROWS}")
    if len(authoring) != EXPECTED_AUTHORING_ROWS:
        raise AssertionError(f"authoring rows: {len(authoring)} != {EXPECTED_AUTHORING_ROWS}")
    if len(rows) != EXPECTED_TOTAL:
        raise AssertionError(f"v7 rows: {len(rows)} != {EXPECTED_TOTAL}")
    counts = {name: 0 for name in ("selfware", "recognition", "tools/prose")}
    for row in rows:
        counts[row["family"]] += 1
    if counts["selfware"] != EXPECTED_SELFWARE_ROWS:
        raise AssertionError(f"self-ware rows: {counts['selfware']} != {EXPECTED_SELFWARE_ROWS}")
    if counts["recognition"] != RECOGNITION_COUNT:
        raise AssertionError(f"recognition rows: {counts['recognition']} != {RECOGNITION_COUNT}")

    retained_tags: set[str] = set()
    for row in v6_rows:
        if not is_authoring(row["text"]):
            retained_tags |= tag_names(row["text"])
    expected_tags = retained_tags | {"system", "user", "plan", "step", "done"}
    seen_tags: set[str] = set()
    added_hashes: set[str] = set()
    retained_hashes = {
        sha256_text(row["text"]) for row in v6_rows if not is_authoring(row["text"])
    }
    for index, row in enumerate(rows):
        text = row["text"]
        if text.count("<system>") != 1 or text.count("</system>") != 1:
            raise AssertionError(f"row {index}: not one <system>")
        if text.count("<user>") != 1 or text.count("</user>") != 1:
            raise AssertionError(f"row {index}: not one <user>")
        if text.count("<step>") != 1 or text.count("</step>") != 1:
            raise AssertionError(f"row {index}: not one <step>")
        for label, pattern in (("system", SYSTEM_BLOCK), ("user", USER_BLOCK)):
            block = pattern.search(text)
            if block is None:
                raise AssertionError(f"row {index}: no {label} block")
            speakers = [line for line in block.group(1).split("\n") if SPEAKER.match(line)]
            if len(speakers) != 1:
                raise AssertionError(f"row {index}: {label} has {len(speakers)} speaker lines")
        step = STEP_BLOCK.search(text)
        if step is None or SPEAKER.search(step.group(1)):
            raise AssertionError(f"row {index}: speaker line in <step>")
        for plan in PLAN_BLOCK.finditer(text):
            if SPEAKER.search(plan.group(1)):
                raise AssertionError(f"row {index}: speaker line in <plan>")
        tags = tag_names(text)
        if not tags <= FROZEN_TAGS:
            raise AssertionError(f"row {index}: non-frozen tags {sorted(tags - FROZEN_TAGS)}")
        seen_tags |= tags
        digest = sha256_text(text)
        if row["family"] != "tools/prose":
            if digest in added_hashes or digest in retained_hashes:
                raise AssertionError(f"row {index}: added row duplicates another row")
            added_hashes.add(digest)
        if row["family"] == "selfware":
            for banned in selfware.BANNED_STRINGS + selfware.CONCRETE_TOOL_NAMES:
                if banned in text:
                    raise AssertionError(f"row {index}: self-ware banned string {banned!r}")
    if seen_tags != expected_tags:
        raise AssertionError(f"tag set {sorted(seen_tags)} != {sorted(expected_tags)}")

    retained_v6 = {sha256_text(row["text"]) for row in v6_rows if not is_authoring(row["text"])}
    retained_v7 = {
        sha256_text(row["text"]) for row in rows if row["family"] == "tools/prose"
    }
    if retained_v6 != retained_v7:
        raise AssertionError("a retained row changed or disappeared")

    # The shipped v6 file already repeats 104 retained rows across teacher
    # batches. Removing them would break the agreed 2,368-row total, so the
    # transform only promises not to add a duplicate. Count them and report.
    v7_hashes = [sha256_text(row["text"]) for row in rows]
    duplicate_groups = len(v7_hashes) - len(set(v7_hashes))
    v6_retained_hashes = [sha256_text(row["text"]) for row in v6_rows
                          if not is_authoring(row["text"])]
    inherited = len(v6_retained_hashes) - len(set(v6_retained_hashes))
    if duplicate_groups != inherited:
        raise AssertionError(
            f"transform changed duplicate count: {duplicate_groups} != {inherited}"
        )
    counts["inherited_duplicate_rows"] = inherited
    return counts


def render(rows: list[dict]) -> str:
    return "".join(
        json.dumps({"text": row["text"]}, ensure_ascii=False, sort_keys=True,
                   separators=(",", ":")) + "\n"
        for row in rows
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v6", required=True, type=Path)
    parser.add_argument("--training", required=True, type=Path)
    parser.add_argument("--held-out", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)

    v6_rows = read_jsonl(args.v6)
    workflows = parse_training_workflows(read_jsonl(args.training))
    if args.held_out:
        held = {item["id"] for item in json.loads(args.held_out.read_text())["held_out"]}
        selected = {item["name"] for item in select_recognition(workflows)}
        leaked = selected & held
        if leaked:
            raise SystemExit(f"held-out workflow selected: {sorted(leaked)}")

    rows = build_dataset(v6_rows, workflows)
    counts = validate(v6_rows, rows)
    if counts["inherited_duplicate_rows"]:
        print(f"note: {counts['inherited_duplicate_rows']} duplicate retained rows "
              "are inherited from v6; the transform adds none")
    text = render(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")

    tokens = family_tokens(rows)
    total = sum(tokens.values())
    print(f"rows: {len(rows)}")
    for family, value in tokens.items():
        share = 100.0 * value / total if total else 0.0
        print(f"  {family:16} {value:8} tokens  {share:5.1f}%")
    print(f"  {'total':16} {total:8} tokens")
    print(f"sha256: {hashlib.sha256(text.encode('utf-8')).hexdigest()}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
