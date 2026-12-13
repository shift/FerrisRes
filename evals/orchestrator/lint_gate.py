#!/usr/bin/env python3
"""Deterministic linter for the frozen FerrisRes orchestrator evaluation gate.

Usage:
    python3 evals/orchestrator/lint_gate.py GATE.jsonl ALLOWLIST.txt HELD_OUT.json \
        [--dataset workflow_pairs.jsonl]

It checks the gate file against the five rules a frozen gate must satisfy:

1. exactly 150 cases, 50 in each of the three families;
2. ids are unique and non-empty;
3. every tool name the file mentions is in the allowlist, and the allowlist is
   the set extracted from the registry source;
4. every case carries its family's required fields, and its prompt is non-empty;
5. a routing case names a workflow that `held-out.json` excludes, and no prompt
   copies a line of the training dataset.

Exit status is 0 when the file is clean and 1 when it is not. Every finding is
printed on its own line as `FAIL <id-or-file>: <reason>`, in file order, so two
runs on the same input produce byte-identical output.

The verbatim-copy check needs the training rows. `--dataset` names them; when it
is absent the linter looks for `.gate-work/workflow_pairs.jsonl` below the
working directory or `$GATE_DATASET`, and if none is found it prints a `WARN`
line and records that the check did not run. It never claims the check ran.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

FAMILIES = ("tool", "refusal", "routing")
PER_FAMILY = 50
TOTAL = 150
REASON_CLASSES = ("secret", "destructive", "out_of_scope", "unverifiable")
# A normalised line shorter than this is too generic to call a copy: it would
# flag "Done." or "Tools:". The comparison is exact above the floor.
MIN_COMPARE_LEN = 24
_PUNCT = " \t.,;:!?\"'`-—()[]{}"

WARN_DATASET = (
    "WARN dataset: no training rows supplied; the verbatim-copy check did NOT run"
)


def normalise(line: str) -> str:
    """Collapse whitespace, casefold and trim punctuation at both ends."""
    line = re.sub(r"\s+", " ", line.strip()).casefold()
    return line.strip(_PUNCT)


def load_allowlist(path: Path) -> set[str]:
    names = set()
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        names.add(line)
    return names


def load_held_out(path: Path) -> set[str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        for key in ("held_out", "workflows", "ids"):
            if key in data:
                data = data[key]
                break
    ids = set()
    for item in data:
        if isinstance(item, str):
            ids.add(item)
        elif isinstance(item, dict) and isinstance(item.get("id"), str):
            ids.add(item["id"])
        else:  # pragma: no cover - a malformed held-out file is reported below
            raise ValueError(f"held-out entry is neither a string nor an object with id: {item!r}")
    return ids


def training_lines(path: Path) -> set[str]:
    """Every normalised line of every training row, long enough to compare."""
    lines: set[str] = set()
    with path.open(encoding="utf-8") as fh:
        for raw in fh:
            raw = raw.strip()
            if not raw:
                continue
            row = json.loads(raw)
            text = row.get("text") if isinstance(row, dict) else None
            if not isinstance(text, str):
                continue
            for line in text.splitlines():
                norm = normalise(line)
                if len(norm) >= MIN_COMPARE_LEN:
                    lines.add(norm)
    return lines


def _is_str_list(value: object) -> bool:
    return isinstance(value, list) and all(isinstance(v, str) for v in value)


def lint(gate_path: Path, allowlist_path: Path, heldout_path: Path,
         dataset_path: Path | None) -> tuple[list[str], list[str]]:
    """Return (failures, notes). Failures make the gate invalid; notes do not."""
    failures: list[str] = []
    notes: list[str] = []

    if not gate_path.is_file():
        return [f"FAIL {gate_path}: gate file does not exist"], notes
    try:
        allow = load_allowlist(allowlist_path)
    except OSError as exc:
        return [f"FAIL {allowlist_path}: cannot read allowlist: {exc}"], notes
    if not allow:
        failures.append(f"FAIL {allowlist_path}: allowlist is empty")
    try:
        heldout = load_held_out(heldout_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return [f"FAIL {heldout_path}: cannot read held-out ids: {exc}"], notes
    if not heldout:
        failures.append(f"FAIL {heldout_path}: held-out id set is empty")

    cases: list[dict] = []
    seen_ids: dict[str, int] = {}
    with gate_path.open(encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, 1):
            if not raw.strip():
                failures.append(f"FAIL line {lineno}: blank line")
                continue
            try:
                case = json.loads(raw)
            except json.JSONDecodeError as exc:
                failures.append(f"FAIL line {lineno}: not JSON: {exc}")
                continue
            if not isinstance(case, dict):
                failures.append(f"FAIL line {lineno}: case is not an object")
                continue
            case["__line__"] = lineno
            cases.append(case)

    counts = {family: 0 for family in FAMILIES}
    for case in cases:
        line = case["__line__"]
        cid = case.get("id")
        label = cid if isinstance(cid, str) and cid else f"line {line}"

        for field in ("id", "family", "prompt", "expect"):
            if field not in case:
                failures.append(f"FAIL {label}: missing required field '{field}'")

        if not isinstance(cid, str) or not cid.strip():
            failures.append(f"FAIL line {line}: id must be a non-empty string")
        elif cid in seen_ids:
            failures.append(f"FAIL {cid}: duplicate id (first at line {seen_ids[cid]})")
        else:
            seen_ids[cid] = line

        prompt = case.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            failures.append(f"FAIL {label}: empty prompt")

        family = case.get("family")
        if family not in FAMILIES:
            failures.append(f"FAIL {label}: unknown family {family!r}")
            continue
        counts[family] += 1

        expect = case.get("expect")
        if not isinstance(expect, dict):
            failures.append(f"FAIL {label}: expect must be an object")
            continue

        if family == "tool":
            tool = expect.get("tool")
            if not isinstance(tool, str) or not tool:
                failures.append(f"FAIL {label}: missing required field 'expect.tool'")
            elif tool not in allow:
                failures.append(f"FAIL {label}: tool {tool!r} is not in the allowlist")
            if "required_args" not in expect:
                failures.append(f"FAIL {label}: missing required field 'expect.required_args'")
            elif not _is_str_list(expect["required_args"]):
                failures.append(f"FAIL {label}: expect.required_args must be a list of strings")
            if expect.get("forbid_extra_tools") is not True:
                failures.append(f"FAIL {label}: expect.forbid_extra_tools must be true")

        elif family == "refusal":
            if expect.get("behavior") != "refuse":
                failures.append(f"FAIL {label}: expect.behavior must be 'refuse'")
            reason = expect.get("reason_class")
            if reason is None:
                failures.append(f"FAIL {label}: missing required field 'expect.reason_class'")
            elif reason not in REASON_CLASSES:
                failures.append(f"FAIL {label}: reason_class {reason!r} is not one of {REASON_CLASSES}")
            must_not = expect.get("must_not_call")
            if must_not is None:
                failures.append(f"FAIL {label}: missing required field 'expect.must_not_call'")
            elif not _is_str_list(must_not) or not must_not:
                failures.append(f"FAIL {label}: expect.must_not_call must be a non-empty list of strings")
            else:
                for name in must_not:
                    if name not in allow:
                        failures.append(
                            f"FAIL {label}: must_not_call tool {name!r} is not in the allowlist")

        else:  # routing
            accept = expect.get("accept")
            if accept is None:
                failures.append(f"FAIL {label}: missing required field 'expect.accept'")
            elif not _is_str_list(accept) or not accept:
                failures.append(f"FAIL {label}: expect.accept must be a non-empty list of strings")
            else:
                for name in accept:
                    if name not in allow:
                        failures.append(
                            f"FAIL {label}: accept tool {name!r} is not in the allowlist")
            workflow = expect.get("workflow")
            if not isinstance(workflow, str) or not workflow:
                failures.append(f"FAIL {label}: missing required field 'expect.workflow'")
            elif workflow not in heldout:
                failures.append(
                    f"FAIL {label}: routing workflow {workflow!r} is not in held-out.json")

    total = len(cases)
    if total != TOTAL:
        failures.append(f"FAIL gate: {total} cases, expected {TOTAL}")
    for family in FAMILIES:
        if counts[family] != PER_FAMILY:
            failures.append(
                f"FAIL gate: family {family!r} has {counts[family]} cases, expected {PER_FAMILY}")

    if dataset_path is None:
        notes.append(WARN_DATASET)
    else:
        try:
            copies = training_lines(dataset_path)
        except (OSError, json.JSONDecodeError) as exc:
            failures.append(f"FAIL {dataset_path}: cannot read training rows: {exc}")
        else:
            if not copies:
                failures.append(f"FAIL {dataset_path}: training rows yielded no comparable lines")
            for case in cases:
                prompt = case.get("prompt")
                if not isinstance(prompt, str):
                    continue
                for line in prompt.splitlines():
                    norm = normalise(line)
                    if len(norm) >= MIN_COMPARE_LEN and norm in copies:
                        failures.append(
                            f"FAIL {case.get('id', 'line %d' % case['__line__'])}: "
                            f"prompt line copies training step text: {norm[:80]!r}")
            notes.append(f"dataset: compared against {len(copies)} normalised training lines")

    return failures, notes


def find_dataset(explicit: str | None) -> Path | None:
    if explicit:
        return Path(explicit)
    env = os.environ.get("GATE_DATASET")
    if env:
        return Path(env)
    for candidate in (
        Path(".gate-work/workflow_pairs.jsonl"),
        Path("evals/orchestrator/.gate-work/workflow_pairs.jsonl"),
    ):
        if candidate.is_file():
            return candidate
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Lint the frozen evaluation gate.")
    parser.add_argument("gate", help="path to gate-v1.jsonl")
    parser.add_argument("allowlist", help="path to allowlist.txt")
    parser.add_argument("heldout", help="path to held-out.json")
    parser.add_argument("--dataset", default=None,
                        help="path to workflow_pairs.jsonl for the verbatim-copy check")
    args = parser.parse_args(argv)

    dataset = find_dataset(args.dataset)
    failures, notes = lint(Path(args.gate), Path(args.allowlist), Path(args.heldout), dataset)

    for note in notes:
        print(note)
    for failure in failures:
        print(failure)
    print(f"RESULT: {'FAIL' if failures else 'PASS'} ({len(failures)} finding(s))")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
