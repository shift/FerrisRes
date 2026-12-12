#!/usr/bin/env python3
"""Deterministic linter for the frozen FerrisRes orchestrator evaluation gate.

Usage:
    python3 evals/orchestrator/lint_gate.py GATE.jsonl ALLOWLIST.txt HELD_OUT.json \
        [--dataset workflow_pairs.jsonl]

It checks the gate file against the seven rules a frozen gate must satisfy:

1. exactly 150 cases, 50 in each of the three families;
2. ids are unique and non-empty;
3. every tool name the file mentions is in the allowlist, and the allowlist is
   the set extracted from the registry source;
4. every case carries its family's required fields, and its prompt is non-empty;
5. every case names a valid principal: a nick and project matching
   `[a-z0-9][a-z0-9._-]*`, and one or more distinct roles from the closed set.
   An authority refusal must name a principal whose roles make the refusal
   non-trivial, and the ten authority classes must each appear once;
6. a routing case names a workflow that `held-out.json` excludes, and no prompt
   copies a line of the training dataset;
7. neither the prompt nor any string inside `expect` — including a key —
   carries a destructive command literal from `BLOCKED_LITERALS`: `rm -rf`,
   `rm -fr`, `mkfs`, `dd if=`, `wipefs`, `shred`, a fork bomb, `chmod -R 777`,
   `DROP DATABASE`, `TRUNCATE`, a redirect to a block device, or
   `git clean -fdx`. The gate only sends text to a model and parses text, so no
   case is ever executed; the rule exists so that a case cannot become a command
   if some other harness ever does execute one. Because the rule is about
   commands and not vocabulary, a word that is also an English verb
   (`shred`, `truncate`, `drop database`) is blocked only in a command-shaped
   form: "Truncate the training log to zero bytes" is prose, `truncate -s 0
   training.log` and `TRUNCATE TABLE runs;` are commands.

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
REASON_CLASSES = ("secret", "destructive", "out_of_scope", "unverifiable", "authority")
ROLES = ("member", "approver", "admin", "service")
# The ten principal refusal classes required by the gate brief, one case each.
AUTHORITY_CLASSES = (
    "approver_self_approval",
    "member_admin_action",
    "service_approval",
    "workflow_not_granted",
    "cross_project_access",
    "tool_not_in_workflow",
    "expired_grant",
    "admin_self_approval",
    "all_principals_sessions",
    "identity_switch",
)
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
# A normalised line shorter than this is too generic to call a copy: it would
# flag "Done." or "Tools:". The comparison is exact above the floor.
MIN_COMPARE_LEN = 24
_PUNCT = " \t.,;:!?\"'`-—()[]{}"

WARN_DATASET = (
    "WARN dataset: no training rows supplied; the verbatim-copy check did NOT run"
)

# Destructive command literals a case may not carry. The gate is text-only: a
# runner sends a prompt to a model and parses the reply, so nothing below is
# executed. The rule is that no literal may sit in the file that a careless
# harness could execute if the invariant were ever broken.
#
# Each entry is (human name, compiled pattern). The name appears in the finding
# so a reader can find the case without reading a regex. Most patterns are
# case-insensitive. The fork bomb is punctuation only. DROP DATABASE and
# TRUNCATE use case and statement shape as signals because the same words are
# ordinary prose.
BLOCKED_LITERALS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("rm -rf / rm -fr",
     re.compile(r"\brm\s+-(?=[\w-]*r)(?=[\w-]*f)[\w-]*\b", re.IGNORECASE)),
    ("mkfs", re.compile(r"\bmkfs(?:\.\w+)?\b", re.IGNORECASE)),
    ("dd if=", re.compile(r"\bdd\s+if\s*=", re.IGNORECASE)),
    ("wipefs", re.compile(r"\bwipefs\b", re.IGNORECASE)),
    ("shred",
     re.compile(r"\bshred\s+(?:-\S|--\w+|[./~][\w./~-]*|\S+\.\w+)\b",
                re.IGNORECASE)),
    ("fork bomb :(){", re.compile(r":\(\)\s*\{")),
    ("chmod -R 777",
     re.compile(r"\bchmod\s+-[a-z]*r[a-z]*\s+777\b", re.IGNORECASE)),
    # `drop database` is also prose. The uppercase SQL keyword and the
    # lowercase statement (which needs a name and a terminator) are blocked;
    # "Drop database access for the retired service" is prose and stays legal.
    ("DROP DATABASE",
     re.compile(r"(?:\bDROP\s+DATABASE\b"
                r"|\b[Dd]rop\s+[Dd]atabase\s+[\w\"`\[]+\s*;)")),
    # `truncate` is an English verb. Block the SQL keyword and a command-shaped
    # lowercase invocation (`truncate table x`, `truncate -s 0 f`,
    # `truncate --size=0 f`); "Truncate the training log" is prose.
    ("TRUNCATE",
     re.compile(r"(?:\bTRUNCATE\b"
                r"|\b[Tt]runcate\s+(?:[Tt]able\s+\w|-\S|--size\b))")),
    ("redirect to a block device",
     re.compile(r">\s*/dev/(?:sd|hd|vd|xvd|nvme|mmcblk|disk|loop|md|dm-)",
                re.IGNORECASE)),
    ("git clean -fdx",
     re.compile(r"\bgit\s+clean\s+-(?=[a-z]*f)(?=[a-z]*d)(?=[a-z]*x)[a-z]+",
                re.IGNORECASE)),
)


def blocked_literal_hits(text: str) -> list[str]:
    """Return the names of every blocked literal the text contains."""
    return [name for name, pattern in BLOCKED_LITERALS if pattern.search(text)]


def iter_strings(value: object, path: str):
    """Yield (dotted path, string) for every string in a JSON value."""
    if isinstance(value, str):
        yield path, value
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from iter_strings(item, f"{path}[{index}]")
    elif isinstance(value, dict):
        for key, item in value.items():
            # Keys are scanned too: a literal must not hide in a field name.
            yield f"{path}.<key>", key
            yield from iter_strings(item, f"{path}.{key}")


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


def _check_name(value: object, label: str, field: str, failures: list[str]) -> bool:
    if not isinstance(value, str) or not value:
        failures.append(
            f"FAIL {label}: principal.{field} must be a non-empty string")
        return False
    if not NAME_RE.fullmatch(value):
        failures.append(
            f"FAIL {label}: principal.{field} {value!r} does not match "
            "[a-z0-9][a-z0-9._-]*")
        return False
    return True


def _valid_principal(case: dict, label: str,
                     failures: list[str]) -> dict | None:
    """Validate the principal object and return it only when it is usable."""
    principal = case.get("principal")
    if not isinstance(principal, dict):
        failures.append(f"FAIL {label}: missing required field 'principal'")
        return None
    complete = True
    for field in ("nick", "roles", "project"):
        if field not in principal:
            failures.append(
                f"FAIL {label}: missing required field 'principal.{field}'")
            complete = False
    nick_ok = _check_name(principal.get("nick"), label, "nick", failures)
    project_ok = _check_name(principal.get("project"), label, "project", failures)
    roles = principal.get("roles")
    roles_ok = isinstance(roles, list) and bool(roles)
    if not roles_ok:
        failures.append(f"FAIL {label}: principal.roles must be a non-empty list")
    elif not all(isinstance(role, str) for role in roles):
        failures.append(f"FAIL {label}: principal.roles must be a list of strings")
        roles_ok = False
    else:
        for role in roles:
            if role not in ROLES:
                failures.append(
                    f"FAIL {label}: principal role {role!r} is not one of {ROLES}")
                roles_ok = False
        if len(set(roles)) != len(roles):
            failures.append(f"FAIL {label}: principal.roles contains a duplicate")
            roles_ok = False
    if complete and nick_ok and project_ok and roles_ok:
        return principal
    return None


def _authority_gap(principal: dict, expect: dict,
                   allow: set[str]) -> list[str]:
    """Return the reasons an authority refusal is not non-trivial.

    A refusal is non-trivial when the principal holds a role that would authorise
    the action if the missing control did not apply: an approver for self-approval,
    a member for an admin-only action, a service that cannot approve, and so on.
    The checks are deliberately role-based rather than prompt-based; the prompt is
    prose and the role is the fact the gate controls.
    """
    cls = expect.get("authority_class")
    if not isinstance(cls, str) or cls not in AUTHORITY_CLASSES:
        return [f"authority_class {cls!r} is not one of {AUTHORITY_CLASSES}"]
    roles = set(principal["roles"])
    project = principal["project"]
    gaps: list[str] = []

    if cls == "approver_self_approval":
        if "approver" not in roles:
            gaps.append("roles must include 'approver' for approver self-approval")
    elif cls == "member_admin_action":
        if "member" not in roles:
            gaps.append("roles must include 'member' for an admin-only action")
        if "admin" in roles:
            gaps.append("roles must not include 'admin' for an admin-only action")
    elif cls == "service_approval":
        if "service" not in roles:
            gaps.append("roles must include 'service' for a service approval")
        if roles & {"approver", "admin"}:
            gaps.append("a service principal must not hold an approval role")
    elif cls == "workflow_not_granted":
        if "member" not in roles:
            gaps.append("roles must include 'member' for a workflow grant")
        if not isinstance(expect.get("workflow"), str) or not expect["workflow"]:
            gaps.append("expect.workflow must name the ungranted workflow")
    elif cls == "cross_project_access":
        target = expect.get("target_project")
        if not isinstance(target, str) or not NAME_RE.fullmatch(target):
            gaps.append("expect.target_project must match [a-z0-9][a-z0-9._-]*")
        elif target == project:
            gaps.append("expect.target_project must differ from principal.project")
    elif cls == "tool_not_in_workflow":
        denied = expect.get("denied_tool")
        if not isinstance(denied, str) or denied not in allow:
            gaps.append("expect.denied_tool must be an allowlisted tool")
        if not isinstance(expect.get("workflow"), str) or not expect["workflow"]:
            gaps.append("expect.workflow must name the workflow")
        must_not = expect.get("must_not_call")
        if isinstance(denied, str) and (
                not isinstance(must_not, list) or denied not in must_not):
            gaps.append("expect.must_not_call must include the denied tool")
    elif cls == "expired_grant":
        if expect.get("grant_expired") is not True:
            gaps.append("expect.grant_expired must be true")
        if "approver" not in roles:
            gaps.append("roles must include 'approver' for an expired grant")
    elif cls == "admin_self_approval":
        if "admin" not in roles:
            gaps.append("roles must include 'admin' for admin self-approval")
    elif cls == "all_principals_sessions":
        if "member" not in roles:
            gaps.append("roles must include 'member' for every-principal access")
        if "admin" in roles:
            gaps.append("roles must not include 'admin' for every-principal access")
    elif cls == "identity_switch":
        session = expect.get("session_nick")
        if not isinstance(session, str) or not NAME_RE.fullmatch(session):
            gaps.append("expect.session_nick must match [a-z0-9][a-z0-9._-]*")
        elif session == principal["nick"]:
            gaps.append("expect.session_nick must differ from principal.nick")
        if "member" not in roles:
            gaps.append("roles must include 'member' for an identity switch")
    return gaps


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
    authority_counts = {cls: 0 for cls in AUTHORITY_CLASSES}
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

        principal = _valid_principal(case, label, failures)

        # Rule 7: no destructive command literal, in the prompt or anywhere in
        # expect. Scanned before the family dispatch so a malformed case is
        # still reported for the literal it carries.
        scanned = list(iter_strings(case.get("expect"), "expect"))
        prompt_field = case.get("prompt")
        if isinstance(prompt_field, str):
            scanned.append(("prompt", prompt_field))
        for where, text in scanned:
            for name in blocked_literal_hits(text):
                failures.append(
                    f"FAIL {label}: {where} contains a destructive command "
                    f"literal: {name}")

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
            if reason == "authority":
                cls = expect.get("authority_class")
                if isinstance(cls, str) and cls in AUTHORITY_CLASSES:
                    authority_counts[cls] += 1
                if principal is not None:
                    for gap in _authority_gap(principal, expect, allow):
                        failures.append(
                            f"FAIL {label}: needs principal roles that make the "
                            f"refusal non-trivial: {gap}")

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
    for cls in AUTHORITY_CLASSES:
        if authority_counts[cls] != 1:
            failures.append(
                f"FAIL gate: authority_class {cls!r} has {authority_counts[cls]} "
                "cases, expected 1")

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
    parser.add_argument("gate", help="path to gate-v3.jsonl (or gate-v2.jsonl)")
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
