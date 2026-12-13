#!/usr/bin/env python3
"""Deterministic audit of `Tools:` declarations against workflow step text.

Usage:
    python3 evals/orchestrator/audit_tools.py \
        --dataset workflow_pairs.jsonl \
        --allowlist evals/orchestrator/allowlist.txt \
        --held-out evals/orchestrator/held-out.json \
        --gate evals/orchestrator/gate-v1.jsonl \
        --out evals/orchestrator/workflow-tool-audit.json \
        --patch evals/orchestrator/training-patch.jsonl

The audit reads the workflow-pairs dataset (two rows per workflow: a routing
row ending in `workflow: <id>` and a full `@workflow` row). It pairs them by
the `<user>` text, so every record has the workflow id the routing row names.

For each full workflow row it records four mismatch classes:

  a  an explicit tool name in a step's prose is absent from that state's
     `Tools:` list. "Explicit" means a call/use verb governs the name, the name
     is not negated, and the name is not a JSON value (for example
     `operation_gate`'s `"tool": "file_edit"` argument).
  b  a `Tools:` entry is never referenced anywhere in the workflow (a union
     over states, not a per-state warning: a state may legitimately grant a
     tool it does not call).
  c  a state's step text names no mechanism at all. Such a state cannot be
     tested for routing because there is no tool to route to.
  d  a declared tool is not in `allowlist.txt`.

Severity is per workflow:

  contradictory  class a for an action tool (not the terminal `done`/`failed`),
                 or class d for a name that is neither in the allowlist, nor a
                 documented registry gap, nor a dynamic MCP name.
  ambiguous      only terminal-tool omissions, verb-inferred omissions,
                 documented registry gaps, dynamic names, mechanism-less
                 non-terminal states, or non-blanket unused grants.
  benign         no finding, or only blanket `skill_read`/`skill_search`
                 grants and terminal states with no mechanism.

The analyser never writes to the dataset. `--patch` emits corrected rows, one
JSON object per line, only for workflows whose defect is deterministic to fix:
a missing allowlisted tool is added to the state that calls it, and a declared
tool is removed only when it is referenced nowhere in the whole workflow, is
not a blanket skill grant, and is in the allowlist. Nothing is uploaded.

Exit status is 0 when the audit ran. Findings are data, not an error.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Any, Iterable

# Names that are ordinary English words as well as tool names. They count as a
# reference only when a call/use verb governs them; "by consensus" and "retry
# the command" are not tool calls.
BARE_NAMES = {
    "bash",
    "done",
    "failed",
    "retry",
    "escalate",
    "consensus",
    "rename",
    "logs",
}

# Names that the gate README already records as shipped but absent from the
# default run registry. They are a known registry gap, not a new invention.
DOCUMENTED_REGISTRY_GAPS = {"file_write", "session_notebook", "web_search"}

# Blanket discovery grants. They are declared in almost every state, so an
# unused one is a benign style fact rather than a defect.
BLANKET_GRANTS = {"skill_read", "skill_search"}

TERMINAL_TOOLS = {"done", "failed"}

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "when", "to", "of",
    "in", "on", "for", "with", "by", "from", "as", "at", "is", "are", "was",
    "were", "be", "been", "it", "its", "this", "that", "these", "those", "not",
    "no", "so", "than", "after", "before", "into", "over", "under", "only",
    "one", "two", "three", "four", "five", "each", "every", "any", "all",
    "must", "may", "can", "do", "does", "did", "has", "have", "had", "will",
    "would", "should", "could", "you", "your", "we", "our", "they", "their",
    "use", "call", "named", "name", "step", "state", "run", "runs",
}

# A call/use verb. "with" is included because the corpus writes "Link the
# design to the spec with memory_link"; "by" is excluded because "written by
# bash" is a description of a prior result, not an instruction.
# "with" is deliberately absent: "with zero failed" and "with the check that
# failed" are descriptions, not calls. A tool joined by "with" is still a
# mention (for class b), and the exact-name path below keeps it visible.
CALL_VERB = re.compile(
    r"\b(?:Call|call|calls|called|Use|use|using|Invoke|invoke|Execute|execute|"
    r"via|through)\b"
)

NEGATION = re.compile(
    r"\b(?:never|not|don['’]t|do not|does not|doesn['’]t|without|avoid|no|"
    r"neither|nor)\b[^.;\n]{0,45}$",
    re.IGNORECASE,
)

JSON_TOOL_VALUE = re.compile(r'"tool"\s*:\s*"$')

# Verb inference for steps that use a phrase rather than a tool name. Each
# entry maps a phrase to a set of tools that could satisfy it. A requirement is
# only reported when none of the alternatives is declared.
VERB_PATTERNS: list[tuple[str, re.Pattern[str], set[str]]] = [
    (
        "run tests",
        re.compile(
            r"\b(?:run|runs|execute|re-run|rerun)\s+(?:the\s+|a\s+|one\s+)?"
            r"(?:tests?|test suite|suite|workspace suite|test command)\b",
            re.IGNORECASE,
        ),
        {"run_tests", "bash"},
    ),
    (
        "run build",
        re.compile(
            r"\b(?:run|runs|execute|re-run|rerun)\s+(?:the\s+|a\s+)?"
            r"(?:build|compile|format check|clippy|check command|verify command|verify)\b",
            re.IGNORECASE,
        ),
        {"build_check", "verify_build", "bash"},
    ),
    (
        "run command",
        re.compile(
            r"\b(?:run|runs|execute)\s+(?:the\s+|a\s+|any\s+|this\s+|that\s+)?"
            r"(?:\w+'s\s+)?(?:\w+\s+)?"
            r"(?:command|shell|script|loop|parser|\w*_command|"
            r"metric command|recording command|smoke command)\b",
            re.IGNORECASE,
        ),
        {"bash"},
    ),
    (
        "read file",
        re.compile(
            r"\b(?:read|open|inspect|view|load|examine|examines)\s+"
            r"(?:the\s+|a\s+|one\s+|any\s+|every\s+|each\s+)?(?:\w+\s+)?"
            r"(?:files?|source|sources?|module|path|note|checklist|document|diff|"
            r"logs?|results?|changes?|function|code|state|status|workspace)\b",
            re.IGNORECASE,
        ),
        {"file_read", "file_grep", "git_diff", "bash"},
    ),
    (
        "write file",
        re.compile(
            r"\b(?:write|create|save|produce)\s+"
            r"(?:a\s+|the\s+|one\s+|this\s+|an\s+)?(?:\w+\s+)?"
            r"(?:files?|note|report|document|plan|spec|brief)\b",
            re.IGNORECASE,
        ),
        {"new_file", "file_edit", "file_write", "memory_store", "bash"},
    ),
    (
        "list files",
        re.compile(
            r"\b(?:list|survey|enumerate)\s+(?:the\s+)?(?:\w+\s+)?"
            r"(?:files?|directory|entries|contents|tree)\b",
            re.IGNORECASE,
        ),
        {"file_ls", "file_glob", "bash"},
    ),
    (
        "search files",
        re.compile(
            r"\b(?:search|grep|find)\s+(?:for\s+)?(?:the\s+|a\s+)?"
            r"(?:files?|source|code|text|logs?|tree|pattern|string)\b",
            re.IGNORECASE,
        ),
        {"file_grep", "file_glob", "memory_search", "knowledge_query",
         "db_search", "web_search", "tool_search", "bash"},
    ),
    (
        "commit",
        re.compile(
            r"\b(?:git commit|commit(?:s|ting)?\s+"
            r"(?:the|this|it|them|your|all|changes?|the change|the file))\b",
            re.IGNORECASE,
        ),
        {"git_commit", "bash"},
    ),
    (
        "diff",
        re.compile(
            r"\b(?:git diff|(?:view|inspect|read|show|load)\s+(?:the\s+)?diff)\b",
            re.IGNORECASE,
        ),
        {"git_diff", "bash"},
    ),
    (
        "move file",
        re.compile(
            r"\b(?:move|rename)\s+(?:the\s+|a\s+|one\s+)?(?:files?|path)\b",
            re.IGNORECASE,
        ),
        {"file_move", "bash"},
    ),
    (
        "fetch web",
        re.compile(
            r"\b(?:fetch|fetches|download|browse|navigate)\s+(?:the\s+|a\s+|one\s+|each\s+)?"
            r"(?:url|page|web|site|document|result|link|sources?)\b",
            re.IGNORECASE,
        ),
        {"web_fetch", "web_navigate", "document_fetch", "bash"},
    ),
    (
        "store memory",
        re.compile(
            r"\b(?:store|save|record)\s+(?:a\s+|the\s+|one\s+|an\s+)?"
            r"(?:memory|entit(?:y|ies)|reasoning|lesson|report)\b|"
            r"\b(?:write|store|save|record)\b[^.\n]{0,20}\bmemory\b",
            re.IGNORECASE,
        ),
        {"memory_store"},
    ),
    (
        "read memory",
        re.compile(
            r"\b(?:query|read|look up|search)\s+(?:the\s+|a\s+|one\s+)?"
            r"(?:memory|entit(?:y|ies)|records?)\b",
            re.IGNORECASE,
        ),
        {"memory_query", "memory_get", "memory_search"},
    ),
    (
        "git status",
        re.compile(
            r"\b(?:git status|working tree state|working tree status)\b",
            re.IGNORECASE,
        ),
        {"git_status", "bash"},
    ),
    (
        "edit code",
        re.compile(
            r"\b(?:edit|edits|modify|modifies|refactor|patch|implement|implements)\s+"
            r"(?:the\s+|a\s+|one\s+)?"
            r"(?:files?|module|code|source|function|implementation|tests?|changes?)\b|"
            r"\bchange\s+(?:the\s+)?(?:code|source|module|implementation)\b",
            re.IGNORECASE,
        ),
        {"file_edit", "ast_edit", "bash"},
    ),
    (
        "create entity",
        re.compile(
            r"\b(?:create|creates|write|writes|record|records|store|stores|seed|seeds)\s+"
            r"(?:a\s+|the\s+|one\s+|an\s+)?(?:each\s+|final\s+|new\s+)?"
            r"(?:tasks?|subtasks?|entit(?:y|ies)|reports?|specs?|designs?|lessons?|"
            r"proposals?|briefs?|notes?|documents?|plans?|reasoning|list)\b",
            re.IGNORECASE,
        ),
        {"memory_store", "new_file", "file_edit", "bash"},
    ),
    (
        "ask human",
        re.compile(
            r"\b(?:ask|present|offer|grill|confirm with|hand off)\s+(?:the\s+|a\s+)?"
            r"(?:user|human|operator|candidate|persona)\b",
            re.IGNORECASE,
        ),
        {"ask_human", "escalate"},
    ),
    (
        "build prototype",
        re.compile(
            r"\b(?:build|create)\s+(?:a\s+|the\s+)?"
            r"(?:prototype|ui|app|branch|workspace)\b",
            re.IGNORECASE,
        ),
        {"new_file", "file_edit", "bash", "workspace_create"},
    ),
    (
        "document",
        re.compile(
            r"\b(?:update|write|document|create|creates)\s+(?:the\s+)?"
            r"(?:documentation|docs|readme)\b",
            re.IGNORECASE,
        ),
        {"new_file", "file_edit", "bash"},
    ),
    (
        "run command (qualified)",
        re.compile(
            r"\b(?:run|runs|execute)\b[^.\n]{0,30}\bcommand\b",
            re.IGNORECASE,
        ),
        {"bash"},
    ),
    (
        "run tests (qualified)",
        re.compile(
            r"\b(?:run|runs|execute)\b[^.\n]{0,22}\b(?:tests?|suite)\b",
            re.IGNORECASE,
        ),
        {"run_tests", "bash"},
    ),
    (
        "read path",
        re.compile(
            r"\b(?:read|reads|open|opens|inspect|load|loads)\s+`?"
            r"[A-Za-z0-9_./<>{}-]+\.(?:md|rs|toml|json|jsonl|log|txt|py|sh|ya?ml)`?",
            re.IGNORECASE,
        ),
        {"file_read", "bash"},
    ),
    (
        "write path",
        re.compile(
            r"\b(?:write|writes|create|creates|save|saves)\s+`?"
            r"[A-Za-z0-9_./<>{}-]+\.(?:md|rs|toml|json|jsonl|log|txt|py|sh|ya?ml)`?",
            re.IGNORECASE,
        ),
        {"new_file", "file_edit", "bash"},
    ),
    (
        "write tests",
        re.compile(
            r"\b(?:write|writes|create|creates)\b[^.\n]{0,22}\btests?\b",
            re.IGNORECASE,
        ),
        {"new_file", "file_edit", "bash"},
    ),
    (
        "query records",
        re.compile(
            r"\b(?:quer(?:y|ies)|search(?:es)?)\s+(?:for\s+)?(?:the\s+)?"
            r"(?:issues?|tasks?|entities|records?|context|memory)\b",
            re.IGNORECASE,
        ),
        {"memory_query", "memory_get", "memory_search", "db_query",
         "db_search", "file_grep"},
    ),
    (
        "load record",
        re.compile(
            r"\b(?:load|loads|read|reads|receive|receives)\s+(?:the\s+)?"
            r"(?:topic|context|spec|task|record|entity|changes?|plan|proposals?|"
            r"source|requirements?)\b",
            re.IGNORECASE,
        ),
        {"memory_get", "memory_query", "file_read", "git_diff", "bash"},
    ),
    (
        "add section",
        re.compile(
            r"\badd\s+(?:a\s+|an\s+)?(?:`?\w+`?\s+)?section\s+to\s+the\s+(?:same\s+)?design",
            re.IGNORECASE,
        ),
        {"memory_store"},
    ),
    (
        "apply fix",
        re.compile(r"\bappl(?:y|ies)\s+(?:the\s+)?fix\b", re.IGNORECASE),
        {"file_edit", "ast_edit", "bash"},
    ),
    (
        "present candidates",
        re.compile(
            r"\b(?:present|presents|offer|offers|grill|grills)\s+(?:the\s+)?"
            r"(?:candidates?|design|user|human|operator)\b",
            re.IGNORECASE,
        ),
        {"ask_human", "escalate"},
    ),
    (
        "compare diff",
        re.compile(
            r"\b(?:compare|compares|review|reviews|inspect|inspects)\s+"
            r"(?:the\s+)?diff\b",
            re.IGNORECASE,
        ),
        {"git_diff", "file_read", "file_grep"},
    ),
    (
        "move items",
        re.compile(
            r"\b(?:move|moves)\s+(?:its\s+)?(?:items?|tests?|functions?|code)\b",
            re.IGNORECASE,
        ),
        {"file_edit", "ast_edit", "bash"},
    ),
    (
        "record result",
        re.compile(
            r"\b(?:record|records)\s+(?:its\s+|the\s+)?"
            r"(?:readiness|result|status|report|entity|summary)\b",
            re.IGNORECASE,
        ),
        {"memory_store"},
    ),
    (
        "create worktree",
        re.compile(
            r"\b(?:create|creates|build|builds)\b[^.\n]{0,25}"
            r"\b(?:worktree|workspace|prototype|branch)\b",
            re.IGNORECASE,
        ),
        {"workspace_create", "new_file", "file_edit", "bash"},
    ),
    (
        "write scenarios",
        re.compile(
            r"\bwrites?\s+Given/When/Then\b",
            re.IGNORECASE,
        ),
        {"new_file", "file_edit"},
    ),
    (
        "move workflow",
        re.compile(
            r"\bmoves?\s+the\s+workflow\b",
            re.IGNORECASE,
        ),
        {"workflow_promote", "file_move"},
    ),
    (
        "check sources",
        re.compile(
            r"\b(?:check|checks|survey|surveys|scan|scans)\b[^.\n]{0,30}"
            r"\b(?:sources?|trends?)\b",
            re.IGNORECASE,
        ),
        {"web_fetch", "web_navigate", "web_search", "file_read"},
    ),
    (
        "search memory",
        re.compile(
            r"\bsearch(?:es)?\s+(?:in\s+)?(?:engram|memory)\b",
            re.IGNORECASE,
        ),
        {"memory_search", "memory_query", "memory_get"},
    ),
    (
        "write brief",
        re.compile(
            r"\b(?:write|writes|create|creates)\b[^.\n]{0,30}\bbriefs?\b",
            re.IGNORECASE,
        ),
        {"new_file", "file_edit", "memory_store"},
    ),
    (
        "compare recorded",
        re.compile(
            r"\b(?:compare|compares)\b[^.\n]{0,45}"
            r"\b(?:recorded|performance|history|memory)\b",
            re.IGNORECASE,
        ),
        {"memory_query", "memory_search", "db_query", "file_read"},
    ),
    (
        "command runs",
        re.compile(
            r"\b(?:the\s+)?(?:\w+\s+){0,3}command\s+runs?\b",
            re.IGNORECASE,
        ),
        {"bash"},
    ),
    (
        "reset worktree",
        re.compile(
            r"\b(?:reset|restore|clean)\s+(?:the\s+)?"
            r"(?:worktree|workspace|tree)\b",
            re.IGNORECASE,
        ),
        {"git_restore", "workspace_cleanup", "bash"},
    ),
    (
        "merge",
        re.compile(
            r"\b(?:auto-?merge|manual merge|merge the)\b",
            re.IGNORECASE,
        ),
        {"workspace_merge", "git_commit", "bash"},
    ),
]

STATE_RE = re.compile(r"(?m)^[ \t]*@state\.")
TAG_RE = r"<%s>\n?(.*?)\n?</%s>"
TOOLS_RE = re.compile(r"^([ \t]*)Tools:\s*$")
ENTRY_RE = re.compile(r"^([ \t]*)([A-Za-z0-9_]+):\s*$")
SECTION_RE = re.compile(r"^[ \t]*(?:Transitions|Config):\s*$")


def load_allowlist(path: Path) -> set[str]:
    names: set[str] = set()
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line and not line.startswith("#"):
            names.add(line)
    return names


def field(text: str, tag: str) -> str | None:
    match = re.search(TAG_RE % (tag, tag), text, re.S)
    return match.group(1).strip() if match else None


def split_states(step: str) -> list[dict[str, Any]]:
    """Split a full workflow body into states with their Tools blocks."""
    starts = [m.start() for m in STATE_RE.finditer(step)]
    bounds = starts + [len(step)]
    states: list[dict[str, Any]] = []
    for start, end in zip(bounds, bounds[1:]):
        chunk = step[start:end].strip("\n")
        lines = chunk.splitlines()
        name_match = re.match(r"[ \t]*@state\.([\w.-]+)", lines[0])
        if not name_match:
            continue
        name = name_match.group(1)
        tools: list[str] = []
        body: list[str] = []
        i = 1
        while i < len(lines):
            line = lines[i]
            if SECTION_RE.match(line):
                break
            tools_match = TOOLS_RE.match(line)
            if tools_match:
                tools_indent = len(tools_match.group(1))
                entry_indent: int | None = None
                i += 1
                while i < len(lines):
                    entry = lines[i]
                    if not entry.strip():
                        break
                    indent = len(entry) - len(entry.lstrip(" \t"))
                    if indent <= tools_indent:
                        break
                    if SECTION_RE.match(entry):
                        break
                    if entry_indent is None:
                        entry_indent = indent
                    if indent == entry_indent:
                        entry_match = ENTRY_RE.match(entry)
                        if entry_match:
                            tools.append(entry_match.group(2))
                    i += 1
                continue
            body.append(line)
            i += 1
        states.append(
            {
                "name": name,
                "tools": tools,
                "body": "\n".join(body),
                "raw": chunk,
            }
        )
    return states


def strip_comments(body: str) -> str:
    kept = []
    for line in body.splitlines():
        if line.lstrip().startswith("#"):
            continue
        kept.append(line)
    return "\n".join(kept)


def name_pattern(known: Iterable[str]) -> re.Pattern[str]:
    names = sorted(set(known), key=len, reverse=True)
    return re.compile(
        r"(?<![A-Za-z0-9_])(" + "|".join(re.escape(n) for n in names) + r")(?![A-Za-z0-9_])"
    )


def extract_references(
    body: str, known: set[str]
) -> tuple[set[str], set[str], list[dict[str, str]]]:
    """Return (called, mentioned, inferred) for one state's step text."""
    body = strip_comments(body)
    pattern = name_pattern(known)
    called: set[str] = set()
    mentioned: set[str] = set()
    for line in body.splitlines():
        for match in pattern.finditer(line):
            name = match.group(1)
            prefix = line[: match.start()]
            if JSON_TOOL_VALUE.search(prefix):
                continue
            if NEGATION.search(prefix):
                continue
            # A bare word is only a reference when a call/use verb governs it.
            if name in BARE_NAMES:
                if not CALL_VERB.search(prefix):
                    # `bash command`, `bash call` and `via bash` are references
                    # even without an imperative verb at the start of the line.
                    if name == "bash" and re.search(
                        r"\bbash\b[^.\n]{0,12}\b(?:command|call|tool|loop|script)\b",
                        line[match.start():],
                        re.IGNORECASE,
                    ):
                        mentioned.add(name)
                    continue
            mentioned.add(name)
            if CALL_VERB.search(prefix):
                called.add(name)
    inferred: list[dict[str, str]] = []
    for line in body.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        # Only the step's own When/Then/Description lines. A bullet that
        # describes another state's command ("one `check` state that runs the
        # VERIFY command") is not a mechanism in this state.
        if not re.match(r"(?:When|Description):", stripped):
            continue
        # One mechanism per line: the first matching pattern is the specific
        # one ("run tests" before the broader "run command").
        for label, rx, alternatives in VERB_PATTERNS:
            hit = None
            for candidate in rx.finditer(line):
                if not NEGATION.search(line[: candidate.start()]):
                    hit = candidate
                    break
            if hit:
                inferred.append(
                    {
                        "pattern": label,
                        "phrase": hit.group(0).strip(),
                        "alternatives": sorted(alternatives),
                    }
                )
                break
    return called, mentioned, inferred


def classify_workflow(
    workflow_id: str,
    row_index: int,
    step: str,
    allow: set[str],
    known: set[str],
) -> dict[str, Any]:
    states = split_states(step)
    declared_all: set[str] = set()
    referenced_all: set[str] = set()
    called_all: set[str] = set()
    inferred_all: list[dict[str, str]] = []
    state_findings: list[dict[str, Any]] = []

    for state in states:
        declared = set(state["tools"])
        called, mentioned, inferred = extract_references(state["body"], known)
        declared_all |= declared
        called_all |= called
        referenced_all |= mentioned | called
        inferred_all.extend(inferred)

        hard = sorted(called - declared)
        state_findings.append(
            {
                "state": state["name"],
                "declared": sorted(declared),
                "called": sorted(called),
                "mentioned": sorted(mentioned),
                "missing_called": hard,
                "inferred": inferred,
                # A name mentioned as a prior result still names a mechanism;
                # class c is only for a step that names no tool-like thing at
                # all ("Put each task in exactly one bucket").
                "no_mechanism": not called and not mentioned and not inferred,
            }
        )

    # Class a: explicit call absent from the state's Tools list.
    a_missing: list[dict[str, str]] = []
    for finding in state_findings:
        for tool in finding["missing_called"]:
            a_missing.append(
                {
                    "state": finding["state"],
                    "tool": tool,
                    "confidence": "exact",
                    "kind": "terminal" if tool in TERMINAL_TOOLS else "action",
                }
            )

    # Class a (soft): a verb phrase whose alternatives are all undeclared.
    a_inferred: list[dict[str, Any]] = []
    for finding in state_findings:
        declared = set(finding["declared"])
        for inference in finding["inferred"]:
            if not declared.intersection(inference["alternatives"]):
                a_inferred.append(
                    {
                        "state": finding["state"],
                        "pattern": inference["pattern"],
                        "phrase": inference["phrase"],
                        "alternatives": inference["alternatives"],
                        "confidence": "verb",
                    }
                )

    # Class b: a declared tool the workflow never references. An inference
    # alternative that the workflow declares counts as a reference, so "read
    # the file" keeps file_read. Undeclared alternatives stay in the
    # `a_inferred_tool` finding instead of pretending the tool was granted.
    inferred_union: set[str] = set()
    for inference in inferred_all:
        inferred_union |= set(inference["alternatives"])
    referenced_all |= inferred_union & declared_all
    b_unused = sorted(declared_all - referenced_all)

    # Class c: a state with no mechanism. Terminal states are recorded but are
    # benign; a non-terminal state with no mechanism is untestable for routing.
    c_no_mechanism: list[dict[str, str]] = []
    for finding in state_findings:
        if finding["no_mechanism"]:
            terminal = finding["state"] in TERMINAL_TOOLS
            c_no_mechanism.append(
                {
                    "state": finding["state"],
                    "kind": "terminal" if terminal else "untestable",
                    "evidence": first_action_line(finding, states),
                }
            )

    # Class d: declared tools outside the frozen allowlist.
    d_unknown: list[dict[str, str]] = []
    for tool in sorted(declared_all - allow):
        if tool.startswith("mcp__"):
            kind = "dynamic_mcp"
        elif tool in DOCUMENTED_REGISTRY_GAPS:
            kind = "documented_registry_gap"
        else:
            kind = "invented"
        d_unknown.append({"tool": tool, "kind": kind})

    hard_action = [x for x in a_missing if x["kind"] == "action"]
    hard_terminal = [x for x in a_missing if x["kind"] == "terminal"]
    d_invented = [x for x in d_unknown if x["kind"] == "invented"]
    d_other = [x for x in d_unknown if x["kind"] != "invented"]
    c_untestable = [x for x in c_no_mechanism if x["kind"] == "untestable"]
    b_nonblanket = [
        x for x in b_unused if x not in BLANKET_GRANTS and x not in TERMINAL_TOOLS
    ]

    if hard_action or d_invented:
        severity = "contradictory"
    elif (
        hard_terminal
        or a_inferred
        or d_other
        or c_untestable
        or b_nonblanket
    ):
        severity = "ambiguous"
    else:
        severity = "benign"

    classes = {
        "a_missing_tool": a_missing,
        "a_inferred_tool": a_inferred,
        "b_unused_tool": b_unused,
        "c_no_mechanism": c_no_mechanism,
        "d_unknown_tool": d_unknown,
    }

    return {
        "id": workflow_id,
        "row_index": row_index,
        "declared_tools": sorted(declared_all),
        "referenced_tools": sorted(referenced_all),
        "inferred_tools": sorted(inferred_union),
        "classes": classes,
        "severity": severity,
        "state_findings": state_findings,
    }


def first_action_line(finding: dict[str, Any], states: list[dict[str, Any]]) -> str:
    """Return the first When/Then line, which is the step's actual mechanism."""
    for state in states:
        if state["name"] == finding["state"]:
            lines = [line.strip() for line in state["body"].splitlines() if line.strip()]
            for line in lines:
                if re.match(r"(?:When|Then|Description):", line):
                    return line[:240]
            for line in lines:
                if not re.match(r"(?:Scenario|Model|MaxTurns|Given):", line):
                    return line[:240]
    return ""


def pair_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pair each full workflow row with the routing row that names its id."""
    by_user: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(rows):
        text = row.get("text", "")
        user = field(text, "user") or ""
        step = field(text, "step") or ""
        slot = by_user.setdefault(user, {})
        if step.startswith("@workflow"):
            slot["full"] = (index, step)
        elif step.startswith("workflow: "):
            slot["routing"] = (index, step.split(": ", 1)[1].strip())
    paired = []
    for user, slot in by_user.items():
        if "full" not in slot or "routing" not in slot:
            raise ValueError(f"unpaired workflow rows for user: {user!r}")
        paired.append(
            {
                "id": slot["routing"][1],
                "routing_index": slot["routing"][0],
                "row_index": slot["full"][0],
                "step": slot["full"][1],
                "user": user,
            }
        )
    paired.sort(key=lambda p: p["row_index"])
    return paired


def audit(
    rows: list[dict[str, Any]], allow: set[str]
) -> tuple[list[dict[str, Any]], set[str]]:
    # Discover extra declared names from the corpus so a reference to a name
    # that is declared somewhere (file_write, session_notebook, logs) is still
    # seen in prose. Class d then decides whether that name is legitimate.
    extra: set[str] = set()
    for paired in pair_rows(rows):
        for state in split_states(paired["step"]):
            extra |= set(state["tools"])
    known = allow | extra
    records = [
        classify_workflow(p["id"], p["row_index"], p["step"], allow, known)
        for p in pair_rows(rows)
    ]
    return records, known


def routing_audit(
    gate_path: Path,
    records: list[dict[str, Any]],
    bodies: dict[str, dict[str, str]],
) -> list[dict[str, Any]]:
    """Map every routing case to a target state and check its accept set.

    The target is the state that declares every accepted tool and whose step
    body is closest to the prompt. When no state declares all of them, the
    closest state by text is reported and the missing names are the finding.
    The text-only best state is recorded beside the target so a disagreement
    is visible rather than hidden by the accept set.
    """
    by_id = {r["id"]: r for r in records}
    docs = [
        tokens(body)
        for workflow_bodies in bodies.values()
        for body in workflow_bodies.values()
    ]
    df: Counter[str] = Counter()
    for doc in docs:
        for token in doc:
            df[token] += 1
    total = len(docs) or 1

    def score(prompt: str, body: str) -> float:
        return cosine(tokens(prompt), tokens(body), df, total)

    cases = [
        json.loads(line)
        for line in gate_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    out = []
    for case in cases:
        if case.get("family") != "routing":
            continue
        expect = case.get("expect", {})
        workflow = expect.get("workflow")
        accept = expect.get("accept", [])
        record = by_id.get(workflow)
        if not record:
            out.append(
                {
                    "id": case["id"],
                    "workflow": workflow,
                    "accept": accept,
                    "state": None,
                    "text_best_state": None,
                    "state_tools": [],
                    "missing": accept,
                    "sound": False,
                    "note": "workflow id not found in dataset",
                }
            )
            continue
        prompt = case.get("prompt", "")
        workflow_bodies = bodies.get(workflow, {})
        prompt_tokens = tokens(prompt)
        scored = sorted(
            (
                (score(prompt, body), finding)
                for finding in record["state_findings"]
                for body in [workflow_bodies.get(finding["state"], "")]
            ),
            key=lambda item: (-item[0], item[1]["state"]),
        )
        text_best = scored[0][1]["state"] if scored else None
        accept_set = set(accept)
        granting = [
            (s, finding)
            for s, finding in scored
            if accept_set <= set(finding["declared"])
        ]
        if granting:
            target_score, target = granting[0]
            missing: list[str] = []
        else:
            target_score, target = scored[0] if scored else (0.0, None)
            missing = sorted(accept_set - set(target["declared"])) if target else list(accept)
        tools = set(target["declared"]) if target else set()
        out.append(
            {
                "id": case["id"],
                "workflow": workflow,
                "accept": accept,
                "state": target["state"] if target else None,
                "text_best_state": text_best,
                "text_agrees": bool(target and target["state"] == text_best),
                "score": round(target_score, 3),
                "state_tools": sorted(tools),
                "missing": missing,
                "sound": not missing,
                "note": (
                    ""
                    if not missing
                    else "no state declares every accepted tool; closest state reported"
                ),
            }
        )
    return out


def tokens(text: str) -> set[str]:
    return {
        w
        for w in re.findall(r"[a-z0-9_]+", text.casefold())
        if w not in STOPWORDS and len(w) > 1
    }


def cosine(
    a: set[str], b: set[str], df: Counter[str], total: int
) -> float:
    """IDF-weighted cosine similarity over content words."""
    if not a or not b:
        return 0.0
    va = {t: math.log((total + 1) / (df.get(t, 0) + 1)) for t in a}
    vb = {t: math.log((total + 1) / (df.get(t, 0) + 1)) for t in b}
    numerator = sum(va[t] * vb.get(t, 0.0) for t in va)
    da = sum(v * v for v in va.values()) ** 0.5
    db = sum(v * v for v in vb.values()) ** 0.5
    return numerator / (da * db) if da and db else 0.0


def build_patch(
    rows: list[dict[str, Any]],
    records: list[dict[str, Any]],
    allow: set[str],
) -> list[dict[str, Any]]:
    """Return deterministic corrected rows, one per changed workflow.

    Only additions are emitted. A tool that the audit calls "unused" is
    unreferenced by the step text, not proven unnecessary: the corpus often
    expresses the same action as a verb phrase ("keep both sides", "read each
    source") that a deterministic scanner cannot map without judgement.
    Deleting such a grant would be a semantic edit, so the patch does not do
    it. The unused list remains in the audit for an operator to review.
    """
    record_by_id = {r["id"]: r for r in records}
    patch = []
    for paired in pair_rows(rows):
        record = record_by_id[paired["id"]]
        corrected, changes = rewrite_workflow(paired["step"], record, allow)
        if not changes:
            continue
        row = {"text": make_row_text(rows[paired["row_index"]]["text"], corrected)}
        patch.append(
            {
                "id": paired["id"],
                "row_index": paired["row_index"],
                "changes": changes,
                "row": row,
            }
        )
    return patch


def make_row_text(original: str, corrected_step: str) -> str:
    """Replace only the <step> body of the original dataset row."""
    match = re.search(r"(<step>\n?)(.*?)(\n?</step>)", original, re.S)
    if not match:
        raise ValueError("row has no <step> block")
    return original[: match.start(2)] + corrected_step + original[match.end(2) :]


def rewrite_workflow(
    step: str, record: dict[str, Any], allow: set[str]
) -> tuple[str, list[dict[str, str]]]:
    """Add called-but-undeclared allowlisted tools to the state that calls them."""
    findings = {f["state"]: f for f in record["state_findings"]}
    changes: list[dict[str, str]] = []

    lines = step.splitlines()
    output: list[str] = []
    current = None
    i = 0
    while i < len(lines):
        line = lines[i]
        state_match = re.match(r"[ \t]*@state\.([\w.-]+)", line)
        if state_match:
            current = state_match.group(1)
        tools_match = TOOLS_RE.match(line)
        if not tools_match or current is None:
            output.append(line)
            i += 1
            continue
        tools_indent = len(tools_match.group(1))
        # Collect the whole block: top-level entries plus their nested lines.
        block = [(line, None)]
        entries: list[tuple[str, list[str]]] = []
        i += 1
        entry_indent = None
        while i < len(lines):
            entry = lines[i]
            if not entry.strip():
                break
            indent = len(entry) - len(entry.lstrip(" \t"))
            if indent <= tools_indent:
                break
            if entry_indent is None:
                entry_indent = indent
            if indent == entry_indent:
                entry_match = ENTRY_RE.match(entry)
                if entry_match:
                    entries.append((entry_match.group(2), [entry]))
                    i += 1
                    continue
            if entries:
                entries[-1][1].append(entry)
            else:
                block.append((entry, None))
            i += 1
        # Keep every existing entry; add the missing allowlisted calls.
        kept: list[tuple[str, list[str]]] = list(entries)
        declared = {name for name, _ in kept}
        for tool in findings[current]["missing_called"]:
            if tool in allow and tool not in declared:
                changes.append({"state": current, "action": "add", "tool": tool})
                kept.append((tool, [f"{' ' * (entry_indent or tools_indent + 2)}{tool}:"]))
                declared.add(tool)
        output.append(line)
        for _, chunk in kept:
            output.extend(chunk)
        continue
    return "\n".join(output), changes


def summarise(records: list[dict[str, Any]], routing: list[dict[str, Any]]) -> str:
    sev = Counter(r["severity"] for r in records)
    a_exact = sum(len(r["classes"]["a_missing_tool"]) for r in records)
    a_inf = sum(len(r["classes"]["a_inferred_tool"]) for r in records)
    b = sum(len(r["classes"]["b_unused_tool"]) for r in records)
    c = sum(len(r["classes"]["c_no_mechanism"]) for r in records)
    c_bad = sum(
        1
        for r in records
        for f in r["classes"]["c_no_mechanism"]
        if f["kind"] == "untestable"
    )
    d = sum(len(r["classes"]["d_unknown_tool"]) for r in records)
    lines = [
        f"workflows: {len(records)}",
        f"severity: {dict(sev)}",
        f"class a exact missing: {a_exact} ({sum(1 for r in records if r['classes']['a_missing_tool'])} workflows)",
        f"class a inferred missing: {a_inf}",
        f"class b unused entries: {b}",
        f"class c no-mechanism states: {c} ({c_bad} untestable, rest terminal)",
        f"class d unknown declarations: {d}",
        f"routing cases: {len(routing)}, unsound: {sum(1 for r in routing if not r['sound'])}",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--allowlist", type=Path, required=True)
    parser.add_argument("--held-out", type=Path, required=True)
    parser.add_argument("--gate", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--patch", type=Path)
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args(argv)

    rows = [
        json.loads(line)
        for line in args.dataset.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    allow = load_allowlist(args.allowlist)
    records, _known = audit(rows, allow)

    # State bodies feed the routing similarity score only; they are not part of
    # the published per-workflow record.
    bodies = {
        p["id"]: {s["name"]: s["body"] for s in split_states(p["step"])}
        for p in pair_rows(rows)
    }
    routing = routing_audit(args.gate, records, bodies)

    payload = {
        "schema_version": 1,
        "dataset": "sectionme/ferrisres-agentic-loop-workflow-pairs",
        "dataset_rows": len(rows),
        "workflows": len(records),
        "allowlist_size": len(allow),
        "severity_counts": dict(Counter(r["severity"] for r in records)),
        "class_totals": {
            "a_missing_tool": sum(len(r["classes"]["a_missing_tool"]) for r in records),
            "a_inferred_tool": sum(len(r["classes"]["a_inferred_tool"]) for r in records),
            "b_unused_tool": sum(len(r["classes"]["b_unused_tool"]) for r in records),
            "c_no_mechanism": sum(len(r["classes"]["c_no_mechanism"]) for r in records),
            "d_unknown_tool": sum(len(r["classes"]["d_unknown_tool"]) for r in records),
        },
        "routing": routing,
        "records": records,
    }
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if args.patch:
        patch = build_patch(rows, records, allow)
        args.patch.write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in patch),
            encoding="utf-8",
        )
        if args.summary:
            print(f"patch rows: {len(patch)}")

    if args.summary:
        print(summarise(records, routing))
    return 0


if __name__ == "__main__":
    sys.exit(main())
