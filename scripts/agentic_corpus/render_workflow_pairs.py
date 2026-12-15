#!/usr/bin/env python3
"""Turn the shipped `*.workflow` corpus into agentic-loop training text.

The oracle is the shipped corpus itself: these files already parse and pass the
shipped validation rules in CI, and `agentic-loop dataset workflows` uses the
same files. This script only derives the task the same way and renders the
`ChatTemplate::Agentic` span order:

    <plan> ... </plan> <user> ... </user> <step> ... </step> <done>

Two targets are emitted for each workflow:

* `choice` — the 111M orchestrator's job: read the task, emit the workflow name.
* `full`   — the grammar: the whole `.workflow` body as the step.

Usage:
    python3 render_workflow_pairs.py --workflows <dir> --out <jsonl> --mode both

Writes one `{"text": ...}` row per record, which is the only shape
`ferrisres corpus build` accepts.
"""

import argparse
import json
import re
from pathlib import Path

TASK_DESCRIPTION_LIMIT = 240
PLAN_CHOICE = "Route this task to the shipped workflow. Emit the workflow name."
PLAN_FULL = "Write the .workflow for this task. Use the harness grammar."


def first_sentence(text: str) -> str:
    text = text.strip()
    end = len(text)
    for index, char in enumerate(text):
        if char in ".?!":
            after = index + len(char)
            if after == len(text) or text[after].isspace():
                end = after
                break
    return text[:end].strip()


def clip(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    head = text[:max_chars]
    boundary = head.rfind(" ")
    return (head[:boundary] if boundary > 0 else head).rstrip()


def derive_task(feature: str, description: str) -> str:
    feature = feature.strip()
    first_line = next(
        (line.strip() for line in description.splitlines() if line.strip()), ""
    )
    sentence = clip(first_sentence(first_line), TASK_DESCRIPTION_LIMIT)
    subject = "this workflow" if not feature else f"a workflow: {feature}"
    if not sentence:
        return f"Write {subject}."
    task = f"Write {subject} — {sentence}"
    if not task.endswith((".", "?", "!")):
        task += "."
    return task


def parse_header(text: str) -> tuple[str, str]:
    """Return (feature, description) from the file header."""
    lines = text.splitlines()
    feature = ""
    description: list[str] = []
    in_description = False
    description_indent = 0
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("Feature:"):
            feature = stripped[len("Feature:"):].strip()
            continue
        if stripped.startswith("Description:"):
            in_description = True
            description_indent = len(line) - len(line.lstrip())
            description.append(stripped[len("Description:"):].strip())
            continue
        if in_description:
            indent = len(line) - len(line.lstrip())
            if not stripped:
                continue
            # A new header key or a blank-separated body ends the description.
            if indent <= description_indent and re.match(r"^[A-Za-z_]+:", stripped):
                in_description = False
                continue
            if indent < description_indent:
                in_description = False
                continue
            description.append(stripped)
    return feature, "\n".join(description)


def render(plan: str, user: str, step: str) -> str:
    return (
        "<plan>\n" + plan + "\n</plan>\n"
        "<user>\n" + user + "\n</user>\n"
        "<step>\n" + step + "\n</step>\n"
        "<done>\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workflows", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--mode", choices=["choice", "full", "both"], default="both")
    args = parser.parse_args()

    files = sorted(args.workflows.glob("*.workflow"))
    if not files:
        raise SystemExit(f"no *.workflow under {args.workflows}")

    rows, rejected = [], []
    for path in files:
        try:
            text = path.read_text()
        except OSError as exc:
            rejected.append({"source": path.name, "reason": str(exc)})
            continue
        feature, description = parse_header(text)
        if not feature:
            rejected.append({"source": path.name, "reason": "no Feature: header"})
            continue
        name = path.stem
        task = derive_task(feature, description)
        if args.mode in ("choice", "both"):
            rows.append(render(PLAN_CHOICE, task, f"workflow: {name}"))
        if args.mode in ("full", "both"):
            rows.append(render(PLAN_FULL, task, text.strip()))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as handle:
        for row in rows:
            handle.write(json.dumps({"text": row}, ensure_ascii=False,
                                    sort_keys=True, separators=(",", ":")) + "\n")

    chars = sum(len(row) for row in rows)
    print(f"workflows: {len(files)}  records: {len(rows)}  chars: {chars} "
          f"(~{chars // 4} tokens, rough)")
    if rejected:
        print(f"rejected: {len(rejected)}")
        for item in rejected:
            print(f"  {item['source']}: {item['reason']}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
