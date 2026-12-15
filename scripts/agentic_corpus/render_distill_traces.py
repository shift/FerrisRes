#!/usr/bin/env python3
"""Render verified distillation traces as FerrisRes agentic-template text.

`teach.py` + `verify.py` write traces as `{prompt, output, tool_calls}`. The
trainer's packed path accepts only `{"text": ...}`, so this renders the
`ChatTemplate::Agentic` span order:

    <user> ... </user> <step> ... </step> <done>

Tool calls are rendered as one `<tool>{json}</tool>` block, the same shape the
inference tool path uses. Workflow traces are skipped here: the 64 shipped
workflows are already rendered by `render_workflow_pairs.py`.

Usage:
    python3 render_distill_traces.py --verified verified.jsonl --out text.jsonl
"""

import argparse
import json
from pathlib import Path


def render_tool(call: dict) -> str:
    fn = call.get("function") or {}
    name = fn.get("name") or call.get("name") or ""
    args = fn.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            pass
    return json.dumps({"name": name, "arguments": args},
                      ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def render(trace: dict) -> str | None:
    kind = trace.get("kind")
    if kind == "workflow":
        return None
    prompt = (trace.get("prompt") or "").strip()
    output = (trace.get("output") or "").strip()
    calls = trace.get("tool_calls") or []
    if not prompt:
        return None
    if not output and not calls:
        return None
    step = ""
    if calls:
        step += "\n".join(f"<tool>{render_tool(c)}</tool>" for c in calls)
        if output:
            step += "\n"
    step += output
    return (
        "<user>\n" + prompt + "\n</user>\n"
        "<step>\n" + step + "\n</step>\n"
        "<done>\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verified", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    rows, skipped = [], 0
    seen = set()
    with args.verified.open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            trace = json.loads(line)
            text = render(trace)
            if text is None:
                skipped += 1
                continue
            if text in seen:
                skipped += 1
                continue
            seen.add(text)
            rows.append(text)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as out:
        for text in rows:
            out.write(json.dumps({"text": text}, ensure_ascii=False,
                                 sort_keys=True, separators=(",", ":")) + "\n")
    chars = sum(len(t) for t in rows)
    print(f"traces: {len(rows)}  skipped: {skipped}  chars: {chars} "
          f"(~{chars // 4} tokens, rough)")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
