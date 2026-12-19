#!/usr/bin/env python3
"""Finish the verified procedure dataset (v2) once the teacher batches end.

Waits for `teach.py`, then for each trace file:
  verify.py (parser if built) -> render_distill_traces.py
and combines the result with the 64 workflow pairs, then versions
`sectionme/ferrisres-agentic-procedure`.

This is idempotent: rerun it if a batch grows. It never prints a secret; the
Kaggle CLI reads ~/.kaggle/kaggle.json itself.
"""

import glob
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

DISTILL = Path("/tmp/opencode/al-dataset/scripts/distill")
OUT = Path("/tmp/opencode/distill")
PARSER = Path("/tmp/opencode/target-al/release/agentic-loop")
WORKFLOWS = Path("/tmp/opencode/corpus-prep/workflow_pairs.jsonl")
DATASET_DIR = Path("/tmp/opencode/ds-procedure-v2")
DATASET_ID = "sectionme/ferrisres-agentic-procedure"
FERRISRES = Path("/tmp/opencode/frs-45h")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def wait_for_teacher(timeout_s=7200):
    start = time.time()
    while time.time() - start < timeout_s:
        if subprocess.run(["pgrep", "-f", "teach.py"], capture_output=True).returncode != 0:
            log("teacher processes done")
            return True
        time.sleep(30)
    log("teacher wait timed out")
    return False


def tool_list(corpus: Path) -> str:
    names = set()
    if not corpus.exists():
        return ""
    for line in corpus.open():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("tool"):
            names.add(row["tool"])
        for name in row.get("allowed_tools") or []:
            names.add(name)
    return ",".join(sorted(names))


def verify(traces: Path, corpus: Path, tag: str, parser):
    if not traces.exists():
        log(f"{tag}: no traces, skip")
        return None
    verified = OUT / f"{tag}_verified.jsonl"
    rejected = OUT / f"{tag}_rejected.jsonl"
    cmd = [sys.executable, "verify.py", "--traces", str(traces),
           "--corpus", str(corpus), "--verified", str(verified),
           "--rejected", str(rejected)]
    tools = tool_list(corpus)
    if tools:
        cmd += ["--tool-list", tools]
    if parser is not None:
        cmd += ["--agentic-loop", str(parser)]
    else:
        cmd += ["--agentic-loop", "/nonexistent/agentic-loop"]
    r = subprocess.run(cmd, cwd=str(DISTILL), capture_output=True, text=True)
    log(f"{tag}: verify rc={r.returncode} {r.stdout.strip()[-300:]}")
    if not verified.exists():
        return None
    rendered = OUT / f"{tag}_text.jsonl"
    r = subprocess.run([sys.executable,
                        str(FERRISRES / "scripts/agentic_corpus/render_distill_traces.py"),
                        "--verified", str(verified), "--out", str(rendered)],
                       capture_output=True, text=True)
    log(f"{tag}: render rc={r.returncode} {r.stdout.strip()[-200:]}")
    return rendered if rendered.exists() else None


def main() -> int:
    wait_for_teacher()
    # Give the parser a bounded chance; without it workflow traces are rejected.
    parser = PARSER if PARSER.exists() else None
    if parser is None:
        log("parser not built; workflow traces will be rejected")
    else:
        log(f"parser: {parser}")

    rendered = []
    for tag, traces, corpus in (
        ("pilot", OUT / "traces2.jsonl", OUT / "corpus2.jsonl"),
        ("short", OUT / "traces3_short.jsonl", OUT / "corpus3_short.jsonl"),
        ("workflow", OUT / "traces3_workflow.jsonl", OUT / "corpus3_workflow.jsonl"),
    ):
        got = verify(traces, corpus, tag, parser)
        if got:
            rendered.append(got)

    combined = OUT / "agentic_procedure_v2.jsonl"
    rows = 0
    with combined.open("w") as out:
        if WORKFLOWS.exists():
            for line in WORKFLOWS.open():
                line = line.strip()
                if line:
                    out.write(line + "\n")
                    rows += 1
        for path in rendered:
            for line in path.open():
                line = line.strip()
                if line:
                    out.write(line + "\n")
                    rows += 1
    log(f"combined {rows} rows -> {combined}")

    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(combined, DATASET_DIR / "agentic_procedure.jsonl")
    (DATASET_DIR / "dataset-metadata.json").write_text(json.dumps({
        "title": "FerrisRes agentic procedure",
        "id": DATASET_ID,
        "licenses": [{"name": "other"}],
        "isPrivate": True,
        "description": "Agentic-template procedure text: 128 rows from the 64 shipped "
                       "agentic-loop workflows (choice + full) plus harness-verified "
                       "teacher traces from Gemma-4-E4B-it-MTP-GGUF short prompts. "
                       "Rendered in ChatTemplate::Agentic span order. "
                       "Workflow-generation traces are not included.",
    }, indent=2) + "\n")

    kaggle = shutil.which("kaggle")
    if not kaggle:
        log("kaggle CLI not on PATH; dataset not versioned")
        return 0
    r = subprocess.run([kaggle, "datasets", "version", "-p", str(DATASET_DIR),
                        "-m", f"procedure v2: {rows} rows", "--dir-mode", "zip"],
                       capture_output=True, text=True)
    log(f"datasets version rc={r.returncode} {(r.stdout + r.stderr).strip()[-400:]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
