#!/usr/bin/env python3
"""Sample a balanced, licence-recorded slice of the Common Pile corpus.

Input: a tree of Common Pile subsets, each a directory of line-delimited
`.json.gz` documents with a `text` field and a per-document licence in
`metadata.license` / `metadata.detected_licenses`.

Output: one `{"text": ...}` JSONL per source (the only shape
`ferrisres corpus build` reads) plus a report with document counts, bytes, the
licence tally, and exact-duplicate drops. The packed shards are what gets
uploaded; the text is not.

Usage:
  python3 sample_common_pile.py --root <corpus/raw/common-pile> \
      --out /tmp/corpus-sample --total-mb 600
"""

import argparse
import gzip
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

# (source directory, output name, share of the text budget, licence summary)
TARGETS = [
    ("stackv2_edu_filtered", "stackv2_edu", 0.31,
     "Blue-Oak-certified permissive licences (see dataset card)"),
    ("arxiv_papers_filtered", "arxiv", 0.10,
     "CC-BY / CC-BY-SA / CC0 / Public Domain (per document)"),
    ("peS2o_filtered", "pes2o", 0.10,
     "ODC-By / CC-BY (see dataset card)"),
    ("caselaw_access_project_filtered", "caselaw", 0.10, "Public Domain"),
    ("regulations_filtered", "regulations", 0.05, "Public Domain (US Government)"),
    ("project_gutenberg_filtered", "gutenberg", 0.07, "Public Domain"),
    ("pre_1929_books_filtered", "pre_1929_books", 0.05, "Public Domain"),
    ("libretexts_filtered", "libretexts", 0.04,
     "CC-BY / CC-BY-SA / GFDL / Public Domain"),
    ("oercommons_filtered", "oercommons", 0.04, "CC-BY / CC-BY-SA (see dataset card)"),
    ("pressbooks_filtered", "pressbooks", 0.04,
     "CC-BY / CC-BY-SA / Public Domain"),
    ("ubuntu_irc", "ubuntu_irc", 0.06, "Public Domain"),
]

MIN_CHARS = 200


def licence_of(record: dict) -> str:
    meta = record.get("metadata") or {}
    value = meta.get("license")
    if not value:
        detected = meta.get("detected_licenses")
        if isinstance(detected, list):
            value = ",".join(str(v) for v in detected[:3])
    return str(value or "unknown")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--total-mb", type=float, default=600.0)
    parser.add_argument("--min-chars", type=int, default=MIN_CHARS)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    seen = set()
    report = {"total_text_bytes": 0, "sources": []}

    for directory, name, share, licence in TARGETS:
        src = args.root / directory
        files = sorted(src.rglob("*.gz"))
        if not files:
            print(f"!! {directory}: no .gz files", file=sys.stderr)
            continue
        budget = int(args.total_mb * 1024 * 1024 * share)
        out_path = args.out / f"{name}.jsonl"
        written = docs = dupes = skipped = 0
        licences: Counter = Counter()
        started = time.time()
        with out_path.open("w") as out:
            stop = False
            for path in files:
                if stop:
                    break
                try:
                    fh = gzip.open(path, "rt", errors="replace")
                except OSError as exc:
                    print(f"!! {path}: {exc}", file=sys.stderr)
                    continue
                with fh:
                    for line in fh:
                        if written >= budget:
                            stop = True
                            break
                        if not line.strip():
                            continue
                        try:
                            record = json.loads(line)
                        except json.JSONDecodeError:
                            skipped += 1
                            continue
                        text = record.get("text") or ""
                        if not isinstance(text, str) or len(text) < args.min_chars:
                            skipped += 1
                            continue
                        digest = hashlib.sha256(text.encode("utf-8")).digest()
                        if digest in seen:
                            dupes += 1
                            continue
                        seen.add(digest)
                        licences[licence_of(record)] += 1
                        out.write(json.dumps({"text": text}, ensure_ascii=False,
                                             separators=(",", ":")) + "\n")
                        written += len(text.encode("utf-8"))
                        docs += 1
        entry = {
            "name": name,
            "directory": directory,
            "licence": licence,
            "share": share,
            "budget_bytes": budget,
            "text_bytes": written,
            "documents": docs,
            "duplicates_dropped": dupes,
            "skipped": skipped,
            "licence_tally": dict(licences.most_common(12)),
            "seconds": round(time.time() - started, 1),
            "file": str(out_path),
        }
        report["sources"].append(entry)
        report["total_text_bytes"] += written
        print(f"{name:<14} {docs:>7} docs {written/1e6:>8.1f} MB "
              f"dupes={dupes} skipped={skipped} {entry['seconds']}s")

    (args.out / "sample-report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True))
    print(f"total text: {report['total_text_bytes']/1e6:.1f} MB "
          f"(~{report['total_text_bytes']/4/1e6:.0f}M tokens rough)")
    print(f"wrote {args.out}/sample-report.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
