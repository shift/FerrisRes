#!/usr/bin/env python3
"""Semantic held-out workflow detector for the procedure dataset.

The name-based detector in ``build_procedure_v8`` catches a held-out workflow
only when a row repeats its id, its ``Feature:`` name or its full
``Description:``.  It missed ``workflow-002`` ("web-research-report"), whose
prompt paraphrases the held-out ``web_research`` description without using its
name.

This module adds a semantic check.  For every held-out workflow it builds a
query from the workflow's ``Feature`` name, its id and its ``Description``
(all from ``held_out_workflows.json``), normalises the query and the row, and
flags a row on either of two signals:

* **Token-set Jaccard >= 0.55.**  Both sides are lowercased, punctuation is
  replaced by spaces, and stopwords are dropped; the score is
  ``|A & B| / |A | B|``.  Because a whole row is long (the system persona
  alone is ~130 tokens), the score is also computed for every line and every
  sentence of the row, and the row takes the best (highest) score.  A
  paraphrased description inside one step is not diluted by the envelope.
* **A shared distinctive phrase of at least 6 words.**  Contiguous tokens are
  compared on the lowercased, punctuation-stripped stream (stopwords kept), so
  a phrase such as ``a question on the web and`` is visible even though it
  crosses stopwords.  The phrase must contain at least two non-stopword tokens
  so a run of function words cannot trigger it.

The threshold exists because the near-duplicate is a paraphrase, not a copy:
Jaccard 0.55 catches a reworded description while a row that merely shares a
generic word (``testing`` as a verb, ``research`` as a topic) scores far below
it.  The phrase check is the second net for a reordered paraphrase that keeps
a long verbatim span.

Run the scan:

    python3 scripts/agentic_corpus/heldout_similarity.py \
        --held-out-info scripts/agentic_corpus/held_out_workflows.json \
        .work/v13/agentic_procedure-v12.jsonl

Run the tests:
    python3 -m unittest scripts.agentic_corpus.test_no_heldout_reference.py -v
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import build_procedure_v8 as v8  # noqa: E402

JACCARD_THRESHOLD = 0.55
MIN_PHRASE_WORDS = 6
MIN_PHRASE_CONTENT_WORDS = 2

# A small, fixed English stopword list.  It is deliberately data, not a
# library, so the score cannot change with a dependency upgrade.
STOPWORDS = frozenset("""
a about above after again against all am an and any are as at be because been
before being below between both but by can cannot could did do does doing down
during each few for from further had has have having he her here hers herself
him himself his how i if in into is it its itself just me more most my myself
no nor not now of off on once only or other our ours ourselves out over own
same she should so some such than that the their theirs them themselves then
there these they this those through to too under until up very was we were
what when where which while who whom why will with would you your yours
yourself yourselves
""".split())

TOKEN_RE = re.compile(r"[a-z0-9]+")
SENTENCE_SPLIT_RE = re.compile(r"[.!?]+")


def normalise_tokens(text: str) -> list[str]:
    """Lowercase, replace punctuation with spaces, split into tokens."""
    return TOKEN_RE.findall(text.lower())


def content_tokens(tokens: list[str]) -> list[str]:
    return [token for token in tokens if token not in STOPWORDS]


def token_set_jaccard(left: list[str], right: list[str]) -> float:
    """Jaccard over the two token *sets*; 0.0 when either side is empty."""
    left_set = set(left)
    right_set = set(right)
    if not left_set or not right_set:
        return 0.0
    return len(left_set & right_set) / len(left_set | right_set)


def longest_common_phrase(left: list[str], right: list[str]) -> list[str]:
    """Longest contiguous token sequence present in both streams."""
    if not left or not right or min(len(left), len(right)) < MIN_PHRASE_WORDS:
        return []
    # A phrase shorter than MIN_PHRASE_WORDS is not distinctive, so refuse
    # early unless at least one MIN_PHRASE_WORDS-gram is shared.  This keeps
    # the full dynamic programme off the overwhelming majority of pairs.
    window = MIN_PHRASE_WORDS
    right_grams = {tuple(right[start:start + window])
                   for start in range(len(right) - window + 1)}
    if not any(tuple(left[start:start + window]) in right_grams
               for start in range(len(left) - window + 1)):
        return []
    previous = [0] * (len(right) + 1)
    best_length = 0
    best_end = 0
    for i, left_token in enumerate(left, start=1):
        current = [0] * (len(right) + 1)
        for j, right_token in enumerate(right, start=1):
            if left_token == right_token:
                current[j] = previous[j - 1] + 1
                if current[j] > best_length:
                    best_length = current[j]
                    best_end = i
        previous = current
    return left[best_end - best_length:best_end]


def query_text(workflow: dict) -> str:
    """Feature name, id and Description, as one normalisable string."""
    workflow_id = workflow["id"].replace("_", " ")
    return f"{workflow['feature']} {workflow_id} {workflow['description']}"


def row_segments(text: str) -> list[str]:
    """Every line, every sentence, and the whole row, as candidate passages."""
    segments = [text]
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        segments.append(stripped)
        segments.extend(part.strip()
                        for part in SENTENCE_SPLIT_RE.split(stripped)
                        if part.strip())
    return segments


@dataclass(frozen=True)
class Flag:
    row_index: int
    workflow_id: str
    jaccard: float
    phrase: tuple[str, ...]
    passage: str

    @property
    def reason(self) -> str:
        reasons = []
        if self.jaccard >= JACCARD_THRESHOLD:
            reasons.append(f"jaccard {self.jaccard:.3f}")
        if self.phrase:
            reasons.append(f"phrase {' '.join(self.phrase)!r}")
        return ", ".join(reasons)


def score_row(text: str, workflow: dict) -> tuple[float, tuple[str, ...], str]:
    """Return the best (jaccard, phrase, passage) for one row and workflow."""
    query_raw = normalise_tokens(query_text(workflow))
    query_content = content_tokens(query_raw)
    best_jaccard = 0.0
    best_passage = ""
    best_phrase: tuple[str, ...] = ()
    phrase_passage = ""

    for segment in row_segments(text):
        segment_raw = normalise_tokens(segment)
        jaccard = token_set_jaccard(query_content,
                                    content_tokens(segment_raw))
        if jaccard > best_jaccard:
            best_jaccard = jaccard
            best_passage = segment
        phrase = longest_common_phrase(query_raw, segment_raw)
        if (len(phrase) >= MIN_PHRASE_WORDS
                and len(content_tokens(phrase)) >= MIN_PHRASE_CONTENT_WORDS
                and (len(phrase) > len(best_phrase)
                     or (len(phrase) == len(best_phrase)
                         and phrase_passage
                         and len(segment) < len(phrase_passage)))):
            best_phrase = tuple(phrase)
            phrase_passage = segment

    # Prefer the passage that supplied the phrase when the phrase is the
    # reason for the flag; otherwise report the highest-Jaccard passage.
    if best_phrase and best_jaccard < JACCARD_THRESHOLD:
        best_passage = phrase_passage
    return best_jaccard, best_phrase, best_passage


def is_flagged(jaccard: float, phrase: tuple[str, ...]) -> bool:
    return jaccard >= JACCARD_THRESHOLD or len(phrase) >= MIN_PHRASE_WORDS


def scan_rows(rows: list[dict], held_out: list[dict]) -> list[Flag]:
    flags: list[Flag] = []
    for index, row in enumerate(rows):
        text = row["text"] if isinstance(row, dict) else str(row)
        for workflow in held_out:
            jaccard, phrase, passage = score_row(text, workflow)
            if is_flagged(jaccard, phrase):
                flags.append(Flag(index, workflow["id"], jaccard, phrase,
                                  passage.strip()))
    return flags


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", type=Path)
    parser.add_argument("--held-out-info", type=Path,
                        default=HERE / "held_out_workflows.json")
    parser.add_argument("--quiet", action="store_true",
                        help="print only the count and exit non-zero on a hit")
    args = parser.parse_args(argv)

    held_out = v8.load_held_out_info(args.held_out_info)
    rows = read_jsonl(args.jsonl)
    flags = scan_rows(rows, held_out)
    if not args.quiet:
        for flag in flags:
            print(f"row {flag.row_index}: {flag.workflow_id}: {flag.reason}")
            print(f"  passage: {flag.passage[:160]!r}")
    print(f"{len(flags)} semantic held-out matches in {len(rows)} rows "
          f"(jaccard >= {JACCARD_THRESHOLD}, phrase >= {MIN_PHRASE_WORDS} words)")
    return 1 if flags else 0


if __name__ == "__main__":
    raise SystemExit(main())
