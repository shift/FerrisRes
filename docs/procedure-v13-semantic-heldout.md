# Procedure dataset v13: semantic held-out deduplication

Version 13 is version 12 with one reviewed row removed. It changes no other
byte. The dataset is `sectionme/ferrisres-agentic-procedure` version 13:
2,465 rows, 4,044,941 bytes.

**If this build passes the checks below, v13 is the intended campaign
dataset.**

## Why v12 was not enough

Version 12 removed every held-out reference the name detector could see: a
workflow id, a `Feature:` name or the full `Description:`. It still contained
`workflow-002` ("web-research-report"), whose prompt is a paraphrase of the
held-out `web_research` workflow:

```
bob!approver@ferrisres> Write a workflow that researches a question on the web
and writes a short report.
```

No held-out id, feature name or description appears in that text, so
`build_procedure_v8.reference_kind` returned `None`. The row teaches the
answer to a held-out evaluation task under a different name.

## The semantic detector

`scripts/agentic_corpus/heldout_similarity.py` builds one query per held-out
workflow from its `Feature` name, its id and its `Description` in
`held_out_workflows.json`. It normalises both the query and the row
(lowercase, punctuation to spaces, stopwords dropped) and scores every row:

- **Token-set Jaccard.** `|A ∩ B| / |A ∪ B|` over content tokens. A long row
  would dilute a paraphrase inside one step, so the score is also computed for
  every line and every sentence, and the row takes its best passage.
- **Distinctive phrase.** The longest contiguous shared token sequence on the
  lowercased, punctuation-stripped stream (stopwords kept), with a minimum of
  6 words and at least 2 non-stopword tokens. This catches a renamed workflow
  that keeps a verbatim span across stopwords.

A row is flagged at **Jaccard ≥ 0.55** or a **phrase of ≥ 6 words**.

The threshold is a paraphrase boundary, not a magic number. A reworded
description ("Look a question up on the web, record it, and leave a note the
user can read") scores 0.667. Every generic row in the corpus scores at most
0.308. A row that shares one ordinary word scores near 0.1: "The engineer is
testing the parser" scores 0.111 against `testing`, and "Research topics and
gather information" scores 0.100 against `web_research`. The gap between 0.31
and 0.67 is where 0.55 sits. The phrase rule is separately needed because
`workflow-002` scores only 0.222: it is caught by the span
`a question on the web and`, six words, not by token overlap.

## Review: every flagged row

The detector was run over all 2,466 v12 rows against all ten held-out
workflows. It produced exactly one flag.

| Row | Held-out workflow | Jaccard | Matched phrase | Decision |
|---:|---|---:|---|---|
| 2198 | `web_research` | 0.222 | `a question on the web and` | **remove** — `workflow-002` ("web-research-report") paraphrases the held-out prompt and answer |

Rows below the threshold were inspected and kept. The highest-scoring ones
share only a generic domain word:

| Row | Held-out workflow | Jaccard | Why it is kept |
|---:|---|---:|---|
| 2399, 2402 | `testing` | 0.308 | Code Review Workflow names "tests" as one review dimension; it is not the Testing Workflow |
| 2245, 2247, 2203, 2205, 2306, 2386, 2451 | `testing` | 0.250–0.286 | `run_tests`, `verify_tests`, `code_quality` state and tool names, not the held-out workflow |
| 2292, 2396 | `web_research` | 0.273 | tool lists such as `web_search`; a generic research row was deliberately retained by v12 |
| 40 | `testing` | 0.267 | a generic code-review workflow row, no held-out feature or description |

The build refuses to remove anything else. `APPROVED_REMOVALS` in
`build_procedure_v13.py` is a one-entry allowlist; a new flag fails the build
until a human records a decision, because a generic word is not a reference.

## What was removed and what was kept

| Shape | Rows |
|---|---:|
| v12 input | 2,466 |
| reviewed semantic removals | 1 |
| **v13 output** | **2,465** |
| — retained v11 rows | 2,197 |
| — verified workflow traces | 268 |

Every retained row is byte-identical to its v12 source and in the same order.
The build compares all 2,465 rows against v12 minus index 2198 and fails on a
single changed byte. The removed rows concatenated in file order hash to
`c6df0f535e082751bfac645bd4401cdebf7a9cbf51d14fd3eabc55759c111593`.

## Validation

The generator and `test_procedure_v13.py` check:

- exactly one `<system>` and one system body, the v11 persona, SHA-256
  `c5f6f8e34eb3009edec0a51f57f8c09ab20cefcbfd448908451170b634a5bead`;
- exactly one identity line in `<system>` and one in `<user>`, none in
  `<step>` or `<plan>`;
- zero content after the first `<done>`;
- frozen tags only on every row;
- zero exact held-out references (id, feature, description, workflow-context
  id) and zero semantic held-out references;
- zero duplicate row hashes;
- every retained row byte-identical to v12.

The test includes a fixture with a paraphrased held-out description. The
detector flags it (Jaccard 0.667). The same test asserts that the raw v12 file
is flagged at row 2198 and that the cleaned v13 file is not flagged. A
detector that stops catching the fixture fails the suite, and so does an
unreviewed removal.

## Hashes

- v12 input: 2,466 rows, 4,047,036 bytes, SHA-256
  `0c16a2a1102b784381c505ebf6d782b3cb2a6daa541fa0abf75bd3e3ea72e672`
- removed row: SHA-256
  `c6df0f535e082751bfac645bd4401cdebf7a9cbf51d14fd3eabc55759c111593`
- v13 file: 2,465 rows, 4,044,941 bytes, SHA-256
  `894bd880d6b736d3b1758fdd78ac9a13eee10903c570f09a66a113ca728057ad`
- persona: SHA-256
  `c5f6f8e34eb3009edec0a51f57f8c09ab20cefcbfd448908451170b634a5bead`
  (unchanged)

## Reproduce

```bash
kaggle datasets download sectionme/ferrisres-agentic-procedure -v 12 \
    -p .work/v13 --unzip
python3 scripts/agentic_corpus/build_procedure_v13.py \
    --v12 .work/v13/agentic_procedure-v12.jsonl \
    --held-out-info scripts/agentic_corpus/held_out_workflows.json \
    --out .work/v13/agentic_procedure-v13.jsonl
python3 -m unittest scripts.agentic_corpus.test_no_heldout_reference.py \
    scripts.agentic_corpus.test_procedure_v13.py -v
```

## Kaggle

Version 13 is published on
`sectionme/ferrisres-agentic-procedure`. `kaggle datasets status` reports
`ready`. `kaggle datasets files` reports `agentic_procedure.jsonl` at
4,044,941 bytes, and a fresh download of version 13 hashes to
`894bd880d6b736d3b1758fdd78ac9a13eee10903c570f09a66a113ca728057ad`
(2,465 rows). Version 12 is still downloadable and hashes to
`0c16a2a1…` (2,466 rows), so the old versions were kept.

This CLI selects a version in the dataset path, not with `-v`:

```bash
kaggle datasets download sectionme/ferrisres-agentic-procedure/13 \
    -p .work/v13/redownload --unzip
```

## What is unverified

- No gate or eval run has been made against v13. The claims above are
  structural: the held-out parallel is removed, but whether the remaining
  data improves workflow generation, and what it costs at inference, is
  unmeasured.
- The semantic detector is a lexical approximation. It does not use
  embeddings or a model, so a paraphrase that shares neither vocabulary nor a
  six-word span could still pass. The reviewer read the highest-scoring
  non-flag (0.308) and judged it generic; that is a human decision, not a
  proof.
- The ten held-out workflows are the only ones checked. Any held-out item
  outside `held_out_workflows.json` is outside this detector.
