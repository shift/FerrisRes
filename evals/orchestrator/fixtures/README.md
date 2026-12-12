# Golden fixture provenance

`agentic-principal.golden.txt` is copied unchanged from
`tests/fixtures/agentic-principal.golden.txt` at commit `9de82ea`
(`feat/principal-identity`, "fix: speak identity lines as
`nick!roles@project> content`").

`origin/main` did not contain that path when the scorer was written
(2026-12-12); the principal-identity branch is the source of the v2 template.
The copy exists so `test_score_gate.py` can compare the rendered system and
user spans byte-for-byte without depending on another branch being checked out.
