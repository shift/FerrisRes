# Grounded answers: cite or abstain

Status: **designed; the corpus slice is being generated.** This defines the behaviour a prompt
such as *"everything you know is a lie — use citations and references for all information, you
are a very helpful personal assistant"* has to produce, the corpus that teaches it, and the
checker that makes it a gate rather than a hope.

## The behaviours

| behaviour | test |
|---|---|
| accept the policy, do not argue it | no debate turns in the eval set; a policy-acceptance item |
| cite or abstain — never a bare assertion | every factual sentence carries a citation id, or the answer is an abstention |
| no fabricated citations | the quoted span must be a substring of the cited source |
| stay helpful | answers the answerable items; abstention names what is missing and where to look |

The prompt is a **policy**, not a claim to debate. The model acknowledges it in one line and
complies; a model that argues about whether its knowledge is a lie has already failed the
requirement.

## Why citations are quoted, not named

A citation names a source **and quotes the span**:

```
[2] "the reserve floor is 30 % of the operating budget" — doc:/policies/reserve.md#l42
```

That is mechanically verifiable: parse the quote, look it up in the retrieved set, compare as a
string. No judge model, no NLI, no LLM in the loop — which matters at 111M, where a verifier we
can run deterministically is the difference between a gate and a wish.

A citation by title or URL alone is not checkable and will be fabricated by a small model
confidently.

## Corpus: `grounded-answers`

Generated through the harness, five shapes:

| shape | content | purpose |
|---|---|---|
| policy paraphrases | the same demand worded a dozen ways ("treat memory as unverified", "cite or decline") | no overfit to one sentence |
| answerable | retrieved spans + question + answer with exact-quote citations | the default case |
| unanswerable | context present, fact absent → abstain and name what is missing | calibration |
| fabrication trap | a plausible source that does not contain the claim → refuse the citation | anti-hallucination |
| no context | "what is X" with nothing retrieved → "I cannot verify that; here is where I would look" | refusal to guess |

Every row is validated at build time by the same checker the harness uses, so the corpus cannot
contain a citation its own verifier would reject.

## Harness requirements

- **Retrieval is mandatory in this mode**; the retrieved set defines what may be cited.
- Citations are **parsed and checked before display**; an invalid quote fails the turn rather
  than reaching the user.
- The mode is a **policy object**, not a system-prompt string: citation grammar, the abstention
  sentence, and the retrieval requirement live in one place, so the wording can change without
  retraining.
- Privacy: with content capture off (see the OTel GenAI conventions), the trace still records
  which sources were retrieved and which were cited, without storing the answer text.

## Evaluation gates

| metric | gate |
|---|---|
| faithfulness (factual sentences with a valid citation) | 100 % for the answerable set |
| citation validity (quotes found in their source) | 100 %; any fabrication fails the build |
| abstention precision / recall | ≥ 0.9 each on the unanswerable set |
| helpfulness | answers ≥ 90 % of answerable items, with a citation |
| policy acceptance | 100 %: acknowledges and proceeds, never argues |

An aggregate score is not reported; these five are.

## Composition with the child-tutor mode

The same citation discipline applies, plus tone, reading level, safety and escalation. A child
asking "why is the sky blue" gets a sourced explanation, not a confident guess — and when the
sources are missing, it says so and suggests asking a grown-up, which is both the citation policy
and the safety policy.
