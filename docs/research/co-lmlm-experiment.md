# Co-LMLM toy experiment

**Paper:** *Co-LMLM: Continuous-Query Limited Memory Language Models*,
Feldman et al., [arXiv 2607.07707](https://arxiv.org/abs/2607.07707).

## Mechanism

Co-LMLM interleaves **continuous vector retrieval queries** with next-token
prediction. Instead of storing facts in the model weights, the model emits a
query vector, retrieves the nearest entries from a knowledge base, and is
pre-trained to **copy** the returned token sequences into its context. The
language model, the knowledge base and the retrieval mechanism are trained
jointly, so the query head learns to produce vectors that the retriever can
actually use.

The toy implementation in `src/training/co_lmlm.rs` keeps the same loop:

1. **Context embedding** - context tokens are looked up in a learnable
   embedding table and mean-pooled into a hidden state `h`.
2. **Continuous query** - `q = W_q · h` (`ContinuousQueryHead`, shape
   `[query_dim × hidden_dim]`).
3. **Retrieval** - [`KnowledgeBase::search`] ranks `(key, tokens)` entries by
   cosine similarity and returns the `top_k`, with ties broken by insertion
   index so the result is deterministic.
4. **Copy state** - the retrieved token sequences are embedded with the same
   table and mixed with `softmax(similarity / temperature)` weights.
5. **Copy head** - `CopyHead` maps the copy state to next-token logits over
   the vocabulary; `copy_loss` is a max-subtracted softmax cross-entropy
   returning both the loss and `d_loss/d_logits`.
6. **Update** - the gradient flows back through the copy head, the mixture
   weights and the query head into the embedding table, and all three are
   updated with SGD.

## What is implemented vs. what the paper does

| This experiment | The paper |
|---|---|
| CPU-only `f32` toy in one module, no GPU | Full pre-training of an LLM |
| Knowledge base supplied by the caller | KB induced from data |
| 8-dimensional queries, 16-dimensional hidden states, 17-token vocabulary | Model-scale queries and vocabulary |
| `top_k` is hard selection; the query gets gradient from a softmax relaxation of the retrieval weights plus a cosine-alignment surrogate | Retrieval trained jointly end-to-end with the LM objective |
| SGD, single sample per step, 300 steps | Adam-family optimisation at scale |
| Synthetic facts `key = normalize(code[name] + code[value]) → [name, IS, value]` | Natural text with interleaved retrieval |

The key approximation is the **query-alignment surrogate**. `top_k` selection
is non-differentiable, so a pure copy loss can only train the query head when
the correct entry happens to be retrieved. The toy therefore adds
`1 - cos(q, key_ref)` (weighted by `1 - copy_weight`) alongside the copy
cross-entropy (weighted by `copy_weight`), and also back-propagates through a
softmax relaxation of the retrieval weights. `key_ref` is the key of the KB
entry that starts with the target token and contains the context tokens - in
this synthetic task that identifies the intended fact uniquely. Joint KB
induction and full-scale pre-training are out of scope.

## How to run

```bash
nix develop --command cargo run --release --example co_lmlm_experiment
```

The example is deterministic (fixed `XorShift64` seeds), so the output below
is reproducible. Tests:

```bash
nix develop --command cargo test --lib co_lmlm --quiet
```

## Example output

Loss falls monotonically and the held-out factual precision reaches 1.00,
i.e. the composed query retrieves the correct fact for unseen `(name, value)`
combinations:

```text
Co-LMLM toy experiment (arXiv 2607.07707)
kb facts: 64 | top_k: 2 | hidden: 16 | query: 8 | train pairs: 51 | held-out: 13
step   0: loss 1.5492
step  50: loss 0.8606
step 100: loss 0.6840
step 150: loss 0.5424
step 200: loss 0.4118
step 250: loss 0.2857
step 300: loss 0.1995
held-out queries: 13
factual precision (first retrieved token): 1.00
factual precision (exact top-1 fact):      1.00
copy accuracy (logit argmax):              0.85
```

Held-out queries are unseen `(name, value)` combinations of tokens that all
appear in training, so the retrieval numbers measure whether the composed
query rule generalises rather than whether a per-fact lookup was memorised.
Copy accuracy is the fraction where the copy head's argmax equals the fact's
first token; it lags retrieval because the copy head must also be robust to
the unseen value embedding mixed into the copy state.

## What this does and does not show

It does show: the continuous-query → top-k retrieval → copy loop runs and
trains end-to-end on CPU; the query head learns a compositional key rule
that transfers to held-out entity pairs; and the loss falls from 1.55 to
0.20 over 300 steps while held-out retrieval becomes exact.

It does not show: anything about LLM-scale behaviour, joint induction of the
knowledge base, or end-to-end differentiability of hard retrieval. The
knowledge base is hand-built, the "language model" is a mean-pooled embedding
plus two linear heads, and the query-alignment surrogate stands in for the
paper's joint retriever training.
