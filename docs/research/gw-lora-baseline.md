# LoRA-on-GGUF lifecycle — P0 baseline on `gw`

**Task:** MiniCPM5-1B Q4_K_M — LoRA-on-GGUF lifecycle on `gw` (frozen Q4_K_M
base + F32 LoRA trained on-device, adapter hot-swap A→B→A, before/after
held-out delta, rollback bit-exact).
**Phase:** P0 baseline. This record resolves the P0 GATE blocker.

## Base checkpoint

- Path: `/home/shift/models/MiniCPM5-1B-Q4_K_M.gguf` on `gw`
  (`192.168.1.148`).
- SHA-256: `81b64d05a23b17b34c475f42b3e72fbde62d4b92cc34541f7a8031d0752deafa`.
- Size: 688,065,920 bytes. GGUF v3, 219 tensors, 34 metadata keys, data
  offset 5,135,744. 24 layers, vocab 130,560.
- Tokenizer: GGUF-embedded `llama-bpe` pre-tokenizer (`ignore_merges=false`),
  verified identical to `llama-tokenize` on `gw`.

## Baseline run [M]

Command (production caps):

```
sudo -n systemd-run --scope -q -p MemoryMax=6G nice -n 19 ionice -c3 \
  ./target/release/ferrisres infer \
  --model-path /home/shift/models/MiniCPM5-1B-Q4_K_M.gguf \
  --model-format gguf --config minicpm5-1b --tokenizer gguf \
  --prompt "The capital of France is" --max-tokens 12 --temperature 0 \
  --threads 3 --no-default-persona
```

- Prompt IDs: `[608, 4894, 304, 6918, 357]` (prompt_len=5).
- Greedy 12 tokens → ` Paris, la capitale de la France, Paris, est`.
- prefill 389 ms (12.83 tok/s), decode 1162 ms (10.32 tok/s).
- Cross-check: `llama-completion -no-cnv` on `gw` reproduces the same text,
  so this is the model's true base-completion behaviour, not a FerrisRes bug.

## P0 GATE resolution: the recorded claim is stale

The pre-existing MiniCPM5-1B verified row in `docs/feature-matrix.md` records
the greedy output as ` Paris, a city that has been a significant center of
culture`. That text does **not** reproduce on `gw`: both FerrisRes and
llama.cpp produce ` Paris, la capitale de la France, Paris, est`. Trailing
space, `-st`, and default-temperature hypotheses were all rejected. The
recorded English claim is therefore stale (or was produced under settings not
captured in the row). Per the honesty rule — a verified row's recorded output
must reproduce — the reproducible output is the baseline, and this record
adopts it. The existing row is **flagged for correction** at the gate rather
than silently rewritten here.

Throughput is consistent with the feature-matrix row (~10 tok/s decode; the
35 W package limit swings clocks ±10–15% between windows), so the only real
discrepancy is the greedy text, not the speed.

## What this baseline is / is not

- It is the **base-completion** (no chat template) greedy output of the frozen
  Q4_K_M base. This is the reference the LoRA lifecycle must not regress.
- It is **not** a LoRA result. No adapter has been trained yet; P1 (forward
  identity) and P2 (step-0 identity + train) come after this gate.