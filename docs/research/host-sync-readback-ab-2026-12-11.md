# Host-sync readback A/B — rejected

Status: **negative result, 2026-12-11.** The change is not merged.

## What was tried

`perf/host-sync-readbacks` removes the per-forward host round-trips the profile
named as the 60% gap:

1. device-side top-1 MoE routing (router logits stay on the GPU);
2. both experts run densely behind a zero mask, so no host compaction or
   indirect dispatch is needed;
3. the f32 `last_layer_norms` readback is skipped (ternary still uses it).

## Measurement

Two T4s, Kaggle, the real CLI trainer at the production flags (seq 4096, 8
blocks, visits 2, experts 2, MTP 0.5, RiRoPE 8, batch 1, f32). Four rotated
arms, 5 measured steps each. `host` sets `FERRISRES_HOST_ROUTING=1`; `gpu` is
the new device path. Same seed and data.

| arm | median step | fwd | bwd | tok/s |
|---|---:|---:|---:|---:|
| host (old routing) | **11,931.0 ms** | 4,605.8 | 7,305.1 | **343.3** |
| gpu (device top-1, dense both experts) | **14,131.9 ms** | 5,323.1 | 8,799.1 | **289.8** |

`gpu/host = 1.184`: the device path is **18.4% slower**, consistent with
running both experts densely (2× expert FFN) while not removing enough of the
host gap.

## Arithmetic parity fails

Same seed and data, per-step loss:

| step | host | gpu |
|---:|---:|---:|
| 1 | 10.581781 | 10.581781 |
| 2 | 9.010283 | 9.010252 |
| 3 | 7.009541 | 7.010626 |
| 4 | 5.357502 | 5.380184 |
| 5 | 4.124303 | 4.134019 |
| 6 | 2.957028 | 2.969280 |

The paths diverge from step 2. The dense-both-experts path is not arithmetically
equivalent to the gathered path, so it cannot be merged even if it were faster.

## Verdict

**Reject.** Both the speed and the arithmetic are wrong. The 60% host gap the
profile measured is still unexplained by this change.

The f32 norm-readback removal (present in both arms) may be a small win — the
`host` arm at 11,931 ms is 5.6% below the 12,639 ms profile baseline — but the
clean SGEMM A/B's `off` arms spanned 11,658–12,334 ms, so that difference is
inside session variance. Extract and measure it on its own if it is pursued;
do not claim it from this run.

## Artefacts

- Kernel: `sectionme/ferrisres-throughput-sweep-main` v3.
- Summary: `/kaggle/working/host-sync-ab-summary.json` in that run.
- Branch: `perf/host-sync-readbacks` at `fb2a056`.
- Parity on the T4 in the same run: logits `2.8e-6`, loss identical, gradients
  `<=1.7e-6`, RiRoPE post-step `1.5e-8` — the branch is numerically sound on
  the *old* path; the new path is not.
