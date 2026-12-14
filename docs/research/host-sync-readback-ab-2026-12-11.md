# Host-sync readback and activation-grad allocation

**Status:** positive for the allocation fix; negative for dense device routing.
Measured on Kaggle T4, 2026-12-11, branch `perf/host-sync-readbacks`.

## Result

The profile's 60 % host gap was not primarily the router readback. It was the
zero-initialised gradient buffer allocated for **every activation node on every
step**. `graph.record_op` called `GpuBuffer::zeros`, which uploads a host zero
buffer of the node's size. At seq 4096 that is gigabytes of PCIe traffic per
step. Gradients are already cleared on-device by `zero_all_grads` at the start
of backward, so the allocation now uses `GpuBuffer::new` (uninitialised).

Production shape, real CLI, 5 measured steps after one warm-up, same flags
(seq 4096, batch 1, hidden 768, 8 blocks, visits 2, experts 2, heads 16, kv 1,
head_dim 48, intermediate 2048, f32, MTP 0.5, RiRoPE 8):

| run | total | fwd | bwd | tok/s | GPU busy | SM mean / max |
|---|---:|---:|---:|---:|---:|---:|
| `main` `d202ffa` baseline | **12,638.6 ms** | 5,074.1 | 7,500.8 | 324.1 | ~50 % | 1,370 / 1,590 MHz |
| this branch, host routing | **6,784.8 ms** | 1,527.4 | 5,207.5 | **603.7** | 73 % | 1,267 / 1,590 MHz |

**1.863× step reduction.** Forward is 69.9 % lower and backward 30.6 % lower.
The instrumented kernel totals barely moved (fwd 695 → 749 ms, bwd 4,293 →
4,308 ms); the host gap fell from 4,379 + 3,208 ms to 735 + 844 ms, i.e. about
**79 % of the 7.6 s host gap is gone**. The remaining router readback is
0.51–0.67 s per forward (16 calls), not the 4.4 s the profile inferred.

Clocks during the step: no throttle; SM hit 1,590 MHz, memory 5,000 MHz,
power 55–58 W mean / 90–94 W peak, temperature 60–71 °C.

## Device routing: negative, opt-in only

`FERRISRES_GPU_ROUTING=1` keeps router logits on the device and runs both
experts densely behind exact zero masks. It removes the router round-trip but
adds one expert FFN per layer:

| run | total | fwd | bwd | vs host |
|---|---:|---:|---:|---:|
| host routing (default) | **6,667.6 ms** | 1,483.2 | 5,151.8 | 1.00× |
| device top-1 + dense experts | **8,678.1 ms** | 2,100.1 | 6,542.8 | 1.30× slower |

The selection is identical (GPU top-1 kernel parity test passes), but a 6-step
training A/B with the same seed diverges in the loss from step 2: the dense
path sums zero-valued contributions into the expert weight gradients in a
different order, and training amplifies that beyond the per-step gradient
tolerance. It therefore stays **opt-in and is not the default**. Exact
per-expert GPU compaction with indirect dispatch is the remaining project; it
would remove the 0.5 s readback without doubling the expert FFN.

The f32 `last_layer_norms` readback is also skipped now (ternary still computes
it), but it was a small part of the gap.

## Tests

| gate | result |
|---|---|
| `cargo test --lib` | **2106 passed, 0 failed, 11 ignored** |
| `gpu_train_ops::router_top1_and_mask_match_cpu` (T4) | 1 passed |
| `gpu_train_parity::looped_moe_tied_matches_cpu_forward_and_gradients` (T4, host routing) | 1 passed; logits/loss/gradients inside existing tolerances |
| same test, `FERRISRES_GPU_ROUTING=1` | 1 passed at one step; 6-step training trajectory differs |

## Artefacts

- Kernel: `sectionme/ferrisres-host-sync-profile` v2.
- Summary: `/kaggle/working/hostsync-summary.json` in that run.
- Baseline profile: `sectionme/ferrisres-wgpu-111m-profile` v3.
