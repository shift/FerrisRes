# Build speedups

Dev-loop accelerators available in the `nix develop` shell (see `flake.nix`).
None of them change build output; they cut wall time and disk use.

| Tool | What it saves | How to opt in |
|---|---|---|
| `sccache` | Shares compiled crates across checkouts/worktrees | `RUSTC_WRAPPER=sccache cargo build` (start it once per boot: `sccache --start-server`) |
| `mold` | Much faster linking of the large test binaries | `RUSTFLAGS="-C link-arg=-fuse-ld=mold" cargo build` |
| `cargo-nextest` | Per-process, parallel test scheduling (captures the GPU tests one process at a time) | `cargo nextest run --workspace` |
| Shared `CARGO_TARGET_DIR` | Reuses dependency builds between worktrees | `export CARGO_TARGET_DIR=~/.cache/ferrisres-target` |

Notes:

- The repo does **not** set `rustc-wrapper` or the linker in `.cargo/config.toml`:
  CI runners do not have these tools, so they stay opt-in environment
  variables.
- `[profile.test]` uses `debug = "line-tables-only"`: backtraces keep
  file/line information while the test binaries stay much smaller.
- On a 4-core box, prefer one heavy cargo job at a time (build or test);
  running several worktrees' builds in parallel mostly thrashes.
- Disk pressure is a real failure mode: a full filesystem shows up as
  mysterious linker or `exchange_barrier` test failures. Clear stale
  `target/` directories in `/tmp` worktrees when builds start failing.

## Research references for the engine side

- 2-bit SRFT KV compression: arXiv 2611.29092 (`feat/turboquant-srft`)
- Page Parcels, lossless memory packing: arXiv 2612.21497
- ReBasis, recurrent-state compression: arXiv 2612.27979
- DPMA, learned MoE expert compression: arXiv 2611.27759
- DiLoCo MoE low-communication training: arXiv 2612.01273
