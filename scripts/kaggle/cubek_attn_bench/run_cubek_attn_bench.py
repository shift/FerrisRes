#!/usr/bin/env python3
"""Run the CubeK tensor-core attention benchmark on a Kaggle T4.

This builds `tools/cubek-attn-bench` from the FerrisRes repo and runs
`cubek_attn_bench`, which calls CubeK's own `BlackboxAccelerated` attention
routine (CMMA/tensor cores) at the FerrisRes training shape. Every number is
printed by the binary as a `GATE ...` line; nothing is estimated here.

No Vulkan userspace is needed: `cubecl-cuda` talks to the CUDA driver directly.
The benchmark exits non-zero if the accelerated routine is unavailable, so a
"completed" status means a real CMMA path ran.
"""

import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_URL = "https://github.com/shift/ferrisres.git"
BRANCH = os.environ.get("FERRISRES_BRANCH", "spike/cubek-attention-bench")
WORK = Path("/kaggle/working")
REPO = WORK / "ferrisres-src"
SUMMARY = WORK / "cubek-attn-summary.json"
T0 = time.time()


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd, **kw):
    log("$ " + " ".join(str(c) for c in cmd))
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


smi = run(["bash", "-lc", "nvidia-smi -L"]).stdout
log(smi.strip())
if "T4" not in smi:
    log("FAILED: no T4")
    sys.exit(1)

r = run(
    ["bash", "-lc",
     "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "
     "build-essential pkg-config libssl-dev cmake curl git 2>&1 | tail -10"],
    timeout=900,
)
log(f"apt rc={r.returncode}")

if subprocess.run(["bash", "-lc", "command -v cargo"]).returncode != 0:
    r = run(["bash", "-lc",
             "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal"],
            timeout=900)
    if r.returncode != 0:
        log("FAILED: rustup")
        print(r.stdout[-4000:], r.stderr[-4000:])
        sys.exit(1)
ENV = os.environ.copy()
ENV["PATH"] = str(Path.home() / ".cargo" / "bin") + ":" + ENV.get("PATH", "")

if not REPO.exists():
    r = run(["git", "clone", "--branch", BRANCH, "--depth", "1", REPO_URL, str(REPO)],
            timeout=900)
    if r.returncode != 0:
        log("FAILED: clone")
        print(r.stdout[-4000:], r.stderr[-4000:])
        sys.exit(1)

CRATE = REPO / "tools" / "cubek-attn-bench"
if not CRATE.is_dir():
    log(f"FAILED: {CRATE} missing on branch {BRANCH}")
    sys.exit(1)

head = run(["git", "-C", str(REPO), "rev-parse", "HEAD"]).stdout.strip()
subject = run(["git", "-C", str(REPO), "log", "-1", "--format=%s"]).stdout.strip()
log(f"commit {head} {subject}")

env = ENV.copy()
env.update({
    "CARGO_TARGET_DIR": "/tmp/cubek-target",
    "CARGO_PROFILE_RELEASE_LTO": "false",
    "CARGO_PROFILE_RELEASE_CODEGEN_UNITS": "16",
})

t = time.time()
r = subprocess.run(
    ["cargo", "run", "--release", "--bin", "cubek_attn_bench"],
    cwd=str(CRATE), env=env, capture_output=True, text=True, timeout=7200,
)
out = r.stdout + r.stderr
print(out, flush=True)
log(f"bench rc={r.returncode} in {time.time() - t:.0f}s")

gates = {}
for line in out.splitlines():
    m = re.match(r"GATE ([^ ]+) = (.*)", line.strip())
    if m:
        gates[m.group(1)] = m.group(2)

result = {
    "status": "ok" if r.returncode == 0 and gates.get("status") == "completed" else "failed",
    "commit": head,
    "rc": r.returncode,
    "gates": gates,
    "wall_seconds": round(time.time() - T0, 1),
}
SUMMARY.write_text(__import__("json").dumps(result, indent=2, sort_keys=True))

print("\n=== CubeK attention bench ===")
for k, v in gates.items():
    print(f"{k:<48} {v}")
log("done")
