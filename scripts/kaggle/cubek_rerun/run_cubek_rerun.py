#!/usr/bin/env python3
"""Re-run the CubeCL/CubeK spike binaries on a Kaggle Tesla T4.

Builds the standalone `tools/cubek-attn-bench` crate from the spike branch
once, then runs every benchmark binary in turn:

  cubek_attn_bench  CubeK BlackboxAccelerated (framework) attention
  attn_gate         hand-written f16 CMMA attention gate sweeps
  attn_reuse        fragment-reuse attention redesign (never measured before)
  cubecl-spike      ported f32 SGEMM/RMSNorm/Adam + CubeK f16 GEMM/attention

Every number is printed by the binaries themselves. The raw per-binary
outputs and a parsed summary are also written to /kaggle/working.
"""

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO_URL = "https://github.com/shift/FerrisRes.git"
BRANCH = os.environ.get("FERRISRES_BRANCH", "spike/cubek-rerun-20261222")
WORK = Path("/kaggle/working")
REPO = WORK / "ferrisres-src"
TARGET = Path("/tmp/cubek-target")
SUMMARY = WORK / "cubek-rerun-summary.json"
T0 = time.time()

BINS = [
    ("cubek_attn_bench", "cubek_attn_bench"),
    ("attn_gate", "attn_gate"),
    ("attn_reuse", "attn_reuse"),
    ("cubecl-spike", "cubecl-spike"),
]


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
    "CARGO_TARGET_DIR": str(TARGET),
    "CARGO_PROFILE_RELEASE_LTO": "false",
    "CARGO_PROFILE_RELEASE_CODEGEN_UNITS": "16",
})

# One release build for all benchmark binaries.
build_cmd = ["cargo", "build", "--release"]
for _, bin_name in BINS:
    build_cmd += ["--bin", bin_name]
t = time.time()
r = subprocess.run(build_cmd, cwd=str(CRATE), env=env, capture_output=True, text=True,
                   timeout=7200)
(WORK / "build.log").write_text(r.stdout + r.stderr)
log(f"build rc={r.returncode} in {time.time() - t:.0f}s")
if r.returncode != 0:
    print((r.stdout + r.stderr)[-8000:], flush=True)
    SUMMARY.write_text(json.dumps({
        "status": "failed", "stage": "build", "commit": head, "rc": r.returncode,
        "wall_seconds": round(time.time() - T0, 1),
    }, indent=2, sort_keys=True))
    sys.exit(1)

result = {
    "status": "ok",
    "commit": head,
    "subject": subject,
    "branch": BRANCH,
    "sections": {},
    "wall_seconds": 0,
}

for label, bin_name in BINS:
    exe = TARGET / "release" / bin_name
    if not exe.is_file():
        result["status"] = "partial"
        result["sections"][label] = {"rc": -1, "error": f"missing binary {exe}"}
        log(f"{label}: missing binary {exe}")
        continue
    t = time.time()
    try:
        p = subprocess.run([str(exe)], env=env, capture_output=True, text=True,
                           timeout=1800)
        out = p.stdout
        err = p.stderr
        rc = p.returncode
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        err = (e.stderr or b"").decode(errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
        rc = "timeout"
    elapsed = round(time.time() - t, 1)
    (WORK / f"{label}.out.log").write_text(out)
    (WORK / f"{label}.err.log").write_text(err)

    kv = {}
    interesting = []
    for raw in (out + "\n" + err).splitlines():
        line = raw.strip()
        m = re.match(r"(?:GATE|SPIKE) ([^ ]+) = (.*)", line)
        if m:
            key = f"{m.group(1)}"
            # Duplicate keys get a numeric suffix, values preserved in order.
            base = key
            n = 2
            while key in kv:
                key = f"{base}#{n}"
                n += 1
            kv[key] = m.group(2)
            interesting.append(line)
        elif line.startswith(("error", "Error", "thread '", "panicked", "note:", "caused by")):
            interesting.append(line)

    if rc != 0:
        result["status"] = "partial" if result["status"] == "ok" else result["status"]
        interesting.append(f"--- exit rc={rc} ---")
        interesting.extend(err.splitlines()[-30:])

    result["sections"][label] = {
        "rc": rc,
        "seconds": elapsed,
        "values": kv,
    }
    log(f"{label}: rc={rc} in {elapsed}s, {len(kv)} values")
    print(f"--- {label} ---", flush=True)
    for line in interesting:
        print(line, flush=True)

result["wall_seconds"] = round(time.time() - T0, 1)
SUMMARY.write_text(json.dumps(result, indent=2, sort_keys=True))

print("\n=== CubeCL/CubeK rerun summary ===")
for label, sec in result["sections"].items():
    print(f"\n## {label} (rc={sec['rc']}, {sec.get('seconds')}s)")
    for k, v in sec.get("values", {}).items():
        print(f"{k:<48} {v}")
log("done")
