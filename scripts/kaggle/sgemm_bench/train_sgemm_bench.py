#!/usr/bin/env python3
"""Measure the f32 SGEMM kernels on a Tesla T4.

Builds `examples/sgemm_bench` from the `perf/t4-f32-sgemm` branch, prints the
adapter and its workgroup-storage limit, then times the 111M training GEMM
shapes at seq 4096 for NN/NT/TN. The current kernel (`sgemm4`, 64x64/4x4) and
every generated candidate run in the same session on the same buffers, so the
comparison is on one device and one binary.

Each case is one encoder with a fixed number of dispatches and one device poll,
so the number includes GPU execution, not per-dispatch submit latency. The
example also checks every kernel against a CPU oracle on a small shape and
against the current kernel on the training shapes.

No long training run is started. Overrides (environment):
  SGEMM_BENCH_CONFIGS, SGEMM_BENCH_REPS, SGEMM_BENCH_HEAD
"""

import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_URL = "https://github.com/shift/ferrisres.git"
BRANCH = os.environ.get("FERRISRES_BRANCH", "perf/t4-f32-sgemm")
EXPECTED_COMMIT = os.environ.get("FERRISRES_COMMIT", "")
WORK = Path("/kaggle/working")
REPO = WORK / "ferrisres-src"
LOG_DIR = WORK / "logs"
SUMMARY = WORK / "sgemm-bench-summary.json"
STATE = {"kernel": "ferrisres-sgemm-t4-bench-v1", "branch": BRANCH}
T0 = time.time()


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def fail(stage, message, detail=""):
    STATE["status"] = "failed"
    STATE["failed_stage"] = stage
    STATE["failure"] = message
    if detail:
        STATE["failure_log_tail"] = detail[-8000:]
    SUMMARY.write_text(json.dumps(STATE, indent=2, sort_keys=True))
    log(f"FAILED at {stage}: {message}")
    if detail:
        print(detail[-8000:], flush=True)
    sys.exit(1)


def run(cmd, **kw):
    log("$ " + " ".join(str(c) for c in cmd))
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


LOG_DIR.mkdir(parents=True, exist_ok=True)

smi = run(["bash", "-lc", "nvidia-smi -L"]).stdout
log(smi.strip())
if "T4" not in smi:
    fail("host", f"no T4 in this session: {smi!r}")
STATE["gpus"] = [line for line in smi.splitlines() if line.strip()]
STATE["gpu_memory_start"] = run(
    [
        "bash",
        "-lc",
        "nvidia-smi --query-gpu=memory.total,memory.used,memory.free --format=csv,noheader",
    ]
).stdout.strip().splitlines()

r = run(
    [
        "bash",
        "-lc",
        "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "
        '-o Dpkg::Options::="--force-overwrite" -o Dpkg::Options::="--force-confold" '
        "libnvidia-gl-580-server build-essential pkg-config libssl-dev cmake curl git zstd python3 "
        "2>&1 | tail -20",
    ],
    timeout=1200,
)
log(f"apt rc={r.returncode}")
if not Path("/usr/lib/x86_64-linux-gnu/libGLX_nvidia.so.0").exists():
    fail("host", "libGLX_nvidia.so.0 is missing after apt", r.stdout + r.stderr)

icds = sorted(glob.glob("/usr/share/vulkan/icd.d/*nvidia*.json")) or sorted(
    glob.glob("/usr/share/vulkan/icd.d/*.json")
)
if not icds:
    fail("host", "no Vulkan ICD JSON was installed")
ENV = os.environ.copy()
ENV["VK_DRIVER_FILES"] = icds[0]
ENV["VK_ICD_FILENAMES"] = icds[0]
ENV["WGPU_BACKEND"] = "vulkan"
ENV["RUST_LOG"] = "warn"
STATE["vulkan_icd"] = icds[0]

if subprocess.run(["bash", "-lc", "command -v cargo"]).returncode != 0:
    r = run(
        [
            "bash",
            "-lc",
            "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal",
        ],
        timeout=1200,
    )
    if r.returncode != 0:
        fail("rust", "rustup install failed", r.stdout + r.stderr)
ENV["PATH"] = str(Path.home() / ".cargo" / "bin") + ":" + ENV.get("PATH", "")
STATE["rustc"] = run(["bash", "-lc", "rustc --version"], env=ENV).stdout.strip()

if REPO.exists():
    shutil.rmtree(REPO)
r = run(
    ["git", "clone", "--branch", BRANCH, "--depth", "80", REPO_URL, str(REPO)],
    timeout=1200,
)
if r.returncode != 0:
    fail("clone", f"git clone of {BRANCH} failed", r.stdout + r.stderr)
if EXPECTED_COMMIT:
    r = run(["git", "-C", str(REPO), "checkout", "--detach", EXPECTED_COMMIT], timeout=600)
    if r.returncode != 0:
        fail("clone", f"cannot check out {EXPECTED_COMMIT}", r.stdout + r.stderr)
STATE["commit"] = run(["git", "-C", str(REPO), "rev-parse", "HEAD"]).stdout.strip()
STATE["commit_subject"] = run(
    ["git", "-C", str(REPO), "log", "-1", "--format=%s"]
).stdout.strip()
log(f"commit {STATE['commit']} {STATE['commit_subject']}")

build_env = ENV.copy()
build_env.update(
    {
        "CARGO_PROFILE_RELEASE_DEBUG": "false",
        "CARGO_PROFILE_RELEASE_LTO": "false",
        "CARGO_PROFILE_RELEASE_CODEGEN_UNITS": "16",
        "CARGO_PROFILE_RELEASE_INCREMENTAL": "false",
        "CARGO_TARGET_DIR": "/tmp/ferrisres-target",
    }
)
t = time.time()
r = subprocess.run(
    ["cargo", "build", "--release", "--example", "sgemm_bench"],
    cwd=str(REPO),
    env=build_env,
    capture_output=True,
    text=True,
)
(LOG_DIR / "build.log").write_text(r.stdout + r.stderr)
log(f"build rc={r.returncode} in {time.time() - t:.0f}s")
if r.returncode != 0:
    fail("build", "cargo build failed", r.stdout + r.stderr)
BENCH = Path("/tmp/ferrisres-target/release/examples/sgemm_bench")
if not BENCH.exists():
    fail("build", f"expected example missing at {BENCH}")

t = time.time()
r = subprocess.run(
    [str(BENCH)],
    cwd=str(REPO),
    env=ENV,
    capture_output=True,
    text=True,
)
text = r.stdout + r.stderr
(LOG_DIR / "sgemm-bench.log").write_text(text)
log(f"bench rc={r.returncode} in {time.time() - t:.0f}s")
print(text, flush=True)
if r.returncode != 0:
    fail("bench", "sgemm_bench failed", text)

state = "ok"
results = []
for line in text.splitlines():
    match = re.match(r"RESULT kernel=(\S+) product=(\S+) shape=(\d+x\d+x\d+)", line)
    if match:
        fields = dict(part.split("=", 1) for part in line.split() if "=" in part)
        results.append(fields)
matches = [line for line in text.splitlines() if line.startswith("VERIFY")]
adapters = [line for line in text.splitlines() if line.startswith("adapter:")]
limits = [line for line in text.splitlines() if line.startswith("limits:")]
STATE.update(
    {
        "status": state,
        "mode": "sgemm-bench",
        "adapters": adapters,
        "limits": limits,
        "results": results,
        "verify_lines": matches,
        "elapsed_s": round(time.time() - T0, 1),
    }
)
SUMMARY.write_text(json.dumps(STATE, indent=2, sort_keys=True))
log(f"wrote {SUMMARY}")
