#!/usr/bin/env python3
"""Bounded T4 smoke: the 111M step at seq 4096, tuned GEMM off and on.

Builds `examples/gpu_train_bench` from `perf/t4-f32-sgemm` and runs the real
forward/backward/optimizer path on synthetic tokens (kernel cost does not
depend on token values), twice in one session:

  * `FERRISRES_SGEMM_TUNED=0` — the current `sgemm4` kernel for every product.
  * `FERRISRES_SGEMM_TUNED=1` — the tuned kernel selected by shape.

Both runs are 3 measured steps plus 1 warm-up at seq 4096, batch 1, the
documented 111M shape, so the difference is the GEMM path and nothing else. A
separate 1-step profiled run of each prints per-kernel GPU time and GFLOP/s.

This is not a training run: no checkpoint is written and no corpus is used.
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
STEPS = int(os.environ.get("STEPS", "3"))
WARMUP = int(os.environ.get("WARMUP", "1"))
SEQ = int(os.environ.get("SEQ_LEN", "4096"))
WORK = Path("/kaggle/working")
REPO = WORK / "ferrisres-src"
LOG_DIR = WORK / "logs"
SUMMARY = WORK / "sgemm-smoke-summary.json"
STATE = {"kernel": "ferrisres-sgemm-t4-smoke-v1", "branch": BRANCH}
T0 = time.time()
ANSI = re.compile(r"\x1b\[[0-9;]*m")
STEP_RE = re.compile(r"^step (\d+): (.*)$")
MEAN_RE = re.compile(r"^mean over (\d+) steps: (.*)$")
TOKENS_RE = re.compile(r"^tokens/s: ([0-9.]+)$")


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


def clean(text):
    return ANSI.sub("", text)


def run(cmd, **kw):
    log("$ " + " ".join(str(c) for c in cmd))
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def fields(line):
    return {k: v for k, v in (part.split("=", 1) for part in line.split() if "=" in part)}


LOG_DIR.mkdir(parents=True, exist_ok=True)

smi = run(["bash", "-lc", "nvidia-smi -L"]).stdout
log(smi.strip())
if "T4" not in smi:
    fail("host", f"no T4 in this session: {smi!r}")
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
    ["cargo", "build", "--release", "--example", "gpu_train_bench"],
    cwd=str(REPO),
    env=build_env,
    capture_output=True,
    text=True,
)
(LOG_DIR / "build.log").write_text(r.stdout + r.stderr)
log(f"build rc={r.returncode} in {time.time() - t:.0f}s")
if r.returncode != 0:
    fail("build", "cargo build failed", r.stdout + r.stderr)
BENCH = Path("/tmp/ferrisres-target/release/examples/gpu_train_bench")
if not BENCH.exists():
    fail("build", f"expected example missing at {BENCH}")


def interpret(label, text):
    steps = []
    mean = None
    tokens = None
    for line in text.splitlines():
        line = line.strip()
        match = STEP_RE.match(line)
        if match:
            steps.append({"step": int(match.group(1)), **fields(match.group(2))})
        match = MEAN_RE.match(line)
        if match:
            mean = {"steps": int(match.group(1)), **fields(match.group(2))}
        match = TOKENS_RE.match(line)
        if match:
            tokens = float(match.group(1))
    return {"label": label, "steps": steps, "mean": mean, "tokens_per_s": tokens}


def run_bench(label, tuned, steps, warmup, profile=False):
    env = ENV.copy()
    env.update(
        {
            "FERRISRES_BENCH_STEPS": str(steps),
            "FERRISRES_BENCH_WARMUP": str(warmup),
            "FERRISRES_BENCH_SEQ": str(SEQ),
            "FERRISRES_BENCH_JSON": str(WORK / f"{label}.json"),
            "FERRISRES_SGEMM_TUNED": "1" if tuned else "0",
        }
    )
    if profile:
        env["FERRISRES_KERNEL_PROFILE"] = "1"
    t = time.time()
    r = subprocess.run(
        [str(BENCH)], cwd=str(REPO), env=env, capture_output=True, text=True
    )
    text = clean(r.stdout + r.stderr)
    (LOG_DIR / f"{label}.log").write_text(text)
    log(f"{label} rc={r.returncode} in {time.time() - t:.0f}s")
    print(text, flush=True)
    if r.returncode != 0:
        fail(label, f"{label} failed", text)
    lim = [line for line in text.splitlines() if "GPU limits:" in line or line.startswith("adapter:")]
    return interpret(label, text), lim


summary = {}
for label, tuned in (("baseline_sgemm4", False), ("tuned", True)):
    parsed, lim = run_bench(label, tuned, STEPS, WARMUP)
    summary[label] = parsed
    summary.setdefault("adapter", lim)

for label, tuned in (("baseline_sgemm4_profile", False), ("tuned_profile", True)):
    parsed, lim = run_bench(label, tuned, 1, 0, profile=True)
    summary[label] = parsed
    summary.setdefault("adapter", lim)

STATE.update(
    {
        "status": "ok",
        "mode": "sgemm-smoke",
        "seq_len": SEQ,
        "steps": STEPS,
        "warmup": WARMUP,
        "runs": summary,
        "elapsed_s": round(time.time() - T0, 1),
    }
)
SUMMARY.write_text(json.dumps(STATE, indent=2, sort_keys=True))
log(f"wrote {SUMMARY}")
