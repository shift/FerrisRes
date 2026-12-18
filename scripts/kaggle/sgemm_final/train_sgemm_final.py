#!/usr/bin/env python3
"""Measure an f16 `coop_mat16x16<f16>` GEMM on a Tesla T4.

Builds `examples/coop_bench` from `perf/t4-f32-sgemm`, queries
`adapter.cooperative_matrix_properties()`, enables
`EXPERIMENTAL_COOPERATIVE_MATRIX` with the unsafe experimental token, and runs
the two model GEMM shapes (4096×768×2048 and 4096×2048×768) with f16 inputs,
f32 accumulate and f32 output. The same run times the f32 `sgemm4` path on the
same device and checks the cooperative-matrix output against it.

If the driver or Naga rejects the kernel, the script prints the exact error and
the kernel still succeeds with a status of `rejected`; that is a valid negative,
not a fake fallback.

No training run is started.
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
SUMMARY = WORK / "coop-bench-summary.json"
STATE = {"kernel": "ferrisres-coop-f16-t4-bench-v1", "branch": BRANCH}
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
STATE["driver"] = run(
    ["bash", "-lc", "nvidia-smi --query-gpu=driver_version --format=csv,noheader"]
).stdout.strip()

r = run(
    [
        "bash",
        "-lc",
        "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "
        '-o Dpkg::Options::="--force-overwrite" -o Dpkg::Options::="--force-confold" '
        "libnvidia-gl-580-server build-essential pkg-config libssl-dev cmake curl git zstd python3 "
        "vulkan-tools 2>&1 | tail -20",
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
ENV["RUST_LOG"] = "wgpu_hal::vulkan::adapter=debug,warn"
ENV["COOP_BENCH_REPS"] = os.environ.get("COOP_BENCH_REPS", "30")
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
    [
        "cargo",
        "build",
        "--release",
        "--example",
        "coop_bench",
        "--example",
        "gpu_train_bench",
    ],
    cwd=str(REPO),
    env=build_env,
    capture_output=True,
    text=True,
)
(LOG_DIR / "build.log").write_text(r.stdout + r.stderr)
log(f"build rc={r.returncode} in {time.time() - t:.0f}s")
if r.returncode != 0:
    fail("build", "cargo build failed", r.stdout + r.stderr)
BENCH = Path("/tmp/ferrisres-target/release/examples/coop_bench")
TRAIN = Path("/tmp/ferrisres-target/release/examples/gpu_train_bench")
for path in (BENCH, TRAIN):
    if not path.exists():
        fail("build", f"expected example missing at {path}")

t = time.time()
r = subprocess.run([str(BENCH)], cwd=str(REPO), env=ENV, capture_output=True, text=True)
text = r.stdout + r.stderr
(LOG_DIR / "coop-bench.log").write_text(text)
log(f"coop bench rc={r.returncode} in {time.time() - t:.0f}s")
print(text, flush=True)
if r.returncode != 0:
    fail("coop-bench", "coop_bench failed", text)

results = [line for line in text.splitlines() if line.startswith("RESULT")]
ratios = [line for line in text.splitlines() if line.startswith("RATIO")]
verify = [line for line in text.splitlines() if line.startswith("VERIFY")]
props = [line for line in text.splitlines() if line.startswith("  m=")]
adapter = [line for line in text.splitlines() if line.startswith("adapter:")]
rejected = [line for line in text.splitlines() if "REJECTED" in line or "NO 16x16x16" in line]
STATE.update(
    {
        "status": "rejected" if rejected and not results else "ok",
        "adapters": adapter,
        "cooperative_matrix_configs": props,
        "results": results,
        "ratios": ratios,
        "verify": verify,
        "rejection": rejected,
        "elapsed_s": round(time.time() - T0, 1),
    }
)

# --- f32 end-to-end A/B at seq 4096 ---------------------------------------
# The f32 path remains the training default; this measures it with the tuned
# tiles off and on in the same session as the cooperative-matrix number.

SEQ = int(os.environ.get("SEQ_LEN", "4096"))
STEPS = int(os.environ.get("STEPS", "2"))
WARMUP = int(os.environ.get("WARMUP", "1"))
STEP_RE = re.compile(r"^step (\d+): (.*)$")
MEAN_RE = re.compile(r"^mean over (\d+) steps: (.*)$")
TOKENS_RE = re.compile(r"^tokens/s: ([0-9.]+)$")


def fields(line):
    return {k: v for k, v in (part.split("=", 1) for part in line.split() if "=" in part)}


def parse_e2e(text):
    steps = []
    mean = None
    tokens = None
    selection = [line for line in text.splitlines() if line.startswith("sgemm selection:")]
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
    return {"steps": steps, "mean": mean, "tokens_per_s": tokens, "selection": selection}


e2e = {}
runs = [
    ("baseline_sgemm4", False, {}),
    ("tuned_r8c8", True, {}),
    ("tuned_nn_r8c8_tn_r8c4", True, {"FERRISRES_SGEMM_TN": "r8c4k32"}),
]
for label, tuned, extra in runs:
    env = ENV.copy()
    env.update(
        {
            "FERRISRES_BENCH_STEPS": str(STEPS),
            "FERRISRES_BENCH_WARMUP": str(WARMUP),
            "FERRISRES_BENCH_SEQ": str(SEQ),
            "FERRISRES_BENCH_JSON": str(WORK / f"e2e-{label}.json"),
            "FERRISRES_SGEMM_TUNED": "1" if tuned else "0",
            "RUST_LOG": "warn",
        }
    )
    env.update(extra)
    t = time.time()
    r = subprocess.run([str(TRAIN)], cwd=str(REPO), env=env, capture_output=True, text=True)
    run_text = r.stdout + r.stderr
    (LOG_DIR / f"e2e-{label}.log").write_text(run_text)
    log(f"e2e {label} rc={r.returncode} in {time.time() - t:.0f}s")
    print(run_text, flush=True)
    e2e[label] = {"rc": r.returncode, **parse_e2e(run_text)}
STATE["e2e_seq"] = SEQ
STATE["e2e_steps"] = STEPS
STATE["e2e"] = e2e
SUMMARY.write_text(json.dumps(STATE, indent=2, sort_keys=True))
log(f"wrote {SUMMARY}")
