#!/usr/bin/env python3
"""Measure FerrisRes ternary GPU training: per-phase step breakdown.

Two short runs with the same config differ only in --ternary-refresh-every:

  * refresh_every=1  — the historical per-step host refresh (baseline shape)
  * refresh_every=10 — the new default (quantised copy lags, STE master still
                       receives every gradient)

Each run is stopped after PROFILE_STEPS logged optimizer steps, so no
checkpoint is written and the 1,039-step campaign checkpoint is never touched.
The result is a JSON file of medians, per-step series and the loss endpoints.

Every step logs the phase split added in this branch:

  total fwd readback ce bwd acc adam reset refresh (read quant upload, N tensors,
  bytes_read/bytes_written) ckpt
"""

import glob
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO_URL = "https://github.com/shift/ferrisres.git"
BRANCH = "perf/ternary-refresh"
WORK = Path("/kaggle/working")
REPO = WORK / "ferrisres-src"
LOG_DIR = WORK / "logs"
TOKENIZER_OUT = WORK / "tokenizer-32k"
SUMMARY = WORK / "perf-summary.json"
SEQ_LEN = 1024
# (refresh_every, quantise path, steps). The first is the historical shape;
# the last is the new default and runs long enough to report a loss trend over
# 60 optimizer steps. The middle one isolates refresh cadence from device
# quantisation.
CONFIGS = [(1, "host", 24), (10, "host", 12), (10, "device", 60)]

ANSI = re.compile(r"\x1b\[[0-9;]*m")
T0 = time.time()
STATE = {
    "kernel": "ferrisres-ternary-perf",
    "branch": BRANCH,
    "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "profile_steps": {f"{r}_{q}": n for r, q, n in CONFIGS},
    "seq_len": SEQ_LEN,
}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def write_state():
    tmp = SUMMARY.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(STATE, indent=2))
    tmp.replace(SUMMARY)


def run(cmd, **kw):
    log("$ " + " ".join(str(c) for c in cmd))
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def clean(text):
    return ANSI.sub("", text)


def fail(stage, message, log_text=""):
    STATE["status"] = "failed"
    STATE["failed_stage"] = stage
    STATE["failure"] = message
    if log_text:
        STATE["failure_log_tail"] = log_text[-8000:]
    write_state()
    log(f"FAILED at {stage}: {message}")
    if log_text:
        print(log_text[-8000:], flush=True)
    sys.exit(1)


# --- host: NVIDIA Vulkan userspace + Rust + build -------------------------

smi = run(["bash", "-lc", "nvidia-smi -L"]).stdout
log(smi.strip())
if "T4" not in smi:
    fail("host", f"no T4 in this session: {smi!r}")
STATE["gpus"] = [ln for ln in smi.splitlines() if ln.strip()]

r = run(
    [
        "bash",
        "-lc",
        "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "
        '-o Dpkg::Options::="--force-overwrite" -o Dpkg::Options::="--force-confold" '
        "libnvidia-gl-580-server build-essential pkg-config libssl-dev cmake curl git zstd 2>&1 | tail -20",
    ],
    timeout=900,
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
ENV["RUST_LOG"] = "info"
ENV["WGPU_BACKEND"] = "vulkan"
# One-shot split of the first backward into dA / dW / other. Only step 1 of
# each run takes this path; the steady-state medians exclude it.
ENV["FERRISRES_PROFILE_BWD_SPLIT"] = "1"

if not subprocess.run(["bash", "-lc", "command -v cargo"]).returncode == 0:
    r = run(
        ["bash", "-lc", "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal"],
        timeout=900,
    )
    if r.returncode != 0:
        fail("rust", "rustup install failed", r.stdout + r.stderr)
ENV["PATH"] = str(Path.home() / ".cargo" / "bin") + ":" + ENV.get("PATH", "")
log(run(["bash", "-lc", "rustc --version && cargo --version"], env=ENV).stdout.strip())

if not REPO.exists():
    r = run(["git", "clone", "--branch", BRANCH, "--depth", "1", REPO_URL, str(REPO)], timeout=900)
    if r.returncode != 0:
        fail("clone", "git clone failed", r.stdout + r.stderr)
head = run(["git", "-C", str(REPO), "rev-parse", "HEAD"]).stdout.strip()
STATE["commit"] = head
STATE["commit_subject"] = run(["git", "-C", str(REPO), "log", "-1", "--format=%s"]).stdout.strip()
log(f"commit {head} {STATE['commit_subject']}")

BIN = WORK / "ferrisres"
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
    ["cargo", "build", "--release", "--bin", "ferrisres"],
    cwd=str(REPO),
    env=build_env,
    capture_output=True,
    text=True,
)
LOG_DIR.mkdir(parents=True, exist_ok=True)
(LOG_DIR / "build.log").write_text(r.stdout + r.stderr)
log(f"build rc={r.returncode} in {time.time() - t:.0f}s")
if r.returncode != 0:
    fail("build", "cargo build failed", r.stdout + r.stderr)
built = Path("/tmp/ferrisres-target/release/ferrisres")
if not built.exists():
    fail("build", f"expected binary missing at {built}")
shutil.copy2(built, BIN)
BIN.chmod(0o755)
STATE["build_seconds"] = round(time.time() - T0, 1)

help_text = run([str(BIN), "train", "--help"], env=ENV).stdout
for flag in ("--ternary-refresh-every", "--precision", "--tokenizer"):
    if flag not in help_text:
        fail("build", f"binary has no {flag} in `train --help`", help_text)

probe = run([str(BIN), "devices", "--json"], env=ENV)
try:
    text = clean(probe.stdout)
    devs = json.loads(text[text.find("[") :])
except Exception as exc:
    fail("gpu", f"cannot parse `devices --json`: {exc}", probe.stdout + probe.stderr)
t4 = [d for d in devs if "T4" in d.get("name", "") and not d.get("software")]
vulkan_t4 = [d for d in t4 if str(d.get("backend", "")).lower() == "vulkan"]
if not vulkan_t4:
    fail("gpu", f"no Vulkan T4 adapter: {devs}")
usable = [d for d in devs if not d.get("software")]
ENV["WGPU_ADAPTER_INDEX"] = str(usable.index(vulkan_t4[0]))
STATE["adapter"] = vulkan_t4[0]
log(f"adapter WGPU_ADAPTER_INDEX={ENV['WGPU_ADAPTER_INDEX']}: {vulkan_t4[0]['name']}")

# --- data: corpus slice + a 32k tokenizer (vocabulary drives head cost) ----

corpora = sorted(glob.glob("/kaggle/input/**/corpus.txt", recursive=True))
if not corpora:
    fail("data", "no corpus.txt in /kaggle/input; attach sectionme/ferrisres-pile-60k")
CORPUS_SRC = Path(corpora[0])
with CORPUS_SRC.open("rb") as fh:
    text_bytes = fh.read(4_000_000)
TRAIN_CORPUS = WORK / "perf-corpus.txt"
TRAIN_CORPUS.write_bytes(text_bytes)
TOK = TOKENIZER_OUT / "tokenizer.json"
carried = sorted(glob.glob("/kaggle/input/**/tokenizer-32k/tokenizer.json", recursive=True))
if carried and not TOK.exists():
    log(f"carrying tokenizer from {carried[0]}")
    TOKENIZER_OUT.mkdir(parents=True, exist_ok=True)
    shutil.copy2(carried[0], TOK)
if not TOK.exists():
    sample = WORK / "tokenizer-sample.txt"
    sample.write_bytes(text_bytes[: 2_000_000])
    log("training a 32k tokenizer on a 2 MB sample")
    r = run(
        [
            str(BIN), "tokenizer", "train",
            "--corpus", str(sample),
            "--vocab", "32768",
            "--out", str(TOKENIZER_OUT),
            "--licence", "The Pile (see dataset card)",
        ],
        env=ENV,
        timeout=1800,
    )
    (LOG_DIR / "tokenizer.log").write_text(r.stdout + r.stderr)
    if r.returncode != 0 or not TOK.exists():
        fail("tokenizer", "tokenizer train failed", r.stdout + r.stderr)
STATE["tokenizer"] = str(TOK)

# --- the measurement -------------------------------------------------------

TIMING_RE = re.compile(
    r"step timing: total=([0-9.]+)ms fwd=([0-9.]+) readback=([0-9.]+) ce=([0-9.]+) "
    r"bwd=([0-9.]+) acc=([0-9.]+) adam=([0-9.]+) reset=([0-9.]+) refresh=([0-9.]+) "
    r"\(read=([0-9.]+) quant=([0-9.]+) upload=([0-9.]+), (\d+) tensors, "
    r"(\d+)/(\d+) B(?:, device=(true|false) (\d+) B)?\) ckpt=([0-9.]+)"
)
LOSS_RE = re.compile(r"step (\d+)/(\d+) loss=([0-9.eE+-]+)")
FIELDS = [
    "total", "fwd", "readback", "ce", "bwd", "acc", "adam", "reset", "refresh",
    "refresh_read", "refresh_quantise", "refresh_upload", "tensors", "bytes_read",
    "bytes_written", "device_flag", "device_bytes", "ckpt",
]


def median_of(series, key):
    values = [s[key] for s in series if key in s]
    return round(statistics.median(values), 3) if values else None


def profile_run(refresh_every, quantise, steps_limit):
    label = f"refresh{refresh_every}_{quantise}"
    out = Path(f"/tmp/perf_{label}.ckpt")
    cmd = [
        str(BIN), "train",
        "--data", str(TRAIN_CORPUS),
        "--data-format", "text",
        "--tokenizer", str(TOK),
        "--hidden-dim", "768",
        "--num-blocks", "2",
        "--block-size", "4",
        "--seq-len", str(SEQ_LEN),
        "--batch-size", "1",
        "--learning-rate", "3e-4",
        "--epochs", "1",
        "--seed", "42",
        "--checkpoint-every", "0",
        "--output", str(out),
        "--log-every", "1",
        "--device", "gpu",
        "--precision", "ternary",
        "--ternary-group-size", "64",
        "--ternary-refresh-every", str(refresh_every),
    ]
    if quantise == "host":
        cmd += ["--ternary-quantise", "host"]
    log(f"PROFILE {label}: " + " ".join(cmd))
    log_path = LOG_DIR / f"profile_{label}.log"
    series = []
    losses = []
    started = time.time()
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=ENV
    )
    with log_path.open("w") as lf:
        assert proc.stdout is not None
        for raw in proc.stdout:
            line = clean(raw.rstrip("\n"))
            lf.write(line + "\n")
            lf.flush()
            print(line, flush=True)
            lm = LOSS_RE.search(line)
            if lm:
                losses.append({"step": int(lm.group(1)), "loss": float(lm.group(3))})
            tm = TIMING_RE.search(line)
            if tm:
                values = list(tm.groups())
                rec = {}
                for key, value in zip(FIELDS, values):
                    if value is None:
                        continue
                    if key == "device_flag":
                        rec["used_device"] = value == "true"
                    elif key in ("tensors", "bytes_read", "bytes_written", "device_bytes"):
                        rec[key] = int(value)
                    else:
                        rec[key] = float(value)
                series.append(rec)
                if len(series) >= steps_limit:
                    log(f"{label}: reached {steps_limit} steps; stopping")
                    proc.terminate()
                    break
            if time.time() - started > 3600:
                proc.kill()
                fail("profile", f"{label}: exceeded 3600s before {steps_limit} steps")
    try:
        proc.wait(timeout=120)
    except subprocess.TimeoutExpired:
        proc.kill()

    # The first step includes one-time pipeline warm-up; report both.
    steady = series[1:] if len(series) > 1 else series
    by = {key: median_of(steady, key) for key in FIELDS}
    total_s = by["total"] / 1e3 if by["total"] else None
    return {
        "refresh_every": refresh_every,
        "quantise": quantise,
        "steps_measured": len(series),
        "seconds": round(time.time() - started, 1),
        "median_ms_steady": by,
        "s_per_step": round(total_s, 3) if total_s else None,
        "tokens_per_s": round(SEQ_LEN / total_s, 2) if total_s else None,
        "first_step_ms": series[0] if series else None,
        "loss_first": losses[0] if losses else None,
        "loss_last": losses[-1] if losses else None,
        "loss_decreased": bool(
            losses and losses[-1]["loss"] < losses[0]["loss"]
        ),
        "series": series,
        "log": str(log_path),
    }


STATE["runs"] = {}
for refresh_every, quantise, steps_limit in CONFIGS:
    STATE["runs"][f"{refresh_every}_{quantise}"] = profile_run(
        refresh_every, quantise, steps_limit
    )
    write_state()

base = STATE["runs"].get("1_host", {})
new = STATE["runs"].get("10_device", {})
host10 = STATE["runs"].get("10_host", {})
if base.get("s_per_step") and host10.get("s_per_step"):
    STATE["speedup_refresh_only"] = round(
        base["s_per_step"] / host10["s_per_step"], 3
    )
if base.get("s_per_step") and new.get("s_per_step"):
    STATE["speedup"] = round(base["s_per_step"] / new["s_per_step"], 3)
    share = {
        key: round(100.0 * (base["median_ms_steady"].get(key) or 0.0) / base["median_ms_steady"]["total"], 2)
        for key in ("fwd", "readback", "ce", "bwd", "acc", "adam", "reset", "refresh", "ckpt")
    }
    STATE["baseline_share_percent"] = share
STATE["status"] = "ok"
if not all(r.get("loss_decreased") for r in STATE["runs"].values()):
    STATE["status"] = "failed"
    STATE["failure"] = "loss did not decrease in one of the runs"
write_state()
log("PERF SUMMARY " + json.dumps({k: v for k, v in STATE.items() if k != "runs"}, indent=2))
log(f"total wall clock {time.time() - T0:.0f}s")
if STATE["status"] != "ok":
    sys.exit(1)
