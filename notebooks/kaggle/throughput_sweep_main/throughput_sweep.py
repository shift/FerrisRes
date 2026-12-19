#!/usr/bin/env python3
"""Measure FerrisRes T4 training throughput against batch size and precision.

One question decides whether the 45-hour quota buys a model or a rounding
error: how many tokens per second does this engine actually train on a T4,
and does it scale with batch?

The last measured numbers are 184 tok/s (dense, batch 1, seq 1024) and
34 tok/s (visits=2, experts=2, batch 4). Both are far below what the
hardware should do, so the shape of the curve matters more than any single
point: if tokens/s is flat in batch, the loop is launch-bound and a bigger
batch cannot help; if it scales, the long run should use the largest batch
that fits.

Each config runs for a wall-clock budget and is killed by deadline, so a
config that is 20x slower cannot stall the sweep. Every number printed here
is parsed from the trainer's own `step timing` lines; nothing is estimated.

The tree matters as much as the config. This kernel clones `main`
(`FERRISRES_BRANCH` overrides that) and records the commit it built, because
a tokens/s figure is true only of the commit that produced it. It is the
same script as `throughput_sweep`, which measures `perf/backward-sgemm`, a
branch that left `main` before the GPU training work landed there.
"""

import glob
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO_URL = "https://github.com/shift/ferrisres.git"
BRANCH = os.environ.get("FERRISRES_BRANCH", "main")
WORK = Path("/kaggle/working")
REPO = WORK / "ferrisres-src"
LOG_DIR = WORK / "logs"
SUMMARY = WORK / "sweep-summary.json"

SEQ_LEN = int(os.environ.get("SEQ_LEN", "512"))
STEPS = int(os.environ.get("STEPS", "4"))
CONFIG_BUDGET_SEC = float(os.environ.get("CONFIG_BUDGET_SEC", "200"))
# (precision, batch). Order is cheap first so a budget overrun still leaves
# the small batches measured.
CONFIGS = [
    ("ternary", 1),
    ("ternary", 2),
    ("ternary", 4),
    ("ternary", 8),
    ("ternary", 16),
    ("bf16", 4),
    ("f32", 4),
]

ANSI = re.compile(r"\x1b\[[0-9;]*m")
TIMING_RE = re.compile(r"step timing: total=([0-9.]+)ms")
LOSS_RE = re.compile(r"step (\d+)/(\d+) loss=([0-9.eE+-]+)")
T0 = time.time()
STATE = {"kernel": "ferrisres-throughput-sweep-main", "branch": BRANCH, "seq_len": SEQ_LEN}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def write_state():
    tmp = SUMMARY.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(STATE, indent=2))
    tmp.replace(SUMMARY)


def fail(stage, message, text=""):
    STATE.update(status="failed", failed_stage=stage, failure=message)
    write_state()
    log(f"FAILED at {stage}: {message}")
    if text:
        print(text[-8000:], flush=True)
    sys.exit(1)


def clean(text):
    return ANSI.sub("", text)


def run(cmd, **kw):
    log("$ " + " ".join(str(c) for c in cmd))
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


# --- host: NVIDIA Vulkan userspace, Rust, build ---------------------------

smi = run(["bash", "-lc", "nvidia-smi -L"]).stdout
log(smi.strip())
if "T4" not in smi:
    fail("host", f"no T4 in this session: {smi!r}")

r = run(
    ["bash", "-lc",
     "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "
     '-o Dpkg::Options::="--force-overwrite" -o Dpkg::Options::="--force-confold" '
     "libnvidia-gl-580-server build-essential pkg-config libssl-dev cmake curl git zstd 2>&1 | tail -20"],
    timeout=900,
)
log(f"apt rc={r.returncode}")
if not Path("/usr/lib/x86_64-linux-gnu/libGLX_nvidia.so.0").exists():
    fail("host", "libGLX_nvidia.so.0 is missing after apt", r.stdout + r.stderr)

icds = sorted(glob.glob("/usr/share/vulkan/icd.d/*nvidia*.json")) or sorted(
    glob.glob("/usr/share/vulkan/icd.d/*.json"))
if not icds:
    fail("host", "no Vulkan ICD JSON was installed")
ENV = os.environ.copy()
ENV["VK_DRIVER_FILES"] = icds[0]
ENV["VK_ICD_FILENAMES"] = icds[0]
ENV["RUST_LOG"] = "info"
ENV["WGPU_BACKEND"] = "vulkan"

if subprocess.run(["bash", "-lc", "command -v cargo"]).returncode != 0:
    r = run(["bash", "-lc",
             "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal"],
            timeout=900)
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
build_env.update({
    "CARGO_PROFILE_RELEASE_DEBUG": "false",
    "CARGO_PROFILE_RELEASE_LTO": "false",
    "CARGO_PROFILE_RELEASE_CODEGEN_UNITS": "16",
    "CARGO_PROFILE_RELEASE_INCREMENTAL": "false",
    "CARGO_TARGET_DIR": "/tmp/ferrisres-target",
})
t = time.time()
r = subprocess.run(["cargo", "build", "--release", "--bin", "ferrisres"],
                   cwd=str(REPO), env=build_env, capture_output=True, text=True)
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

probe = run([str(BIN), "devices", "--json"], env=ENV)
try:
    text = clean(probe.stdout)
    devs = json.loads(text[text.find("["):])
except Exception as exc:
    fail("gpu", f"cannot parse `devices --json`: {exc}", probe.stdout + probe.stderr)
usable = [d for d in devs if not d.get("software")]
vulkan_t4 = [d for d in usable if "T4" in d.get("name", "")
             and str(d.get("backend", "")).lower() == "vulkan"]
if not vulkan_t4:
    fail("gpu", f"no Vulkan T4 adapter: {devs}")
ENV["WGPU_ADAPTER_INDEX"] = str(usable.index(vulkan_t4[0]))
STATE["adapter"] = vulkan_t4[0]
log(f"adapter WGPU_ADAPTER_INDEX={ENV['WGPU_ADAPTER_INDEX']}: {vulkan_t4[0]['name']}")

# --- data and tokenizer ----------------------------------------------------

corpora = sorted(glob.glob("/kaggle/input/**/corpus.txt", recursive=True))
if not corpora:
    fail("data", "no corpus.txt in /kaggle/input; attach sectionme/ferrisres-pile-60k")
CORPUS_SRC = Path(corpora[0])
with CORPUS_SRC.open("rb") as fh:
    text_bytes = fh.read(4_000_000)
TRAIN_CORPUS = WORK / "sweep-corpus.txt"
TRAIN_CORPUS.write_bytes(text_bytes)

TOK = WORK / "tokenizer-32k" / "tokenizer.json"
carried = sorted(glob.glob("/kaggle/input/**/tokenizer-32k/tokenizer.json", recursive=True))
if carried and not TOK.exists():
    TOK.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(carried[0], TOK)
if not TOK.exists():
    sample = WORK / "tokenizer-sample.txt"
    sample.write_bytes(text_bytes[:2_000_000])
    log("training a 32k tokenizer on a 2 MB sample")
    r = run([str(BIN), "tokenizer", "train", "--corpus", str(sample),
             "--vocab", "32768", "--out", str(TOK.parent),
             "--licence", "The Pile (see dataset card)"], env=ENV, timeout=1800)
    (LOG_DIR / "tokenizer.log").write_text(r.stdout + r.stderr)
    if r.returncode != 0 or not TOK.exists():
        fail("tokenizer", "tokenizer train failed", r.stdout + r.stderr)


# --- the sweep -------------------------------------------------------------

def measure(precision, batch):
    """Run one config until STEPS logged steps or the per-config deadline."""
    label = f"{precision}_b{batch}_s{SEQ_LEN}"
    ckpt = Path(f"/tmp/sweep_{label}.ckpt")
    cmd = [
        str(BIN), "train",
        "--data", str(TRAIN_CORPUS),
        "--data-format", "text",
        "--tokenizer", str(TOK),
        "--hidden-dim", "768",
        "--num-blocks", "2",
        "--block-size", "4",
        "--seq-len", str(SEQ_LEN),
        "--batch-size", str(batch),
        "--learning-rate", "3e-4",
        "--epochs", "1",
        "--seed", "42",
        "--checkpoint-every", "0",
        "--output", str(ckpt),
        "--log-every", "1",
        "--device", "gpu",
        "--precision", precision,
        "--ternary-group-size", "64",
        "--ternary-refresh-every", "10",
        "--ternary-quantise", "device",
    ]
    log("$ " + " ".join(cmd))
    lines, done = [], threading.Event()

    def pump(stream):
        for raw in stream:
            txt = clean(raw)
            lines.append(txt)
            print(txt.rstrip(), flush=True)
        done.set()

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, env=ENV)
    th = threading.Thread(target=pump, args=(proc.stdout,), daemon=True)
    th.start()
    deadline = time.time() + CONFIG_BUDGET_SEC
    timed_out = False
    while time.time() < deadline:
        if done.is_set():
            break
        if len([1 for ln in lines if TIMING_RE.search(ln)]) >= STEPS:
            break
        time.sleep(1)
    if proc.poll() is None:
        timed_out = True
        proc.kill()
    proc.wait()
    th.join(timeout=5)

    times = [float(m.group(1)) for ln in lines for m in [TIMING_RE.search(ln)] if m]
    losses = [float(m.group(3)) for ln in lines for m in [LOSS_RE.search(ln)] if m]
    # Step 1 carries one-time setup in some builds; drop it when there is more
    # than one sample so the number describes steady state.
    steady = times[1:] if len(times) > 1 else times
    median_ms = statistics.median(steady) if steady else None
    return {
        "label": label,
        "precision": precision,
        "batch": batch,
        "seq_len": SEQ_LEN,
        "tokens_per_step": batch * SEQ_LEN,
        "steps_measured": len(times),
        "median_ms": round(median_ms, 1) if median_ms else None,
        "tokens_per_s": round(batch * SEQ_LEN * 1000.0 / median_ms, 2) if median_ms else None,
        "first_loss": losses[0] if losses else None,
        "last_loss": losses[-1] if losses else None,
        "timed_out": timed_out,
    }


STATE["configs"] = []
write_state()
for precision, batch in CONFIGS:
    result = measure(precision, batch)
    STATE["configs"].append(result)
    write_state()
    log(f"RESULT {result['label']}: {result['tokens_per_s']} tok/s "
        f"({result['median_ms']} ms/step, {result['steps_measured']} steps)")

good = [c for c in STATE["configs"] if c["tokens_per_s"]]
good.sort(key=lambda c: c["tokens_per_s"], reverse=True)
STATE["best"] = good[0] if good else None
STATE["worst"] = good[-1] if good else None
if good:
    STATE["best_over_worst"] = round(good[0]["tokens_per_s"] / good[-1]["tokens_per_s"], 2)
STATE["status"] = "ok"
STATE["wall_seconds"] = round(time.time() - T0, 1)
write_state()

print("\n=== throughput sweep ===")
for c in STATE["configs"]:
    rate = f"{c['tokens_per_s']:.2f} tok/s" if c["tokens_per_s"] else "no samples"
    print(f"{c['label']:<22} batch {c['batch']:>2}  {rate:>14}  "
          f"{c['median_ms'] or 0:>8.0f} ms/step  loss {c['first_loss']} -> {c['last_loss']}")
if good:
    print(f"\nbest {good[0]['label']} at {good[0]['tokens_per_s']:.2f} tok/s; "
          f"spread {STATE['best_over_worst']}x across measured configs")
    print(f"45 GPU-hours at the best measured rate = "
          f"{good[0]['tokens_per_s'] * 45 * 3600 / 1e6:.1f}M tokens")
