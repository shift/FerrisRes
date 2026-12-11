#!/usr/bin/env python3
"""Clean T4 A/B of the f32 SGEMM selection at the production step config.

Runs the real CLI trainer (not the benchmark example) at seq 4096, hidden 768,
8 blocks, visits 2, experts 2, heads 16 / kv 1 / head-dim 48, intermediate
2048, batch 1, f32, MTP 0.5 + RiRoPE 8 (the production pretrain's exact flags),
with default visit checkpointing. Four arms in rotated order off, on, on, off:
`FERRISRES_SGEMM_TUNED=0` keeps `sgemm4`; `=1` selects the generated tiles.

`nvidia-smi` clocks/power/temperature/utilization are recorded before and after
each arm so a clock or contention effect is visible in the result. One 1-step
`gpu_train_bench` profiling run follows to attribute the forward and backward
kernels.

The launcher must not start this while the production pretrain is running.
"""

import glob
import json
import os
import re
import shutil
import statistics
import threading
import subprocess
import sys
import time
from pathlib import Path

REPO_URL = "https://github.com/shift/ferrisres.git"
BRANCH = os.environ.get("FERRISRES_BRANCH", "perf/t4-f32-sgemm")
EXPECTED_COMMIT = os.environ.get("FERRISRES_COMMIT", "6067342")
SEQ_LEN = int(os.environ.get("SEQ_LEN", "4096"))
STEPS = int(os.environ.get("STEPS", "5"))
WARMUP = int(os.environ.get("WARMUP", "1"))
BATCH = int(os.environ.get("BATCH_SIZE", "1"))
VOCAB = 32768
MTP_WEIGHT = "0.5"
RIROPE_BLOCK = "8"
WORK = Path("/kaggle/working")
REPO = WORK / "ferrisres-src"
LOG_DIR = WORK / "logs"
SUMMARY = WORK / "clean-ab-summary.json"
BIN = WORK / "ferrisres"
TOKENIZER_REL = "artifacts/frs-tokenizer-32k/0.2.0/tokenizer.json"
EXPECTED_TOKENIZER_SHA = (
    "1e92eeeb5e9caf4234752a51386ea5ad8d472a0a74e7e40e447cc7a8353e4424"
)
STATE = {"kernel": "ferrisres-sgemm-clean-ab-v1", "branch": BRANCH}
T0 = time.time()
ANSI = re.compile(r"\x1b\[[0-9;]*m")
TIMING_RE = re.compile(
    r"step timing: total=([0-9.]+)ms fwd=([0-9.]+) bwd=([0-9.]+) acc=([0-9.]+) "
    r"adam=([0-9.]+) reset=([0-9.]+) refresh=([0-9.]+) \(.*?\) ckpt=([0-9.]+)"
)
LOSS_RE = re.compile(r"step (\d+)/(\d+) loss=([0-9.eE+-]+)")
FIELDS = ["total", "fwd", "bwd", "acc", "adam", "reset", "refresh", "ckpt"]


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def clean(text):
    return ANSI.sub("", text)


def run(cmd, **kw):
    log("$ " + " ".join(str(c) for c in cmd))
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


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


def sha256_file(path):
    import hashlib

    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def clocks(label):
    out = run(
        [
            "bash",
            "-lc",
            "nvidia-smi --query-gpu=clocks.sm,clocks.mem,power.draw,"
            "temperature.gpu,utilization.gpu,memory.used --format=csv,noheader",
        ]
    ).stdout.strip()
    lines = [line.strip() for line in out.splitlines() if line.strip()]
    STATE.setdefault("clocks", {})[label] = lines
    log(f"clocks {label}: {lines}")
    return lines


def parse_steps(text):
    steps = []
    for line in text.splitlines():
        line = line.strip()
        match = TIMING_RE.search(line)
        if match:
            steps.append({name: float(value) for name, value in zip(FIELDS, match.groups())})
        match = LOSS_RE.search(line)
        if match:
            if steps:
                steps[-1]["loss"] = float(match.group(3))
    return steps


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

TOKENIZER = REPO / TOKENIZER_REL
if not TOKENIZER.exists():
    fail("tokenizer", f"missing tokenizer artefact {TOKENIZER}")
tokenizer_sha = sha256_file(TOKENIZER)
STATE["tokenizer_sha256"] = tokenizer_sha
if tokenizer_sha != EXPECTED_TOKENIZER_SHA:
    fail("tokenizer", f"tokenizer.json sha256 {tokenizer_sha} != {EXPECTED_TOKENIZER_SHA}")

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
    ["cargo", "build", "--release", "--bin", "ferrisres", "--example", "gpu_train_bench"],
    cwd=str(REPO),
    env=build_env,
    capture_output=True,
    text=True,
)
(LOG_DIR / "build.log").write_text(r.stdout + r.stderr)
log(f"build rc={r.returncode} in {time.time() - t:.0f}s")
if r.returncode != 0:
    fail("build", "cargo build failed", r.stdout + r.stderr)
BUILT = Path("/tmp/ferrisres-target/release/ferrisres")
BENCH = Path("/tmp/ferrisres-target/release/examples/gpu_train_bench")
for path in (BUILT, BENCH):
    if not path.exists():
        fail("build", f"expected binary missing at {path}")
shutil.copy2(BUILT, BIN)
BIN.chmod(0o755)

# --- tiny corpus at seq 4096 ---------------------------------------------

DATA = WORK / "clean-ab-data"
DATA.mkdir(parents=True, exist_ok=True)
corpus = DATA / "corpus.txt"
sentence = (
    "The training loop reads a token window, computes a forward pass, and "
    "updates the weights. A deterministic sampler makes the smoke repeatable. "
)
with corpus.open("w") as handle:
    for i in range(12000):
        handle.write(f"document {i:05d}: {sentence}{sentence}\n")
plan = {
    "name": "clean-ab-tiny",
    "version": "0.1.0",
    "seq_len": SEQ_LEN,
    "seed": 20261211,
    "tokenizer": {"kind": "bpe", "path": str(TOKENIZER)},
    "sources": [
        {
            "id": "clean-ab-tiny",
            "kind": "local",
            "path": str(corpus),
            "licence": "CC0-1.0",
            "revision": "generated-in-kernel",
            "weight": 1.0,
        }
    ],
    "split": {"val": 0.0, "heldout": 0.0},
}
plan_path = DATA / "plan.json"
plan_path.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
out_dir = DATA / "packed"
if out_dir.exists():
    shutil.rmtree(out_dir)
r = run(
    [str(BIN), "corpus", "build", "--plan", str(plan_path), "--out", str(out_dir)],
    cwd=str(REPO),
    env=ENV,
    timeout=1800,
)
(LOG_DIR / "corpus-build.log").write_text(r.stdout + r.stderr)
log(f"corpus build rc={r.returncode}")
if r.returncode != 0:
    fail("data", "corpus build failed", r.stdout + r.stderr)
train_path = out_dir / "shards" / "train-00000.bin"
if not train_path.exists():
    fail("data", "corpus build did not write the train shard")

# --- the production command, with a 7-step token bound --------------------

ARM_STEPS = STEPS + WARMUP
tokens = ARM_STEPS * BATCH * SEQ_LEN
BASE = [
    str(BIN), "train",
    "--data", str(train_path),
    "--data-format", "tokens",
    "--vocab", str(VOCAB),
    "--chat-template", "agentic",
    "--hidden-dim", "768",
    "--num-blocks", "8",
    "--block-size", "1",
    "--heads", "16",
    "--kv-heads", "1",
    "--head-dim", "48",
    "--intermediate", "2048",
    "--visits", "2",
    "--experts", "2",
    "--tie-embeddings",
    "--precision", "f32",
    "--seq-len", str(SEQ_LEN),
    "--batch-size", str(BATCH),
    "--learning-rate", "3e-4",
    "--tokens", str(tokens),
    "--seed", "42",
    "--checkpoint-every", "0",
    "--output", f"/tmp/clean-ab.ckpt",
    "--log-every", "1",
    "--device", "gpu",
    "--target-params", "111000000",
    "--mtp-loss-weight", MTP_WEIGHT,
    "--rirope-block-size", RIROPE_BLOCK,
]
STATE["train_command"] = BASE
log("train command: " + " ".join(BASE))

arms = []
order = [("off_a", False), ("on_a", True), ("on_b", True), ("off_b", False)]
for label, tuned in order:
    env = ENV.copy()
    env["FERRISRES_SGEMM_TUNED"] = "1" if tuned else "0"
    # The CLI logs `step timing` at INFO; without this the arms run but leave no
    # per-step numbers.
    env["RUST_LOG"] = "info"
    before = clocks(f"{label}_before")
    live = []
    stop = threading.Event()

    def sample_clocks():
        while not stop.wait(5.0):
            line = run(
                [
                    "bash",
                    "-lc",
                    "nvidia-smi --query-gpu=clocks.sm,clocks.mem,power.draw,"
                    "temperature.gpu,utilization.gpu --format=csv,noheader,nounits",
                ]
            ).stdout.strip().splitlines()
            if line:
                live.append(line[0].strip())
                log(f"during {label}: {line[0].strip()}")

    sampler = threading.Thread(target=sample_clocks, daemon=True)
    sampler.start()
    t = time.time()
    r = subprocess.run(BASE, cwd=str(REPO), env=env, capture_output=True, text=True)
    stop.set()
    sampler.join(timeout=10)
    text = clean(r.stdout + r.stderr)
    (LOG_DIR / f"{label}.log").write_text(text)
    after = clocks(f"{label}_after")
    steps = parse_steps(text)
    log(f"arm {label} tuned={tuned} rc={r.returncode} steps={len(steps)} in {time.time() - t:.0f}s")
    print(text, flush=True)
    arms.append(
        {
            "label": label,
            "tuned": tuned,
            "rc": r.returncode,
            "clocks_before": before,
            "clocks_after": after,
            "clocks_during": live,
            "visit_checkpointing": [
                line for line in text.splitlines() if "visit_checkpointing" in line
            ],
            "selection": [
                line for line in text.splitlines() if line.startswith("sgemm selection:")
            ],
            "steps": steps,
        }
    )
    if r.returncode != 0:
        log(f"arm {label} failed; continuing so the other arm is still measured")


def median(values):
    return round(statistics.median(values), 3) if values else None


# Steady = all but the first logged step of each arm (init/alloc effects).
steady = [s for arm in arms for s in arm["steps"][1:]]
on = [s for arm in arms if arm["tuned"] for s in arm["steps"][1:]]
off = [s for arm in arms if not arm["tuned"] for s in arm["steps"][1:]]
summary = {}
for name, group in (("off", off), ("on", on)):
    summary[name] = {
        "samples": len(group),
        **{field: median([s[field] for s in group]) for field in FIELDS},
        "tokens_per_s": (
            round(BATCH * SEQ_LEN / (median([s["total"] for s in group]) / 1e3), 2)
            if group
            else None
        ),
    }
STATE["arms"] = arms
STATE["steady"] = summary
if summary.get("off", {}).get("total") and summary.get("on", {}).get("total"):
    STATE["ratio_on_over_off"] = round(
        summary["on"]["total"] / summary["off"]["total"], 3
    )

# --- one profiling step: what dominates fwd/bwd ---------------------------

prof = []
for label, tuned in (("profile_off", False), ("profile_on", True)):
    env = ENV.copy()
    env["FERRISRES_SGEMM_TUNED"] = "1" if tuned else "0"
    env["FERRISRES_KERNEL_PROFILE"] = "1"
    env["RUST_LOG"] = "info"
    env.update(
        {
            "FERRISRES_BENCH_STEPS": "1",
            "FERRISRES_BENCH_WARMUP": "0",
            "FERRISRES_BENCH_SEQ": str(SEQ_LEN),
        }
    )
    r = subprocess.run([str(BENCH)], cwd=str(REPO), env=env, capture_output=True, text=True)
    text = clean(r.stdout + r.stderr)
    (LOG_DIR / f"{label}.log").write_text(text)
    log(f"{label} rc={r.returncode}")
    print(text, flush=True)
    prof.append({"label": label, "tuned": tuned, "rc": r.returncode, "log": text})
STATE["profiles"] = [
    {"label": p["label"], "tuned": p["tuned"], "rc": p["rc"]} for p in prof
]

STATE["status"] = "ok" if all(arm["rc"] == 0 for arm in arms) else "partial"
STATE["elapsed_s"] = round(time.time() - T0, 1)
SUMMARY.write_text(json.dumps(STATE, indent=2, sort_keys=True))
log(f"wrote {SUMMARY}")
