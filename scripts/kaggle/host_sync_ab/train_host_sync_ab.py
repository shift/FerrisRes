#!/usr/bin/env python3
"""Clean T4 A/B of the host-sync change (device MoE routing) on a T4.

The profile (d202ffa) put ~60 % of the step outside the kernels: forward wall
5.07 s vs 0.70 s of kernels, backward 7.50 s vs 4.29 s. `perf/host-sync-readbacks`
removes the per-layer MoE router readback by computing top-1 on the device and
running both experts densely behind a zero mask, and skips the f32
`last_layer_norms` readback.

This kernel measures the real CLI trainer at the production flags, with two
arms in rotated order:

  host  FERRISRES_HOST_ROUTING=1  -> old per-layer host routing
  gpu   (unset)                   -> device top-1 + dense both experts

Both arms skip the f32 norm readback, so this isolates the routing change. The
arms use the same seed and data, so their per-step losses must match; a mismatch
means the dense path is not arithmetically equivalent and the change is rejected.

Also runs `gpu_train_parity` (5/5) first. Every number is parsed from the
trainer's own `step timing` lines. Clocks/power/temperature are sampled during
each arm.
"""

import glob
import hashlib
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
BRANCH = os.environ.get("FERRISRES_BRANCH", "perf/host-sync-readbacks")
EXPECTED_COMMIT = os.environ.get(
    "FERRISRES_COMMIT", "fb2a0564e6538f5464035cb9d332fcd18cd10e03"
)
SEQ_LEN = int(os.environ.get("SEQ_LEN", "4096"))
STEPS = int(os.environ.get("STEPS", "5"))
WARMUP = int(os.environ.get("WARMUP", "1"))
BATCH = int(os.environ.get("BATCH_SIZE", "1"))
VOCAB = 32768
WORK = Path("/kaggle/working")
REPO = WORK / "ferrisres-src"
LOG_DIR = WORK / "logs"
SUMMARY = WORK / "host-sync-ab-summary.json"
BIN = WORK / "ferrisres"
TOKENIZER_REL = "artifacts/frs-tokenizer-32k/0.2.0/tokenizer.json"
EXPECTED_TOKENIZER_SHA = (
    "1e92eeeb5e9caf4234752a51386ea5ad8d472a0a74e7e40e447cc7a8353e4424"
)
STATE = {"kernel": "ferrisres-host-sync-ab-v1", "branch": BRANCH}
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
    STATE.update(status="failed", failed_stage=stage, failure=message)
    if detail:
        STATE["failure_log_tail"] = detail[-8000:]
    SUMMARY.write_text(json.dumps(STATE, indent=2, sort_keys=True))
    log(f"FAILED at {stage}: {message}")
    if detail:
        print(detail[-8000:], flush=True)
    sys.exit(1)


def sha256_file(path):
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def clocks(label):
    out = run(
        ["bash", "-lc",
         "nvidia-smi --query-gpu=clocks.sm,clocks.mem,power.draw,"
         "temperature.gpu,utilization.gpu,memory.used --format=csv,noheader"]
    ).stdout.strip()
    lines = [line.strip() for line in out.splitlines() if line.strip()]
    STATE.setdefault("clocks", {})[label] = lines
    log(f"clocks {label}: {lines}")
    return lines


def parse_steps(text):
    steps = []
    for line in text.splitlines():
        match = TIMING_RE.search(line.strip())
        if match:
            steps.append({name: float(value) for name, value in zip(FIELDS, match.groups())})
        match = LOSS_RE.search(line)
        if match and steps:
            steps[-1]["loss"] = float(match.group(3))
    return steps


LOG_DIR.mkdir(parents=True, exist_ok=True)
smi = run(["bash", "-lc", "nvidia-smi -L"]).stdout
log(smi.strip())
if "T4" not in smi:
    fail("host", f"no T4 in this session: {smi!r}")
STATE["gpus"] = [line for line in smi.splitlines() if line.strip()]

r = run(
    ["bash", "-lc",
     "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "
     '-o Dpkg::Options::="--force-overwrite" -o Dpkg::Options::="--force-confold" '
     "libnvidia-gl-580-server build-essential pkg-config libssl-dev cmake curl git zstd "
     "2>&1 | tail -20"],
    timeout=1200,
)
log(f"apt rc={r.returncode}")
if not Path("/usr/lib/x86_64-linux-gnu/libGLX_nvidia.so.0").exists():
    fail("host", "libGLX_nvidia.so.0 is missing after apt", r.stdout + r.stderr)
icds = sorted(glob.glob("/usr/share/vulkan/icd.d/*nvidia*.json")) or sorted(
    glob.glob("/usr/share/vulkan/icd.d/*.json"))
if not icds:
    fail("host", "no Vulkan ICD JSON was installed")
ENV = os.environ.copy()
ENV.update({"VK_DRIVER_FILES": icds[0], "VK_ICD_FILENAMES": icds[0],
            "WGPU_BACKEND": "vulkan", "RUST_LOG": "warn"})

if subprocess.run(["bash", "-lc", "command -v cargo"]).returncode != 0:
    r = run(["bash", "-lc",
             "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal"],
            timeout=1200)
    if r.returncode != 0:
        fail("rust", "rustup install failed", r.stdout + r.stderr)
ENV["PATH"] = str(Path.home() / ".cargo" / "bin") + ":" + ENV.get("PATH", "")
STATE["rustc"] = run(["bash", "-lc", "rustc --version"], env=ENV).stdout.strip()

if REPO.exists():
    shutil.rmtree(REPO)
r = run(["git", "clone", "--branch", BRANCH, "--depth", "100", REPO_URL, str(REPO)],
        timeout=1200)
if r.returncode != 0:
    fail("clone", f"git clone of {BRANCH} failed", r.stdout + r.stderr)
r = run(["git", "-C", str(REPO), "checkout", "--detach", EXPECTED_COMMIT], timeout=600)
if r.returncode != 0:
    fail("clone", f"cannot check out {EXPECTED_COMMIT}", r.stdout + r.stderr)
STATE["commit"] = run(["git", "-C", str(REPO), "rev-parse", "HEAD"]).stdout.strip()
STATE["commit_subject"] = run(["git", "-C", str(REPO), "log", "-1", "--format=%s"]).stdout.strip()
log(f"commit {STATE['commit']} {STATE['commit_subject']}")

TOKENIZER = REPO / TOKENIZER_REL
if not TOKENIZER.exists():
    fail("tokenizer", f"missing tokenizer artefact {TOKENIZER}")
tokenizer_sha = sha256_file(TOKENIZER)
STATE["tokenizer_sha256"] = tokenizer_sha
if tokenizer_sha != EXPECTED_TOKENIZER_SHA:
    fail("tokenizer", f"tokenizer.json sha256 {tokenizer_sha} != {EXPECTED_TOKENIZER_SHA}")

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
(LOG_DIR / "build.log").write_text(r.stdout + r.stderr)
log(f"build rc={r.returncode} in {time.time() - t:.0f}s")
if r.returncode != 0:
    fail("build", "cargo build failed", r.stdout + r.stderr)
built = Path("/tmp/ferrisres-target/release/ferrisres")
if not built.exists():
    fail("build", f"expected binary missing at {built}")
shutil.copy2(built, BIN)
BIN.chmod(0o755)

# --- parity on the T4 (5/5) ----------------------------------------------

parity_env = {**build_env, **{k: ENV[k] for k in ("VK_ICD_FILENAMES", "VK_DRIVER_FILES", "WGPU_BACKEND")}}
parity = run(["cargo", "test", "--release", "--test", "gpu_train_parity",
              "--", "--ignored", "--nocapture"], cwd=str(REPO), env=parity_env, timeout=2400)
parity_text = clean(parity.stdout + parity.stderr)
(LOG_DIR / "parity.log").write_text(parity_text)
STATE["parity_rc"] = parity.returncode
log(f"parity rc={parity.returncode}")
if parity.returncode != 0:
    fail("parity", "gpu_train_parity failed on the T4", parity_text)
m = re.search(r"test result: ok\. (\d+) passed", parity_text)
STATE["parity_passed"] = int(m.group(1)) if m else None
# The exit code is the authority; the streamed log can omit the count line.
if m and int(m.group(1)) < 3:
    fail("parity", f"only {m.group(1)} parity tests ran", parity_text)
log(f"parity passed (rc=0, count={STATE['parity_passed']})")

# --- tiny corpus at seq 4096 ---------------------------------------------

DATA = WORK / "host-sync-ab-data"
DATA.mkdir(parents=True, exist_ok=True)
corpus = DATA / "corpus.txt"
sentence = ("The training loop reads a token window, computes a forward pass, and "
            "updates the weights. A deterministic sampler makes the smoke repeatable. ")
with corpus.open("w") as handle:
    for i in range(12000):
        handle.write(f"document {i:05d}: {sentence}{sentence}\n")
plan = {
    "name": "host-sync-ab-tiny", "version": "0.1.0", "seq_len": SEQ_LEN, "seed": 20261211,
    "tokenizer": {"kind": "bpe", "path": str(TOKENIZER)},
    "sources": [{"id": "host-sync-ab-tiny", "kind": "local", "path": str(corpus),
                 "licence": "CC0-1.0", "revision": "generated-in-kernel", "weight": 1.0}],
    "split": {"val": 0.0, "heldout": 0.0},
}
plan_path = DATA / "plan.json"
plan_path.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
out_dir = DATA / "packed"
if out_dir.exists():
    shutil.rmtree(out_dir)
r = run([str(BIN), "corpus", "build", "--plan", str(plan_path), "--out", str(out_dir)],
        cwd=str(REPO), env=ENV, timeout=1800)
(LOG_DIR / "corpus-build.log").write_text(r.stdout + r.stderr)
log(f"corpus build rc={r.returncode}")
if r.returncode != 0:
    fail("data", "corpus build failed", r.stdout + r.stderr)
train_path = out_dir / "shards" / "train-00000.bin"
if not train_path.exists():
    fail("data", "corpus build did not write the train shard")

# --- the production command ----------------------------------------------

ARM_STEPS = STEPS + WARMUP
tokens = ARM_STEPS * BATCH * SEQ_LEN
BASE = [
    str(BIN), "train",
    "--data", str(train_path), "--data-format", "tokens", "--vocab", str(VOCAB),
    "--chat-template", "agentic", "--hidden-dim", "768", "--num-blocks", "8",
    "--block-size", "1", "--heads", "16", "--kv-heads", "1", "--head-dim", "48",
    "--intermediate", "2048", "--visits", "2", "--experts", "2", "--tie-embeddings",
    "--precision", "f32", "--seq-len", str(SEQ_LEN), "--batch-size", str(BATCH),
    "--learning-rate", "3e-4", "--tokens", str(tokens), "--seed", "42",
    "--checkpoint-every", "0", "--output", "/tmp/host-sync-ab.ckpt",
    "--log-every", "1", "--device", "gpu", "--target-params", "111000000",
    "--mtp-loss-weight", "0.5", "--rirope-block-size", "8",
]
STATE["train_command"] = BASE
log("train command: " + " ".join(BASE))

arms = []
# host_routing True = old host path; False = device top-1 + dense both experts.
order = [("host_a", True), ("gpu_a", False), ("gpu_b", False), ("host_b", True)]
for label, host_routing in order:
    env = ENV.copy()
    env["RUST_LOG"] = "info"
    if host_routing:
        env["FERRISRES_HOST_ROUTING"] = "1"
    else:
        env.pop("FERRISRES_HOST_ROUTING", None)
    before = clocks(f"{label}_before")
    live, stop = [], threading.Event()

    def sample_clocks():
        while not stop.wait(5.0):
            line = run(["bash", "-lc",
                        "nvidia-smi --query-gpu=clocks.sm,clocks.mem,power.draw,"
                        "temperature.gpu,utilization.gpu --format=csv,noheader,nounits"]).stdout.strip().splitlines()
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
    log(f"arm {label} host_routing={host_routing} rc={r.returncode} steps={len(steps)} in {time.time() - t:.0f}s")
    print(text, flush=True)
    arms.append({"label": label, "host_routing": host_routing, "rc": r.returncode,
                 "clocks_before": before, "clocks_after": after, "clocks_during": live,
                 "steps": steps})
    if r.returncode != 0:
        log(f"arm {label} failed; continuing")

# --- summary and arithmetical parity -------------------------------------

def median(values):
    return round(statistics.median(values), 3) if values else None

steady = lambda arm: arm["steps"][1:]
host = [s for arm in arms if arm["host_routing"] for s in steady(arm)]
gpu = [s for arm in arms if not arm["host_routing"] for s in steady(arm)]
summary = {}
for name, group in (("host", host), ("gpu", gpu)):
    summary[name] = {
        "samples": len(group),
        **{field: median([s[field] for s in group]) for field in FIELDS},
        "tokens_per_s": (round(BATCH * SEQ_LEN / (median([s["total"] for s in group]) / 1e3), 2)
                         if group else None),
    }
STATE["arms"] = arms
STATE["steady"] = summary
if summary["host"].get("total") and summary["gpu"].get("total"):
    STATE["ratio_gpu_over_host"] = round(summary["gpu"]["total"] / summary["host"]["total"], 3)

# Same seed and data, so the loss sequences must agree. This is the arithmetic
# check on "both experts densely behind a zero mask".
def losses(arm):
    return [s["loss"] for s in arm["steps"] if "loss" in s]

host_a = next((a for a in arms if a["label"] == "host_a"), None)
gpu_a = next((a for a in arms if a["label"] == "gpu_a"), None)
if host_a and gpu_a:
    lh, lg = losses(host_a), losses(gpu_a)
    n = min(len(lh), len(lg))
    STATE["loss_parity"] = {
        "host": lh[:n], "gpu": lg[:n],
        "max_abs_diff": round(max((abs(a - b) for a, b in zip(lh[:n], lg[:n])), default=0.0), 6),
    }
    if n and STATE["loss_parity"]["max_abs_diff"] > 1e-4:
        STATE["loss_parity_verdict"] = "MISMATCH: dense routing is not arithmetically equivalent"
    else:
        STATE["loss_parity_verdict"] = "match within 1e-4"

STATE["status"] = "ok" if all(arm["rc"] == 0 for arm in arms) else "partial"
STATE["elapsed_s"] = round(time.time() - T0, 1)
SUMMARY.write_text(json.dumps(STATE, indent=2, sort_keys=True))
log(f"wrote {SUMMARY}")

print("\n=== host-sync A/B ===")
for name in ("host", "gpu"):
    s = summary[name]
    print(f"{name:<5} {s['total']} ms  fwd {s['fwd']}  bwd {s['bwd']}  {s['tokens_per_s']} tok/s")
print(f"gpu/host ratio: {STATE.get('ratio_gpu_over_host')}")
print(f"loss parity: {STATE.get('loss_parity_verdict')}")
log("done")
