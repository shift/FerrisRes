#!/usr/bin/env python3
"""Bounded T4 smoke: train at seq_len 4096 after the memory fixes.

The production pretrain died *before step 1* at seq_len 4096 with
`wgpu error: Out of Memory`, while seq 1024 passed. The adapter is not the
cause: a T4 grants max_buffer=4292870144 and max_storage_buffer_binding=2147483644,
far more than the 512 MiB logits block. The trace showed two costs:

  * attention backward materialised full `[heads, seq, seq]` probs/ds blocks
    (1 GiB each at seq 4096) for every layer application;
  * both visits' activations were held at once, so the 512 MiB logits
    allocation after them exhausted a 16 GB card.

The branch chunks/reuses the attention scratch (64 MiB cap, one pair) and
enables visit checkpointing automatically for seq_len >= 2048 with >1 visit.
This kernel:

  1. clones `fix/wgpu-seq4096-buffer` at FERRISRES_COMMIT;
  2. builds the release binary;
  3. runs the GPU gates: `gpu_train_parity` and the head-chunked attention
     backward equality test;
  4. prints `devices --json` (adapter, max_buffer);
  5. generates a tiny harmless text corpus, tokenises it with the pinned 0.2.0
     tokenizer and runs `corpus build` (no secret-bearing dataset is attached);
  6. trains 3 steps, batch 1, seq_len 4096, f32, MTP + RiRoPE;
  7. logs the device limits from the trainer, loss, tok/s and peak GPU.

It fails the kernel on OOM or on zero loss lines, so the status is evidence.
A second attempt with FERRISRES_CHECKPOINT_VISITS=1 is kept as a fallback.
This is not the 5.5 h run and exports no checkpoint.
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
BRANCH = "fix/wgpu-seq4096-buffer"
FIX_COMMIT = os.environ.get("FERRISRES_COMMIT", "")
TOKENIZER_REL = "artifacts/frs-tokenizer-32k/0.2.0/tokenizer.json"
EXPECTED_TOKENIZER_SHA = (
    "1e92eeeb5e9caf4234752a51386ea5ad8d472a0a74e7e40e447cc7a8353e4424"
)
SEQ_LEN = int(os.environ.get("SEQ_LEN", "4096"))
STEPS = int(os.environ.get("STEPS", "3"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "1"))
VOCAB = 32768
TRAIN_TOKENS = STEPS * BATCH_SIZE * SEQ_LEN
MTP_WEIGHT = os.environ.get("MTP_WEIGHT", "0.5")
RIROPE_BLOCK = os.environ.get("RIROPE_BLOCK", "8")

WORK = Path("/kaggle/working")
REPO = WORK / "ferrisres-src"
LOG_DIR = WORK / "logs"
SUMMARY = WORK / "frs-oom-4096-summary.json"
BIN = WORK / "ferrisres"
DATA = WORK / "frs-oom-data"
T0 = time.time()
STATE = {
    "kernel": "ferrisres-oom-4096-smoke-v1",
    "branch": BRANCH,
    "config": {
        "seq_len": SEQ_LEN,
        "steps": STEPS,
        "batch_size": BATCH_SIZE,
        "vocab": VOCAB,
        "precision": "f32",
        "mtp_loss_weight": MTP_WEIGHT,
        "rirope_block_size": RIROPE_BLOCK,
    },
}
ANSI = re.compile(r"\x1b\[[0-9;]*m")
LOSS_RE = re.compile(r"step (\d+)/(\d+) loss=([0-9.eE+-]+)")
TIMING_RE = re.compile(
    r"step timing: total=([0-9.]+)ms fwd=([0-9.]+) bwd=([0-9.]+) "
    r"acc=([0-9.]+) adam=([0-9.]+) reset=([0-9.]+) "
    r"refresh=([0-9.]+) \(.*?\) ckpt=([0-9.]+)"
)
LIMITS_RE = re.compile(
    r"GPU limits: adapter max_buffer=(\d+) binding=(\d+) -> device max_buffer=(\d+) binding=(\d+)"
)
FIELDS = ["total", "fwd", "bwd", "acc", "adam", "reset", "refresh", "ckpt"]
ALLOC_RE = re.compile(r"gpu_alloc label=.*? bytes=(\d+)")


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def clean(text):
    return ANSI.sub("", text)


def write_state():
    tmp = SUMMARY.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(STATE, indent=2, sort_keys=True))
    tmp.replace(SUMMARY)


def run(cmd, **kw):
    log("$ " + " ".join(str(c) for c in cmd))
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def fail(stage, message, detail=""):
    STATE["status"] = "failed"
    STATE["failed_stage"] = stage
    STATE["failure"] = message
    if detail:
        STATE["failure_log_tail"] = detail[-8000:]
    write_state()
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


LOG_DIR.mkdir(parents=True, exist_ok=True)

# --- host: T4 + Vulkan userspace + Rust -----------------------------------

smi = run(["bash", "-lc", "nvidia-smi -L"]).stdout
log(smi.strip())
if "T4" not in smi:
    fail("host", f"no T4 in this session: {smi!r}")
STATE["gpus"] = [line for line in smi.splitlines() if line.strip()]
mem = run(["bash", "-lc", "nvidia-smi --query-gpu=memory.total,memory.used,memory.free --format=csv,noheader"]).stdout
log("gpu memory (total, used, free MiB): " + mem.strip())
STATE["gpu_memory_start"] = mem.strip().splitlines()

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
ENV["RUST_LOG"] = "info"
ENV["WGPU_BACKEND"] = "vulkan"
# Name every allocation so a pre-step OOM reports the buffer the T4 refused.
ENV["FERRISRES_ALLOC_TRACE"] = "1"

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
log(run(["bash", "-lc", "rustc --version && cargo --version"], env=ENV).stdout.strip())

# --- clone the branch, check out the exact commit -------------------------

if REPO.exists():
    shutil.rmtree(REPO)
r = run(
    ["git", "clone", "--branch", BRANCH, "--depth", "80", REPO_URL, str(REPO)],
    timeout=1200,
)
if r.returncode != 0:
    fail("clone", f"git clone of {BRANCH} failed", r.stdout + r.stderr)
if FIX_COMMIT:
    r = run(["git", "-C", str(REPO), "checkout", "--detach", FIX_COMMIT], timeout=600)
    if r.returncode != 0:
        fail("clone", f"cannot check out commit {FIX_COMMIT}", r.stdout + r.stderr)
head = run(["git", "-C", str(REPO), "rev-parse", "HEAD"]).stdout.strip()
STATE["commit"] = head
STATE["commit_subject"] = run(
    ["git", "-C", str(REPO), "log", "-1", "--format=%s"]
).stdout.strip()
log(f"commit {head} {STATE['commit_subject']}")

TOKENIZER = REPO / TOKENIZER_REL
if not TOKENIZER.exists():
    fail("tokenizer", f"missing tokenizer artefact {TOKENIZER}")
tokenizer_sha = sha256_file(TOKENIZER)
STATE["tokenizer_sha256"] = tokenizer_sha
if tokenizer_sha != EXPECTED_TOKENIZER_SHA:
    fail("tokenizer", f"tokenizer.json sha256 {tokenizer_sha} != {EXPECTED_TOKENIZER_SHA}")

# --- build ----------------------------------------------------------------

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
(LOG_DIR / "build.log").write_text(r.stdout + r.stderr)
log(f"build rc={r.returncode} in {time.time() - t:.0f}s")
if r.returncode != 0:
    fail("build", "cargo build failed", r.stdout + r.stderr)
built = Path("/tmp/ferrisres-target/release/ferrisres")
if not built.exists():
    fail("build", f"expected binary missing at {built}")
shutil.copy2(built, BIN)
BIN.chmod(0o755)

help_text = run([str(BIN), "train", "--help"], env=ENV).stdout
for flag in ("--mtp-loss-weight", "--rirope-block-size", "--precision", "--device",
             "--chat-template", "--tokens", "--data-format"):
    if flag not in help_text:
        fail("build", f"binary has no {flag} in `train --help`", help_text)

# --- GPU gates: train parity + head-chunked attention backward -------------

parity_env = {
    **build_env,
    **{k: ENV[k] for k in ("VK_ICD_FILENAMES", "VK_DRIVER_FILES", "WGPU_BACKEND", "RUST_LOG")},
}
r = run(
    ["cargo", "test", "--release", "--test", "gpu_train_parity", "--", "--ignored", "--nocapture"],
    cwd=str(REPO),
    env=parity_env,
    timeout=2400,
)
parity_text = clean(r.stdout + r.stderr)
(LOG_DIR / "parity.log").write_text(parity_text)
log(f"gpu_train_parity rc={r.returncode}")
print(parity_text[-3000:], flush=True)
STATE["parity_rc"] = r.returncode
if r.returncode != 0:
    fail("parity", "gpu_train_parity failed on the T4", parity_text)

r = run(
    [
        "cargo", "test", "--release", "--test", "gpu_train_ops",
        "attention_backward_head_chunks", "--", "--ignored", "--nocapture",
    ],
    cwd=str(REPO),
    env=parity_env,
    timeout=1800,
)
chunk_text = clean(r.stdout + r.stderr)
(LOG_DIR / "attention-chunks.log").write_text(chunk_text)
log(f"attention head-chunk parity rc={r.returncode}")
print(chunk_text[-3000:], flush=True)
STATE["attention_chunk_parity_rc"] = r.returncode
if r.returncode != 0:
    fail("parity", "head-chunked attention backward differs from full dispatch", chunk_text)

# --- adapter --------------------------------------------------------------

probe = run([str(BIN), "devices", "--json"], env=ENV)
try:
    text = clean(probe.stdout)
    devs = json.loads(text[text.find("["):])
except Exception as exc:
    fail("gpu", f"cannot parse `devices --json`: {exc}", probe.stdout + probe.stderr)
t4 = [d for d in devs if "T4" in d.get("name", "") and not d.get("software")]
vulkan_t4 = [d for d in t4 if str(d.get("backend", "")).lower() == "vulkan"]
if not vulkan_t4:
    fail("gpu", f"no Vulkan T4 adapter: {devs}")
usable = [d for d in devs if not d.get("software")]
ENV["WGPU_ADAPTER_INDEX"] = str(usable.index(vulkan_t4[0]))
STATE["adapter"] = vulkan_t4[0]
log(
    f"adapter WGPU_ADAPTER_INDEX={ENV['WGPU_ADAPTER_INDEX']}: "
    f"{vulkan_t4[0]['name']} max_buffer={vulkan_t4[0].get('max_buffer')} "
    f"dedicated_vram={vulkan_t4[0].get('dedicated_vram')}"
)

# --- tiny harmless corpus -------------------------------------------------

DATA.mkdir(parents=True, exist_ok=True)
corpus = DATA / "corpus.txt"
# Enough text for >= TRAIN_TOKENS at ~0.2 tokens/byte. No secrets, no dataset.
sentence = (
    "The training loop reads a token window, computes a forward pass, and "
    "updates the weights. A deterministic sampler makes the smoke repeatable. "
)
with corpus.open("w") as handle:
    for i in range(12000):
        handle.write(f"document {i:05d}: {sentence}{sentence}\n")
corpus_bytes = corpus.stat().st_size
log(f"generated corpus {corpus} ({corpus_bytes} bytes)")

plan_path = DATA / "plan.json"
plan = {
    "name": "frs-oom-4096-tiny",
    "version": "0.1.0",
    "seq_len": SEQ_LEN,
    "seed": 20261210,
    "tokenizer": {"kind": "bpe", "path": str(TOKENIZER)},
    "sources": [
        {
            "id": "frs-oom-4096-tiny",
            "kind": "local",
            "path": str(corpus),
            "licence": "CC0-1.0",
            "revision": "generated-in-kernel",
            "weight": 1.0,
        }
    ],
    "split": {"val": 0.0, "heldout": 0.0},
}
plan_path.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")

out_dir = DATA / "packed"
if out_dir.exists():
    shutil.rmtree(out_dir)
STARTED = time.time()
r = run(
    [str(BIN), "corpus", "build", "--plan", str(plan_path), "--out", str(out_dir)],
    cwd=str(REPO),
    env=ENV,
    timeout=1800,
)
(LOG_DIR / "corpus-build.log").write_text(r.stdout + r.stderr)
log(f"corpus build rc={r.returncode} in {time.time() - STARTED:.0f}s")
if r.returncode != 0:
    fail("data", "corpus build failed", r.stdout + r.stderr)
manifest = json.loads((out_dir / "manifest.json").read_text())
tokens = int(manifest["counts"]["tokens_by_split"].get("train") or 0)
STATE["corpus"] = {
    "bytes": corpus_bytes,
    "train_tokens": tokens,
    "counts": manifest["counts"],
    "secret_scan": manifest.get("secret_scan", {}),
}
log(f"corpus tokens: {tokens}")
if tokens < TRAIN_TOKENS:
    fail("data", f"need {TRAIN_TOKENS} train tokens, corpus has {tokens}", json.dumps(manifest))
train_path = out_dir / "shards" / "train-00000.bin"
if not train_path.exists():
    fail("data", "corpus build did not write the train shard")

# --- bounded training at 4096 ---------------------------------------------

BASE_CMD = [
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
    "--batch-size", str(BATCH_SIZE),
    "--learning-rate", "3e-4",
    "--tokens", str(TRAIN_TOKENS),
    "--seed", "42",
    "--checkpoint-every", "0",
    "--output", "/tmp/frs-oom-4096.ckpt",
    "--log-every", "1",
    "--device", "gpu",
    "--target-params", "111000000",
    "--mtp-loss-weight", MTP_WEIGHT,
    "--rirope-block-size", RIROPE_BLOCK,
]


def read_peak_rss_kb(pid):
    try:
        with open(f"/proc/{pid}/status") as handle:
            for line in handle:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1])
    except OSError:
        pass
    return 0


def read_gpu_mib():
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
        values = [int(v.strip()) for v in r.stdout.splitlines() if v.strip()]
        return max(values) if values else 0
    except Exception:
        return 0


def train_once(label, extra_env):
    env = ENV.copy()
    env.update(extra_env)
    cmd = list(BASE_CMD)
    if "--output" in cmd:
        cmd[cmd.index("--output") + 1] = f"/tmp/frs-oom-4096-{label}.ckpt"
    log(f"TRAIN[{label}] " + " ".join(cmd))
    losses, timings = [], []
    limits = None
    peak = {"rss_kb": 0, "gpu_mib": 0}
    proc_ref = [None]
    stop = threading.Event()
    started = time.time()

    def sampler():
        while not stop.is_set():
            proc = proc_ref[0]
            if proc is not None:
                peak["rss_kb"] = max(peak["rss_kb"], read_peak_rss_kb(proc.pid))
                peak["gpu_mib"] = max(peak["gpu_mib"], read_gpu_mib())
            stop.wait(1.0)

    sampler_thread = threading.Thread(target=sampler, daemon=True)
    sampler_thread.start()
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env
    )
    proc_ref[0] = proc
    log_path = LOG_DIR / f"train-{label}.log"
    allocs = 0
    alloc_bytes = 0
    tail = []
    with log_path.open("w") as lf:
        assert proc.stdout is not None
        for raw in proc.stdout:
            line = clean(raw.rstrip("\n"))
            lf.write(line + "\n")
            lf.flush()
            print(line, flush=True)
            tail.append(line)
            tail = tail[-200:]
            lm = LOSS_RE.search(line)
            if lm:
                losses.append({"step": int(lm.group(1)), "total": int(lm.group(2)),
                               "loss": float(lm.group(3))})
            tm = TIMING_RE.search(line)
            if tm:
                timings.append({k: float(v) for k, v in zip(FIELDS, tm.groups())})
            lm2 = LIMITS_RE.search(line)
            if lm2:
                limits = {
                    "adapter_max_buffer": int(lm2.group(1)),
                    "adapter_max_binding": int(lm2.group(2)),
                    "device_max_buffer": int(lm2.group(3)),
                    "device_max_binding": int(lm2.group(4)),
                }
            am = ALLOC_RE.search(line)
            if am:
                allocs += 1
                alloc_bytes += int(am.group(1))
    try:
        proc.wait(timeout=900)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=60)
    stop.set()
    sampler_thread.join(timeout=10)
    train_seconds = time.time() - started
    log(f"TRAIN[{label}] rc={proc.returncode} in {train_seconds:.0f}s, "
        f"{len(losses)} loss lines, peak GPU {peak['gpu_mib']} MiB")

    median_total = statistics.median(s["total"] for s in timings) if timings else None
    tokens_per_s = (
        (BATCH_SIZE * SEQ_LEN) / (median_total / 1000.0) if median_total else None
    )
    summary = {
        "label": label,
        "env": extra_env,
        "command": cmd,
        "returncode": proc.returncode,
        "device_limits": limits,
        "logits_bytes": SEQ_LEN * VOCAB * 4,
        "steps_logged": len(timings),
        "steps_with_loss": len(losses),
        "losses": losses,
        "loss_first": losses[0] if losses else None,
        "loss_last": losses[-1] if losses else None,
        "median_step_ms": round(median_total, 3) if median_total else None,
        "tokens_per_s": round(tokens_per_s, 2) if tokens_per_s else None,
        "train_seconds": round(train_seconds, 1),
        "peak_rss_mib": round(peak["rss_kb"] / 1024.0, 1) if peak["rss_kb"] else None,
        "peak_gpu_mib": peak["gpu_mib"] or None,
        "allocations_logged": allocs,
        "allocated_bytes_logged": alloc_bytes,
        "last_lines": tail[-60:],
        "log": str(log_path),
        "succeeded": proc.returncode == 0 and bool(losses),
    }
    STATE.setdefault("attempts", []).append(
        {k: v for k, v in summary.items() if k != "last_lines"}
    )
    write_state()
    return summary


def print_failure(label):
    log_path = LOG_DIR / f"train-{label}.log"
    text = log_path.read_text(errors="replace") if log_path.exists() else ""
    print(text[-8000:], flush=True)


baseline = train_once("baseline", {})
if not baseline["succeeded"]:
    print_failure("baseline")
    log("baseline OOM/failed; retrying with visit checkpointing")
    fallback = train_once("visit-checkpoint", {"FERRISRES_CHECKPOINT_VISITS": "1"})
    if not fallback["succeeded"]:
        print_failure("visit-checkpoint")
        STATE["status"] = "failed"
        STATE["failed_stage"] = "train"
        STATE["failure"] = "both baseline and visit-checkpoint failed at seq 4096"
        write_state()
        sys.exit(1)
    chosen = fallback
else:
    chosen = baseline

STATE["status"] = "ok"
STATE["chosen"] = chosen["label"]
STATE["train"] = chosen
STATE["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
STATE["wall_clock_seconds"] = round(time.time() - T0, 1)
write_state()
log(
    f"OK[{chosen['label']}]: {chosen['steps_with_loss']} loss lines, loss "
    f"{chosen['loss_first']['loss']} -> {chosen['loss_last']['loss']}, "
    f"{chosen['tokens_per_s']} tok/s, GPU {chosen['peak_gpu_mib']} MiB, "
    f"limits {chosen['device_limits']}"
)
log("This is a bounded smoke, not the 5.5 h run; no checkpoint was exported.")
