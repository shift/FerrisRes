#!/usr/bin/env python3
"""First honest end-to-end training of the 111M looped ternary MoE on one T4.

Target: 5,000,000 tokens over the packed 208M-token corpus shard, in one or
more Kaggle sessions. The kernel is resumable: it seeds /kaggle/working from the
previous kernel's checkpoint, records the step it resumed from, and stops after
the next periodic checkpoint when it reaches the token target or the session
budget. Every number in the summary is parsed from the trainer's own log or
from the checkpoint header; nothing is estimated.

The summary builder is a pure function and `--self-test` exercises it on
fixture log lines before any GPU work. That is the regression guard for the
`round(s / v)` "ERROR after measurement" bug: a summary that throws after a
session of training must not happen again.
"""

import glob
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO_URL = "https://github.com/shift/ferrisres"
BRANCH = "int/looped-perf"
# The exact commit this kernel trains. The clone is refused if HEAD differs.
EXPECTED_COMMIT = os.environ.get("FERRISRES_COMMIT", "62b3f67da5c555a54aff4f0ab383ff076dad25a0")

WORK = Path("/kaggle/working")
REPO = WORK / "ferrisres-src"
LOG_DIR = WORK / "logs"
CKPT = WORK / "looped-moe-111m-5m.ckpt"
LOSS_CSV = WORK / "loss.csv"
SUMMARY = WORK / "summary.json"
RUN_STATE = WORK / "run-state.json"
SELF_TEST = "--self-test" in sys.argv

TARGET_TOKENS = int(os.environ.get("TARGET_TOKENS", "5000000"))
SEQ_LEN = int(os.environ.get("SEQ_LEN", "1024"))
LEARNING_RATE = "3e-4"
SEED = "42"
CHECKPOINT_EVERY = int(os.environ.get("CHECKPOINT_EVERY", "250"))
LOG_EVERY = int(os.environ.get("LOG_EVERY", "10"))
# Training gets what is left of the session after setup, capped here. The
# serving limit is 12 h; leave >1 h for a 250-step checkpoint wait plus export.
RUN_BUDGET_SEC = float(os.environ.get("RUN_BUDGET_SEC", str(10 * 3600)))
HARD_STOP_SEC = float(os.environ.get("HARD_STOP_SEC", str(11 * 3600 + 20 * 60)))
PROBE_SECONDS = float(os.environ.get("PROBE_SECONDS", "900"))
# When the token target or the budget asks us to stop, wait at most this long
# for a periodic checkpoint, then stop on the last one that exists.
CHECKPOINT_WAIT_SEC = float(os.environ.get("CHECKPOINT_WAIT_SEC", "1800"))

ANSI = re.compile(r"\x1b\[[0-9;]*m")
T0 = time.time()
STATE = {
    "kernel": "ferrisres-looped-moe-111m-5m",
    "branch": BRANCH,
    "expected_commit": EXPECTED_COMMIT,
    "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "target_tokens": TARGET_TOKENS,
    "seq_len": SEQ_LEN,
}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def clean(text):
    return ANSI.sub("", text)


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def write_state():
    write_json(SUMMARY, STATE)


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


# ---------------------------------------------------------------------------
# Summary: pure functions, exercised by --self-test before the GPU run.
# ---------------------------------------------------------------------------

LOSS_RE = re.compile(r"step (\d+)/(\d+) loss=([0-9.eE+-]+)")
TIMING_RE = re.compile(
    r"step timing: total=([0-9.]+)ms fwd=([0-9.]+) (?:readback=([0-9.]+) ce=([0-9.]+) )?"
    r"bwd=([0-9.]+) acc=([0-9.]+) adam=([0-9.]+) reset=([0-9.]+) refresh=([0-9.]+)"
    r"(?: \([^)]*\))? ckpt=([0-9.]+)"
)
PARAMS_RE = re.compile(r"^parameters: (\d+) ")
CKPT_RE = re.compile(r"Checkpoint saved: step=(\d+) path=(.+)$")
RESUME_RE = re.compile(r"Resuming .* at step (\d+)")
LAYER_RE = re.compile(
    r"ternary layer: step=(\d+) layer=(\d+) zero_fraction=([0-9.]+) output_norm=([0-9.]+)"
)
TIMING_FIELDS = ["total", "fwd", "readback", "ce", "bwd", "acc", "adam", "reset", "refresh", "ckpt"]


def parse_loss(line):
    match = LOSS_RE.search(line)
    if not match:
        return None
    return {"step": int(match.group(1)), "total": int(match.group(2)), "loss": float(match.group(3))}


def parse_timing(line):
    match = TIMING_RE.search(line)
    if not match:
        return None
    return {name: (float(value) if value is not None else 0.0)
            for name, value in zip(TIMING_FIELDS, match.groups())}


def summarise(losses, timings, batch_size, seq_len, start_step, resumed_from=None):
    """Build the measured summary from parsed log records.

    `losses` are dicts with numeric step/total/loss; `timings` are dicts of
    floats. Every division guards on the denominator, and every value written
    is a JSON number, never a string used as a number.
    """
    losses = [row for row in losses if isinstance(row.get("loss"), (int, float))]
    nonfinite = [
        row for row in losses
        if not (row["loss"] == row["loss"] and abs(row["loss"]) != float("inf"))
    ]
    losses = [row for row in losses if row not in nonfinite]

    steady = timings[1:] if len(timings) > 1 else timings
    totals = sorted(row["total"] for row in steady if isinstance(row.get("total"), (int, float)))
    median_total_ms = totals[len(totals) // 2] if totals else None
    s_per_step = round(median_total_ms / 1e3, 3) if median_total_ms else None
    tokens_per_step = batch_size * seq_len
    tokens_per_s = (
        round(tokens_per_step / s_per_step, 2)
        if s_per_step is not None and s_per_step > 0
        else None
    )

    def at(index):
        if not losses:
            return None
        if index < 0:
            index = len(losses) + index
        index = max(0, min(index, len(losses) - 1))
        return losses[index]

    last_step = losses[-1]["step"] if losses else start_step
    tokens_trained = max(0, (last_step - start_step)) * tokens_per_step
    return {
        "batch_size": batch_size,
        "seq_len": seq_len,
        "tokens_per_step": tokens_per_step,
        "steps_logged": len(losses),
        "timing_samples": len(timings),
        "median_ms": median_total_ms,
        "s_per_step": s_per_step,
        "tokens_per_s": tokens_per_s,
        "start_step": start_step,
        "resumed_from": resumed_from,
        "last_step": last_step,
        "loss_first": at(0),
        "loss_middle": at(len(losses) // 2),
        "loss_last": at(-1),
        "tokens_trained_this_session": tokens_trained,
        "loss_decreased": bool(len(losses) > 1 and losses[-1]["loss"] < losses[0]["loss"]),
        "nonfinite_losses": len(nonfinite),
        "loss_min": min((row["loss"] for row in losses), default=None),
        "loss_max": max((row["loss"] for row in losses), default=None),
    }


def read_checkpoint_header(path):
    """Parse the FRTRAIN1 header without loading tensors.

    Layout (little-endian): magic[8], version u32, step u64, precision u32,
    then for version >= 3 stored_layers/visits/experts u64 and tied u32,
    then the model config.
    """
    with open(path, "rb") as handle:
        head = handle.read(160)
    if len(head) < 24 or head[:8] != b"FRTRAIN1":
        raise ValueError(f"{path} is not an FRTRAIN1 checkpoint")
    version = struct.unpack_from("<I", head, 8)[0]
    step = struct.unpack_from("<Q", head, 12)[0]
    precision = struct.unpack_from("<I", head, 20)[0]
    out = {"version": version, "step": step, "precision_code": precision}
    if version >= 3:
        layers, visits, experts = struct.unpack_from("<QQQ", head, 24)
        tied = struct.unpack_from("<I", head, 48)[0]
        cfg = struct.unpack_from("<8Q", head, 52)
        out.update(
            {
                "stored_layers": layers,
                "visits": visits,
                "experts": experts,
                "tie_embeddings": bool(tied),
                "hidden": cfg[0],
                "num_layers": cfg[1],
                "heads": cfg[2],
                "kv_heads": cfg[3],
                "head_dim": cfg[4],
                "intermediate": cfg[5],
                "vocab": cfg[6],
                "max_seq": cfg[7],
            }
        )
    return out


def self_test():
    lines = [
        "step 10/1221 loss=10.123456",
        "step timing: total=4100.0ms fwd=1500.0 readback=900.0 ce=400.0 bwd=800.0 acc=100.0 adam=150.0 reset=20.0 refresh=180.0 (read=0.0 quant=0.0 upload=0.0, 0 tensors, 0/0 B, device=true 0 B) ckpt=0.1",
        "step 20/1221 loss=9.5",
        "step timing: total=4000.0ms fwd=1500.0 readback=900.0 ce=400.0 bwd=800.0 acc=100.0 adam=150.0 reset=20.0 refresh=180.0 (read=0.0 quant=0.0 upload=0.0, 0 tensors, 0/0 B, device=true 0 B) ckpt=0.1",
        "step 30/1221 loss=9.1",
        "step timing: total=3900.0ms fwd=1500.0 readback=900.0 ce=400.0 bwd=800.0 acc=100.0 adam=150.0 reset=20.0 refresh=180.0 (read=0.0 quant=0.0 upload=0.0, 0 tensors, 0/0 B, device=true 0 B) ckpt=0.1",
        "parameters: 110729480 (hidden 768, stored 8, visits 2, experts 2, vocab 32768, tied true)",
        "Checkpoint saved: step=250 path=/kaggle/working/x.ckpt",
        "Resuming /kaggle/working/x.ckpt at step 250",
        "ternary layer: step=30 layer=0 zero_fraction=0.3312 output_norm=1.2345",
    ]
    losses = [row for row in (parse_loss(line) for line in lines) if row]
    timings = [row for row in (parse_timing(line) for line in lines) if row]
    assert len(losses) == 3, losses
    assert len(timings) == 3, timings
    summary = summarise(losses, timings, 4, 1024, start_step=0)
    assert summary["s_per_step"] == 4.0, summary
    assert summary["tokens_per_s"] == 1024.0, summary
    # The trainer no longer spends time on the logits readback or a host
    # softmax, so its step line drops both fields. Parse that as 0, not a miss.
    new_format = parse_timing(
        "step timing: total=3500.0ms fwd=1400.0 bwd=1500.0 acc=100.0 adam=150.0 "
        "reset=20.0 refresh=180.0 (read=0.0 quant=0.0 upload=0.0, 0 tensors, 0/0 B, "
        "device=true 0 B) ckpt=0.1"
    )
    assert new_format and new_format["fwd"] == 1400.0, new_format
    assert new_format["readback"] == 0.0 and new_format["ce"] == 0.0, new_format
    assert summary["loss_first"]["loss"] == 10.123456, summary
    assert summary["loss_decreased"] is True, summary
    assert summary["tokens_trained_this_session"] == 30 * 4096, summary
    # Resume path: a start step shifts the token count, not the rate.
    resumed = summarise(losses, timings, 2, 1024, start_step=250, resumed_from="x.ckpt")
    assert resumed["tokens_trained_this_session"] == 0, resumed
    assert resumed["s_per_step"] == 4.0, resumed
    assert isinstance(resumed["tokens_per_s"], float), resumed
    # Empty input must not divide by zero or raise.
    empty = summarise([], [], 4, 1024, start_step=0)
    assert empty["s_per_step"] is None and empty["tokens_per_s"] is None, empty
    print("self-test ok:", json.dumps(summary))
    return 0


if SELF_TEST:
    sys.exit(self_test())


# ---------------------------------------------------------------------------
# Host: NVIDIA Vulkan userspace, Rust, build
# ---------------------------------------------------------------------------

def run(cmd, **kw):
    log("$ " + " ".join(str(c) for c in cmd))
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


smi = run(["bash", "-lc", "nvidia-smi -L"]).stdout
log(smi.strip())
if "T4" not in smi:
    fail("host", f"no T4 in this session: {smi!r}")
STATE["gpus"] = [line for line in smi.splitlines() if line.strip()]

r = run(
    [
        "bash",
        "-lc",
        "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "
        '-o Dpkg::Options::="--force-overwrite" -o Dpkg::Options::="--force-confold" '
        "libnvidia-gl-580-server build-essential pkg-config libssl-dev cmake curl git zstd 2>&1 | tail -20",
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

if subprocess.run(["bash", "-lc", "command -v cargo"]).returncode != 0:
    r = run(
        ["bash", "-lc", "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal"],
        timeout=1200,
    )
    if r.returncode != 0:
        fail("rust", "rustup install failed", r.stdout + r.stderr)
ENV["PATH"] = str(Path.home() / ".cargo" / "bin") + ":" + ENV.get("PATH", "")
log(run(["bash", "-lc", "rustc --version && cargo --version"], env=ENV).stdout.strip())

if not REPO.exists():
    r = run(
        ["git", "clone", "--branch", BRANCH, "--depth", "50", REPO_URL, str(REPO)],
        timeout=1200,
    )
    if r.returncode != 0:
        fail("clone", "git clone failed", r.stdout + r.stderr)
# The branch head may carry kernel metadata commits after the pinned code
# commit; check out the pinned commit explicitly and refuse a mismatch.
r = run(["git", "-C", str(REPO), "checkout", "--detach", EXPECTED_COMMIT], timeout=600)
if r.returncode != 0:
    fail("clone", f"cannot check out pinned commit {EXPECTED_COMMIT}", r.stdout + r.stderr)
head = run(["git", "-C", str(REPO), "rev-parse", "HEAD"]).stdout.strip()
subject = run(["git", "-C", str(REPO), "log", "-1", "--format=%s"]).stdout.strip()
STATE["commit"] = head
STATE["commit_subject"] = subject
log(f"commit {head} {subject}")
if head != EXPECTED_COMMIT:
    if os.environ.get("FERRISRES_COMMIT"):
        fail("clone", f"checked out {head}, expected {EXPECTED_COMMIT}")
    fail("clone", f"branch head {head} is not the pinned commit {EXPECTED_COMMIT}")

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
LOG_DIR.mkdir(parents=True, exist_ok=True)
built = Path("/tmp/ferrisres-target/release/ferrisres")
if built.exists():
    shutil.copy2(built, BIN)
    BIN.chmod(0o755)
else:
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
        fail("build", f"cargo build failed rc={r.returncode}", r.stdout + r.stderr)
    if not built.exists():
        fail("build", f"expected binary missing at {built}")
    shutil.copy2(built, BIN)
    BIN.chmod(0o755)
STATE["build_seconds"] = round(time.time() - T0, 1)

help_text = run([str(BIN), "train", "--help"], env=ENV).stdout
for flag in ("--visits", "--experts", "--tie-embeddings", "--kv-heads", "--precision",
             "--ternary-refresh-every", "--ternary-quantise", "--data-format"):
    if flag not in help_text:
        fail("build", f"binary has no {flag} in `train --help`", help_text)
STATE["version"] = run([str(BIN), "--version"], env=ENV).stdout.strip()
log(STATE["version"])

# ---------------------------------------------------------------------------
# Parity gates: the merged tree must reproduce the CPU looped/MoE/tied forward
# and the device ternary refresh before this kernel spends a session on it.
# ---------------------------------------------------------------------------

gate_env = {**build_env, **{k: ENV[k] for k in ("VK_ICD_FILENAMES", "VK_DRIVER_FILES", "WGPU_BACKEND", "RUST_LOG")}}
for test_file, test_name in (
    ("gpu_train_parity", "looped_moe_tied_matches_cpu_forward_and_gradients"),
    ("gpu_refresh_parity", "device_refresh_matches_host_refresh_over_a_few_steps"),
):
    args = ["cargo", "test", "--release", "--test", test_file, test_name, "--", "--ignored", "--nocapture"]
    r = subprocess.run(args, cwd=str(REPO), env=gate_env, capture_output=True, text=True, timeout=2400)
    text = clean(r.stdout + r.stderr)
    (LOG_DIR / f"gate-{test_name}.log").write_text(text)
    STATE.setdefault("parity_gates", []).append({"test": test_name, "rc": r.returncode})
    log(f"parity gate {test_name} rc={r.returncode}")
    if r.returncode != 0:
        fail("parity", f"{test_name} failed", text)
write_state()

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
log(f"adapter WGPU_ADAPTER_INDEX={ENV['WGPU_ADAPTER_INDEX']}: {vulkan_t4[0]['name']}")

# ---------------------------------------------------------------------------
# Data: the packed 208M-token shard, used as-is (no re-sharding, no re-tokenize)
# ---------------------------------------------------------------------------

shards = sorted(glob.glob("/kaggle/input/**/train-*.bin", recursive=True))
if not shards:
    fail("data", "no shards/train-*.bin in /kaggle/input; attach the 208M corpus dataset")
shard = Path(shards[0])
tokens_in_shard = shard.stat().st_size // 2
STATE["data"] = {"path": str(shard), "bytes": shard.stat().st_size, "tokens": tokens_in_shard}
log(f"token shard {shard} {shard.stat().st_size / 1e6:.1f} MB = {tokens_in_shard} tokens")
if tokens_in_shard < TARGET_TOKENS:
    fail("data", f"shard holds {tokens_in_shard} tokens, below the {TARGET_TOKENS} target")

tokenizers = sorted(glob.glob("/kaggle/input/**/tokenizer-32k/tokenizer.json", recursive=True))
STATE["tokenizer"] = tokenizers[0] if tokenizers else None
if tokenizers:
    log(f"tokenizer (vocabulary provenance only) {tokenizers[0]}")

# ---------------------------------------------------------------------------
# Resume: seed the working dir from the previous kernel's outputs
# ---------------------------------------------------------------------------

prior = {}
for candidate in sorted(glob.glob("/kaggle/input/**/run-state.json", recursive=True)):
    try:
        prior = json.loads(Path(candidate).read_text())
        log(f"prior run-state from {candidate}: {prior}")
        break
    except Exception as exc:
        log(f"ignoring unreadable run-state {candidate}: {exc}")

resume_path = None
for candidate in sorted(
    glob.glob("/kaggle/input/**/looped-moe-111m-5m.ckpt", recursive=True),
    key=os.path.getmtime,
):
    if not CKPT.exists():
        shutil.copy2(candidate, CKPT)
        log(f"seeded checkpoint from {candidate}")
    resume_path = CKPT
    break
if resume_path is None and CKPT.exists():
    resume_path = CKPT

prior_losses = []
for candidate in sorted(glob.glob("/kaggle/input/**/loss.csv", recursive=True)):
    try:
        with open(candidate) as handle:
            next(handle, None)
            for line in handle:
                step, loss = line.strip().split(",")[:2]
                prior_losses.append({"step": int(step), "loss": float(loss)})
        log(f"seeded {len(prior_losses)} prior loss rows from {candidate}")
        break
    except Exception as exc:
        log(f"ignoring unreadable loss.csv {candidate}: {exc}")

start_step = 0
checkpoint_header = None
if resume_path is not None:
    try:
        checkpoint_header = read_checkpoint_header(resume_path)
        start_step = int(checkpoint_header["step"])
        STATE["resume_checkpoint_header"] = checkpoint_header
        log(f"resuming {resume_path} at step {start_step} ({checkpoint_header})")
    except Exception as exc:
        fail("resume", f"cannot read {resume_path}: {exc}")

# Tokens already *persisted* are the checkpoint's step times that session's
# tokens/step. The previous run-state may count steps after its last
# checkpoint; those are retrained and must not be credited twice.
prior_tokens_per_step = int(prior.get("tokens_per_step", 0)) if prior else 0
STATE["resume_from"] = str(resume_path) if resume_path else None
STATE["resume_step"] = start_step

# ---------------------------------------------------------------------------
# Batch probe: 4, then 2, then 1; the first that trains wins
# ---------------------------------------------------------------------------


def train_cmd(batch_size, checkpoint_every, log_every, token_target=TARGET_TOKENS, extra=()):
    cmd = [
        str(BIN), "train",
        "--data", str(shard),
        "--data-format", "tokens",
        "--vocab", "32768",
        "--hidden-dim", "768",
        "--num-blocks", "2",
        "--block-size", "4",
        "--intermediate", "2048",
        "--heads", "16",
        "--kv-heads", "1",
        "--head-dim", "48",
        "--target-params", "111000000",
        "--seq-len", str(SEQ_LEN),
        "--visits", "2",
        "--experts", "2",
        "--tie-embeddings",
        "--batch-size", str(batch_size),
        "--learning-rate", LEARNING_RATE,
        "--tokens", str(token_target),
        "--seed", SEED,
        "--checkpoint-every", str(checkpoint_every),
        "--output", str(CKPT),
        "--log-every", str(log_every),
        "--device", "gpu",
        "--precision", "ternary",
        "--ternary-group-size", "64",
    ]
    cmd.extend(extra)
    return cmd


def probe_batch(batch_size):
    probe_ckpt = CKPT if resume_path else Path(f"/tmp/probe-{batch_size}.ckpt")
    cmd = train_cmd(batch_size, 0, 1)
    cmd[cmd.index(str(CKPT))] = str(probe_ckpt)
    if resume_path:
        cmd += ["--resume", str(resume_path)]
    log(f"PROBE batch-size={batch_size}: " + " ".join(cmd))
    started = time.time()
    # Read the child through a thread so a deadline kill still leaves the
    # partial log, and a bytes/str mix cannot abort the summary path.
    lines = []

    def _pump(stream):
        for raw in stream:
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8", "replace")
            lines.append(clean(raw.rstrip("\n")))

    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=ENV
    )
    pump = threading.Thread(target=_pump, args=(proc.stdout,), daemon=True)
    pump.start()
    try:
        proc.wait(timeout=PROBE_SECONDS)
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        rc = "timeout"
        proc.terminate()
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
    pump.join(10)
    text = "\n".join(lines)
    (LOG_DIR / f"probe-b{batch_size}.log").write_text(text)
    losses = [row for row in (parse_loss(line) for line in text.splitlines()) if row]
    timings = [row for row in (parse_timing(line) for line in text.splitlines()) if row]
    finite = all(row["loss"] == row["loss"] and abs(row["loss"]) != float("inf") for row in losses)
    ok = bool(timings) and bool(losses) and finite
    summary = summarise(losses, timings, batch_size, SEQ_LEN, start_step)
    log(
        f"probe batch={batch_size} rc={rc} ok={ok} steps={len(timings)} "
        f"s/step={summary['s_per_step']} tokens/s={summary['tokens_per_s']}"
    )
    if not ok:
        print(text[-4000:], flush=True)
    return {
        "batch_size": batch_size,
        "rc": rc,
        "ok": ok,
        "log": str(LOG_DIR / f"probe-b{batch_size}.log"),
        **summary,
    }


probes = []
chosen = None
for batch in (4, 2, 1):
    result = probe_batch(batch)
    probes.append(result)
    STATE.setdefault("batch_probes", []).append(result)
    write_state()
    if result["ok"]:
        chosen = batch
        break
if chosen is None:
    fail("batch_probe", "no batch size trained; see probe logs", json.dumps(probes, indent=2))
STATE["chosen_batch_size"] = chosen
STATE["chosen_probe"] = next(p for p in probes if p["batch_size"] == chosen)
tokens_per_step = chosen * SEQ_LEN
prior_tokens = start_step * (prior_tokens_per_step or tokens_per_step) if start_step else 0
STATE["tokens_per_step"] = tokens_per_step
STATE["prior_tokens"] = prior_tokens
log(f"chosen batch {chosen}: {tokens_per_step} tokens/step; {prior_tokens} tokens persisted before this session")

# ---------------------------------------------------------------------------
# Long run
# ---------------------------------------------------------------------------

cmd = train_cmd(chosen, CHECKPOINT_EVERY, LOG_EVERY, max(1, TARGET_TOKENS - prior_tokens))
if resume_path is not None:
    cmd += ["--resume", str(resume_path)]
STATE["train_command"] = cmd
log("TRAIN " + " ".join(cmd))

train_log_path = LOG_DIR / "train.log"
# Seed the CSV with the previous sessions' rows so a hard session stop still
# leaves the full evidence series on disk.
with LOSS_CSV.open("w") as handle:
    handle.write("step,loss\n")
    for row in sorted(prior_losses, key=lambda r: r["step"]):
        handle.write(f"{row['step']},{row['loss']}\n")
    handle.flush()

losses = []
timings = []
layers = {}
params = None
last_step = start_step
checkpoints = []
stop_requested = None
train_started = time.time()
deadline = train_started + RUN_BUDGET_SEC
hard_deadline = T0 + HARD_STOP_SEC
budget_reason = None
stop_deadline = None

proc = subprocess.Popen(
    cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=ENV
)
with train_log_path.open("w") as lf:
    assert proc.stdout is not None
    for raw in proc.stdout:
        line = clean(raw.rstrip("\n"))
        lf.write(line + "\n")
        lf.flush()
        print(line, flush=True)

        params_match = PARAMS_RE.search(line)
        if params_match:
            params = int(params_match.group(1))
        loss = parse_loss(line)
        if loss:
            last_step = loss["step"]
            losses.append(loss)
            with LOSS_CSV.open("a") as handle:
                handle.write(f"{loss['step']},{loss['loss']}\n")
                handle.flush()
        timing = parse_timing(line)
        if timing:
            timings.append(timing)
        layer = LAYER_RE.search(line)
        if layer:
            layers[int(layer.group(2))] = {
                "step": int(layer.group(1)),
                "zero_fraction": float(layer.group(3)),
                "output_norm": float(layer.group(4)),
            }
        saved = CKPT_RE.search(line)
        if saved:
            checkpoints.append({"step": int(saved.group(1)), "path": saved.group(2).strip()})
            log(f"checkpoint at step {checkpoints[-1]['step']}")
            live = summarise(losses, timings, chosen, SEQ_LEN, start_step)
            STATE["live"] = {
                "last_step": live["last_step"],
                "loss_last": live["loss_last"],
                "tokens_trained_cumulative": prior_tokens + live["tokens_trained_this_session"],
                "s_per_step": live["s_per_step"],
                "tokens_per_s": live["tokens_per_s"],
            }
            write_state()

        now = time.time()
        cumulative = prior_tokens + max(0, last_step - start_step) * tokens_per_step
        if stop_requested is None and cumulative >= TARGET_TOKENS:
            stop_requested = "target_tokens"
            log(f"token target {TARGET_TOKENS} reached at step {last_step} ({cumulative} tokens)")
        if stop_requested is None and now >= deadline:
            stop_requested = "session_budget"
            log("session budget reached; waiting for the next checkpoint to stop cleanly")
        if stop_requested is not None and stop_deadline is None:
            # A checkpoint can be hours away at 120 s/step. Wait at most
            # CHECKPOINT_WAIT_SEC for it, then stop on the last one on disk.
            stop_deadline = now + CHECKPOINT_WAIT_SEC
        if stop_requested and checkpoints and checkpoints[-1]["step"] >= last_step:
            log(f"stopping after checkpoint {checkpoints[-1]['step']} ({stop_requested})")
            budget_reason = stop_requested
            proc.terminate()
            break
        if stop_requested is not None and stop_deadline is not None and now >= stop_deadline:
            log(f"no checkpoint within {CHECKPOINT_WAIT_SEC:.0f}s of the stop request; stopping on the last one")
            budget_reason = stop_requested
            proc.terminate()
            break
        if now >= hard_deadline:
            log("hard session stop; terminating without waiting for a checkpoint")
            budget_reason = "hard_stop"
            proc.terminate()
            break

if proc.poll() is None:
    try:
        proc.wait(timeout=600)
    except subprocess.TimeoutExpired:
        proc.kill()

elapsed = time.time() - train_started
summary_train = summarise(losses, timings, chosen, SEQ_LEN, start_step, str(resume_path) if resume_path else None)
cumulative_tokens = prior_tokens + summary_train["tokens_trained_this_session"]

# Merge the prior loss rows with this session's; the CSV is the evidence.
merged = {}
for row in prior_losses:
    merged[row["step"]] = row["loss"]
for row in losses:
    merged[row["step"]] = row["loss"]
with LOSS_CSV.open("w") as handle:
    handle.write("step,loss\n")
    for step in sorted(merged):
        handle.write(f"{step},{merged[step]}\n")

checkpoint_meta = None
final_ckpt = None
if checkpoints:
    final_ckpt = CKPT
elif CKPT.exists():
    final_ckpt = CKPT
if final_ckpt is not None and final_ckpt.exists():
    try:
        checkpoint_meta = read_checkpoint_header(final_ckpt)
    except Exception as exc:
        STATE["checkpoint_header_error"] = str(exc)

remaining = max(0, TARGET_TOKENS - cumulative_tokens)
rate = summary_train["s_per_step"]
if remaining == 0 or not rate:
    sessions_still_needed = 0
else:
    steps_per_session = max(1, int(RUN_BUDGET_SEC / rate))
    tokens_per_session = steps_per_session * tokens_per_step
    sessions_still_needed = -(-remaining // tokens_per_session)

STATE.update(
    {
        "status": "ok" if final_ckpt else "failed",
        "train": summary_train,
        "parameters": params,
        "train_elapsed_seconds": round(elapsed, 1),
        "stop_reason": budget_reason or ("completed" if proc.returncode == 0 else "exited"),
        "exit_code": proc.returncode,
        "checkpoints_this_session": checkpoints,
        "ternary_layers_last": layers,
        "checkpoint": str(final_ckpt) if final_ckpt else None,
        "checkpoint_bytes": final_ckpt.stat().st_size if final_ckpt and final_ckpt.exists() else None,
        "checkpoint_header": checkpoint_meta,
        "tokens_trained_cumulative": cumulative_tokens,
        "target_met": cumulative_tokens >= TARGET_TOKENS,
        "loss_csv": str(LOSS_CSV),
        "loss_rows_total": len(merged),
        "sessions_still_needed": sessions_still_needed,
        "kv_sharing": "per_visit (the only mode the trainer accepts)",
        "visits": 2,
        "ternary_refresh_every": 10,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
)
write_json(RUN_STATE, {
    "tokens_per_step": tokens_per_step,
    "tokens_trained_cumulative": cumulative_tokens,
    "last_step": summary_train["last_step"],
    "batch_size": chosen,
    "seq_len": SEQ_LEN,
    "checkpoint": str(final_ckpt) if final_ckpt else None,
})
write_state()

log("SUMMARY " + json.dumps({k: STATE[k] for k in ("train", "parameters", "checkpoint", "checkpoint_bytes", "checkpoint_header", "tokens_trained_cumulative", "target_met")}, indent=2))
log(f"loss CSV {LOSS_CSV} ({len(merged)} rows); total wall clock {time.time() - T0:.0f}s")
if STATE["status"] != "ok":
    sys.exit(1)
