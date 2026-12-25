#!/usr/bin/env python3
"""Train the Small (111M-ish) FerrisRes model in ternary precision on one T4.

This kernel is deliberately strict: it proves the GPU ternary path with a short
smoke run before it spends the session on the real corpus. A broken path stops
the kernel with a non-zero exit and a JSON failure record; it never falls back
to bf16.

Everything it writes is under /kaggle/working, so the checkpoint and the JSON
summary survive the session.
"""

import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_URL = "https://github.com/shift/ferrisres.git"
BRANCH = "feat/ternary-precision"
WORK = Path("/kaggle/working")
REPO = WORK / "ferrisres-src"
LOG_DIR = WORK / "logs"
TOKENIZER_OUT = WORK / "tokenizer-32k"
CORPUS_OUT = WORK / "corpus-32k"
CKPT = WORK / "frs-s-111m-ternary.ckpt"
SUMMARY = WORK / "summary.json"
RESUME_NOTE = WORK / "RESUME_COMMAND.txt"
ANSI = re.compile(r"\x1b\[[0-9;]*m")

# Declared target for the whole campaign. A session stops on the wall-clock
# budget first if it cannot reach this.
TARGET_TOKENS = int(os.environ.get("TARGET_TOKENS", "20000000"))
# Two branch limits block the 8k target:
# 1. seq 8192 panics in rmsnorm_no_scale_fwd: 8192 * 12 KV heads = 98,304
#    workgroups in one dimension, over the 65,535 cap (seq <= 5461 passes).
# 2. src/compute/pipeline.rs device_limits() requests wgpu::Limits::default():
#    max_buffer_size 256 MiB and max_storage_buffer_binding_size 128 MiB,
#    while the T4 reports far more. The logits buffer is seq * vocab * 4 and
#    is bound to the matmul, so seq 2048 (256 MiB) fails the binding limit and
#    seq 4096 (512 MiB) fails both. seq 1024 is exactly 128 MiB and fits.
# Both fixes are in src/, which this run must not edit.
SEQ_LEN = int(os.environ.get("SEQ_LEN", "1024"))
SEQ8192_BLOCKER = (
    "8k is blocked twice in src/: (1) seq 8192 panics at "
    "src/autodiff/gpu_ops.rs:737 in rmsnorm_no_scale_fwd: 98304 workgroups "
    "(8192 positions x 12 KV heads) exceed the 65535 cap; (2) "
    "src/compute/pipeline.rs device_limits() uses wgpu::Limits::default(): "
    "max_buffer_size 256 MiB rejected seq 4096 ('Buffer size 536870912 is "
    "greater than the maximum buffer size 268435456') and "
    "max_storage_buffer_binding_size 128 MiB rejected seq 2048 ('MatMul "
    "Compute Pass Buffer binding 2 range 268435456 exceeds "
    "max_*_buffer_binding_size limit 134217728'). seq 1024 is 128 MiB and "
    "runs. Not patched here."
)
# Keep the total kernel under the ~9 h session limit. Training gets what is
# left after setup; the outer 8h20m cap is the hard stop.
SESSION_CAP_SEC = float(os.environ.get("SESSION_CAP_SEC", str(8 * 3600 + 20 * 60)))

T0 = time.time()
STATE = {
    "kernel": "ferrisres-ternary-111m",
    "branch": BRANCH,
    "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "target_tokens": TARGET_TOKENS,
    "seq_len": SEQ_LEN,
    "seq_8192_blocker": SEQ8192_BLOCKER,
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


# ---------------------------------------------------------------------------
# 1. Host: GPUs, graphics userspace, Rust
# ---------------------------------------------------------------------------

smi = run(["bash", "-lc", "nvidia-smi -L"]).stdout
log(smi.strip())
if "T4" not in smi:
    fail("host", f"no T4 in this session: {smi!r}")
STATE["gpus"] = [ln for ln in smi.splitlines() if ln.strip()]

log("installing build deps and the NVIDIA GL/Vulkan userspace")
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
log(f"apt rc={r.returncode}\n{r.stdout[-2000:]}")
if not Path("/usr/lib/x86_64-linux-gnu/libGLX_nvidia.so.0").exists():
    fail("host", "libGLX_nvidia.so.0 is missing after apt", r.stdout + r.stderr)
STATE["apt_rc"] = r.returncode

icds = sorted(glob.glob("/usr/share/vulkan/icd.d/*nvidia*.json"))
icds += sorted(glob.glob("/usr/share/vulkan/icd.d/*.json"))
icds = list(dict.fromkeys(icds))
if not icds:
    fail("host", "no Vulkan ICD JSON was installed")
ENV = os.environ.copy()
ENV["VK_DRIVER_FILES"] = icds[0]
ENV["VK_ICD_FILENAMES"] = icds[0]
ENV["RUST_LOG"] = "info"
ENV["WGPU_BACKEND"] = "vulkan"
log(f"Vulkan ICD: {icds[0]}")
STATE["vulkan_icd"] = icds[0]

if not shutil.which("cargo"):
    log("installing Rust with rustup")
    r = run(
        ["bash", "-lc", "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal"],
        timeout=900,
    )
    if r.returncode != 0:
        fail("rust", "rustup install failed", r.stdout + r.stderr)
ENV["PATH"] = str(Path.home() / ".cargo" / "bin") + ":" + ENV.get("PATH", "")
cargo = shutil.which("cargo", path=ENV["PATH"])
if not cargo:
    fail("rust", "cargo is still not on PATH")
log(run(["bash", "-lc", "rustc --version && cargo --version"], env=ENV).stdout.strip())

# ---------------------------------------------------------------------------
# 2. Clone and build the ternary branch
# ---------------------------------------------------------------------------

if not REPO.exists():
    r = run(["git", "clone", "--branch", BRANCH, "--depth", "1", REPO_URL, str(REPO)], timeout=900)
    if r.returncode != 0:
        fail("clone", "git clone failed", r.stdout + r.stderr)
else:
    log(f"reusing {REPO}")

head = run(["git", "-C", str(REPO), "rev-parse", "HEAD"]).stdout.strip()
subject = run(["git", "-C", str(REPO), "log", "-1", "--format=%s"]).stdout.strip()
STATE["commit"] = head
STATE["commit_subject"] = subject
log(f"commit {head} {subject}")

BIN = WORK / "ferrisres"
if not BIN.exists():
    for carried in sorted(glob.glob("/kaggle/input/**/ferrisres", recursive=True)):
        if os.path.isfile(carried) and os.access(carried, os.X_OK):
            log(f"carrying the binary forward from {carried}")
            shutil.copy2(carried, BIN)
            BIN.chmod(0o755)
            break
if BIN.exists():
    log("using the ferrisres binary carried in from a previous kernel")
else:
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
    log("building ferrisres --release (lean profile)")
    t = time.time()
    r = subprocess.run(
        [cargo, "build", "--release", "--bin", "ferrisres"],
        cwd=str(REPO),
        env=build_env,
        capture_output=True,
        text=True,
    )
    (LOG_DIR).mkdir(parents=True, exist_ok=True)
    (LOG_DIR / "build.log").write_text(r.stdout + r.stderr)
    log(f"build rc={r.returncode} in {time.time() - t:.0f}s")
    if r.returncode != 0:
        fail("build", f"cargo build failed rc={r.returncode}", r.stdout + r.stderr)
    built = Path("/tmp/ferrisres-target/release/ferrisres")
    if not built.exists():
        fail("build", f"expected binary missing at {built}")
    shutil.copy2(built, BIN)
    BIN.chmod(0o755)
STATE["build_seconds"] = round(time.time() - T0, 1)

ver = run([str(BIN), "--version"], env=ENV).stdout.strip()
help_text = run([str(BIN), "train", "--help"], env=ENV).stdout
for flag in ("--precision", "--ternary-group-size", "--device", "--tokenizer"):
    if flag not in help_text:
        fail("build", f"binary has no {flag} in `train --help`")
STATE["version"] = ver
log(ver)

probe = run([str(BIN), "devices", "--json"], env=ENV)
try:
    text = clean(probe.stdout)
    devs = json.loads(text[text.find("[") :])
except Exception as exc:
    fail("gpu", f"cannot parse `devices --json`: {exc}", probe.stdout + probe.stderr)
t4 = [d for d in devs if "T4" in d.get("name", "") and not d.get("software")]
if not t4:
    fail("gpu", f"no hardware T4 adapter: {devs}")
vulkan_t4 = [d for d in t4 if str(d.get("backend", "")).lower() == "vulkan"]
if not vulkan_t4:
    fail("gpu", f"no Vulkan T4 adapter (GL lacks compute features): {devs}")
adapter = vulkan_t4[0]
usable = [d for d in devs if not d.get("software")]
requested = usable.index(adapter)
ENV["WGPU_ADAPTER_INDEX"] = str(requested)
STATE["adapters"] = devs
STATE["adapter"] = adapter
log(
    f"adapter devices-index {adapter['index']} -> WGPU_ADAPTER_INDEX={requested}: "
    f"{adapter['name']} ({adapter.get('backend')}, {adapter.get('kind')})"
)

# ---------------------------------------------------------------------------
# 3. Corpus, 32k tokenizer, fertility, packed shards
# ---------------------------------------------------------------------------

corpora = sorted(glob.glob("/kaggle/input/**/corpus.txt", recursive=True))
if not corpora:
    fail("data", "no corpus.txt in /kaggle/input; attach sectionme/ferrisres-pile-60k")
CORPUS_SRC = Path(corpora[0])
STATE["corpus_source"] = str(CORPUS_SRC)
STATE["corpus_bytes"] = CORPUS_SRC.stat().st_size
log(f"corpus {CORPUS_SRC} {STATE['corpus_bytes'] / 1e6:.1f} MB")

# The trainer loads the whole file and tokenizes it in one pass. A 325 MB text
# produced an Encoding large enough for the kernel OOM killer (rc=-9) during
# tokenization, so bound the training slice. 80 MB is ~20 M tokens at the
# measured 0.255 tokens/byte, far more than a session can consume.
CORPUS_LIMIT = int(os.environ.get("CORPUS_LIMIT_BYTES", "80000000"))
with CORPUS_SRC.open("rb") as fh:
    text_bytes = fh.read(CORPUS_LIMIT)
TRAIN_CORPUS = WORK / "corpus.txt"
TRAIN_CORPUS.write_bytes(text_bytes)
corpus_sha256 = hashlib.sha256(text_bytes).hexdigest()
STATE["corpus_sha256"] = corpus_sha256
STATE["training_corpus_bytes"] = len(text_bytes)
log(f"training slice {len(text_bytes) / 1e6:.1f} MB sha256={corpus_sha256}")

sample = text_bytes[: 32_000_000].decode("utf-8", errors="ignore")
(WORK / "tokenizer-sample.txt").write_text(sample)
heldout_slice = text_bytes[-1_000_000:].decode("utf-8", errors="ignore")
(WORK / "fertility-sample.txt").write_text(heldout_slice)
smoke_text = text_bytes[: 64_000].decode("utf-8", errors="ignore")
(WORK / "smoke.txt").write_text(smoke_text)
(WORK / "probe.txt").write_text(text_bytes[: 12_000].decode("utf-8", errors="ignore"))

# Shards are built from ~1 MB parts so the secret scanner can drop a part
# rather than the entire single-file corpus.
CORPUS_PARTS = WORK / "corpus-parts"
CORPUS_PARTS.mkdir(exist_ok=True)
PART_BYTES = 1_000_000
for i in range(0, len(text_bytes), PART_BYTES):
    (CORPUS_PARTS / f"part-{i // PART_BYTES:05d}.txt").write_bytes(text_bytes[i : i + PART_BYTES])
STATE["corpus_parts"] = len(list(CORPUS_PARTS.glob("part-*.txt")))
del text_bytes

tok_cmd = [
    str(BIN), "tokenizer", "train",
    "--corpus", str(WORK / "tokenizer-sample.txt"),
    "--vocab", "32768",
    "--out", str(TOKENIZER_OUT),
    "--licence", "The Pile (see dataset card)",
]
carried_tok = sorted(glob.glob("/kaggle/input/**/tokenizer-32k/tokenizer.json", recursive=True))
if carried_tok:
    log(f"carrying the tokenizer forward from {carried_tok[0]}")
    shutil.copytree(Path(carried_tok[0]).parent, TOKENIZER_OUT, dirs_exist_ok=True)
    r = subprocess.CompletedProcess(tok_cmd, 0, "reused the carried tokenizer\n", "")
else:
    r = run(tok_cmd, env=ENV, timeout=3600)
(LOG_DIR / "tokenizer.log").write_text(r.stdout + r.stderr)
log(f"tokenizer rc={r.returncode}\n{r.stdout[-2000:]}")
if r.returncode != 0:
    fail("tokenizer", f"tokenizer train failed rc={r.returncode}", r.stdout + r.stderr)
TOK = TOKENIZER_OUT / "tokenizer.json"
if not TOK.exists():
    fail("tokenizer", f"tokenizer.json missing at {TOK}", r.stdout + r.stderr)

inspect = run([str(BIN), "tokenizer", "inspect", "--tokenizer", str(TOK)], env=ENV)
fert = run(
    [str(BIN), "tokenizer", "fertility", "--tokenizer", str(TOK), "--text", str(WORK / "fertility-sample.txt")],
    env=ENV,
)
STATE["tokenizer"] = {
    "path": str(TOK),
    "inspect": clean(inspect.stdout).strip(),
    "fertility": clean(fert.stdout).strip(),
}
log(STATE["tokenizer"]["inspect"])
log(STATE["tokenizer"]["fertility"])

# ---------------------------------------------------------------------------
# 4. GPU ternary smoke: 20-30 steps at the real width and depth
# ---------------------------------------------------------------------------

SMOKE_CKPT = Path("/tmp/smoke.ckpt")
smoke_cmd = [
    str(BIN), "train",
    "--data", str(WORK / "smoke.txt"),
    "--data-format", "text",
    "--tokenizer", str(TOK),
    "--hidden-dim", "768",
    "--num-blocks", "2",
    "--block-size", "4",
    "--seq-len", "512",
    "--batch-size", "1",
    "--learning-rate", "3e-4",
    "--epochs", "1",
    "--seed", "42",
    "--checkpoint-every", "0",
    "--output", str(SMOKE_CKPT),
    "--log-every", "1",
    "--device", "gpu",
    "--precision", "ternary",
    "--ternary-group-size", "64",
]
log("GPU TERNARY SMOKE: " + " ".join(smoke_cmd))
t = time.time()
r = run(smoke_cmd, env=ENV, timeout=1800)
smoke_log = clean(r.stdout + r.stderr)
(LOG_DIR / "smoke.log").write_text(smoke_log)
smoke_secs = time.time() - t
print(smoke_log[-12000:], flush=True)

m = re.search(
    r"steps=(\d+) total_step=(\d+) initial_loss=([0-9.eE+-]+) final_loss=([0-9.eE+-]+) params_changed=(\w+)",
    smoke_log,
)
zfs = [
    (int(a), float(b), float(c))
    for a, b, c in re.findall(
        r"ternary layer: step=\d+ layer=(\d+) zero_fraction=([0-9.eE+-]+) output_norm=([0-9.eE+-]+)",
        smoke_log,
    )
]
STATE["smoke"] = {
    "rc": r.returncode,
    "seconds": round(smoke_secs, 1),
    "log": str(LOG_DIR / "smoke.log"),
    "layers": [{"layer": a, "zero_fraction": b, "output_norm": c} for a, b, c in zfs],
}
if r.returncode != 0 or not m:
    fail("smoke", f"GPU ternary smoke failed rc={r.returncode} or no summary", smoke_log)
steps, total, init_loss, final_loss, changed = m.groups()
init_loss, final_loss = float(init_loss), float(final_loss)
STATE["smoke"].update(
    {"steps": int(steps), "initial_loss": init_loss, "final_loss": final_loss, "params_changed": changed}
)
if not (init_loss == init_loss and final_loss == final_loss):
    fail("smoke", f"non-finite smoke loss: initial={init_loss} final={final_loss}", smoke_log)
if changed != "true":
    fail("smoke", "smoke reported params_changed=false: no weight movement", smoke_log)
if not zfs:
    fail("smoke", "no ternary_layer_stats lines: zero-fraction was not reported", smoke_log)
bad = [z for z in zfs if z[1] <= 0.0 or z[1] >= 1.0 or not (z[2] > 0.0)]
if bad:
    fail("smoke", f"sane zero-fraction check failed: {bad}", smoke_log)
if max(z[1] for z in zfs) - min(z[1] for z in zfs) < 1e-9:
    fail("smoke", "every layer reported the same zero-fraction; stats are not per-layer", smoke_log)
if not (final_loss < init_loss):
    fail("smoke", f"loss did not fall in the smoke (initial={init_loss} final={final_loss})", smoke_log)
log(
    f"SMOKE OK: steps={steps} init={init_loss:.4f} final={final_loss:.4f} "
    f"zero_fraction={min(z[1] for z in zfs):.3f}..{max(z[1] for z in zfs):.3f}"
)
write_state()

# ---------------------------------------------------------------------------
# 4a. Long-context probe: one step at SEQ_LEN. Catches a VRAM, max-buffer
#     or dispatch-grid failure before the long run.
# ---------------------------------------------------------------------------

probe_cmd = [
    str(BIN), "train",
    "--data", str(WORK / "probe.txt"),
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
    "--output", "/tmp/probe_long_context.ckpt",
    "--log-every", "1",
    "--device", "gpu",
    "--precision", "ternary",
    "--ternary-group-size", "64",
]
log(f"SEQ-{SEQ_LEN} PROBE: " + " ".join(probe_cmd))
t = time.time()
r = run(probe_cmd, env=ENV, timeout=2400)
probe_log = clean(r.stdout + r.stderr)
(LOG_DIR / "probe_long_context.log").write_text(probe_log)
print(probe_log[-6000:], flush=True)
STATE["long_context_probe"] = {
    "rc": r.returncode,
    "seconds": round(time.time() - t, 1),
    "log": str(LOG_DIR / "probe_long_context.log"),
}
if r.returncode != 0 or "Training summary:" not in probe_log:
    fail("probe_long_context", f"seq-{SEQ_LEN} probe failed rc={r.returncode}", probe_log)
pm = re.search(r"steps=(\d+) total_step=\d+ initial_loss=([0-9.eE+-]+) final_loss=([0-9.eE+-]+)", probe_log)
if pm:
    STATE["long_context_probe"].update(
        {"steps": int(pm.group(1)), "initial_loss": float(pm.group(2)), "final_loss": float(pm.group(3))}
    )
log(f"SEQ-{SEQ_LEN} PROBE OK in {time.time() - t:.0f}s")
write_state()

# ---------------------------------------------------------------------------
# 4b. Packed shards (release evidence). The trainer reads the text source
#     directly, so a failure here does not block training.
# ---------------------------------------------------------------------------

plan = {
    "name": "ferrisres-pile-60k",
    "version": "1",
    "seq_len": SEQ_LEN,
    "seed": 42,
    "tokenizer": {"kind": "bpe", "path": str(TOK)},
    "sources": [
        {
            "id": "pile60k",
            "kind": "local",
            "path": str(CORPUS_PARTS),
            "licence": "The Pile (see dataset card)",
            "revision": corpus_sha256,
            "offline": True,
            "gated": False,
            "weight": 1.0,
        }
    ],
    "split": {"val": 0.0005, "heldout": 0.0},
}
plan_path = WORK / "corpus-plan.json"
plan_path.write_text(json.dumps(plan, indent=2))
try:
    r = run(
        [str(BIN), "corpus", "build", "--plan", str(plan_path), "--out", str(CORPUS_OUT)],
        env=ENV,
        timeout=1800,
    )
    build_rc = r.returncode
    build_log = r.stdout + r.stderr
except subprocess.TimeoutExpired as exc:
    build_rc = -1
    build_log = f"corpus build exceeded 1800s: {exc}"
(LOG_DIR / "corpus-build.log").write_text(build_log)
log(f"corpus build rc={build_rc}\n{build_log[-2000:]}")
if build_rc != 0:
    STATE["corpus_build"] = {"status": "failed", "log_tail": build_log[-4000:]}
    log("WARNING: corpus build failed or timed out; continuing with the direct text source")
else:
    stats = run([str(BIN), "corpus", "stats", str(CORPUS_OUT)], env=ENV)
    STATE["corpus_build"] = {"status": "ok", "stats": clean(stats.stdout).strip()}
    log(STATE["corpus_build"]["stats"])
write_state()

# ---------------------------------------------------------------------------
# 5. Real run: hidden 768, 8 stored layers, 32k vocab, seq SEQ_LEN, ternary
# ---------------------------------------------------------------------------

resume_path = None
for candidate in sorted(glob.glob("/kaggle/input/**/frs-s-111m-ternary.ckpt", recursive=True)):
    log(f"resume checkpoint found in input: {candidate}")
    if not CKPT.exists():
        shutil.copy2(candidate, CKPT)
    resume_path = CKPT
    break
if CKPT.exists() and resume_path is None:
    resume_path = CKPT

real_cmd = [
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
    "--checkpoint-every", "10",
    "--output", str(CKPT),
    "--log-every", "1",
    "--device", "gpu",
    "--precision", "ternary",
    "--ternary-group-size", "64",
]
if resume_path is not None:
    real_cmd += ["--resume", str(resume_path)]
STATE["train_command"] = real_cmd
STATE["resume_from"] = str(resume_path) if resume_path else None
RESUME_NOTE.write_text(
    "Resume the 111M ternary run with the same data and tokenizer:\n\n"
    + " ".join(real_cmd)
    + "\n"
)
log("REAL RUN: " + " ".join(real_cmd))

train_log_path = LOG_DIR / "train.log"
budget = max(600.0, SESSION_CAP_SEC - (time.time() - T0))
budget_deadline = time.time() + budget
STATE["train_budget_seconds"] = round(budget, 1)
write_state()

proc = subprocess.Popen(
    real_cmd,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
    env=ENV,
)
last_ckpt_time = 0.0
last_ckpt_step = None
last_step = 0
total_steps = None
initial_loss = None
final_loss = None
last_zfs = []
tokens_per_s = []
stop_requested = None
start = time.time()

with train_log_path.open("w") as lf:
    assert proc.stdout is not None
    for raw in proc.stdout:
        line = clean(raw.rstrip("\n"))
        lf.write(line + "\n")
        lf.flush()
        print(line, flush=True)

        mm = re.search(r"step (\d+)/(\d+) loss=([0-9.eE+-]+)", line)
        if mm:
            last_step, total_steps, loss = int(mm.group(1)), int(mm.group(2)), float(mm.group(3))
            if initial_loss is None:
                initial_loss = loss
            final_loss = loss
        if "Checkpoint saved:" in line:
            last_ckpt_time = time.time()
            cm = re.search(r"step=(\d+)", line)
            last_ckpt_step = int(cm.group(1)) if cm else last_step
            log(f"checkpoint at step {last_ckpt_step}")
        tm = re.search(r"tokens_per_s[=:]\s*([0-9.]+)", line)
        if tm:
            tokens_per_s.append(float(tm.group(1)))
        if "ternary layer:" in line:
            zm = re.search(
                r"layer=(\d+) zero_fraction=([0-9.eE+-]+) output_norm=([0-9.eE+-]+)", line
            )
            if zm:
                last_zfs.append(
                    {"layer": int(zm.group(1)), "zero_fraction": float(zm.group(2)), "output_norm": float(zm.group(3))}
                )
                last_zfs = last_zfs[-64:]

        now = time.time()
        tokens_seen = last_step * SEQ_LEN
        if stop_requested is None and tokens_seen >= TARGET_TOKENS:
            stop_requested = "target_tokens"
            log(f"target {TARGET_TOKENS} tokens reached at step {last_step}")
        if stop_requested is None and now >= budget_deadline:
            stop_requested = "session_budget"
            log("session budget reached; waiting for the next checkpoint to stop cleanly")
        if stop_requested and last_ckpt_time >= budget_deadline - 1.0:
            log(f"stopping after checkpoint {last_ckpt_step} ({stop_requested})")
            proc.terminate()
            break

if proc.poll() is None:
    try:
        proc.wait(timeout=300)
    except subprocess.TimeoutExpired:
        proc.kill()

elapsed = time.time() - start
used = last_ckpt_step if last_ckpt_step is not None else last_step
STATE["train"] = {
    "rc": proc.returncode,
    "elapsed_seconds": round(elapsed, 1),
    "stop_reason": stop_requested or ("completed" if proc.returncode == 0 else "exited"),
    "last_step": last_step,
    "last_checkpoint_step": last_ckpt_step,
    "total_steps_in_epoch": total_steps,
    "initial_loss": initial_loss,
    "final_loss": final_loss,
    "tokens_seen": used * SEQ_LEN,
    "tokens_per_s_median": sorted(tokens_per_s)[len(tokens_per_s) // 2] if tokens_per_s else None,
    "tokens_per_s_last": tokens_per_s[-1] if tokens_per_s else None,
    "ternary_last_step": last_zfs,
    "checkpoint": str(CKPT) if CKPT.exists() else None,
    "checkpoint_bytes": CKPT.stat().st_size if CKPT.exists() else None,
}
STATE["status"] = "ok" if CKPT.exists() and used > 0 else "failed"
if STATE["status"] == "failed":
    STATE["failure"] = "training produced no usable checkpoint"
write_state()

# Small artefacts only; the checkpoint is already in /kaggle/working.
if (REPO / "docs" / "model-tiers.md").exists():
    shutil.copy2(REPO / "docs" / "model-tiers.md", WORK / "model-tiers.md")
(WORK / "config.json").write_text(
    json.dumps(
        {
            "tier": "Small (dense trainer approximation)",
            "hidden": 768,
            "layers": 8,
            "num_blocks": 2,
            "block_size": 4,
            "vocab": 32768,
            "seq_len": SEQ_LEN,
            "precision": "ternary",
            "ternary_group_size": 64,
            "experts": 1,
            "note": "train CLI builds num_blocks*block_size dense layers; it exposes no loop visits and no MoE experts. 8k is blocked by the rmsnorm_no_scale_fwd 1-D grid panic and the 256 MiB / 128 MiB default buffer limits in device_limits(); this run uses 1024.",
        },
        indent=2,
    )
)

log("SUMMARY " + json.dumps(STATE["train"], indent=2))
log(f"total wall clock {time.time() - T0:.0f}s")
if STATE["status"] != "ok":
    sys.exit(1)
