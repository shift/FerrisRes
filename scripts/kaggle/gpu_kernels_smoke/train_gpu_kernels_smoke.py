#!/usr/bin/env python3
"""Smoke the newly-landed GPU MTP + RiRoPE path on a real T4.

This kernel is the execution half of PRs #103 (MTP on GPU) and #104 (RiRoPE
block-local attention on GPU). It does NOT start a long campaign. It answers
four questions in one short session:

  1. Do the CPU/GPU parity tests for RiRoPE and MTP still pass on real hardware
     (`gpu_train_parity`, full suite) rather than only on CI/llvmpipe?
  2. Does `train --device gpu --precision f32 --mtp-loss-weight W
     --rirope-block-size B` start on a fresh run (both refusals are gone)?
  3. Does loss actually fall over the measured steps (a run whose loss does not
     decrease is not trusted)?
  4. What is the throughput (s/step, tokens/s) to size the next real run?

Every reported number is parsed from the trainer's own log. Nothing is
estimated. The run is bounded by `--tokens` (STEP_TOKENS) so it terminates
cleanly with a checkpoint instead of relying on a wall-clock kill.

Fresh-run only: MTP and RiRoPE cannot be combined with `--resume`, and this
kernel intentionally starts from scratch.
"""

import glob
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO_URL = "https://github.com/shift/ferrisres.git"
BRANCH = "main"
# The merge that carried both MTP (#103) and RiRoPE (#104) onto main.
EXPECTED_COMMIT = os.environ.get(
    "FERRISRES_COMMIT", "fc1357fecb4a6c19ec0b153810aaf17872242f24"
)

WORK = Path("/kaggle/working")
REPO = WORK / "ferrisres-src"
LOG_DIR = WORK / "logs"
TOKENIZER_OUT = WORK / "tokenizer-32k"
SUMMARY = WORK / "gpu-kernels-smoke-summary.json"
CKPT = WORK / "gpu-kernels-smoke.ckpt"
SEQ_LEN = int(os.environ.get("SEQ_LEN", "256"))
# 40 optimizer steps at batch 1: enough for a loss trend, short enough to fit
# in a quota window with room for the parity suite and the build.
STEP_TOKENS = int(os.environ.get("STEP_TOKENS", str(40 * SEQ_LEN)))
MTP_WEIGHT = os.environ.get("MTP_WEIGHT", "0.5")
RIROPE_BLOCK = os.environ.get("RIROPE_BLOCK", "8")
HARD_STOP_SEC = float(os.environ.get("HARD_STOP_SEC", str(45 * 60)))

ANSI = re.compile(r"\x1b\[[0-9;]*m")
T0 = time.time()
STATE = {
    "kernel": "ferrisres-gpu-kernels-smoke",
    "branch": BRANCH,
    "expected_commit": EXPECTED_COMMIT,
    "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "seq_len": SEQ_LEN,
    "step_tokens": STEP_TOKENS,
    "mtp_weight": MTP_WEIGHT,
    "rirope_block_size": RIROPE_BLOCK,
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

if subprocess.run(["bash", "-lc", "command -v cargo"]).returncode != 0:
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
if head != EXPECTED_COMMIT:
    fail(
        "clone",
        f"HEAD {head} != expected {EXPECTED_COMMIT}; refusing to smoke a different tree",
    )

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
import shutil

shutil.copy2(built, BIN)
BIN.chmod(0o755)
STATE["build_seconds"] = round(time.time() - T0, 1)

# --- parity gate: RiRoPE + MTP + base attention on the T4 -----------------
# Run the full parity suite, not a filtered subset: #104 stacked on #103, and
# this is where a CPU/GPU divergence on real hardware would show.

parity_env = {
    **build_env,
    **{k: ENV[k] for k in ("VK_ICD_FILENAMES", "VK_DRIVER_FILES", "WGPU_BACKEND", "RUST_LOG")},
}
parity = run(
    ["cargo", "test", "--release", "--test", "gpu_train_parity", "--", "--ignored", "--nocapture"],
    cwd=str(REPO),
    env=parity_env,
    timeout=2400,
)
parity_text = clean(parity.stdout + parity.stderr)
(LOG_DIR / "parity.log").write_text(parity_text)
log(f"parity rc={parity.returncode}")
print(parity_text[-4000:], flush=True)
STATE["parity"] = [
    ln.strip() for ln in parity_text.splitlines() if ln.startswith(("PARITY", "TRACE", "test result"))
]
STATE["parity_rc"] = parity.returncode
if parity.returncode != 0:
    fail("parity", "gpu_train_parity failed on the T4", parity_text)
# `#[ignore]`-gated: without --ignored this runs zero tests and "passes".
passed_m = re.search(r"test result: ok\. (\d+) passed", parity_text)
if not passed_m or int(passed_m.group(1)) < 1:
    fail("parity", "no parity tests actually ran (expected --ignored)", parity_text)
STATE["parity_passed"] = int(passed_m.group(1))

help_text = run([str(BIN), "train", "--help"], env=ENV).stdout
for flag in ("--mtp-loss-weight", "--rirope-block-size", "--precision", "--device"):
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

# --- data: corpus slice + a 32k tokenizer --------------------------------

corpora = sorted(glob.glob("/kaggle/input/**/corpus.txt", recursive=True))
if not corpora:
    fail("data", "no corpus.txt in /kaggle/input; attach sectionme/ferrisres-pile-60k")
CORPUS_SRC = Path(corpora[0])
with CORPUS_SRC.open("rb") as fh:
    text_bytes = fh.read(4_000_000)
TRAIN_CORPUS = WORK / "smoke-corpus.txt"
TRAIN_CORPUS.write_bytes(text_bytes)

TOK = REPO / "artifacts" / "frs-tokenizer-32k" / "0.1.0" / "tokenizer.json"
if not TOK.exists():
    carried = sorted(glob.glob("/kaggle/input/**/tokenizer.json", recursive=True))
    wanted = [p for p in carried if "32768" in p or "32k" in p]
    if wanted:
        log(f"using carried 32k tokenizer {wanted[0]}")
        TOK = Path(wanted[0])
if not TOK.exists():
    sample = WORK / "tokenizer-sample.txt"
    sample.write_bytes(text_bytes[:2_000_000])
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
    TOK = TOKENIZER_OUT / "tokenizer.json"
    if r.returncode != 0 or not TOK.exists():
        fail("tokenizer", "tokenizer train failed", r.stdout + r.stderr)
STATE["tokenizer"] = str(TOK)

# --- the run: fresh GPU training with MTP + RiRoPE, f32 -------------------

TIMING_RE = re.compile(
    r"step timing: total=([0-9.]+)ms fwd=([0-9.]+) bwd=([0-9.]+) acc=([0-9.]+) "
    r"adam=([0-9.]+) reset=([0-9.]+) refresh=([0-9.]+) \(.*?\) ckpt=([0-9.]+)"
)
LOSS_RE = re.compile(r"step (\d+)/(\d+) loss=([0-9.eE+-]+)")
PARAMS_RE = re.compile(r"^parameters: (\d+) \(hidden")
FIELDS = ["total", "fwd", "bwd", "acc", "adam", "reset", "refresh", "ckpt"]

cmd = [
    str(BIN), "train",
    "--data", str(TRAIN_CORPUS),
    "--data-format", "text",
    "--tokenizer", str(TOK),
    "--hidden-dim", "768",
    "--num-blocks", "2",
    "--block-size", "4",
    "--intermediate", "2048",
    "--heads", "16",
    "--kv-heads", "1",
    "--head-dim", "48",
    "--seq-len", str(SEQ_LEN),
    "--visits", "10",
    "--experts", "2",
    "--tie-embeddings",
    "--batch-size", "1",
    "--learning-rate", "3e-4",
    "--tokens", str(STEP_TOKENS),
    "--seed", "42",
    # The FRTRAIN1 checkpoint is ~1.3 GB, so periodic saves dominate the wall
    # clock. Save once at the end; throughput is reported with ckpt excluded.
    "--checkpoint-every", "40",
    "--output", str(CKPT),
    "--log-every", "1",
    "--device", "gpu",
    # MTP requires f32; RiRoPE is orthogonal. Both are fresh-run features.
    "--precision", "f32",
    "--mtp-loss-weight", str(MTP_WEIGHT),
    "--rirope-block-size", str(RIROPE_BLOCK),
]
log("TRAIN " + " ".join(cmd))
train_log = LOG_DIR / "train.log"
series = []
losses = []
started = time.time()
proc = subprocess.Popen(
    cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=ENV
)
with train_log.open("w") as lf:
    assert proc.stdout is not None
    for raw in proc.stdout:
        line = clean(raw.rstrip("\n"))
        lf.write(line + "\n")
        lf.flush()
        print(line, flush=True)
        pm = PARAMS_RE.search(line)
        if pm:
            STATE["parameters"] = int(pm.group(1))
        lm = LOSS_RE.search(line)
        if lm:
            losses.append({"step": int(lm.group(1)), "total": int(lm.group(2)), "loss": float(lm.group(3))})
        tm = TIMING_RE.search(line)
        if tm:
            series.append({k: (float(v) if v is not None else 0.0) for k, v in zip(FIELDS, tm.groups())})
        if time.time() - started > HARD_STOP_SEC:
            log(f"reached the {HARD_STOP_SEC:.0f}s hard stop; stopping the trainer")
            proc.terminate()
            break
try:
    proc.wait(timeout=180)
except subprocess.TimeoutExpired:
    proc.kill()
    proc.wait(timeout=60)

steady = series[1:] if len(series) > 1 else series
med = {k: round(statistics.median([s[k] for s in steady]), 3) for k in FIELDS} if steady else {}
STATE["steps_measured"] = len(series)
STATE["run_wall_seconds"] = round(time.time() - started, 1)
STATE["median_ms_steady"] = med
STATE["s_per_step"] = round(med["total"] / 1e3, 3) if med.get("total") else None
STATE["tokens_per_s"] = round(SEQ_LEN / STATE["s_per_step"], 2) if STATE.get("s_per_step") else None
# The ~1.3 GB checkpoint dominates steps that write one; report the compute
# rate separately so a checkpoint cadence change does not move the number.
no_ckpt = [s for s in steady if s.get("ckpt", 0.0) < 500.0] or steady
med_no_ckpt = (
    {k: round(statistics.median([s[k] for s in no_ckpt]), 3) for k in FIELDS}
    if no_ckpt
    else {}
)
STATE["median_ms_steady_excl_ckpt"] = med_no_ckpt
STATE["s_per_step_excl_ckpt"] = (
    round(med_no_ckpt["total"] / 1e3, 3) if med_no_ckpt.get("total") else None
)
STATE["tokens_per_s_excl_ckpt"] = (
    round(SEQ_LEN / STATE["s_per_step_excl_ckpt"], 2)
    if STATE.get("s_per_step_excl_ckpt")
    else None
)
STATE["loss_first"] = losses[0] if losses else None
STATE["loss_last"] = losses[-1] if losses else None
STATE["loss_series"] = losses
STATE["exit_code"] = proc.returncode

# --- the only assertions that matter -------------------------------------

if len(losses) < 5:
    fail("train", f"only {len(losses)} loss lines; the run did not measure enough steps", train_log.read_text())
first, last = losses[0]["loss"], losses[-1]["loss"]
if not (first == first and last == last) or last in (float("inf"), float("-inf")):
    fail("train", f"non-finite loss: first={first} last={last}", train_log.read_text())
if not last < first:
    fail("train", f"loss did not fall: first={first} last={last}", train_log.read_text())
STATE["loss_fell"] = True
STATE["loss_delta"] = round(last - first, 6)

# NOTE: the GPU training summary reports `parameter_count =
# options.config.param_count()`, i.e. the base 110,729,480 shape. It does NOT
# include the MTP head (2h + 2h*h), so a growing count is not a valid MTP check
# on this path. MTP is exercised by the parity suite
# (mtp_model_matches_cpu_forward_backward_and_step) and by the trainer building
# the MTP subgraph whenever mtp_loss_weight != 0. Record, do not fail.
STATE["parameter_count"] = STATE.get("parameters")
STATE["parameter_count_is_base_shape"] = STATE.get("parameters") == 110_729_480
STATE["mtp_requested"] = MTP_WEIGHT
STATE["mtp_log_mentions"] = [
    ln.strip()
    for ln in train_log.read_text().splitlines()
    if "mtp" in ln.lower()
][:20]

if not CKPT.exists():
    fail("checkpoint", f"no checkpoint at {CKPT}", train_log.read_text())
STATE["checkpoint"] = str(CKPT)

STATE["status"] = "ok"
STATE["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
write_state()
log("done")
