#!/usr/bin/env python3
"""Train the real Small shape on a T4 with looped depth, top-1 MoE and a tied
head, then export the checkpoint it writes.

This kernel is deliberately not the 1,039-step dense campaign kernel
(`ferrisres-ternary-111m`); it writes its own checkpoint under
/kaggle/working and never touches that output.

The run is bounded by wall clock (RUN_SECONDS, default 18 minutes). The trainer
is asked to checkpoint every 5 steps, so a final export is possible even when
the time budget stops it. Every number reported comes from the process log:

  * `step N/M loss=...`      - loss at the start and end of the measured run
  * `step timing: ...`       - total/fwd/readback/... milliseconds per step
  * `ternary layer: ...`     - per-layer zero fraction and output norm

Before training, the CPU/GPU parity test for the same three features runs on
the T4 and its output is saved with the summary.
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
WORK = Path("/kaggle/working")
REPO = WORK / "ferrisres-src"
LOG_DIR = WORK / "logs"
TOKENIZER_OUT = WORK / "tokenizer-32k"
SUMMARY = WORK / "looped-moe-summary.json"
CKPT = WORK / "looped-moe-111m.ckpt"
EXPORT_PREFIX = WORK / "looped-moe-111m-model"
SEQ_LEN = 1024
RUN_SECONDS = int(os.environ.get("RUN_SECONDS", "1080"))

ANSI = re.compile(r"\x1b\[[0-9;]*m")
T0 = time.time()
STATE = {
    "kernel": "ferrisres-looped-moe-111m-smoke",
    "branch": BRANCH,
    "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "seq_len": SEQ_LEN,
    "run_seconds": RUN_SECONDS,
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
import shutil

shutil.copy2(built, BIN)
BIN.chmod(0o755)
STATE["build_seconds"] = round(time.time() - T0, 1)

# --- parity gate: looped + MoE + tied on the T4 ---------------------------

parity = run(
    [
        "cargo",
        "test",
        "--release",
        "--test",
        "gpu_train_parity",
        "looped_moe_tied",
        "--",
        "--ignored",
        "--nocapture",
    ],
    cwd=str(REPO),
    env={**build_env, **{k: ENV[k] for k in ("VK_ICD_FILENAMES", "VK_DRIVER_FILES", "WGPU_BACKEND", "RUST_LOG")}},
    timeout=1800,
)
parity_text = clean(parity.stdout + parity.stderr)
(LOG_DIR / "parity.log").write_text(parity_text)
log(f"parity rc={parity.returncode}")
print(parity_text[-4000:], flush=True)
STATE["parity"] = [
    ln.strip()
    for ln in parity_text.splitlines()
    if ln.startswith("PARITY") or ln.startswith("TRACE")
]
STATE["parity_rc"] = parity.returncode
if parity.returncode != 0:
    fail("parity", "looped/MoE/tied parity test failed", parity_text)

help_text = run([str(BIN), "train", "--help"], env=ENV).stdout
for flag in ("--visits", "--experts", "--tie-embeddings", "--precision", "--loop-range"):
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
TRAIN_CORPUS = WORK / "looped-corpus.txt"
TRAIN_CORPUS.write_bytes(text_bytes)
# The documented Small shape's 110,729,480 parameters assume a 32,768-token
# vocabulary. The repo's pinned artifact is exactly that; a tokenizer carried
# from an input dataset has a different vocabulary (27,734 in the first run)
# and would train a different, smaller model.
TOK = REPO / "artifacts" / "frs-tokenizer-32k" / "0.1.0" / "tokenizer.json"
if not TOK.exists():
    carried = sorted(glob.glob("/kaggle/input/**/tokenizer.json", recursive=True))
    wanted = [
        p for p in carried if "32768" in p or "32k" in p
    ]
    if wanted:
        log(f"using carried 32k tokenizer {wanted[0]}")
        TOK = Path(wanted[0])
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
    TOK = TOKENIZER_OUT / "tokenizer.json"
    if r.returncode != 0 or not TOK.exists():
        fail("tokenizer", "tokenizer train failed", r.stdout + r.stderr)
STATE["tokenizer"] = str(TOK)

# --- the run ---------------------------------------------------------------

TIMING_RE = re.compile(
    r"step timing: total=([0-9.]+)ms fwd=([0-9.]+) (?:readback=([0-9.]+) ce=([0-9.]+) )?"
    r"bwd=([0-9.]+) acc=([0-9.]+) opt=([0-9.]+) ckpt=([0-9.]+)"
)
LOSS_RE = re.compile(r"step (\d+)/(\d+) loss=([0-9.eE+-]+)")
PARAMS_RE = re.compile(r"^parameters: (\d+) \(hidden")
LAYER_RE = re.compile(
    r"ternary layer: step=(\d+) layer=(\d+) zero_fraction=([0-9.]+) output_norm=([0-9.]+)"
)
FIELDS = ["total", "fwd", "readback", "ce", "bwd", "acc", "opt", "ckpt"]

COMMON = [
    str(BIN), "train",
    "--data", str(TRAIN_CORPUS),
    "--data-format", "text",
    "--tokenizer", str(TOK),
    "--hidden-dim", "768",
    "--num-blocks", "2",
    "--block-size", "4",
    # The documented Small layout: FFN 2048, 16 Q heads of width 48, one KV
    # head, tied head. The CLI defaults (4*hidden FFN, no MQA) would build a
    # different ~176M model, not the 110.7M one this task is about.
    "--intermediate", "2048",
    "--heads", "16",
    "--kv-heads", "1",
    "--head-dim", "48",
    "--target-params", "111000000",
    "--seq-len", str(SEQ_LEN),
    "--experts", "2",
    "--tie-embeddings",
    "--batch-size", "1",
    "--learning-rate", "3e-4",
    "--epochs", "1",
    "--seed", "42",
    "--checkpoint-every", "5",
    "--log-every", "1",
    "--device", "gpu",
    "--precision", "ternary",
    "--ternary-group-size", "64",
]

# R5 acceptance: at equal tokens, does looping only the middle layers hold loss
# against looping the whole stack? Both arms run the same hyper-parameters and
# the same token budget; the only difference is the loop scope. Arm A loops the
# whole stack; arm B loops layers 2..6 (the middle of the 8-layer stack) only.
# Each arm gets its own checkpoint and loss curve; the summary records both.
ARMS = {
    "A_whole_stack": {"visits": "10", "loop_range": None},
    "B_middle_only": {"visits": "10", "loop_range": "2..6"},
}


def run_arm(name, spec):
    """Run one training arm under the shared wall-clock budget and return its
    parsed metrics. Each arm writes its own checkpoint and loss curve."""
    ckpt = WORK / f"looped-moe-111m-{name}.ckpt"
    cmd = COMMON + [
        "--visits", spec["visits"],
        "--output", str(ckpt),
    ]
    if spec["loop_range"]:
        cmd += ["--loop-range", spec["loop_range"]]
    log(f"ARM {name}: " + " ".join(cmd))
    train_log = LOG_DIR / f"train-{name}.log"
    series = []
    losses = []
    layers = {}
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
            print(f"[{name}] {line}", flush=True)
            pm = PARAMS_RE.search(line)
            if pm:
                STATE["parameters"] = int(pm.group(1))
            lm = LOSS_RE.search(line)
            if lm:
                losses.append({"step": int(lm.group(1)), "total": int(lm.group(2)), "loss": float(lm.group(3))})
            tm = TIMING_RE.search(line)
            if tm:
                series.append({k: (float(v) if v is not None else 0.0) for k, v in zip(FIELDS, tm.groups())})
            ym = LAYER_RE.search(line)
            if ym:
                layers[int(ym.group(2))] = {
                    "step": int(ym.group(1)),
                    "zero_fraction": float(ym.group(3)),
                    "output_norm": float(ym.group(4)),
                }
            if time.time() - started > RUN_SECONDS:
                log(f"[{name}] reached the {RUN_SECONDS}s budget; stopping the trainer")
                proc.terminate()
                break
    try:
        proc.wait(timeout=180)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=60)

    steady = series[1:] if len(series) > 1 else series
    med = {k: round(statistics.median([s[k] for s in steady]), 3) for k in FIELDS} if steady else {}
    return {
        "checkpoint": str(ckpt),
        "checkpoint_exists": ckpt.exists(),
        "steps_measured": len(series),
        "run_wall_seconds": round(time.time() - started, 1),
        "median_ms_steady": med,
        "s_per_step": round(med["total"] / 1e3, 3) if med.get("total") else None,
        "tokens_per_s": round(SEQ_LEN / (med["total"] / 1e3), 2) if med.get("total") else None,
        "loss_first": losses[0] if losses else None,
        "loss_last": losses[-1] if losses else None,
        "loss_series": losses,
        "ternary_layers_last": layers,
        "exit_code": proc.returncode,
    }


STATE["arms"] = {}
for arm_name, arm_spec in ARMS.items():
    STATE["arms"][arm_name] = run_arm(arm_name, arm_spec)
    write_state()

# Keep the whole-stack arm as the primary checkpoint/export target so the
# existing export step and summary keys stay meaningful.
primary = STATE["arms"]["A_whole_stack"]
STATE["steps_measured"] = primary["steps_measured"]
STATE["run_wall_seconds"] = primary["run_wall_seconds"]
STATE["median_ms_steady"] = primary["median_ms_steady"]
STATE["s_per_step"] = primary["s_per_step"]
STATE["tokens_per_s"] = primary["tokens_per_s"]
STATE["loss_first"] = primary["loss_first"]
STATE["loss_last"] = primary["loss_last"]
STATE["loss_series"] = primary["loss_series"]
STATE["ternary_layers_last"] = primary["ternary_layers_last"]
STATE["exit_code"] = primary["exit_code"]
CKPT = Path(primary["checkpoint"])

# --- export the checkpoint the run actually wrote --------------------------

if not CKPT.exists():
    fail("export", f"no checkpoint at {CKPT}; the run stopped before the first save", "")

r = run(
    [str(BIN), "export", "--checkpoint", str(CKPT), "--output", str(EXPORT_PREFIX)],
    env=ENV,
    timeout=1800,
)
(LOG_DIR / "export.log").write_text(r.stdout + r.stderr)
log(f"export rc={r.returncode}")
print(r.stdout[-4000:], flush=True)
if r.returncode != 0:
    fail("export", "export of the looped/MoE/tied checkpoint failed", r.stdout + r.stderr)
try:
    STATE["export_report"] = json.loads(clean(r.stdout)[clean(r.stdout).find("{") :])
except Exception:
    STATE["export_raw"] = clean(r.stdout)[-4000:]
STATE["export_files"] = sorted(
    str(p) for p in WORK.glob("looped-moe-111m-model.*")
)

STATE["status"] = "ok"
STATE["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
write_state()
log("done")
