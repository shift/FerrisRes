#!/usr/bin/env python3
"""Conservative 111M (`frs-s`) GPU gate on one T4, with MTP + RiRoPE.

This is the *gate* before the first real 111M pretrain. It answers, in one
short session, whether the shipping shape trains end to end on a T4 with the
features the plan now requires:

  1. The CPU/GPU parity suite still passes on real hardware, 5/5: the looped
     MoE, checkpointed visits, tiny model, MTP and RiRoPE cases.
  2. `train --device gpu --precision f32 --chat-template agentic --vocab 32768`
     accepts the 8-layer tied 111M shape plus `--mtp-loss-weight 0.5
     --rirope-block-size 8` on the agentic corpus.
  3. Loss falls and a checkpoint is written.
  4. Throughput (s/step, tokens/s) sizes the next run.

The corpus is regenerated in-kernel:
`scripts/agentic_corpus/generate.py` is repo-only, deterministic and needs no
dataset. No dataset_sources are attached.

Deliberately conservative: seq 512, batch 4, 2M tokens (about one epoch over
the ~1.7M-token corpus). This is a gate, not the shipping pretrain. MTP and
RiRoPE are fresh-run only, so this kernel never passes `--resume`.

Training only: no inference/decode is run here.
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
import time
from pathlib import Path

REPO_URL = "https://github.com/shift/ferrisres.git"
BRANCH = "feat/agentic-vision-tools"
# Tokenizer 0.2.0 must be in the cloned tree, and this commit must be an
# ancestor of the branch tip. The commit is fetched only to prove ancestry.
ANCESTOR_COMMIT = os.environ.get(
    "FERRISRES_ANCESTOR_COMMIT", "6e70e68839574ef992439c97ac24cb28639bc2e7"
)
TOKENIZER_REL = "artifacts/frs-tokenizer-32k/0.2.0/tokenizer.json"
EXPECTED_TOKENIZER_SHA = (
    "1e92eeeb5e9caf4234752a51386ea5ad8d472a0a74e7e40e447cc7a8353e4424"
)

WORK = Path("/kaggle/working")
REPO = WORK / "ferrisres-src"
LOG_DIR = WORK / "logs"
SUMMARY = WORK / "frs-s-gate-summary.json"
CKPT = WORK / "frs-s-gate.ckpt"
CORPUS_DIR = REPO / "runs" / "frs-s-agentic-32k"
TRAIN_JSONL = CORPUS_DIR / "train.jsonl"
TOKENIZER = REPO / TOKENIZER_REL

SEQ_LEN = int(os.environ.get("SEQ_LEN", "512"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "4"))
TRAIN_TOKENS = int(os.environ.get("TRAIN_TOKENS", "2000000"))
MTP_WEIGHT = os.environ.get("MTP_WEIGHT", "0.5")
RIROPE_BLOCK = os.environ.get("RIROPE_BLOCK", "8")
# Leave room for the build, parity suite, corpus generation and checkpoints.
HARD_STOP_SEC = float(os.environ.get("HARD_STOP_SEC", str(5 * 3600)))

ANSI = re.compile(r"\x1b\[[0-9;]*m")
T0 = time.time()
STATE = {
    "kernel": "ferrisres-frs-s-gate-v1",
    "branch": BRANCH,
    "ancestor_commit": ANCESTOR_COMMIT,
    "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "config": {
        "seq_len": SEQ_LEN,
        "batch_size": BATCH_SIZE,
        "train_tokens": TRAIN_TOKENS,
        "mtp_loss_weight": MTP_WEIGHT,
        "rirope_block_size": RIROPE_BLOCK,
        "precision": "f32",
        "device": "gpu",
        "chat_template": "agentic",
        "vocab": 32768,
    },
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
        "libnvidia-gl-580-server build-essential pkg-config libssl-dev cmake curl git zstd python3 2>&1 | tail -20",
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

# Tokenizer 0.2.0 must exist in this exact tree and hash to the documented file.
if not TOKENIZER.exists():
    fail("tokenizer", f"missing tokenizer artefact {TOKENIZER}")
tokenizer_sha = hashlib.sha256(TOKENIZER.read_bytes()).hexdigest()
STATE["tokenizer"] = str(TOKENIZER.relative_to(REPO))
STATE["tokenizer_sha256"] = tokenizer_sha
if tokenizer_sha != EXPECTED_TOKENIZER_SHA:
    fail(
        "tokenizer",
        f"tokenizer.json sha256 {tokenizer_sha} != expected {EXPECTED_TOKENIZER_SHA}",
    )

# Prove the tokenizer commit is an ancestor of the branch tip. A depth-1
# clone has no history, so deepen the *metadata* (the repository is small:
# ~441 commits / ~6 MB) enough to make the ancestry check real. The working
# tree stays at the depth-1 tip.
r = run(
    ["git", "-C", str(REPO), "fetch", "--deepen=2000", "origin", BRANCH],
    timeout=900,
)
if r.returncode != 0:
    fail("clone", f"cannot deepen history for the ancestry check: {r.stdout + r.stderr}")
anc = subprocess.run(
    ["git", "-C", str(REPO), "merge-base", "--is-ancestor", ANCESTOR_COMMIT, "HEAD"],
    capture_output=True,
    text=True,
)
if anc.returncode != 0:
    fail(
        "clone",
        f"{ANCESTOR_COMMIT} is not an ancestor of HEAD {head}: {anc.stderr}",
    )
STATE["ancestor_is_ancestor"] = True
log(f"{ANCESTOR_COMMIT} is an ancestor of {head}")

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

# --- parity gate: all five GPU/CPU parity cases ---------------------------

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
STATE["parity_rc"] = parity.returncode
STATE["parity"] = [
    ln.strip() for ln in parity_text.splitlines() if ln.startswith(("PARITY", "TRACE", "test result"))
]
if parity.returncode != 0:
    fail("parity", "gpu_train_parity failed on the T4", parity_text)
passed_m = re.search(r"test result: ok\. (\d+) passed", parity_text)
if not passed_m:
    fail("parity", "no `test result: ok` line; expected five --ignored parity tests", parity_text)
passed = int(passed_m.group(1))
STATE["parity_passed"] = passed
if passed != 5:
    fail("parity", f"expected 5/5 parity tests, got {passed}/5", parity_text)
log("parity 5/5")

help_text = run([str(BIN), "train", "--help"], env=ENV).stdout
for flag in (
    "--mtp-loss-weight",
    "--rirope-block-size",
    "--precision",
    "--device",
    "--chat-template",
):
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

# --- data: regenerate the repo-only agentic corpus -------------------------

r = run(
    [sys.executable, "scripts/agentic_corpus/generate.py", "--out", "runs/frs-s-agentic-32k"],
    cwd=str(REPO),
    env=ENV,
    timeout=1800,
)
(LOG_DIR / "corpus-generate.log").write_text(r.stdout + r.stderr)
log(f"corpus generate rc={r.returncode}")
if r.returncode != 0 or not TRAIN_JSONL.exists():
    fail("data", "agentic corpus generation failed", r.stdout + r.stderr)

corpus_summary = {}
corpus_json = CORPUS_DIR / "corpus.json"
if corpus_json.exists():
    corpus_summary = json.loads(corpus_json.read_text())
STATE["corpus"] = {
    "dir": str(CORPUS_DIR),
    "train_jsonl": str(TRAIN_JSONL),
    "train_bytes": TRAIN_JSONL.stat().st_size,
    "records": corpus_summary.get("records"),
    "train_records": corpus_summary.get("train_records"),
    "val_records": corpus_summary.get("val_records"),
    "corpus_sha256": corpus_summary.get("corpus_sha256"),
    "regenerated_in_kernel": True,
}
log(
    f"corpus {STATE['corpus']['train_bytes']} bytes, "
    f"{STATE['corpus']['records']} records, sha256 {STATE['corpus']['corpus_sha256']}"
)

# --- the run: fresh 111M f32 GPU training with MTP + RiRoPE ----------------

TIMING_RE = re.compile(
    r"step timing: total=([0-9.]+)ms fwd=([0-9.]+) bwd=([0-9.]+) acc=([0-9.]+) "
    r"adam=([0-9.]+) reset=([0-9.]+) refresh=([0-9.]+) \(.*?\) ckpt=([0-9.]+)"
)
LOSS_RE = re.compile(r"step (\d+)/(\d+) loss=([0-9.eE+-]+)")
PARAMS_RE = re.compile(r"^parameters: (\d+) \(hidden")
FIELDS = ["total", "fwd", "bwd", "acc", "adam", "reset", "refresh", "ckpt"]


def train(batch_size, output, token_target):
    cmd = [
        str(BIN), "train",
        "--data", str(TRAIN_JSONL),
        "--data-format", "jsonl",
        "--tokenizer", str(TOKENIZER),
        "--chat-template", "agentic",
        "--vocab", "32768",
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
        "--mtp-loss-weight", str(MTP_WEIGHT),
        "--rirope-block-size", str(RIROPE_BLOCK),
        "--seq-len", str(SEQ_LEN),
        "--batch-size", str(batch_size),
        "--learning-rate", "3e-4",
        "--tokens", str(token_target),
        "--seed", "42",
        # One save per 200 steps; the final save is what the gate requires.
        "--checkpoint-every", "200",
        "--output", str(output),
        "--log-every", "10",
        "--device", "gpu",
        "--target-params", "111000000",
    ]
    log("TRAIN " + " ".join(cmd))
    train_log = LOG_DIR / f"train-b{batch_size}.log"
    losses = []
    series = []
    started = time.time()
    hard_stopped = False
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
                series.append({k: float(v) for k, v in zip(FIELDS, tm.groups())})
            if time.time() - started > HARD_STOP_SEC:
                log(f"reached the {HARD_STOP_SEC:.0f}s hard stop; stopping the trainer")
                proc.terminate()
                hard_stopped = True
                break
    try:
        proc.wait(timeout=180)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=60)

    steady = series[1:] if len(series) > 1 else series
    med = {k: round(statistics.median([s[k] for s in steady]), 3) for k in FIELDS} if steady else {}
    no_ckpt = [s for s in steady if s.get("ckpt", 0.0) < 500.0] or steady
    med_no_ckpt = (
        {k: round(statistics.median([s[k] for s in no_ckpt]), 3) for k in FIELDS}
        if no_ckpt
        else {}
    )
    s_per_step = round(med["total"] / 1e3, 3) if med.get("total") else None
    s_per_step_excl = round(med_no_ckpt["total"] / 1e3, 3) if med_no_ckpt.get("total") else None
    tokens_per_step = batch_size * SEQ_LEN
    checkpoint_ok = Path(output).exists()
    # A clean finish is best. A hard-stop is accepted only when it left a
    # checkpoint and enough loss lines to judge the trend; the gate is then
    # explicitly marked as truncated.
    ok = bool(losses) and (
        (proc.returncode == 0 and not hard_stopped)
        or (hard_stopped and checkpoint_ok and len(losses) >= 5)
    )
    return {
        "batch_size": batch_size,
        "exit_code": proc.returncode,
        "hard_stopped": hard_stopped,
        "ok": ok,
        "losses": losses,
        "steps_measured": len(series),
        "run_wall_seconds": round(time.time() - started, 1),
        "median_ms_steady": med,
        "s_per_step": s_per_step,
        "tokens_per_s": round(tokens_per_step / s_per_step, 2) if s_per_step else None,
        "median_ms_steady_excl_ckpt": med_no_ckpt,
        "s_per_step_excl_ckpt": s_per_step_excl,
        "tokens_per_s_excl_ckpt": (
            round(tokens_per_step / s_per_step_excl, 2) if s_per_step_excl else None
        ),
        "log": str(train_log),
    }


attempts = []
chosen = None
for batch in sorted({BATCH_SIZE, 4, 2, 1}, reverse=True):
    if batch > BATCH_SIZE:
        continue
    output = CKPT if batch == BATCH_SIZE else WORK / f"frs-s-gate-b{batch}.ckpt"
    result = train(batch, output, TRAIN_TOKENS)
    # Keep only the compact fields in the summary; the loss list is stored once.
    attempts.append(
        {k: v for k, v in result.items() if k not in ("losses", "median_ms_steady", "median_ms_steady_excl_ckpt")}
    )
    STATE["attempts"] = attempts
    write_state()
    if result["ok"]:
        chosen = result
        chosen["checkpoint"] = str(output)
        break
    log(f"batch {batch} did not complete cleanly; trying a smaller batch")

if chosen is None:
    fail("train", "no batch size completed the gate; see logs", json.dumps(attempts, indent=2))

losses = chosen["losses"]
if len(losses) < 5:
    fail("train", f"only {len(losses)} loss lines; the run did not measure enough steps")
first, last = losses[0]["loss"], losses[-1]["loss"]
if not (first == first and last == last) or last in (float("inf"), float("-inf")):
    fail("train", f"non-finite loss: first={first} last={last}")
if not last < first:
    fail("train", f"loss did not fall: first={first} last={last}")

if not Path(chosen["checkpoint"]).exists():
    fail("checkpoint", f"no checkpoint at {chosen['checkpoint']}")

STATE["status"] = "ok"
STATE["chosen_batch_size"] = chosen["batch_size"]
STATE["steps_measured"] = chosen["steps_measured"]
STATE["run_wall_seconds"] = chosen["run_wall_seconds"]
STATE["run_hard_stopped"] = chosen["hard_stopped"]
STATE["median_ms_steady"] = chosen["median_ms_steady"]
STATE["s_per_step"] = chosen["s_per_step"]
STATE["tokens_per_s"] = chosen["tokens_per_s"]
STATE["median_ms_steady_excl_ckpt"] = chosen["median_ms_steady_excl_ckpt"]
STATE["s_per_step_excl_ckpt"] = chosen["s_per_step_excl_ckpt"]
STATE["tokens_per_s_excl_ckpt"] = chosen["tokens_per_s_excl_ckpt"]
STATE["loss_first"] = losses[0]
STATE["loss_last"] = losses[-1]
STATE["loss_series"] = losses
STATE["loss_fell"] = True
STATE["loss_delta"] = round(last - first, 6)
STATE["checkpoint"] = chosen["checkpoint"]
STATE["checkpoint_bytes"] = Path(chosen["checkpoint"]).stat().st_size
STATE["exit_code"] = chosen["exit_code"]

# The GPU summary reports the base shape (110,729,480). The MTP head is
# exercised by the parity suite and by the trainer building the subgraph; a
# larger printed count is not expected on this path. Record, do not fail.
STATE["parameter_count"] = STATE.get("parameters")
STATE["parameter_count_is_base_shape"] = STATE.get("parameters") == 110_729_480
STATE["mtp_expected_total_with_head"] = 111_910_664
STATE["mtp_log_mentions"] = [
    ln.strip()
    for ln in Path(chosen["log"]).read_text().splitlines()
    if "mtp" in ln.lower()
][:20]
STATE["training_only"] = True
STATE["val_data"] = None
STATE["val_note"] = (
    "No --val-data: val.jsonl must first be packed to a u16 shard with "
    "`ferrisres corpus build`; see docs/research/111m-first-run-plan.md §3.1."
)

STATE["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
write_state()
log("done")
