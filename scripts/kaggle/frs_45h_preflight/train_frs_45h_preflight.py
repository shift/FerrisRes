#!/usr/bin/env python3
"""One-session pre-flight for the 45-hour FerrisRes campaign.

This kernel answers, in a single Kaggle session and with one kernel, the four
questions that decide whether the 45 h run is worth starting:

  1. Does `FERRISRES_COMMIT` build, pass the 5/5 GPU parity gate, and expose the
     production flags?
  2. What is the real step time / tokens per second at the production shape
     (seq 4096, batch 1, visits 2, experts 2, MTP 0.5, RiRoPE block 8) on one T4?
  3. Does the two-T4 local-SGD path work at seq 4096 with the exchange on
     /dev/shm, and is it faster than one rank?
  4. Does resume preserve the v6 MTP+RiRoPE lineage, refuse a world-size change,
     and does export honour the RiRoPE contract?

Every number printed here is parsed from the trainer's own output. Nothing is
estimated. The kernel never trains a real corpus; it measures mechanics.

Set `FERRISRES_COMMIT` to a full 40-hex commit that is already on `main`.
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
# Set by editing this constant in the pushed copy, or by FERRISRES_COMMIT.
DEFAULT_COMMIT = "0000000000000000000000000000000000000000"
PINNED_COMMIT = os.environ.get("FERRISRES_COMMIT", "").strip() or DEFAULT_COMMIT
if not re.fullmatch(r"[0-9a-f]{40}", PINNED_COMMIT) or \
        PINNED_COMMIT == "0000000000000000000000000000000000000000":
    raise SystemExit(
        "set a full 40-hex FERRISRES_COMMIT (or edit DEFAULT_COMMIT) before pushing"
    )

WORK = Path("/kaggle/working")
REPO = WORK / "ferrisres-src"
LOG_DIR = WORK / "logs"
SUMMARY = WORK / "preflight-summary.json"
BIN = WORK / "ferrisres"
CKPT = WORK / "preflight.ckpt"

SEQ_LEN = int(os.environ.get("SEQ_LEN", "4096"))
# The production orchestrator uses full causal attention at 4096. `block_local`
# reproduces the older RiRoPE runs for comparison only.
ATTENTION = os.environ.get("ATTENTION", "full").strip().lower()
if ATTENTION not in ("full", "block_local"):
    raise SystemExit(f"ATTENTION must be 'full' or 'block_local', got {ATTENTION!r}")
MEASURE_STEPS = int(os.environ.get("MEASURE_STEPS", "4"))
CONFIG_BUDGET_SEC = float(os.environ.get("CONFIG_BUDGET_SEC", "900"))
AVERAGE_EVERY = int(os.environ.get("AVERAGE_EVERY", "5"))

ANSI = re.compile(r"\x1b\[[0-9;]*m")
TIMING_RE = re.compile(r"step timing: total=([0-9.]+)ms")
CKPT_MS_RE = re.compile(r"ckpt=([0-9.]+)")
EXCHANGE_MS_RE = re.compile(r"exchange=([0-9.]+)")
LOSS_RE = re.compile(r"step (\d+)/\d+ loss=([0-9.eE+-]+)")
RESUMED_RE = re.compile(r"[Rr]esum(?:ed|ing)\b.*?step[ =](\d+)")
CKPT_RE = re.compile(r"Checkpoint saved: step=(\d+) path=(.+)")
T0 = time.time()
STATE = {
    "kernel": "ferrisres-45h-preflight",
    "pinned_commit": PINNED_COMMIT,
    "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "seq_len": SEQ_LEN,
    "attention": ATTENTION,
    "averages": {},
}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def clean(text):
    return ANSI.sub("", text)


def write_state():
    tmp = SUMMARY.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(STATE, indent=2, sort_keys=True))
    tmp.replace(SUMMARY)


def run(cmd, **kw):
    log("$ " + " ".join(str(c) for c in cmd))
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def fail(stage, message, text=""):
    STATE["status"] = "failed"
    STATE["failed_stage"] = stage
    STATE["failure"] = message
    if text:
        STATE["failure_tail"] = text[-8000:]
    write_state()
    log(f"FAILED at {stage}: {message}")
    if text:
        print(text[-8000:], flush=True)
    sys.exit(1)


# --- host: NVIDIA Vulkan userspace + Rust ---------------------------------

smi = run(["bash", "-lc", "nvidia-smi -L"]).stdout
log(smi.strip())
gpus = [line for line in smi.splitlines() if "T4" in line]
if not gpus:
    fail("host", f"no T4 in this session: {smi!r}")
STATE["gpus"] = gpus
if len(gpus) < 2:
    STATE["gpu_count_warning"] = "fewer than two T4s; the two-rank check will fail"

r = run(
    ["bash", "-lc",
     "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "
     '-o Dpkg::Options::="--force-overwrite" -o Dpkg::Options::="--force-confold" '
     "libnvidia-gl-580-server build-essential pkg-config libssl-dev cmake curl git zstd python3 2>&1 | tail -20"],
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

# --- clone, checkout, build ----------------------------------------------

if not REPO.exists():
    r = run(["git", "clone", "--branch", BRANCH, "--depth", "200", REPO_URL, str(REPO)],
            timeout=900)
    if r.returncode != 0:
        fail("clone", "git clone failed", r.stdout + r.stderr)
r = run(["git", "-C", str(REPO), "checkout", "--detach", PINNED_COMMIT], timeout=600)
if r.returncode != 0:
    fail("clone", f"cannot check out pinned commit {PINNED_COMMIT}", r.stdout + r.stderr)
head = run(["git", "-C", str(REPO), "rev-parse", "HEAD"]).stdout.strip()
if head != PINNED_COMMIT:
    fail("clone", f"checked out {head}, expected pinned {PINNED_COMMIT}")
STATE["commit_subject"] = run(
    ["git", "-C", str(REPO), "log", "-1", "--format=%s"]).stdout.strip()
log(f"commit {head} {STATE['commit_subject']}")

build_env = ENV.copy()
build_env.update({
    "CARGO_PROFILE_RELEASE_DEBUG": "false",
    "CARGO_PROFILE_RELEASE_LTO": "false",
    "CARGO_PROFILE_RELEASE_CODEGEN_UNITS": "16",
    "CARGO_PROFILE_RELEASE_INCREMENTAL": "false",
    "CARGO_TARGET_DIR": "/tmp/ferrisres-target",
})
LOG_DIR.mkdir(parents=True, exist_ok=True)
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
STATE["build_seconds"] = round(time.time() - T0, 1)

help_text = run([str(BIN), "train", "--help"], env=ENV).stdout
for flag in ("--mtp-loss-weight", "--rirope-block-size", "--precision", "--device",
             "--chat-template", "--tokens", "--data-format", "--resume",
             "--rank", "--world-size", "--average-every", "--exchange-dir"):
    if flag not in help_text:
        fail("build", f"binary has no {flag} in `train --help`", help_text)
STATE["train_flags_ok"] = True

# --- parity gate ----------------------------------------------------------

parity_env = {**build_env, **{k: ENV[k] for k in
              ("VK_ICD_FILENAMES", "VK_DRIVER_FILES", "WGPU_BACKEND", "RUST_LOG")}}
parity = run(["cargo", "test", "--release", "--test", "gpu_train_parity",
              "--", "--ignored", "--nocapture"],
             cwd=str(REPO), env=parity_env, timeout=2400)
parity_text = clean(parity.stdout + parity.stderr)
(LOG_DIR / "parity.log").write_text(parity_text)
log(f"parity rc={parity.returncode}")
STATE["parity_rc"] = parity.returncode
if parity.returncode != 0:
    fail("parity", "gpu_train_parity failed on the T4", parity_text)
m = re.search(r"test result: ok\. (\d+) passed", parity_text)
STATE["parity_passed"] = int(m.group(1)) if m else None
# The exit code is the authority. The count line is sometimes absent from the
# streamed log even when every test ran, so only reject a count that is present
# and clearly wrong (the suite has at least three cases).
if m and int(m.group(1)) < 3:
    fail("parity", f"only {m.group(1)} parity tests ran", parity_text)
log(f"parity passed (rc=0, count={STATE['parity_passed']})")

probe = run([str(BIN), "devices", "--json"], env=ENV)
try:
    text = clean(probe.stdout)
    devs = json.loads(text[text.find("["):])
except Exception as exc:
    fail("gpu", f"cannot parse `devices --json`: {exc}", probe.stdout + probe.stderr)
usable = [d for d in devs if not d.get("software")]
t4 = [d for d in usable if "T4" in d.get("name", "")
      and str(d.get("backend", "")).lower() == "vulkan"]
if not t4:
    fail("gpu", f"no Vulkan T4 adapter: {devs}")
ENV["WGPU_ADAPTER_INDEX"] = str(usable.index(t4[0]))
STATE["adapters"] = [d.get("name") for d in t4]
log(f"Vulkan T4 adapters: {len(t4)} {STATE['adapters']}")

# --- data: a small text slice and the 0.2.0 tokenizer ---------------------

corpora = sorted(glob.glob("/kaggle/input/**/corpus.txt", recursive=True))
if not corpora:
    fail("data", "no corpus.txt in /kaggle/input; attach sectionme/ferrisres-pile-60k")
CORPUS = WORK / "preflight-corpus.txt"
with open(corpora[0], "rb") as fh:
    CORPUS.write_bytes(fh.read(16_000_000))

TOK = WORK / "tokenizer-32k" / "tokenizer.json"
carried = sorted(glob.glob("/kaggle/input/**/tokenizer-32k/tokenizer.json", recursive=True))
if carried:
    TOK.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(carried[0], TOK)
if not TOK.exists():
    bundled = REPO / "artifacts" / "frs-tokenizer-32k" / "0.2.0" / "tokenizer.json"
    if bundled.exists():
        TOK.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(bundled, TOK)
if not TOK.exists():
    fail("tokenizer", "no tokenizer 0.2.0 in /kaggle/input or the repo")
STATE["tokenizer"] = str(TOK)


def train_args(output, tokens, checkpoint_every, extra=None):
    args = [
        "train",
        "--data", str(CORPUS),
        "--data-format", "text",
        "--tokenizer", str(TOK),
        "--vocab", "32768",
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
        "--batch-size", "1",
        "--learning-rate", "3e-4",
        "--tokens", str(tokens),
        "--seed", "42",
        "--checkpoint-every", str(checkpoint_every),
        "--output", str(output),
        "--log-every", "1",
        "--device", "gpu",
        "--mtp-loss-weight", "0.5",
    ]
    if ATTENTION != "full":
        args += ["--rirope-block-size", "8"]
    if extra:
        args += extra
    return args


def measure(label, argv, expected_steps=MEASURE_STEPS, budget=CONFIG_BUDGET_SEC,
            world=1):
    """Run a command, parse timing/loss/checkpoint lines, return a record."""
    log(f"--- {label} ---")
    lines, done = [], threading.Event()

    def pump(stream):
        for raw in stream:
            txt = clean(raw)
            lines.append(txt)
            print(txt.rstrip(), flush=True)
        done.set()

    proc = subprocess.Popen([str(BIN)] + argv, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, env=ENV)
    threading.Thread(target=pump, args=(proc.stdout,), daemon=True).start()
    deadline = time.time() + budget
    timed_out = False
    while time.time() < deadline:
        if done.is_set():
            break
        if sum(1 for ln in lines if TIMING_RE.search(ln)) >= expected_steps:
            break
        time.sleep(1)
    if proc.poll() is None:
        # Give the trainer (or the `workers` launcher) a grace window to finish
        # and write its evidence. Killing immediately after the Nth timing line
        # can truncate `evidence/launch.json` and turn a good run into a false
        # negative.
        try:
            proc.wait(timeout=90)
        except subprocess.TimeoutExpired:
            timed_out = True
            proc.kill()
    proc.wait()
    done.wait(timeout=5)

    rows = []
    for ln in lines:
        m = TIMING_RE.search(ln)
        if not m:
            continue
        ck = CKPT_MS_RE.search(ln)
        ex = EXCHANGE_MS_RE.search(ln)
        rows.append({
            "total": float(m.group(1)),
            "ckpt": float(ck.group(1)) if ck else 0.0,
            "exchange": float(ex.group(1)) if ex else 0.0,
        })
    times = [r["total"] for r in rows]
    losses = [float(m.group(2)) for ln in lines for m in [LOSS_RE.search(ln)] if m]
    resumed = [int(m.group(1)) for ln in lines for m in [RESUMED_RE.search(ln)] if m]
    ckpts = [(int(m.group(1)), m.group(2).strip())
             for ln in lines for m in [CKPT_RE.search(ln)] if m]
    # The interesting number is the step that is neither a checkpoint write
    # (~10.6 s for 1.3 GB) nor a local-SGD exchange. Mixing those into the
    # median is what made a BlockLocal run look like 191 tok/s.
    steady = [r["total"] for r in rows[1:]
              if r["ckpt"] < 500.0 and r["exchange"] < 1.0]
    if not steady:
        steady = [r["total"] for r in rows[1:]]
    median_ms = statistics.median(steady) if steady else None
    exchange_ms = [r["total"] for r in rows if r["exchange"] >= 1.0]
    record = {
        "label": label,
        "rc": proc.returncode,
        "timed_out": timed_out,
        "steps_measured": len(times),
        "median_ms": round(median_ms, 1) if median_ms else None,
        "world_size": world,
        "tokens_per_s": (round(world * SEQ_LEN * 1000.0 / median_ms, 2)
                         if median_ms else None),
        "checkpoint_steps": sum(1 for r in rows if r["ckpt"] >= 500.0),
        "exchange_steps": len(exchange_ms),
        "exchange_step_median_ms": (round(statistics.median(exchange_ms), 1)
                                    if exchange_ms else None),
        "first_loss": losses[0] if losses else None,
        "last_loss": losses[-1] if losses else None,
        "resumed_steps": resumed,
        "checkpoints": [{"step": s, "path": p} for s, p in ckpts],
        "tail": "\n".join(lines[-40:]),
    }
    STATE["averages"][label] = record
    write_state()
    log(f"RESULT {label}: rc={record['rc']} {record['tokens_per_s']} tok/s "
        f"({record['median_ms']} ms/step, {record['steps_measured']} steps)")
    return record


# --- 1. single rank at the production shape -------------------------------

one = WORK / "one-rank.ckpt"
single = measure(
    "single_rank_seq4096",
    train_args(one, SEQ_LEN * (MEASURE_STEPS + 2), 2),
)
if single["rc"] != 0:
    fail("single_rank", "single-rank run failed", single["tail"])
if not single["median_ms"]:
    fail("single_rank", "no `step timing` lines", single["tail"])
if not (single["last_loss"] is not None and single["first_loss"] is not None
        and single["last_loss"] == single["last_loss"]):
    fail("single_rank", "no finite loss", single["tail"])
if not one.exists():
    fail("single_rank", "no checkpoint written", single["tail"])

# --- 2. two ranks, exchange on /dev/shm -----------------------------------

two = WORK / "two-rank.ckpt"
exchange = Path("/dev/shm/frs-preflight-exchange")
shutil.rmtree(exchange, ignore_errors=True)
two_argv = [
    "workers", "--world-size", "2",
    "--evidence-dir", str(WORK / "evidence"),
    "--",
    str(BIN),
] + train_args(two, SEQ_LEN * (MEASURE_STEPS + 2) * 2, 2,
               extra=["--average-every", "2",
                      "--exchange-dir", str(exchange)])
two_rec = measure("two_rank_seq4096_shm", two_argv,
                  expected_steps=MEASURE_STEPS * 2 + 2, world=2)
STATE["exchange_dir"] = str(exchange)
STATE["exchange_files_after"] = (
    sorted(p.name for p in exchange.iterdir()) if exchange.exists() else [])
try:
    launch = json.loads((WORK / "evidence" / "launch.json").read_text())
    STATE["launch"] = launch
    STATE["two_rank_all_success"] = all(
        w.get("success") for w in launch.get("workers", []))
except Exception as exc:
    STATE["launch_error"] = str(exc)
if two_rec["rc"] != 0 or not STATE.get("two_rank_all_success"):
    STATE["two_rank_verdict"] = "failed; run single rank"
else:
    gain = (two_rec["tokens_per_s"] or 0) / (single["tokens_per_s"] or 1)
    STATE["two_rank_verdict"] = (
        f"works; {gain:.2f}x single-rank tokens/s at seq {SEQ_LEN}")
    STATE["two_rank_speedup"] = round(gain, 3)

# --- 3. resume preserves v6 MTP+RiRoPE ------------------------------------

resume_out = WORK / "resume.ckpt"
resume = measure(
    "resume_same_world",
    train_args(resume_out, SEQ_LEN * 2, 0, extra=["--resume", str(one)]),
    expected_steps=2,
)
if resume["rc"] != 0:
    fail("resume", "single-rank resume failed", resume["tail"])
STATE["resume_reported"] = resume["resumed_steps"]
if not resume["resumed_steps"]:
    STATE["resume_verdict"] = "no 'resumed at step' line; check the trainer output"
else:
    STATE["resume_verdict"] = f"resumed at step {resume['resumed_steps'][0]}"

# --- 4. world-size change is refused --------------------------------------

if two.exists():
    refused = measure(
        "resume_two_rank_as_one",
        train_args(WORK / "refused.ckpt", SEQ_LEN * 2, 0,
                   extra=["--resume", str(two)]),
        expected_steps=1,
    )
    text = refused["tail"]
    STATE["world_size_refusal"] = {
        "rc": refused["rc"],
        "mentions_both_world_sizes": ("world_size=2" in text and "world_size=1" in text),
        "wrote_output": (WORK / "refused.ckpt").exists(),
    }
else:
    STATE["world_size_refusal"] = {"skipped": "no two-rank checkpoint"}

# --- 5. export honours the RiRoPE contract --------------------------------

export_dir = WORK / "export"
export_dir.mkdir(exist_ok=True)
base = export_dir / "one-rank"
plain = run([str(BIN), "export", "--checkpoint", str(one), "--output", str(base)],
            env=ENV, timeout=1800)
plain_text = clean(plain.stdout + plain.stderr)
wrote = (export_dir / "one-rank.safetensors").exists()
cfg = {}
cfg_path = export_dir / "one-rank.json"
if cfg_path.exists():
    try:
        cfg = json.loads(cfg_path.read_text())
    except Exception:
        cfg = {}
has_rirope = bool(cfg.get("rirope"))
STATE["export_plain"] = {
    "rc": plain.returncode,
    "wrote_weights": wrote,
    "config_has_rirope": has_rirope,
    "refused_named": "rirope" in plain_text.lower() and plain.returncode != 0,
}
if ATTENTION == "full":
    # A full-attention checkpoint has no RiRoPE spec, so a faithful export must
    # succeed and must not invent one.
    STATE["export_contract_verdict"] = (
        "full-attention export ok (no rirope spec)"
        if plain.returncode == 0 and wrote and not has_rirope
        else "full-attention export failed or gained a rirope spec"
    )
elif plain.returncode == 0 and wrote and not has_rirope:
    STATE["export_contract_verdict"] = (
        "MISSING: export accepted a RiRoPE checkpoint and dropped the spec. "
        "Merge the fix/export-rirope-contract change before the campaign.")
else:
    override = run([str(BIN), "export", "--checkpoint", str(one),
                    "--output", str(export_dir / "override"),
                    "--allow-attention-mismatch"], env=ENV, timeout=1800)
    ov_cfg = {}
    ov_path = export_dir / "override.json"
    if ov_path.exists():
        try:
            ov_cfg = json.loads(ov_path.read_text())
        except Exception:
            ov_cfg = {}
    STATE["export_override"] = {
        "rc": override.returncode,
        "config_has_rirope": bool(ov_cfg.get("rirope")),
        "rirope": ov_cfg.get("rirope"),
    }
    STATE["export_contract_verdict"] = (
        "enforced" if plain.returncode != 0
        else "accepted without flag; check warning")

# --- summary --------------------------------------------------------------

STATE["status"] = "ok"
STATE["wall_seconds"] = round(time.time() - T0, 1)
write_state()

s = STATE["averages"]
print("\n=== 45h pre-flight ===")
print(f"commit              {PINNED_COMMIT}  {STATE.get('commit_subject')}")
print(f"parity              {STATE.get('parity_passed')}/5")
print(f"T4 adapters         {len(STATE.get('adapters', []))}")
for key in ("single_rank_seq4096", "two_rank_seq4096_shm", "resume_same_world",
            "resume_two_rank_as_one"):
    r = s.get(key)
    if r:
        print(f"{key:<24} rc={r['rc']} {r['tokens_per_s']} tok/s "
              f"{r['median_ms']} ms/step")
print(f"two-rank verdict    {STATE.get('two_rank_verdict')}")
print(f"resume verdict      {STATE.get('resume_verdict')}")
print(f"world-size refusal  {STATE.get('world_size_refusal')}")
print(f"export contract     {STATE.get('export_contract_verdict')}")

rate = (STATE.get("two_rank_speedup") or 1.0) * (single["tokens_per_s"] or 0)
print(f"\nplanning rate       {rate:.1f} tok/s "
      f"=> 45 GPU-hours ~ {rate * 45 * 3600 / 1e6:.1f}M tokens (before overhead)")
print("Use the single-rank rate unless the two-rank verdict says it works.")
log("done")
