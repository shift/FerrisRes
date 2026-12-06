#!/usr/bin/env python3
"""Check the loss-readback change on a T4: does it speed up, and does it still log a loss?

`validate/loss-scalar` (feat/night-2026-12-02 plus the loss-value dispatch) removes the per-step copy of all logits to the
host and its CPU cross-entropy, and instead reads the loss node's value with
`GpuModel::read_scalar`. The saving should be the readback and loss phases the
`main` sweep measured (10% + 17% of the step).

Two questions, one run each:

1. Throughput. Same shape, same fake data, same precision, `main` versus the
   branch. Every number is parsed from the trainer's own `step timing` line.
2. Loss. A removal that leaves the loss unwritten would log a flat 0.000000 and
   train anyway, because the check is `is_finite`, not `is_positive`. So the
   summary records `initial_loss` and `final_loss`, and the per-step loss line
   is printed. Both trees are built from the same commit graph, so a loss of 0
   on the branch and ~10 on `main` is the whole answer.

Nothing is estimated and nothing is inferred: the log is the result.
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
WORK = Path("/kaggle/working")
LOG_DIR = WORK / "logs"
SUMMARY = WORK / "loss-fixed-summary.json"

SEQ_LEN = int(os.environ.get("SEQ_LEN", "512"))
STEPS = int(os.environ.get("STEPS", "4"))
CONFIG_BUDGET_SEC = float(os.environ.get("CONFIG_BUDGET_SEC", "240"))

# (label, ref). `main` is the baseline the 490 tok/s figure came from.
REFS = [
    # Full commit ids: `git fetch origin <ref>` only accepts a complete SHA, a
    # branch or a tag. A short SHA fails with "couldn't find remote ref".
    ("main", "b14d74e5359fb5e696fb853831877df3fdd997b4"),      # main before the readback change
    ("shipped", "a7b5ffa0ffbe1524aa9c47ecba7215f684ad60eb"),    # as pushed: reads a node nothing writes
    ("fixed", "f97ac21bb40b353f0682f737373907bc97bd49ac"),      # the same graph with the loss computed on device
]
CONFIGS = [("ternary", 4), ("f32", 4)]

ANSI = re.compile(r"\x1b\[[0-9;]*m")
TIMING_RE = re.compile(r"step timing: total=([0-9.]+)ms")
LOSS_RE = re.compile(r"step (\d+)/(\d+) loss=([0-9.eE+-]+)")
SUMMARY_LOSS_RE = re.compile(r"initial_loss=([0-9.eE+-]+) final_loss=([0-9.eE+-]+)")
T0 = time.time()
STATE = {"kernel": "ferrisres-loss-readback-fixed", "seq_len": SEQ_LEN, "runs": []}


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


# --- host: NVIDIA Vulkan userspace, Rust -----------------------------------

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

# --- data and tokenizer, built once and shared by both trees ----------------

corpora = sorted(glob.glob("/kaggle/input/**/corpus.txt", recursive=True))
if not corpora:
    fail("data", "no corpus.txt in /kaggle/input; attach sectionme/ferrisres-pile-60k")
CORPUS_SRC = Path(corpora[0])
with CORPUS_SRC.open("rb") as fh:
    text_bytes = fh.read(4_000_000)
TRAIN_CORPUS = WORK / "validation-corpus.txt"
TRAIN_CORPUS.write_bytes(text_bytes)

TOK = WORK / "tokenizer-32k" / "tokenizer.json"
if not TOK.exists():
    sample = WORK / "tokenizer-sample.txt"
    sample.write_bytes(text_bytes[:2_000_000])
    log("training a 32k tokenizer on a 2 MB sample")
    # Any tree can train it; the tokenizer is data, not code.
    tmp_repo = WORK / "tokenizer-repo"
    r = run(["git", "clone", "--branch", "main", "--depth", "1", REPO_URL, str(tmp_repo)], timeout=900)
    if r.returncode != 0:
        fail("tokenizer", "clone for the tokenizer failed", r.stdout + r.stderr)
    build_env = ENV.copy()
    build_env.update({"CARGO_TARGET_DIR": "/tmp/tokenizer-target"})
    r = run(["cargo", "build", "--release", "--bin", "ferrisres"], cwd=str(tmp_repo), env=build_env)
    if r.returncode != 0:
        fail("tokenizer", "cargo build for the tokenizer failed", r.stdout + r.stderr)
    r = run(["/tmp/tokenizer-target/release/ferrisres", "tokenizer", "train",
             "--corpus", str(sample), "--vocab", "32768", "--out", str(TOK.parent),
             "--licence", "The Pile (see dataset card)"], env=ENV, timeout=1800)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / "tokenizer.log").write_text(r.returncode.__str__() + "\n" + r.stdout + r.stderr)
    if r.returncode != 0 or not TOK.exists():
        fail("tokenizer", "tokenizer train failed", r.stdout + r.stderr)
    shutil.rmtree(tmp_repo, ignore_errors=True)

# --- one tree: clone at a ref, build, probe the adapter ---------------------

def build(ref, label):
    repo = WORK / f"src-{label}"
    # Pin the commit, not a branch: `main` moves, and a baseline that follows it
    # would compare the fix against itself.
    if repo.exists():
        shutil.rmtree(repo)
    run(["git", "init", "-q", str(repo)])
    run(["git", "-C", str(repo), "remote", "add", "origin", REPO_URL])
    r = run(["git", "-C", str(repo), "fetch", "--depth", "1", "origin", ref], timeout=900)
    if r.returncode != 0:
        fail(f"clone-{label}", f"git fetch of {ref} failed", r.stdout + r.stderr)
    r = run(["git", "-C", str(repo), "checkout", "-q", "FETCH_HEAD"], timeout=300)
    if r.returncode != 0:
        fail(f"clone-{label}", f"git checkout of {ref} failed", r.stdout + r.stderr)
    head = run(["git", "-C", str(repo), "rev-parse", "HEAD"]).stdout.strip()
    if not head.startswith(ref):
        fail(f"clone-{label}", f"checked out {head}, expected {ref}")
    subject = run(["git", "-C", str(repo), "log", "-1", "--format=%s"]).stdout.strip()
    log(f"{label}: {head} {subject}")
    build_env = ENV.copy()
    build_env.update({
        "CARGO_PROFILE_RELEASE_DEBUG": "false",
        "CARGO_PROFILE_RELEASE_LTO": "false",
        "CARGO_PROFILE_RELEASE_CODEGEN_UNITS": "16",
        "CARGO_PROFILE_RELEASE_INCREMENTAL": "false",
        "CARGO_TARGET_DIR": f"/tmp/target-{label}",
    })
    t = time.time()
    r = subprocess.run(["cargo", "build", "--release", "--bin", "ferrisres"],
                       cwd=str(repo), env=build_env, capture_output=True, text=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / f"build-{label}.log").write_text(r.stdout + r.stderr)
    log(f"{label}: build rc={r.returncode} in {time.time() - t:.0f}s")
    if r.returncode != 0:
        fail(f"build-{label}", f"cargo build of {ref} failed", r.stdout + r.stderr)
    built = Path(f"/tmp/target-{label}/release/ferrisres")
    if not built.exists():
        fail(f"build-{label}", f"expected binary missing at {built}")
    binary = WORK / f"ferrisres-{label}"
    shutil.copy2(built, binary)
    binary.chmod(0o755)

    probe = run([str(binary), "devices", "--json"], env=ENV)
    try:
        text = clean(probe.stdout)
        devs = json.loads(text[text.find("["):])
    except Exception as exc:
        fail(f"gpu-{label}", f"cannot parse `devices --json`: {exc}", probe.stdout + probe.stderr)
    usable = [d for d in devs if not d.get("software")]
    t4 = [d for d in usable if "T4" in d.get("name", "")
          and str(d.get("backend", "")).lower() == "vulkan"]
    if not t4:
        fail(f"gpu-{label}", f"no Vulkan T4 adapter: {devs}")
    ENV[f"WGPU_ADAPTER_INDEX_{label}"] = str(usable.index(t4[0]))
    log(f"{label}: adapter index {usable.index(t4[0])} {t4[0]['name']}")
    return {"label": label, "ref": ref, "commit": head, "subject": subject, "binary": binary}


def measure(tree, precision, batch):
    """Run until STEPS logged steps or the per-config deadline; parse the log."""
    label = f"{tree['label']}-{precision}-b{batch}"
    ckpt = Path(f"/tmp/{label}.ckpt")
    env = ENV.copy()
    env["WGPU_ADAPTER_INDEX"] = env[f"WGPU_ADAPTER_INDEX_{tree['label']}"]
    cmd = [
        str(tree["binary"]), "train",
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
    lines = []
    done = threading.Event()

    def pump(stream):
        for raw in stream:
            txt = clean(raw)
            lines.append(txt)
            print(txt.rstrip(), flush=True)
        done.set()

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, env=env)
    threading.Thread(target=pump, args=(proc.stdout,), daemon=True).start()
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
    time.sleep(1)

    times = [float(m.group(1)) for ln in lines for m in [TIMING_RE.search(ln)] if m]
    losses = [float(m.group(3)) for ln in lines for m in [LOSS_RE.search(ln)] if m]
    summary = next((m for ln in lines for m in [SUMMARY_LOSS_RE.search(ln)] if m), None)
    timing_line = next((ln.strip() for ln in lines if TIMING_RE.search(ln)), None)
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
        "losses": losses,
        "summary_initial_loss": float(summary.group(1)) if summary else None,
        "summary_final_loss": float(summary.group(2)) if summary else None,
        "timing_line": timing_line,
        "timed_out": timed_out,
    }


trees = []
for label, ref in REFS:
    tree = build(ref, label)
    trees.append(tree)
    STATE["trees"] = [{k: v for k, v in t.items() if k != "binary"} for t in trees]
    write_state()

for tree in trees:
    for precision, batch in CONFIGS:
        result = measure(tree, precision, batch)
        result["tree"] = tree["label"]
        result["commit"] = tree["commit"]
        STATE["runs"].append(result)
        write_state()
        log(f"RESULT {result['label']}: {result['tokens_per_s']} tok/s "
            f"({result['median_ms']} ms/step, {result['steps_measured']} steps) "
            f"loss {result['first_loss']} -> {result['last_loss']}")

# Pairwise comparison, so the report does not need to redo this arithmetic.
by_key = {(r["tree"], r["precision"], r["batch"]): r for r in STATE["runs"]}
pairs = []
for precision, batch in CONFIGS:
    base = by_key.get(("main", precision, batch))
    if not base or not base["tokens_per_s"]:
        continue
    for tree_label in ("shipped", "fixed"):
        new = by_key.get((tree_label, precision, batch))
        if new and new["tokens_per_s"]:
            pairs.append({
                "precision": precision,
                "batch": batch,
                "tree": tree_label,
                "main_tokens_per_s": base["tokens_per_s"],
                "tokens_per_s": new["tokens_per_s"],
                "speedup": round(new["tokens_per_s"] / base["tokens_per_s"], 3),
                "main_first_loss": base["first_loss"],
                "first_loss": new["first_loss"],
            })
STATE["pairs"] = pairs
STATE["status"] = "ok"
STATE["wall_seconds"] = round(time.time() - T0, 1)
write_state()

print("\n=== loss-readback validation ===")
for p in pairs:
    print(f"{p['precision']} b{p['batch']:<2} {p['tree']:<8} "
          f"main {p['main_tokens_per_s']:>7} tok/s  {p['tree']} {p['tokens_per_s']:>7} tok/s  "
          f"x{p['speedup']:<5} first loss main {p['main_first_loss']} {p['tree']} {p['first_loss']}")
