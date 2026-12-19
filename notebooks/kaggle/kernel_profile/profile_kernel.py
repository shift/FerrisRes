#!/usr/bin/env python3
"""Where does a FerrisRes GPU training step spend its time on a T4?

The throughput sweep measured about 490 tokens/s on `main` at seq 512, flat in
batch and the same in every precision. That is the number. This kernel asks why.

Stage A runs `main`'s own `gpu_train_bench` example with
`FERRISRES_KERNEL_PROFILE=1`. It prints the GPU time of every instrumented
kernel for one forward pass and one backward pass. Timings from a profiled run
are slower than an unprofiled one, so the sweep's figure stays the throughput
number and this stage only shows the split.

Stage B is separate and feeds a choice the long run still has to make: which
precision to train in. Speed does not decide it, because the sweep found no
difference. So this stage trains from scratch for a fixed number of steps in
each precision and records the loss at every step. It shows how each precision
starts. It does not say which one ends best.

The source checkout, the build directory and the binaries stay under /tmp, so
the kernel's output holds only logs and summaries.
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

WORK = Path("/kaggle/working")
LOG_DIR = WORK / "logs"
SUMMARY = WORK / "profile-summary.json"
TMP = Path("/tmp/ferrisres")
REPO = TMP / "src"
BIN_DIR = TMP / "bin"
TARGET = TMP / "target"

REPO_URL = "https://github.com/shift/ferrisres.git"
BRANCH = os.environ.get("FERRISRES_BRANCH", "main")

BENCH_STEPS = int(os.environ.get("BENCH_STEPS", "4"))
# (precision, seq, profiled). The first two match the sweep's config; the third
# is the example's own default sequence length. The last run has the profiler
# off, because a profiled step is slower than a plain one and the per-phase
# split needs a clean baseline.
BENCH_RUNS = [("ternary", 512, True), ("f32", 512, True), ("ternary", 1024, True), ("ternary", 512, False)]
BENCH_BUDGET_SEC = float(os.environ.get("BENCH_BUDGET_SEC", "480"))

TRAIN_STEPS = int(os.environ.get("TRAIN_STEPS", "40"))
TRAIN_BATCH = int(os.environ.get("TRAIN_BATCH", "4"))
TRAIN_SEQ = int(os.environ.get("TRAIN_SEQ", "512"))
TRAIN_PRECISIONS = ["f32", "bf16", "ternary"]
TRAIN_BUDGET_SEC = float(os.environ.get("TRAIN_BUDGET_SEC", "420"))

ANSI = re.compile(r"\x1b\[[0-9;]*m")
MEAN_RE = re.compile(r"mean over (\d+) steps: total=([0-9.]+)ms refresh=([0-9.]+) fwd=([0-9.]+) "
                     r"readback=([0-9.]+) ce=([0-9.]+) bwd=([0-9.]+) acc=([0-9.]+) adam=([0-9.]+) reset=([0-9.]+)")
TOKPS_RE = re.compile(r"^tokens/s: ([0-9.]+)", re.M)
TABLE_RE = re.compile(r"^(forward|backward) kernels: ([0-9.]+) ms over (\d+) kernels")
ROW_RE = re.compile(r"^\s*(.+?)\s+([0-9.]+)\s+(\d+)\s+([0-9.]+)\s+([0-9.]+|-)\s*$")
TIMING_RE = re.compile(r"step timing: total=([0-9.]+)ms")
LOSS_RE = re.compile(r"step (\d+)/(\d+) loss=([0-9.eE+-]+)")
T0 = time.time()
STATE = {"kernel": "ferrisres-kernel-profile", "branch": BRANCH}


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


def timed(cmd, env, budget, stop_after, stop_after_count):
    """Run one training process until `stop_after_count` matching lines, or the deadline.

    Returns the captured lines and whether the deadline killed it."""
    lines, done = [], threading.Event()

    def pump(stream):
        for raw in stream:
            txt = clean(raw)
            lines.append(txt)
        done.set()

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    threading.Thread(target=pump, args=(proc.stdout,), daemon=True).start()
    deadline = time.time() + budget
    while time.time() < deadline:
        if done.is_set():
            break
        if len([1 for ln in lines if stop_after.search(ln)]) >= stop_after_count:
            break
        time.sleep(0.5)
    timed_out = proc.poll() is None
    if timed_out:
        proc.kill()
    proc.wait()
    done.wait(5)
    return lines, timed_out


# --- host: NVIDIA Vulkan userspace, Rust, build ---------------------------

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

TMP.mkdir(parents=True, exist_ok=True)
if not REPO.exists():
    r = run(["git", "clone", "--branch", BRANCH, "--depth", "1", REPO_URL, str(REPO)], timeout=900)
    if r.returncode != 0:
        fail("clone", "git clone failed", r.stdout + r.stderr)
STATE["commit"] = run(["git", "-C", str(REPO), "rev-parse", "HEAD"]).stdout.strip()
STATE["commit_subject"] = run(["git", "-C", str(REPO), "log", "-1", "--format=%s"]).stdout.strip()
log(f"commit {STATE['commit']} {STATE['commit_subject']}")

build_env = ENV.copy()
build_env.update({
    "CARGO_PROFILE_RELEASE_DEBUG": "false",
    "CARGO_PROFILE_RELEASE_LTO": "false",
    "CARGO_PROFILE_RELEASE_CODEGEN_UNITS": "16",
    "CARGO_PROFILE_RELEASE_INCREMENTAL": "false",
    "CARGO_TARGET_DIR": str(TARGET),
})
t = time.time()
r = subprocess.run(["cargo", "build", "--release", "--bin", "ferrisres", "--example", "gpu_train_bench"],
                   cwd=str(REPO), env=build_env, capture_output=True, text=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)
(LOG_DIR / "build.log").write_text(r.stdout + r.stderr)
log(f"build rc={r.returncode} in {time.time() - t:.0f}s")
if r.returncode != 0:
    fail("build", "cargo build failed", r.stdout + r.stderr)
BIN_DIR.mkdir(parents=True, exist_ok=True)
BIN = BIN_DIR / "ferrisres"
BENCH = BIN_DIR / "gpu_train_bench"
for src, dst in ((TARGET / "release" / "ferrisres", BIN),
                 (TARGET / "release" / "examples" / "gpu_train_bench", BENCH)):
    if not src.exists():
        fail("build", f"expected binary missing at {src}")
    shutil.copy2(src, dst)
    dst.chmod(0o755)

probe = run([str(BIN), "devices", "--json"], env=ENV)
try:
    text = clean(probe.stdout)
    devs = json.loads(text[text.find("["):])
except Exception as exc:
    fail("gpu", f"cannot parse `devices --json`: {exc}", probe.stdout + probe.stderr)
usable = [d for d in devs if not d.get("software")]
vulkan_t4 = [d for d in usable if "T4" in d.get("name", "")
             and str(d.get("backend", "")).lower() == "vulkan"]
if not vulkan_t4:
    fail("gpu", f"no Vulkan T4 adapter: {devs}")
ENV["WGPU_ADAPTER_INDEX"] = str(usable.index(vulkan_t4[0]))
STATE["adapter"] = vulkan_t4[0]
log(f"adapter WGPU_ADAPTER_INDEX={ENV['WGPU_ADAPTER_INDEX']}: {vulkan_t4[0]['name']}")

# Sample GPU utilisation and clocks twice a second for the rest of the run.
# A stage whose GPU is busy less than half the time is limited by something
# other than its kernels: dispatch, host work or transfers.
STAGE = {"now": "idle"}
SAMPLER_STOP = threading.Event()
UTIL_LOG = LOG_DIR / "gpu-util.csv"


def sample_gpus():
    query = ("utilization.gpu,utilization.memory,clocks.sm,clocks.mem,power.draw,"
             "temperature.gpu,memory.used")
    while not SAMPLER_STOP.is_set():
        r = subprocess.run(["nvidia-smi", f"--query-gpu=index,{query}", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True)
        stamp = f"{time.time() - T0:.1f}"
        with UTIL_LOG.open("a") as fh:
            for ln in r.stdout.strip().splitlines():
                fh.write(f"{stamp},{STAGE['now']},{ln.strip()}\n")
        SAMPLER_STOP.wait(0.5)


UTIL_LOG.parent.mkdir(parents=True, exist_ok=True)
UTIL_LOG.write_text("")
threading.Thread(target=sample_gpus, daemon=True).start()


def utilisation():
    """Mean and peak GPU busy share per stage, for the adapter in use."""
    index = int(ENV["WGPU_ADAPTER_INDEX"])
    per_stage = {}
    for ln in UTIL_LOG.read_text().splitlines():
        parts = ln.split(",")
        if len(parts) < 8 or parts[2].strip() != str(index):
            continue
        stage, busy = parts[1], float(parts[3])
        per_stage.setdefault(stage, []).append(busy)
    return {stage: {"samples": len(v), "mean_gpu_busy_pct": round(sum(v) / len(v), 1), "max_gpu_busy_pct": max(v)}
            for stage, v in per_stage.items()}


# --- stage A: per-kernel GPU time -----------------------------------------

def parse_tables(lines):
    tables, current, title = {}, None, None
    for ln in lines:
        m = TABLE_RE.match(ln)
        if m:
            title = m.group(1)
            current = {"total_ms": float(m.group(2)), "kernels": int(m.group(3)), "rows": []}
            tables[title] = current
            continue
        if current is not None:
            r = ROW_RE.match(ln)
            if r and not ln.lstrip().startswith("kernel "):
                current["rows"].append({
                    "kernel": r.group(1).strip(),
                    "total_ms": float(r.group(2)),
                    "calls": int(r.group(3)),
                    "ms_per_call": float(r.group(4)),
                    "gflops": None if r.group(5) == "-" else float(r.group(5)),
                })
            elif not ln.strip():
                current = None
    return tables


STATE["bench"] = []
write_state()
for precision, seq, profiled in BENCH_RUNS:
    label = f"{precision}_s{seq}" + ("" if profiled else "_unprofiled")
    STAGE["now"] = f"bench {label}"
    out_json = WORK / f"bench-{label}.json"
    env = ENV.copy()
    env.update({
        "FERRISRES_BENCH_STEPS": str(BENCH_STEPS),
        "FERRISRES_BENCH_WARMUP": "1",
        "FERRISRES_BENCH_SEQ": str(seq),
        "FERRISRES_BENCH_PRECISION": precision,
        "FERRISRES_BENCH_JSON": str(out_json),
    })
    if profiled:
        env["FERRISRES_KERNEL_PROFILE"] = "1"
    else:
        env.pop("FERRISRES_KERNEL_PROFILE", None)
    log(f"bench {label}")
    try:
        r = subprocess.run([str(BENCH)], env=env, capture_output=True, text=True, timeout=BENCH_BUDGET_SEC)
    except subprocess.TimeoutExpired as exc:
        captured = exc.stdout or ""
        if isinstance(captured, bytes):
            captured = captured.decode(errors="replace")
        r = subprocess.CompletedProcess([str(BENCH)], 124, captured, "killed by the per-run deadline")
    out = clean(r.stdout + r.stderr)
    (LOG_DIR / f"bench-{label}.log").write_text(out)
    m = MEAN_RE.search(out)
    tps = TOKPS_RE.search(out)
    tables = parse_tables(out.splitlines())
    result = {
        "label": label,
        "precision": precision,
        "seq": seq,
        "profiled": profiled,
        "rc": r.returncode,
        "mean_ms": dict(zip(("total", "refresh", "fwd", "readback", "ce", "bwd", "acc", "adam", "reset"),
                            (float(x) for x in m.groups()[1:]))) if m else None,
        "tables": tables,
        "profiling_note": next((ln.strip() for ln in out.splitlines()
                                if "kernel profiling is off" in ln or "no timestamps collected" in ln
                                or "kernel_profile_unsupported" in ln), None),
        "tokens_per_s": float(tps.group(1)) if tps else None,
    }
    STATE["bench"].append(result)
    write_state()
    mean = result["mean_ms"]
    log(f"RESULT bench {label}: rc={r.returncode} {result['tokens_per_s']} tok/s "
        + (f"mean {mean['total']:.0f} ms/step fwd {mean['fwd']:.0f} ce {mean['ce']:.0f} bwd {mean['bwd']:.0f}"
           if mean else "no mean line"))
    for name, table in tables.items():
        log(f"  {name} kernels: {table['total_ms']:.0f} ms over {table['kernels']}")
        for row in table["rows"][:6]:
            log(f"    {row['kernel']:<36} {row['total_ms']:>8.1f} ms  {row['calls']:>4} calls")


# --- stage B: how each precision starts -----------------------------------

corpora = sorted(glob.glob("/kaggle/input/**/corpus.txt", recursive=True))
if not corpora:
    fail("data", "no corpus.txt in /kaggle/input; attach sectionme/ferrisres-pile-60k")
with open(corpora[0], "rb") as fh:
    text_bytes = fh.read(4_000_000)
TRAIN_CORPUS = TMP / "train-corpus.txt"
TRAIN_CORPUS.write_bytes(text_bytes)

TOK_DIR = TMP / "tokenizer-32k"
TOK = TOK_DIR / "tokenizer.json"
if not TOK.exists():
    STAGE["now"] = "tokenizer"
    sample = TMP / "tokenizer-sample.txt"
    sample.write_bytes(text_bytes[:2_000_000])
    log("training a 32k tokenizer on a 2 MB sample")
    r = run([str(BIN), "tokenizer", "train", "--corpus", str(sample),
             "--vocab", "32768", "--out", str(TOK_DIR),
             "--licence", "The Pile (see dataset card)"], env=ENV, timeout=1800)
    (LOG_DIR / "tokenizer.log").write_text(r.stdout + r.stderr)
    if r.returncode != 0 or not TOK.exists():
        fail("tokenizer", "tokenizer train failed", r.stdout + r.stderr)


def train(precision):
    """Train from scratch in one precision until TRAIN_STEPS steps are logged."""
    label = f"{precision}_b{TRAIN_BATCH}_s{TRAIN_SEQ}"
    STAGE["now"] = f"train {precision}"
    cmd = [
        str(BIN), "train",
        "--data", str(TRAIN_CORPUS),
        "--data-format", "text",
        "--tokenizer", str(TOK),
        "--hidden-dim", "768",
        "--num-blocks", "2",
        "--block-size", "4",
        "--seq-len", str(TRAIN_SEQ),
        "--batch-size", str(TRAIN_BATCH),
        "--learning-rate", "3e-4",
        "--epochs", "1",
        "--seed", "42",
        "--checkpoint-every", "0",
        "--output", str(TMP / f"train-{label}.ckpt"),
        "--log-every", "1",
        "--device", "gpu",
        "--precision", precision,
        "--ternary-group-size", "64",
        "--ternary-refresh-every", "10",
        "--ternary-quantise", "device",
    ]
    log("$ " + " ".join(cmd))
    lines, timed_out = timed(cmd, ENV, TRAIN_BUDGET_SEC, LOSS_RE, TRAIN_STEPS)
    (LOG_DIR / f"train-{label}.log").write_text("\n".join(lines) + "\n")
    losses = [float(m.group(3)) for ln in lines for m in [LOSS_RE.search(ln)] if m]
    times = [float(m.group(1)) for ln in lines for m in [TIMING_RE.search(ln)] if m]
    steady = times[1:] if len(times) > 1 else times
    median_ms = statistics.median(steady) if steady else None
    return {
        "label": label,
        "precision": precision,
        "steps_logged": len(losses),
        "losses": losses,
        "loss_at": {str(i + 1): losses[i] for i in range(len(losses)) if i + 1 in (1, 5, 10, 20, 30, 40, 60)},
        "median_ms": round(median_ms, 1) if median_ms else None,
        "tokens_per_s": round(TRAIN_BATCH * TRAIN_SEQ * 1000.0 / median_ms, 2) if median_ms else None,
        "timed_out": timed_out,
    }


STATE["train"] = []
write_state()
for precision in TRAIN_PRECISIONS:
    result = train(precision)
    STATE["train"].append(result)
    write_state()
    log(f"RESULT train {result['label']}: {result['steps_logged']} steps, "
        f"loss {result['losses'][0] if result['losses'] else None} -> {result['losses'][-1] if result['losses'] else None}, "
        f"{result['tokens_per_s']} tok/s, timed_out={result['timed_out']}")

STAGE["now"] = "summary"
SAMPLER_STOP.set()
time.sleep(0.1)
STATE["gpu_utilisation"] = utilisation()
STATE["status"] = "ok"
STATE["wall_seconds"] = round(time.time() - T0, 1)
write_state()

print("\n=== kernel profile ===")
for b in STATE["bench"]:
    mean = b["mean_ms"]
    util = STATE["gpu_utilisation"].get(f"bench {b['label']}", {})
    print(f"{b['label']:<26} {b['tokens_per_s']} tok/s  gpu busy {util.get('mean_gpu_busy_pct', '?')}% mean  "
          + (f"fwd {mean['fwd']:.0f} readback {mean['readback']:.0f} ce {mean['ce']:.0f} bwd {mean['bwd']:.0f} "
             f"of {mean['total']:.0f} ms" if mean else b["profiling_note"] or "no mean line"))
    for name, table in b["tables"].items():
        for row in table["rows"][:3]:
            share = 100.0 * row["total_ms"] / table["total_ms"] if table["total_ms"] else 0.0
            print(f"    {name:<8} {row['kernel']:<34} {row['total_ms']:>8.1f} ms  {share:>4.0f}%  "
                  f"{row['calls']:>4} calls  {row['gflops'] if row['gflops'] is not None else '-'} GFLOP/s")
print()
for t in STATE["train"]:
    marks = "  ".join(f"{k}:{v:.3f}" for k, v in t["loss_at"].items())
    util = STATE["gpu_utilisation"].get(f"train {t['precision']}", {})
    print(f"{t['label']:<18} {t['steps_logged']:>3} steps  {t['tokens_per_s']} tok/s  "
          f"gpu busy {util.get('mean_gpu_busy_pct', '?')}%  loss {marks}")
