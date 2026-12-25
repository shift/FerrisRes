#!/usr/bin/env python3
"""A/B the tiled attention kernels (`FERRISRES_ATTN_TILED`) against the row kernels.

Stage 1-3 of `docs/design/tiled-attention-wgsl.md` added tiled forward,
tiled backward-A (dQ, seeded by the forward LSE and a stats kernel) and
tiled backward-B (dK/dV reading the `probs`/`ds` scratch). They are opt-in:
`FERRISRES_ATTN_TILED=1` selects them where the device/shape gates pass, and
unset/`0` keeps the pre-tiled row kernels.

This kernel runs the *same* `gpu_train_bench` binary on the *same* T4,
alternating baseline and candidate for three repetitions at the production
shape (seq 4096, f32, head_dim 48, causal, 16 attention applications per
step):

  * baseline:  `FERRISRES_ATTN_TILED=0` (row subgroup kernels)
  * candidate: `FERRISRES_ATTN_TILED=1` (tiled forward + backward A + backward B)

Every reported number is parsed from the bench's own stdout; medians over the
three interleaved runs are compared against the design's §6 gates. The bench
uses synthetic tokens, so no corpus, tokenizer or checkpoint is needed.

The bench example reads exactly these override variables (examples/gpu_train_bench.rs):

    FERRISRES_BENCH_STEPS, FERRISRES_BENCH_WARMUP, FERRISRES_BENCH_SEQ,
    FERRISRES_BENCH_PRECISION, FERRISRES_BENCH_REFRESH_EVERY,
    FERRISRES_BENCH_PACKED, FERRISRES_BENCH_JSON

and profiling is requested by `FERRISRES_KERNEL_PROFILE` (src/compute/profile.rs).
"""

import glob
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_URL = "https://github.com/shift/ferrisres.git"
BRANCH = "main"
# The merge commit of the opt-in fix (PR #249) on main. It contains Stage 1-3
# tiled attention with FERRISRES_ATTN_TILED defaulting to off.
EXPECTED_COMMIT = "f3062e3e36edeaf883e48471585ebab903480c94"

WORK = Path("/kaggle/working")
REPO = WORK / "ferrisres-src"
LOG_DIR = WORK / "logs"
SUMMARY = WORK / "attention-ab-summary.json"
BENCH = WORK / "gpu_train_bench"
BIN = WORK / "ferrisres"

STEPS = int(os.environ.get("AB_STEPS", "5"))
WARMUP = int(os.environ.get("AB_WARMUP", "1"))
REPS = int(os.environ.get("AB_REPS", "3"))
# (name, seq, precision, optional). One production shape is the gate.
CONFIGS = [
    ("seq4096_f32", 4096, "f32", False),
]
TOTAL_BUDGET_SEC = float(os.environ.get("TOTAL_BUDGET_SEC", str(4 * 3600)))
SECOND_PAIR_MIN_REMAINING_SEC = float(
    os.environ.get("SECOND_PAIR_MIN_REMAINING_SEC", str(20 * 60))
)
RUN_TIMEOUT_SEC = float(os.environ.get("RUN_TIMEOUT_SEC", str(35 * 60)))

T0 = time.time()
STATE = {
    "kernel": "ferrisres-attention-ab",
    "branch": BRANCH,
    "expected_commit": EXPECTED_COMMIT,
    "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "steps": STEPS,
    "warmup": WARMUP,
    "reps": REPS,
    "configs": [
        {"name": name, "seq": seq, "precision": precision, "optional": optional}
        for name, seq, precision, optional in CONFIGS
    ],
    "runs": {},
    "pairs": {},
    "verdicts": {},
    "problems": [],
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


def remaining_budget():
    return TOTAL_BUDGET_SEC - (time.time() - T0)


ANSI = re.compile(r"\x1b\[[0-9;]*m")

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
    r = run(["git", "clone", "--branch", BRANCH, "--depth", "200", REPO_URL, str(REPO)], timeout=900)
    if r.returncode != 0:
        fail("clone", "git clone failed", r.stdout + r.stderr)
r = run(["git", "-C", str(REPO), "checkout", EXPECTED_COMMIT], timeout=300)
if r.returncode != 0:
    fail("clone", f"cannot check out pinned commit {EXPECTED_COMMIT}", r.stdout + r.stderr)
head = run(["git", "-C", str(REPO), "rev-parse", "HEAD"]).stdout.strip()
STATE["commit"] = head
STATE["commit_subject"] = run(["git", "-C", str(REPO), "log", "-1", "--format=%s"]).stdout.strip()
log(f"commit {head} {STATE['commit_subject']}")
if head != EXPECTED_COMMIT:
    fail(
        "clone",
        f"HEAD {head} != expected {EXPECTED_COMMIT}; refusing to A/B a different tree",
    )

build_env = ENV.copy()
build_env.pop("FERRISRES_ATTN_TILED", None)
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
    ["cargo", "build", "--release", "--bin", "ferrisres", "--example", "gpu_train_bench"],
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

built_bin = Path("/tmp/ferrisres-target/release/ferrisres")
built_bench = Path("/tmp/ferrisres-target/release/examples/gpu_train_bench")
for built, dest in ((built_bin, BIN), (built_bench, BENCH)):
    if not built.exists():
        fail("build", f"expected binary missing at {built}")
    shutil.copy2(built, dest)
    dest.chmod(0o755)
STATE["build_seconds"] = round(time.time() - T0, 1)
STATE["bench_binary_sha256"] = hashlib.sha256(BENCH.read_bytes()).hexdigest()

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
STATE["adapter_index"] = ENV["WGPU_ADAPTER_INDEX"]
log(f"adapter WGPU_ADAPTER_INDEX={ENV['WGPU_ADAPTER_INDEX']}: {vulkan_t4[0]['name']}")

# --- the measurement -------------------------------------------------------

STEP_RE = re.compile(
    r"^step (\d+): total=([0-9.]+)ms refresh=([0-9.]+) fwd=([0-9.]+) "
    r"readback=([0-9.]+) ce=([0-9.]+) bwd=([0-9.]+) acc=([0-9.]+) "
    r"adam=([0-9.]+) reset=([0-9.]+) loss=(\S+)"
)
MEAN_RE = re.compile(
    r"^mean over (\d+) steps: total=([0-9.]+)ms refresh=([0-9.]+) "
    r"fwd=([0-9.]+) readback=([0-9.]+) ce=([0-9.]+) bwd=([0-9.]+) "
    r"acc=([0-9.]+) adam=([0-9.]+) reset=([0-9.]+)"
)
TOKENS_RE = re.compile(r"^tokens/s: ([0-9.]+)")
ADAPTER_RE = re.compile(r"^adapter: (.+?) \((.+?)\) features=(.*)$")
PROFILE_HDR_RE = re.compile(r"^(forward kernels|backward kernels): ")
NONFINITE_RE = re.compile(r"(?i)\b(nan|inf(?:inity)?)\b")

ROW_KERNELS = ("attention_fwd", "attention_bwd_a", "attention_bwd_b")
TILED_KERNELS = (
    "attention_fwd_tiled",
    "attention_bwd_a_tiled",
    "attention_bwd_stats",
    "attention_bwd_b_tiled",
)


def parse_profile_row(line):
    """`label total_ms calls ms/call GFLOP/s` from profile::report."""
    parts = line.split()
    if len(parts) < 5:
        return None
    try:
        total_ms = float(parts[1])
        calls = int(parts[2])
        ms_per_call = float(parts[3])
    except ValueError:
        return None
    gflops = None if parts[4] == "-" else float(parts[4])
    return {
        "label": parts[0],
        "total_ms": total_ms,
        "calls": calls,
        "ms_per_call": ms_per_call,
        "gflops": gflops,
    }


def bench_run(label, seq, precision, tiled, timeout):
    """Run the bench once and parse only its printed numbers."""
    env = ENV.copy()
    env.pop("FERRISRES_SCALAR_FALLBACK", None)
    env.pop("FERRISRES_BENCH_JSON", None)
    env.update(
        {
            "FERRISRES_KERNEL_PROFILE": "1",
            "FERRISRES_BENCH_PRECISION": precision,
            "FERRISRES_BENCH_SEQ": str(seq),
            "FERRISRES_BENCH_STEPS": str(STEPS),
            "FERRISRES_BENCH_WARMUP": str(WARMUP),
            "FERRISRES_ATTN_TILED": "1" if tiled else "0",
        }
    )
    log_path = LOG_DIR / f"bench_{label}.log"
    log(
        f"BENCH {label}: seq={seq} precision={precision} "
        f"tiled={int(tiled)} profile=1 steps={STEPS} warmup={WARMUP}"
    )
    proc = subprocess.Popen(
        [str(BENCH)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1, env=env,
    )
    series = []
    losses = []
    kernels = {}
    mean = None
    tokens_per_s = None
    adapter_line = None
    section = None
    nonfinite_lines = []
    started = time.time()
    timed_out = False
    with log_path.open("w") as lf:
        assert proc.stdout is not None
        for raw in proc.stdout:
            line = clean(raw.rstrip("\n"))
            lf.write(line + "\n")
            lf.flush()
            print(line, flush=True)
            if NONFINITE_RE.search(line):
                nonfinite_lines.append(line)
            am = ADAPTER_RE.match(line)
            if am:
                adapter_line = {
                    "name": am.group(1),
                    "backend": am.group(2),
                    "features": am.group(3).split(" timestamps=")[0].strip(),
                }
            sm = STEP_RE.match(line)
            if sm:
                g = sm.groups()
                losses.append(float(g[10]))
                series.append(
                    {
                        "step": int(g[0]),
                        "total_ms": float(g[1]),
                        "refresh_ms": float(g[2]),
                        "forward_ms": float(g[3]),
                        "readback_ms": float(g[4]),
                        "cross_entropy_ms": float(g[5]),
                        "backward_ms": float(g[6]),
                        "accumulate_ms": float(g[7]),
                        "optimizer_ms": float(g[8]),
                        "reset_ms": float(g[9]),
                        "loss": float(g[10]),
                    }
                )
                continue
            mm = MEAN_RE.match(line)
            if mm:
                g = mm.groups()
                mean = {
                    "steps_averaged": int(g[0]),
                    "total_ms": float(g[1]),
                    "refresh_ms": float(g[2]),
                    "forward_ms": float(g[3]),
                    "readback_ms": float(g[4]),
                    "cross_entropy_ms": float(g[5]),
                    "backward_ms": float(g[6]),
                    "accumulate_ms": float(g[7]),
                    "optimizer_ms": float(g[8]),
                    "reset_ms": float(g[9]),
                }
                continue
            tm = TOKENS_RE.match(line)
            if tm:
                tokens_per_s = float(tm.group(1))
                continue
            if PROFILE_HDR_RE.match(line):
                section = line.split(":", 1)[0]
                continue
            if section is not None:
                row = parse_profile_row(line)
                if row is not None:
                    label_name = row.pop("label")
                    entry = kernels.setdefault(
                        label_name, {"total_ms": 0.0, "calls": 0, "sections": []}
                    )
                    entry["total_ms"] += row["total_ms"]
                    entry["calls"] += row["calls"]
                    if section not in entry["sections"]:
                        entry["sections"].append(section)
                    entry["ms_per_call"] = round(
                        entry["total_ms"] / entry["calls"], 6
                    ) if entry["calls"] else None
                    entry["gflops"] = row["gflops"]
                elif line.strip() == "":
                    section = None
            if time.time() - started > timeout:
                log(f"{label}: reached the {timeout:.0f}s run budget; stopping the bench")
                proc.terminate()
                timed_out = True
                break
    try:
        proc.wait(timeout=120)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=60)

    for entry in kernels.values():
        entry["total_ms"] = round(entry["total_ms"], 6)
    result = {
        "label": label,
        "seq": seq,
        "precision": precision,
        "tiled": tiled,
        "steps_requested": STEPS,
        "warmup": WARMUP,
        "seconds": round(time.time() - started, 1),
        "timed_out": timed_out,
        "exit_code": proc.returncode,
        "adapter": adapter_line,
        "steps_printed": len(series),
        "steps_measured": mean["steps_averaged"] if mean else 0,
        "series": series,
        "mean": mean,
        "tokens_per_s": tokens_per_s,
        "kernels": kernels,
        "loss_first": losses[0] if losses else None,
        "loss_last": losses[-1] if losses else None,
        "all_losses_finite": bool(losses) and all(math.isfinite(v) for v in losses),
        "nonfinite_lines": nonfinite_lines[:20],
        "log": str(log_path),
    }
    STATE["runs"][label] = result
    write_state()
    return result


def check_run(pair_name, role, result):
    problems = []
    if result["exit_code"] != 0:
        problems.append(f"{pair_name}/{role} exit_code={result['exit_code']}")
    if result["timed_out"]:
        problems.append(f"{pair_name}/{role} hit the run budget")
    if result["steps_measured"] != STEPS:
        problems.append(
            f"{pair_name}/{role} measured {result['steps_measured']}/{STEPS} steps"
        )
    if not result["mean"]:
        problems.append(f"{pair_name}/{role} printed no mean line")
    if not result["tokens_per_s"]:
        problems.append(f"{pair_name}/{role} printed no tokens/s")
    if not result["all_losses_finite"]:
        problems.append(f"{pair_name}/{role} printed a non-finite loss")
    if result["nonfinite_lines"]:
        problems.append(f"{pair_name}/{role} printed NaN/inf")
    want = ROW_KERNELS if role == "baseline" else TILED_KERNELS
    for name in want:
        entry = result["kernels"].get(name)
        if not entry or not entry.get("calls"):
            problems.append(f"{pair_name}/{role} profile has no {name} row with calls")
    other = TILED_KERNELS if role == "baseline" else ROW_KERNELS
    for name in other:
        entry = result["kernels"].get(name)
        if entry and entry.get("calls"):
            problems.append(
                f"{pair_name}/{role} unexpectedly ran {name} ({entry['calls']} calls)"
            )
    return problems


def median(values):
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return None
    n = len(vals)
    if n % 2:
        return vals[n // 2]
    return (vals[n // 2 - 1] + vals[n // 2]) / 2.0


def kernel_median(runs, name, field="ms_per_call"):
    vals = []
    for r in runs:
        entry = (r.get("kernels") or {}).get(name)
        if entry and entry.get(field) is not None:
            vals.append(entry[field])
    return round(median(vals), 6) if vals else None


def kernel_calls(runs, name):
    vals = []
    for r in runs:
        entry = (r.get("kernels") or {}).get(name)
        if entry and entry.get("calls") is not None:
            vals.append(entry["calls"])
    return median(vals)


def speedup(base, cand):
    if base and cand:
        return round(base / cand, 4)
    return None


def median_mean(runs, key):
    vals = [(r.get("mean") or {}).get(key) for r in runs]
    m = median(vals)
    return round(m, 3) if m is not None else None


def median_tokens(runs):
    m = median([r.get("tokens_per_s") for r in runs])
    return round(m, 3) if m is not None else None


def compare_rep(pair_name, rep, baseline, candidate):
    pair = {
        "rep": rep,
        "baseline_run": baseline["label"],
        "candidate_run": candidate["label"],
        "baseline": {
            "total_ms": (baseline.get("mean") or {}).get("total_ms"),
            "tokens_per_s": baseline.get("tokens_per_s"),
            "kernels": {
                k: (baseline["kernels"].get(k) or {}).get("ms_per_call")
                for k in ROW_KERNELS
            },
            "calls": {
                k: (baseline["kernels"].get(k) or {}).get("calls")
                for k in ROW_KERNELS
            },
            "loss_first": baseline.get("loss_first"),
            "loss_last": baseline.get("loss_last"),
        },
        "candidate": {
            "total_ms": (candidate.get("mean") or {}).get("total_ms"),
            "tokens_per_s": candidate.get("tokens_per_s"),
            "kernels": {
                k: (candidate["kernels"].get(k) or {}).get("ms_per_call")
                for k in TILED_KERNELS
            },
            "calls": {
                k: (candidate["kernels"].get(k) or {}).get("calls")
                for k in TILED_KERNELS
            },
            "loss_first": candidate.get("loss_first"),
            "loss_last": candidate.get("loss_last"),
        },
    }
    pair["speedups"] = {
        "step": speedup(
            (baseline.get("mean") or {}).get("total_ms"),
            (candidate.get("mean") or {}).get("total_ms"),
        ),
        "tokens_per_s": speedup(
            candidate.get("tokens_per_s"), baseline.get("tokens_per_s")
        ),
        "attention_fwd": speedup(
            (baseline["kernels"].get("attention_fwd") or {}).get("ms_per_call"),
            (candidate["kernels"].get("attention_fwd_tiled") or {}).get("ms_per_call"),
        ),
        "attention_bwd_a": speedup(
            (baseline["kernels"].get("attention_bwd_a") or {}).get("ms_per_call"),
            (candidate["kernels"].get("attention_bwd_a_tiled") or {}).get("ms_per_call"),
        ),
        "attention_bwd_b": speedup(
            (baseline["kernels"].get("attention_bwd_b") or {}).get("ms_per_call"),
            (candidate["kernels"].get("attention_bwd_b_tiled") or {}).get("ms_per_call"),
        ),
    }
    STATE["pairs"][pair_name][str(rep)] = pair
    write_state()
    return pair


def gate_verdicts(pair_name, base_runs, cand_runs):
    """Medians over the interleaved repetitions and the design §6 verdicts."""
    base = {
        "step_ms": median_mean(base_runs, "total_ms"),
        "forward_ms": median_mean(base_runs, "forward_ms"),
        "backward_ms": median_mean(base_runs, "backward_ms"),
        "tokens_per_s": median_tokens(base_runs),
        "attention_fwd": kernel_median(base_runs, "attention_fwd"),
        "attention_bwd_a": kernel_median(base_runs, "attention_bwd_a"),
        "attention_bwd_b": kernel_median(base_runs, "attention_bwd_b"),
        "calls": {
            k: kernel_calls(base_runs, k) for k in ROW_KERNELS
        },
    }
    cand = {
        "step_ms": median_mean(cand_runs, "total_ms"),
        "forward_ms": median_mean(cand_runs, "forward_ms"),
        "backward_ms": median_mean(cand_runs, "backward_ms"),
        "tokens_per_s": median_tokens(cand_runs),
        "attention_fwd": kernel_median(cand_runs, "attention_fwd_tiled"),
        "attention_bwd_a": kernel_median(cand_runs, "attention_bwd_a_tiled"),
        "attention_bwd_stats": kernel_median(cand_runs, "attention_bwd_stats"),
        "attention_bwd_b": kernel_median(cand_runs, "attention_bwd_b_tiled"),
        "calls": {
            k: kernel_calls(cand_runs, k) for k in TILED_KERNELS
        },
        "loss_first": median([r.get("loss_first") for r in cand_runs]),
        "loss_last": median([r.get("loss_last") for r in cand_runs]),
    }
    base["loss_first"] = median([r.get("loss_first") for r in base_runs])
    base["loss_last"] = median([r.get("loss_last") for r in base_runs])

    sp = {
        "attention_fwd": speedup(base["attention_fwd"], cand["attention_fwd"]),
        "attention_bwd_a": speedup(base["attention_bwd_a"], cand["attention_bwd_a"]),
        "attention_bwd_b": speedup(base["attention_bwd_b"], cand["attention_bwd_b"]),
        "combined_backward": speedup(
            (base["attention_bwd_a"] or 0) + (base["attention_bwd_b"] or 0)
            if base["attention_bwd_a"] and base["attention_bwd_b"] else None,
            (cand["attention_bwd_a"] or 0) + (cand["attention_bwd_b"] or 0)
            if cand["attention_bwd_a"] and cand["attention_bwd_b"] else None,
        ),
        "step": speedup(base["step_ms"], cand["step_ms"]),
        "tokens_per_s": speedup(cand["tokens_per_s"], base["tokens_per_s"]),
    }

    v = {"pair": pair_name, "baseline": base, "candidate": cand, "speedups": sp}

    # Stage 0: the baseline must reproduce the design's calibration window
    # (287.5 / 675 ms/call and 27.4 s, each +/-10%).
    def within(actual, expected, pct=0.10):
        if actual is None:
            return None
        return expected * (1 - pct) <= actual <= expected * (1 + pct)

    v["stage0"] = {
        "attention_fwd_ms_per_call": base["attention_fwd"],
        "attention_fwd_expected": 287.5,
        "attention_fwd_within_10pct": within(base["attention_fwd"], 287.5),
        "attention_bwd_a_ms_per_call": base["attention_bwd_a"],
        "attention_bwd_a_expected": 675.0,
        "attention_bwd_a_within_10pct": within(base["attention_bwd_a"], 675.0),
        "step_ms": base["step_ms"],
        "step_expected": 27400.0,
        "step_within_10pct": within(base["step_ms"], 27400.0),
        "calls_16": all(base["calls"].get(k) == 16 for k in ROW_KERNELS),
    }

    fwd = cand["attention_fwd"]
    if fwd is None:
        fwd_verdict = "missing"
    elif fwd <= 72:
        fwd_verdict = "continue_br32"
    elif fwd <= 144:
        fwd_verdict = "continue"
    elif fwd <= 205:
        fwd_verdict = "reconsider_bc32_br8"
    else:
        fwd_verdict = "stop"
    v["stage1"] = {
        "attention_fwd_tiled_ms_per_call": fwd,
        "speedup": sp["attention_fwd"],
        "verdict": fwd_verdict,
        "weak_gate_step_le_25200ms": (
            cand["step_ms"] is not None and cand["step_ms"] <= 25200.0
        ),
        "weak_gate_tokens_per_s_ge_162": (
            cand["tokens_per_s"] is not None and cand["tokens_per_s"] >= 162.0
        ),
    }

    bwd_a = cand["attention_bwd_a"]
    if bwd_a is None:
        bwd_a_verdict = "missing"
    elif bwd_a <= 337:
        bwd_a_verdict = "continue_to_stage3"
    elif bwd_a <= 470:
        bwd_a_verdict = "continue_keep_5matmul"
    else:
        bwd_a_verdict = "stop_backward"
    v["stage2"] = {
        "attention_bwd_a_tiled_ms_per_call": bwd_a,
        "speedup": sp["attention_bwd_a"],
        "verdict": bwd_a_verdict,
    }

    combined_ok = (
        cand["step_ms"] is not None
        and cand["step_ms"] <= 18000.0
        and cand["tokens_per_s"] is not None
        and cand["tokens_per_s"] >= 225.0
    )
    v["stage3"] = {
        "attention_bwd_b_tiled_ms_per_call": cand["attention_bwd_b"],
        "attention_bwd_stats_ms_per_call": cand["attention_bwd_stats"],
        "combined_backward_speedup": sp["combined_backward"],
        "step_ms": cand["step_ms"],
        "tokens_per_s": cand["tokens_per_s"],
        "combined_gate_step_le_18000ms_and_tokens_per_s_ge_225": combined_ok,
        "verdict": "pass" if combined_ok else "fail",
    }

    # A stage landing in the 1.8x-2.2x band is inconclusive by the design's
    # drift rule, not a pass.
    v["inconclusive_speedups"] = [
        name
        for name in ("attention_fwd", "attention_bwd_a")
        if sp.get(name) is not None and 1.8 <= sp[name] <= 2.2
    ]
    v["loss_tracking"] = {
        "baseline_loss_first": base["loss_first"],
        "baseline_loss_last": base["loss_last"],
        "candidate_loss_first": cand["loss_first"],
        "candidate_loss_last": cand["loss_last"],
        "finite": all(
            x is not None and math.isfinite(x)
            for x in (
                base["loss_first"], base["loss_last"],
                cand["loss_first"], cand["loss_last"],
            )
        ),
    }
    STATE["verdicts"][pair_name] = v
    write_state()
    return v


problems = STATE["problems"]
for pair_name, seq, precision, optional in CONFIGS:
    if optional:
        if remaining_budget() < SECOND_PAIR_MIN_REMAINING_SEC:
            STATE["runs"][f"{pair_name}_skipped"] = {
                "reason": "wall-clock budget exhausted",
                "remaining_seconds": round(remaining_budget(), 1),
            }
            log(f"skipping optional {pair_name}: {remaining_budget():.0f}s left")
            write_state()
            continue
    STATE["pairs"][pair_name] = {}
    base_runs = []
    cand_runs = []
    for rep in range(REPS):
        timeout = max(60.0, min(RUN_TIMEOUT_SEC, remaining_budget() - 60.0))
        baseline = bench_run(f"baseline_r{rep}_{pair_name}", seq, precision, False, timeout)
        problems.extend(check_run(pair_name, "baseline", baseline))
        base_runs.append(baseline)
        timeout = max(60.0, min(RUN_TIMEOUT_SEC, remaining_budget() - 60.0))
        candidate = bench_run(f"tiled_r{rep}_{pair_name}", seq, precision, True, timeout)
        problems.extend(check_run(pair_name, "candidate", candidate))
        cand_runs.append(candidate)
        pair = compare_rep(pair_name, rep, baseline, candidate)
        log(f"PAIR {pair_name} rep {rep} " + json.dumps(pair, indent=2))
    verdict = gate_verdicts(pair_name, base_runs, cand_runs)
    log(f"VERDICT {pair_name} " + json.dumps(verdict, indent=2))

# --- verdict ---------------------------------------------------------------

subgroup_seen = any(
    "SUBGROUP" in (r.get("adapter") or {}).get("features", "")
    for r in STATE["runs"].values()
    if isinstance(r, dict) and r.get("adapter")
)
STATE["subgroup_enabled"] = subgroup_seen
if not subgroup_seen:
    problems.append(
        "the T4 adapter did not report SUBGROUP; the tiled A/B would be meaningless"
    )

STATE["status"] = "ok" if not problems else "failed"
if problems:
    STATE["failure"] = "; ".join(problems)
else:
    STATE["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
write_state()
log("ATTENTION A/B SUMMARY " + json.dumps(
    {k: v for k, v in STATE.items() if k not in ("runs",)}, indent=2
))
log(f"total wall clock {time.time() - T0:.0f}s")
if STATE["status"] != "ok":
    sys.exit(1)
log("done")
