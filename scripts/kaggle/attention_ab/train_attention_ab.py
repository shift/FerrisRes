#!/usr/bin/env python3
"""A/B the `feat/kernel-perf` attention optimisation against the scalar fallback.

The perf commit replaces the scalar attention shaders with subgroup shaders:
`ATTENTION_FWD_SUBGROUP` and `ATTENTION_BWD_A_SUBGROUP` are selected when the
adapter exposes `wgpu::Features::SUBGROUP` and
`FERRISRES_SCALAR_FALLBACK` is unset. `attention_bwd_b` is unchanged. This
kernel runs the *same* `gpu_train_bench` binary twice on the *same* T4 with only
that switch differing:

  * A (optimised): default, subgroup shaders, requires SUBGROUP
  * B (scalar):    FERRISRES_SCALAR_FALLBACK=1, pre-optimisation shaders

The bench uses synthetic tokens, so no corpus, tokenizer or checkpoint is
needed: the kernel cost does not depend on token values. Every reported number
is parsed from the bench's own stdout (the per-kernel table comes from
`FERRISRES_KERNEL_PROFILE=1`); nothing is estimated.

The bench example reads exactly these override variables (examples/gpu_train_bench.rs):

    FERRISRES_BENCH_STEPS, FERRISRES_BENCH_WARMUP, FERRISRES_BENCH_SEQ,
    FERRISRES_BENCH_PRECISION, FERRISRES_BENCH_REFRESH_EVERY,
    FERRISRES_BENCH_PACKED, FERRISRES_BENCH_JSON

and profiling is requested by `FERRISRES_KERNEL_PROFILE` (src/compute/profile.rs).
The A/B switch itself is `FERRISRES_SCALAR_FALLBACK` (src/autodiff/gpu_ops.rs).

Primary pair: seq 512, f32, 10 measured steps, 2 warm-up steps. A second pair
at seq 1024/ternary runs only if the wall-clock budget still allows it.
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
BRANCH = "feat/kernel-perf"
# The perf commit that added the subgroup attention shaders.
EXPECTED_COMMIT = "234370f8b26db6c0379546954d27a53642e22c68"

WORK = Path("/kaggle/working")
REPO = WORK / "ferrisres-src"
LOG_DIR = WORK / "logs"
SUMMARY = WORK / "attention-ab-summary.json"
BENCH = WORK / "gpu_train_bench"
BIN = WORK / "ferrisres"

STEPS = int(os.environ.get("AB_STEPS", "10"))
WARMUP = int(os.environ.get("AB_WARMUP", "2"))
# (name, seq, precision, optional). The second pair is best-effort.
CONFIGS = [
    ("seq512_f32", 512, "f32", False),
    ("seq1024_ternary", 1024, "ternary", True),
]
# Build (~20 min) + pair 1 + a possible second pair. Pair 2 only starts with
# enough time left to finish; its numbers never change pair 1's verdict.
TOTAL_BUDGET_SEC = float(os.environ.get("TOTAL_BUDGET_SEC", str(3 * 3600)))
SECOND_PAIR_MIN_REMAINING_SEC = float(
    os.environ.get("SECOND_PAIR_MIN_REMAINING_SEC", str(20 * 60))
)
RUN_TIMEOUT_SEC = float(os.environ.get("RUN_TIMEOUT_SEC", str(35 * 60)))
NOISE_TOLERANCE = 1.05

ANSI = re.compile(r"\x1b\[[0-9;]*m")
T0 = time.time()
STATE = {
    "kernel": "ferrisres-attention-ab",
    "branch": BRANCH,
    "expected_commit": EXPECTED_COMMIT,
    "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "steps": STEPS,
    "warmup": WARMUP,
    "noise_tolerance": NOISE_TOLERANCE,
    "configs": [
        {"name": name, "seq": seq, "precision": precision, "optional": optional}
        for name, seq, precision, optional in CONFIGS
    ],
    "runs": {},
    "pairs": {},
    "assertions": {},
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
        f"HEAD {head} != expected {EXPECTED_COMMIT}; refusing to A/B a different tree",
    )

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
WANTED_KERNELS = ("attention_fwd", "attention_bwd_a", "attention_bwd_b")
SPEED_GATED_KERNELS = ("attention_fwd", "attention_bwd_a")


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


def bench_run(label, seq, precision, scalar, timeout):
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
        }
    )
    if scalar:
        env["FERRISRES_SCALAR_FALLBACK"] = "1"
    log_path = LOG_DIR / f"bench_{label}.log"
    log(
        f"BENCH {label}: seq={seq} precision={precision} "
        f"scalar_fallback={int(scalar)} profile=1 steps={STEPS} warmup={WARMUP}"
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
        "scalar_fallback": scalar,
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


def compare_pair(pair_name, optimised, scalar):
    """Delta is (optimised - scalar) / scalar; negative means optimised faster."""
    pair = {"optimised_run": optimised["label"], "scalar_run": scalar["label"]}
    for key in ("tokens_per_s",):
        a, b = optimised.get(key), scalar.get(key)
        if a and b:
            pair[f"{key}_delta_pct"] = round(100.0 * (a - b) / b, 2)
            pair[f"{key}_speedup"] = round(a / b, 3)
    if optimised.get("mean") and scalar.get("mean"):
        for key in ("forward_ms", "backward_ms", "total_ms"):
            a = optimised["mean"].get(key)
            b = scalar["mean"].get(key)
            if a and b:
                pair[f"{key}_delta_pct"] = round(100.0 * (a - b) / b, 2)
    kernels = {}
    for name in WANTED_KERNELS:
        a = optimised["kernels"].get(name)
        b = scalar["kernels"].get(name)
        if a and b and a.get("ms_per_call") and b.get("ms_per_call"):
            kernels[name] = {
                "optimised_ms_per_call": a["ms_per_call"],
                "scalar_ms_per_call": b["ms_per_call"],
                "delta_pct": round(
                    100.0 * (a["ms_per_call"] - b["ms_per_call"]) / b["ms_per_call"], 2
                ),
                "speedup": round(b["ms_per_call"] / a["ms_per_call"], 3),
                "optimised_calls": a["calls"],
                "scalar_calls": b["calls"],
            }
        else:
            kernels[name] = {
                "optimised_ms_per_call": a.get("ms_per_call") if a else None,
                "scalar_ms_per_call": b.get("ms_per_call") if b else None,
                "delta_pct": None,
                "speedup": None,
            }
    pair["kernels"] = kernels
    STATE["pairs"][pair_name] = pair
    return pair


def check_run(pair_name, role, result):
    problems = []
    if result["exit_code"] != 0:
        problems.append(f"{role} exit_code={result['exit_code']}")
    if result["timed_out"]:
        problems.append(f"{role} hit the run budget")
    if result["steps_measured"] != STEPS:
        problems.append(
            f"{role} measured {result['steps_measured']}/{STEPS} steps"
        )
    if not result["mean"]:
        problems.append(f"{role} printed no mean line")
    if not result["tokens_per_s"]:
        problems.append(f"{role} printed no tokens/s")
    if not result["all_losses_finite"]:
        problems.append(f"{role} printed a non-finite loss")
    if result["nonfinite_lines"]:
        problems.append(f"{role} printed NaN/inf")
    for name in WANTED_KERNELS:
        if name not in result["kernels"]:
            problems.append(f"{role} profile has no {name} row")
    return problems


def check_speed(pair_name, pair):
    problems = []
    for name in SPEED_GATED_KERNELS:
        k = pair["kernels"].get(name, {})
        a, b = k.get("optimised_ms_per_call"), k.get("scalar_ms_per_call")
        if not a or not b:
            problems.append(f"{pair_name}: cannot compare {name} (missing ms/call)")
            continue
        ratio = a / b
        STATE["assertions"][f"{pair_name}.{name}"] = {
            "optimised_ms_per_call": a,
            "scalar_ms_per_call": b,
            "ratio_optimised_over_scalar": round(ratio, 4),
            "tolerance": NOISE_TOLERANCE,
            "passed": ratio <= NOISE_TOLERANCE,
        }
        if ratio > NOISE_TOLERANCE:
            problems.append(
                f"{pair_name}: {name} is {ratio:.3f}x scalar "
                f"({a:.4f} vs {b:.4f} ms/call), over the {NOISE_TOLERANCE:.2f}x tolerance"
            )
    return problems


problems = []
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
    timeout = max(60.0, min(RUN_TIMEOUT_SEC, remaining_budget() - 60.0))
    optimised = bench_run(f"optimised_{pair_name}", seq, precision, False, timeout)
    scalar = bench_run(f"scalar_{pair_name}", seq, precision, True, timeout)
    pair = compare_pair(pair_name, optimised, scalar)
    write_state()
    log(f"PAIR {pair_name} " + json.dumps(pair, indent=2))
    problems += check_run(pair_name, "optimised", optimised)
    problems += check_run(pair_name, "scalar", scalar)
    problems += check_speed(pair_name, pair)

# --- verdict ---------------------------------------------------------------

subgroup_seen = any(
    "SUBGROUP" in (r.get("adapter") or {}).get("features", "")
    for r in STATE["runs"].values()
    if isinstance(r, dict) and r.get("adapter")
)
STATE["subgroup_enabled"] = subgroup_seen
if not subgroup_seen:
    problems.append(
        "the T4 adapter did not report SUBGROUP; the optimised run would silently "
        "use the scalar shaders and the A/B would be meaningless"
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
