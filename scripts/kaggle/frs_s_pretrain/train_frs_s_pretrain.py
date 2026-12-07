#!/usr/bin/env python3
"""First real 111M (`frs-s`) run: mixed 208M general + agentic control text.

This kernel is the *real* run the gate was preparing for. It differs from
`frs_s_gate` in one decisive way: the training stream is the packed 208M-token
general shard with a small agentic control-token slice mixed in, so the shipping
features (MTP + RiRoPE) and the agentic control tokens are present from step 0.

What it does, in order:

  1. Clones `integrate/agentic-vision-perf` and checks out the pinned commit
     `7b27fca4c6c16922eb7c6d8a2dfe892007fb6aa8`.
  2. Builds `ferrisres`, runs the 5/5 GPU parity gate and checks the flags.
  3. Regenerates the agentic corpus, keeps its `{"text": ...}` records, and
     tokenizes them with `frs-tokenizer-32k` 0.2.0 through `corpus build`.
  4. Mixes the two packed u16 streams at the token level (general first,
     agentic appended for train; agentic first for val so the fixed val windows
     include both). Refuses a tokenizer hash mismatch and ids outside vocab.
  5. Trains a fresh 111M f32 GPU run with `--mtp-loss-weight 0.5
     --rirope-block-size 8` and `--chat-template agentic`, validating every 50
     steps, checkpointing every 25 steps, and stopping cleanly at the 5.5 h
     budget.

MTP and RiRoPE are fresh-run only. This kernel never passes `--resume`, and
(currently) an MTP checkpoint cannot be loaded by the trainer at all, so the run
is intentionally scoped to one session. See docs/research/111m-real-run.md.

No dataset is written back to Kaggle by this script; it prints and writes
`/kaggle/working/frs-s-pretrain-summary.json`. Do not launch it from CI.
"""

import array
import glob
import hashlib
import json
import os
import re
import shutil
import statistics
import struct
import subprocess
import sys
import time
from pathlib import Path

REPO_URL = "https://github.com/shift/ferrisres.git"
BRANCH = "integrate/agentic-vision-perf"
PINNED_COMMIT = os.environ.get(
    "FERRISRES_COMMIT", "7b27fca4c6c16922eb7c6d8a2dfe892007fb6aa8"
)
TOKENIZER_REL = "artifacts/frs-tokenizer-32k/0.2.0/tokenizer.json"
EXPECTED_TOKENIZER_SHA = (
    "1e92eeeb5e9caf4234752a51386ea5ad8d472a0a74e7e40e447cc7a8353e4424"
)

WORK = Path("/kaggle/working")
REPO = WORK / "ferrisres-src"
LOG_DIR = WORK / "logs"
SUMMARY = WORK / "frs-s-pretrain-summary.json"
CKPT = WORK / "frs-s-pretrain.ckpt"
MIXED = WORK / "frs-s-mixed"
AGENTIC = REPO / "runs" / "frs-s-agentic-32k"

SEQ_LEN = int(os.environ.get("SEQ_LEN", "4096"))
TRAIN_TOKENS = int(os.environ.get("TRAIN_TOKENS", "7500000"))
AGENTIC_FRACTION = float(os.environ.get("AGENTIC_FRACTION", "0.04"))
VAL_TOKENS = int(os.environ.get("VAL_TOKENS", "2000000"))
MTP_WEIGHT = os.environ.get("MTP_WEIGHT", "0.5")
RIROPE_BLOCK = os.environ.get("RIROPE_BLOCK", "8")
CHECKPOINT_EVERY = int(os.environ.get("CHECKPOINT_EVERY", "25"))
VAL_EVERY = int(os.environ.get("VAL_EVERY", "50"))
VAL_WINDOWS = int(os.environ.get("VAL_WINDOWS", "32"))
PROBE_SECONDS = float(os.environ.get("PROBE_SECONDS", "600"))
CHECKPOINT_WAIT_SEC = float(os.environ.get("CHECKPOINT_WAIT_SEC", "1800"))
# This week has 5.5 h of quota left. Leave the last 10 min for the summary and
# checkpoint finalisation; a clean `--tokens` finish is preferred.
TOTAL_BUDGET_SEC = float(os.environ.get("TOTAL_BUDGET_SEC", str(5.5 * 3600)))
EXPORT_RESERVE_SEC = float(os.environ.get("EXPORT_RESERVE_SEC", "600"))

ANSI = re.compile(r"\x1b\[[0-9;]*m")
T0 = time.time()
STATE = {
    "kernel": "ferrisres-frs-s-pretrain-v1",
    "branch": BRANCH,
    "pinned_commit": PINNED_COMMIT,
    "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "config": {
        "seq_len": SEQ_LEN,
        "train_tokens": TRAIN_TOKENS,
        "agentic_fraction": AGENTIC_FRACTION,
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


def clean(text):
    return ANSI.sub("", text)


def write_state():
    tmp = SUMMARY.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(STATE, indent=2, sort_keys=True))
    tmp.replace(SUMMARY)


def run(cmd, **kw):
    log("$ " + " ".join(str(c) for c in cmd))
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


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


def sha256_file(path):
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


# --- host: NVIDIA Vulkan userspace + Rust + build --------------------------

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
    r = run(["git", "clone", "--branch", BRANCH, "--depth", "80", REPO_URL, str(REPO)], timeout=900)
    if r.returncode != 0:
        fail("clone", "git clone failed", r.stdout + r.stderr)
r = run(["git", "-C", str(REPO), "checkout", "--detach", PINNED_COMMIT], timeout=600)
if r.returncode != 0:
    fail("clone", f"cannot check out pinned commit {PINNED_COMMIT}", r.stdout + r.stderr)
head = run(["git", "-C", str(REPO), "rev-parse", "HEAD"]).stdout.strip()
STATE["commit"] = head
STATE["commit_subject"] = run(["git", "-C", str(REPO), "log", "-1", "--format=%s"]).stdout.strip()
log(f"commit {head} {STATE['commit_subject']}")
if head != PINNED_COMMIT:
    fail("clone", f"checked out {head}, expected pinned {PINNED_COMMIT}")

TOKENIZER = REPO / TOKENIZER_REL
if not TOKENIZER.exists():
    fail("tokenizer", f"missing tokenizer artefact {TOKENIZER}")
tokenizer_sha = sha256_file(TOKENIZER)
STATE["tokenizer"] = str(TOKENIZER.relative_to(REPO))
STATE["tokenizer_sha256"] = tokenizer_sha
if tokenizer_sha != EXPECTED_TOKENIZER_SHA:
    fail("tokenizer", f"tokenizer.json sha256 {tokenizer_sha} != {EXPECTED_TOKENIZER_SHA}")

BIN = WORK / "ferrisres"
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
r = subprocess.run(
    ["cargo", "build", "--release", "--bin", "ferrisres"],
    cwd=str(REPO), env=build_env, capture_output=True, text=True,
)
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

# --- parity gate: all five GPU/CPU parity cases ----------------------------

parity_env = {
    **build_env,
    **{k: ENV[k] for k in ("VK_ICD_FILENAMES", "VK_DRIVER_FILES", "WGPU_BACKEND", "RUST_LOG")},
}
parity = run(
    ["cargo", "test", "--release", "--test", "gpu_train_parity", "--", "--ignored", "--nocapture"],
    cwd=str(REPO), env=parity_env, timeout=2400,
)
parity_text = clean(parity.stdout + parity.stderr)
(LOG_DIR / "parity.log").write_text(parity_text)
log(f"parity rc={parity.returncode}")
print(parity_text[-4000:], flush=True)
STATE["parity_rc"] = parity.returncode
if parity.returncode != 0:
    fail("parity", "gpu_train_parity failed on the T4", parity_text)
passed_m = re.search(r"test result: ok\. (\d+) passed", parity_text)
if not passed_m or int(passed_m.group(1)) != 5:
    fail("parity", "expected 5/5 parity tests", parity_text)
STATE["parity_passed"] = 5
log("parity 5/5")

help_text = run([str(BIN), "train", "--help"], env=ENV).stdout
for flag in ("--mtp-loss-weight", "--rirope-block-size", "--precision", "--device",
             "--chat-template", "--val-data", "--tokens", "--data-format"):
    if flag not in help_text:
        fail("build", f"binary has no {flag} in `train --help`", help_text)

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

# --- data: agentic text tokenized by the Rust builder ----------------------

r = run(
    [sys.executable, "scripts/agentic_corpus/generate.py", "--out", str(AGENTIC)],
    cwd=str(REPO), env=ENV, timeout=1800,
)
(LOG_DIR / "corpus-generate.log").write_text(r.stdout + r.stderr)
log(f"corpus generate rc={r.returncode}")
if r.returncode != 0:
    fail("data", "agentic corpus generation failed", r.stdout + r.stderr)


def text_only(src: Path, dst: Path) -> int:
    """Keep only `{"text": ...}` records; corpus build needs one shape/file."""
    kept = 0
    with src.open() as reader, dst.open("w") as writer:
        for line in reader:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if "text" not in record:
                continue
            writer.write(json.dumps({"text": record["text"]}, ensure_ascii=False,
                                    sort_keys=True, separators=(",", ":")) + "\n")
            kept += 1
    return kept


train_text = AGENTIC / "train-text.jsonl"
train_records = text_only(AGENTIC / "train.jsonl", train_text)

# The validator splits by document hash. One val file with val=0.999999 could
# land in train by chance, so write each val record as its own .txt document:
# the builder then has ~N independent hashes and at least one lands in val.
val_docs = AGENTIC / "val-docs"
if val_docs.exists():
    shutil.rmtree(val_docs)
val_docs.mkdir(parents=True)
val_records = 0
with (AGENTIC / "val.jsonl").open() as reader:
    for line in reader:
        line = line.strip()
        if not line:
            continue
        record = json.loads(line)
        if "text" not in record:
            continue
        (val_docs / f"{val_records:05d}.txt").write_text(record["text"], encoding="utf-8")
        val_records += 1
STATE["agentic_text_records"] = {"train": train_records, "val": val_records}
log(f"agentic text records: train={train_records} val={val_records}")
if train_records == 0 or val_records == 0:
    fail("data", "the agentic text slice is empty")


def write_plan(path: Path, name: str, source: Path, val_fraction: float):
    plan = {
        "name": name,
        "version": "0.1.0",
        "seq_len": 1,
        "seed": 20261207,
        "tokenizer": {"kind": "bpe", "path": str(TOKENIZER)},
        "sources": [{
            "id": name,
            "kind": "local",
            "path": str(source),
            "licence": "AGPL-3.0-or-later",
            "revision": "0.2.0",
            "weight": 1.0,
        }],
        "split": {"val": val_fraction, "heldout": 0.0},
    }
    path.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")


def corpus_build(plan_path: Path, out_dir: Path):
    if out_dir.exists():
        shutil.rmtree(out_dir)
    r = run([str(BIN), "corpus", "build", "--plan", str(plan_path), "--out", str(out_dir)],
            cwd=str(REPO), env=ENV, timeout=1800)
    (LOG_DIR / f"corpus-build-{out_dir.name}.log").write_text(r.stdout + r.stderr)
    if r.returncode != 0:
        fail("data", f"corpus build failed for {out_dir.name}", r.stdout + r.stderr)
    manifest = json.loads((out_dir / "manifest.json").read_text())
    if manifest["tokenizer"]["sha256"] != EXPECTED_TOKENIZER_SHA:
        fail("data", f"{out_dir} was not built with tokenizer 0.2.0", json.dumps(manifest["tokenizer"]))
    return manifest


train_plan = AGENTIC / "train-plan.json"
val_plan = AGENTIC / "val-plan.json"
write_plan(train_plan, "frs-s-agentic-train", train_text, 0.0)
write_plan(val_plan, "frs-s-agentic-val", val_docs, 0.999999)
train_manifest = corpus_build(train_plan, AGENTIC / "train-packed")
val_manifest = corpus_build(val_plan, AGENTIC / "val-packed")
agentic_train_path = AGENTIC / "train-packed" / "shards" / "train-00000.bin"
agentic_val_path = AGENTIC / "val-packed" / "shards" / "val-00000.bin"
STATE["agentic_tokens"] = {
    "train": train_manifest["counts"]["tokens_by_split"].get("train"),
    "val": val_manifest["counts"]["tokens_by_split"].get("val"),
}
log(f"agentic packed tokens: {STATE['agentic_tokens']}")
if not agentic_train_path.exists() or not agentic_val_path.exists():
    fail("data", "corpus build did not write the expected shard names")

# --- general 208M shard + token-level mix ----------------------------------

general_train = sorted(glob.glob("/kaggle/input/**/train-*.bin", recursive=True))
if not general_train:
    fail("data", "no /kaggle/input/**/train-*.bin; attach sectionme/ferrisres-corpus-208m-32k")
general_val = sorted(glob.glob("/kaggle/input/**/val-*.bin", recursive=True))
STATE["general"] = {"train": general_train, "val": general_val}
log(f"general train shards: {general_train}")
log(f"general val shards:   {general_val}")

# If the 208M dataset ships the tokenizer it was packed with, it must be 0.2.0.
# Ids from a different 32k build are not interchangeable even when they are all
# inside the vocabulary.
dataset_tokenizers = sorted(glob.glob("/kaggle/input/**/tokenizer.json", recursive=True))
STATE["dataset_tokenizers"] = dataset_tokenizers
for candidate in dataset_tokenizers:
    candidate_sha = sha256_file(candidate)
    log(f"dataset tokenizer {candidate} sha256={candidate_sha}")
    if candidate_sha != EXPECTED_TOKENIZER_SHA:
        fail(
            "tokenizer",
            f"the general dataset ships tokenizer {candidate} with sha256 "
            f"{candidate_sha}, but training uses 0.2.0 ({EXPECTED_TOKENIZER_SHA}); "
            "ids are not interchangeable",
        )
if not dataset_tokenizers:
    log("warning: the general dataset ships no tokenizer.json; ids are assumed 0.2.0")


def read_shard(path):
    data = Path(path).read_bytes()
    if len(data) % 2 != 0 or not data:
        fail("data", f"{path}: invalid u16 shard (bytes={len(data)})")
    ids = array.array("H")
    ids.frombytes(data)
    if ids and max(ids) >= 32768:
        fail("data", f"{path}: id {max(ids)} >= vocab 32768")
    return data


general_train_data = [read_shard(p) for p in general_train]
general_val_data = [read_shard(p) for p in general_val]
agentic_train_data = read_shard(agentic_train_path)
agentic_val_data = read_shard(agentic_val_path)
general_bytes = b"".join(general_train_data)
general_tokens = len(general_bytes) // 2
agentic_tokens = len(agentic_train_data) // 2
log(f"general {general_tokens} tokens, agentic {agentic_tokens} tokens")

if general_val_data:
    general_val_bytes = b"".join(general_val_data)
    general_train_bytes = general_bytes
    carved = 0
else:
    carved = min(VAL_TOKENS, max(0, general_tokens - 1))
    if carved <= 0:
        fail("data", "general stream too small to carve a val shard")
    keep = (general_tokens - carved) * 2
    general_train_bytes = general_bytes[:keep]
    general_val_bytes = general_bytes[keep:]
general_train_tokens = len(general_train_bytes) // 2
general_val_tokens = len(general_val_bytes) // 2

target_agentic = int(round(general_train_tokens * AGENTIC_FRACTION))
if target_agentic <= 0:
    fail("data", "agentic fraction produced zero tokens")
whole, remainder = divmod(target_agentic, agentic_tokens)
agentic_repeated = agentic_train_data * whole
if remainder:
    agentic_repeated += agentic_train_data[: remainder * 2]
train_bytes = general_train_bytes + agentic_repeated
# Agentic val first: ValidationData scores the first N windows in token order.
val_bytes = agentic_val_data + general_val_bytes
if train_bytes == val_bytes:
    fail("data", "mixed train and val shards are byte-identical")

shards_dir = MIXED / "shards"
shards_dir.mkdir(parents=True, exist_ok=True)
train_path = shards_dir / "train-00000.bin"
val_path = shards_dir / "val-00000.bin"
train_path.write_bytes(train_bytes)
val_path.write_bytes(val_bytes)
train_sha = hashlib.sha256(train_bytes).hexdigest()
val_sha = hashlib.sha256(val_bytes).hexdigest()
mixed_manifest = {
    "name": "frs-s-mixed-208m-agentic",
    "version": "0.1.0",
    "builder": "scripts/kaggle/frs_s_pretrain/train_frs_s_pretrain.py",
    "tokenizer": {"path": TOKENIZER_REL, "sha256": tokenizer_sha, "vocab": 32768},
    "mix": {
        "agentic_fraction_requested": AGENTIC_FRACTION,
        "agentic_repeats": whole + (1 if remainder else 0),
        "agentic_tokens_used": target_agentic,
        "general_train_tokens": general_train_tokens,
        "general_val_tokens": general_val_tokens,
        "general_carved_val_tokens": carved,
        "train_tokens": len(train_bytes) // 2,
        "val_tokens": len(val_bytes) // 2,
    },
    "sources": {
        "general": {"licence": "SEE-DATASET-CARD", "train": general_train, "val": general_val},
        "agentic": {"licence": "AGPL-3.0-or-later", "train": str(agentic_train_path),
                    "val": str(agentic_val_path)},
    },
    "outputs": [
        {"file": "shards/train-00000.bin", "tokens": len(train_bytes) // 2,
         "bytes": len(train_bytes), "sha256": train_sha},
        {"file": "shards/val-00000.bin", "tokens": len(val_bytes) // 2,
         "bytes": len(val_bytes), "sha256": val_sha},
    ],
}
(MIXED / "manifest.json").write_text(json.dumps(mixed_manifest, indent=2, sort_keys=True) + "\n")
STATE["mix"] = mixed_manifest["mix"]
STATE["mixed"] = {"train": str(train_path), "val": str(val_path),
                  "train_sha256": train_sha, "val_sha256": val_sha}
log(f"mixed train {len(train_bytes) // 2} tokens; val {len(val_bytes) // 2} tokens")

# --- the run: fresh 111M f32 GPU training with MTP + RiRoPE ----------------

TIMING_RE = re.compile(
    r"step timing: total=([0-9.]+)ms fwd=([0-9.]+) bwd=([0-9.]+) acc=([0-9.]+) "
    r"adam=([0-9.]+) reset=([0-9.]+) refresh=([0-9.]+) \(.*?\) ckpt=([0-9.]+)"
)
LOSS_RE = re.compile(r"step (\d+)/(\d+) loss=([0-9.eE+-]+)")
VAL_RE = re.compile(r"step (\d+)/(\d+) val_loss=([0-9.eE+-]+)")
CKPT_RE = re.compile(r"Checkpoint saved: step=(\d+) path=(.+)$")
PARAMS_RE = re.compile(r"^parameters: (\d+) \(hidden")
FIELDS = ["total", "fwd", "bwd", "acc", "adam", "reset", "refresh", "ckpt"]


def train_cmd(batch_size, token_target, output, checkpoint_every, log_every):
    return [
        str(BIN), "train",
        "--data", str(train_path),
        "--data-format", "tokens",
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
        "--mtp-loss-weight", str(MTP_WEIGHT),
        "--rirope-block-size", str(RIROPE_BLOCK),
        "--seq-len", str(SEQ_LEN),
        "--batch-size", str(batch_size),
        "--learning-rate", "3e-4",
        "--tokens", str(token_target),
        "--seed", "42",
        "--checkpoint-every", str(checkpoint_every),
        "--output", str(output),
        "--log-every", str(log_every),
        "--device", "gpu",
        "--val-data", str(val_path),
        "--val-every", str(VAL_EVERY),
        "--val-windows", str(VAL_WINDOWS),
        "--target-params", "111000000",
    ]


def summarise(losses, vals, timings, batch_size):
    steady = timings[1:] if len(timings) > 1 else timings
    med = {k: round(statistics.median([s[k] for s in steady]), 3) for k in FIELDS} if steady else {}
    no_ckpt = [s for s in steady if s.get("ckpt", 0.0) < 500.0] or steady
    med_no_ckpt = (
        {k: round(statistics.median([s[k] for s in no_ckpt]), 3) for k in FIELDS}
        if no_ckpt else {}
    )
    s_per_step = round(med["total"] / 1e3, 3) if med.get("total") else None
    s_per_step_excl = round(med_no_ckpt["total"] / 1e3, 3) if med_no_ckpt.get("total") else None
    tokens_per_step = batch_size * SEQ_LEN
    return {
        "batch_size": batch_size,
        "seq_len": SEQ_LEN,
        "tokens_per_step": tokens_per_step,
        "median_ms_steady": med,
        "s_per_step": s_per_step,
        "tokens_per_s": round(tokens_per_step / s_per_step, 2) if s_per_step else None,
        "median_ms_steady_excl_ckpt": med_no_ckpt,
        "s_per_step_excl_ckpt": s_per_step_excl,
        "tokens_per_s_excl_ckpt": (
            round(tokens_per_step / s_per_step_excl, 2) if s_per_step_excl else None
        ),
        "loss_first": losses[0] if losses else None,
        "loss_last": losses[-1] if losses else None,
        "val_first": vals[0] if vals else None,
        "val_last": vals[-1] if vals else None,
        "losses": losses,
        "vals": vals,
        "timings": timings,
    }


def probe_batch(batch_size):
    """Train for a couple of logged steps, then stop; keep no final checkpoint."""
    output = Path(f"/tmp/frs-s-pretrain-probe-b{batch_size}.ckpt")
    cmd = train_cmd(batch_size, batch_size * SEQ_LEN * 4, output, 0, 1)
    # A probe does not need validation; drop each flag and its value.
    cleaned, skip = [], 0
    for value in cmd:
        if skip:
            skip -= 1
            continue
        if value in ("--val-data", "--val-every", "--val-windows"):
            skip = 1
            continue
        cleaned.append(value)
    cmd = cleaned
    log("PROBE " + " ".join(cmd))
    losses, vals, timings = [], [], []
    started = time.time()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1, env=ENV)
    with (LOG_DIR / f"probe-b{batch_size}.log").open("w") as lf:
        assert proc.stdout is not None
        for raw in proc.stdout:
            line = clean(raw.rstrip("\n"))
            lf.write(line + "\n")
            lf.flush()
            print(line, flush=True)
            lm = LOSS_RE.search(line)
            if lm:
                losses.append({"step": int(lm.group(1)), "total": int(lm.group(2)),
                               "loss": float(lm.group(3))})
            tm = TIMING_RE.search(line)
            if tm:
                timings.append({k: float(v) for k, v in zip(FIELDS, tm.groups())})
            if len(timings) >= 2 or time.time() - started > PROBE_SECONDS:
                proc.terminate()
                break
    try:
        proc.wait(timeout=120)
    except subprocess.TimeoutExpired:
        proc.kill()
    finite = bool(losses) and all(
        row["loss"] == row["loss"] and abs(row["loss"]) != float("inf") for row in losses
    )
    ok = bool(timings) and bool(losses) and finite
    summary = summarise(losses, vals, timings, batch_size)
    log(f"probe batch={batch_size} ok={ok} s/step={summary['s_per_step']} "
        f"tokens/s={summary['tokens_per_s']}")
    return {**{k: v for k, v in summary.items() if k not in ("losses", "vals", "timings")},
            "ok": ok, "log": str(LOG_DIR / f"probe-b{batch_size}.log")}


probes, chosen = [], None
for batch in (8, 4, 2, 1):
    result = probe_batch(batch)
    probes.append(result)
    STATE["batch_probes"] = probes
    write_state()
    if result["ok"]:
        chosen = batch
        break
if chosen is None:
    fail("probe", "no batch size trained; see probe logs", json.dumps(probes, indent=2))
STATE["chosen_batch_size"] = chosen
log(f"chosen batch size {chosen}")

# --- long run -------------------------------------------------------------

deadline = T0 + TOTAL_BUDGET_SEC - EXPORT_RESERVE_SEC
cmd = train_cmd(chosen, TRAIN_TOKENS, CKPT, CHECKPOINT_EVERY, 10)
STATE["train_command"] = cmd
log("TRAIN " + " ".join(cmd))

losses, vals, timings = [], [], []
checkpoints = []
params = None
last_step = 0
stop_reason = None
stop_deadline = None
train_started = time.time()
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                        text=True, bufsize=1, env=ENV)
with (LOG_DIR / "train.log").open("w") as lf:
    assert proc.stdout is not None
    for raw in proc.stdout:
        line = clean(raw.rstrip("\n"))
        lf.write(line + "\n")
        lf.flush()
        print(line, flush=True)
        pm = PARAMS_RE.search(line)
        if pm:
            params = int(pm.group(1))
        lm = LOSS_RE.search(line)
        if lm:
            last_step = int(lm.group(1))
            losses.append({"step": last_step, "total": int(lm.group(2)),
                           "loss": float(lm.group(3))})
        vm = VAL_RE.search(line)
        if vm:
            vals.append({"step": int(vm.group(1)), "val_loss": float(vm.group(3))})
        tm = TIMING_RE.search(line)
        if tm:
            timings.append({k: float(v) for k, v in zip(FIELDS, tm.groups())})
        cm = CKPT_RE.search(line)
        if cm:
            checkpoints.append({"step": int(cm.group(1)), "path": cm.group(2).strip()})
            log(f"checkpoint at step {checkpoints[-1]['step']}")
            STATE["live"] = summarise(losses, vals, timings, chosen)
            STATE["live"].pop("losses", None)
            STATE["live"].pop("vals", None)
            STATE["live"].pop("timings", None)
            write_state()
        now = time.time()
        if stop_reason is None and now >= deadline:
            stop_reason = "wall_clock_budget"
            log("wall-clock budget reached; waiting for the next checkpoint")
        if stop_reason is not None and stop_deadline is None:
            stop_deadline = now + CHECKPOINT_WAIT_SEC
        if stop_reason and checkpoints and checkpoints[-1]["step"] >= last_step:
            log(f"stopping after checkpoint {checkpoints[-1]['step']} ({stop_reason})")
            proc.terminate()
            break
        if stop_deadline is not None and now >= stop_deadline:
            log("no checkpoint within the wait window; stopping on the last one")
            proc.terminate()
            break

if proc.poll() is None:
    try:
        proc.wait(timeout=600)
    except subprocess.TimeoutExpired:
        proc.kill()

summary_train = summarise(losses, vals, timings, chosen)
finite = bool(losses) and all(
    row["loss"] == row["loss"] and abs(row["loss"]) != float("inf") for row in losses
)
if not finite:
    fail("train", "no finite loss lines", json.dumps(summary_train, indent=2))
if len(losses) < 2 or not (losses[-1]["loss"] < losses[0]["loss"]):
    fail("train", f"loss did not fall: {summary_train['loss_first']} -> {summary_train['loss_last']}")
checkpoint_ok = CKPT.exists()
if not checkpoint_ok:
    fail("checkpoint", f"no checkpoint at {CKPT}", json.dumps(summary_train, indent=2))
if not checkpoints:
    fail("checkpoint", "no `Checkpoint saved` line in the log")

header = {}
try:
    with open(CKPT, "rb") as handle:
        head = handle.read(24)
    if head[:8] != b"FRTRAIN1":
        raise ValueError("not an FRTRAIN1 checkpoint")
    header = {
        "version": struct.unpack_from("<I", head, 8)[0],
        "step": struct.unpack_from("<Q", head, 12)[0],
        "precision_code": struct.unpack_from("<I", head, 20)[0],
    }
except Exception as exc:
    STATE["checkpoint_header_error"] = str(exc)

STATE.update({
    "status": "ok",
    "train": {k: v for k, v in summary_train.items() if k not in ("losses", "vals", "timings")},
    "parameters": params,
    "parameter_count_is_base_shape": params == 110_729_480,
    "mtp_expected_total_with_head": 111_910_664,
    "steps_measured": len(timings),
    "loss_first": losses[0],
    "loss_last": losses[-1],
    "loss_fell": True,
    "val_first": vals[0] if vals else None,
    "val_last": vals[-1] if vals else None,
    "checkpoint": str(CKPT),
    "checkpoint_bytes": CKPT.stat().st_size,
    "checkpoint_header": header,
    "checkpoints_this_session": checkpoints,
    "stop_reason": stop_reason or "completed",
    "tokens_trained_this_session": max(0, last_step) * chosen * SEQ_LEN,
    "target_tokens": TRAIN_TOKENS,
    "training_only": True,
    "resume_used": False,
    "resume_note": (
        "MTP/RiRoPE are fresh-run only; an MTP checkpoint currently cannot be "
        "loaded by the trainer at all. This run is one session by design."
    ),
    "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "wall_clock_seconds": round(time.time() - T0, 1),
})
write_state()
log("SUMMARY " + json.dumps({
    "chosen_batch_size": STATE.get("chosen_batch_size"),
    "tokens_per_s": STATE.get("train", {}).get("tokens_per_s"),
    "s_per_step": STATE.get("train", {}).get("s_per_step"),
    "loss_first": STATE.get("loss_first"),
    "loss_last": STATE.get("loss_last"),
    "val_last": STATE.get("val_last"),
    "checkpoint": STATE.get("checkpoint"),
}, indent=2))
log("done")
