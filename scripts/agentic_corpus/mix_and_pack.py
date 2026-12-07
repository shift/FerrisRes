#!/usr/bin/env python3
"""Assemble a mixed u16 training/validation shard from packed token streams.

`ferrisres corpus build` can mix text sources but cannot read an already-packed
`*.bin`, cannot honour a per-source weight when packing, and drops a whole
JSONL file if any line lacks a ``text`` field. So this script does the mixing at
the token level, after the agentic text has been tokenized by the Rust corpus
builder with the exact 0.2.0 tokenizer.

Inputs
------
* ``--general-train``: one or more packed u16 LE shards (the 208M corpus).
* ``--agentic-train``: packed u16 LE shard produced by ``ferrisres corpus
  build`` from the agentic text slice.
* ``--agentic-val``: packed u16 LE validation shard, same provenance.
* ``--general-val``: optional packed val shard. When absent,
  ``--val-tokens`` worth of tokens are carved from the end of the general
  train stream and removed from training.

Outputs
-------
``<out>/shards/train-00000.bin``, ``<out>/shards/val-00000.bin``,
``<out>/manifest.json`` and ``<out>/SHA256SUMS``.

Determinism: no clock, no network, sorted JSON keys. The same inputs and
arguments produce byte-identical outputs and manifest.

This script deliberately does **not** tokenize. A Python re-implementation of
the byte-level BPE + agentic template would drift from the Rust tokenizer and
silently train on different ids than inference produces. Use
``ferrisres corpus build`` for that step; see docs/research/111m-real-run.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

EXPECTED_TOKENIZER_SHA = (
    "1e92eeeb5e9caf4234752a51386ea5ad8d472a0a74e7e40e447cc7a8353e4424"
)


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def read_shard(path: Path, vocab: int) -> bytes:
    """Read a u16 LE shard and check every id is inside the vocabulary."""
    data = path.read_bytes()
    if len(data) % 2 != 0:
        raise SystemExit(f"{path}: odd byte length {len(data)}; expected u16 LE ids")
    if not data:
        raise SystemExit(f"{path}: empty token shard")
    ids = memoryview(data).cast("H")
    bad = next((i for i, value in enumerate(ids) if value >= vocab), None)
    if bad is not None:
        raise SystemExit(
            f"{path}: token at index {bad} is {ids[bad]} >= vocab {vocab}; "
            "the shard and the tokenizer do not match"
        )
    return data


def tokens(data: bytes) -> int:
    return len(data) // 2


def repeat_to(data: bytes, target_tokens: int) -> tuple[bytes, int]:
    """Repeat `data` until at least `target_tokens`, then truncate to it."""
    if target_tokens <= 0:
        return b"", 0
    if not data:
        raise SystemExit("cannot repeat an empty agentic shard")
    have = tokens(data)
    whole, remainder = divmod(target_tokens, have)
    out = data * whole
    if remainder:
        out += data[: remainder * 2]
    return out, whole + (1 if remainder else 0)


def build_mixed(
    general_train: list[bytes],
    general_val: list[bytes],
    agentic_train: bytes,
    agentic_val: bytes,
    *,
    agentic_fraction: float,
    val_tokens: int,
) -> dict:
    """Pure mixing function: returns the two output byte strings and counts."""
    general = b"".join(general_train)
    general_total = tokens(general)

    val_bytes = b"".join(general_val)
    if val_bytes:
        general_train_bytes = general
        carved = 0
    else:
        if val_tokens <= 0:
            raise SystemExit("--val-tokens must be > 0 when no --general-val is given")
        carved = min(val_tokens, max(0, general_total - 1))
        if carved <= 0:
            raise SystemExit("general train stream is too small to carve a val shard")
        keep = (general_total - carved) * 2
        general_train_bytes = general[:keep]
        val_bytes = general[keep:]
    general_train_total = tokens(general_train_bytes)
    general_val_total = tokens(val_bytes)

    target = int(round(general_train_total * agentic_fraction))
    if target <= 0:
        raise SystemExit("agentic fraction produced zero agentic tokens")
    agentic_repeated, repeats = repeat_to(agentic_train, target)

    # Train: general first, agentic appended. The trainer shuffles windows with
    # a seeded permutation, so position does not bias the source mix.
    train_bytes = general_train_bytes + agentic_repeated
    # Validation reads the first N windows in token order, so put agentic first
    # to guarantee both sources are represented in the fixed val set.
    val_out = agentic_val + val_bytes

    return {
        "train": train_bytes,
        "val": val_out,
        "general_train_tokens": general_train_total,
        "general_val_tokens": general_val_total,
        "general_carved_val_tokens": carved,
        "agentic_train_tokens_available": tokens(agentic_train),
        "agentic_train_tokens_used": tokens(agentic_repeated),
        "agentic_repeats": repeats,
        "agentic_val_tokens": tokens(agentic_val),
        "train_tokens": tokens(train_bytes),
        "val_tokens": tokens(val_out),
        "agentic_fraction_realised": (
            tokens(agentic_repeated) / tokens(train_bytes) if train_bytes else 0.0
        ),
    }


def source_record(role: str, path: Path, data: bytes, licence: str) -> dict:
    return {
        "role": role,
        "path": str(path),
        "bytes": len(data),
        "tokens": tokens(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "licence": licence,
    }


def self_test() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        # 10 general tokens and 3 agentic tokens, token value == ordinal.
        general = b"".join(i.to_bytes(2, "little") for i in range(10))
        agentic = b"".join(i.to_bytes(2, "little") for i in range(3))
        (root / "g.bin").write_bytes(general)
        result = build_mixed(
            [read_shard(root / "g.bin", 32768)],
            [],
            agentic,
            agentic,
            agentic_fraction=0.2,
            val_tokens=2,
        )
        # 8 general train tokens + round(8 * 0.2) = 2 agentic tokens.
        assert result["general_train_tokens"] == 8, result
        assert result["general_val_tokens"] == 2, result
        assert result["agentic_train_tokens_used"] == 2, result
        assert result["train_tokens"] == 10, result
        # Val is agentic first, then the carved general tail.
        assert result["val"][: 3 * 2] == agentic, result["val"][:6]
        assert result["val"][6:] == general[-4:], result["val"][6:]
        # Determinism of the pure function.
        again = build_mixed(
            [read_shard(root / "g.bin", 32768)],
            [],
            agentic,
            agentic,
            agentic_fraction=0.2,
            val_tokens=2,
        )
        assert again == result
        print("self-test ok:", json.dumps({
            k: result[k] for k in ("train_tokens", "val_tokens", "agentic_repeats")
        }))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--general-train", type=Path, nargs="+", required=False)
    parser.add_argument("--general-val", type=Path, nargs="*", default=[])
    parser.add_argument("--agentic-train", type=Path, required=False)
    parser.add_argument("--agentic-val", type=Path, required=False)
    parser.add_argument("--tokenizer", type=Path, required=False)
    parser.add_argument("--vocab", type=int, default=32768)
    parser.add_argument("--agentic-fraction", type=float, default=0.04)
    parser.add_argument("--val-tokens", type=int, default=2_000_000)
    parser.add_argument("--general-licence", default=None)
    parser.add_argument("--agentic-licence", default="AGPL-3.0-or-later")
    parser.add_argument("--name", default="frs-s-mixed")
    parser.add_argument("--version", default="0.1.0")
    parser.add_argument("--out", type=Path, required=False)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)

    if args.self_test:
        return self_test()

    missing = [
        name
        for name, value in (
            ("--general-train", args.general_train),
            ("--agentic-train", args.agentic_train),
            ("--agentic-val", args.agentic_val),
            ("--tokenizer", args.tokenizer),
            ("--out", args.out),
        )
        if not value
    ]
    if missing:
        parser.error("required arguments: " + ", ".join(missing))
    if not args.general_licence:
        parser.error("--general-licence is required; the manifest must record it")
    if not (0.0 < args.agentic_fraction < 1.0):
        parser.error("--agentic-fraction must be in (0, 1)")

    tokenizer_sha = sha256_file(args.tokenizer)
    if tokenizer_sha != EXPECTED_TOKENIZER_SHA:
        raise SystemExit(
            f"tokenizer {args.tokenizer} sha256 {tokenizer_sha} != expected "
            f"{EXPECTED_TOKENIZER_SHA} (frs-tokenizer-32k 0.2.0). A mixed shard "
            "built with different merges is not trainable with this model."
        )

    general_train_paths = [p for p in args.general_train if p.is_file()]
    if len(general_train_paths) != len(args.general_train):
        raise SystemExit("one or more --general-train paths are missing")
    general_train = [read_shard(p, args.vocab) for p in general_train_paths]
    general_val = [read_shard(p, args.vocab) for p in args.general_val]
    agentic_train = read_shard(args.agentic_train, args.vocab)
    agentic_val = read_shard(args.agentic_val, args.vocab)

    mixed = build_mixed(
        general_train,
        general_val,
        agentic_train,
        agentic_val,
        agentic_fraction=args.agentic_fraction,
        val_tokens=args.val_tokens,
    )

    out = args.out
    shards = out / "shards"
    shards.mkdir(parents=True, exist_ok=True)
    train_path = shards / "train-00000.bin"
    val_path = shards / "val-00000.bin"
    train_path.write_bytes(mixed["train"])
    val_path.write_bytes(mixed["val"])

    manifest = {
        "name": args.name,
        "version": args.version,
        "builder": "scripts/agentic_corpus/mix_and_pack.py",
        "tokenizer": {
            "path": str(args.tokenizer),
            "sha256": tokenizer_sha,
            "vocab": args.vocab,
            "id": f"ferrisres-bpe-v1-{tokenizer_sha}",
        },
        "mix": {
            "agentic_fraction_requested": args.agentic_fraction,
            "agentic_fraction_realised": round(mixed["agentic_fraction_realised"], 8),
            "agentic_repeats": mixed["agentic_repeats"],
            "agentic_train_tokens_available": mixed["agentic_train_tokens_available"],
            "agentic_train_tokens_used": mixed["agentic_train_tokens_used"],
            "general_train_tokens": mixed["general_train_tokens"],
            "general_val_tokens": mixed["general_val_tokens"],
            "general_carved_val_tokens": mixed["general_carved_val_tokens"],
            "train_tokens": mixed["train_tokens"],
            "val_tokens": mixed["val_tokens"],
            "train_order": "general-then-agentic; WindowSampler shuffles windows",
            "val_order": "agentic-first-then-general; first N windows are scored",
        },
        "sources": {
            "general": {
                "licence": args.general_licence,
                "train": [
                    source_record("general-train", p, d, args.general_licence)
                    for p, d in zip(general_train_paths, general_train)
                ],
                "val": [
                    source_record("general-val", p, d, args.general_licence)
                    for p, d in zip(args.general_val, general_val)
                ],
            },
            "agentic": {
                "licence": args.agentic_licence,
                "train": source_record(
                    "agentic-train", args.agentic_train, agentic_train,
                    args.agentic_licence,
                ),
                "val": source_record(
                    "agentic-val", args.agentic_val, agentic_val,
                    args.agentic_licence,
                ),
            },
        },
        "outputs": [
            {
                "file": str(train_path.relative_to(out)),
                "split": "train",
                "bytes": len(mixed["train"]),
                "tokens": mixed["train_tokens"],
                "sha256": hashlib.sha256(mixed["train"]).hexdigest(),
            },
            {
                "file": str(val_path.relative_to(out)),
                "split": "val",
                "bytes": len(mixed["val"]),
                "tokens": mixed["val_tokens"],
                "sha256": hashlib.sha256(mixed["val"]).hexdigest(),
            },
        ],
    }
    manifest_bytes = (
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    (out / "manifest.json").write_bytes(manifest_bytes)
    sums = []
    for item in manifest["outputs"]:
        sums.append(f"{item['sha256']}  {item['file']}")
    sums.append(
        f"{hashlib.sha256(manifest_bytes).hexdigest()}  manifest.json"
    )
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")

    print(f"mixed corpus: {out}")
    print(f"  tokenizer: {tokenizer_sha}")
    print(f"  train: {mixed['train_tokens']} tokens, "
          f"{len(mixed['train'])} bytes")
    print(f"  val:   {mixed['val_tokens']} tokens, {len(mixed['val'])} bytes")
    print(f"  agentic: {mixed['agentic_train_tokens_used']} tokens "
          f"({mixed['agentic_repeats']}× over {mixed['agentic_train_tokens_available']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
