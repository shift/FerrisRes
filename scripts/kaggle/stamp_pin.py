#!/usr/bin/env python3
"""Pin every kernel in this repository to one verified commit on origin/main.

A 45 h campaign must name an exact commit, and the operator must not edit the
hash by hand in five files. This script:

  1. refuses anything that is not a full 40-hex commit (no abbreviation, no
     branch name, no all-zero sentinel);
  2. refuses a hash that is not an object in this repository
     (`git cat-file -e <sha>^{commit}`);
  3. refuses a hash that is not reachable from `origin/main`
     (`git merge-base --is-ancestor <sha> origin/main`), because a commit that
     only exists on a feature branch disappears when that branch is deleted;
  4. rewrites `DEFAULT_COMMIT` in every `scripts/kaggle/*/` directory that
     contains `train_frs_s_pretrain.py`, leaving the trailing comment intact;
  5. prints a unified diff and exits without writing if every kernel is already
     pinned to the requested hash.

Usage:

    scripts/kaggle/stamp_pin.py <40-hex-sha>
    scripts/kaggle/stamp_pin.py --root . <40-hex-sha>

Exit codes: 0 pinned (or already pinned), 2 bad argument, 3 git refusal,
4 no kernel found, 5 no kernel has a DEFAULT_COMMIT line. A kernel that pins
through another variable is skipped with a warning and left untouched.

The git binary is `git` from PATH; `STAMP_PIN_GIT` overrides it for tests.
"""

import difflib
import os
import re
import subprocess
import sys
from pathlib import Path

KERNEL_GLOB = "scripts/kaggle/*/train_frs_s_pretrain.py"
COMMIT_RE = re.compile(r"(?m)^(DEFAULT_COMMIT\s*=\s*\")([0-9a-fA-F]{40})(\".*)$")
FULL_HEX_RE = re.compile(r"[0-9a-f]{40}")
ZERO_SHA = "0" * 40


def die(code, message):
    print(f"stamp_pin: {message}", file=sys.stderr)
    sys.exit(code)


def parse_args(argv):
    root = None
    sha = None
    rest = list(argv)
    while rest:
        arg = rest.pop(0)
        if arg in ("-h", "--help"):
            print(__doc__.strip())
            sys.exit(0)
        if arg == "--root":
            if not rest:
                die(2, "--root needs a directory")
            root = rest.pop(0)
        elif arg.startswith("--root="):
            root = arg.split("=", 1)[1]
        elif arg.startswith("-"):
            die(2, f"unknown option {arg}")
        elif sha is None:
            sha = arg
        else:
            die(2, f"expected one commit, got {sha!r} and {arg!r}")
    if sha is None:
        die(2, "usage: stamp_pin.py [--root DIR] <40-hex-sha>")
    return Path(root) if root else Path(__file__).resolve().parents[2], sha


def git(root, *args):
    binary = os.environ.get("STAMP_PIN_GIT", "git")
    return subprocess.run(
        [binary, "-C", str(root), *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def verify_commit(root, sha):
    if sha == ZERO_SHA:
        die(2, f"refusing the all-zero sentinel {sha!r}")
    # Existence first: a typo is an object error, not a main-branch rejection.
    exists = git(root, "cat-file", "-e", f"{sha}^{{commit}}")
    if exists.returncode != 0:
        die(
            3,
            f"refusing {sha}: no such commit object in {root} "
            f"({exists.stderr.strip() or 'git cat-file -e failed'})",
        )
    # Reachability from origin/main: a merge commit on a feature branch is not
    # enough, because the campaign must be reproducible from a fresh clone.
    on_main = git(root, "merge-base", "--is-ancestor", sha, "origin/main")
    if on_main.returncode != 0:
        detail = on_main.stderr.strip() or "not an ancestor of origin/main"
        die(3, f"refusing {sha}: not on origin/main ({detail})")


def kernels(root):
    found = sorted(root.glob(KERNEL_GLOB))
    if not found:
        die(4, f"no {KERNEL_GLOB} under {root}")
    return found


def stamped(text, sha, path):
    """Return (updated_text_or_None, current_pin_or_None).

    A legacy kernel that predates the DEFAULT_COMMIT convention (for example
    `frs_s_pretrain`, which pins through PINNED_COMMIT) is reported by the
    caller rather than rewritten: changing its variable would silently change
    how that kernel resolves its commit.
    """
    match = COMMIT_RE.search(text)
    if match is None:
        return None, None
    current = match.group(2)
    if current.lower() == sha:
        return None, current
    updated = text[:match.start(2)] + sha + text[match.end(2):]
    return updated, current


def main(argv):
    root, raw = parse_args(argv)
    sha = raw.lower()
    if not FULL_HEX_RE.fullmatch(sha):
        die(
            2,
            f"refusing {raw!r}: a short or non-hex id is ambiguous. "
            "Pass the full 40-hex commit.",
        )
    if not root.is_dir():
        die(2, f"--root {root} is not a directory")
    verify_commit(root, sha)

    changed = []
    skipped = []
    for path in kernels(root):
        text = path.read_text(encoding="utf-8")
        updated, current = stamped(text, sha, path)
        if current is None:
            skipped.append(path)
            print(
                f"stamp_pin: skipping {path.relative_to(root)}: no DEFAULT_COMMIT "
                "(legacy kernel; its pin is not DEFAULT_COMMIT)",
                file=sys.stderr,
            )
            continue
        if updated is None:
            print(f"stamp_pin: {path.relative_to(root)} already at {sha}")
            continue
        changed.append((path, text, updated, current))

    if not changed and skipped and len(skipped) == len(kernels(root)):
        die(
            5,
            "no kernel has a DEFAULT_COMMIT line; nothing to stamp "
            f"({len(skipped)} legacy kernel(s) skipped)",
        )
    if not changed:
        print(f"stamp_pin: every campaign kernel is already pinned to {sha}")
        return 0

    for path, before, after, current in changed:
        label = str(path.relative_to(root))
        sys.stdout.writelines(
            difflib.unified_diff(
                before.splitlines(keepends=True),
                after.splitlines(keepends=True),
                fromfile=f"a/{label}",
                tofile=f"b/{label}",
            )
        )
        path.write_text(after, encoding="utf-8")
        print(f"stamp_pin: {label}: {current} -> {sha}")
    print(f"stamp_pin: pinned {len(changed)} kernel(s) at {sha}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
