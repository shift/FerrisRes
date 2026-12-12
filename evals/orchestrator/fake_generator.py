#!/usr/bin/env python3
"""A deterministic stand-in for ``ferrisres infer`` in scorer tests.

The scorer puts the rendered prompt on stdin.  ``FAKE_RESPONSES`` is a JSON
object whose keys are marker substrings and whose values are the response to
return when a marker appears in the prompt.  ``__default__`` is the fallback.

No model, no tokenizer and no GPU are needed.
"""

from __future__ import annotations

import json
import os
import sys


def main() -> int:
    prompt = sys.stdin.read()
    raw = os.environ.get("FAKE_RESPONSES", "{}")
    responses = json.loads(raw)
    for marker, response in responses.items():
        if marker == "__default__":
            continue
        if marker in prompt:
            sys.stdout.write(response)
            return 0
    sys.stdout.write(responses.get("__default__", ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
