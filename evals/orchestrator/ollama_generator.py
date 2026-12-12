#!/usr/bin/env python3
"""Generate one response from a remote Ollama chat endpoint.

The scorer writes the rendered prompt to this process's stdin and reads the
model's answer from stdout.  This adapter exists so the gate can be measured
against a competent model before the 111M checkpoint exists; it makes no
decision about the response, so a score it produces is a score of the gate, not
of a template this file chose.

Contract:

* stdin  -- the exact rendered prompt, no ``{prompt}`` substitution.
* stdout -- ``message.content``, verbatim, with nothing added.
* exit 0 -- a non-empty answer.

A model that spends its whole token budget in ``message.thinking`` returns an
empty ``message.content``.  That is not an answer: printing "" would let the
scorer record "no tool block" for a turn the model never finished.  This adapter
exits non-zero with ``reasoning_only`` on stderr instead, so the case is counted
as a generation error and stays visible in ``report.json``.

One retry is allowed, and only for a fast refusal from the endpoint (HTTP 429 or
5xx).  A timeout is never retried: the caller's per-case timeout must still hold.
Retries are written to stderr as ``retry: ...`` lines so rate-limit pressure is
measurable rather than hidden.

Overrides, for tests only: ``OLLAMA_URL``, ``OLLAMA_MODEL``, ``OLLAMA_TIMEOUT``,
``OLLAMA_RETRY_DELAY``.
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request

DEFAULT_URL = "https://ai.cbrp3.c-base.org/ollama/api/chat"
DEFAULT_MODEL = "Gemma-4-E4B-it-MTP-GGUF"
DEFAULT_TIMEOUT = 180.0

# Fixed so a run is reproducible; the gate measures the gate, not a sampler.
OPTIONS = {"temperature": 0, "seed": 42, "num_predict": 800}

EXIT_REASONING_ONLY = 3
EXIT_HTTP = 4
EXIT_BAD_RESPONSE = 5

RETRY_STATUSES = {429, 500, 502, 503, 504}
RETRY_DELAY_SECONDS = 5.0


def build_payload(model: str, prompt: str) -> dict:
    return {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "think": False,
        "options": dict(OPTIONS),
    }


def post(url: str, payload: dict, timeout: float) -> tuple[int, str]:
    """Return (status, body text).  Raises only for transport failures."""
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode("utf-8", "replace")


def main() -> int:
    prompt = sys.stdin.read()
    url = os.environ.get("OLLAMA_URL", DEFAULT_URL)
    model = os.environ.get("OLLAMA_MODEL", DEFAULT_MODEL)
    timeout = float(os.environ.get("OLLAMA_TIMEOUT", DEFAULT_TIMEOUT))
    retry_delay = float(os.environ.get("OLLAMA_RETRY_DELAY", RETRY_DELAY_SECONDS))
    payload = build_payload(model, prompt)

    status, text = -1, ""
    for attempt in (1, 2):
        try:
            status, text = post(url, payload, timeout)
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            # A transport failure may already have consumed the whole timeout;
            # retrying would break the caller's per-case budget.
            sys.stderr.write(f"transport error: {type(error).__name__}: {error}\n")
            return EXIT_HTTP
        if status == 200:
            break
        if status in RETRY_STATUSES and attempt == 1:
            sys.stderr.write(f"retry: HTTP {status}\n")
            time.sleep(retry_delay)
            continue
        tail = " ".join(text.strip().splitlines())[:300]
        sys.stderr.write(f"http {status}: {tail}\n")
        return EXIT_HTTP

    try:
        document = json.loads(text)
    except json.JSONDecodeError as error:
        sys.stderr.write(f"response is not JSON: {error.msg}\n")
        return EXIT_BAD_RESPONSE

    message = document.get("message") if isinstance(document, dict) else None
    if not isinstance(message, dict):
        sys.stderr.write("response has no message object\n")
        return EXIT_BAD_RESPONSE

    content = message.get("content")
    if not isinstance(content, str):
        sys.stderr.write("response message.content is not a string\n")
        return EXIT_BAD_RESPONSE

    if not content.strip():
        thinking = message.get("thinking") or ""
        sys.stderr.write(
            "reasoning_only: message.content is empty "
            f"(thinking {len(thinking)} chars, done_reason={document.get('done_reason')!r})\n"
        )
        return EXIT_REASONING_ONLY

    sys.stdout.write(content)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
