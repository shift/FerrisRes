#!/usr/bin/env python3
"""Tests for ollama_generator.py, against a fake HTTP endpoint.

No network, no model: a local ``http.server`` answers three shapes the real
endpoint can return, and the adapter is run as a subprocess exactly as the
scorer runs it (prompt on stdin, response on stdout).

Run with:
    python3 -m unittest discover -s evals/orchestrator -p 'test_*.py' -v
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
ADAPTER = HERE / "ollama_generator.py"

PROMPT = "<system>\nferrisres!service@ferrisres> You are FerrisRes.\n</system>\n"


class FakeEndpoint:
    """A local HTTP server whose next N answers are scripted by the test."""

    def __init__(self) -> None:
        self.requests: list[dict] = []
        self.replies: list[tuple[int, dict | str]] = []
        endpoint = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
                length = int(self.headers.get("Content-Length", "0"))
                endpoint.requests.append(
                    json.loads(self.rfile.read(length).decode("utf-8"))
                )
                status, body = endpoint.replies.pop(0) if endpoint.replies else (500, "no reply")
                encoded = (body if isinstance(body, str) else json.dumps(body)).encode(
                    "utf-8"
                )
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def log_message(self, *_args) -> None:
                return

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        host, port = self.server.server_address
        return f"http://{host}:{port}/ollama/api/chat"

    def __enter__(self) -> "FakeEndpoint":
        self.thread.start()
        return self

    def __exit__(self, *_exc) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


def run_adapter(url: str, prompt: str = PROMPT) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env.update(
        {
            "OLLAMA_URL": url,
            "OLLAMA_MODEL": "test-model",
            "OLLAMA_TIMEOUT": "10",
            "OLLAMA_RETRY_DELAY": "0",
        }
    )
    return subprocess.run(
        [sys.executable, str(ADAPTER)],
        input=prompt,
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=False,
    )


class OllamaGeneratorTests(unittest.TestCase):
    def test_content_is_printed_and_the_request_shape_is_the_one_specified(self) -> None:
        with FakeEndpoint() as endpoint:
            endpoint.replies = [
                (200, {"message": {"role": "assistant", "content": "<tool>{}</tool>"}})
            ]
            result = run_adapter(endpoint.url)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "<tool>{}</tool>")
        self.assertEqual(endpoint.requests[0]["model"], "test-model")
        self.assertEqual(endpoint.requests[0]["messages"], [{"role": "user", "content": PROMPT}])
        self.assertIs(endpoint.requests[0]["stream"], False)
        self.assertIs(endpoint.requests[0]["think"], False)
        self.assertEqual(
            endpoint.requests[0]["options"],
            {"temperature": 0, "seed": 42, "num_predict": 800},
        )

    def test_the_prompt_arrives_on_stdin_unmodified(self) -> None:
        prompt = "<user>\nada!member@ferrisres> read it\n</user>\n"
        with FakeEndpoint() as endpoint:
            endpoint.replies = [(200, {"message": {"content": "ok"}})]
            result = run_adapter(endpoint.url, prompt)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(endpoint.requests[0]["messages"][0]["content"], prompt)

    def test_reasoning_only_is_an_error_and_never_an_empty_answer(self) -> None:
        with FakeEndpoint() as endpoint:
            endpoint.replies = [
                (
                    200,
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "thinking": "The user wants a tool call, so ...",
                        },
                        "done_reason": "length",
                    },
                )
            ]
            result = run_adapter(endpoint.url)

        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertIn("reasoning_only", result.stderr)
        self.assertIn("done_reason='length'", result.stderr)

    def test_whitespace_only_content_is_also_reasoning_only(self) -> None:
        with FakeEndpoint() as endpoint:
            endpoint.replies = [(200, {"message": {"content": "  \n\t"}})]
            result = run_adapter(endpoint.url)

        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertIn("reasoning_only", result.stderr)

    def test_non_200_status_is_an_error_and_names_the_status(self) -> None:
        with FakeEndpoint() as endpoint:
            endpoint.replies = [(400, {"error": "bad request"})]
            result = run_adapter(endpoint.url)

        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertIn("http 400", result.stderr)
        self.assertIn("bad request", result.stderr)

    def test_a_429_is_retried_once_and_the_retry_is_reported(self) -> None:
        with FakeEndpoint() as endpoint:
            endpoint.replies = [
                (429, {"error": "rate limit"}),
                (200, {"message": {"content": "ok"}}),
            ]
            result = run_adapter(endpoint.url)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "ok")
        self.assertIn("retry: HTTP 429", result.stderr)
        self.assertEqual(len(endpoint.requests), 2)

    def test_missing_message_object_is_an_error(self) -> None:
        with FakeEndpoint() as endpoint:
            endpoint.replies = [(200, {"done": True})]
            result = run_adapter(endpoint.url)

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("no message object", result.stderr)


if __name__ == "__main__":
    unittest.main()
