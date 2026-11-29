"""serve/pool_bench.py: the real benchmark and the comparison, with stand-in agents, engines and requests (no
hardware)."""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, serve
from serve import pool

TEMPLATE = Path(__file__).parent / "chat_template.jinja"


class FlagTest(unittest.TestCase):
    """While a benchmark runs: a client gets the 503 an apply gives, with the benchmark's words and code; a model
    switch and a Settings save get 409 bench_running; nothing unloads or loads the engine."""

    def setUp(self):
        self.engine = MockEngine(ByteTokenizer(), "x" * 40, delay_s=0.02)
        self.svc = Service(self.engine, ByteTokenizer(), ChatTemplate(TEMPLATE), model_name="m")
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.svc.applying = pool.BENCH_WORDS

    def post(self, path: str, body: dict) -> tuple[int, str | None, dict]:
        req = urllib.request.Request(f"http://127.0.0.1:{self.httpd.server_address[1]}{path}",
                                     data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, None, json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, e.headers.get("Retry-After"), json.loads(e.read())

    def test_a_client_gets_the_benchmarks_503(self):
        chat = {"model": "m", "max_tokens": 4, "messages": [{"role": "user", "content": "hi"}]}
        error = {"type": "server_error", "code": "pool_benchmarking", "message": pool.BENCH_WORDS}
        for path in ("/v1/chat/completions", "/v1/messages"):
            with self.subTest(path=path):
                status, after, body = self.post(path, chat)
                self.assertEqual((status, after, body["error"]), (503, "30", error))

    def test_a_switch_a_settings_save_an_unload_and_a_load_are_refused(self):
        self.svc.model_control = {"this": "m", "models": [{"id": "m"}, {"id": "n"}], "switch": ["true"]}
        self.assertEqual(self.svc.switch_model("n"), (409, {"error": {"type": "bench_running",
                                                                      "message": pool.BENCH_WORDS}}))
        with tempfile.TemporaryDirectory() as t:
            path = Path(t, "main.json")
            path.write_text('{"args": []}')
            self.svc.config_path = str(path)
            with contextlib.redirect_stdout(io.StringIO()):
                got = self.post("/config", {"set": {"reasoning_budget_tokens": 4096}})
            self.assertEqual((got[0], got[2]["error"]["type"], path.read_text()), (409, "bench_running", '{"args": []}'))
        self.engine.unload, self.engine.alive = (lambda: None), (lambda: True)
        self.assertEqual(self.svc.unload(), "busy")
        self.engine.alive = lambda: False
        with self.assertRaises(Exception) as e:
            self.svc.load()
        self.assertEqual((str(e.exception), e.exception.retry_after), (pool.BENCH_WORDS, 30))


if __name__ == "__main__":
    unittest.main()
