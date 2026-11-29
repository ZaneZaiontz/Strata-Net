"""serve/pool_apply.py: applying a saved pool, with stand-in agents and a stand-in engine (no hardware)."""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, serve
from serve import pool_apply

TEMPLATE = Path(__file__).parent / "chat_template.jinja"


class FlagTest(unittest.TestCase):
    """While the pool changes: a request that came before is answered, a new one gets 503 with the apply's words."""

    def setUp(self):
        self.engine = MockEngine(ByteTokenizer(), "x" * 40, delay_s=0.02)
        self.svc = Service(self.engine, ByteTokenizer(), ChatTemplate(TEMPLATE), model_name="m")
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def ask(self, out: list) -> None:
        """One chat request; its status, its Retry-After and its answer's message or text appended to `out`."""
        body = json.dumps({"model": "m", "max_tokens": 40, "messages": [{"role": "user", "content": "hi"}]})
        req = urllib.request.Request(f"http://127.0.0.1:{self.httpd.server_address[1]}/v1/chat/completions",
                                     data=body.encode(), headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                out.append((r.status, None, json.loads(r.read())["usage"]["completion_tokens"]))
        except urllib.error.HTTPError as e:
            with e:
                out.append((e.code, e.headers.get("Retry-After"), json.loads(e.read())["error"]["message"]))

    def started(self, out: list) -> threading.Thread:
        t = threading.Thread(target=self.ask, args=(out,))
        t.start()
        return t

    def wait_for(self, test) -> None:
        t0 = time.time()
        while not test() and time.time() - t0 < 10:
            time.sleep(0.01)

    def test_a_request_before_the_flag_is_answered_and_one_after_gets_503(self):
        before, after = [], []
        with contextlib.redirect_stdout(io.StringIO()):
            first = self.started(before)
            self.wait_for(lambda: self.svc.status.get("busy"))
            second = self.started(before)
            self.wait_for(lambda: self.svc.status.get("queued"))
            self.svc.applying = pool_apply.WORDS
            self.ask(after)
            got = pool_apply.drain(self.svc, 30)
            first.join(), second.join()
        self.assertTrue(got)
        self.assertEqual(sorted(before), [(200, None, 40)] * 2)
        self.assertEqual(after, [(503, "30", pool_apply.WORDS)])
        self.svc.fifo.release()

    def test_a_parallel_request_after_the_flag_gets_503(self):
        self.engine.batch = 2
        before, after = [], []
        with contextlib.redirect_stdout(io.StringIO()):
            first = self.started(before)
            self.wait_for(lambda: self.svc.status.get("busy"))
            self.svc.applying = pool_apply.WORDS
            self.ask(after)
            self.assertTrue(pool_apply.drain(self.svc, 30))
            first.join()
        self.svc.fifo.release()
        self.assertEqual((before, after), ([(200, None, 40)], [(503, "30", pool_apply.WORDS)]))

    def test_a_drain_that_times_out_changes_nothing(self):
        self.svc.applying = pool_apply.WORDS
        with self.svc.status_lock:
            self.svc.status["busy"] = True
        t0 = time.time()
        self.assertFalse(pool_apply.drain(self.svc, 0.3))
        self.assertLess(time.time() - t0, 2)
        self.assertTrue(self.svc.fifo.acquire(blocking=False))
        self.svc.fifo.release()

    def test_nothing_running_returns_at_once(self):
        t0 = time.time()
        self.assertTrue(pool_apply.drain(self.svc, 30))
        self.assertLess(time.time() - t0, 0.5)
        self.svc.fifo.release()

    def test_a_settings_save_answers_409(self):
        with tempfile.TemporaryDirectory() as t:
            path = Path(t, "main.json")
            path.write_text('{"args": []}')
            self.svc.config_path, self.svc.applying = str(path), pool_apply.WORDS
            req = urllib.request.Request(f"http://127.0.0.1:{self.httpd.server_address[1]}/config",
                                         data=b'{"set": {"reasoning_budget_tokens": 4096}}',
                                         headers={"Content-Type": "application/json"})
            with self.assertRaises(urllib.error.HTTPError) as e:
                urllib.request.urlopen(req, timeout=10)
            with e.exception:
                self.assertEqual((e.exception.code, json.loads(e.exception.read())["error"]["type"]),
                                 (409, "apply_running"))
            self.assertEqual(path.read_text(), '{"args": []}')

    def test_load_and_unload_wait_for_the_apply(self):
        self.svc.applying = pool_apply.WORDS
        self.engine.unload, self.engine.alive = (lambda: None), (lambda: True)
        self.assertEqual(self.svc.unload(), "busy")
        self.engine.alive = lambda: False
        with self.assertRaises(Exception) as e:
            self.svc.load()
        self.assertEqual((str(e.exception), e.exception.retry_after), (pool_apply.WORDS, 30))


if __name__ == "__main__":
    unittest.main()
