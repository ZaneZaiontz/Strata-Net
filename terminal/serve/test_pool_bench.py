"""serve/pool_bench.py: the real benchmark and the comparison, with stand-in agents, engines and requests (no
hardware)."""
from __future__ import annotations

import contextlib
import io
import json
import re
import tempfile
import threading
import time
import types
import unittest
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from unittest import mock

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, serve
from serve import pool, pool_apply, pool_bench
from serve.test_pool_apply import HERE, S2, S3, Setup

TEMPLATE = Path(__file__).parent / "chat_template.jinja"
TIMES = {8: (2, 0, 0, 40.0, 20, 30.0), 400: (400, 100, 200, 6000.0, 30, 40.0), 500: (500, 400, 400, 6000.0, 35, 40.0),
         200: (200, 50, 100, 3000.0, 50, 500.0), 32: (10, 0, 0, 200.0, 3804, 3600.0)}
EXPECTED = {"prose_tok_s": 66.67, "code_tok_s": 83.33, "first_token_s": 0.5, "prompt_4k_s": 3.6, "prompt_30k_s": 15.0}


class Requests:
    """Stand-in Service.prepare and Service.run on `svc`: each request asked goes into `asked` as (prompt, max tokens,
    kwargs, sampling), and leaves a history row with fixed timings by its size (TIMES; the 30K prompt by its length),
    found by its id, then a newer row of another request; the request numbers in `hang` wait until cancelled, those in
    `fail` raise."""

    def __init__(self, svc):
        self.svc, self.asked, self.hang, self.fail = svc, [], set(), set()
        svc.prepare, svc.run = self.prepare, self.run

    def prepare(self, messages, tools, kwargs, max_new=None, force=None, req=None, cancel=None):
        self.asked.append([messages[0]["content"], max_new, kwargs, None])
        return [0], kwargs.get("enable_thinking", True) is not False, max_new

    def run(self, ids, thinking, tools, max_new, sampling, cancel, force=None, declared_only=False, deferred=False):
        n, rid = len(self.asked), uuid.uuid4().hex[:12]
        self.asked[-1][3] = sampling
        setattr(cancel, "_strata_request_id", rid)
        if n in self.fail:
            raise ValueError("the engine said ERR")
        if n in self.hang:
            cancel.wait(10)
        out, kept, offered, decode, read, prompt = TIMES[max_new]
        if len(self.asked[-1][0]) > 50000:
            read, prompt = 30137, 15000.0
        row = {"id": rid, "finish": "cancel" if cancel.is_set() else "stop", "gen": 1, "output_tokens": out,
               "drafts_accepted": kept, "drafts_offered": offered, "decode_ms": decode, "prompt_read": read,
               "prompt_ms": prompt, "pictures": 0}
        with self.svc.status_lock:
            self.svc.history.extend([row, {**row, "id": "other", "decode_ms": 1.0, "prompt_ms": 1.0}])
        yield "done", {"finish": row["finish"]}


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

    def test_a_request_goes_through_the_servers_own_path(self):
        """With the flag up and the engine loaded, the benchmark's own request is served and its row found by id."""
        self.svc.shared = {"repetition_penalty": 1.3, "presence_penalty": 0.5, "temperature": 0.7}
        cancel, real, got = threading.Event(), self.engine.generate, []
        self.engine.generate = lambda ids, n, sampling, *a, **kw: (got.append(sampling), real(ids, n, sampling, *a,
                                                                                               **kw))[1]
        with contextlib.redirect_stdout(io.StringIO()):
            row = pool_bench.send(self.svc, "Request 1. Reply with one word: ready.", 8, cancel)
        self.assertEqual((row["id"], row["finish"], row["output_tokens"]),
                         (cancel._strata_request_id, "length", 8))
        self.assertEqual({k: got[0][k] for k in pool_bench.SAMPLING}, pool_bench.SAMPLING)


class MeasureTest(Setup):
    """One benchmark on the serving layout: its requests, its figures, its caps."""

    def setUp(self):
        super().setUp()
        self.engine.max_context = 131072
        self.requests = Requests(self.svc)
        self.p.bench_state = {}
        self.run = types.SimpleNamespace(cancel=threading.Event(), request=None)

    def test_the_requests_in_order_with_their_settings(self):
        got = pool_bench.measure(self.p, self.run, True)
        asked = self.requests.asked
        self.assertEqual([m for _, m, _, _ in asked], [8, 400, 400, 400, 500, 500, 500, 200, 200, 200, 32, 32])
        self.assertEqual({json.dumps([k, s]) for _, _, k, s in asked},
                         {json.dumps([{"enable_thinking": False}, pool_bench.SAMPLING])})
        texts = [x[0] for x in asked]
        self.assertEqual([re.sub(r"^Request \d+\. ", "", x) for x in texts[:10]],
                         [pool_bench.WARM_UP, pool_bench.SHORT["story"], pool_bench.SHORT["explain"],
                          pool_bench.SHORT["story"], *[pool_bench.SHORT["code"]] * 3, *pool_bench.QUESTIONS])
        self.assertTrue(texts[10].startswith("Batch ") and len(texts[11]) > 5 * len(texts[10]))
        self.assertEqual(got, {"measured": EXPECTED, "requests": [12, 12], "wall_s": got["wall_s"], "result": "ok",
                               "line": None})
        first = {x.split(".")[0] for x in texts}
        self.requests.asked.clear()
        pool_bench.measure(self.p, self.run, True)
        again = {x[0].split(".")[0] for x in self.requests.asked}
        self.assertEqual((len(first), len(again), first & again), (12, 12, set()))

    def test_no_30k_prompt_off_a_lan_or_past_the_context(self):
        relayed = [{**e, "kind": "relayed"} for e in self.links]
        (self.tmp / "check.json").write_text(json.dumps({"v": 1, "pcs": self.facts, "links": relayed}))
        self.assertFalse(pool_bench.long_ok(self.p, pool_bench.links(self.p, self.p.gather(), [HERE, S2]), HERE))
        lan = [{"a": HERE, "b": S2, "kind": "lan"}]
        self.assertTrue(pool_bench.long_ok(self.p, lan, HERE))
        self.p.kinds[S2] = {"kind": "relayed"}
        self.assertFalse(pool_bench.long_ok(self.p, lan, HERE))
        self.p.kinds[S2] = {"kind": "lan"}
        self.assertTrue(pool_bench.long_ok(self.p, lan, HERE))
        self.engine.max_context = 30720
        self.assertFalse(pool_bench.long_ok(self.p, lan, HERE))
        got = pool_bench.measure(self.p, self.run, False)
        self.assertEqual((len(self.requests.asked), got["measured"], got["requests"]),
                         (11, {**EXPECTED, "prompt_30k_s": None}, [11, 11]))

    def test_a_request_that_fails_or_hits_a_cap_stops_it(self):
        self.requests.fail = {3}
        got = pool_bench.measure(self.p, self.run, True)
        self.assertEqual((got["result"], got["line"], got["requests"]),
                         ("failed", "Request 3 of 12 failed: the server's log says why.", [2, 3]))
        self.requests.fail, self.requests.hang = set(), {5}
        self.requests.asked.clear()
        with mock.patch.object(pool_bench, "REQUEST_S", 0.2):
            got = pool_bench.measure(self.p, self.run, True)
        self.assertEqual((got["result"], got["line"], got["requests"]),
                         ("capped", "Request 5 of 12 took longer than 0.2 s, so the benchmark stopped there.", [4, 5]))
        self.assertEqual(got["measured"]["prose_tok_s"], 66.67)
        self.requests.asked.clear()
        with mock.patch.object(pool_bench, "RUN_S", 0.3):
            got = pool_bench.measure(self.p, self.run, True)
        self.assertEqual((got["result"], got["line"]),
                         ("capped", "The benchmark took longer than 0.3 s, so it stopped at request 5 of 12."))

    def test_the_difference(self):
        est = {"prose_tok_s": [60.0, 70.0], "code_tok_s": [90.0, 100.0], "first_token_s": [0.4, 0.45],
               "prompt_4k_s": None, "prompt_30k_s": [15.0, 15.0]}
        self.assertEqual(pool_bench.difference(est, EXPECTED), {"prose_tok_s": 0.0, "code_tok_s": -7.4,
                                                                 "first_token_s": 11.1, "prompt_4k_s": None,
                                                                 "prompt_30k_s": 0.0})
        self.assertEqual(pool_bench.difference(None, EXPECTED), dict.fromkeys(pool_bench.FIGURES))

    def test_a_row_of_three_pcs_says_no_estimate_rests_on_it(self):
        layout, est = {"pcs": [HERE, S2, S3], "cuts": [20, 34]}, {"prose_tok_s": [60.0, 70.0]}
        g = self.p.gather()
        row = pool_bench.made(self.p, g, "Three", layout, est, False, 5, {"measured": EXPECTED, "result": "ok"},
                              pool_bench.links(self.p, g, layout["pcs"]))
        self.assertEqual((row["diff"], row["line"], row["measured"], row["layout"]),
                         (dict.fromkeys(pool_bench.FIGURES), pool_bench.THREE, EXPECTED, layout))
        self.assertEqual([(x["a"], x["b"], x["kind"]) for x in row["links"]], [(HERE, S2, "lan"), (S2, S3, None)])


EST = {"ok": True, "why": None, "prose_tok_s": [60.0, 70.0], "code_tok_s": [70.0, 80.0], "first_token_s": [0.5, 0.5],
       "prompt_4k_s": [3.0, 3.2], "prompt_30k_s": [15.0, 16.0], "band": "lan", "working": [], "untested": []}


class Route(Setup):
    """The routes on a served pool, with stand-in requests, estimates and gathering."""

    def setUp(self):
        super().setUp()
        self.engine.max_context = 131072
        self.requests = Requests(self.svc)
        self.collects = []
        for patch in (mock.patch.object(pool.Pool, "what_if_rows", lambda p, g, made, typed, layouts:
                                        (200, {"v": 1, "estimates": [dict(EST) for _ in layouts]})),
                      mock.patch.object(pool.Pool, "collect",
                                        lambda p, g: self.collects.append(g["serving"]["cuts"]))):
            patch.__enter__()
            self.addCleanup(patch.__exit__, None, None, None)
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def call(self, path: str, body=None) -> tuple[int, dict]:
        url = f"http://127.0.0.1:{self.httpd.server_address[1]}{path}"
        req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def wait(self, test=None) -> dict:
        """GET /pool's "bench" once `test` holds for it (by default: the run ended)."""
        for _ in range(1000):
            got = self.call("/pool")[1]["bench"]
            if (test or (lambda b: not b["running"]))(got):
                return got
            time.sleep(0.02)
        raise AssertionError(got)

    def rows(self) -> list[dict]:
        return [json.loads(x) for x in (self.tmp / pool_bench.ROWS_FILE).read_text().splitlines()]


class BenchTest(Route):
    """POST /pool/bench {} on the layout that serves, and its refusals."""

    def test_a_benchmark_of_the_serving_layout(self):
        self.assertEqual(self.call("/pool/bench", {}), (202, {"ok": True}))
        got = self.wait()
        self.assertEqual({k: got[k] for k in ("running", "kind", "pool", "result", "line", "seconds")},
                         {"running": False, "kind": "one", "pool": "Pool A", "result": "ok",
                          "line": "The benchmark of Pool A ran.", "seconds": None})
        (row,) = self.rows()
        self.assertEqual({k: row[k] for k in ("v", "pool", "layout", "estimate", "own_lines", "measured", "requests",
                                              "result", "line")},
                         {"v": 1, "pool": "Pool A", "layout": {"pcs": [HERE, S2], "cuts": [30]}, "estimate": EST,
                          "own_lines": False, "measured": EXPECTED, "requests": [12, 12], "result": "ok",
                          "line": None})
        self.assertEqual(row["diff"], {"prose_tok_s": 0.0, "code_tok_s": 4.2, "first_token_s": 0.0,
                                       "prompt_4k_s": 12.5, "prompt_30k_s": 0.0})
        self.assertLessEqual(row["run"], row["at"])
        self.assertEqual((row["model"]["name"], row["links"], row["settings"]),
                         ("m", [{"a": HERE, "b": S2, "kind": "lan", "ping_ms": 0.4, "mbit": [940.0, 940.0]}],
                          self.p.key(HERE, "main")["engine"]))
        self.assertEqual(sorted(row), sorted(["v", "at", "run", "pool", "model", "engine", "settings", "layout", "links",
                                              "estimate", "own_lines", "measured", "diff", "requests", "wall_s",
                                              "result", "line"]))
        text = json.dumps(row)
        for private in ("Server 2", "example", "192.0.2", "Request ", "lighthouse", str(self.tmp)):
            self.assertNotIn(private, text)
        self.assertEqual((self.collects, self.svc.applying, self.p.doing), ([[30], [30]], None, None))

    def test_every_refusal_sends_nothing_and_writes_nothing(self):
        def status(key, value):
            return lambda: self.svc.status.__setitem__(key, value)

        def held(lock):
            lock.acquire()
            self.addCleanup(lock.release)

        def alone():
            self.cfg["pool_members"] = []
            self.p.config = self.cfg

        rows = [
            ([], 400, {"error": {"message": pool_bench.BAD_BENCH}}, None),
            ({"layout": 1}, 400, {"error": {"message": pool_bench.BAD_BENCH}}, None),
            ({}, 409, {"error": {"type": "check_running", "message": pool.RUNNING}},
             lambda: setattr(self.p, "doing", {"what": "check"})),
            ({}, 409, {"error": {"type": "bench_running", "message": pool.BENCH_RUNNING}},
             lambda: setattr(self.p, "doing", {"what": "bench"})),
            ({}, 409, {"error": {"type": "apply_running", "message": pool.APPLY_RUNNING}},
             lambda: setattr(self.p, "doing", {"what": "apply"})),
            ({}, 409, {"error": {"type": "members_running", "message": pool.MEMBERS_RUNNING}},
             lambda: setattr(self.p, "doing", {"what": "members"})),
            ({}, 409, {"error": {"type": "request_running", "message": pool.SERVING}}, status("busy", True)),
            ({}, 409, {"error": {"type": "request_running", "message": pool.SERVING}}, status("queued", 1)),
            ({}, 409, {"error": {"type": "request_running", "message": pool.SERVING}},
             lambda: setattr(self.svc, "admission_reserved", 1)),
            ({}, 409, {"error": {"type": "switching", "message": pool_bench.SWITCHING}},
             lambda: setattr(self.svc, "switching", {"to": "n", "at": 0, "pid": None})),
            ({}, 409, {"error": {"type": "settings_saving", "message": pool_apply.SAVING}},
             lambda: held(self.svc.config_lock)),
            ({}, 409, {"error": {"type": "bench_refused", "message": pool_apply.DRAINING}},
             lambda: setattr(self.svc, "draining", True)),
            ({}, 409, {"error": {"type": "bench_refused", "message": pool_bench.NOT_LOADED}},
             lambda: setattr(self.engine, "up", False)),
            ({}, 409, {"error": {"type": "bench_refused", "message": pool_bench.ONE_PC}}, alone),
        ]
        self.svc.pool = None
        self.assertEqual(self.call("/pool/bench", {}), (404, {"error": {"message": "no pool data"}}))
        for body, code, answer, change in rows:
            with self.subTest(answer=answer, body=body):
                self.setUp()
                if change:
                    change()
                doing, before = self.p.doing, self.files()
                self.assertEqual(pool_bench.start(self.p, body), (code, answer))
                self.assertEqual((self.requests.asked, self.files(), self.svc.applying, self.p.doing),
                                 ([], before, None, doing))
                self.doCleanups()

    def test_a_client_meanwhile_and_a_cancel_in_a_request(self):
        self.requests.hang = {3}
        self.assertEqual(self.call("/pool/bench", {}), (202, {"ok": True}))
        self.wait(lambda b: b["request"] == 3)
        chat = self.call("/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(chat, (503, {"error": {"type": "server_error", "code": "pool_benchmarking",
                                                "message": pool.BENCH_WORDS}}))
        self.assertEqual(self.call("/pool/check", {})[1]["error"]["type"], "bench_running")
        self.assertEqual(self.call("/pool/bench/cancel", {}), (200, {"ok": True}))
        got = self.wait()
        self.assertEqual((got["result"], got["line"]), ("cancelled", "The benchmark was cancelled at request 3 of 12."))
        (row,) = self.rows()
        self.assertEqual((row["result"], row["requests"], row["measured"]["prose_tok_s"]), ("cancelled", [2, 3], 66.67))
        self.assertEqual((self.svc.applying, self.p.doing), (None, None))
        self.assertEqual(self.call("/pool/bench/cancel", {}), (409, {"error": {"type": "bench_idle",
                                                                               "message": pool_bench.IDLE}}))


if __name__ == "__main__":
    unittest.main()
