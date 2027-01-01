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
        """The second run gets new request numbers.  It runs on a later clock because two quick runs on Windows
        can read the same time."""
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
        self.assertEqual(got, {"measured": EXPECTED, "skipped": [], "requests": [12, 12], "wall_s": got["wall_s"],
                               "result": "ok", "line": None})
        first = {x.split(".")[0] for x in texts}
        self.requests.asked.clear()
        with mock.patch.object(time, "time_ns", return_value=time.time_ns() + 1000):
            pool_bench.measure(self.p, self.run, True)
        again = {x[0].split(".")[0] for x in self.requests.asked}
        self.assertEqual((len(first), len(again), first & again), (12, 12, set()))

    def test_code_requests_without_drafts_count_as_prose_unless_a_window_has_one_row(self):
        """Flash Next with drafting off has no code figure; the benchmark's own marks are for a model that never drafts."""
        times = {**TIMES, 400: (300, 0, 0, 6000.0, 30, 40.0), 500: (500, 0, 0, 12500.0, 35, 40.0),
                 200: (10, 0, 0, 200.0, 50, 500.0)}
        with mock.patch.dict(TIMES, times):
            got = pool_bench.measure(self.p, self.run, False)["measured"]
            self.assertEqual((got["prose_tok_s"], got["code_tok_s"], self.p.code_ids), (43.24, None, set()))
            self.p.facts = {**self.p.facts, "window_rows": 1}
            got = pool_bench.measure(self.p, self.run, False)["measured"]
        self.assertEqual((got["prose_tok_s"], got["code_tok_s"]), (50.0, 40.0))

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
        self.assertEqual((len(self.requests.asked), got["measured"], got["skipped"], got["requests"]),
                         (11, {**EXPECTED, "prompt_30k_s": None}, ["prompt_30k_s"], [11, 11]))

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

    def test_a_weakened_engines_figures_are_not_kept(self):
        """An engine started weaker than its own arguments (StrataEngine.cautious): a row with figures is not saved and
        the log says so once; a layout that did not start keeps its row, and figures count again after an apply."""
        ran, not_ran = {"measured": EXPECTED, "result": "ok"}, {"result": "did not start", "line": "no"}
        path, kept = self.tmp / pool_bench.ROWS_FILE, []
        self.engine.cautious = (self.engine.spawn, self.engine.spawn)
        with contextlib.redirect_stdout(io.StringIO()) as log:
            for part in (ran, ran, not_ran, None, ran):
                if part is None:
                    self.engine.spawn = (*self.engine.spawn[:1], list(self.engine.spawn[1]), *self.engine.spawn[2:])
                    continue
                pool_bench.save(self.p, pool_bench.made(self.p, self.p.gather(), "A", {"pcs": [HERE, S2], "cuts": [30]},
                                                        None, False, 5, part, []))
                kept.append(len(path.read_text().splitlines()) if path.exists() else 0)
        self.assertEqual(kept, [0, 0, 1, 2])
        self.assertEqual(log.getvalue().count("its benchmark is not kept"), 1)

    def test_a_row_against_a_same_gpu_estimate_has_no_difference(self):
        layout, g = {"pcs": [HERE, S2], "cuts": [30]}, self.p.gather()
        row = pool_bench.made(self.p, g, "Pool A", layout, {**EST, "assumed": [pool.SAME_GPU]}, False, 5,
                              {"measured": EXPECTED, "result": "ok"}, [])
        self.assertEqual(row["diff"], dict.fromkeys(pool_bench.FIGURES))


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
                      mock.patch.object(pool.Pool, "collect", lambda p, g: self.collects.append(
                          (g["serving"]["pcs"][-1], g["serving"]["cuts"][0])))):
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
        self.p.config = {**self.p.config, "gpu": 1}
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
        self.assertEqual(sorted(row), sorted(["v", "at", "run", "pool", "model", "engine", "settings", "main_gpus",
                                              "layout", "links", "estimate", "own_lines", "measured", "skipped",
                                              "diff", "requests", "wall_s", "result", "line", "cards"]))
        self.assertEqual((row["main_gpus"], row["cards"]), ([1], {HERE: [], S2: []}))
        text = json.dumps(row)
        for private in ("Server 2", "example", "192.0.2", "Request ", "lighthouse", str(self.tmp)):
            self.assertNotIn(private, text)
        self.assertEqual((self.collects, self.svc.applying, self.p.doing), ([(S2, 30)] * 2, None, None))

    def test_rows_on_other_row_formats_differ_in_settings_and_the_key_stays(self):
        """The key the estimate looks lines up under is the same on fp32 and bf16 rows, so lines from either still
        match; the benchmark rows' settings differ."""
        key = self.p.key(HERE, "main")["engine"]
        for env in ({}, {"STRATA_REMOTE_ROWS": "bf16"}):
            self.engine.spawn = (*self.engine.spawn[:4], {**self.engine.spawn[4], **env}, *self.engine.spawn[5:])
            self.assertEqual(self.p.key(HERE, "main")["engine"], key)
            self.assertEqual(self.call("/pool/bench", {}), (202, {"ok": True}))
            self.wait()
        fp32, bf16 = self.rows()
        self.assertEqual(fp32["settings"], key)
        self.assertNotEqual(bf16["settings"], key)

    def test_no_main_gpus_when_every_card_is_off(self):
        """With every card Off the server hides them all from the engine, even when a "gpu" was typed by hand."""
        self.p.config = {**self.p.config, "gpu_roles": {"0": "off", "1": "off"}, "gpu_none": True, "gpu": 1}
        self.assertEqual(self.call("/pool/bench", {}), (202, {"ok": True}))
        self.wait()
        self.assertEqual(self.rows()[0]["main_gpus"], [])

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

    def test_the_line_keeps_the_names_and_the_row_the_ids(self):
        """A PC named like a word of a line: GET /pool's line reads as said, the kept row holds the PC's id only where
        the name stands alone, and the history gives the names back."""
        cluster = json.loads((self.tmp / "cluster.json").read_text())
        cluster["nodes"][0]["name"] = "Request"
        (self.tmp / "cluster.json").write_text(json.dumps(cluster))
        self.requests.fail = {3}
        self.assertEqual(self.call("/pool/bench", {}), (202, {"ok": True}))
        line = "Request 3 of 12 failed: the server's log says why."
        self.assertEqual(self.wait()["line"], line)
        self.assertEqual(self.rows()[0]["line"], line.replace("Request", S2))
        g = self.p.gather()
        g["pcs"][1] = (S2, "run", *g["pcs"][1][2:])
        said = "Wide could not start: run's worker did not start. A worker still runs on run."
        kept = pool_bench.unnamed(g, said)
        self.assertEqual(kept, f"Wide could not start: {S2}'s worker did not start. A worker still runs on {S2}.")
        self.assertEqual(pool_bench.named(g, kept), said)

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


WIDE = {"name": "Wide", "pcs": [HERE, S2], "cuts": [34]}
OTHER = {"name": "Other", "pcs": [HERE, S3], "cuts": [30]}
SERVING = {"name": "Pool A", "pcs": [HERE, S2], "cuts": [30]}


class CompareTest(Route):
    """POST /pool/bench {"layouts": [...]}: the layouts applied in turn, the serving one last, and how it ends."""

    def compared(self, layouts: list[dict]) -> dict:
        """The comparison of `layouts` run to its end: GET /pool's "bench" then."""
        self.assertEqual(self.call("/pool/bench", {"layouts": layouts}), (202, {"ok": True}))
        return self.wait()

    def applies(self) -> list[tuple[str, str]]:
        """Each start of the main engine as (its worker's address, its split)."""
        return [(pool.flags(c[2][0])["--remote-stage"], pool.flags(c[2][0])["--layer-split"]) for c in self.calls
                if c[1] == "restart"]

    def ends(self) -> list[tuple[str, str, str | None]]:
        return [(r["pool"], r["result"], r["line"]) for r in self.rows()]

    def test_the_layouts_in_turn_with_the_serving_one_last(self):
        seen = []
        real = pool_bench.measure
        with mock.patch.object(pool_bench, "measure", lambda p, run, long: (
                seen.append((self.p.bench_state["pool"], (self.tmp / "bench.json").exists(), self.svc.applying)),
                real(p, run, long))[1]):
            got = self.compared([WIDE, OTHER])
        self.assertEqual((got["kind"], got["result"], got["line"], got["layouts"]),
                         ("compare", "ok", "The comparison ran: Pool A serves again.", 3))
        self.assertEqual(self.applies(), [("192.0.2.12:7841", "34"), ("192.0.2.13:7841", "30"),
                                          ("192.0.2.12:7841", "30")])
        self.assertEqual(seen, [(x, True, pool.BENCH_WORDS) for x in ("Wide", "Other", "Pool A")])
        self.assertEqual(self.ends(), [("Wide", "ok", None), ("Other", "ok", None), ("Pool A", "ok", None)])
        self.assertEqual(len({r["run"] for r in self.rows()}), 1)
        self.assertEqual(self.collects, [(S2, 30), (S2, 34), (S3, 30), (S2, 30)])
        self.assertEqual((self.p.gather()["serving"]["cuts"], json.loads((self.tmp / "pools.json").read_text())["pools"],
                          (self.tmp / "bench.json").exists(), self.svc.applying, self.p.doing),
                         ([30], self.pools, False, None, None))

    def test_a_pending_default_is_held_to_the_card_that_ran(self):
        """The main PC runs its RTX 3080 and its default, both cards, is not applied yet: every layout of the comparison
        loads it on the RTX 3080, and it ends there."""
        cards = [{"name": "RTX 3070", "vram_mib": 8192, "sms": 46, "max_clock_mhz": 2100, "cuda": 1},
                 {"name": "RTX 3080", "vram_mib": 10240, "sms": 68, "max_clock_mhz": 2100, "cuda": 0}]
        self.p.live[HERE] = {"ram_mib": 65536, "gpus": cards}
        args = pool_apply.without(self.engine.spawn[1], ("--conversation-cache-mib",))
        self.engine.spawn = (self.engine.spawn[0], args, *self.engine.spawn[2:])
        self.p.written = self.p.config = {**self.p.config, "args": args}
        (self.tmp / "main.json").write_text(json.dumps(self.p.written, indent=1))
        with mock.patch.object(pool_apply.stage_node, "gpu_info", return_value=cards):
            self.assertEqual(pool_bench.held(self.p.gather()), {HERE: [1]})
            self.assertEqual(self.compared([WIDE, OTHER])["result"], "ok")
        self.assertEqual({c[2][1].get("CUDA_VISIBLE_DEVICES") for c in self.calls if c[1] == "restart"}, {"1"})

    def test_the_serving_layout_named_in_the_request_goes_last(self):
        got = self.compared([{**SERVING, "name": "Now"}, WIDE])
        self.assertEqual((got["result"], self.ends()), ("ok", [("Wide", "ok", None), ("Now", "ok", None)]))

    def test_only_the_other_layout_gets_the_serving_one_added(self):
        got = self.compared([WIDE])
        self.assertEqual((got["result"], self.ends()), ("ok", [("Wide", "ok", None), ("Pool A", "ok", None)]))

    def test_a_layout_refused_or_back_at_its_turn_gets_a_row_and_it_goes_on(self):
        """The serving layout then still serves at its turn ("already serving"), so it is benchmarked without an
        apply."""
        real = pool_apply.checked_again
        fetching = "Server 2 is downloading a model: try again when it ends."
        self.agents.say[("PC 3", "/start")] = {"ok": False, "error": "no model"}
        with mock.patch.object(pool_apply, "checked_again", lambda p, plan: (fetching, None)
                               if plan["pool"]["name"] == "Wide" else real(p, plan)):
            got = self.compared([WIDE, OTHER])
        back = "Other could not start: PC 3's worker did not start. The old layout serves again."
        self.assertEqual(self.ends(), [("Wide", "refused", fetching.replace("Server 2", S2)),
                                       ("Other", "did not start", back.replace("PC 3", S3)), ("Pool A", "ok", None)])
        self.assertEqual((got["result"], self.applies()), ("ok", [("192.0.2.12:7841", "30")]))
        kept = (self.tmp / pool_bench.ROWS_FILE).read_text()
        self.assertEqual([x for x in ("Server 2", "PC 3", pool.pool_check.MAIN) if x in kept], [])
        rows = self.call("/pool/history")[1]["rows"]
        self.assertEqual({r["pool"]: r["line"] for r in rows if r["type"] == "bench"},
                         {"Wide": fetching, "Other": back, "Pool A": None})

    def test_down_stops_at_once(self):
        self.agents.say[("PC 3", "/start")] = {"ok": False, "error": "no model"}
        self.agents.say[("Server 2", "/start")] = {"ok": False, "error": "no model"}
        got = self.compared([OTHER, WIDE])
        self.assertEqual((got["result"], self.ends()[0][:2], len(self.rows())), ("down", ("Other", "did not start"), 1))
        self.assertTrue(got["line"].startswith("Other could not start, and the old layout did not come back either"))
        self.assertEqual((self.applies(), self.svc.applying, self.p.doing, (self.tmp / "bench.json").exists()),
                         ([], None, None, False))

    def test_a_restore_that_does_not_end_applied_says_what_serves(self):
        for how in ("back", "unchanged", "down"):
            with self.subTest(how=how):
                self.setUp()
                real, after = pool_apply.checked_again, {}
                if how == "back":
                    after[("Server 2", "/start")] = {"ok": False, "error": "no model"}
                if how == "down":
                    after.update({("Server 2", "/start"): {"ok": False, "error": "no model"},
                                  ("PC 3", "/start"): {"ok": False, "error": "no model"}})
                refuse = how == "unchanged"
                with mock.patch.object(pool_bench, "collected", lambda p: self.agents.say.update(after)), \
                        mock.patch.object(pool_apply, "checked_again", lambda p, plan: (pool_apply.HOOKS, None)
                                          if refuse and plan["pool"]["name"] == "Pool A" else real(p, plan)):
                    got = self.compared([OTHER, SERVING])
                line = {"back": "Pool A could not start: Server 2's worker did not start.",
                        "unchanged": pool_apply.HOOKS}.get(how)
                if how == "down":
                    self.assertEqual(got["result"], "down")
                    self.assertTrue(got["line"].startswith("Pool A could not start, and the old layout did not"))
                else:
                    self.assertEqual((got["result"], got["line"]), ("not restored", f"Pool A could not be put back "
                                                                                    f"after the comparison: {line} "
                                                                                    "Other serves now."))
                self.assertEqual(self.ends()[0][:2], ("Other", "ok"))
                self.assertEqual(self.ends()[1][:2], ("Pool A", "refused" if refuse else "did not start"))
                if how == "back":
                    self.assertEqual(self.ends()[1][2], f"Pool A could not start: {S2}'s worker did not start. The old "
                                                        "layout serves again.")
                self.assertEqual((self.svc.applying, self.p.doing, (self.tmp / "bench.json").exists()),
                                 (None, None, True))
                self.doCleanups()

    def test_a_cancel_in_a_request_and_in_an_apply_then_the_restore(self):
        self.requests.hang = {2}
        self.assertEqual(self.call("/pool/bench", {"layouts": [WIDE, OTHER]}), (202, {"ok": True}))
        self.wait(lambda b: b["pool"] == "Wide" and b["request"] == 2)
        self.assertEqual(self.call("/pool/bench/cancel", {}), (200, {"ok": True}))
        got = self.wait()
        self.assertEqual((got["result"], got["line"]), ("cancelled", "The comparison was cancelled: Pool A serves "
                                                                      "again."))
        self.assertEqual((self.ends(), self.applies()), ([("Wide", "cancelled", "The benchmark was cancelled at "
                                                                                "request 2 of 12.")],
                                                         [("192.0.2.12:7841", "34"), ("192.0.2.12:7841", "30")]))
        self.setUp()
        gate, real = threading.Event(), pool_apply.drain
        with mock.patch.object(pool_apply, "drain", lambda svc, w: (gate.wait(10), real(svc, w))[1]):
            self.assertEqual(self.call("/pool/bench", {"layouts": [WIDE, OTHER]}), (202, {"ok": True}))
            self.wait(lambda b: b["step"] == "apply")
            self.assertEqual(self.call("/pool/bench/cancel", {}), (200, {"ok": True}))
            gate.set()
            got = self.wait()
        self.assertEqual((got["result"], self.applies()), ("cancelled", [("192.0.2.12:7841", "34"),
                                                                         ("192.0.2.12:7841", "30")]))
        self.assertEqual((self.ends(), self.requests.asked), ([("Wide", "cancelled", "The benchmark was cancelled at "
                                                                                     "request 1 of 12.")], []))

    def test_an_error_after_a_layout_applied_puts_the_serving_one_back(self):
        """The end says what serves, and bench.json stays when the serving layout could not be put back."""
        for refuse in (False, True):
            with self.subTest(refuse=refuse):
                self.setUp()
                real = pool_apply.checked_again
                with mock.patch.object(pool_bench, "collected", side_effect=RuntimeError("an error")), \
                        mock.patch.object(pool_apply, "checked_again", lambda p, plan: (pool_apply.HOOKS, None)
                                          if refuse and plan["pool"]["name"] == "Pool A" else real(p, plan)):
                    got = self.compared([OTHER, SERVING])
                line = f"Pool A could not be put back after the comparison: {pool_apply.HOOKS} Other serves now." \
                    if refuse else "The comparison stopped on an error: the server's log says why. Pool A serves again."
                self.assertEqual((got["result"], got["line"], (self.tmp / "bench.json").exists()),
                                 ("not restored" if refuse else "failed", line, refuse))
                self.assertEqual(self.applies(),
                                 [("192.0.2.13:7841", "30")] + [("192.0.2.12:7841", "30")] * (not refuse))
                self.assertEqual((self.svc.applying, self.p.doing), (None, None))
                self.doCleanups()

    def test_a_restore_after_an_error_that_ends_back_says_what_serves(self):
        def broken(p):
            self.agents.say[("Server 2", "/start")] = {"ok": False, "error": "no model"}
            raise RuntimeError("an error")

        with mock.patch.object(pool_bench, "collected", broken):
            got = self.compared([OTHER, SERVING])
        self.assertEqual((got["result"], got["line"]), ("not restored", "Pool A could not be put back after the "
                                                                        "comparison: Pool A could not start: Server "
                                                                        "2's worker did not start. Other serves now."))

    def test_a_restore_that_raises_after_an_error_still_ends(self):
        with mock.patch.object(pool_bench, "collected", side_effect=RuntimeError("an error")), \
                mock.patch.object(pool_bench, "restored", side_effect=RuntimeError("another error")):
            got = self.compared([OTHER, SERVING])
        self.assertEqual((got["result"], got["line"], (self.tmp / "bench.json").exists()),
                         ("not restored", "The comparison stopped on an error and Pool A could not be put back: the "
                                          "server's log says why. Other serves now.", True))
        self.assertEqual((self.svc.applying, self.p.doing), (None, None))

    def test_a_shutdown_at_a_turn_cuts_it_off(self):
        real = pool_bench.estimates
        with mock.patch.object(pool_bench, "estimates", lambda p, g, layouts: (
                setattr(self.svc, "draining", True), real(p, g, layouts))[1]):
            got = self.compared([WIDE, OTHER])
        self.assertEqual((got["result"], got["line"], (self.tmp / "bench.json").exists(), self.applies()),
                         ("cut off", pool_bench.CUT_OFF, True, []))

    def test_a_shutdown_in_the_restore_after_a_cancel_cuts_it_off(self):
        self.requests.hang = {2}
        self.assertEqual(self.call("/pool/bench", {"layouts": [WIDE, OTHER]}), (202, {"ok": True}))
        self.wait(lambda b: b["pool"] == "Wide" and b["request"] == 2)
        self.svc.draining = True
        self.assertEqual(self.call("/pool/bench/cancel", {}), (200, {"ok": True}))
        got = self.wait()
        self.assertEqual((got["result"], got["line"], (self.tmp / "bench.json").exists(), self.applies()),
                         ("cut off", pool_bench.CUT_OFF, True, [("192.0.2.12:7841", "34")]))

    def test_a_layout_save_is_refused_meanwhile(self):
        self.requests.hang = {1}
        self.assertEqual(self.call("/pool/bench", {"layouts": [WIDE, OTHER]}), (202, {"ok": True}))
        self.wait(lambda b: b["step"] == "bench")
        body = {"v": 1, "pools": self.pools[:1], "standby": []}
        self.assertEqual(self.call("/pool/layout", body), (409, {"error": {"type": "bench_running",
                                                                           "message": pool.BENCH_RUNNING}}))
        self.call("/pool/bench/cancel", {})
        self.wait()
        self.p.doing = {"what": "apply"}
        self.assertEqual(self.call("/pool/layout", body)[1]["error"]["type"], "apply_running")
        self.p.doing = None
        self.assertEqual(self.call("/pool/layout", body), (200, {"ok": True}))

    def test_every_refusal_of_a_comparison_runs_nothing(self):
        bad = (400, {"error": {"message": pool_bench.BAD_BENCH}})

        def refuses(layout):
            return lambda: setattr(self, "probe", mock.patch.object(pool, "probed", side_effect=lambda exe, m, lay, *a: {
                "why": "PC 3's RAM is too small" if lay["pcs"] == layout["pcs"] and lay["cuts"] == layout["cuts"]
                else "needs test"}).__enter__())

        rows = [
            ({"layouts": [SERVING]}, bad, None),
            ({"layouts": []}, bad, None),
            ({"layouts": [WIDE, OTHER, {**WIDE, "name": "W2", "cuts": [36]}, {**WIDE, "name": "W3", "cuts": [38]}]},
             bad, None),
            ({"layouts": [WIDE, {**WIDE, "name": "Again"}]}, bad, None),
            ({"layouts": [WIDE, {**OTHER, "name": "Wide"}]}, bad, None),
            ({"layouts": [WIDE, {**OTHER, "path": "chain"}]}, bad, None),
            ({"layouts": [WIDE, {**OTHER, "cuts": [30, 40]}]}, bad, None),
            ({"layouts": [WIDE, {**OTHER, "name": "Pool A"}]}, bad, None),
            ({"layouts": [WIDE, {**OTHER, "pcs": [HERE, "0" * 16], "cuts": []}]},
             (409, {"error": {"type": "layout_stale", "message": pool.STALE}}), None),
            ({"layouts": [WIDE, {"name": "Alone", "pcs": [HERE], "cuts": []}]},
             (409, {"error": {"type": "bench_refused", "message": pool_bench.ONE_PC}}), None),
            ({"layouts": [WIDE, {**OTHER, "cuts": []}]}, (409, {"error": {"type": "apply_refused", "message":
                                                                          "Other: PC 3 is not approved yet: approve "
                                                                          "it or move it to standby."}}),
             lambda: setattr(self, "trusted", {S2 + "0" * 48})),
            ({"layouts": [WIDE, OTHER]}, (409, {"error": {"type": "apply_refused", "message":
                                                          "Pool A: This layout does not fit: PC 3's RAM is too "
                                                          "small."}}), refuses(SERVING)),
            ({"layouts": [WIDE, OTHER]}, (409, {"error": {"type": "bench_running", "message": pool.BENCH_RUNNING}}),
             lambda: setattr(self.p, "doing", {"what": "compare"})),
            ({"layouts": [WIDE, OTHER]}, (409, {"error": {"type": "request_running", "message": pool.SERVING}}),
             lambda: self.svc.status.__setitem__("busy", True)),
        ]
        for body, answer, change in rows:
            with self.subTest(answer=answer, body=body):
                self.setUp()
                if change:
                    change()
                doing, before = self.p.doing, self.files()
                self.assertEqual(pool_bench.start(self.p, body), answer)
                self.assertEqual((self.requests.asked, self.files(), self.svc.applying, self.p.doing),
                                 ([], before, None, doing))
                self.assertEqual([c for c in self.calls if c[1] not in ("/info", "/ranges", "/fetch")], [])
                if hasattr(self, "probe"):
                    mock.patch.stopall()
                    del self.probe
                self.doCleanups()

    def test_a_start_with_bench_json_touches_nothing(self):
        """The file was left by a comparison that was cut off or did not put the old layout back, which now does not
        serve."""
        (self.tmp / "bench.json").write_text(json.dumps({"v": 1, "from": {**SERVING, "name": "Pool B", "cuts": [32]},
                                                         "layouts": ["Wide", "Pool B"], "at": 1}))
        before = self.files()
        with contextlib.redirect_stdout(io.StringIO()) as out:
            p = pool.Pool(self.svc, self.tmp / "cluster.json", self.p.facts, [30], self.cfg, dict(self.cfg),
                          self.tmp / "main.json")
        line = "A comparison did not put back the layout that served before it, so the last layout it applied may " \
               "still serve. The layout from before was Pool B on Main PC, Server 2 (cut at 32): to put it back, " \
               "lay it out on the Map and apply it."
        self.assertEqual(out.getvalue().count("\n"), 1)
        self.assertIn(line, out.getvalue())
        p.waited = True
        got = p.view()["bench"]
        self.assertEqual((got["running"], got["kind"], got["result"], got["line"]), (False, "compare", "cut off", line))
        self.assertEqual((self.calls, self.files()), ([], before))
        (self.tmp / "bench.json").write_text("{")
        with contextlib.redirect_stdout(io.StringIO()):
            p = pool.Pool(self.svc, self.tmp / "cluster.json", self.p.facts, [30], self.cfg, dict(self.cfg),
                          self.tmp / "main.json")
        self.assertEqual(p.bench_state["line"], pool_bench.NOT_PUT_BACK)

    def test_a_start_on_the_layout_from_before_removes_bench_json(self):
        (self.tmp / "bench.json").write_text(json.dumps({"v": 1, "from": SERVING, "layouts": ["Wide", "Pool A"],
                                                         "at": 1}))
        with contextlib.redirect_stdout(io.StringIO()) as out:
            p = pool.Pool(self.svc, self.tmp / "cluster.json", self.p.facts, [30], self.cfg, dict(self.cfg),
                          self.tmp / "main.json")
        self.assertEqual((out.getvalue(), p.bench_state, (self.tmp / "bench.json").exists(), self.calls),
                         ("", pool_bench.NO_BENCH, False, []))


def bench_row(**changes) -> dict:
    """A benchmark row of Pool A (Main PC and Server 2 at cut 30), as bench.jsonl keeps one."""
    return {"v": 1, "at": 1764288000, "run": 1764287900, "pool": "Pool A",
            "model": {"name": "UD-IQ4_XS-v31", "layers": 48, "bytes": 94489280512}, "engine": "0.1.59.1",
            "settings": "0123456789ab", "layout": {"pcs": [HERE, S2], "cuts": [30]},
            "links": [{"a": S2, "b": HERE, "kind": "lan", "ping_ms": 0.41, "mbit": [862.4, 932.7]}],
            "estimate": EST, "own_lines": False, "measured": EXPECTED,
            "diff": pool_bench.difference(EST, EXPECTED), "requests": [12, 12], "wall_s": 67.2, "result": "ok",
            "line": None, **changes}


FACTS_OF = {HERE: {"info": {"gpus": [{"name": "NVIDIA GeForce RTX 3080", "vram_mib": 10240},
                                     {"name": "NVIDIA GeForce RTX 3070", "vram_mib": 8192}], "ram_mib": 64300,
                            "cpu": {"model": "AMD Ryzen 7 3700X 8-Core Processor", "cores": 8},
                            "drive": {"kind": "nvme", "pcie_gen": 4, "read": {"decode_mb_s": 2345.6, "direct": True}}}},
            S2: {"info": {"gpus": [{"name": "NVIDIA GeForce RTX 5070", "vram_mib": 12227}], "ram_mib": 32000,
                          "drive": {"kind": "usb"}}}}


class NeighbourRouteTest(Route):
    """POST /pool/bench with a chain of three PCs whose workers lack each other's certificates."""

    def setUp(self):
        super().setUp()
        self.links.append({**self.links[1], "a": S2, "b": S3})
        (self.tmp / "check.json").write_text(json.dumps({"v": 1, "pcs": self.facts, "links": self.links}))
        patch = mock.patch.object(pool_apply, "held_certs", return_value={i + "0" * 48: f"cert of {i}" for i in (S2, S3)})
        patch.start()
        self.addCleanup(patch.stop)

    def test_the_route_hands_out_only_when_sent_from_this_pc(self):
        url = f"http://127.0.0.1:{self.httpd.server_address[1]}/pool/bench"
        body = json.dumps({"layouts": [{"name": "Chain", "pcs": [HERE, S2, S3], "cuts": [24, 36]},
                                       {"name": "Other", "pcs": [HERE, S2], "cuts": [32]}]}).encode()
        for headers, handed in (({"X-Forwarded-For": "192.0.2.5"}, False), ({}, True)):
            for name in ("Server 2", "PC 3"):
                self.agents.trust[name] = {"peers": [HERE], "link_test": [], "drivers": None}
            self.calls.clear()
            req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json", **headers})
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    self.assertEqual(r.status, 202)
                self.wait()
            except urllib.error.HTTPError as e:
                with e:
                    self.assertEqual(json.loads(e.read())["error"]["message"],
                                     "Chain: " + pool_apply.FROM_HERE.format(a="Server 2", b="PC 3"))
            self.assertEqual(bool([c for c in self.calls if c[1] == "/trust"]), handed, headers)

    def test_a_later_layout_does_not_say_nothing_was_changed(self):
        line = pool_apply.NEIGHBOURS.format(a="Server 2", b="PC 3")
        layouts = [{"name": n, "pcs": [HERE, S2], "cuts": [30]} for n in ("One", "Two")]
        for local, said in ((True, line.removesuffix(" Nothing was changed.")), (False, line)):
            with mock.patch.object(pool_apply, "refusal", side_effect=[(None, {}), (line, None)]):
                got = pool_bench.checked(self.p, self.p.gather(), layouts, local)
            self.assertEqual(got, (409, {"error": {"type": "apply_refused", "message": f"Two: {said}"}}))


class ShareTest(Route):
    """GET /pool/history and GET /pool/share."""

    def test_the_history(self):
        now = int(time.time())
        (self.tmp / pool_bench.ROWS_FILE).write_text("".join(json.dumps(r) + "\n" for r in (
            bench_row(at=now - 9 * 86400, engine=pool.stage_node.release()), "not a row",
            bench_row(at=now - 60, engine=pool.stage_node.release()),
            bench_row(at=now - 30, line=f"Wide could not start: {S2}'s worker did not start. A worker of the new "
                                        f"layout may still run on {'ab' * 8}."))))
        line = {"v": 1, "at": now - 100, "key": self.p.key(HERE, "main"), "layers": 30,
                "layout": {"pcs": [HERE, S2], "cuts": [30]},
                "sums": {"windows": 300, "counts": {"prose": {"n": 400, "w": 300, "o": 200, "ms": 6000.0}},
                         "prompts": {"first_token_s": [500.0]}}}
        worker = {**line, "key": self.p.key(S2, "worker"), "layers": 18, "sums": {"windows": 300}}
        (self.tmp / pool.RESULTS).write_text(json.dumps(line) + "\n" + json.dumps(worker) + "\n")
        status, body = self.call("/pool/history")
        got = [(r["type"], r["at"], r.get("old")) for r in body["rows"]]
        self.assertEqual((status, body["v"]), (200, 1))
        self.assertEqual(got, [("link", self.links[0]["at"], None), ("link", self.links[1]["at"], None),
                               ("bench", now - 30, True), ("bench", now - 60, False), ("served", now - 100, None),
                               ("bench", now - 9 * 86400, True)])
        self.assertEqual(body["rows"][2]["line"], "Wide could not start: Server 2's worker did not start. A worker of "
                                                  "the new layout may still run on a removed PC.")
        served = body["rows"][4]
        self.assertEqual(served, {"type": "served", "at": now - 100, "model": "m", "layout": line["layout"],
                                  "measured": {"prose_tok_s": 66.67, "code_tok_s": None, "first_token_s": 0.5,
                                               "prompt_4k_s": None, "prompt_30k_s": None}})
        self.assertEqual({k: body["rows"][0][k] for k in ("a", "b", "kind", "ping_ms", "mbit")},
                         {"a": HERE, "b": S2, "kind": "lan", "ping_ms": 0.4, "mbit": [940.0, 940.0]})

    def test_a_clean_row_gives_the_exact_file(self):
        got = pool_bench.result_file(bench_row(), FACTS_OF, [], "")
        self.assertEqual(got, {
            "strata_net_result": 1, "bench": 1, "date": "2025-11-28", "engine": "0.1.59.1",
            "model": {"name": "UD-IQ4_XS-v31", "layers": 48, "bytes": 94489280512},
            "layout": [{"pc": 1, "role": "head", "layers": [0, 29],
                        "gpus": [{"name": "RTX 3080", "vram_mib": 10240}, {"name": "RTX 3070", "vram_mib": 8192}],
                        "ram_mib": 64512, "drive": {"kind": "nvme", "pcie_gen": 4, "read_mb_s": 2300.0}},
                       {"pc": 2, "role": "worker", "layers": [30, 47], "gpus": [{"name": "RTX 5070", "vram_mib": 12227}],
                        "ram_mib": 31744, "drive": {"kind": "usb", "pcie_gen": None, "read_mb_s": None}}],
            "links": [{"between": [1, 2], "kind": "lan", "ping_ms": 0.4, "mbit": [930.0, 860.0]}],
            "estimated": {f: EST[f] for f in pool_bench.FIGURES}, "measured": EXPECTED,
            "difference_pct": {"prose_tok_s": 0.0, "code_tok_s": 4.2, "first_token_s": 0.0, "prompt_4k_s": 12.5,
                               "prompt_30k_s": 0.0},
            "left_out": []})

    def test_the_head_lists_only_the_gpus_its_engine_runs_on(self):
        got = pool_bench.result_file(bench_row(main_gpus=[1]), FACTS_OF, [], "")
        self.assertEqual([x["gpus"] for x in got["layout"]], [[{"name": "RTX 3070", "vram_mib": 8192}],
                                                              [{"name": "RTX 5070", "vram_mib": 12227}]])

    def test_a_30k_prompt_left_out_by_design_is_named(self):
        measured = {**EXPECTED, "prompt_30k_s": None}
        got = pool_bench.result_file(bench_row(measured=measured, skipped=["prompt_30k_s"]), FACTS_OF, [], "")
        self.assertEqual((got["measured"]["prompt_30k_s"], got["left_out"]), (None, ["measured.prompt_30k_s"]))

    def test_a_negative_difference_is_kept(self):
        diff = {**dict.fromkeys(pool_bench.FIGURES, 0.5), "first_token_s": -10.9, "prompt_4k_s": -2.2}
        got = pool_bench.result_file(bench_row(diff=diff), FACTS_OF, [], "")
        self.assertEqual((got["difference_pct"], got["left_out"]), (diff, []))

    def test_a_long_shard_name_is_the_models_name(self):
        name = "Lumen7.2-Swift-Lite-QX-IQ3_M-v12-pool-split"
        row = bench_row(model={"name": f"models/{name}-00001-of-00004.gguf", "layers": 48, "bytes": 1})
        got = pool_bench.result_file(row, FACTS_OF, [], "")
        self.assertEqual((len(name), got["model"]["name"], got["left_out"]), (43, name, []))

    def test_nothing_personal_comes_out(self):
        import strata_bench
        key = "sk-secret-12345678"
        facts = {HERE: {"info": {"gpus": [{"name": "RTX 3080 @ 192.168.1.20"}, {"name": "s2.example 3080"},
                                          {"name": key}, {"name": "10.0.0.5"}, {"name": "Server 2 RTX"},
                                          {"name": "C:\\\\Users\\\\pooluser\\\\gpu"}],
                                 "ram_mib": 65536, "cpu": {"model": "Ryzen pooluser"}, "host": "192.0.2.12",
                                 "drive": {"kind": "/dev/nvme0n1", "pcie_gen": 4}}},
                 S2: {"info": {"gpus": [{"name": "pooluser 3080"}], "ram_mib": 32768}}}
        row = bench_row(model={"name": "/home/pooluser/models/pooluser v31.gguf", "layers": 48, "bytes": 1},
                        engine="0.1.59.1/x", prompt="Write a short story about a lighthouse keeper.",
                        links=[{"a": HERE, "b": S2, "kind": "lan", "region": "Frankfurt", "ping_ms": 0.4,
                                "mbit": [940.0, 940.0], "host": "s2.example"}], pool="Pool A of pooluser")
        g = self.p.gather()
        with mock.patch.object(strata_bench.getpass, "getuser", return_value="pooluser"):
            got = pool_bench.result_file(row, facts, pool_bench.secrets(g), key)
        text = json.dumps(got)
        for private in ("pooluser", "192.168", "10.0.0.5", "s2.example", "192.0.2", key, "Frankfurt", "Server 2",
                        "lighthouse", "Ryzen", "Pool A", HERE, S2, "/home", "Users", "nvme0n1", "@"):
            self.assertNotIn(private, text)
        self.assertEqual(got["left_out"], ["engine", "model.name", "layout.0.gpus.1.name", "layout.0.gpus.2.name",
                                           "layout.0.gpus.3.name", "layout.0.gpus.4.name", "layout.1.gpus.0.name"])
        self.assertEqual([c["name"] for c in got["layout"][0]["gpus"]], ["unknown", *[None] * 4, "unknown"])
        self.assertEqual((got["engine"], got["model"]["name"], got["layout"][0]["drive"]["kind"]), (None, None, None))
        self.assertEqual(pool_bench.result_file(bench_row(engine="0.1.59.1"), FACTS_OF, [], "")["engine"], "0.1.59.1")

    def test_the_route(self):
        (self.tmp / pool_bench.ROWS_FILE).write_text(json.dumps(bench_row()) + "\n")
        status, body = self.call("/pool/share?at=1764288000")
        self.assertEqual((status, body["date"], body["left_out"]), (200, "2025-11-28", []))
        self.assertEqual(self.call("/pool/share?at=5"), (404, {"error": {"message": pool_bench.NO_ROW}}))
        self.assertEqual(self.call("/pool/share?at=x"), (400, {"error": {"message": pool_bench.BAD_AT}}))
        self.assertEqual(self.call("/pool/share"), (400, {"error": {"message": pool_bench.BAD_AT}}))
        refused = bench_row(measured=dict.fromkeys(pool_bench.FIGURES), result="refused", line=pool_apply.HOOKS)
        (self.tmp / pool_bench.ROWS_FILE).write_text(json.dumps(bench_row()) + "\n" + json.dumps(refused) + "\n")
        self.assertEqual(self.call("/pool/share?at=1764288000")[1]["measured"], EXPECTED)
        (self.tmp / pool_bench.ROWS_FILE).write_text(json.dumps(refused) + "\n")
        self.assertEqual(self.call("/pool/share?at=1764288000")[1]["measured"], refused["measured"])
        self.p.live[HERE] = {"ram_mib": 65536, "drive": {"kind": "nvme", "pcie_gen": 4}}
        self.assertEqual(self.call("/pool/share?at=1764288000")[1]["layout"][0]["drive"],
                         {"kind": "nvme", "pcie_gen": 4, "read_mb_s": None})
        self.svc.pool = None
        for path in ("/pool/share?at=1764288000", "/pool/history"):
            self.assertEqual(self.call(path), (404, {"error": {"message": "no pool data"}}))


if __name__ == "__main__":
    unittest.main()
