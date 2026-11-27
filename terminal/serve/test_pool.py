"""serve/pool.py: GET /pool from a cluster file, check.json, pools.json and node agents on 127.0.0.1 over TLS."""
from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, serve
from serve import pool, stages

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import pool_check  # noqa: E402
import pool_estimate  # noqa: E402
import stage_node as sn  # noqa: E402
from test_stage_node import OPENSSL, make_keys  # noqa: E402

GPUS = [{"name": "RTX 3080", "vram_mib": 10240, "free_mib": 9000, "used_mib": 1240, "pcie_gen": "4",
         "pcie_width": "16", "pcie_width_max": "16", "max_clock_mhz": 1950}]
SAVED = {"system": "Linux", "engine": "0.1.66-net.1", "cpu": {"model": "CPU", "cores": 8},
         "gpus": [{"name": "RTX 5070", "vram_mib": 12227}], "ram_mib": 31000, "drive": None}
FACTS = {"layers": 48, "experts": 256, "slot_bytes": "1", "layer_arena_bytes": "1"}


def wait_idle(p: pool.Pool) -> None:
    t0 = time.time()
    while p.busy and time.time() - t0 < 20:
        time.sleep(0.02)


class PureTest(unittest.TestCase):
    """The parts of the answer that need no agent."""

    def test_drive_read_is_measured_only_past_the_cache(self):
        d = {"kind": "nvme", "pcie_gen": 4, "writable": True, "total_mib": 1, "free_mib": 1}
        self.assertEqual(pool.drive_view({**d, "read": {"decode_mb_s": 2300.0, "direct": True}}),
                         {"kind": "nvme", "pcie_gen": 4, "writable": True, "read_mb_s": 2300.0, "read": "m"})
        for read in ({"decode_mb_s": 9000.0, "direct": False}, None, "fast"):
            got = pool.drive_view({**d, "read": read})
            self.assertEqual((got["read_mb_s"], got["read"]), (None, "n"))
        self.assertIsNone(pool.drive_view(None))
        self.assertIsNone(pool.drive_view(["nvme"]))

    def test_needs_test_reasons(self):
        now = 1764201600
        entry = {"name": "Server 2", "at": now, "info": SAVED}
        self.assertEqual(pool.pc_view("b", "Server 2", entry, SAVED, True, True, now)["state"], "m")
        moved = pool.pc_view("b", "Server 2", entry, {**SAVED, "engine": "0.1.67-net.1"}, True, True, now)
        self.assertEqual((moved["state"], moved["why"], moved["gpus"][0]["name"]), ("n", "hardware", "RTX 5070"))
        self.assertEqual(pool.pc_view("b", "Server 2", entry, None, True, False, now + 8 * 86400)["why"], "age")
        never = pool.pc_view("b", "PC 3", None, {"gpus": [], "ram_mib": 8000}, False, True, now)
        self.assertEqual((never["why"], never["cpu"], never["drive"], never["tested_at"]), ("never", None, None, None))
        link = {"a": "a", "b": "b", "at": now, "kind": "lan", "rtt_ms": {"median": 0.41, "p90": 0.55, "loss": 0.0},
                "mbit": {"1": [790.0, 800.0], "32": [949.0, None]}, "both_mbit": [604.0, 827.0]}
        got = pool.link_view(link, "relayed", now)
        self.assertEqual((got["why"], got["kind_now"], got["ping_ms"], got["mbit"]), ("kind", "relayed", 0.41,
                                                                                     [949.0, None]))
        self.assertNotIn("both_mbit", got)
        self.assertEqual(pool.link_view(link, None, now)["state"], "m")
        failed = pool.link_view({"a": "a", "b": "b", "at": now, "error": "refused"}, None, now)
        self.assertEqual((failed["why"], failed["mbit"], failed["tested_at"], failed["error"]),
                         ("never", [None, None], None, "refused"))

    def test_pools_json_or_the_serving_pool(self):
        serving = pool.serving_layout(["a", "b"], ["--layer-split", "30", "--remote-stage", "x:1"])
        self.assertEqual(serving, {"pcs": ["a", "b"], "cuts": [30], "path": "chain"})
        self.assertEqual(pool.serving_layout(["a", "b"], ["--layer-split", "16", "--layer-split", "30"])["cuts"], [30])
        self.assertEqual(pool.serving_layout(["a", "b", "c"], ["--layer-split", "24"], [20, 34])["cuts"], [24])
        self.assertEqual(pool.size(Path(tempfile.gettempdir(), "no-such-model.gguf")), 0)
        with tempfile.TemporaryDirectory() as t:
            path = Path(t, "pools.json")
            self.assertEqual(pool.read_pools(path, serving, "m"),
                             ([{"name": "Pool A", "model": "m", "pcs": ["a", "b"], "cuts": [30], "path": "chain"}], []))
            path.write_text(json.dumps({"v": 1, "pools": [{"name": "Two", "model": "m", "pcs": ["b", "a"], "cuts": [20]}],
                                        "standby": ["c"]}))
            self.assertEqual(pool.read_pools(path, serving, "m"),
                             ([{"name": "Two", "model": "m", "pcs": ["b", "a"], "cuts": [20], "path": "chain"}], ["c"]))

    def test_an_engine_path_is_read_from_the_engine_folder(self):
        for exe, want in (("bin/strata", os.path.join("run", "bin/strata")), ("strata", "strata")):
            svc = types.SimpleNamespace(engine=types.SimpleNamespace(spawn=(exe, [], "run", None, {})))
            self.assertEqual(pool.Pool(svc, "cluster.json").spawn()[0], want)


@unittest.skipIf(OPENSSL is None, "no openssl command to make the keys")
class AnswerTest(unittest.TestCase):
    """The whole answer, with this PC's key and one node agent on 127.0.0.1."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        t = Path(self.tmp)
        self.main, self.node = make_keys(t / "main", "main"), make_keys(t / "node", "node")
        for a, b in ((self.main, self.node), (self.node, self.main)):
            (b / "peers" / f"{a.name}.pem").write_bytes((a / "cert.pem").read_bytes())
        self.here = sn.own_id(self.main)
        self.fp = min(sn.fingerprints((self.node / "cert.pem").read_text()))
        self.id = self.fp[:16]
        model = t / "model"
        model.mkdir()
        (model / "m-00001-of-00002.gguf").write_bytes(b"x" * 1000)
        (model / "m-00002-of-00002.gguf").write_bytes(b"x" * 24)
        (model / "draft.gguf").write_bytes(b"x" * 5)
        self.engine = MockEngine(ByteTokenizer(), "x")
        self.engine.spawn = ("strata", ["--native", str(model / "m-00001-of-00002.gguf"), "--layer-split", "30",
                                        "--remote-stage", "127.0.0.1:7841"], None, None,
                             {"STRATA_STAGE_TLS": str(self.main)}, False, None)
        self.svc = Service(self.engine, ByteTokenizer(), ChatTemplate(Path(__file__).parent / "chat_template.jinja"),
                           model_name="m")
        for p in (mock.patch.object(sn, "gpu_info", return_value=GPUS), mock.patch.object(pool, "FIRST_WAIT_S", 10.0),
                  mock.patch.object(sys, "stderr", io.StringIO())):
            p.start()
            self.addCleanup(p.stop)
        self.now = now = int(time.time())
        self.check = {"v": 1, "pcs": {self.here: {"name": "this PC", "at": now, "info": SAVED},
                                      self.id: {"name": "Server 2", "at": now, "info": SAVED}},
                      "links": [{"a": self.here, "b": self.id, "at": now, "kind": "lan", "region": None,
                                 "rtt_ms": {"median": 0.41, "p90": 0.55, "loss": 0.0, "n": 20},
                                 "mbit": {"1": [790.0, 800.0], "8": [930.0, 940.0], "32": [949.0, 952.0]},
                                 "both_mbit": [604.0, 827.0]}]}
        (t / "check.json").write_text(json.dumps(self.check))

    def agent(self, drive_read: dict | None = None) -> str:
        """A node agent with the node's key and a data_dir, its last drive probe's result `drive_read`."""
        data = Path(self.tmp, "data")
        data.mkdir(exist_ok=True)
        cfg = {"_tls": self.node, "bind": "127.0.0.1", "log_dir": self.tmp, "data_dir": str(data)}
        if drive_read:
            cfg["_drive_read"] = drive_read
        srv = sn.TlsServer(("127.0.0.1", 0), sn.make_handler(cfg, sn.Workers(cfg), sn.Store(cfg)),
                           sn.tls_context(self.node, True))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        return f"https://127.0.0.1:{srv.server_address[1]}"

    def pool(self, url: str, facts: dict | None = None) -> pool.Pool:
        nodes = [{"name": "Server 2", "fingerprint": self.fp, "agent": url, "host": "127.0.0.1", "port": 7841},
                 {"name": "Server 9", "agent": url, "host": "127.0.0.1"}]
        Path(self.tmp, "cluster.json").write_text(json.dumps({"tls_dir": str(self.main), "nodes": nodes}))
        self.svc.pool = pool.Pool(self.svc, Path(self.tmp, "cluster.json"), facts)
        return self.svc.pool

    def test_lists_this_pc_and_a_node_with_their_link(self):
        p = self.pool(self.agent({"decode_mb_s": 9000.0, "prompt_mb_s": 9000.0, "direct": False, "at": 1}))
        with contextlib.redirect_stdout(io.StringIO()) as log:
            got = p.view()
        self.assertIn("Server 9 is left out", log.getvalue())
        self.assertEqual(got["self"], self.here)
        self.assertEqual([(x["id"], x["name"], x["approved"], x["online"]) for x in got["pcs"]],
                         [(self.here, "Main PC", True, True), (self.id, "Server 2", True, True)])
        node = got["pcs"][1]
        self.assertEqual((node["gpus"][0]["name"], node["cpu"], node["drive"]["read"], node["drive"]["read_mb_s"]),
                         ("RTX 3080", sn.cpu_info(), "n", None))
        self.assertEqual((node["why"], node["state"]), ("hardware", "n"))
        link = got["links"][0]
        self.assertEqual((link["kind_now"], link["ping_ms"], link["mbit"], link["state"]), ("lan", 0.41,
                                                                                            [949.0, 952.0], "m"))
        self.assertEqual(got["pools"], [{"name": "Pool A", "model": "m", "pcs": [self.here, self.id], "cuts": [30],
                                         "path": "chain", "applied": True, "estimate": None, "measured": None}])
        self.assertEqual(got["models"], [{"name": "m", "layers": None, "bytes": 1024}])
        self.assertEqual((got["standby"], got["protection"], got["check"]["running"]), ([], ["tls", "relay"], False))
        self.svc.api_key = "k"
        self.assertEqual(p.view()["protection"], ["tls", "relay", "api_key"])

    def test_a_down_agent_keeps_its_saved_facts_and_no_error_text(self):
        p = self.pool("https://127.0.0.1:1")
        got = p.view()
        node = got["pcs"][1]
        self.assertEqual((node["online"], node["gpus"], node["ram_mib"], node["why"]),
                         (False, SAVED["gpus"], 31000, None))
        text = json.dumps(got)
        for word in ("127.0.0.1", self.tmp, "refused", "Errno", "https"):
            self.assertNotIn(word, text)

    def test_the_first_answer_waits_a_bounded_time(self):
        quiet = socket.socket()
        quiet.bind(("127.0.0.1", 0))
        quiet.listen(1)
        self.addCleanup(quiet.close)
        p = self.pool(f"https://127.0.0.1:{quiet.getsockname()[1]}")
        with mock.patch.object(pool, "FIRST_WAIT_S", 0.5), mock.patch.object(stages, "AGENT_TIMEOUT_S", 3.0):
            t0 = time.time()
            got = p.view()
            took = time.time() - t0
            wait_idle(p)
        self.assertLess(took, 2.0)
        self.assertFalse(got["pcs"][1]["online"])
        self.assertTrue(got["pcs"][0]["online"])

    def test_a_chain_of_three_mirrors_every_cut(self):
        third = make_keys(Path(self.tmp, "pc3"), "pc3")
        (self.main / "peers" / "pc3.pem").write_bytes((third / "cert.pem").read_bytes())
        fp3 = min(sn.fingerprints((third / "cert.pem").read_text()))
        nodes = [{"name": "Server 2", "fingerprint": self.fp, "agent": "https://127.0.0.1:1"},
                 {"name": "PC 3", "fingerprint": fp3, "agent": "https://127.0.0.1:1"}]
        Path(self.tmp, "cluster.json").write_text(json.dumps({"tls_dir": str(self.main), "nodes": nodes}))
        p = pool.Pool(self.svc, Path(self.tmp, "cluster.json"), None, [30, 34])
        self.assertEqual(p.view()["pools"], [{"name": "Pool A", "model": "m", "pcs": [self.here, self.id, fp3[:16]],
                                              "cuts": [30, 34], "path": "chain", "applied": True, "estimate": None,
                                              "measured": None}])
        Path(self.tmp, "pools.json").write_text(json.dumps({"v": 1, "pools": [
            {"name": "Pool B", "model": "m", "pcs": [self.id, self.here, fp3[:16]], "cuts": [20, 34]}]}))
        self.assertEqual([(x["name"], x["applied"]) for x in p.view()["pools"]], [("Pool B", False)])

    def test_files_of_the_wrong_shape_read_as_missing(self):
        t, p = Path(self.tmp), self.pool("https://127.0.0.1:1")
        mirror = [{"name": "Pool A", "model": "m", "pcs": [self.here, self.id], "cuts": [30], "path": "chain",
                   "applied": True, "estimate": None, "measured": None}]
        for bad in ({"pools": [{"pcs": [self.id], "cuts": 30}]}, {"pools": [], "standby": 5}, {"pools": {}}):
            (t / "pools.json").write_text(json.dumps({"v": 1, **bad}))
            self.assertEqual(p.view()["pools"], mirror)
        (t / "pools.json").write_text(json.dumps({"v": 1, "pools": [7, {"name": "Pool B", "model": "m",
                                                  "pcs": [self.id, 5, [self.here]], "cuts": [20, "x", True]}],
                                                  "standby": ["c", 5]}))
        got = p.view()
        self.assertEqual([(x["pcs"], x["cuts"]) for x in got["pools"]], [([self.id], [20])])
        self.assertEqual(got["standby"], ["c"])

        (t / "cluster.json").write_text(json.dumps({"tls_dir": str(self.main), "nodes": ["Server 2", 5, {
            "name": "Server 2", "fingerprint": self.fp, "agent": "https://127.0.0.1:1"}]}))
        with contextlib.redirect_stdout(io.StringIO()) as log:
            got = p.view()
        self.assertEqual([x["name"] for x in got["pcs"]], ["Main PC", "Server 2"])
        self.assertIn("PC 2 is left out", log.getvalue())

        self.check["pcs"][self.id] = "Server 2"
        self.check["pcs"][self.here] = {"at": 1, "info": 5}
        self.check["links"] += ["x", {"a": [self.here], "b": self.id}]
        (t / "check.json").write_text(json.dumps(self.check))
        got = p.view()
        self.assertEqual([x["why"] for x in got["pcs"]], ["never", "never"])
        self.assertEqual(len(got["links"]), 1)
        self.check["pcs"][self.id] = {"name": "Server 2", "at": "x", "info": SAVED}
        first = self.check["links"][0]
        self.check["links"] += [{**first, "mbit": {"big": [1.0, 2.0]}}, {**first, "rtt_ms": [1]}]
        (t / "check.json").write_text(json.dumps(self.check))
        got = p.view()
        self.assertEqual((got["pcs"][1]["why"], got["links"][0]["ping_ms"]), ("never", 0.41))

    def post_check(self, url: str, body: bytes, kind: str = "application/json") -> tuple[int, dict]:
        """POST /pool/check with `body`: the status and the answer."""
        req = urllib.request.Request(url, data=body, headers={"Content-Type": kind}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def test_the_check_route_refuses_what_it_cannot_start(self):
        httpd = serve(self.svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        url = f"http://127.0.0.1:{httpd.server_address[1]}/pool/check"
        self.assertEqual(self.post_check(url, b"{}")[0], 404)
        third = make_keys(Path(self.tmp, "pc3"), "pc3")
        fp3 = min(sn.fingerprints((third / "cert.pem").read_text()))
        nodes = [{"name": "Server 2", "fingerprint": self.fp, "agent": "https://127.0.0.1:1"},
                 {"name": "PC 3", "fingerprint": fp3, "agent": "https://127.0.0.1:1"}]
        Path(self.tmp, "cluster.json").write_text(json.dumps({"tls_dir": str(self.main), "nodes": nodes}))
        p = self.svc.pool = pool.Pool(self.svc, Path(self.tmp, "cluster.json"))
        for body in ({"pcs": [self.id], "pair": [self.here, self.id]}, {"pcs": ["ffffffffffffffff"]},
                     {"pair": [self.here, fp3[:16]]}, {"pair": [self.id, self.id]}, {"pcs": self.id}, [], None):
            self.assertEqual(self.post_check(url, json.dumps(body).encode()), (400, {"error": {"message": pool.BAD_CHECK}}))
        self.assertEqual(self.post_check(url, b"{}", "text/plain")[0], 415)
        self.assertEqual(self.post_check(url, b"{}"), (200, {"ok": True, "pairs": 0}))
        self.assertFalse(p.check["running"])
        self.svc.status["busy"] = True
        self.assertEqual(self.post_check(url, json.dumps({"pcs": [self.id]}).encode()),
                         (409, {"error": {"type": "request_running", "message": pool.SERVING}}))
        self.svc.status["busy"] = False
        p.check = {**pool.NO_CHECK, "running": True}
        self.assertEqual(self.post_check(url, json.dumps({"pcs": [self.id]}).encode()),
                         (409, {"error": {"type": "check_running", "message": pool.RUNNING}}))

    def checked(self, p: pool.Pool, body: dict) -> dict:
        """The check `body` asks for, started and waited for: GET /pool's "check" after it."""
        self.assertEqual(p.start_check(body)[0], 200)
        t0 = time.time()
        while p.check["running"] and time.time() - t0 < 120:
            time.sleep(0.1)
        return p.view()["check"]

    def test_a_check_tests_its_pair_and_keeps_every_other_result(self):
        other = {**self.check["links"][0], "b": "ffffffffffffffff"}
        self.check["links"].append(other)
        Path(self.tmp, "check.json").write_text(json.dumps(self.check))
        p = self.pool(self.agent())
        self.assertEqual(self.checked(p, {"pair": [self.here, self.id]}),
                         {"running": False, "round": 1, "rounds": 1, "error": None, "failed": 0, "pairs": 1})
        saved = pool_check.read_results(Path(self.tmp, "check.json"))
        self.assertIn(other, saved["links"])
        pair = [e for e in saved["links"] if {e["a"], e["b"]} == {self.here, self.id}]
        self.assertEqual((len(pair), pair[0]["kind"], pair[0]["rtt_ms"]["n"]), (1, "lan", 20))
        self.assertGreaterEqual(pair[0]["at"], self.now)
        self.assertEqual(saved["pcs"][self.id]["info"]["gpus"][0]["name"], "RTX 3080")
        self.assertEqual(p.start_check({}), (200, {"ok": True, "pairs": 0}))

    def test_a_failed_test_keeps_what_was_measured(self):
        p, path = self.pool("https://127.0.0.1:1"), Path(self.tmp, "check.json")
        ended = {"running": False, "error": None, "failed": 1, "pairs": 1}
        got = self.checked(p, {"pair": [self.here, self.id]})
        self.assertEqual({k: got[k] for k in ended}, ended)
        saved = pool_check.read_results(path)
        self.assertEqual((saved["links"], saved["pcs"][self.id]), (self.check["links"], self.check["pcs"][self.id]))
        path.write_text(json.dumps({**self.check, "links": []}))
        got = self.checked(p, {"pair": [self.here, self.id]})
        self.assertEqual({k: got[k] for k in ended}, ended)
        self.assertEqual([e.get("error") for e in pool_check.read_results(path)["links"]], ["refused"])

    def test_a_check_that_dies_says_it_stopped(self):
        p = self.pool("https://127.0.0.1:1")
        with mock.patch.object(pool_check, "check_links", side_effect=RuntimeError("boom")), \
                contextlib.redirect_stdout(io.StringIO()) as log:
            got = self.checked(p, {"pair": [self.here, self.id]})
        self.assertEqual((got["running"], got["error"]), (False, pool.STOPPED))
        self.assertIn("boom", log.getvalue())

    def test_a_pc_that_needs_a_test_is_tested_with_its_links_current(self):
        self.check["pcs"][self.id]["at"] = self.now - 8 * 86400
        Path(self.tmp, "check.json").write_text(json.dumps(self.check))
        p = self.pool("https://127.0.0.1:1")
        self.assertEqual(p.pairs_to_test({}, p.gather()), {frozenset((self.here, self.id))})

    def test_the_route(self):
        httpd = serve(self.svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        url = f"http://127.0.0.1:{httpd.server_address[1]}/pool"
        with self.assertRaises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(url, timeout=10)
        self.assertEqual(e.exception.code, 404)
        e.exception.close()
        self.pool("https://127.0.0.1:1")
        with urllib.request.urlopen(url, timeout=10) as r:
            self.assertEqual(json.loads(r.read())["self"], self.here)
        self.svc.api_key = "k"
        with self.assertRaises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(url, timeout=10)
        self.assertEqual(e.exception.code, 401)
        e.exception.close()

    def estimated(self, answer: dict | None, stderr: str = "", between=None) -> tuple[dict, list, str]:
        """GET /pool's answer with made-up measured GPU times, the planner faked to print `answer` (exit 2 with
        `stderr` when None), the clock held, `between()` called between the two refreshes: the answer, the planner's
        calls and the server's log."""
        gpu = {"layers": 30, "rows_ms": [9.0, 0.0], "pf_layer_ms": 2.0, "pf_layer_chunk_ms": 1.0}
        made_up = {"pcs": {self.here: {**gpu, "role": "main"}, self.id: {**gpu, "role": "worker"}}}
        calls = []

        def planner(exe, path, timeout=None):
            calls.append(Path(path).read_text())
            return subprocess.CompletedProcess([exe], 2 if answer is None else 0, json.dumps(answer), stderr)
        p = self.pool(self.agent(), FACTS)
        with mock.patch.object(pool, "measured", return_value=made_up), \
                mock.patch.object(pool_estimate, "plan_split", planner), \
                mock.patch.object(pool, "time", types.SimpleNamespace(time=lambda: float(self.now))), \
                contextlib.redirect_stdout(io.StringIO()) as log:
            p.view()
            wait_idle(p)
            if between:
                between()
            p.asked_at = 0.0
            got = p.view()
            wait_idle(p)
        return got, calls, log.getvalue()

    def test_estimate_is_kept_not_made_per_request(self):
        nodes = [{"name": self.here, "ms": 9.0}, {"name": self.id, "ms": 5.4}]
        got, calls, _ = self.estimated({"ok": True, "decode_tok_s": 40.0, "prompt_ms": 1000.0, "window_ms": 20.0,
                                        "inputs": {"window_tokens": 2.0}, "nodes": nodes})
        est = got["pools"][0]["estimate"]
        self.assertEqual((est["ok"], est["prose_tok_s"]), (True, [40.0, 40.0]))
        self.assertEqual(len(calls), len(pool_estimate.RUNS))

    def test_nothing_measured_reads_needs_test(self):
        p = self.pool(self.agent(), FACTS)
        p.view()
        wait_idle(p)
        est = p.view()["pools"][0]["estimate"]
        self.assertEqual((est["ok"], est["why"]), (False, "needs test"))
        self.assertIn(self.here, est["untested"])
        self.assertIn(self.id, est["untested"])

    def test_the_serving_pool_never_reads_as_not_fitting(self):
        why = f"{self.id}'s RAM cannot hold the experts of layers 30-47 (40.0 GiB, 24.0 GiB free)"
        got, _, log = self.estimated({"ok": False, "why": why})
        est = got["pools"][0]["estimate"]
        self.assertEqual((est["ok"], est["why"]), (False, "needs test"))
        self.assertIn(why, log)

    def test_a_failed_planner_says_only_so(self):
        said = "strata: --plan-split FACTS: line 3: layer_ms must be one whole number"
        got, _, log = self.estimated(None, f"loading\n{said}\n")
        self.assertEqual(got["pools"][0]["estimate"]["why"], pool_estimate.FAILED)
        self.assertIn(said, log)
        self.assertNotIn("line 3", json.dumps(got))


if __name__ == "__main__":
    unittest.main()
