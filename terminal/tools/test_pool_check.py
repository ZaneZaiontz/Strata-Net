"""Tests for the pool check (tools/pool_check.py): the rounds, a pair's link test against agents in this process on
127.0.0.1, the PC entries and the results file.

    python -m unittest tools.test_pool_check
"""
from __future__ import annotations

import contextlib
import json
import os
import socket
import ssl
import sys
import tempfile
import threading
import time
import types
import unittest
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import pool_check as pc  # noqa: E402
import stage_node as sn  # noqa: E402
import stage_tune as st  # noqa: E402
from test_stage_node import OPENSSL, make_keys  # noqa: E402


def slow(h):
    """An answer of 1000 bytes sent a byte every 0.2 s."""
    h.send_response(200)
    h.send_header("Content-Length", "1000")
    h.end_headers()
    for _ in range(100):
        h.wfile.write(b" ")
        h.wfile.flush()
        time.sleep(0.2)


class RoundsTest(unittest.TestCase):
    def test_five_pcs_take_five_rounds_of_two(self):
        r = pc.rounds(list("abcde"))
        self.assertEqual([len(x) for x in r], [2, 2, 2, 2, 2])
        self.assertEqual(len({frozenset(p) for x in r for p in x}), 10)
        for x in r:
            self.assertEqual(len({i for p in x for i in p}), 4)

    def test_ten_pcs_take_nine_rounds_of_five(self):
        r = pc.rounds([str(i) for i in range(10)])
        self.assertEqual([len(x) for x in r], [5] * 9)

    def test_one_pc_has_nothing_to_test(self):
        self.assertEqual(pc.rounds(["a"]), [])

    def test_only_the_wanted_pairs_are_planned(self):
        self.assertEqual(pc.plan(list("abcd"), {frozenset("ab"), frozenset("cd")}), [[("a", "b"), ("c", "d")]])
        nodes = [types.SimpleNamespace(id=x) for x in "abc"]
        gone, failed = pc.unreachable(nodes, {"a": {"error": "refused"}, "b": {}, "c": {}}, 1, {frozenset("ab")})
        self.assertEqual((gone, failed), ({"a"}, [{"a": "a", "b": "b", "at": 1, "error": "refused"}]))


class CallTest(unittest.TestCase):
    def test_no_answer_is_marked_unanswered(self):
        """A port nobody listens on: Node.call marks its error "unanswered"."""
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        n = pc.Node({"name": "w", "agent": f"https://127.0.0.1:{port}", "host": "127.0.0.1"},
                    ssl.create_default_context())
        r = n.call("/start", {}, timeout=5)
        self.assertEqual((r["ok"], r["unanswered"]), (False, True))


@unittest.skipIf(OPENSSL is None, "no openssl command to make the keys")
class PairTest(unittest.TestCase):
    """Pairs of agents in this process, one key at every end (a PC's own certificate is accepted)."""

    @classmethod
    def setUpClass(cls):
        cls.keydir = tempfile.TemporaryDirectory()
        cls.keys = make_keys(Path(cls.keydir.name, "pc"), "pc")

    @classmethod
    def tearDownClass(cls):
        cls.keydir.cleanup()

    def node(self, name: str, port: int | None = None, old: bool = False) -> st.Node:
        """A node on an agent of its own (an `old` one has no /source, closes the connection after every answer and
        answers /send with send_test alone, as the released agent does), or on `port` (where nothing listens)."""
        if port is None:
            cfg = {"_tls": self.keys, "bind": "127.0.0.1", "_client_ctx": sn.tls_context(self.keys, False)}
            base = sn.make_handler(cfg, sn.Workers(cfg), sn.Store(cfg))

            class H(base):
                def log_message(self, fmt, *args):
                    pass

                def reply(self, code, obj, keep=False):
                    super().reply(code, obj, keep and not old)

                def do_GET(self):
                    if old and self.path.startswith("/source"):
                        self.reply(404, {"ok": False, "error": "unknown path"})
                    else:
                        super().do_GET()

                def do_POST(self):
                    if old and self.path == "/send":
                        req = self.body_json()
                        self.reply(200, sn.send_test(req["url"], int(req.get("mib", 64)), cfg["_client_ctx"]))
                    else:
                        super().do_POST()

            srv = sn.TlsServer(("127.0.0.1", 0), H, sn.tls_context(self.keys, True))
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            self.addCleanup(srv.server_close)
            self.addCleanup(srv.shutdown)
            port = srv.server_address[1]
        spec = {"name": name, "fingerprint": name * 64, "agent": f"https://127.0.0.1:{port}", "host": "127.0.0.1"}
        return st.Node(spec, sn.tls_context(self.keys, False))

    def test_a_pair_is_measured_both_ways(self):
        e = pc.test_pair(self.node("a"), self.node("b"), pings=5, sizes=(1,))
        self.assertEqual(e["rtt_ms"]["n"], 5)
        self.assertGreater(e["rtt_ms"]["median"], 0)
        self.assertEqual(len(e["mbit"]["1"]), 2)
        self.assertEqual(e["rtt_ms"]["loss"], 0.0)
        self.assertEqual(e["kind"], "lan")

    def test_from_here_to_an_agent_without_a_way_back(self):
        here = types.SimpleNamespace(id="h" * 16, name="this PC", agent=None)
        e = pc.test_pair(here, self.node("a", old=True), pings=3, sizes=(1,))
        self.assertEqual(e["rtt_ms"]["n"], 3)
        self.assertGreater(e["mbit"]["1"][0], 0)
        self.assertIsNone(e["mbit"]["1"][1])

    def test_a_pair_records_five_burst_sizes(self):
        here = types.SimpleNamespace(id="h" * 16, name="this PC", agent=None)
        for a in (here, self.node("a")):
            e = pc.test_pair(a, self.node("b"), pings=5, sizes=(1,))
            self.assertEqual([r[0] for r in e["bursts"]], [25000, 50000, 100000, 200000, 400000])
            self.assertTrue(all(r[1] > 0 and r[2] > 0 for r in e["bursts"]))

    def test_a_pair_records_the_rate_both_ways_at_once(self):
        e = pc.test_pair(self.node("a"), self.node("b"), pings=5, sizes=(1,))
        self.assertEqual(len(e["both_mbit"]), 2)
        self.assertGreater(min(e["both_mbit"]), 0)

    def test_an_older_agent_gets_no_bursts_and_is_still_measured(self):
        here = types.SimpleNamespace(id="h" * 16, name="this PC", agent=None)
        for a in (here, self.node("a")):
            e = pc.test_pair(a, self.node("b", old=True), pings=3, sizes=(1,))
            self.assertNotIn("bursts", e)
            self.assertNotIn("error", e)
            self.assertGreater(e["mbit"]["1"][0], 0)
            self.assertEqual("both_mbit" in e, a is not here)

    def test_a_pair_through_a_released_agent_is_too_old(self):
        for b in (self.node("b"), self.node("b", old=True)):
            e = pc.test_pair(self.node("a", old=True), b, pings=3, sizes=(1,))
            self.assertEqual(sorted(e), ["a", "at", "b", "error"])
            self.assertEqual(e["error"], "agent too old")

    def test_a_member_cannot_hold_or_flood_a_call(self):
        """An /info that comes a byte at a time is cut at twice the timeout, one over the cap is refused, and pc_entry
        keeps no list where a number goes."""
        def big(h):
            h.send_response(200)
            h.end_headers()
            h.wfile.write(b'{"x": "' + b"a" * (pc.MAX_ANSWER + 10) + b'"}')

        t0 = time.monotonic()
        self.assertTrue(self.raw_node(slow).call("/info", timeout=0.5)["unanswered"])
        self.assertLess(time.monotonic() - t0, 5)
        with self.assertRaises(ValueError):
            self.raw_node(big).call("/info", timeout=5)
        e = pc.pc_entry({"ram": {"total_mib": [0] * 9}, "gpus": [{"vram_mib": "8"}], "cpu": "x" * 999}, 1)["info"]
        self.assertEqual((e["ram_mib"], e["gpus"][0]["vram_mib"], e["cpu"]), (None, None, None))

    def test_a_member_cannot_hold_the_link_test(self):
        """Pings, /source, /sink and bursts from here, each answered a byte at a time, end at link_s."""
        n = self.raw_node(slow)
        here = types.SimpleNamespace(id="h" * 16, name="this PC", agent=None)
        with mock.patch.object(pc, "link_s", return_value=1.0):
            t0 = time.monotonic()
            self.assertIn("error", pc.test_pair(here, n, pings=3))
            self.assertIsNone(pc.quiet(lambda: pc.fetch_mb_s(n, 1)))
            self.assertIsNone(pc.quiet(lambda: pc.sink_mb_s(n, 1)))
            self.assertIsNone(pc.quiet(lambda: sn.burst_ms(n.agent, n.ctx, [10], False, 1.0)))
            self.assertLess(time.monotonic() - t0, 10)

    def test_a_log_of_long_lines_is_read(self):
        def long_log(h):
            body = json.dumps({"ok": True, "log": ["x" * 2048] * 4000}).encode()
            h.send_response(200)
            h.send_header("Content-Length", str(len(body)))
            h.end_headers()
            h.wfile.write(body)

        self.assertEqual(len(self.raw_node(long_log).log()), 4000)

    def raw_node(self, answer) -> st.Node:
        """A node on an agent that answers every GET and POST with answer(handler)."""
        class H(BaseHTTPRequestHandler):
            def handle(self):
                self.connection.do_handshake()
                super().handle()

            def log_message(self, fmt, *args):
                pass

            def do_GET(self):
                with contextlib.suppress(OSError):
                    answer(self)

            do_POST = do_GET

        srv = sn.TlsServer(("127.0.0.1", 0), H, sn.tls_context(self.keys, True))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        spec = {"name": "r", "agent": f"https://127.0.0.1:{srv.server_address[1]}", "host": "127.0.0.1"}
        return st.Node(spec, sn.tls_context(self.keys, False))

    def test_a_pc_that_stops_answering_leaves_its_pairs_untested(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            free = s.getsockname()[1]
        rounds = []
        links = pc.check_links([self.node("a"), self.node("b"), self.node("c", free)],
                               on_round=lambda done, total, so_far: rounds.append((done, total, len(so_far))))
        self.assertEqual(sum("error" in e for e in links), 2)
        self.assertEqual(sum("mbit" in e for e in links), 1)
        self.assertEqual(rounds, [(1, 3, 1), (2, 3, 2), (3, 3, 3)])
        for e in links:
            if "error" in e:
                self.assertEqual(e["error"], "refused")
                self.assertNotRegex(e["error"], rf"\d\.\d|{free}")


class ResultsTest(unittest.TestCase):
    def test_a_pair_that_raises_is_saved_as_an_error(self):
        nodes = [types.SimpleNamespace(id=i) for i in "abc"]

        def test_pair(a, b):
            if b.id == "c":
                raise ValueError("Expecting value: line 1 column 1 (char 0)")
            return {"a": a.id, "b": b.id, "mbit": {}}

        with mock.patch.object(pc, "test_pair", test_pair):
            links = pc.check_links(nodes)
        self.assertEqual(sorted((e["a"], e["b"], e.get("error")) for e in links),
                         [("a", "b", None), ("a", "c", "bad answer"), ("b", "c", "bad answer")])
        self.assertEqual([pc.reason(x) for x in ("HTTP 404: nope", "https://192.0.2.1:7840: <urlopen error timed out>",
                                                 "Remote end closed connection without response", "odd",
                                                 "HTTP Error 403: Forbidden")],
                         ["HTTP 404", "timed out", "connection closed", "failed", "HTTP 403"])

    def test_a_pc_that_dies_after_its_pings_is_asked_no_more(self):
        asked = []

        def call(path, body, timeout):
            asked.append(body)
            return {"ok": True, "ping_ms": [1.0]} if "pings" in body else {"ok": False, "error": "timed out"}

        a, b = (types.SimpleNamespace(id=i, agent=f"https://{i}", call=call) for i in "ab")
        e = pc.test_pair(a, b, pings=1)
        self.assertEqual(len(asked), 3)
        self.assertEqual(e["mbit"], {"1": [None, None], "8": [None, None], "32": [None, None]})
        self.assertNotIn("bursts", e)
        self.assertNotIn("both_mbit", e)

    def test_an_agent_without_cpu_and_drive_still_gets_an_entry(self):
        e = pc.pc_entry({"host": "x", "system": "s", "gpus": [], "ram": {"total_mib": 8}}, 100)
        self.assertIsNone(e["info"]["cpu"])
        shared = pc.pc_entry({"gpus": [{"name": "a", "vram_mib": 7, "shared": True}, {"name": "b", "shared": False}]}, 1)
        self.assertEqual(shared["info"]["gpus"], [{"index": 0, "name": "a", "vram_mib": 7, "shared": True},
                                                  {"index": 1, "name": "b", "vram_mib": None}])
        self.assertIsNone(e["info"]["drive"])
        self.assertNotIn("x", str(e))

    def test_a_card_fact_that_is_not_a_number_is_dropped(self):
        e = pc.pc_entry({"gpus": [{"name": "a", "sms": float("nan"), "cuda": True, "max_clock_mhz": "fast",
                                   "pcie_gen": float("inf"), "pcie_width": "16"}]}, 1)
        self.assertEqual(e["info"]["gpus"], [{"index": 0, "name": "a", "vram_mib": None, "pcie_width": "16"}])

    def test_each_card_keeps_its_number_speed_and_slot(self):
        card = {"name": "RTX 3070", "vram_mib": 8192, "free_mib": 8000, "used_mib": 192, "pcie_gen": "4",
                "pcie_width": "4", "pcie_width_max": "16", "max_clock_mhz": 2100, "cuda": 1, "sms": 46,
                "link_gbps": 6.2, "link_at": 1000, "other": 1}
        e = pc.pc_entry({"gpus": [{"name": "RTX 3080", "link_gbps": None}, card],
                         "limit": {"vram_mib": None, "ram_mib": None, "cards": [1, "2"]}}, 1)
        self.assertEqual(e["info"]["gpus"][1], {"index": 1, "name": "RTX 3070", "vram_mib": 8192, "cuda": 1, "sms": 46,
                                                "max_clock_mhz": 2100, "pcie_gen": "4", "pcie_width": "4",
                                                "pcie_width_max": "16", "link_gbps": 6.2, "link_at": 1000})
        self.assertNotIn("link_gbps", e["info"]["gpus"][0])
        self.assertEqual(e["info"]["limit"], {"vram_mib": None, "ram_mib": None, "cards": [1]})

    def test_the_idle_reading_is_kept_by_shape(self):
        idle = {"free_mib": [4915, None], "available_mib": 19456, "at": 1764201600.5}
        self.assertEqual(pc.pc_entry({"idle": idle}, 1)["info"]["idle"], idle)
        bad = pc.pc_entry({"idle": {"free_mib": ["8", True], "available_mib": -1, "at": "now"}}, 1)["info"]["idle"]
        self.assertEqual(bad, {"free_mib": [None, None], "available_mib": None, "at": None})
        self.assertEqual([pc.pc_entry({"idle": x}, 1)["info"]["idle"] for x in ({}, [1], None)], [None] * 3)
        self.assertEqual(pc.pc_entry({"idle": {"free_mib": 5}}, 1)["info"]["idle"]["free_mib"], [])

    def test_results_survive_a_write_and_a_bad_file_reads_as_empty(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d, "check.json")
            pc.write_results(p, {"v": 1, "pcs": {}, "links": [{"a": "1", "b": "2"}]})
            self.assertEqual(pc.read_results(p)["links"][0]["a"], "1")
            p.write_text("{half")
            self.assertEqual(pc.read_results(p), {"v": 1, "pcs": {}, "links": []})
            p.write_text('{"v": 2, "pcs": {}, "links": []}')
            self.assertEqual(pc.read_results(p)["v"], 1)
            self.assertEqual(pc.read_results(Path(d, "none.json")), {"v": 1, "pcs": {}, "links": []})
            self.assertEqual([x.name for x in Path(d).iterdir()], ["check.json"])
            held = [PermissionError("in use")] * 2
            real = pc.os.replace

            def replace(a, b):
                if held:
                    raise held.pop()
                real(a, b)

            with mock.patch.object(pc.os, "replace", replace), mock.patch.object(pc.time, "sleep"):
                pc.write_results(p, {"v": 1, "pcs": {"x": {}}, "links": []})
                self.assertIn("x", pc.read_results(p)["pcs"])
                held[:] = [PermissionError("in use")] * pc.REPLACE_TRIES
                with self.assertRaisesRegex(PermissionError, "held open"):
                    pc.write_results(p, {"v": 1, "pcs": {}, "links": []})
            self.assertEqual([x.name for x in Path(d).iterdir()], ["check.json"])

    def test_a_failed_write_leaves_no_temporary_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d, "check.json")
            with self.assertRaises(TypeError):
                pc.write_results(p, {"v": 1, "pcs": {}, "links": [object()]})
            with mock.patch.object(pc.os, "replace", side_effect=OSError("disk full")), self.assertRaises(OSError):
                pc.write_results(p, {"v": 1, "pcs": {}, "links": []})
            self.assertEqual(list(Path(d).iterdir()), [])

    @unittest.skipIf(sys.platform == "win32", "Windows has no owner and group modes")
    def test_the_results_file_gets_the_mode_a_plain_open_gives(self):
        with tempfile.TemporaryDirectory() as d:
            old = os.umask(0o022)
            try:
                pc.write_results(Path(d, "check.json"), {"v": 1, "pcs": {}, "links": []})
            finally:
                os.umask(old)
            self.assertEqual(Path(d, "check.json").stat().st_mode & 0o777, 0o644)

    def test_when_a_result_needs_a_new_test(self):
        now = 1_000_000
        self.assertEqual(pc.stale(None, now), "never")
        self.assertEqual(pc.stale({"at": now - 8 * 86400}, now), "age")
        self.assertEqual(pc.stale({"at": now, "kind": "relayed"}, now, {"kind": "direct"}), "kind")
        self.assertEqual(pc.stale({"at": now, "info": {"gpus": [{"name": "A"}]}}, now, {"gpus": [{"name": "B"}]}),
                         "hardware")
        self.assertIsNone(pc.stale({"at": now - 86400, "kind": "lan"}, now, {"kind": "lan"}))
        self.assertEqual(pc.stale({"at": now, "error": "no ping answered"}, now), "never")
        self.assertEqual(pc.stale({"at": now + 3600}, now), "age")
        card = {"name": "A", "vram_mib": 8192}
        self.assertIsNone(pc.stale({"at": now, "info": {"gpus": [card]}}, now, {"gpus": [{**card, "shared": True}]}))
        self.assertEqual(pc.stale({"at": now, "info": {"gpus": [card]}}, now, {"gpus": [{**card, "vram_mib": 4096}]}),
                         "hardware")


if __name__ == "__main__":
    unittest.main()
