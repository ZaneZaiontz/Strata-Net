"""The Monitor's Pools card (serve/stages.py): the main process's log, a worker's log, and the node agent's answers
- with tools/stage_node.py's own HTTPS handler in this process (no GPU, no engine, no network beyond 127.0.0.1).
The keys are made with the openssl command, as `strata --stage-keygen` makes them (tools/test_stage_node.py's
make_keys; the tests that ask an agent are skipped without it).

    python -m unittest serve.test_stages
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import ssl
import sys
import tempfile
import threading
import time
import types
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from serve import stages
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, RemoteStageLost, Service, serve

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import stage_node as sn  # noqa: E402
from test_stage_node import OPENSSL, make_keys  # noqa: E402

# the key folders (setUpModule): this PC's (the main process's) and the worker PC's, which accept each other's
# certificate, and a stranger's, which accepts the worker PC's while the worker PC does not accept it
KEYS: dict[str, Path] = {}
_KEYDIR = None


def setUpModule():
    global _KEYDIR
    if OPENSSL is None:
        return
    _KEYDIR = tempfile.TemporaryDirectory()
    k = Path(_KEYDIR.name)
    for name in ("main", "node", "stranger"):
        KEYS[name] = make_keys(k / name, name)
    for a, b in (("main", "node"), ("node", "main"), ("node", "stranger")):
        (KEYS[b] / "peers" / f"{a}.pem").write_bytes((KEYS[a] / "cert.pem").read_bytes())


def tearDownModule():
    if _KEYDIR is not None:
        _KEYDIR.cleanup()


def main_keys() -> str:
    """This PC's key folder (STRATA_STAGE_TLS); "" without openssl (no agent is asked then)."""
    return str(KEYS["main"]) if KEYS else ""


STARTED = "[strata] 2026-10-16 09:00:00 engine started: strata --serve --layer-split 26 ...\n"
MAIN_RUN = ("strata generate: remote stage: this process holds layers 0-25\n"
            "strata serve: layer split: layers 0-25 (CUDA0), 26-47 (10.10.10.2:7841), the head (CUDA0), one hand-off "
            "per window\n"
            "strata serve: remote stage 10.10.10.2:7841: layers 26-47 there (prompt chunk 5888, context 131072, "
            "rows fp32; node (SHA256:3f9a0c1d2e4b5a67), TLSv1.3 TLS_AES_128_GCM_SHA256)\n")
# the same before TLS (protocol 7: rows, no certificate) and before the row formats (neither)
MAIN_CONNECT_ROWS = ("strata serve: remote stage 10.10.10.2:7841: layers 26-47 there (prompt chunk 5888, context 131072, "
                     "rows fp32)\n")
MAIN_CONNECT_PLAIN = ("strata serve: remote stage 10.10.10.2:7841: layers 26-47 there (prompt chunk 5888, context "
                      "131072)\n")
MAIN_TIMING = ("strata remote: 64 windows: mean 23.04 ms a round trip = worker 21.87 + link 1.17 (last: T=4 at 900, "
               "22.10 = 21.00 + 1.10)\n"
               "strata remote: main process between windows 25.32 ms each (64 windows: head, drafter, layers 0-K)\n")
WORKER_LOG = """strata generate: session is up (engine 0.1.44.1)
strata generate: expert cache 2345 slots, 9.14 GiB of VRAM; policy is
strata serve: stage worker: layers 26-47, no head, prompt chunk 5888, port 7841
strata stage worker: listening on 10.10.10.2:7841 (TLS 1.3: this PC is node SHA256:3f9a0c1d2e4b5a67; 2 certificates accepted)
strata stage worker: connection from 192.168.1.140
strata stage worker: main process 192.168.1.140 (main (SHA256:0b1c2d3e4f5a6b7c), TLSv1.3 TLS_AES_128_GCM_SHA256): layers 26.. here, context 131072, chunk 5888, rows fp32
strata stage worker: windows: own layers 11.08 ms each (64 windows; wait for the GPU 10.42, pool + plan 0.41, host staging 0.00)
"""
RELAY_LOG = """strata generate: session is up (engine 0.1.44.1)
strata generate: expert cache 1800 slots, 7.02 GiB of VRAM; policy is
strata serve: relay: layers 40-47 on 10.10.10.3:7841 (rows fp32; last (SHA256:5d6e7f8091a2b3c4), TLSv1.3 TLS_AES_128_GCM_SHA256)
strata serve: stage worker: layers 26-39, relaying to 10.10.10.3:7841, prompt chunk 5888, port 7841
strata stage worker: listening on 10.10.10.2:7841 (TLS 1.3: this PC is node SHA256:3f9a0c1d2e4b5a67; 3 certificates accepted)
strata stage worker: main process 192.168.1.140 (main (SHA256:0b1c2d3e4f5a6b7c), TLSv1.3 TLS_AES_128_GCM_SHA256): layers 26.. here, context 131072, chunk 5888, rows fp32
strata stage worker: windows: own layers 7.50 ms, next worker 9.25 ms each (64 windows; wait for the GPU 7.00, pool + plan 0.30, host staging 0.00)
"""
LAST_LOG = """strata generate: session is up (engine 0.1.44.1)
strata generate: expert cache 1500 slots, 5.80 GiB of VRAM; policy is
strata serve: stage worker: layers 40-47, no head, prompt chunk 5888, port 7841
strata stage worker: listening on 10.10.10.3:7841 (TLS 1.3: this PC is last SHA256:5d6e7f8091a2b3c4; 2 certificates accepted)
strata stage worker: main process 10.10.10.2 (node (SHA256:3f9a0c1d2e4b5a67), TLSv1.3 TLS_AES_128_GCM_SHA256): layers 40.. here, context 131072, chunk 5888, rows fp32
strata stage worker: windows: own layers 8.40 ms each (64 windows; wait for the GPU 8.00, pool + plan 0.30, host staging 0.00)
"""
GPU = [{"name": "NVIDIA GeForce RTX 2080 Ti", "vram_mib": 11264, "free_mib": 1100, "used_mib": 10164, "pcie_gen": "3",
        "pcie_width": "16", "pcie_width_max": "16"}]
_gpus = threading.local()


class FakeAgent:
    """tools/stage_node.py's handler on 127.0.0.1, over TLS with the worker PC's key (`keys`), with a worker log of
    our own (`log`, None: no worker started)."""

    def __init__(self, log: str | None, running: bool = True, gpus=None, keys: str = "node"):
        if not KEYS:
            raise unittest.SkipTest("no openssl command to make the keys")
        self.dir = tempfile.TemporaryDirectory()
        d = KEYS[keys]
        cfg = {"bind": "127.0.0.1", "log_dir": self.dir.name, "_tls": d, "_server_ctx": sn.tls_context(d, True),
               "_client_ctx": sn.tls_context(d, False)}
        self.workers = sn.Workers(cfg)
        self.running = running
        self.workers.running = lambda: [7841] if self.running else []
        self.workers.reap = lambda: None
        self.set_log(log)
        self.gpus = GPU if gpus is None else gpus
        self.live = True
        # each agent its own GPUs: the module's gpu_info answers what the request's own handler set (one thread each)
        self.patch = mock.patch.multiple(sn, gpu_info=lambda: _gpus.value, meters=lambda: (
            mock.Mock(cpu=lambda: 12.5), [mock.Mock(read=lambda g=g: g) for g in _gpus.value],
            [False] * len(_gpus.value)))
        self.patch.start()
        agent = self

        class Handler(sn.make_handler(cfg, self.workers, sn.Store(cfg))):
            def log_message(self, *a):                              # no request lines on stderr
                pass

            def do_GET(self):
                _gpus.value = agent.gpus
                if self.path == "/live" and not agent.live:
                    self.reply(404, {"ok": False, "error": "unknown path"})
                    return
                super().do_GET()
        self.httpd = sn.TlsServer(("127.0.0.1", 0), Handler, cfg["_server_ctx"])
        self.url = f"https://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def set_log(self, text: str | None) -> None:
        p = self.workers.log_path(7841)
        if text is None:
            p.unlink(missing_ok=True)
        else:
            p.write_text(text, encoding="utf-8")

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.patch.stop()
        self.dir.cleanup()


class FakeProc:
    def __init__(self, rc=None):
        self.rc = rc

    def poll(self):
        return self.rc


class RemoteEngine(MockEngine):
    """A StrataEngine's face as serve/stages.py reads it: its spawn (args, env), its log, alive or not."""

    def __init__(self, tok, log_path: str, args=None, env=None):
        super().__init__(tok, "Hello.")
        args = args or ["--layer-split", "26", "--split-device", "0", "--remote-stage", "10.10.10.2:7841"]
        self.spawn = ("strata", args, None, log_path, {"STRATA_STAGE_TLS": main_keys()} if env is None else env,
                      False, None)
        self.log_path, self.log_start = log_path, 0
        self.running, self.unloaded, self.proc = True, False, FakeProc()
        self.ready_at = 1_000_000.0

    def alive(self):
        return self.running


def wait_agents(mon: stages.StageMonitor, timeout=10.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        with mon.lock:
            if not mon.busy:
                return
        time.sleep(0.02)
    raise AssertionError("the agents' thread did not finish")


TAILSCALE_STATUS = json.dumps({"Self": {"HostName": "main-pc", "TailscaleIPs": ["100.100.0.1"]}, "Peer": {
    "nodekey:aa": {"HostName": "worker-a", "TailscaleIPs": ["100.100.0.2", "fd7a:115c:a1e0::2"], "CurAddr": "", "Relay": "fra"},
    "nodekey:bb": {"HostName": "worker-b", "TailscaleIPs": ["100.100.0.3"], "CurAddr": "198.51.100.7:41641", "Relay": "fra"},
    "nodekey:cc": {"HostName": "worker-c", "TailscaleIPs": ["100.100.0.4"]}}})


class TailnetTest(unittest.TestCase):
    """The tailnet code in tools/stage_node.py, as serve/stages.py loads it."""

    sn = stages.stage_node()

    def test_links(self):
        links = self.sn.tailnet_links(TAILSCALE_STATUS)
        self.assertEqual(links["100.100.0.2"], {"kind": "relayed", "region": "fra"})
        self.assertEqual(links["fd7a:115c:a1e0::2"], {"kind": "relayed", "region": "fra"})
        self.assertEqual(links["100.100.0.3"], {"kind": "direct"})
        self.assertEqual(links["100.100.0.4"], {"kind": "relayed", "region": None})
        self.assertNotIn("100.100.0.1", links)

    def test_no_answer(self):
        for text in (None, "", "not json", "[]", '{"Peer": []}', '{"Peer": {"x": 3}}'):
            self.assertEqual(self.sn.tailnet_links(text), {}, text)

    def test_read_tailnet(self):
        status = json.dumps({"Peer": {"k": {"HostName": "東京-pc", "TailscaleIPs": ["100.100.0.5"]}}}, ensure_ascii=False)
        sn = self.sn
        done = sn.subprocess.CompletedProcess([], 0, stdout=status.encode("utf-8") + bytes([0xFF]))
        with mock.patch.object(sn.shutil, "which", return_value="tailscale"), \
                mock.patch.object(sn.subprocess, "run", return_value=done) as run:
            text = sn.read_tailnet()
        self.assertIn("東京-pc", text)
        self.assertEqual(run.call_args.kwargs["stdin"], sn.subprocess.DEVNULL)
        self.assertNotIn("text", run.call_args.kwargs)
        with mock.patch.object(sn.shutil, "which", return_value=None), mock.patch.object(sn.subprocess, "run") as run:
            self.assertIsNone(sn.read_tailnet())
        run.assert_not_called()

    def test_on_tailnet(self):
        self.assertEqual([self.sn.on_tailnet(h) for h in ("100.64.0.1", "100.127.255.254", "100.128.0.1", "192.0.2.1",
                                                       "worker-a", "fe80::1")], [True, True, False, False, False, False])


def view_now(mon: stages.StageMonitor, engine) -> dict:
    """A view after the agents were asked once (the first call asks, on a thread)."""
    mon.asked_at = 0.0
    mon.view(engine, ask=True)
    wait_agents(mon)
    return mon.view(engine)


class LogCase(unittest.TestCase):
    def setUp(self):
        gates = mock.patch.dict(stages._gates, clear=True)
        gates.start()
        self.addCleanup(gates.stop)
        self.dir = tempfile.TemporaryDirectory()
        self.log = os.path.join(self.dir.name, "strata.log")
        Path(self.log).write_text("", encoding="utf-8")

    def tearDown(self):
        self.dir.cleanup()

    def append(self, text: str) -> None:
        with open(self.log, "a", encoding="utf-8") as f:
            f.write(text)


class MainLogTest(LogCase):
    def test_connect_timing_and_restarts(self):
        ml = stages.MainLog()
        self.append("older lines of an earlier server: strata serve: remote stage 1.2.3.4:1: layers 9-9 there "
                    "(prompt chunk 1, context 1)\n")
        start = os.path.getsize(self.log)
        self.append(STARTED + MAIN_RUN)
        s = ml.poll(self.log, None, start)
        self.assertEqual(s["connects"], 1)                          # the line before this run's start is not read
        self.assertTrue(s["run_connected"])
        self.assertEqual(s["connect"]["address"], "10.10.10.2:7841")
        self.assertEqual(s["connect"]["layers"], [26, 47])
        self.assertEqual((s["connect"]["chunk"], s["connect"]["context"], s["connect"]["rows"]), (5888, 131072, "fp32"))
        self.assertIsNone(s["windows"])
        self.append(MAIN_TIMING + "strata serve: rem")               # half a line: read next time
        s = ml.poll(self.log, None, start)
        self.assertEqual((s["windows"]["round_trip_ms"], s["windows"]["worker_ms"], s["windows"]["link_ms"]),
                         (23.04, 21.87, 1.17))
        self.assertEqual(s["gap_ms"], 25.32)
        # the engine ended and was started again: a new run that connects is a reconnect
        self.append("ote stage: checkpoint 3 at 900 tokens saved on the worker\n")
        start2 = os.path.getsize(self.log)
        self.append(STARTED)
        s = ml.poll(self.log, None, start2)
        self.assertFalse(s["run_connected"])
        self.assertEqual(s["runs"], 2)
        self.assertIsNone(s["windows"])                             # the earlier link's round trips are gone
        self.append(MAIN_RUN.replace("rows fp32", "rows bf16"))
        s = ml.poll(self.log, None, start2)
        self.assertEqual(s["connects"], 2)
        self.assertEqual(s["connect"]["rows"], "bf16")
        self.assertTrue(s["run_connected"])
        # the remote stage before TLS (the rows, no certificate) and before main-next (no rows in the line)
        self.append(STARTED + MAIN_CONNECT_ROWS)
        s = ml.poll(self.log, None, start2)
        self.assertEqual((s["connects"], s["connect"]["rows"], s["connect"]["layers"]), (3, "fp32", [26, 47]))
        self.append(STARTED + MAIN_CONNECT_PLAIN)
        s = ml.poll(self.log, None, start2)
        self.assertEqual((s["connects"], s["connect"]["rows"], s["connect"]["layers"]), (4, None, [26, 47]))

    def test_a_main_on_two_cards_counts_each_chunk_as_its_slowest_card(self):
        """A main PC on an RTX 3070 (layers 0-11) and an RTX 3080 (12-29), the real chunk lines of the hardware run of
        2026-12-18 (fixtures/two_cards_prefill.json): each chunk counts as its slower card, and each prompt's first
        chunk adds the RTX 3070's own time once.  Put in place of the last card's time alone in that run's estimates
        (4.33 s measured, 3.26 estimated at 4K; 13.79 and 12.56 at 30K), they come to 4.23 s and 14.31 s, both within
        6% of what was measured."""
        fixture = Path(__file__).parent / "fixtures" / "two_cards_prefill.json"
        lines = json.loads(fixture.read_text(encoding="utf-8"))["log"]

        def taken(kept) -> dict:
            ml = stages.MainLog()
            for i, line in enumerate(x for x in lines if kept(x)):
                ml.event(line, i, 0.0)
            return ml.take()
        both, last = taken(lambda x: True), taken(lambda x: "CUDA" not in x.split(",")[0])
        self.assertEqual((both["main_chunks"]["n"], both["first"]["n"], last["first"]), (151, 17, None))
        a, b = stages.MainLog.fit(both["main_chunks"])
        fa, fb = stages.MainLog.fit(both["first"])
        oa, ob = stages.MainLog.fit(last["main_chunks"])
        for chunks, measured, estimated, got in (([2944, 835], 4.33, 3.26, 4.23),
                                                 ([2944] * 10 + [672], 13.79, 12.56, 14.31)):
            main = sum(a + b * x for x in chunks) + fa + fb * chunks[0] - sum(oa + ob * x for x in chunks)
            now = estimated + main / 1000
            self.assertEqual(round(now, 2), got)
            self.assertLess(abs(now - measured), measured * 0.06, chunks)

    def test_timing_lines_of_a_real_run(self):
        """The pool run of 2026-11-27 (fixtures/pool_run_2.json, its timing lines with the numbers only): the worker's
        line through the 43 per-window samples of decode windows (--spec 4: T up to 4; the two short-prompt windows of
        6 rows left out), 3.40 + 0.816 ms a row, and each PC's prompt chunk fit over 19 lines, the cold first chunk of
        each left out.  An engine start clears them, and a take() hands each line over once."""
        run = json.loads((Path(__file__).parent / "fixtures" / "pool_run_2.json").read_text(encoding="utf-8"))
        self.append("\n".join(run["log"]) + "\n")
        ml = stages.MainLog()
        ml.max_t = 4
        ml.poll(self.log, None, 0)
        t = ml.take()
        fits = [(t[k]["n"], *(round(v, 4) for v in ml.fit(t[k]))) for k in ("samples", "main_chunks", "worker_chunks")]
        self.assertEqual(fits, [(43, 3.3986, 0.8159), (19, 477.3151, 0.2452), (19, 177.5206, 0.1053)])
        self.assertEqual((t["samples"]["lo"], t["samples"]["hi"], t["main_chunks"]["lo"], t["main_chunks"]["hi"]),
                         (1, 4, 92, 2944))
        self.assertEqual((t["deepest"], t["short_chunks"], t["skipped"], t["first"]), (29440, 0, False, None))
        self.assertEqual(ml.take(), ml.no_timing())
        cold = run["log"][1].replace("T=92", "T=60")
        self.append(run["log"][2] + "\n" + STARTED + cold + "\n" + run["log"][2] + "\n")
        ml.poll(self.log, None, 0)
        self.assertEqual(ml.take(), {**ml.no_timing(), "short_chunks": 1})

    def test_waiting_relink_and_errors(self):
        ml = stages.MainLog()
        self.append(STARTED + "strata serve: remote stage: waiting for the worker at 10.10.10.2:7841 (remote stage: "
                    "cannot connect to 10.10.10.2:7841: connection refused), up to 120 s (STRATA_REMOTE_CONNECT_S)\n")
        s = ml.poll(self.log, None, 0)
        self.assertEqual(s["waiting"]["address"], "10.10.10.2:7841")
        self.assertFalse(s["run_connected"])
        self.append(MAIN_RUN)
        s = ml.poll(self.log, None, 0)
        self.assertIsNone(s["waiting"])
        self.append("strata serve: remote stage: the link to 10.10.10.2:7841 was lost (remote stage: the peer closed "
                    "the connection): connected again\n")
        s = ml.poll(self.log, None, 0)
        self.assertEqual((s["connects"], s["relinks"]), (1, 1))
        self.assertTrue(s["connect"]["relinked"])
        self.assertEqual(s["error"]["text"], "remote stage: the peer closed the connection")
        self.append(STARTED + "strata serve: remote stage: cannot connect to 10.10.10.2:7841: Connection refused\n")
        s = ml.poll(self.log, None, 0)
        self.assertFalse(s["run_connected"])
        self.assertEqual(s["error"]["text"], "remote stage: cannot connect to 10.10.10.2:7841: Connection refused")
        # a start that waited and gave up: not waiting any more
        self.append(STARTED + "strata serve: remote stage: waiting for the worker at 10.10.10.2:7841 (x), up to 120 s "
                    "(STRATA_REMOTE_CONNECT_S)\nstrata serve: remote stage: cannot connect to 10.10.10.2:7841: timed "
                    "out\n")
        self.assertIsNone(ml.poll(self.log, None, 0)["waiting"])
        # the hello's check of the two sides, as the start prints it
        self.append("strata serve: remote stage: the two sides differ: kv type 1 here, 2 there\n")
        self.assertEqual(ml.poll(self.log, None, 0)["error"]["text"],
                         "remote stage: the two sides differ: kv type 1 here, 2 there")
        self.append("strata serve: remote stage: cannot connect to 10.10.10.2:7841: Connection refused\n")
        # informational remote-stage lines are not errors
        self.append("strata serve: remote stage: continuing the live session at 900 tokens\n"
                    "strata serve: remote stage: checkpoint 3 at 900 tokens saved on the worker\n")
        self.assertEqual(ml.poll(self.log, None, 0)["error"]["text"],
                         "remote stage: cannot connect to 10.10.10.2:7841: Connection refused")


    def test_which_lines_are_errors(self):
        """Each remote-stage line of the engine (src/program/generate.cpp, main-next 3db1c468) as it prints it: the
        ones that say how it goes leave a made link as it is; the link's errors (engine/src/net/stage_link.cpp) end it."""
        info = ["strata serve: remote stage: checkpoint 3 at 900 tokens saved on the worker",
                "strata serve: remote stage: checkpoint 3 at 900 tokens restored on both sides",
                "strata serve: remote stage: continuing the live session at 900 tokens",
                "strata serve: remote stage: the worker's hello predates the K/V element check: --kv must match by "
                "hand",
                # an earlier build of the K/V check (f6426fe1)
                "strata serve: remote stage: the K/V type is not checked (the worker's hello does not carry it: an "
                "earlier build); --kv must match by hand",
                "strata serve: remote stage: the worker holds no session or checkpoint after connecting again: dropped "
                "the live session and 2 checkpoints, reading the prompt from token 0",
                "strata serve: remote stage: the worker holds no checkpoint after connecting again: reading the prompt "
                "from token 0"]
        for line in info:
            ml = stages.MainLog()
            Path(self.log).write_text(STARTED + MAIN_RUN + line + "\n", encoding="utf-8")
            s = ml.poll(self.log, None, 0)
            self.assertEqual((s["error"], s["run_connected"]), (None, True), line)
        errors = ["remote stage: cannot connect to 10.10.10.2:7841: Connection refused",
                  "remote stage: cannot resolve pc-b:7841: Name or service not known",
                  "remote stage: expected HOST:PORT, got \"pc-b\"",
                  "remote stage: the sockets did not start (WSAStartup)",
                  "remote stage: not connected",
                  "remote stage: receive failed: timed out (no reply to the hello)",
                  "remote stage: send failed: Broken pipe",
                  "remote stage: the link failed earlier",
                  "remote stage: the peer closed the connection",
                  "remote stage: the two sides differ (K/V type --kv int8/f16)",
                  "remote stage: the wait was cancelled",
                  "remote stage: the worker refused: TLS: the peer does not accept this PC's certificate",
                  "remote stage: refused the worker at 10.10.10.2:7841: its certificate node (SHA256:3f9a0c1d2e4b5a67) "
                  "is not this PC's nor in its peers/ folder",
                  "remote stage: no TLS credentials for the link (STRATA_STAGE_TLS; docs/REMOTE_STAGE.md)",
                  "remote stage: the worker was started without --vision (its layers need the image positions too)",
                  "remote stage: unexpected reply to hello (type 3, 12 bytes)",
                  "remote stage: bad message magic (not a Strata stage peer?)",
                  "remote stage: a window's rows are not T whole rows",
                  "remote stage: an empty position table",
                  "remote stage (worker): CUDA error: out of memory"]
        for text in errors:
            ml = stages.MainLog()
            Path(self.log).write_text(STARTED + "strata serve: " + text + "\n", encoding="utf-8")
            s = ml.poll(self.log, None, 0)
            self.assertEqual(s["error"] and s["error"]["text"], text)
        # the key folder's errors stop the start before the model loads ("strata generate: "); that prefix's other
        # lines say how the start goes
        start_errors = ["remote stage: no credentials folder (STRATA_STAGE_TLS): make one on each PC with `strata "
                        "--stage-keygen DIR`",
                        "remote stage: cannot read D:\\keys\\key.pem: No such file or directory",
                        "remote stage: TLS: key.pem and cert.pem do not belong together: key values mismatch",
                        "remote stage: this build has no TLS (it was built without OpenSSL 1.1.1 or later); the remote "
                        "stage needs it"]
        for text in start_errors:
            ml = stages.MainLog()                         # the first look's scan
            Path(self.log).write_text(STARTED + "strata generate: " + text + "\n", encoding="utf-8")
            s = ml.poll(self.log, None, 0)
            self.assertEqual(s["error"] and s["error"]["text"], text)
            ml = stages.MainLog()                         # a line fed as it comes
            Path(self.log).write_text(STARTED, encoding="utf-8")
            ml.poll(self.log, None, 0)
            self.append("strata generate: " + text + "\n")
            s = ml.poll(self.log, None, 0)
            self.assertEqual(s["error"] and s["error"]["text"], text)
        start_info = ["strata generate: remote stage: this process holds layers 0-19, the worker 20-39",
                      "strata generate: remote stage: conversation checkpoints are off, every prompt is read from "
                      "token 0",
                      "strata generate: remote stage: no PLE here (layer 1 runs in the main process)",
                      "strata generate: remote stage: CUDA0 loads the dense weights of layers 20-39 only",
                      # (no such line today: under "strata generate: " only the key folder's errors count, not the
                      # link's, whatever a later start line says)
                      "strata generate: remote stage: cannot connect to 10.10.10.2:7841 is retried at the first request"]
        for line in start_info:
            ml = stages.MainLog()
            Path(self.log).write_text(STARTED + line + "\n", encoding="utf-8")
            s = ml.poll(self.log, None, 0)
            self.assertIsNone(s["error"], line)
        # every error text engine/src/net/stage_link.cpp has, as its literal starts
        src = Path(__file__).resolve().parents[2] / "engine" / "src" / "net" / "stage_link.cpp"
        if not src.exists():
            self.skipTest("no engine source here")
        literals = set(re.findall(r'"(remote stage(?: \(worker\))?: [^"\\]*)', src.read_text(encoding="utf-8")))
        self.assertGreater(len(literals), 15)
        for lit in literals:
            self.assertTrue(stages.MainLog.ERROR.search("strata serve: " + lit + "x"), lit)

    def test_from_the_first_start_and_a_long_log(self):
        """Restarts before the first look count (read from this server's first start), and a log too long to read
        on still gives the current run's link (its start's lines, then the end)."""
        ml = stages.MainLog()
        self.append(STARTED + MAIN_RUN)
        start2 = os.path.getsize(self.log)
        self.append(STARTED + MAIN_RUN)
        s = ml.poll(self.log, 0, start2)
        self.assertEqual((s["connects"], s["runs"]), (2, 2))
        filler = "strata serve: request done: some line of the engine's own\n" * 200
        start3 = os.path.getsize(self.log)
        self.append(filler + STARTED + MAIN_RUN.replace("26-47 there", "26-40 there") + filler * 5 + MAIN_TIMING)
        start3 += len(filler.encode()) + filler.count("\n") * (os.linesep == "\r\n")   # where the run's line begins
        with mock.patch.object(stages, "READ_MAX", 4096), mock.patch.object(stages, "HEAD_MAX", 2048):
            s = ml.poll(self.log, 0, start3)
        self.assertEqual((s["connects"], s["runs"], s["connect"]["layers"]), (3, 3, [26, 40]))
        self.assertTrue(s["run_connected"])
        self.assertEqual(s["windows"]["round_trip_ms"], 23.04)
        self.append("strata remote: main process between windows 30.00 ms each (64 windows: ...)\n")
        self.assertEqual(ml.poll(self.log, 0, start3)["gap_ms"], 30.0)   # read on as usual afterwards

    def test_a_long_log_counts_what_it_skips(self):
        """The parts of a log too long to read still count their starts, connects and relinks (Reconnects)."""
        ml = stages.MainLog()
        filler = "strata serve: request done: some line of the engine's own\n" * 200
        relink = ("strata serve: remote stage: the link to 10.10.10.2:7841 was lost (remote stage: the peer closed the "
                  "connection): connected again\n")
        self.append(STARTED + MAIN_RUN + filler + relink + filler)          # an earlier run, not read
        start = os.path.getsize(self.log)
        self.append(STARTED + MAIN_RUN + filler + relink + filler * 5 + MAIN_TIMING)   # its relink: after the head
        with mock.patch.object(stages, "READ_MAX", 4096), mock.patch.object(stages, "HEAD_MAX", 2048):
            s = ml.poll(self.log, 0, start)
        self.assertEqual((s["runs"], s["connects"], s["relinks"]), (2, 2, 2))
        self.assertEqual((s["run_pos"], s["link"]["pos"] > start, s["windows"]["n"]), (start, True, 64))

    def test_a_scan_in_parts(self):
        """At most SCAN_MAX scanned per look: the counts are provisional ("behind") until the scan is through."""
        ml = stages.MainLog()
        relink = ("strata serve: remote stage: the link to 10.10.10.2:7841 was lost (remote stage: the peer closed the "
                  "connection): connected again\n")
        filler = "strata serve: request done: some line of the engine's own\n" * 100
        self.append(STARTED + MAIN_RUN + (filler + relink) * 20 + filler * 3)
        looks = []
        small = {"READ_MAX": 4096, "SCAN_MAX": 32768, "HEAD_MAX": 2048}
        with mock.patch.multiple(stages, **small):
            for _ in range(20):
                s = ml.poll(self.log, None, 0)
                looks.append(s["behind"])
                if not s["behind"]:
                    break
        self.assertGreater(len(looks), 3)
        self.assertEqual(looks, sorted(looks, reverse=True))        # less behind at each look
        self.assertEqual((s["connects"], s["relinks"], s["link"]["pos"] > 0), (1, 20, True))
        self.assertEqual(s["error"]["text"], "remote stage: the peer closed the connection")
        mon = stages.StageMonitor()
        with mock.patch.multiple(stages, **small):
            v = mon.view(RemoteEngine(ByteTokenizer(), self.log))
            self.assertTrue(v["provisional"])
            while v["provisional"]:
                v = mon.view(RemoteEngine(ByteTokenizer(), self.log))
        self.assertEqual(v["workers"][0]["reconnects"], 20)

    def test_a_start_after_a_line_that_never_ended(self):
        """The engine before died mid-line: the next start's line begins there, after no line end.  Read from there,
        scanned up to it (no stop short of it at every look) or read line by line."""
        filler = b"strata serve: request done: some line of the engine's own\n" * 100
        with open(self.log, "ab") as f:
            f.write((STARTED + MAIN_RUN).encode() + filler + b"strata generate: loading 45%")
        start = os.path.getsize(self.log)
        with open(self.log, "ab") as f:
            f.write((STARTED + MAIN_RUN.replace("26-47 there", "26-40 there")).encode() + filler * 3)
        for small in ({"READ_MAX": 4096, "SCAN_MAX": 32768, "HEAD_MAX": 2048}, {"READ_MAX": stages.READ_MAX}):
            ml = stages.MainLog()
            with mock.patch.multiple(stages, **small):
                for _ in range(5):
                    s = ml.poll(self.log, 0, start)
            self.assertEqual((s["behind"], s["runs"], s["connects"], s["run_pos"], s["connect"]["layers"]),
                             (0, 2, 2, start, [26, 40]), small)
            self.assertEqual(ml.pos, os.path.getsize(self.log))

    def test_a_scanned_start_begins_its_line(self):
        """A scanned part takes a start where a line is read as one: a line that begins "[strata]"."""
        filler = "strata serve: request done: some line of the engine's own\n" * 100
        self.append(filler * 2 + STARTED + MAIN_RUN + filler + "strata serve: request done: a prompt that says "
                    "\"[strata] x engine started: y\"\n" + filler * 5)
        ml = stages.MainLog()
        with mock.patch.object(stages, "READ_MAX", 4096), mock.patch.object(stages, "HEAD_MAX", 2048):
            s = ml.poll(self.log, None, 0)
        self.assertEqual((s["runs"], s["run_pos"], s["run_connected"]),
                         (1, Path(self.log).read_bytes().index(b"[strata]"), True))

    def test_a_scanned_part_s_last_error(self):
        """A scanned part's error is its last line ERROR takes (not a later remote stage line that is not one)."""
        filler = "strata serve: request done: some line of the engine's own\n" * 100
        refused = "strata serve: remote stage: cannot connect to 10.10.10.2:7841: refused ({})\n"
        self.append(STARTED + filler * 2 + refused.format(1) + filler + refused.format(2) +
                    "strata serve: remote stage: checkpoint 3 at 900 tokens saved on the worker\n" + filler * 5)
        ml = stages.MainLog()
        with mock.patch.object(stages, "READ_MAX", 4096), mock.patch.object(stages, "HEAD_MAX", 2048):
            s = ml.poll(self.log, None, 0)
        self.assertEqual((s["error"]["text"], s["error"]["pos"]),
                         ("remote stage: cannot connect to 10.10.10.2:7841: refused (2)",
                          Path(self.log).read_bytes().index(b"strata serve: remote stage: cannot connect to "
                                                            b"10.10.10.2:7841: refused (2)")))


class WorkerLogTest(unittest.TestCase):
    def test_worker_and_relay(self):
        f = stages.WorkerLog.parse(WORKER_LOG.splitlines())
        self.assertEqual(f["version"], "0.1.44.1")
        self.assertEqual((f["cache_slots"], f["cache_gib"]), (2345, 9.14))
        self.assertEqual((f["layers"], f["next"]), ([26, 47], None))
        self.assertEqual((f["own_ms"], f["next_ms"]), (11.08, None))
        self.assertEqual(f["peer"], "192.168.1.140")              # the address, not its certificate
        self.assertEqual(stages.WorkerLog.parse(["strata stage worker: main process 192.168.1.140: layers 26.. here, "
                                                 "context 131072, chunk 5888, rows fp32"])["peer"], "192.168.1.140")
        f = stages.WorkerLog.parse(["strata stage worker: 192.168.1.140 disconnected: remote stage: the peer closed "
                                    "the connection"], f)
        self.assertIsNone(f["peer"])
        self.assertEqual(f["version"], "0.1.44.1")                   # kept from the earlier lines
        r = stages.WorkerLog.parse(RELAY_LOG.splitlines())
        self.assertEqual((r["layers"], r["next"], r["next_layers"], r["next_ok"]),
                         ([26, 39], "10.10.10.3:7841", [40, 47], True))
        self.assertEqual((r["own_ms"], r["next_ms"]), (7.5, 9.25))
        r = stages.WorkerLog.parse(["strata serve: relay: remote stage: cannot connect to 10.10.10.3:7841: refused"], r)
        self.assertEqual((r["next_ok"], r["next_error"]), (False, "remote stage: cannot connect to 10.10.10.3:7841: refused"))
        r = stages.WorkerLog.parse(["strata serve: relay: layers 40-47 on 10.10.10.3:7841"], r)
        self.assertTrue(r["next_ok"])                               # linked again at the next reset
        # the next worker failed in a window: the relay's main connection ends with the error naming it
        r = stages.WorkerLog.parse(["strata stage worker: 192.168.1.140 disconnected: remote stage: cannot connect to "
                                    "10.10.10.3:7841: timed out"], r)
        self.assertFalse(r["next_ok"])
        r = stages.WorkerLog.parse(["strata stage worker: 192.168.1.140 disconnected: remote stage: the peer closed "
                                    "the connection"], {**r, "next_ok": True})
        self.assertTrue(r["next_ok"])                               # the main process went: not the next worker

    def test_args(self):
        self.assertEqual(stages.remote_args(["--layer-split", "26", "--remote-stage", "h:1"]), ("h:1", 26))
        self.assertEqual(stages.remote_args(["--layer-split", "26"]), (None, 26))
        self.assertEqual(stages.remote_args(["--layer-split", "12,26", "--remote-stage", "h:1"]), ("h:1", 26))
        self.assertEqual(stages.host_of("[fe80::1]:7841"), "fe80::1")
        self.assertEqual(stages.port_of("10.0.0.2:7841"), 7841)


class MonitorTest(LogCase):
    def setUp(self):
        super().setUp()
        self.tok = ByteTokenizer()
        self.agents = []

    def tearDown(self):
        for a in reversed(self.agents):
            a.close()
        super().tearDown()

    def agent(self, *a, **kw) -> FakeAgent:
        x = FakeAgent(*a, **kw)
        self.agents.append(x)
        return x

    def stage_err(self, e, text: str) -> None:
        """The engine's `ERR remote stage...` as the server's pump takes it: after the log's lines so far."""
        e.stage_err = (text, time.time(), os.path.getsize(self.log))

    def test_no_remote_stage(self):
        mon = stages.StageMonitor()
        self.assertIsNone(mon.view(MockEngine(self.tok, "x")))
        e = RemoteEngine(self.tok, self.log, args=["--layer-split", "26", "--split-device", "0"])
        self.assertIsNone(mon.view(e, ask=True))
        self.assertEqual(mon.agents, {})                            # no agent is asked either

    def test_link_kind_on_the_tailnet(self):
        e = RemoteEngine(self.tok, self.log, args=["--layer-split", "26", "--remote-stage", "100.100.0.2:7841"])
        with mock.patch.object(stages.stage_node(), "read_tailnet", return_value=TAILSCALE_STATUS) as ask:
            (w,) = view_now(stages.StageMonitor(), e)["workers"]
        ask.assert_called_once()
        self.assertEqual(w["link_kind"], {"kind": "relayed", "region": "fra"})
        e = RemoteEngine(self.tok, self.log)
        with mock.patch.object(stages.stage_node(), "read_tailnet", return_value=TAILSCALE_STATUS) as ask:
            (w,) = view_now(stages.StageMonitor(), e)["workers"]
        ask.assert_not_called()
        self.assertIsNone(w["link_kind"])

    def test_one_worker(self):
        ag = self.agent(WORKER_LOG)
        self.append(STARTED + MAIN_RUN + MAIN_TIMING)
        mon = stages.StageMonitor()
        mon.agents_cfg = {"10.10.10.2:7841": ag.url}
        e = RemoteEngine(self.tok, self.log)
        v = view_now(mon, e)
        self.assertEqual(v["local_layers"], [0, 25])
        self.assertEqual(v["gap_ms"], 25.32)
        (w,) = v["workers"]
        self.assertEqual((w["state"], w["since"], w["reconnects"], w["error"]), ("connected", 1_000_000.0, 0, None))
        self.assertEqual((w["address"], w["layers"], w["relay_to"]), ("10.10.10.2:7841", [26, 47], None))
        self.assertEqual((w["round_trip_ms"], w["worker_ms"], w["link_ms"], w["own_ms"]), (23.04, 21.87, 1.17, 11.08))
        self.assertEqual(w["gpu"], {"name": "NVIDIA GeForce RTX 2080 Ti", "vram_mib": 11264, "used_mib": 10164,
                                    "util": None, "temp": None, "power": None})
        self.assertEqual((w["version"], w["cache_slots"], w["cache_gib"]), ("0.1.44.1", 2345, 9.14))
        self.assertTrue(w["agent"]["ok"])
        self.assertNotIn("PRIVATE KEY", json.dumps(v))
        # the worker process ended (the agent no longer runs it): down, though the main process has not noticed
        ag.running = False
        ag.set_log(WORKER_LOG + "strata stage worker: 192.168.1.140 disconnected: CUDA error: an illegal memory "
                                "access\n")
        w = view_now(mon, e)["workers"][0]
        self.assertEqual(w["state"], "down")
        self.assertIn("the worker process ended", w["error"]["text"])
        self.assertIn("illegal memory access", w["error"]["text"])

    def test_live_figures(self):
        """A worker row shows /live's GPU load, temperature, power, CPU load and RAM; an agent without /live keeps
        its row."""
        ag = self.agent(WORKER_LOG, gpus=[{**GPU[0], "util": 87, "temp": 64, "power": 182.5}])
        self.append(STARTED + MAIN_RUN)
        mon = stages.StageMonitor()
        mon.agents_cfg = {"10.10.10.2:7841": ag.url}
        e = RemoteEngine(self.tok, self.log)
        w = view_now(mon, e)["workers"][0]
        self.assertEqual({k: w["gpu"][k] for k in ("util", "temp", "power", "used_mib")},
                         {"util": 87, "temp": 64, "power": 182.5, "used_mib": 10164})
        self.assertEqual(w["cpu_load"], 12.5)
        self.assertGreater(w["ram"]["total_mib"], 0)
        self.assertEqual([(g["index"], g["util"]) for g in w["gpus"]], [(0, 87)])
        ag.live = False
        stages.gate_of(mon.agents["10.10.10.2:7841"].url)["at"] = 0.0
        w = view_now(mon, e)["workers"][0]
        self.assertEqual((w["state"], w["error"], w["agent"]["ok"], w["cpu_load"]), ("connected", None, True, None))
        self.assertEqual(w["gpu"], {"name": "NVIDIA GeForce RTX 2080 Ti", "vram_mib": 11264, "used_mib": 10164})
        self.assertGreater(w["ram"]["total_mib"], 0)

    def test_a_worker_on_two_cards(self):
        """A worker whose port names its cards in /info shows each of them, by nvidia-smi index, in "gpus"."""
        ag = self.agent(WORKER_LOG, gpus=[{**GPU[0], "util": 87}, {**GPU[0], "name": "NVIDIA GeForce RTX 3070", "util": 60},
                                          {**GPU[0], "name": "NVIDIA GeForce RTX 3060", "util": 0}])
        ag.workers.ports = lambda: {"7841": {"gpu": [2, 1]}}
        self.append(STARTED + MAIN_RUN)
        mon = stages.StageMonitor()
        mon.agents_cfg = {"10.10.10.2:7841": ag.url}
        w = view_now(mon, RemoteEngine(self.tok, self.log))["workers"][0]
        self.assertEqual([(g["index"], g["name"], g["util"]) for g in w["gpus"]],
                         [(2, "NVIDIA GeForce RTX 3060", 0), (1, "NVIDIA GeForce RTX 3070", 60)])
        self.assertEqual(w["gpu"]["name"], "NVIDIA GeForce RTX 3060")
        ag.workers.ports = lambda: {"7841": {"gpu": [7, True]}}
        w = view_now(mon, RemoteEngine(self.tok, self.log))["workers"][0]
        self.assertEqual([(g["index"], g["name"]) for g in w["gpus"]], [(0, "NVIDIA GeForce RTX 2080 Ti")])

    def test_agent_tail_and_restart(self):
        ag = self.agent(WORKER_LOG)
        self.append(STARTED + MAIN_RUN)
        mon = stages.StageMonitor()
        mon.agents_cfg = {"10.10.10.2:7841": ag.url}
        e = RemoteEngine(self.tok, self.log)
        view_now(mon, e)
        # many lines later the start-up lines are out of the tail: the facts read from them stay
        ag.set_log(WORKER_LOG + "strata stage worker: chunk T=5888 at 0: read in 2704 ms\n" * (stages.LOG_TAIL + 50) +
                   "strata stage worker: windows: own layers 12.50 ms each (64 windows; ...)\n")
        w = view_now(mon, e)["workers"][0]
        self.assertEqual((w["version"], w["cache_slots"], w["own_ms"]), ("0.1.44.1", 2345, 12.5))
        # the agent started a new worker (another engine, another cache): read whole again
        ag.set_log(WORKER_LOG.replace("0.1.44.1", "0.1.45").replace("2345 slots", "2000 slots"))
        w = view_now(mon, e)["workers"][0]
        self.assertEqual((w["version"], w["cache_slots"]), ("0.1.45", 2000))
        # ... also when it wrote more than a tail before the next look (its start-up lines are not in the tail)
        ag.set_log(WORKER_LOG.replace("0.1.44.1", "0.1.46").replace("2345 slots", "1900 slots").replace(
            "no head", "relaying to 10.10.10.3:7841") + "strata stage worker: chunk T=5888 at 0: read in 2704 ms\n" * 400)
        w = view_now(mon, e)["workers"][0]
        self.assertEqual((w["version"], w["cache_slots"], w["relay_to"]), ("0.1.46", 1900, "10.10.10.3:7841"))

    def test_relay_chain(self):
        a1, a2 = self.agent(RELAY_LOG), self.agent(LAST_LOG, gpus=[{**GPU[0], "name": "NVIDIA GeForce RTX 3070"}])
        self.append(STARTED + MAIN_RUN.replace("26-47 there", "26-39 there"))
        mon = stages.StageMonitor()
        mon.agents_cfg = {"10.10.10.2:7841": a1.url, "10.10.10.3:7841": a2.url}
        e = RemoteEngine(self.tok, self.log)
        view_now(mon, e)                                            # the relay's log names its next worker ...
        v = view_now(mon, e)                                        # ... whose agent is asked from then on
        w1, w2 = v["workers"]
        self.assertEqual((w1["layers"], w1["relay_to"], w1["state"]), ([26, 39], "10.10.10.3:7841", "connected"))
        self.assertEqual((w2["address"], w2["layers"], w2["state"], w2["round_trip_ms"], w2["own_ms"]),
                         ("10.10.10.3:7841", [40, 47], "connected", 9.25, 8.4))
        self.assertEqual((w1["gpu"]["name"], w2["gpu"]["name"]), ("NVIDIA GeForce RTX 2080 Ti", "NVIDIA GeForce RTX 3070"))
        self.assertIsNone(w2["reconnects"])                         # only the main process's link is counted
        a1.set_log(RELAY_LOG + "strata serve: relay: remote stage: cannot connect to 10.10.10.3:7841: refused\n")
        w2 = view_now(mon, e)["workers"][1]
        self.assertEqual(w2["state"], "down")
        self.assertIn("cannot connect", w2["error"]["text"])

    def test_states(self):
        self.append(STARTED)
        mon = stages.StageMonitor()
        mon.agents_cfg = False                                      # no agent is asked
        e = RemoteEngine(self.tok, self.log)
        e.running = False                                           # starting: the process runs, no READY yet
        w = mon.view(e, ask=True)["workers"][0]
        self.assertEqual((w["state"], w["agent"], w["gpu"]), ("connecting", None, None))
        self.append(MAIN_RUN)
        e.running = True
        self.assertEqual(mon.view(e)["workers"][0]["state"], "connected")
        # the link failed in a request: the engine's ERR ends it
        self.stage_err(e, "remote stage: the peer closed the connection")
        e.running, e.proc = False, FakeProc(rc=1)
        w = mon.view(e)["workers"][0]
        self.assertEqual((w["state"], w["error"]["text"]), ("down", "remote stage: the peer closed the connection"))
        # the next request starts it again: reconnecting, then connected with one reconnect
        e.proc = FakeProc()
        self.append(STARTED)
        self.assertEqual(mon.view(e)["workers"][0]["state"], "reconnecting")
        self.append(MAIN_RUN)
        e.running, e.ready_at = True, time.time()
        w = mon.view(e)["workers"][0]
        self.assertEqual((w["state"], w["reconnects"], w["error"]), ("connected", 1, None))
        # it ends later of something else: the earlier link's error is not its cause
        e.running, e.proc = False, FakeProc(rc=-9)
        w = mon.view(e)["workers"][0]
        self.assertEqual((w["state"], w["error"]), ("down", None))
        e.running, e.proc = True, FakeProc()
        e.unloaded = True
        self.assertEqual(mon.view(e)["workers"][0]["state"], "unloaded")

    def test_waiting_for_the_worker(self):
        """The recovery branch's start waits for its worker and says why: connecting, the last try's error."""
        self.append(STARTED + "strata serve: remote stage: waiting for the worker at 10.10.10.2:7841 (remote stage: "
                    "cannot connect to 10.10.10.2:7841: timed out), up to 120 s (STRATA_REMOTE_CONNECT_S)\n")
        mon = stages.StageMonitor()
        mon.agents_cfg = False
        e = RemoteEngine(self.tok, self.log)
        e.running = False
        w = mon.view(e)["workers"][0]
        self.assertEqual((w["state"], w["error"]["text"]),
                         ("connecting", "remote stage: cannot connect to 10.10.10.2:7841: timed out"))
        self.assertIsNotNone(w["since"])

    def test_keys_refused_and_no_agent(self):
        ag = self.agent(WORKER_LOG)
        self.append(STARTED + MAIN_RUN)
        mon = stages.StageMonitor()
        mon.agents_cfg = {"10.10.10.2:7841": ag.url}
        # a key the agent's PC does not accept (it accepts the agent's certificate): the agent ends the handshake
        e = RemoteEngine(self.tok, self.log, env={"STRATA_STAGE_TLS": str(KEYS["stranger"])})
        w = view_now(mon, e)["workers"][0]
        self.assertEqual((w["state"], w["agent"]["ok"]), ("connected", False))
        self.assertTrue(w["agent"]["error"])
        self.assertIsNone(w["gpu"])
        # an agent whose certificate this PC does not accept (the stranger's key there): refused here
        st = self.agent(WORKER_LOG, keys="stranger")
        mon.agents_cfg = {"10.10.10.2:7841": st.url}
        w = view_now(mon, RemoteEngine(self.tok, self.log))["workers"][0]
        self.assertEqual((w["agent"]["ok"], w["gpu"]), (False, None))
        self.assertIn("certificate", w["agent"]["error"])
        # an engine without a key folder: no agent is reached, and it says why
        mon.agents_cfg = {"10.10.10.2:7841": ag.url}
        w = view_now(mon, RemoteEngine(self.tok, self.log, env={}))["workers"][0]
        self.assertEqual((w["agent"]["ok"], w["gpu"]), (False, None))
        self.assertIn("STRATA_STAGE_TLS", w["agent"]["error"])
        mon.agents_cfg = {"10.10.10.2:7841": "https://127.0.0.1:9"}  # nothing listens there
        w = view_now(mon, RemoteEngine(self.tok, self.log))["workers"][0]
        self.assertFalse(w["agent"]["ok"])
        self.assertTrue(w["agent"]["error"])
        mon.agents_cfg = None                                       # the default: no agent is asked (opt-in)
        self.assertIsNone(mon.agent_for("10.10.10.2:7841"))
        mon.agents_cfg = True                                       # each worker's host, port 7840
        self.assertEqual(mon.agent_for("10.10.10.2:7841").url, "https://10.10.10.2:7840")
        self.assertEqual(mon.agent_for("[fe80::1]:7841").url, "https://[fe80::1]:7840")
        mon.agents_cfg = {"10.10.10.2:7841": "http://10.10.10.9:7840/"}   # an earlier run config's http://: https
        self.assertEqual(mon.agent_for("10.10.10.2:7841").url, "https://10.10.10.9:7840")
        mon.agents_cfg = {"10.10.10.2:7841": 7840, "10.10.10.3:7841": False, "10.10.10.4:7841": "ftp://x"}
        self.assertEqual([mon.agent_for(f"10.10.10.{i}:7841") for i in (2, 3, 4)], [None, None, None])
        self.assertIsNone(mon.agent_for("10.10.10.5:7841"))         # a map names every agent asked: not this one
        self.assertEqual(stages.Agent("http://u:secret@h:7840", 7841).view()["url"], "https://h:7840")

    def test_no_password_in_an_error(self):
        """The network's words are shown without the URL's user:password; an error of another kind, by its type
        only (its message may quote the request)."""
        self.append(STARTED + MAIN_RUN)
        mon = stages.StageMonitor()
        mon.agents_cfg = {"10.10.10.2:7841": "https://user:pw-123@127.0.0.1:9"}
        with mock.patch.object(stages.Agent, "get", side_effect=OSError("failed for https://user:pw-123@127.0.0.1:9")):
            v = view_now(mon, RemoteEngine(self.tok, self.log))
        err = v["workers"][0]["agent"]["error"]
        self.assertIn("failed for", err)
        self.assertNotIn("pw-123", json.dumps(v))
        with mock.patch.object(stages.Agent, "get", side_effect=RuntimeError("pw-123")):
            v = view_now(mon, RemoteEngine(self.tok, self.log))
        self.assertEqual(v["workers"][0]["agent"]["error"], "the agent's request failed (RuntimeError)")
        self.assertNotIn("pw-123", json.dumps(v))

    def test_a_request_waits_for_the_worker(self):
        """main-next: a request that finds the link lost waits for the worker (INFO remote_stage_wait= every 10 s);
        connected again, or its ERR ends the wait with the engine kept and the link closed."""
        self.append(STARTED + MAIN_RUN)
        mon = stages.StageMonitor()
        e = RemoteEngine(self.tok, self.log)
        self.assertEqual(mon.view(e)["workers"][0]["state"], "connected")
        wait = ("strata serve: remote stage: waiting for the worker at 10.10.10.2:7841 (remote stage: cannot connect to "
                "10.10.10.2:7841: Connection refused), up to 180 s (STRATA_REMOTE_CONNECT_S)\n")
        self.append(wait)
        w = mon.view(e)["workers"][0]
        self.assertEqual((w["state"], w["error"]["text"]),
                         ("reconnecting", "remote stage: cannot connect to 10.10.10.2:7841: Connection refused"))
        e.stage_wait_at = time.time()                               # a heartbeat
        self.assertEqual(mon.view(e)["workers"][0]["state"], "reconnecting")
        # its ERR: the wait is over, the engine stays with the link closed (idle: the next request connects again)
        self.stage_err(e, "remote stage: the peer closed the connection; connecting again: timed out")
        w = mon.view(e)["workers"][0]
        self.assertEqual((w["state"], w["error"]["text"]),
                         ("idle", "remote stage: the peer closed the connection; connecting again: timed out"))
        # the next request: connected again at once
        self.append("strata serve: remote stage: the link to 10.10.10.2:7841 was lost (remote stage: the peer closed "
                    "the connection): connected again\n")
        w = mon.view(e)["workers"][0]
        self.assertEqual((w["state"], w["reconnects"], w["error"]), ("connected", 1, None))

    def test_a_wait_read_late(self):
        """The log read after the wait's ERR (no Monitor open meanwhile): the wait is over all the same."""
        self.append(STARTED + MAIN_RUN)
        mon = stages.StageMonitor()
        e = RemoteEngine(self.tok, self.log)
        mon.view(e)
        self.append("strata serve: remote stage: waiting for the worker at 10.10.10.2:7841 (x), up to 180 s (y)\n")
        self.stage_err(e, "remote stage: lost; connecting again: timed out")
        self.assertEqual(mon.view(e)["workers"][0]["state"], "idle")

    def test_a_new_wait_after_an_older_error(self):
        """An earlier request's ERR, then a new wait read late: its heartbeat says it still waits."""
        self.append(STARTED + MAIN_RUN)
        mon = stages.StageMonitor()
        e = RemoteEngine(self.tok, self.log)
        mon.view(e)
        self.stage_err(e, "remote stage: lost; connecting again: timed out")
        self.append("strata serve: remote stage: waiting for the worker at 10.10.10.2:7841 (x), up to 180 s (y)\n")
        e.stage_wait_at = time.time()
        self.assertEqual(mon.view(e)["workers"][0]["state"], "reconnecting")

    def test_a_silent_wait_is_over(self):
        """No heartbeat for WAIT_STALE_S (an ERR the server did not see): not waiting any more, the link closed."""
        self.append(STARTED + MAIN_RUN)
        mon = stages.StageMonitor()
        e = RemoteEngine(self.tok, self.log)
        mon.view(e)
        self.append("strata serve: remote stage: waiting for the worker at 10.10.10.2:7841 (x), up to 180 s (y)\n")
        self.assertEqual(mon.view(e)["workers"][0]["state"], "reconnecting")
        later = time.time() + stages.WAIT_STALE_S + 1
        with mock.patch.object(stages.time, "time", return_value=later):
            self.assertEqual(mon.view(e)["workers"][0]["state"], "idle")
            e.running, e.proc = False, FakeProc()                   # a start waits as long as it runs
            self.assertEqual(mon.view(e)["workers"][0]["state"], "reconnecting")

    def test_events_in_the_log_s_order(self):
        """A relink and an ERR both read at the next look (no Monitor open meanwhile): the one later in the log wins,
        whenever each was read."""
        self.append(STARTED + MAIN_RUN)
        mon = stages.StageMonitor()
        e = RemoteEngine(self.tok, self.log)
        mon.view(e)
        relink = ("strata serve: remote stage: the link to 10.10.10.2:7841 was lost (remote stage: the peer closed the "
                  "connection): connected again\n")
        self.append(relink)
        self.stage_err(e, "remote stage: the peer closed the connection")   # a later request lost it again
        w = mon.view(e)["workers"][0]
        self.assertEqual((w["state"], w["reconnects"], w["error"]["text"]),
                         ("idle", 1, "remote stage: the peer closed the connection"))
        self.append(relink)                                         # the next request: connected again
        w = mon.view(e)["workers"][0]
        self.assertEqual((w["state"], w["reconnects"], w["error"]), ("connected", 2, None))

    def test_an_earlier_run_s_error(self):
        """The first start's link refused, the next start connected, the Monitor opened later, then the engine was
        killed (OOM): no link error of the first run is its cause."""
        self.append(STARTED + "strata serve: remote stage: cannot connect to 10.10.10.2:7841: Connection refused\n" +
                    STARTED + MAIN_RUN)
        mon = stages.StageMonitor()
        e = RemoteEngine(self.tok, self.log)
        self.assertEqual(mon.view(e)["workers"][0]["state"], "connected")
        e.running, e.proc = False, FakeProc(rc=-9)
        w = mon.view(e)["workers"][0]
        self.assertEqual((w["state"], w["error"]), ("down", None))
        # a request's ERR ended the engine, the next start died before its link was made: not that start's cause
        self.stage_err(e, "remote stage: the peer closed the connection")
        self.append(STARTED)
        w = mon.view(e)["workers"][0]
        self.assertEqual((w["state"], w["error"]), ("down", None))
        # nor the log's error of an earlier start
        Path(self.log).write_text(STARTED + "strata serve: remote stage: cannot connect to 10.10.10.2:7841: refused\n" +
                                  STARTED, encoding="utf-8")
        e2 = RemoteEngine(self.tok, self.log)
        e2.running, e2.proc = False, FakeProc(rc=-9)
        self.assertEqual(stages.StageMonitor().view(e2)["workers"][0]["error"], None)

    def test_a_worker_s_own_failure(self):
        """The worker failed a step (`ERR remote stage (worker): ...`): the link stays, the error is shown."""
        self.append(STARTED + MAIN_RUN)
        mon = stages.StageMonitor()
        e = RemoteEngine(self.tok, self.log)
        self.stage_err(e, "remote stage (worker): CUDA error: out of memory")
        w = mon.view(e)["workers"][0]
        self.assertEqual((w["state"], w["error"]["text"]), ("connected", "remote stage (worker): CUDA error: out of memory"))

    def test_no_log_and_timing(self):
        """No "log" in the run config: the link's state is not known (said so); STRATA_REMOTE_TIMING as the engine
        reads it."""
        mon = stages.StageMonitor()
        e = RemoteEngine(self.tok, self.log)
        e.log_path = None
        v = mon.view(e)
        self.assertEqual((v["workers"][0]["state"], v["timing"]), ("nolog", False))
        e.running, e.proc = False, FakeProc(rc=1)
        self.assertEqual(mon.view(e)["workers"][0]["state"], "down")
        e = RemoteEngine(self.tok, self.log, env={"STRATA_STAGE_TLS": main_keys(), "STRATA_REMOTE_TIMING": "1"})
        self.assertTrue(mon.view(e)["timing"])

    def test_a_map_asks_only_the_agents_it_names(self):
        """"stage_agents" as a map: a relay's next worker not in it is shown (from the relay's log) but not asked."""
        a1, a2 = self.agent(RELAY_LOG), self.agent(LAST_LOG)
        self.append(STARTED + MAIN_RUN.replace("26-47 there", "26-39 there"))
        mon = stages.StageMonitor()
        mon.agents_cfg = {"10.10.10.2:7841": a1.url}
        e = RemoteEngine(self.tok, self.log)
        view_now(mon, e)
        w1, w2 = view_now(mon, e)["workers"]
        self.assertTrue(w1["agent"]["ok"])
        self.assertEqual((w2["address"], w2["agent"], w2["state"], w2["gpu"]), ("10.10.10.3:7841", None, "connected", None))
        self.assertNotIn("10.10.10.3:7841", mon.agents)
        mon.agents_cfg = True                                       # true: the relay's next worker's host too
        self.assertEqual(mon.agent_for("10.10.10.3:7841").url, "https://10.10.10.3:7840")

    def test_no_redirect_and_no_proxy(self):
        """The agent named only: not on to where a redirect points, not through a proxy."""
        if not KEYS:
            self.skipTest("no openssl command to make the keys")
        hits = []

        class Record(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                hits.append((self.server.server_address[1], self.path))
                target = getattr(self.server, "target", None)
                self.send_response(302 if target else 502)
                if target:
                    self.send_header("Location", target + self.path)
                self.send_header("Content-Length", "0")
                self.end_headers()
        servers = []
        for _ in range(2):
            h = sn.TlsServer(("127.0.0.1", 0), Record, sn.tls_context(KEYS["node"], True))
            threading.Thread(target=h.serve_forever, daemon=True).start()
            servers.append(h)
            self.addCleanup(h.server_close)
            self.addCleanup(h.shutdown)
        moved, other = servers
        moved.target = f"https://127.0.0.1:{other.server_address[1]}"
        a = stages.Agent(f"https://127.0.0.1:{moved.server_address[1]}", 7841)
        a.refresh(main_keys())
        self.assertEqual((a.ok, a.error), (False, "HTTP 302"))
        self.assertEqual([p for p, _ in hits], [moved.server_address[1]])   # the redirect was not followed
        # a proxy in the environment (HTTPS_PROXY, HTTP_PROXY) is not used
        hits.clear()
        ag = self.agent(WORKER_LOG)
        proxy = f"http://127.0.0.1:{other.server_address[1]}"
        other.target = None
        with mock.patch.dict(os.environ, {"HTTPS_PROXY": proxy, "https_proxy": proxy, "HTTP_PROXY": proxy,
                                          "http_proxy": proxy, "NO_PROXY": "", "no_proxy": ""}):
            a = stages.Agent(ag.url, 7841)
            a.refresh(main_keys())
        self.assertEqual((a.ok, hits), (True, []))

    def test_a_trickling_agent_is_cut_at_the_deadline(self):
        """An agent that sends its answer a byte at a time is cut twice AGENT_TIMEOUT_S after the call began, and that
        counts as no answer."""
        if not KEYS:
            self.skipTest("no openssl command to make the keys")

        class Trickle(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Length", "1000")
                self.end_headers()
                for _ in range(100):
                    try:
                        self.wfile.write(b" ")
                        self.wfile.flush()
                    except OSError:
                        return
                    time.sleep(0.1)
        h = sn.TlsServer(("127.0.0.1", 0), Trickle, sn.tls_context(KEYS["node"], True))
        threading.Thread(target=h.serve_forever, daemon=True).start()
        self.addCleanup(h.server_close)
        self.addCleanup(h.shutdown)
        a = stages.Agent(f"https://127.0.0.1:{h.server_address[1]}", 7841)
        began = time.monotonic()
        with mock.patch.object(stages, "AGENT_TIMEOUT_S", 0.5):
            self.assertIsNone(a.ask_live(main_keys()))
        self.assertLess(time.monotonic() - began, 3)

    def test_a_whole_log_too_long_to_read(self):
        """The whole log's read fails (too long to send in time): the tail is read on from, not an error at every
        look."""
        filler = "".join(f"strata stage worker: chunk T=5888 at {i * 5888}: read in {2700 + i} ms\n"
                         for i in range(stages.LOG_TAIL + 20))
        ag = self.agent(WORKER_LOG + filler)
        a = stages.Agent(ag.url, 7841)
        a.refresh(main_keys())
        self.assertEqual(a.facts["version"], "0.1.44.1")
        real = stages.Agent.log

        def no_whole(self, keys, whole):
            if whole:
                raise TimeoutError("timed out")
            return real(self, keys, whole)
        with mock.patch.object(stages.Agent, "log", no_whole):
            other = filler.replace("read in", "read again in")
            ag.set_log(WORKER_LOG.replace("0.1.44.1", "0.1.49") + other)   # a new worker, a long log
            a.refresh(main_keys())
            self.assertEqual((a.ok, a.facts["version"]), (True, "0.1.44.1"))   # its tail, with what was known
            ag.set_log(WORKER_LOG.replace("0.1.44.1", "0.1.49") + other +
                       "strata stage worker: windows: own layers 12.50 ms each (64 windows; ...)\n")
            a.refresh(main_keys())                                  # read on from that tail's end
            self.assertEqual((a.ok, a.facts["own_ms"]), (True, 12.5))
        # a first look whose whole read fails: the tail
        with mock.patch.object(stages.Agent, "log", no_whole):
            b = stages.Agent(ag.url, 7841)
            b.refresh(main_keys())
        self.assertEqual((b.ok, b.facts["own_ms"], b.read_whole), (True, 12.5, True))

    def test_a_relink_in_a_scanned_part(self):
        """A wait ended (Idle), the Monitor closed; the next request linked again and more than READ_MAX was written:
        the scanned part's relink is the link, and a wait after it in that part is the state."""
        self.append(STARTED + MAIN_RUN)
        mon = stages.StageMonitor()
        e = RemoteEngine(self.tok, self.log)
        mon.view(e)
        self.append("strata serve: remote stage: waiting for the worker at 10.10.10.2:7841 (x), up to 180 s (y)\n")
        self.stage_err(e, "remote stage: the wait was cancelled")
        self.assertEqual(mon.view(e)["workers"][0]["state"], "idle")
        filler = "strata serve: request done: some line of the engine's own\n" * 200
        relink = ("strata serve: remote stage: the link to 10.10.10.2:7841 was lost (remote stage: the peer closed the "
                  "connection): connected again\n")
        # a later wait, then the relink, both in the scanned part: the later one is the state
        self.append(filler + "strata serve: remote stage: waiting for the worker at 10.10.10.2:7841 (w), up to 180 s "
                    "(y)\n" + filler + relink + filler)
        with mock.patch.object(stages, "READ_MAX", 4096):
            w = mon.view(e)["workers"][0]
            self.assertEqual((w["state"], w["reconnects"], w["error"]), ("connected", 1, None))
            self.append(filler + "strata serve: remote stage: waiting for the worker at 10.10.10.2:7841 (z), up to "
                        "180 s (y)\n" + filler)
            e.stage_wait_at = time.time()
            w = mon.view(e)["workers"][0]
        self.assertEqual((w["state"], w["error"]["text"]), ("reconnecting", "z"))

    def test_a_rotated_log(self):
        """The log emptied or cut short (copytruncate): what was read keeps its order before the new log's lines."""
        self.append(STARTED + MAIN_RUN + "strata serve: request done: some line of the engine's own\n" * 50)
        mon = stages.StageMonitor()
        e = RemoteEngine(self.tok, self.log)
        self.assertEqual(mon.view(e)["workers"][0]["state"], "connected")
        self.stage_err(e, "remote stage: the peer closed the connection; connecting again: timed out")
        self.assertEqual(mon.view(e)["workers"][0]["state"], "idle")
        time.sleep(0.05)                                            # (Windows' clock: the next ERR on a later tick)
        Path(self.log).write_text("strata serve: request done: x\n", encoding="utf-8")
        w = mon.view(e)["workers"][0]
        self.assertEqual((w["state"], w["error"]["text"]),
                         ("idle", "remote stage: the peer closed the connection; connecting again: timed out"))
        relink = "strata serve: remote stage: the link to 10.10.10.2:7841 was lost (x): connected again\n"
        self.append(relink)                                         # before the old ERR's place: later all the same
        self.assertEqual(mon.view(e)["workers"][0]["state"], "connected")
        time.sleep(0.05)
        self.stage_err(e, "remote stage: the peer closed the connection")   # a new ERR in the new log counts
        w = mon.view(e)["workers"][0]
        self.assertEqual((w["state"], w["error"]["text"]), ("idle", "remote stage: the peer closed the connection"))
        # an ERR read before the rotation, whose place is inside the new (shorter) log: of the old log all the same
        Path(self.log).write_text(STARTED + MAIN_RUN, encoding="utf-8")
        mon, e = stages.StageMonitor(), RemoteEngine(self.tok, self.log)
        self.stage_err(e, "remote stage: the peer closed the connection")
        self.append("strata serve: request done: some line of the engine's own\n" * 50)
        self.assertEqual(mon.view(e)["workers"][0]["state"], "idle")
        time.sleep(0.05)
        Path(self.log).write_text(relink + "strata serve: request done: x\n" * 20, encoding="utf-8")
        self.assertGreater(os.path.getsize(self.log), e.stage_err[2])
        self.assertEqual(mon.view(e)["workers"][0]["state"], "connected")
        # an ERR after the last read, then the rotation: its place, past the new log's end, is of the old log
        Path(self.log).write_text(STARTED + MAIN_RUN + "strata serve: request done: x\n" * 20, encoding="utf-8")
        mon, e = stages.StageMonitor(), RemoteEngine(self.tok, self.log)
        self.assertEqual(mon.view(e)["workers"][0]["state"], "connected")
        time.sleep(0.05)
        self.stage_err(e, "remote stage: the peer closed the connection")
        Path(self.log).write_text(relink, encoding="utf-8")
        self.assertEqual(mon.view(e)["workers"][0]["state"], "connected")

    def test_two_rotations(self):
        """An ERR of a log rotated twice since moves once at each rotation: before a link made again in between."""
        filler = "strata serve: request done: some line of the engine's own\n"
        relink = "strata serve: remote stage: the link to 10.10.10.2:7841 was lost (x): connected again\n"
        self.append(STARTED + MAIN_RUN + filler * 100)
        mon, e = stages.StageMonitor(), RemoteEngine(self.tok, self.log)
        self.assertEqual(mon.view(e)["workers"][0]["state"], "connected")
        time.sleep(0.05)
        self.stage_err(e, "remote stage: the peer closed the connection")
        self.assertEqual(mon.view(e)["workers"][0]["state"], "idle")
        time.sleep(0.05)
        Path(self.log).write_bytes(b"")
        self.assertEqual(mon.view(e)["workers"][0]["state"], "idle")
        self.append(filler * 20 + relink + filler * 200)
        self.assertEqual(mon.view(e)["workers"][0]["state"], "connected")
        time.sleep(0.05)
        Path(self.log).write_bytes(b"")
        w = mon.view(e)["workers"][0]
        self.assertEqual((w["state"], w["error"], w["reconnects"]), ("connected", None, 1))

    def test_an_err_past_the_last_line_read(self):
        """An ERR whose place is past the last whole line read (half a line after it), then a rotation: of the old
        log all the same, before a relink at the new log's start."""
        self.append(STARTED + MAIN_RUN + "strata serve: request done: half a li")
        mon, e = stages.StageMonitor(), RemoteEngine(self.tok, self.log)
        self.stage_err(e, "remote stage: the peer closed the connection")
        self.assertEqual(mon.view(e)["workers"][0]["state"], "idle")
        time.sleep(0.05)
        Path(self.log).write_bytes(b"")
        mon.view(e)
        self.append("strata serve: remote stage: the link to 10.10.10.2:7841 was lost (x): connected again\n")
        self.assertEqual(mon.view(e)["workers"][0]["state"], "connected")

    def test_a_rotated_log_grown_past_the_last_read(self):
        """Rotated, then grown past what was read before the next look: its first bytes say it was rotated."""
        relink = "strata serve: remote stage: the link to 10.10.10.2:7841 was lost (x): connected again\n"
        self.append(STARTED + MAIN_RUN)
        mon, e = stages.StageMonitor(), RemoteEngine(self.tok, self.log)
        self.assertEqual(mon.view(e)["workers"][0]["state"], "connected")
        self.stage_err(e, "remote stage: the peer closed the connection")
        self.assertEqual(mon.view(e)["workers"][0]["state"], "idle")
        time.sleep(0.05)
        Path(self.log).write_text(relink + "strata serve: request done: x\n" * 50, encoding="utf-8")
        w = mon.view(e)["workers"][0]
        self.assertEqual((w["state"], w["reconnects"]), ("connected", 1))

    def test_a_start_of_a_rotated_log(self):
        """After a rotation the current run's start is a place in the old log, not in the new one: a line there
        is read whole (here a relink across it)."""
        filler = b"strata serve: request done: some line of the engine's own\n"
        relink = b"strata serve: remote stage: the link to 10.10.10.2:7841 was lost (x): connected again\n"
        with open(self.log, "ab") as f:
            f.write(filler * 300)
        e = RemoteEngine(self.tok, self.log)
        e.log_start = os.path.getsize(self.log)
        with open(self.log, "ab") as f:
            f.write((STARTED + MAIN_RUN).encode())
        mon = stages.StageMonitor()
        with mock.patch.multiple(stages, READ_MAX=4096, SCAN_MAX=32768, HEAD_MAX=2048):
            self.assertEqual(mon.view(e)["workers"][0]["state"], "connected")
            Path(self.log).write_bytes(b"x" * 7 + b"\n")
            mon.view(e)
            with open(self.log, "ab") as f:                         # the relink begins 10 bytes before that place
                f.write(b"y" * (e.log_start - 19) + b"\n" + relink + filler * 1000)
            for _ in range(10):
                v = mon.view(e)
                if not v["provisional"]:
                    break
        self.assertEqual((v["provisional"], v["workers"][0]["reconnects"]), (False, 1))

    def test_a_start_after_a_rotation(self):
        """Rotated, then the engine started again after a line the dead engine never ended, before the next look
        (and with a look in between, and at the old run's own place): the new run's start is at its place in the
        new log, read as without the rotation."""
        filler = "strata serve: request done: some line of the engine's own\n"
        for rotate, look, same in ((False, False, False), (True, False, False), (True, True, False),
                                   (True, True, True)):
            with self.subTest(rotate=rotate, look=look, same=same):
                Path(self.log).write_text(filler * 3, encoding="utf-8")
                mon, e = stages.StageMonitor(), RemoteEngine(self.tok, self.log)
                e.log_start, e.ready_at = os.path.getsize(self.log), None
                self.append(STARTED + MAIN_RUN + filler * 100)
                self.assertEqual(mon.view(e)["workers"][0]["state"], "connected")
                if rotate:
                    Path(self.log).write_bytes(b"x" * (e.log_start - 12) + b"\n" if same else b"")
                self.append("loading 45%")
                if look:                                            # the rotation seen while the old run is current
                    mon.view(e)
                self.assertEqual(os.path.getsize(self.log) == e.log_start, same)
                e.log_start = os.path.getsize(self.log)
                self.append(STARTED + filler * 5)
                v, st = mon.view(e), mon.main_log.state
                self.assertEqual((v["workers"][0]["state"], st["runs"], st["run_pos"], st["link"]),
                                 ("unknown", 2, e.log_start, None))
                self.assertIsNone(mon.main_log.old_start)           # (a later run: the rotated one's place is gone)

    def test_an_err_without_its_place(self):
        """The log's size could not be read when the ERR came: it is older than every line, not newer."""
        self.append(STARTED + MAIN_RUN)
        mon = stages.StageMonitor()
        e = RemoteEngine(self.tok, self.log)
        e.stage_err = ("remote stage: the peer closed the connection", time.time(), None)
        self.assertEqual(mon.view(e)["workers"][0]["state"], "connected")

    def test_agents_off_by_default(self):
        self.append(STARTED + MAIN_RUN)
        mon = stages.StageMonitor()
        e = RemoteEngine(self.tok, self.log)
        with mock.patch.object(stages.Agent, "refresh") as refresh:
            v = mon.view(e, ask=True)
            wait_agents(mon)
        refresh.assert_not_called()
        self.assertEqual((v["agents"], v["workers"][0]["agent"], v["workers"][0]["state"]), (False, None, "connected"))

    def test_agent_failures_are_its_state(self):
        """Any failure of one agent (a reply that is not an agent's) is that agent's error; the next is still asked."""
        good = self.agent(WORKER_LOG)
        self.append(STARTED + MAIN_RUN)
        mon = stages.StageMonitor()
        mon.agents_cfg = {"10.10.10.2:7841": good.url}
        e = RemoteEngine(self.tok, self.log)
        with mock.patch.object(stages.Agent, "get", side_effect=AttributeError("'list' object has no attribute")):
            w = view_now(mon, e)["workers"][0]
        self.assertEqual((w["agent"]["ok"], w["state"]), (False, "connected"))
        self.assertFalse(mon.busy)
        self.assertTrue(view_now(mon, e)["workers"][0]["agent"]["ok"])

    def test_worker_log_tail(self):
        """The tail is read on from the last read's end; a new start in it, or no end of the last read, reads the
        whole log again (a new worker: another engine, maybe no cache)."""
        filler = "".join(f"strata stage worker: chunk T=5888 at {i * 5888}: read in {2700 + i} ms\n"
                         for i in range(stages.LOG_TAIL + 20))
        ag = self.agent(WORKER_LOG + filler)
        self.append(STARTED + MAIN_RUN)
        mon = stages.StageMonitor()
        mon.agents_cfg = {"10.10.10.2:7841": ag.url}
        e = RemoteEngine(self.tok, self.log)
        wholes = []
        real = stages.Agent.log
        with mock.patch.object(stages.Agent, "log", lambda self, t, whole: (wholes.append(whole), real(self, t, whole))[1]):
            view_now(mon, e)
            ag.set_log(WORKER_LOG + filler + "strata stage worker: windows: own layers 12.50 ms each (64 windows; ...)\n")
            w = view_now(mon, e)["workers"][0]
            self.assertEqual((w["version"], w["cache_slots"], w["own_ms"]), ("0.1.44.1", 2345, 12.5))
            self.assertEqual(wholes, [True, False])                # the second look read the tail only
            # the agent started a new worker (no expert cache this time) that wrote more than a tail since
            ag.set_log(WORKER_LOG.replace("0.1.44.1", "0.1.47").replace(
                "strata generate: expert cache 2345 slots, 9.14 GiB of VRAM; policy is\n", "") + filler)
            w = view_now(mon, e)["workers"][0]
            self.assertEqual(wholes, [True, False, False, True])   # its tail, then all of it
        self.assertEqual((w["version"], w["cache_slots"]), ("0.1.47", None))

    def test_restart_with_the_same_last_line(self):
        """A new worker whose short log ends as the last one did is still read from its start."""
        last = "strata stage worker: main process 192.168.1.140: layers 26.. here, context 131072, chunk 5888\n"
        ag = self.agent(WORKER_LOG + last)
        self.append(STARTED + MAIN_RUN)
        mon = stages.StageMonitor()
        mon.agents_cfg = {"10.10.10.2:7841": ag.url}
        e = RemoteEngine(self.tok, self.log)
        view_now(mon, e)
        ag.set_log(WORKER_LOG.replace("0.1.44.1", "0.1.48") + last)
        self.assertEqual(view_now(mon, e)["workers"][0]["version"], "0.1.48")

    def test_a_port_the_agent_never_ran(self):
        """A worker started by hand: the agent does not run it, and its port's log there is an old one - not down."""
        ag = self.agent(WORKER_LOG, running=False)
        self.append(STARTED + MAIN_RUN)
        mon = stages.StageMonitor()
        mon.agents_cfg = {"10.10.10.2:7841": ag.url}
        self.assertEqual(view_now(mon, RemoteEngine(self.tok, self.log))["workers"][0]["state"], "connected")

    def test_agents_asked_now_and_then(self):
        ag = self.agent(WORKER_LOG)
        self.append(STARTED + MAIN_RUN)
        mon = stages.StageMonitor()
        mon.agents_cfg = {"10.10.10.2:7841": ag.url}
        e = RemoteEngine(self.tok, self.log)
        calls, live = [], []
        real = stages.Agent.refresh
        with mock.patch.object(stages.Agent, "refresh", lambda self, t, log=True: (calls.append(t), real(self, t, log))), \
                mock.patch.object(stages.Agent, "refresh_live", lambda self, t: live.append(t)):
            mon.view(e)                                             # without the Monitor open: not asked
            self.assertEqual(calls, [])
            for _ in range(5):
                mon.view(e, ask=True)
                wait_agents(mon)
            mon.live_at = 0.0
            mon.view(e, ask=True, live=True)
            wait_agents(mon)
            self.assertEqual(live, [main_keys()])
            mon.agents["10.10.10.2:7841"].live = {"gpu": {}}
            mon.live_at = 0.0
            mon.view(e, ask=True)
            wait_agents(mon)
            self.assertEqual(live, [main_keys()])
            mon.view(e, ask=True, live=True)
            wait_agents(mon)
        self.assertEqual(calls, [main_keys()])                      # once in AGENT_EVERY_S
        self.assertEqual(live, [main_keys()] * 2)

    def test_a_bad_live_answer_does_not_stop_the_next_agent(self):
        mon = stages.StageMonitor()
        mon.agents_cfg = {"10.10.10.2:7841": "https://10.10.10.2:7840", "10.10.10.3:7841": "https://10.10.10.3:7840"}
        for bad in ({"gpus": {"0": {}}}, {"gpus": 5}):
            def get(agent, path, keys, bad=bad):
                return bad if "10.10.10.2" in agent.url else {"gpus": [{"util": 50}], "cpu_load": 3.5}
            mon.asked_at = 0.0
            with mock.patch.object(stages.Agent, "refresh", lambda self, keys, log=True: setattr(self, "ok", True)), \
                    mock.patch.object(stages.Agent, "get", get):
                mon.ask_agents(list(mon.agents_cfg), main_keys())
                wait_agents(mon)
            a, b = (mon.agents[x] for x in mon.agents_cfg)
            self.assertEqual((a.live, b.live["gpu"]["util"], b.live["cpu_load"]), (None, 50, 3.5), bad)

    def test_metrics_endpoint(self):
        ag = self.agent(WORKER_LOG)
        self.append(STARTED + MAIN_RUN)
        e = RemoteEngine(self.tok, self.log)
        svc = Service(e, self.tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        svc.stages.agents_cfg = {"10.10.10.2:7841": ag.url}
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            # without ?workers=1 (another tab, a scraper): no card, and neither the log nor an agent is read
            with mock.patch.object(stages.MainLog, "poll", side_effect=AssertionError("the log read")):
                for q in ("", "?workers=10&xworkers=1"):
                    with urllib.request.urlopen(base + "/metrics" + q, timeout=10) as r:
                        self.assertNotIn("stages", json.loads(r.read()))
            self.assertEqual(svc.stages.asked_at, 0.0)
            with urllib.request.urlopen(base + "/metrics?requests=all&workers=1", timeout=10) as r:
                r.read()
            wait_agents(svc.stages)
            with urllib.request.urlopen(base + "/metrics?workers=1", timeout=10) as r:
                m = json.loads(r.read())
            self.assertEqual(m["stages"]["workers"][0]["gpu"]["name"], "NVIDIA GeForce RTX 2080 Ti")
        finally:
            httpd.shutdown()
            httpd.server_close()
        svc = Service(MockEngine(self.tok, "x"), self.tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        self.assertNotIn("stages", svc.metrics(workers=True))      # the payload as before: no key

    def test_metrics_asks_live_only_for_the_monitor(self):
        """GET /metrics?workers=1 alone (the Pools tab) does not ask the agents' /live at the 2 s pace; with live=1 it does."""
        svc = Service(MockEngine(self.tok, "x"), self.tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        with mock.patch.object(svc.stages, "view", return_value=None) as view:
            svc.metrics(workers=True)
            svc.metrics(workers=True, agents_live=True)
        self.assertEqual([c.kwargs["live"] for c in view.call_args_list], [False, True])


FAKE_MAIN = r'''
import sys
from pathlib import Path
state = Path(sys.argv[sys.argv.index("--state") + 1])
sys.stderr.write("strata serve: remote stage 10.10.10.2:7841: layers 26-47 there (prompt chunk 5888, context 131072, "
                 "rows fp32; node (SHA256:3f9a0c1d2e4b5a67), TLSv1.3 TLS_AES_128_GCM_SHA256)\n")
sys.stderr.flush()
if "--no-worker" in sys.argv:
    sys.exit("strata serve: remote stage: cannot connect to 10.10.10.2:7841: timed out")
print("READY 4096 stop", flush=True)
for line in sys.stdin:
    if line.startswith("QUIT"):
        break
    if line.startswith(("GEN", "BGEN")):
        if "--kept-lost-twice" in sys.argv and state.exists() and state.read_text() == "lost":
            state.write_text("lost twice")
            print("INFO remote_stage_kept=1\nERR remote stage: the peer closed the connection", flush=True)
            continue
        if not state.exists():   # the first request finds the link gone, and the engine ends
            state.write_text("lost")
            if "--kept" in sys.argv:
                print("INFO remote_stage_kept=1\nERR remote stage: the peer closed the connection", flush=True)
                continue
            print("ERR remote stage: the peer closed the connection", flush=True)
            if "--exit-after" in sys.argv:   # an end that takes a while (a real engine's teardown)
                import time
                time.sleep(float(sys.argv[sys.argv.index("--exit-after") + 1]))
            sys.exit(1)
        print("T 90\nDONE 1 1 0 1 stop", flush=True)
'''


@unittest.skipIf(OPENSSL is None, "no openssl command to make the keys")
class AgentKeysTest(unittest.TestCase):
    def test_a_peer_added_later_is_pinned(self):
        with tempfile.TemporaryDirectory() as t:
            d = str(shutil.copytree(KEYS["main"], Path(t) / "main"))
            fp = hashlib.sha256(ssl.PEM_cert_to_DER_cert((KEYS["stranger"] / "cert.pem").read_text())).hexdigest()
            stages._opener(d)
            self.assertNotIn(fp, stages._contexts[d][1].pinned)
            (Path(d) / "peers" / "stranger.pem").write_bytes((KEYS["stranger"] / "cert.pem").read_bytes())
            stages._opener(d)
            self.assertIn(fp, stages._contexts[d][1].pinned)


class StageErrorTest(unittest.TestCase):
    def test_a_workers_error_is_never_this_pcs_card_or_draft(self):
        """The worker's own error keeps its words but not their meaning here: no fatal GPU error of this PC, no draft
        that failed and no pinning that failed (the main stays, or is started again, as for a lost link)."""
        from serve import server
        for words, told in (("illegal memory access", server.is_gpu_fatal_error),
                            ("mtp draft step failed", server.is_draft_step_failure),
                            ("pinned memory exhausted", server.is_pin_gpu_kill)):
            with self.subTest(words=words):
                self.assertTrue(told(words))
                self.assertFalse(told("remote stage (worker): " + words))

    def test_a_pools_main_keeps_its_engine_version(self):
        """An engine update that is not proven yet is not taken back under a pool: its workers run the new one."""
        from serve import server
        from strata_control import shape_engine
        with mock.patch.object(shape_engine, "unproven_info", return_value={"folder": "new"}), \
                mock.patch.object(shape_engine, "rollback_unproven", return_value={}) as back:
            for args, asked in (([], 2), (["--remote-stage", "10.10.10.2:7841"], 0)):
                back.reset_mock()
                svc = types.SimpleNamespace(engine=types.SimpleNamespace(remote_stage=bool(args)),
                                            _shape_name=lambda: "nemochonk")
                server.Service._maybe_rollback_unproven_shape(svc, "crashed")
                server._try_rollback_unproven_first_start({"arch": "nemochonk", "args": args}, "strata-nemochonk",
                                                          server.EngineDied("crashed"))
                self.assertEqual(back.call_count, asked)


class EngineWiring(unittest.TestCase):
    """serve/server.py's StrataEngine with a fake engine process: its log, READY time and ERR line reach the card."""

    def setUp(self):
        from serve.server import StrataEngine
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.state = root / "state"
        py = root / "native.py"
        py.write_text(FAKE_MAIN)
        if os.name == "nt":   # no shebangs on Windows: a .cmd runs the same fake engine
            exe = root / "native.cmd"
            exe.write_text(f'@"{sys.executable}" "{py}" %*\r\n')
        else:
            exe = py
            py.write_text("#!" + sys.executable + "\n" + FAKE_MAIN)
            py.chmod(0o700)
        self.start = lambda *more: StrataEngine(
            str(exe), ["--state", str(self.state), "--layer-split", "26", "--split-device", "0",
                       "--remote-stage", "10.10.10.2:7841", *more],
            log=str(root / "engine.log"), env=dict(os.environ, STRATA_STAGE_TLS=main_keys()))
        self.e = self.start()
        self.addCleanup(lambda: self.svc.engine.close())
        self.svc = Service(self.e, ByteTokenizer(), ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        self.svc.stages.agents_cfg = False
        self.svc.recover_wait_s = 0

    def request(self):
        return list(self.svc.run([1], False, [], 8, {}, threading.Event()))

    def lose_the_link(self):
        with self.assertRaises(Exception):
            self.request()
        end = time.monotonic() + 5
        while (self.e.alive() or self.e.proc.poll() is None) and time.monotonic() < end:   # (its exit can lag)
            time.sleep(0.01)

    def test_link_lost_in_a_request(self):
        w = self.svc.metrics(workers=True)["stages"]["workers"][0]
        self.assertEqual((w["state"], w["since"], w["layers"], w["reconnects"]),
                         ("connected", self.e.ready_at, [26, 47], 0))
        self.lose_the_link()
        w = self.svc.metrics(workers=True)["stages"]["workers"][0]
        self.assertEqual((w["state"], w["error"]["text"]), ("down", "remote stage: the peer closed the connection"))
        # the ERR's place among the log's lines: after the connect line the engine wrote before it
        pos, log = self.e.stage_err[2], self.svc.stages.main_log.state
        self.assertGreater(pos, log["link"]["pos"])

    def test_the_next_request_waits_for_an_engine_on_its_way_out(self):
        """The engine ends after `ERR remote stage...`, but that end can lag (its teardown): a request at once waits for
        it and starts the engine again, instead of being sent to it and failing too (settle_stage_exit)."""
        self.e.close()
        self.e = self.start("--exit-after", "1.5")
        self.svc = Service(self.e, ByteTokenizer(), ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        self.svc.stages.agents_cfg = False
        self.svc.recover_wait_s = 0
        with self.assertRaises(Exception):
            self.request()
        old = self.e.proc
        self.assertIsNone(old.poll())                               # still on its way out
        self.request()                                              # at once: answered by a new process
        self.assertIsNot(self.e.proc, old)
        self.assertEqual(old.poll(), 1)
        self.assertIsNone(self.e.stage_leaving)

    def test_a_request_continues_after_the_link_is_lost(self):
        """With recover_wait_s the request that lost the link is kept: it says it is recovering, the engine is started
        again, and the same request is answered."""
        self.svc.recover_wait_s = 30
        events = self.request()
        self.assertTrue([x for kind, x in events if kind == "ping" and x and x["state"] == "recovering"])
        self.assertEqual(events[-1][1]["completion_tokens"], 1)
        self.assertIsNone(self.e.proc.poll())
        self.assertEqual(self.svc.metrics(workers=True)["stages"]["workers"][0]["reconnects"], 1)

    def test_an_engine_that_keeps_running_is_used_at_once(self):
        """An engine that says `INFO remote_stage_kept=1` before its ERR stays loaded: the request is continued by the
        same process with no wait for an end (settle_stage_exit), and with recover_wait_s 0 the next request is."""
        for wait in (30, 0):
            with self.subTest(recover_wait_s=wait):
                self.svc.engine.close()
                self.e = self.svc.engine = self.start("--kept")
                self.state.unlink(missing_ok=True)
                self.svc.recover_wait_s = wait
                old, t0 = self.e.proc, time.monotonic()
                if wait:
                    events = self.request()
                    self.assertTrue([x for kind, x in events if kind == "ping" and x and x["state"] == "recovering"])
                else:
                    with self.assertRaises(Exception):
                        self.request()
                    events = self.request()
                self.assertEqual(events[-1][1]["completion_tokens"], 1)
                self.assertLess(time.monotonic() - t0, 5)
                self.assertIs(self.e.proc, old)
                self.assertIsNone(old.poll())
                self.assertIsNone(self.e.stage_leaving)

    def test_a_kept_engine_that_fails_to_connect_again_ends_the_request(self):
        """The request continued on a kept engine finds the link lost again before one more token: it ends with that
        error, and the engine stays loaded for the next request, which the same process answers."""
        self.svc.engine.close()
        self.e = self.svc.engine = self.start("--kept", "--kept-lost-twice")
        self.state.unlink(missing_ok=True)
        self.svc.recover_wait_s = 30
        old, events = self.e.proc, []
        with self.assertRaises(RemoteStageLost):
            for ev in self.svc.run([1], False, [], 8, {}, threading.Event()):
                events.append(ev)
        self.assertTrue([x for kind, x in events if kind == "ping" and x and x["state"] == "recovering"])
        self.assertEqual(self.state.read_text(), "lost twice")
        self.assertEqual(self.request()[-1][1]["completion_tokens"], 1)
        self.assertIs(self.e.proc, old)
        self.assertIsNone(old.poll())
        self.assertIsNone(self.e.stage_leaving)

    def test_an_end_from_the_remote_stage_does_not_weaken_the_drafting(self):
        """An engine that ended because its worker was lost is not counted towards the cautious start; its own ends are
        (two in a day), and then a pool's server starts it weaker while engine.spawn stays whole."""
        self.svc.pool, spawn = types.SimpleNamespace(), self.e.spawn[1]
        for own, times in ((False, 3), (True, 2)):
            for i in range(times):
                self.state.unlink(missing_ok=True)
                self.svc._crash_times = []
                self.lose_the_link()
                self.assertTrue(self.e.stage_end)
                self.e.stage_end = not own
                self.request()
                self.assertFalse(self.e.stage_end)
                weak = own and i == 1
                self.assertEqual(self.e.spawn[1], spawn)
                self.assertEqual("--suffix-draft" in self.e.start_spawn()[1], weak)

    def test_a_start_that_cannot_reach_its_worker_is_an_end_from_the_remote_stage(self):
        from serve.server import EngineDied
        self.e.close()
        self.e.spawn = (self.e.spawn[0], self.e.spawn[1] + ["--no-worker"], *self.e.spawn[2:])
        with self.assertRaises(EngineDied):
            self.e.restart(tries=1)
        self.assertTrue(self.e.stage_end)

    def test_restart_before_the_first_look(self):
        """The Monitor opened after the engine was started again: that start's link is a reconnect all the same."""
        self.lose_the_link()
        self.assertIsNotNone(self.e.stage_err)
        self.request()                                              # the next request starts the engine again
        self.assertIsNone(self.e.stage_err)                         # the earlier process's ERR is not this one's
        w = self.svc.metrics(workers=True)["stages"]["workers"][0]
        self.assertEqual((w["state"], w["reconnects"], w["error"]), ("connected", 1, None))

    def test_an_err_of_the_old_process_while_starting_again(self):
        """The earlier process's pump can write its ERR until the new process is started: not this one's."""
        import serve.server as server
        real = server.popen

        def popen(*a, **kw):
            self.e.stage_err = ("remote stage: the peer closed the connection", time.time(), 1 << 30)   # (late)
            return real(*a, **kw)
        with mock.patch.object(server, "popen", popen):
            self.e.restart()
        self.assertIsNone(self.e.stage_err)

    def test_a_start_after_a_line_that_never_ended(self):
        """An engine that died mid-line: the next start line begins a line of its own all the same."""
        self.e.close()
        with open(self.e.log_path, "ab") as f:
            f.write(b"loading 45%")
        self.e.restart()
        log = Path(self.e.log_path).read_bytes()
        self.assertEqual(log[self.e.log_start - 1:self.e.log_start], b"\n")
        self.assertTrue(log[self.e.log_start:].startswith(b"[strata] "))
        self.assertIn(b"\nloading 45%\r\n" if os.name == "nt" else b"\nloading 45%\n", log)


if __name__ == "__main__":
    unittest.main()
