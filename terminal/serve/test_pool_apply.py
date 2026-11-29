"""serve/pool_apply.py: applying a saved pool, with stand-in agents and a stand-in engine (no hardware)."""
from __future__ import annotations

import contextlib
import copy
import io
import json
import shutil
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, serve
from serve import pool, pool_apply

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import pool_check  # noqa: E402
import pool_estimate  # noqa: E402
import pool_members  # noqa: E402
import stage_node as sn  # noqa: E402
import stage_ship  # noqa: E402

TEMPLATE = Path(__file__).parent / "chat_template.jinja"
HERE, S2, S3 = "9f2c41d07a3be118", "40c1e2aa90b7d355", "77aa00bb11cc22dd"
FPS = {S2 + "0" * 48, S3 + "0" * 48}
MODEL = {"dir": "owner--m", "native": "m.gguf", "pack": "pk", "profile": "p.bin"}
FACTS = {"layers": 48, "experts": 256, "slot_bytes": "1", "layer_arena_bytes": "1"}
ARGS = ["--native", "m.gguf", "--pack", "pk", "--expert-profile", "p.bin", "--prefill", "2944", "--max-context",
        "131072", "--conversation-cache-mib", "2048", "--layer-split", "30", "--split-device", "0", "--remote-stage",
        "192.0.2.12:7841"]


class Agents:
    """Stand-in node agents by PC name: /info with the release and the ports, /fetch with no job, /start and /stop
    changing the ports, or what `say` holds for (PC, path).  Every call goes into `calls` as (PC, path, body)."""

    def __init__(self, calls: list):
        self.calls, self.say, self.timeouts = calls, {}, []
        self.ports = {"Server 2": {"7841": {"running": True, "supervised": True, "begin": 30, "end": None}},
                      "PC 3": {}}

    def call(self, node, path, body=None, timeout=900, **kw):
        path = path.split("?")[0]
        self.calls.append((node.name, path, body))
        self.timeouts.append((path, timeout))
        said = self.say.get((node.name, path))
        if said is not None:
            return said(body) if callable(said) else said
        ports = self.ports.setdefault(node.name, {})
        if path == "/info":
            return {"ok": True, "engine": sn.release(), "ports": copy.deepcopy(ports)}
        if path == "/start":
            ports[str(body["port"])] = {"running": True, "supervised": True, "begin": body["begin"],
                                        "end": body.get("end")}
            return {"ok": True, "seconds": 1}
        if path == "/stop":
            ports.pop(str(body["port"]), None)
        return {"ok": True, "fetch": None}


class Engine(MockEngine):
    """A stand-in main engine: unload and every restart (with its args and env) go into `calls`; `fail` restarts raise,
    and with `hang` a restart says READY only when it is ended (it never does)."""

    def __init__(self, spawn: tuple, calls: list):
        super().__init__(ByteTokenizer(), "x")
        self.spawn, self.calls, self.up, self.fail, self.hang = spawn, calls, True, 0, False
        self.ended = threading.Event()

    def alive(self) -> bool:
        return self.up

    def unload(self) -> None:
        self.up = False
        self.calls.append((pool_check.MAIN, "unload", None))
        self.ended.set()

    def restart(self, tries: int = 3) -> None:
        self.calls.append((pool_check.MAIN, "restart", (list(self.spawn[1]), dict(self.spawn[4]), tries)))
        if self.hang:
            self.ended.clear()
            self.ended.wait(30)
            raise RuntimeError("ended before READY")
        if self.fail:
            self.fail -= 1
            raise RuntimeError("the engine did not start")
        self.up = True


class Setup(unittest.TestCase):
    """A serving pool of Main PC and Server 2 at cut 30 (Pool A), with PC 3 on standby, and two saved drafts: Pool B
    (cut 32) and Pool C (Main PC and PC 3 at cut 30)."""

    def setUp(self):
        self.tmp = t = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, t, True)
        nodes = [{"name": name, "fingerprint": pid + "0" * 48, "agent": f"https://{short}.example:7840",
                  "host": host, "port": 7841, "model": MODEL}
                 for name, pid, short, host in (("Server 2", S2, "s2", "192.0.2.12"), ("PC 3", S3, "pc3", "192.0.2.13"))]
        (t / "cluster.json").write_text(json.dumps({"tls_dir": str(t), "nodes": nodes}))
        env = {"STRATA_STAGE_TLS": str(t), "STRATA_REMOTE_TIMING": "1"}
        self.cfg = {"exe": "strata", "cwd": str(t), "model_name": "m-stages", "args": ARGS, "env": env,
                    "log": str(t / "main-engine.log"), "stage_agents": True, "pool": str(t / "cluster.json"),
                    "pool_cuts": [30], "pool_members": [S2], "pool_facts": FACTS, "pool_args": ARGS}
        (t / "main.json").write_text(json.dumps(self.cfg, indent=1))
        self.old = [{"name": "Server 2", "agent": "https://s2.example:7840", "begin": 30, "port": 7841, "prefill": 2944,
                     "cache": "auto", "extra": ["--max-context", "131072"], "model": MODEL}]
        (t / "nodes.json").write_text(json.dumps(self.old, indent=1))
        self.links = [{"a": HERE, "b": b, "at": int(time.time()), "kind": "lan",
                       "rtt_ms": {"median": 0.4, "p90": 0.5, "loss": 0.0, "n": 20}, "mbit": {"32": [940.0, 940.0]}}
                      for b in (S2, S3)]
        self.facts = {pid: {"info": {"ram_mib": 65536}} for pid in (HERE, S2, S3)}
        (t / "check.json").write_text(json.dumps({"v": 1, "pcs": self.facts, "links": self.links}))
        self.pools = [{"name": "Pool A", "model": "m", "pcs": [HERE, S2], "cuts": [30], "path": "chain"},
                      {"name": "Pool B", "model": "m", "pcs": [HERE, S2], "cuts": [32], "path": "chain"},
                      {"name": "Pool C", "model": "m", "pcs": [HERE, S3], "cuts": [30], "path": "chain"}]
        self.save_pools()
        self.calls, self.why, self.lacking, self.trusted = [], "needs test", [], set(FPS)
        self.agents = Agents(self.calls)
        self.engine = Engine(("strata", ARGS + ["--draft-costs", "1"], str(t), None, dict(env), False, None),
                             self.calls)
        self.svc = Service(self.engine, ByteTokenizer(), ChatTemplate(TEMPLATE), model_name="m")
        self.svc.config_path = str(t / "main.json")
        self.p = pool.Pool(self.svc, t / "cluster.json", FACTS, [30], self.cfg, copy.deepcopy(self.cfg), t / "main.json")
        self.svc.pool = self.p
        for patch in (mock.patch.object(sn, "own_id", return_value=HERE),
                      mock.patch.object(sn, "accepted_certs", return_value=[]),
                      mock.patch.object(sn, "fingerprints", side_effect=lambda certs: set(self.trusted)),
                      mock.patch.object(sn, "tls_context"), mock.patch.object(sn, "client_context"),
                      mock.patch.object(pool_members, "trusted", side_effect=lambda d: set(self.trusted)),
                      mock.patch.object(pool_check.Node, "call", lambda node, *a, **kw: self.agents.call(node, *a, **kw)),
                      mock.patch.object(stage_ship, "covers", side_effect=lambda ask, *a: ask("data/p.bin") and list(self.lacking)),
                      mock.patch.object(pool, "probed", side_effect=lambda *a: {"why": self.why}),
                      contextlib.redirect_stdout(io.StringIO())):
            patch.__enter__()
            self.addCleanup(patch.__exit__, None, None, None)

    def save_pools(self) -> None:
        (self.tmp / "pools.json").write_text(json.dumps({"v": 1, "pools": self.pools, "standby": []}))

    def files(self) -> dict:
        """Every file of the pool's folder and its text."""
        return {f.name: f.read_text() for f in sorted(self.tmp.iterdir()) if f.is_file()}

    def named(self, name: str) -> dict:
        return next(x for x in self.p.gather()["pools"] if x["name"] == name)


class RefusalTest(Setup):
    """Each refusal, checked before anything stops: its line, no /start, /stop, unload or restart, no file written."""

    def test_every_refusal(self):
        def ring():
            self.pools[1]["path"] = "ring"
            self.save_pools()

        def head():
            self.pools[2]["pcs"] = [S3, HERE]
            self.save_pools()

        def answer(path, said):
            return lambda: self.agents.say.__setitem__(("PC 3", path), said)

        def own_model():
            cluster = json.loads((self.tmp / "cluster.json").read_text())
            del cluster["nodes"][1]["model"]
            (self.tmp / "cluster.json").write_text(json.dumps(cluster))

        def moved():
            self.agents.ports["Server 2"]["7841"]["begin"] = 28

        def relinked():
            self.engine.spawn = (*self.engine.spawn[:1], ARGS + ["--remote-stage", "192.0.2.99:7841"],
                                 *self.engine.spawn[2:])

        def untested(entry):
            def run():
                links = [self.links[0]] + ([{**self.links[1], "error": "refused"}] if entry else [])
                (self.tmp / "check.json").write_text(json.dumps({"v": 1, "pcs": self.facts, "links": links}))
            return run

        def no_ram():
            del self.facts[S3]["info"]["ram_mib"]
            (self.tmp / "check.json").write_text(json.dumps({"v": 1, "pcs": self.facts, "links": self.links}))

        def changed():
            (self.tmp / "main.json").write_text(json.dumps({**self.cfg, "reasoning_effort": "high"}))

        def older():
            del self.p.written["pool_members"]

        rows = [
            ("Pool B", ring, pool_apply.RING),
            ("Pool C", head, pool_apply.HEAD),
            ("Pool A", None, pool_apply.SERVES),
            ("Pool C", lambda: setattr(self, "trusted", {S2 + "0" * 48}), "PC 3 is not approved yet: approve it or "
                                                                           "move it to standby."),
            ("Pool C", answer("/info", {"ok": False, "error": "https://pc3.example:7840: timed out",
                                        "unanswered": True}),
             "PC 3 does not answer: start its agent, then try again."),
            ("Pool C", answer("/info", {"ok": True, "engine": "0.0.1", "ports": {}}),
             f"PC 3 runs release 0.0.1, this PC runs {sn.release() or 'unknown'}: update it first."),
            ("Pool C", lambda: (self.tmp / "main.json").write_text(json.dumps({**self.cfg, "exe": None})),
             pool_apply.NOT_MADE),
            ("Pool C", own_model, pool_apply.OWN_MODEL.format(pc="PC 3")),
            ("Pool C", lambda: self.lacking.append("models/owner--m/m.gguf lacks bytes these layers need"),
             "PC 3 does not hold layers 30 to 47 on its drive: download the model there (stage_fetch.py), then apply."),
            ("Pool C", lambda: self.agents.ports["PC 3"].update({"7841": {"running": False, "supervised": False,
                                                                           "next_restart_at": 5}}),
             "PC 3 already runs a worker on its port that this pool did not start."),
            ("Pool C", moved, pool_apply.OUTSIDE),
            ("Pool B", relinked, pool_apply.OUTSIDE),
            ("Pool C", lambda: setattr(self, "why", "PC 3's RAM cannot hold the experts"),
             "This layout does not fit: PC 3's RAM cannot hold the experts."),
            ("Pool C", lambda: setattr(self.p, "facts", {}), pool_apply.NO_FACTS),
            ("Pool C", no_ram, "PC 3's RAM is not known yet, so the fit cannot be checked: run a link test first."),
            ("Pool C", lambda: setattr(self, "why", pool_estimate.FAILED), pool_apply.FIT_UNKNOWN),
            ("Pool C", lambda: setattr(self, "why", pool_estimate.BAD_CUTS),
             f"This layout does not fit: {pool_estimate.BAD_CUTS}."),
            ("Pool C", untested(False), "The link between Main PC and PC 3 was never tested: run a link test first."),
            ("Pool C", untested(True), "The link between Main PC and PC 3 was never tested: run a link test first."),
            ("Pool C", lambda: setattr(self.svc, "before_load", "free-gpu.sh"), pool_apply.HOOKS),
            ("Pool C", answer("/fetch", {"ok": True, "fetch": {"state": "running"}}),
             "PC 3 is downloading a model: try again when it ends."),
            ("Pool C", answer("/fetch", {"ok": False, "error": "https://pc3.example:7840: timed out",
                                         "unanswered": True}),
             "PC 3 does not answer: start its agent, then try again."),
            ("Pool C", older, pool_apply.OLD_CONFIG),
            ("Pool C", lambda: (self.tmp / "nodes.json").unlink(), pool_apply.OLD_CONFIG),
            ("Pool C", changed, pool_apply.CHANGED),
        ]
        for name, change, line in rows:
            with self.subTest(line=line):
                self.setUp()
                if change:
                    change()
                before = self.files()
                got = pool_apply.refusal(self.p, self.p.gather(), self.named(name))
                self.assertEqual(got, (line, None))
                self.assertEqual([c[1] for c in self.calls if c[1] not in ("/info", "/ranges", "/fetch")], [])
                self.assertEqual(self.files(), before)
                self.doCleanups()

    def test_a_pool_that_can_be_applied(self):
        for name in ("Pool B", "Pool C"):
            line, plan = pool_apply.refusal(self.p, self.p.gather(), self.named(name))
            self.assertIsNone(line)
            self.assertEqual([(r["name"], r["begin"]) for r in plan["reqs"]],
                             [("Server 2", 32)] if name == "Pool B" else [("PC 3", 30)])
            self.assertEqual(plan["cfg"]["pool_cuts"], [32] if name == "Pool B" else [30])
        self.assertEqual({c[1] for c in self.calls}, {"/info", "/ranges", "/fetch"})
        self.assertEqual({t for _, t in self.agents.timeouts}, {pool_apply.ASK_S})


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
