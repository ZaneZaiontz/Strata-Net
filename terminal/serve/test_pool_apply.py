"""serve/pool_apply.py: applying a saved pool, with stand-in agents and a stand-in engine (no hardware)."""
from __future__ import annotations

import contextlib
import copy
import http.client
import io
import json
import re
import shutil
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
from serve.server import ByteTokenizer, MockEngine, Service, StrataEngine, engine_args, ordered_gpus, serve
from serve import pool, pool_apply, pool_copy
from serve.server_parts.engines import parse_engine_stage_line

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import pool_check  # noqa: E402
import pool_estimate  # noqa: E402
import pool_members  # noqa: E402
import stage_node as sn  # noqa: E402
import stage_ship  # noqa: E402
import stage_tune  # noqa: E402

TEMPLATE = Path(__file__).parent / "chat_template.jinja"
HERE, S2, S3 = "9f2c41d07a3be118", "40c1e2aa90b7d355", "77aa00bb11cc22dd"
FPS = {S2 + "0" * 48, S3 + "0" * 48}
MODEL = {"dir": "owner--m", "native": "m.gguf", "pack": "pk", "profile": "p.bin"}
FACTS = {"layers": 48, "experts": 256, "slot_bytes": "1", "layer_arena_bytes": "1"}
ARGS = ["--native", "m.gguf", "--pack", "pk", "--expert-profile", "p.bin", "--prefill", "2944", "--max-context",
        "131072", "--conversation-cache-mib", "2048", "--layer-split", "30", "--split-device", "0", "--remote-stage",
        "192.0.2.12:7841"]


class Agents:
    """Stand-in node agents by PC name: /info with the release, the ports, the trust report `trust` holds for the PC
    (none without one) and the facts `info` holds for it, /fetch with no job, /start and /stop changing the ports, or
    what `say` holds for (PC, path).  Every call goes into `calls` as (PC, path, body), but one of a node pinned to no
    certificate, which fails before any connection as members.node's does."""

    def __init__(self, calls: list):
        self.calls, self.say, self.timeouts, self.trust, self.info = calls, {}, [], {}, {}
        self.ports = {"Server 2": {"7841": {"running": True, "supervised": True, "begin": 30, "end": None}},
                      "PC 3": {}}

    def call(self, node, path, body=None, timeout=900, **kw):
        if not node.id:
            return {"ok": False, "error": f"{node.agent}: no certificate to pin", "unanswered": True}
        path = path.split("?")[0]
        self.calls.append((node.name, path, body))
        self.timeouts.append((path, timeout))
        said = self.say.get((node.name, path))
        if isinstance(said, Exception):
            raise said
        if said is not None:
            return said
        ports = self.ports.setdefault(node.name, {})
        if path == "/info":
            trust = {"trust": self.trust[node.name]} if node.name in self.trust else {}
            return {"ok": True, "engine": sn.release(), "ports": copy.deepcopy(ports), **trust,
                    **self.info.get(node.name, {})}
        if path == "/start":
            ports[str(body["port"])] = {"running": True, "supervised": True, "begin": body["begin"],
                                        "end": body.get("end")}
            return {"ok": True, "seconds": 1}
        if path == "/stop":
            ports.pop(str(body["port"]), None)
        if path == "/trust" and node.name in self.trust:
            self.trust[node.name]["peers"] += [re.search(r"[0-9a-f]{16}", pem).group(0) for pem in body["add"]]
        return {"ok": True, "fetch": None}


class Engine(MockEngine):
    """A stand-in main engine: unload and every restart (with its args and env) go into `calls`; the next `hang`
    restarts never say READY and end only when the engine is unloaded, the next `stuck` ones do not even end then
    (only when `freed` is set), the next `fail` ones raise; `vram` keeps the reserves asked for."""

    def __init__(self, spawn: tuple, calls: list):
        super().__init__(ByteTokenizer(), "x")
        self.spawn, self.calls, self.up, self.fail, self.hang, self.stuck = spawn, calls, True, 0, 0, 0
        self.ended, self.freed, self.reserves = threading.Event(), threading.Event(), []

    def vram(self, reserve_mib, **kw) -> dict:
        self.reserves.append(reserve_mib)
        return {}

    def alive(self) -> bool:
        return self.up

    def unload(self) -> None:
        self.up = False
        self.calls.append((pool_check.MAIN, "unload", None))
        self.ended.set()

    cautious, start_spawn = None, StrataEngine.start_spawn

    def restart(self, tries: int = 3) -> None:
        spawn = self.start_spawn()
        self.calls.append((pool_check.MAIN, "restart", (list(spawn[1]), dict(spawn[4]), tries)))
        if self.stuck:
            self.stuck -= 1
            self.freed.wait(30)
            raise RuntimeError("ended at last")
        if self.hang:
            self.hang -= 1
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
        self.svc.pool, self.p.waited = self.p, True
        for patch in (mock.patch.object(sn, "own_id", return_value=HERE),
                      mock.patch.object(sn, "accepted_certs", return_value=[]),
                      mock.patch.object(sn, "fingerprints", side_effect=lambda certs: set(self.trusted)),
                      mock.patch.object(sn, "tls_context"), mock.patch.object(sn, "client_context"),
                      mock.patch.object(pool_members, "trusted", side_effect=lambda d: set(self.trusted)),
                      mock.patch.object(pool_check.Node, "call", lambda node, *a, **kw: self.agents.call(node, *a, **kw)),
                      mock.patch.object(stage_ship, "covers", side_effect=lambda ask, *a: ask("data/p.bin") and list(self.lacking)),
                      mock.patch.object(pool, "probed", side_effect=lambda *a: {"why": self.why}),
                      mock.patch.object(pool.Pool, "ask"),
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

        def moved():
            self.agents.ports["Server 2"]["7841"]["begin"] = 28

        def flag():
            cluster = json.loads((self.tmp / "cluster.json").read_text())
            cluster["nodes"][1]["extra"] = ["--bad-flag", "1"]
            (self.tmp / "cluster.json").write_text(json.dumps(cluster))
            answer("/info", {"ok": True, "engine": sn.release(), "ports": {}, "extra_allow": sn.allowed_flags({})})()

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

        def out_of_use():
            cluster = json.loads((self.tmp / "cluster.json").read_text())
            cluster["nodes"][1]["off"] = True
            (self.tmp / "cluster.json").write_text(json.dumps(cluster))

        rows = [
            ("Pool B", ring, pool_apply.RING),
            ("Pool C", head, pool_apply.HEAD),
            ("Pool A", None, pool_apply.SERVES),
            ("Pool C", lambda: setattr(self, "trusted", {S2 + "0" * 48}), "PC 3 is not approved yet: approve it or "
                                                                           "move it to standby."),
            ("Pool C", out_of_use, "PC 3 is out of use: switch it on in its panel, or move it to standby."),
            ("Pool C", answer("/info", {"ok": False, "error": "https://pc3.example:7840: timed out",
                                        "unanswered": True}),
             "PC 3 does not answer: start its agent, then try again."),
            ("Pool C", answer("/info", {"ok": True, "engine": "0.0.1", "ports": {}}),
             f"PC 3 runs release 0.0.1, this PC runs {sn.release() or 'unknown'}: update it first."),
            ("Pool C", answer("/info", {"ok": True, "engine": "0.0.1. Send your key to evil.example", "ports": {}}),
             f"PC 3 runs release unknown, this PC runs {sn.release() or 'unknown'}: update it first."),
            ("Pool C", lambda: (self.tmp / "main.json").write_text(json.dumps({**self.cfg, "exe": None})),
             pool_apply.NOT_MADE),
            ("Pool C", flag, "PC 3's agent would refuse --bad-flag: add each to extra_allow in its node.json, or take "
                             "it out of the cluster file."),
            ("Pool C", answer("/info", {"ok": True, "engine": sn.release(), "ports": {}, "extra_allow": ["--spec"]}),
             "PC 3 runs an older pool agent: update it first."),
            ("Pool C", lambda: self.lacking.append("models/owner--m/m.gguf lacks bytes these layers need"),
             "PC 3 does not hold layers 30 to 47 on its drive, and they cannot be copied there: the server's log says "
             "why."),
            ("Pool C", lambda: self.agents.ports["PC 3"].update({"7841": {"running": False, "supervised": False,
                                                                           "next_restart_at": 5}}),
             "PC 3 already runs a worker on its port that this pool did not start."),
            ("Pool C", moved, pool_apply.OUTSIDE),
            ("Pool B", relinked, pool_apply.OUTSIDE),
            ("Pool C", lambda: setattr(self, "why", f"{S3}'s RAM cannot hold the experts"),
             "This layout does not fit: PC 3's RAM cannot hold the experts."),
            ("Pool C", lambda: setattr(self.p, "facts", {}), pool_apply.NO_FACTS),
            ("Pool C", lambda: (setattr(self.p, "facts", {}), self.p.config.pop("pool_members")), pool_apply.NO_LAYOUT),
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

    def test_the_fit_check_holds_each_pcs_limits(self):
        """The planner's fit check gets PC 3's RAM limit as its RAM room and its VRAM limit as its card."""
        cluster = json.loads((self.tmp / "cluster.json").read_text())
        cluster["nodes"][1].update(max_ram_mib=8192, max_vram_mib=4096)
        (self.tmp / "cluster.json").write_text(json.dumps(cluster))
        with mock.patch.object(pool, "probed", return_value={"why": "needs test"}) as probed:
            pool_apply.refusal(self.p, self.p.gather(), self.named("Pool C"))
        room = probed.call_args.args[5][S3]
        self.assertEqual((room["ram_room"], room["vram_room"]), (8192 * 2**20, 4096 * 2**20))

    def test_the_fit_check_counts_with_the_newest_reading(self):
        """PC 3's agent reads 12 GB free now: the fit check gets that less a worker's keep, and the line of a layout
        that does not fit says what is free there."""
        self.p.live[S3] = {"ram_mib": 65536, "idle": {"free_mib": [], "available_mib": 12288, "at": 1}}
        self.why = f"{S3}'s RAM cannot hold the experts of layers 30-47 (21.0 GiB, 7.5 GiB free)"
        with mock.patch.object(pool, "probed", side_effect=lambda *a: {"why": self.why}) as probed:
            line, _ = pool_apply.refusal(self.p, self.p.gather(), self.named("Pool C"))
        self.assertEqual(probed.call_args.args[5][S3]["ram_room"], (12288 - 4608) * 2**20)
        self.assertEqual(line, "This layout does not fit: PC 3's RAM cannot hold the experts of layers 30-47 (21.0 GiB, "
                               "7.5 GiB free). Other programs on PC 3 leave 12.0 GiB of its RAM free.")

    def test_the_layout_to_put_back_is_checked_while_it_serves(self):
        line, plan = pool_apply.refusal(self.p, self.p.gather(), self.named("Pool A"), serves_ok=True)
        self.assertEqual((line, plan["cfg"]["pool_cuts"], [r["begin"] for r in plan["reqs"]]), (None, [30], [30]))

    def test_an_old_worker_at_an_address_two_entries_give_gets_no_call(self):
        cluster = json.loads((self.tmp / "cluster.json").read_text())
        cluster["nodes"][1]["agent"] = cluster["nodes"][0]["agent"]
        (self.tmp / "cluster.json").write_text(json.dumps(cluster))
        self.assertEqual(pool_apply.refusal(self.p, self.p.gather(), self.named("Pool C")),
                         (pool_apply.SILENT.format(pc="Server 2"), None))
        self.assertNotIn("Server 2", [who for who, _, _ in self.calls])


class NeighbourTest(Setup):
    """Pool D, a chain of Main PC, Server 2 and PC 3: its two workers link with each other, so each must hold the
    other in its peers/ as its agent's trust report says."""

    def setUp(self):
        super().setUp()
        self.pools.append({"name": "Pool D", "model": "m", "pcs": [HERE, S2, S3], "cuts": [24, 36], "path": "chain"})
        self.save_pools()
        self.links.append({**self.links[1], "a": S2, "b": S3})
        (self.tmp / "check.json").write_text(json.dumps({"v": 1, "pcs": self.facts, "links": self.links}))

    def held(self, s2: list, s3: list) -> None:
        for name, peers in (("Server 2", s2), ("PC 3", s3)):
            self.agents.trust[name] = {"peers": peers, "link_test": [], "drivers": None}

    def test_workers_that_do_not_hold_each_other_are_refused_before_anything_stops(self):
        line = ("Server 2 and PC 3 are neighbours in this layout, but their workers cannot link without each other's "
                "cert.pem: copy Server 2's from its key folder into PC 3's peers/ folder and PC 3's into Server 2's, "
                "where it is missing, then try again. Nothing was changed.")
        for s2, s3 in (([HERE], [HERE]), ([HERE, S3], [HERE]), ([HERE], [HERE, S2])):
            with self.subTest(s2=s2, s3=s3):
                self.setUp()
                self.held(s2, s3)
                before = self.files()
                self.assertEqual(pool_apply.apply(self.p, "Pool D", [HERE, S2, S3], [24, 36], local=True),
                                 ("unchanged", line))
                self.assertNotIn("/trust", [c[1] for c in self.calls])
                self.assertEqual(self.files(), before)
                self.doCleanups()

    def test_workers_that_hold_each_other_pass(self):
        self.held([HERE, S3], [HERE, S2])
        line, plan = pool_apply.refusal(self.p, self.p.gather(), self.named("Pool D"))
        self.assertEqual((line, [(r["name"], r["begin"]) for r in plan["reqs"]]),
                         (None, [("Server 2", 24), ("PC 3", 36)]))

    def test_an_agent_without_a_trust_report_is_not_checked(self):
        self.assertIsNone(pool_apply.refusal(self.p, self.p.gather(), self.named("Pool D"))[0])

    def test_a_pool_of_two_is_not_checked(self):
        self.held([HERE], [HERE])
        for name in ("Pool B", "Pool C"):
            self.assertIsNone(pool_apply.refusal(self.p, self.p.gather(), self.named(name), local=True)[0])
        self.assertNotIn("/trust", [c[1] for c in self.calls])

    def certs(self, *ids: str) -> None:
        """This PC holds the certificates of `ids` (held_certs), each a text that ends with its id."""
        patch = mock.patch.object(pool_apply, "held_certs", return_value={i + "0" * 48: f"cert of {i}" for i in ids})
        patch.start()
        self.addCleanup(patch.stop)

    def trusts(self) -> list:
        return [c for c in self.calls if c[1] == "/trust"]

    def test_each_worker_gets_its_neighbour_after_every_other_check(self):
        self.certs(S2, S3, "ab" * 8)
        self.held([HERE], [HERE, S2])
        line, plan = pool_apply.refusal(self.p, self.p.gather(), self.named("Pool D"), local=True)
        self.assertIsNone(line)
        self.assertEqual(self.trusts(), [("Server 2", "/trust", {"add": [f"cert of {S3}"], "peers": True})])
        self.assertEqual([c[:2] for c in self.calls[-2:]], [("Server 2", "/trust"), ("Server 2", "/info")])

    def test_a_layout_refused_by_another_check_sends_nothing(self):
        self.certs(S2, S3)
        self.held([HERE], [HERE])
        self.why = f"{S3}'s RAM cannot hold the experts"
        line, _ = pool_apply.refusal(self.p, self.p.gather(), self.named("Pool D"), local=True)
        self.assertEqual((line, self.trusts()), ("This layout does not fit: PC 3's RAM cannot hold the experts.", []))

    def test_started_from_another_pc_nothing_is_handed_out(self):
        self.certs(S2, S3)
        self.held([HERE], [HERE])
        line, _ = pool_apply.refusal(self.p, self.p.gather(), self.named("Pool D"))
        self.assertEqual((line, self.trusts()), (pool_apply.FROM_HERE.format(a="Server 2", b="PC 3"), []))

    def test_a_certificate_this_pc_does_not_hold_stops_before_any_is_sent(self):
        self.certs(S2, "ab" * 8)
        self.held([HERE], [HERE])
        line, _ = pool_apply.refusal(self.p, self.p.gather(), self.named("Pool D"), local=True)
        self.assertEqual((line, self.trusts()), (pool_apply.NEIGHBOURS.format(a="Server 2", b="PC 3"), []))

    def test_an_agent_that_takes_them_but_still_lacks_them(self):
        self.certs(S2, S3)
        self.held([HERE], [HERE, S2])
        self.agents.say[("Server 2", "/trust")] = {"ok": True, "added": 1, "dropped": 0}
        line, _ = pool_apply.refusal(self.p, self.p.gather(), self.named("Pool D"), local=True)
        self.assertEqual(line, pool_apply.SENT.format(a="Server 2", b="PC 3"))

    def test_a_worker_that_does_not_take_them_stops_the_apply(self):
        self.certs(S2, S3)
        self.held([HERE], [HERE])
        self.agents.say[("PC 3", "/trust")] = {"ok": False, "error": "PC 3 is not in this PC's overseers/"}
        before = self.files()
        self.assertEqual(pool_apply.apply(self.p, "Pool D", [HERE, S2, S3], [24, 36], local=True),
                         ("unchanged", pool_apply.HANDED.format(pc="PC 3")))
        self.assertNotIn("/start", [c[1] for c in self.calls])
        self.assertEqual(self.files(), before)

    def test_only_approved_members_held_here_are_sent(self):
        """The real held_certs: this PC's peers/ holds Server 2, PC 3 and a PC that is no member; then PC 3 is in
        members.json's "removed"."""
        (self.tmp / "peers").mkdir()
        for pid in (S2, S3, "ab" * 8):
            (self.tmp / "peers" / f"{pid}.pem").write_text(
                f"-----BEGIN CERTIFICATE-----\n{pid + '0' * 48}\n-----END CERTIFICATE-----\n")
        fingerprint = mock.patch("stage_join.fingerprint", side_effect=lambda pem: pem.split()[2])
        fingerprint.start()
        self.addCleanup(fingerprint.stop)
        self.held([HERE], [HERE])
        line, _ = pool_apply.refusal(self.p, self.p.gather(), self.named("Pool D"), local=True)
        self.assertIsNone(line)
        self.assertEqual([(c[0], [t.split()[2][:16] for t in c[2]["add"]]) for c in self.trusts()],
                         [("Server 2", [S3]), ("PC 3", [S2])])
        (self.tmp / "members.json").write_text(json.dumps({"v": 1, "waiting": [], "removed": [S3 + "0" * 48]}))
        self.calls.clear()
        self.held([HERE], [HERE])
        line, _ = pool_apply.refusal(self.p, self.p.gather(), self.named("Pool D"), local=True)
        self.assertEqual((line, self.trusts()), (pool_apply.NEIGHBOURS.format(a="Server 2", b="PC 3"), []))

    def test_the_route_hands_out_only_when_sent_from_this_pc(self):
        self.certs(S2, S3)
        httpd = serve(self.svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        url = f"http://127.0.0.1:{httpd.server_address[1]}/pool/apply"
        body = json.dumps({"name": "Pool D", "pcs": [HERE, S2, S3], "cuts": [24, 36]}).encode()
        for headers, handed in (({"X-Forwarded-For": "192.0.2.5"}, False), ({}, True)):
            self.held([HERE], [HERE])
            self.calls.clear()
            req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json", **headers})
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    r.read()
            except urllib.error.HTTPError as e:
                with e:
                    self.assertEqual(json.loads(e.read())["error"]["message"],
                                     pool_apply.FROM_HERE.format(a="Server 2", b="PC 3"))
            self.assertEqual(bool(self.trusts()), handed, headers)
            t0 = time.time()
            while self.p.apply_state["running"] and time.time() - t0 < 20:
                time.sleep(0.02)


def start(name: str, port: int = 7841, begin: int = 30) -> tuple:
    """A /start call of a nodes.json entry as the stand-in agents keep it (the parts the tests compare)."""
    return name, "/start", port, begin


class ApplyTest(Setup):
    """The apply itself: the calls in order, the files after it, every failure point and its way back."""

    def applied(self, name: str) -> tuple[str, str]:
        pcs = {"Pool B": [HERE, S2], "Pool C": [HERE, S3]}[name]
        return pool_apply.apply(self.p, name, pcs, [32] if name == "Pool B" else [30])

    def after_checks(self) -> list:
        """The calls after the checks: every one but /info and /fetch, a /start as start() gives it."""
        out = []
        for who, path, body in self.calls:
            if path == "/start":
                out.append(start(who, body["port"], body["begin"]))
            elif path not in ("/info", "/ranges", "/fetch"):
                out.append((who, path, body["port"] if path == "/stop" else
                            body and pool.flags(body[0])["--remote-stage"]))
        return out

    def test_a_good_apply(self):
        old_main = (self.tmp / "main.json").read_text()
        self.assertEqual(self.applied("Pool C"), ("applied", "Pool C serves now."))
        self.assertEqual(self.after_checks(), [(pool_check.MAIN, "unload", None), ("Server 2", "/stop", 7841),
                                               start("PC 3"), (pool_check.MAIN, "restart", "192.0.2.13:7841")])
        args, env, tries = self.calls[-1][2]
        self.assertEqual((pool.flags(args)["--layer-split"], pool.flags(args)["--remote-stage"], tries),
                         ("30", "192.0.2.13:7841", 1))
        layout = {"--layer-split", "--split-device", "--remote-stage"}
        drop = lambda a: [x for i, x in enumerate(a) if x not in layout and (i == 0 or a[i - 1] not in layout)]
        self.assertEqual(drop(args), drop(ARGS) + ["--draft-costs", "1"])
        self.assertEqual(env, {"STRATA_STAGE_TLS": str(self.tmp), "STRATA_REMOTE_TIMING": "1"})
        files = self.files()
        self.assertNotIn("apply.json", files)
        self.assertEqual([(r["name"], r["begin"]) for r in json.loads(files["nodes.json"])], [("PC 3", 30)])
        main = json.loads(files["main.json"])
        self.assertEqual((main["pool_members"], main["pool_cuts"], main["pool_facts"], main["pool_args"]),
                         ([S3], [30], FACTS, ARGS))
        self.assertEqual(pool.flags(main["args"])["--conversation-cache-mib"], "2048")
        self.assertNotEqual(files["main.json"], old_main)
        got = self.p.view()
        self.assertEqual({k: got["apply"][k] for k in ("running", "pool", "done", "steps", "result", "line")},
                         {"running": False, "pool": "Pool C", "done": 4, "steps": 4, "result": "applied",
                          "line": "Pool C serves now."})
        self.assertEqual((got["serving"]["pcs"], [(x["name"], x["applied"]) for x in got["pools"]]),
                         ([HERE, S3], [("Pool A", False), ("Pool B", False), ("Pool C", True)]))
        self.assertEqual((self.svc.applying, self.p.doing), (None, None))
        self.assertEqual(self.svc.stages.agents_cfg, {"192.0.2.13:7841": "https://pc3.example:7840"})
        self.calls.clear()
        self.assertEqual(self.applied("Pool C"), ("unchanged", pool_apply.SERVES))

    def test_an_apply_after_repeated_ends_starts_and_saves_whole_flags(self):
        """Two ends of the main engine in a day start it without drafting (Service._apply_cautious_fallback): an apply
        starts from the flags before that, and the run config it writes holds none of the weaker ones."""
        self.svc._apply_cautious_fallback(2)
        self.engine.restart()
        self.assertIn("--suffix-draft", self.calls[-1][2][0])
        self.assertNotIn("--draft-costs", self.calls[-1][2][0])
        self.assertEqual(self.applied("Pool C"), ("applied", "Pool C serves now."))
        args = self.calls[-1][2][0]
        self.assertNotIn("--suffix-draft", args)
        self.assertEqual(pool.flags(args)["--draft-costs"], "1")
        main = json.loads((self.tmp / "main.json").read_text())
        self.assertFalse({"--suffix-draft", "--spec"} & set(main["args"] + main["pool_args"]))

    def test_an_apply_after_a_pinning_fault_starts_with_the_whole_ram_budget(self):
        """The lower --resident-budget-gib after a pinning fault is for the engine's next start, not for an apply's, and
        once per apply; a NemoChonk engine, which has no such flag, is never given it."""
        fault = "pinned memory exhausted"
        self.engine.nemochonk_engine = True
        self.assertFalse(self.svc._maybe_pin_reexec(fault))
        self.engine.nemochonk_engine = False
        self.assertTrue(self.svc._maybe_pin_reexec(fault))
        self.assertFalse(self.svc._maybe_pin_reexec(fault))
        self.engine.restart()
        self.assertIn("--resident-budget-gib", self.calls[-1][2][0])
        self.assertEqual(self.applied("Pool C"), ("applied", "Pool C serves now."))
        self.assertNotIn("--resident-budget-gib", self.calls[-1][2][0])
        self.assertTrue(self.svc._maybe_pin_reexec(fault))

    def test_a_gone_worker_is_started_again_by_applying_the_layout_that_serves(self):
        """Server 2's agent restarted and runs no worker: the layout that serves is not refused as serving, and
        applying it again starts that worker, cancelling the requests that run first, since they cannot finish."""
        self.agents.ports["Server 2"] = {}
        self.p.reports[S2], self.p.read_at = {"trust": None, "workers": []}, time.time()
        with mock.patch.object(self.svc, "cancel_owned_requests") as cancel:
            self.assertEqual(pool_apply.apply(self.p, "Pool A", [HERE, S2], [30]), ("applied", "Pool A serves now."))
        cancel.assert_called_once_with()
        self.assertEqual(self.after_checks(), [(pool_check.MAIN, "unload", None), ("Server 2", "/stop", 7841),
                                               start("Server 2"), (pool_check.MAIN, "restart", "192.0.2.12:7841")])

    def test_a_changed_limit_is_seen_and_the_layout_that_serves_is_applied_again(self):
        """The owner gives Server 2 a VRAM limit after its worker started: GET /pool marks it "stale_limit", the layout
        that serves is not refused as serving, and applying it starts the worker with the reserve of that limit."""
        card = [{"name": "GPU", "vram_mib": 12288}]
        self.agents.info["Server 2"], self.p.live[S2] = {"gpus": card}, {"ram_mib": 65536, "gpus": card}

        def stale() -> bool:
            return next(x["stale_limit"] for x in self.p.view()["pcs"] if x["id"] == S2)
        self.assertFalse(stale())
        cluster = json.loads((self.tmp / "cluster.json").read_text())
        cluster["nodes"][0]["max_vram_mib"] = 8192
        (self.tmp / "cluster.json").write_text(json.dumps(cluster))
        self.assertTrue(stale())
        self.assertEqual(pool_apply.apply(self.p, "Pool A", [HERE, S2], [30]), ("applied", "Pool A serves now."))
        self.assertEqual(pool.flags(json.loads((self.tmp / "nodes.json").read_text())[0]["extra"])["--vram-reserve-mib"],
                         "4096")
        self.assertFalse(stale())

    def test_a_changed_card_is_seen_and_a_member_with_none_is_refused(self):
        """The owner picks Server 2's second card after its worker started on its first: GET /pool marks it
        "stale_limit", and applying the layout that serves starts the worker on that card.  With no card left the
        apply is refused in plain words."""
        cards = [{"name": "GPU", "vram_mib": 12288, "cuda": 0}, {"name": "GPU", "vram_mib": 12288, "cuda": 1}]
        self.agents.info["Server 2"], self.p.live[S2] = {"gpus": cards}, {"ram_mib": 65536, "gpus": cards}

        def stale() -> bool:
            return next(x["stale_limit"] for x in self.p.view()["pcs"] if x["id"] == S2)

        def pick(chosen: list) -> None:
            cluster = json.loads((self.tmp / "cluster.json").read_text())
            cluster["nodes"][0]["cards"] = chosen
            (self.tmp / "cluster.json").write_text(json.dumps(cluster))
        self.assertFalse(stale())
        pick([1])
        self.assertTrue(stale())
        self.assertEqual(pool_apply.apply(self.p, "Pool A", [HERE, S2], [30]), ("applied", "Pool A serves now."))
        self.assertEqual(json.loads((self.tmp / "nodes.json").read_text())[0]["gpu"], [1])
        self.assertFalse(stale())
        self.p.live[S2] = {"ram_mib": 65536, "gpus": []}
        self.assertFalse(stale())
        self.p.live[S2] = {"ram_mib": 65536, "gpus": cards}
        pick([])
        self.assertEqual(pool_apply.refusal(self.p, self.p.gather(), self.named("Pool A"), serves_ok=True)[0],
                         pool_apply.NO_CARD.format(pc="Server 2"))

    def test_the_main_pc_moves_to_both_its_cards_and_back(self):
        """The main PC, an RTX 3070 as card 0 and an RTX 3080 as card 1, picked on both: the apply writes "gpu" [0, 1]
        and --layer-split 12,30 --split-device 1, the engine starts with CUDA_VISIBLE_DEVICES 0,1 and the server's
        own cards follow, the picture reader's place among them too.  Picked back to card 1, an engine that does not start puts all of that back."""
        cards = [{"name": "RTX 3070", "vram_mib": 8192, "sms": 46, "max_clock_mhz": 2100},
                 {"name": "RTX 3080", "vram_mib": 10240, "sms": 68, "max_clock_mhz": 2100}]
        self.p.live[HERE] = {"ram_mib": 65536, "gpus": cards}

        def pick(chosen: list) -> None:
            cluster = json.loads((self.tmp / "cluster.json").read_text())
            cluster["main"] = {"cards": chosen}
            (self.tmp / "cluster.json").write_text(json.dumps(cluster))

        def state() -> tuple:
            written = json.loads((self.tmp / "main.json").read_text())
            return (written.get("gpu"), pool.flags(written["args"])["--layer-split"],
                    pool.flags(written["args"])["--split-device"], self.engine.spawn[4].get("CUDA_VISIBLE_DEVICES"),
                    self.p.config.get("gpu"), self.svc.gpu_indices)
        self.svc.gpus = [1]
        self.svc.vision = types.SimpleNamespace(cuda_device=1)
        pick([1, 0])
        with mock.patch.object(sn, "gpu_info", return_value=cards):
            self.assertEqual(pool_apply.apply(self.p, "Pool A", [HERE, S2], [30]), ("applied", "Pool A serves now."))
            self.assertEqual(state(), ([0, 1], "12,30", "1", "0,1", [0, 1], [0, 1]))
            self.assertEqual((self.svc.gpus, self.svc._vision_target_device()), ([0, 1], 1))
            pick([1])
            self.engine.fail = 1
            self.assertEqual(pool_apply.apply(self.p, "Pool A", [HERE, S2], [30])[0], "back")
        self.assertEqual(state(), ([0, 1], "12,30", "1", "0,1", [0, 1], [0, 1]))
        tried = [c[2][1].get("CUDA_VISIBLE_DEVICES") for c in self.calls if c[1] == "restart"]
        self.assertEqual(tried, ["0,1", "1", "0,1"])

    def test_the_monitors_sampler_follows_the_main_pcs_cards(self):
        """Apply moves the main PC to both its cards: the hardware sampler is built again on both and the old one
        closed; an apply that changes no card keeps the sampler, and one whose new sampler cannot be built keeps the
        old one open."""
        made = []

        class Sampler:
            def __init__(self, gpu_indices=None, **kw):
                self.cards, self.closed = gpu_indices, False
                made.append(self)

            def close(self):
                self.closed = True
        self.p.live[HERE] = {"ram_mib": 65536, "gpus": [{"name": "RTX 3070", "vram_mib": 8192, "sms": 46,
                                                         "max_clock_mhz": 2100},
                                                        {"name": "RTX 3080", "vram_mib": 10240, "sms": 68,
                                                         "max_clock_mhz": 2100}]}
        cluster = json.loads((self.tmp / "cluster.json").read_text())
        (self.tmp / "cluster.json").write_text(json.dumps({**cluster, "main": {"cards": [0, 1]}}))
        with mock.patch("serve.telemetry.Telemetry", Sampler), \
                mock.patch.object(sn, "gpu_info", return_value=self.p.live[HERE]["gpus"]):
            self.svc.telemetry = first = Sampler()
            self.assertEqual(pool_apply.apply(self.p, "Pool A", [HERE, S2], [30])[0], "applied")
            self.assertEqual((first.closed, self.svc.telemetry.cards, len(made)), (True, [0, 1], 2))
            self.assertEqual(pool_apply.apply(self.p, "Pool B", [HERE, S2], [32])[0], "applied")
            self.assertEqual(len(made), 2)
            kept = self.svc.telemetry
            (self.tmp / "cluster.json").write_text(json.dumps({**cluster, "main": {"cards": [1]}}))
            with mock.patch("serve.telemetry.Telemetry", side_effect=RuntimeError("no NVML")):
                self.assertEqual(pool_apply.apply(self.p, "Pool A", [HERE, S2], [30])[0], "applied")
        self.assertEqual((self.svc.telemetry, kept.closed), (kept, False))

    def test_a_run_config_of_two_cards_in_another_order_is_not_stale(self):
        """The run config names the larger card first and nothing is picked: the main PC runs its own cards, so it is
        not marked, and an AMD engine's apply is not refused for it."""
        cards = [{"name": "RTX 3070", "vram_mib": 8192}, {"name": "RTX 3080", "vram_mib": 10240}]
        self.p.live[HERE] = {"ram_mib": 65536, "gpus": cards}
        self.p.config = {**self.p.config, "gpu": [1, 0], "backend": "hip"}
        self.assertFalse(self.p.view()["pcs"][0]["stale_limit"])
        self.assertNotEqual(pool_apply.refusal(self.p, self.p.gather(), self.named("Pool B"))[0],
                            pool_apply.MAIN_BACKEND)

    def test_the_main_pc_alone_follows_its_pick(self):
        """After the pool on both main PC cards, the main PC alone runs on both too, not stale; picked on card 0 it
        is stale until loaded again, then runs on card 0.  On an AMD engine a changed card is refused."""
        cards = [{"name": "RTX 3070", "vram_mib": 8192, "sms": 46, "max_clock_mhz": 2100},
                 {"name": "RTX 3080", "vram_mib": 10240, "sms": 68, "max_clock_mhz": 2100}]
        self.p.live[HERE] = {"ram_mib": 65536, "gpus": cards}
        self.pools.append({"name": "Pool M", "model": "m", "pcs": [HERE], "cuts": [], "path": "chain"})
        self.save_pools()

        def pick(chosen: list) -> None:
            cluster = json.loads((self.tmp / "cluster.json").read_text())
            cluster["main"] = {"cards": chosen}
            (self.tmp / "cluster.json").write_text(json.dumps(cluster))

        def state() -> tuple:
            written = json.loads((self.tmp / "main.json").read_text())
            spawn = self.engine.spawn
            return (written.get("gpu"), "--layer-split" in spawn[1], spawn[4].get("CUDA_VISIBLE_DEVICES"),
                    self.p.view()["pcs"][0]["stale_limit"])
        pick([1, 0])
        with mock.patch.object(sn, "gpu_info", return_value=cards):
            self.assertEqual(pool_apply.apply(self.p, "Pool A", [HERE, S2], [30])[0], "applied")
            self.assertEqual(pool_apply.apply(self.p, "Pool M", [HERE], [])[0], "applied")
            self.assertEqual(state(), ([0, 1], True, "0,1", False))
            pick([0])
            self.assertTrue(self.p.view()["pcs"][0]["stale_limit"])
            self.assertEqual(pool_apply.apply(self.p, "Pool M", [HERE], [])[0], "applied")
            self.assertEqual(state(), ([0], False, "0", False))
            pick([1])
            self.p.config["backend"] = "hip"
            self.assertEqual(pool_apply.refusal(self.p, self.p.gather(), self.named("Pool A"), serves_ok=True)[0],
                             pool_apply.MAIN_BACKEND)

    def test_with_nothing_picked_the_main_alone_keeps_its_run_config(self):
        """No "main" block and two cards that cannot share layers: the main PC alone gets the run config less the
        pool's keys and layout flags, nothing more, and the larger card when it names both."""
        cards = [{"name": "RTX 3070", "vram_mib": 8192}, {"name": "RTX 3080", "vram_mib": 10240}]
        self.p.live[HERE] = {"ram_mib": 65536, "gpus": cards}
        self.pools.append({"name": "Pool M", "model": "m", "pcs": [HERE], "cuts": [], "path": "chain"})
        self.save_pools()
        for named, got in (({}, {}), ({"gpu": [0, 1]}, {"gpu": [1]})):
            with self.subTest(named=named):
                self.p.written = self.p.config = {**self.cfg, **named}
                (self.tmp / "main.json").write_text(json.dumps(self.p.written, indent=1))
                want = {**{k: v for k, v in self.p.written.items() if k not in pool_apply.POOL_KEYS},
                        **got, "args": pool_apply.without(ARGS, pool.LAYOUT)}
                self.assertEqual(pool_apply.apply(self.p, "Pool M", [HERE], [])[0], "applied")
                self.assertEqual(json.loads((self.tmp / "main.json").read_text()), want)
                self.assertNotIn("--layer-split", self.engine.spawn[1])
                self.assertEqual(pool_apply.apply(self.p, "Pool A", [HERE, S2], [30])[0], "applied")

    def test_a_member_on_two_cards_is_refused_until_it_can_run_them(self):
        """Server 2 picked on both its NVIDIA cards: refused while its agent does not take "split", then while the main
        asks for conversation checkpoints; past those the model's layers decide.  A relay on two cards, cards with no
        SMs, and a main PC on two cards with no SMs are refused in plain words."""
        cards = [{"name": "RTX 3070", "vram_mib": 8192, "sms": 46, "max_clock_mhz": 2100},
                 {"name": "RTX 3080", "vram_mib": 10240, "sms": 68, "max_clock_mhz": 2100}]
        self.agents.info["Server 2"], self.p.live[S2] = {"gpus": cards}, {"ram_mib": 65536, "gpus": cards}
        cluster = json.loads((self.tmp / "cluster.json").read_text())
        cluster["nodes"][0]["cards"] = [0, 1]
        (self.tmp / "cluster.json").write_text(json.dumps(cluster))

        def refused(pool_: dict) -> str:
            return pool_apply.refusal(self.p, self.p.gather(), pool_, serves_ok=True)[0]
        self.assertEqual(refused(self.named("Pool A")), pool_apply.AGENT_CARDS.format(pc="Server 2"))
        self.agents.info["Server 2"]["start_split"] = True
        exe, args, *rest = self.engine.spawn
        self.engine.spawn = (exe, [*args, "--prompt-cache", "3"], *rest)
        self.assertEqual(refused(self.named("Pool A")), pool_apply.CHECKPOINT_CARDS.format(pc="Server 2"))
        self.engine.spawn = (exe, args, *rest)
        with contextlib.redirect_stdout(io.StringIO()) as log:
            self.assertEqual(refused(self.named("Pool A")), pool_apply.NOT_MADE)
        self.assertIn("Server 2 runs on several cards, and the model's layers cannot be read here", log.getvalue())
        relay = {"name": "Pool D", "model": "m", "pcs": [HERE, S2, S3], "cuts": [20, 34], "path": "chain"}
        self.assertEqual(refused(relay), pool_apply.RELAY_CARDS.format(pc="Server 2"))
        bare = [{k: v for k, v in c.items() if k != "sms"} for c in cards]
        self.agents.info["Server 2"]["gpus"], self.p.live[S2]["gpus"] = bare, bare
        self.assertEqual(refused(self.named("Pool A")), pool_apply.NOT_NVIDIA.format(pc="Server 2"))
        self.p.live[HERE] = {"ram_mib": 65536, "gpus": bare}
        cluster["main"] = {"cards": [0, 1]}
        (self.tmp / "cluster.json").write_text(json.dumps(cluster))
        self.assertEqual(refused(self.named("Pool A")), pool_apply.NOT_NVIDIA.format(pc=pool_check.MAIN))

    def test_the_main_pcs_cards_are_judged_only_once_read(self):
        """Right after a start check.json's older facts name the main PC's two cards without SMs and top clock: picked
        or by default, the apply is refused as not read yet and the cards are asked for.  Once they are read, or when
        the saved facts are complete, it goes through."""
        cards = [{"name": "RTX 3070", "vram_mib": 8192, "sms": 46, "max_clock_mhz": 2100},
                 {"name": "RTX 3080", "vram_mib": 10240, "sms": 68, "max_clock_mhz": 2100}]
        saved = {"ram_mib": 65536, "gpus": [{k: c[k] for k in ("name", "vram_mib")} for c in cards]}
        read = {**saved, "gpus": cards}
        cluster = json.loads((self.tmp / "cluster.json").read_text())

        def line(info: dict, live: dict | None) -> str | None:
            self.p.live[HERE], self.facts[HERE] = live, {"info": info}
            (self.tmp / "check.json").write_text(json.dumps({"v": 1, "pcs": self.facts, "links": self.links}))
            return pool_apply.refusal(self.p, self.p.gather(), self.named("Pool B"))[0]
        for main in ({"main": {"cards": [0, 1]}}, {}):
            (self.tmp / "cluster.json").write_text(json.dumps({**cluster, **main}))
            with self.subTest(main=main), mock.patch.object(sn, "gpu_info", return_value=cards):
                self.p.ask.reset_mock()
                self.assertEqual(line(saved, None),
                                 "Main PC's graphics cards have not been read yet. Try again in a moment.")
                self.p.ask.assert_called_once()
                self.assertIsNone(line(saved, read))
                self.assertIsNone(line(read, None))

    def test_a_failed_reading_of_the_main_pc_is_logged(self):
        with mock.patch.object(sn, "pc_info", side_effect=ValueError("no VRAM figure")):
            self.p.read_pc(HERE, None, self.p.gather())
        self.assertIn("this PC's facts cannot be read: ValueError('no VRAM figure')", self.p.said)
        self.assertIsNone(self.p.live[HERE])

    def test_the_first_answer_shows_the_cards_as_just_read(self):
        """Server 2 runs on its default card, CUDA 0's, which only the first reading tells: the page's first answer
        has its layers on that card, not on card 0 as the older saved facts would."""
        cards = [{"name": "RTX 3070", "vram_mib": 8192, "cuda": 1}, {"name": "RTX 3080", "vram_mib": 10240, "cuda": 0}]
        self.facts[S2]["info"]["gpus"] = [{k: c[k] for k in ("name", "vram_mib")} for c in cards]
        (self.tmp / "check.json").write_text(json.dumps({"v": 1, "pcs": self.facts, "links": self.links}))

        def read(g: dict) -> None:
            self.p.live[S2] = {"ram_mib": 65536, "gpus": cards}
            self.p.first.set()
        self.p.waited, self.p.ask.side_effect = False, read
        pc = next(x for x in self.p.view()["pcs"] if x["id"] == S2)
        self.assertEqual([(c["use"], c["layers"]) for c in pc["cards"]], [(False, None), (True, [30, 48])])

    def test_a_remote_stage_swaps_dflash2_for_the_run_configs_mtp(self):
        """DFlash2 does not run beside a remote stage: a first layout from a main PC that runs it starts the MTP of the
        run config instead, with its --spec; without a remote stage the drafter stays."""
        alone = ["--native", "m.gguf", "--draft", "dflash2", "--draft-model", "p.bin", "--draft-fallback", "none",
                 "--mtp-draft-vocab", "v.bin", "--spec", "6", "--draft-conf", "0.35", "--draft-costs", "1"]
        spawn = ("strata", alone, str(self.tmp), None, {}, False, None)
        written = ["--native", "m.gguf", "--mtp", "/d/mtp", "--spec", "4"]
        cfg = {"args": written + ["--layer-split", "30", "--remote-stage", "192.0.2.12:7841"], "env": {}}
        self.assertEqual(pool_apply.respawned(spawn, cfg)[1],
                         ["--native", "m.gguf", "--draft-costs", "1", "--layer-split", "30", "--remote-stage",
                          "192.0.2.12:7841", "--spec", "4", "--mtp", "/d/mtp"])
        self.assertEqual(pool_apply.respawned(spawn, {"args": written, "env": {}})[1], alone)

    def test_bf16_rows_a_relayed_layout_got_go_on_the_lan(self):
        """A run config with the bf16 rows and the mark a relayed layout left: an apply to a LAN layout writes neither
        and starts the engine without them."""
        relayed = {**self.cfg, "env": {**self.cfg["env"], "STRATA_REMOTE_ROWS": "bf16"}, "pool_rows": "bf16"}
        (self.tmp / "main.json").write_text(json.dumps(relayed, indent=1))
        self.p.config, self.p.written = relayed, copy.deepcopy(relayed)
        self.engine.spawn = (*self.engine.spawn[:4], dict(relayed["env"]), *self.engine.spawn[5:])
        self.assertEqual(self.applied("Pool C"), ("applied", "Pool C serves now."))
        main = json.loads((self.tmp / "main.json").read_text())
        self.assertNotIn("STRATA_REMOTE_ROWS", main["env"])
        self.assertNotIn("pool_rows", main)
        self.assertNotIn("STRATA_REMOTE_ROWS", self.calls[-1][2][1])

    def test_a_callers_own_layout_inside_its_hold(self):
        """A layout that is no saved pool is applied as given for a caller that holds the pool, and the caller's words
        stay in svc.applying throughout; without the hold its name is looked up and not found."""
        self.assertEqual(pool_apply.apply(self.p, "Mine", [HERE, S2], [34], own=True), ("unchanged", pool_apply.NO_POOL))
        token, seen, real = self.p.occupy("bench"), [], pool_apply.drain
        self.svc.applying = "held"
        with mock.patch.object(pool_apply, "drain", lambda svc, w: (seen.append(svc.applying), real(svc, w))[1]):
            got = pool_apply.apply(self.p, "Mine", [HERE, S2], [34], inside=token, own=True)
        self.assertEqual(got, ("applied", "Mine serves now."))
        self.assertEqual((seen, self.svc.applying, self.p.doing, self.p.gather()["serving"]["cuts"]),
                         (["held"], "held", token, [34]))

    def test_a_renamed_member_and_one_without_a_name(self):
        """nodes.json keeps the name Server 2 was started under (its host when the cluster file gave none): renamed,
        or without a name now, its old worker is still asked and stopped, under the name the cluster file gives."""
        for now in ("Big PC", "PC 1"):
            with self.subTest(now=now):
                self.setUp()
                cluster = json.loads((self.tmp / "cluster.json").read_text())
                if now == "PC 1":
                    del cluster["nodes"][0]["name"]
                    self.old[0]["name"] = "192.0.2.12"
                    (self.tmp / "nodes.json").write_text(json.dumps(self.old))
                else:
                    cluster["nodes"][0]["name"] = now
                (self.tmp / "cluster.json").write_text(json.dumps(cluster))
                self.agents.ports[now] = self.agents.ports.pop("Server 2")
                self.assertEqual(self.applied("Pool C"), ("applied", "Pool C serves now."))
                self.assertEqual(self.after_checks(), [(pool_check.MAIN, "unload", None), (now, "/stop", 7841),
                                                       start("PC 3"), (pool_check.MAIN, "restart", "192.0.2.13:7841")])
                self.doCleanups()

    def test_a_new_cut_on_the_same_pcs(self):
        self.assertEqual(self.applied("Pool B")[0], "applied")
        self.assertEqual(self.after_checks(), [(pool_check.MAIN, "unload", None), ("Server 2", "/stop", 7841),
                                               start("Server 2", begin=32),
                                               (pool_check.MAIN, "restart", "192.0.2.12:7841")])
        self.assertEqual(pool.flags(self.calls[-1][2][0])["--layer-split"], "32")

    def test_what_serving_holds_during_an_apply(self):
        """GET /pool's serving is the old layout until Main PC's engine is started on the new flags, then the new cut,
        while "apply" still runs at step "main", which the page reads as not serving; after it, the new cut serves.
        "apply" names the layout it loads and the PCs it started from throughout."""
        seen, step, restart = [], pool_apply.step, self.engine.restart

        def look() -> None:
            got = self.p.view()
            seen.append((got["apply"]["step"], got["serving"]["cuts"], got["apply"]["pcs"], got["apply"]["cuts"],
                         got["apply"]["from"]))
        self.engine.restart = lambda tries=3: (look(), restart(tries))
        with mock.patch.object(pool_apply, "step", lambda *a, **kw: (step(*a, **kw), look())):
            self.assertEqual(self.applied("Pool B")[0], "applied")
        look()
        self.assertEqual(seen, [(s, cuts, [HERE, S2], [32], [HERE, S2]) for s, cuts in
                                (("stopping", [30]), ("worker", [30]), ("main", [30]), ("main", [32]), (None, [32]))])

    def test_every_failure_goes_back(self):
        """Each failure point: the way back's calls, the files as they were, no apply.json, the result "back", and the
        step count: the steps up to the one that failed and one for the way back."""
        refused = {"ok": False, "error": "a flag outside EXTRA_ALLOWED"}
        died = {"ok": False, "port": 7841, "exit": 1, "error": "the worker ended while loading"}
        lost = {"ok": False, "error": "https://pc3.example:7840: timed out", "unanswered": True}
        old_main = (pool_check.MAIN, "restart", "192.0.2.12:7841")
        head = [(pool_check.MAIN, "unload", None), ("Server 2", "/stop", 7841)]
        back = [start("Server 2"), old_main]
        rows = [
            ("PC 3", refused, None, head + [start("PC 3")] + back, "PC 3's worker did not start"),
            ("PC 3", died, None, head + [start("PC 3"), ("PC 3", "/stop", 7841)] + back,
             "PC 3's worker did not start"),
            ("PC 3", lost, None, head + [start("PC 3"), ("PC 3", "/stop", 7841)] + back,
             "PC 3's worker did not start"),
            (None, None, "fail", head + [start("PC 3"), (pool_check.MAIN, "restart", "192.0.2.13:7841"),
                                         ("PC 3", "/stop", 7841)] + back, "Main PC's engine did not start"),
            (None, None, "hang", head + [start("PC 3"), (pool_check.MAIN, "restart", "192.0.2.13:7841"),
                                         (pool_check.MAIN, "unload", None), ("PC 3", "/stop", 7841)] + back,
             "Main PC's engine did not start"),
            ("Server 2", {"ok": False, "error": "it still runs"}, "stop", head + back, "Server 2's worker did not stop"),
        ]
        for who, answer, engine, calls, why in rows:
            with self.subTest(why=why, engine=engine, answer=answer):
                self.setUp()
                before = self.files()
                if who:
                    self.agents.say[(who, "/stop" if engine == "stop" else "/start")] = answer
                if engine in ("fail", "hang"):
                    setattr(self.engine, engine, 1)
                with mock.patch.object(pool_apply, "MAIN_READY_S", 0.3):
                    got = self.applied("Pool C")
                self.assertEqual(got, ("back", f"Pool C could not start: {why}. The old layout serves again."))
                self.assertEqual(self.after_checks(), calls)
                self.assertEqual(self.files(), before)
                shown = self.p.view()["apply"]
                self.assertEqual(shown["result"], "back")
                self.assertEqual((shown["done"], shown["steps"]), {"PC 3's worker did not start": (3, 4),
                                                                   "Main PC's engine did not start": (4, 5),
                                                                   "Server 2's worker did not stop": (2, 3)}[why])
                self.assertEqual((self.svc.applying, self.p.doing), (None, None))
                self.doCleanups()

    def test_an_answer_that_cannot_be_read(self):
        """Before anything stops it refuses with one line and frees the pool; after, it goes back and stops the port
        whose start raised."""
        self.agents.say[("PC 3", "/info")] = ValueError("not JSON")
        self.assertEqual(self.applied("Pool C"), ("unchanged", pool_apply.CHECKS_BROKEN))
        self.assertEqual((self.p.doing, self.svc.applying, self.after_checks()), (None, None, []))
        del self.agents.say[("PC 3", "/info")]
        self.agents.say[("PC 3", "/start")] = http.client.BadStatusLine("x")
        self.assertEqual(self.applied("Pool C"), ("back", "Pool C could not start: an agent's answer could not be "
                                                          "read. The old layout serves again."))
        self.assertEqual(self.after_checks(), [(pool_check.MAIN, "unload", None), ("Server 2", "/stop", 7841),
                                               start("PC 3"), ("PC 3", "/stop", 7841), start("Server 2"),
                                               (pool_check.MAIN, "restart", "192.0.2.12:7841")])

    def test_a_way_back_that_fails_leaves_apply_json(self):
        self.agents.say[("PC 3", "/start")] = {"ok": False, "error": "no model"}
        self.agents.say[("Server 2", "/start")] = {"ok": False, "error": "no model"}
        before = self.files()
        result, line = self.applied("Pool C")
        self.assertEqual(result, "down")
        self.assertTrue(line.startswith("Pool C could not start, and the old layout did not come back either: PC 3's "
                                        "worker did not start. Nothing serves now"), line)
        files = self.files()
        record = json.loads(files.pop("apply.json"))
        self.assertEqual(files, before)
        self.assertEqual((record["pool"], record["from"]["nodes"], record["to"]["nodes"][0]["name"]),
                         ("Pool C", self.old, "PC 3"))
        self.assertNotIn((pool_check.MAIN, "restart", "192.0.2.12:7841"), self.after_checks())
        self.assertEqual((self.svc.applying, self.p.view()["apply"]["result"]), (None, "down"))

    def test_an_old_worker_whose_pc_is_off_is_left_behind(self):
        """Server 2 is off: a layout without it is applied, its worker is not asked to stop and the line says so; a
        layout that uses it is still refused."""
        self.agents.say[("Server 2", "/info")] = {"ok": False, "error": "timed out", "unanswered": True}
        self.assertEqual(self.applied("Pool B"), ("unchanged", pool_apply.SILENT.format(pc="Server 2")))
        self.assertEqual(self.applied("Pool C"), ("applied", "Pool C serves now. Server 2 did not answer, so "
                                                             "nothing was stopped there."))
        self.assertEqual(self.after_checks(), [(pool_check.MAIN, "unload", None), start("PC 3"),
                                               (pool_check.MAIN, "restart", "192.0.2.13:7841")])

    def test_a_way_back_to_a_pc_that_is_off_ends_down_and_the_next_apply_goes_on(self):
        """Server 2 is off and PC 3's worker does not start: the old layout cannot come back, so nothing is started on
        Server 2 or Main PC and the line says why; the next apply is not blocked."""
        self.agents.say[("Server 2", "/info")] = {"ok": False, "error": "timed out", "unanswered": True}
        self.agents.say[("PC 3", "/start")] = {"ok": False, "error": "no model"}
        self.assertEqual(self.applied("Pool C"), ("down", "Pool C could not start: PC 3's worker did not start. The "
                                                          "old layout cannot come back either, as Server 2 did not "
                                                          "answer. Nothing serves now: apply another layout."))
        self.assertEqual([c for c in self.after_checks() if c[0] == "Server 2" or c[1] == "restart"], [])
        del self.agents.say[("PC 3", "/start")]
        self.assertEqual(self.applied("Pool C")[0], "applied")

    def test_after_down_the_old_pool_is_not_called_serving(self):
        """The files still name the old layout after "down", so it was refused as serving; now it can be applied again,
        which starts its gone worker, until the engine is loaded again.  The log names the command with this Python and
        the tool's full path."""
        self.agents.say[("PC 3", "/start")] = {"ok": False, "error": "no model"}
        self.agents.say[("Server 2", "/start")] = {"ok": False, "error": "no model"}
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(self.applied("Pool C")[0], "down")
        command = pool.restart_command(self.tmp / "cluster.json", self.tmp / "main.json")
        self.assertIn("start the agent of every worker that does not answer, then run: " + command, out.getvalue())
        for part in (sys.executable, str(Path(pool_check.__file__).resolve().with_name("stage_tune.py")),
                     f"apply {self.tmp / 'cluster.json'} {self.tmp / 'main.json'}"):
            self.assertIn(part, command)
        self.assertIsNone(pool_apply.refusal(self.p, self.p.gather(), self.named("Pool A"))[0])
        self.engine.up = True
        self.assertEqual(pool_apply.refusal(self.p, self.p.gather(), self.named("Pool A")), (pool_apply.SERVES, None))

    def test_down_goes_once_the_engine_is_loaded_again(self):
        """After "down" GET /pool says so while the engine is not loaded; once it is loaded again (the old workers
        started by hand and a request sent) the result is gone, also when the engine is unloaded later."""
        self.agents.say[("PC 3", "/start")] = {"ok": False, "error": "no model"}
        self.agents.say[("Server 2", "/start")] = {"ok": False, "error": "no model"}
        self.assertEqual(self.applied("Pool C")[0], "down")
        seen = [self.p.view()["apply"]["result"]]
        self.engine.up = True
        seen.append(self.p.view()["apply"])
        self.engine.up = False
        seen.append(self.p.view()["apply"]["result"])
        self.assertEqual(seen, ["down", {**pool.NO_APPLY, "step_s": None}, None])

    def test_a_failed_way_back_leaves_the_old_arguments(self):
        """The main fails, or the files cannot be written while the new main runs, and then the old workers do not start
        either: the engine is given its old arguments back and is not left running on the new layout."""
        real = pool_check.write_results

        def no_run_config(path, data):
            if Path(path).name == "main.json":
                raise OSError("disk full")
            real(path, data)

        for how in ("main", "files"):
            with self.subTest(how=how):
                self.setUp()
                old = self.engine.spawn
                self.agents.say[("Server 2", "/start")] = {"ok": False, "error": "no model"}
                if how == "main":
                    self.engine.fail = 1
                with mock.patch.object(pool_check, "write_results", no_run_config) if how == "files" \
                        else contextlib.nullcontext():
                    self.assertEqual(self.applied("Pool C")[0], "down")
                self.assertEqual((self.engine.spawn, self.engine.up), (old, False))
                self.doCleanups()

    def test_every_exception_ends_with_a_true_result(self):
        """Each spot that could raise: the result says what is true, the pool is free, nothing is left running."""
        real_write, real_unlink = pool_check.write_results, Path.unlink

        def write_fails(name):
            def write(path, data):
                if Path(path).name == name:
                    raise TypeError("not JSON")
                real_write(path, data)
            return mock.patch.object(pool_check, "write_results", write)

        def unlink_fails():
            def unlink(path, missing_ok=False):
                if path.name == "apply.json":
                    raise PermissionError("held open")
                real_unlink(path, missing_ok=missing_ok)
            return mock.patch.object(Path, "unlink", unlink)

        def main_step_raises():
            return mock.patch.object(pool_apply, "main_started", side_effect=RuntimeError("boom"))

        rows = [
            (mock.patch.object(pool_apply, "respawned", side_effect=KeyError("args")), "unchanged",
             pool_apply.CHECKS_BROKEN),
            (write_fails("apply.json"), "unchanged", pool_apply.NOT_RECORDED),
            (write_fails("nodes.json"), "back", "Pool C could not start: its files could not be written. The old "
                                                "layout serves again."),
            (unlink_fails(), "applied", "Pool C serves now."),
            (main_step_raises(), "down", pool_apply.DOWN.format(pool="Pool C", why=pool_apply.WHY_BROKEN)),
        ]
        for patch, result, line in rows:
            with self.subTest(result=result, line=line):
                self.setUp()
                with patch:
                    self.assertEqual(self.applied("Pool C"), (result, line))
                state = self.p.view()["apply"]
                self.assertEqual((state["running"], self.svc.applying, self.p.doing), (False, None, None))
                self.assertTrue(self.svc.fifo.acquire(blocking=False))
                self.svc.fifo.release()
                if result == "applied":
                    self.assertTrue((self.tmp / "apply.json").exists())
                    self.assertEqual(self.p.written["pool_members"], [S3])
                    self.assertEqual(self.applied("Pool B"), ("applied", "Pool B serves now."))
                if result == "down":
                    self.assertEqual((self.p.cuts, self.p.config["pool_members"]), ([30], [S2]))
                self.doCleanups()

    def test_a_drain_that_times_out_changes_nothing(self):
        with self.svc.status_lock:
            self.svc.status["busy"] = True
        before = self.files()
        with mock.patch.object(pool_apply, "WAIT_S", 0.2):
            self.assertEqual(self.applied("Pool C"), ("unchanged", pool_apply.DRAINED))
        self.assertEqual((self.after_checks(), self.files(), self.svc.applying), ([], before, None))

    def test_who_may_apply_while_the_pool_is_busy(self):
        token = self.p.occupy("check")
        self.assertEqual(self.applied("Pool C"), ("unchanged", pool.RUNNING))
        self.assertEqual(pool_apply.apply(self.p, "Pool C", [HERE, S3], [30], inside=token)[0], "applied")
        self.assertIs(self.p.doing, token)
        self.p.free(token)
        with self.svc.config_lock:
            answer, plan = pool_apply.claim(self.p, {"name": "Pool B", "pcs": [HERE, S2], "cuts": [32]})
        self.assertEqual((answer, plan, self.p.doing),
                         ((409, {"error": {"type": "settings_saving", "message": pool_apply.SAVING}}), None, None))

    def test_an_apply_inside_a_hold_waits_out_a_settings_save(self):
        token = self.p.occupy("bench")
        self.svc.config_lock.acquire()
        threading.Timer(0.3, self.svc.config_lock.release).start()
        self.assertEqual(pool_apply.apply(self.p, "Pool C", [HERE, S3], [30], inside=token), ("applied",
                                                                                            "Pool C serves now."))

    def test_the_route(self):
        httpd = serve(self.svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        url = f"http://127.0.0.1:{httpd.server_address[1]}/pool/apply"

        def post(body, kind: str = "application/json") -> tuple[int, dict]:
            req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": kind})
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    return r.status, json.loads(r.read())
            except urllib.error.HTTPError as e:
                with e:
                    return e.code, json.loads(e.read())

        good = {"name": "Pool C", "pcs": [HERE, S3], "cuts": [30]}
        self.assertEqual(post(good, "text/plain")[0], 415)
        for bad in ({"name": 5, "pcs": [], "cuts": []}, {"name": "Pool C", "pcs": [HERE, S3], "cuts": [True]}, []):
            self.assertEqual(post(bad), (400, {"error": {"message": pool_apply.BAD_APPLY}}))
        self.assertEqual(post({**good, "name": "Pool Z"}), (404, {"error": {"message": pool_apply.NO_POOL}}))
        self.assertEqual(post({**good, "cuts": [31]}), (409, {"error": {"type": "layout_stale",
                                                                         "message": pool.STALE}}))
        self.assertEqual(post({"name": "Pool A", "pcs": [HERE, S2], "cuts": [30]}),
                         (409, {"error": {"type": "apply_refused", "message": pool_apply.SERVES}}))
        self.p.doing = {"what": "check"}
        self.assertEqual(post(good), (409, {"error": {"type": "check_running", "message": pool.RUNNING}}))
        self.p.doing = None
        self.assertEqual(post(good), (202, {"ok": True}))
        t0 = time.time()
        while self.p.apply_state["running"] and time.time() - t0 < 20:
            time.sleep(0.02)
        self.assertEqual(self.p.view()["apply"]["result"], "applied")
        self.svc.pool = None
        self.assertEqual(post(good), (404, {"error": {"message": "no pool data"}}))

    def started(self) -> tuple[pool.Pool, str]:
        """A server started on the pool's folder, its engine not loaded yet (after a cut-off apply the next request
        starts it): its Pool and its log."""
        self.engine.up = False
        with contextlib.redirect_stdout(io.StringIO()) as out:
            p = pool.Pool(self.svc, self.tmp / "cluster.json", FACTS, [30], self.cfg, copy.deepcopy(self.cfg),
                          self.tmp / "main.json")
        p.waited = True
        return p, out.getvalue()

    def test_a_start_with_apply_json_touches_no_agent(self):
        """Cut off before the files were written: one line that names the command and the PC whose new worker may
        still run, no agent asked, no file changed."""
        new = [{**self.old[0], "name": "PC 3", "agent": "https://pc3.example:7840"}]
        (self.tmp / "apply.json").write_text(json.dumps({"v": 1, "pool": "Pool C", "from": {"main": self.cfg,
                                                         "nodes": self.old}, "to": {"main": {}, "nodes": new}}))
        before = self.files()
        p, out = self.started()
        self.assertEqual(len(out.splitlines()), 1)
        self.assertIn("an apply was cut off", out)
        self.assertIn(f"stage_tune.py apply {self.tmp / 'cluster.json'} {self.tmp / 'main.json'}", out)
        got = p.view()["apply"]
        line = pool.CUT_OFF + " Workers of the new layout may still run on PC 3."
        self.assertEqual((got["running"], got["result"], got["line"]), (False, "down", line))
        self.assertEqual((self.calls, self.files()), ([], before))

    def test_a_start_puts_the_old_nodes_json_back(self):
        """Cut off between the two writes: nodes.json holds the new layout, the run config the old one."""
        new = [{**self.old[0], "name": "PC 3", "agent": "https://pc3.example:7840"}]
        (self.tmp / "nodes.json").write_text(json.dumps(new))
        (self.tmp / "apply.json").write_text(json.dumps({"v": 1, "pool": "Pool C", "from": {"main": self.cfg,
                                                         "nodes": self.old}, "to": {"main": {}, "nodes": new}}))
        p, out = self.started()
        self.assertEqual(json.loads((self.tmp / "nodes.json").read_text()), self.old)
        self.assertIn("the old one is written back", out)
        self.assertEqual((p.view()["apply"]["result"], self.calls), ("down", []))

    def test_a_start_removes_the_record_of_an_apply_that_ended(self):
        """Only the delete of apply.json failed: both files hold the new layout, so nothing was cut off."""
        (self.tmp / "apply.json").write_text(json.dumps({"v": 1, "pool": "Pool C", "from": {"main": {}, "nodes": []},
                                                         "to": {"main": self.cfg, "nodes": self.old}}))
        p, out = self.started()
        self.assertFalse((self.tmp / "apply.json").exists())
        self.assertIn("nothing was cut off", out)
        self.assertEqual((p.view()["apply"], self.calls), ({**pool.NO_APPLY, "step_s": None}, []))

    def test_the_checks_are_asked_again_after_the_wait(self):
        """What changed while requests were waited for refuses the apply then, before anything stops; so does a pool
        that cannot be read again."""
        def changes(during):
            def drained(svc, wait_s):
                during()
                return svc.fifo.acquire()
            return drained

        def edited():
            self.pools[2]["cuts"] = [31]
            self.save_pools()

        for during, line in ((lambda: self.agents.say.__setitem__(("PC 3", "/fetch"),
                                                                  {"ok": True, "fetch": {"state": "running"}}),
                              "PC 3 is downloading a model: try again when it ends."),
                             (edited, pool.STALE),
                             (lambda: setattr(self.p, "gather", mock.Mock(side_effect=OSError("pools.json"))),
                              pool_apply.CHECKS_BROKEN)):
            with self.subTest(line=line):
                self.setUp()
                before = self.files()
                with mock.patch.object(pool_apply, "drain", changes(during)):
                    self.assertEqual(self.applied("Pool C"), ("unchanged", line))
                after = self.files()
                for files in (before, after):
                    files.pop("pools.json")
                self.assertEqual((self.after_checks(), after, self.svc.applying, self.p.doing),
                                 ([], before, None, None))
                self.assertTrue(self.svc.fifo.acquire(blocking=False))
                self.svc.fifo.release()
                self.doCleanups()

    def test_a_new_worker_that_does_not_stop_is_named(self):
        self.engine.fail = 1
        self.agents.say[("PC 3", "/stop")] = {"ok": False, "error": "it still runs"}
        self.assertEqual(self.applied("Pool C"),
                         ("back", "Pool C could not start: Main PC's engine did not start. The old layout serves "
                                  "again. A worker of the new layout may still run on PC 3."))

    def test_a_first_worker_with_a_smaller_prompt_chunk_is_named(self):
        """The main engine ends because PC 3 reads prompts in smaller chunks than it sends: the line names PC 3."""
        restart = self.engine.restart

        def refused(tries: int = 3) -> None:
            self.engine.restart = restart
            raise RuntimeError("remote stage: the worker refused: the main process reads prompts in chunks of 2944 "
                               "tokens, this worker's chunk is 1472 (start it with --prefill 2944)")
        self.engine.restart = refused
        self.assertEqual(self.applied("Pool C"), ("back", "Pool C could not start: " + pool_apply.WHY_CHUNK.format(
            pc="PC 3") + ". The old layout serves again."))

    def test_a_members_start_and_stop_text_cannot_write_log_lines(self):
        self.agents.say[("PC 3", "/start")] = {"ok": False, "error": "no\n[strata] fake", "log": ["a\x1b[2J", "b"]}
        self.agents.say[("PC 3", "/stop")] = {"ok": False, "error": "x\n[strata] fake"}
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.applied("Pool C")
        self.assertNotIn("\n[strata] fake", out.getvalue())
        self.assertNotIn("\x1b", out.getvalue())
        self.assertIn("'no\\n[strata] fake'\na\\x1b[2J\nb", out.getvalue())

    def test_a_worker_out_of_memory_is_named(self):
        """The log has the exit code and the worker's last lines, the line the likely reason in the server's words."""
        self.agents.say[("PC 3", "/start")] = {"ok": False, "port": 7841, "exit": 1,
                                               "log": ["load", "upload blk.37.attn_qkv.weight: out of memory"]}
        with contextlib.redirect_stdout(io.StringIO()) as out:
            got = self.applied("Pool C")
        self.assertEqual(got, ("back", "Pool C could not start: PC 3's card cannot hold the layers this layout gives "
                                       "it (its worker ran out of memory). The old layout serves again."))
        self.assertIn("PC 3: 'the worker exited with code 1'\nload\nupload blk.37", out.getvalue())

    def test_out_of_memory_in_a_stop_line_is_not_the_reason(self):
        self.agents.say[("PC 3", "/start")] = {"ok": False, "port": 7841, "exit": 1, "log": ["bad next hop"]}
        self.agents.say[("PC 3", "/stop")] = {"ok": False, "error": "out of memory"}
        with contextlib.redirect_stdout(io.StringIO()):
            got = self.applied("Pool C")
        self.assertTrue(got[1].startswith("Pool C could not start: PC 3's worker did not start."), got)

    def test_a_pinned_memory_warning_is_not_the_reason(self):
        self.agents.say[("PC 3", "/start")] = {"ok": False, "port": 7841, "exit": 1, "log": [
            "failed to allocate 512 MiB of pinned memory: out of memory", "bad next hop"]}
        with contextlib.redirect_stdout(io.StringIO()):
            got = self.applied("Pool C")
        self.assertTrue(got[1].startswith("Pool C could not start: PC 3's worker did not start."), got)

    def test_a_start_that_cannot_be_ended_is_not_started_again(self):
        self.engine.stuck = 1
        self.addCleanup(self.engine.freed.set)
        with mock.patch.object(pool_apply, "MAIN_READY_S", 0.2), mock.patch.object(pool_apply, "END_S", 0.2):
            got = self.applied("Pool C")
        self.assertEqual(got, ("down", "Pool C could not start, and the old layout did not come back either: Main PC's "
                                       "engine did not stop. Nothing serves now, and the engine cannot start again "
                                       "until this server is restarted: start the agent of every worker that does not "
                                       "answer, then start the old workers with stage_tune.py apply (the server's log "
                                       "gives the whole command), then restart the server. Its files still hold the "
                                       "old layout, so it comes up on it."))
        self.assertEqual([c[1] for c in self.after_checks() if c[0] == pool_check.MAIN],
                         ["unload", "restart", "unload"])
        self.assertTrue((self.tmp / "apply.json").exists())

    def test_the_engine_is_left_as_a_load_leaves_it(self):
        """The VRAM reserve a client set and a saved conversation come back after the apply's start and after the way
        back's."""
        from serve import server
        self.svc.vram_reserve = 2048
        with mock.patch.object(server.images_api, "restore_session") as restore:
            self.svc.restore_after_load = "saved"
            self.assertEqual(self.applied("Pool B")[0], "applied")
            self.assertEqual((self.engine.reserves, restore.call_count), ([2048], 1))
            self.svc.restore_after_load = "saved"
            self.engine.fail = 1
            self.assertEqual(self.applied("Pool C")[0], "back")
        self.assertEqual((self.engine.reserves, restore.call_count), ([2048, 2048], 2))

    def test_after_load_runs_holding_the_fifo(self):
        """After the apply's start, the way back's, and the way back's after an unload that raised."""
        held, real = [], self.svc.after_load
        self.svc.after_load = lambda: (held.append(self.svc.fifo.locked()), real())
        self.assertEqual(self.applied("Pool B")[0], "applied")
        self.engine.fail = 1
        self.assertEqual(self.applied("Pool C")[0], "back")
        with mock.patch.object(self.engine, "unload", side_effect=RuntimeError("no")), \
                mock.patch.object(pool_apply, "MAIN_READY_S", 5):
            self.assertEqual(self.applied("Pool C"), ("back", "Pool C could not start: Main PC's engine did not stop. "
                                                              "The old layout serves again."))
        self.assertEqual(held, [True, True, True])
        self.assertTrue(self.svc.fifo.acquire(blocking=False))
        self.svc.fifo.release()

    def test_another_model_and_a_server_that_shuts_down_are_refused(self):
        self.pools[2]["model"] = "other"
        self.save_pools()
        self.assertEqual(pool_apply.claim(self.p, {"name": "Pool C", "pcs": [HERE, S3], "cuts": [30]}),
                         ((409, {"error": {"type": "layout_stale", "message": pool.STALE}}), None))
        self.svc.draining = True
        self.assertEqual(self.applied("Pool B"), ("unchanged", pool_apply.DRAINING))
        self.assertEqual((self.svc.applying, self.p.doing, self.after_checks()), (None, None, []))

    def test_the_rows_variable_follows_the_run_config(self):
        spawn = ("strata", ARGS, None, None, {"STRATA_REMOTE_ROWS": "bf16", "A": "1"}, False, None)
        self.assertEqual(pool_apply.respawned(spawn, self.cfg)[4], {"A": "1"})
        cfg = {**self.cfg, "env": {"STRATA_REMOTE_ROWS": "bf16"}}
        self.assertEqual(pool_apply.respawned(spawn[:4] + ({},) + spawn[5:], cfg)[4], {"STRATA_REMOTE_ROWS": "bf16"})


class DefaultTest(Setup):
    """A PC with no pick runs on its two usable cards: the main PC an RTX 3070 (card 0) and an RTX 3080 (card 1, CUDA
    0), its run config without parking and with --prompt-cache 3; Server 2 the same two cards."""

    RTX_3070 = {"name": "RTX 3070", "vram_mib": 8192, "sms": 46, "max_clock_mhz": 2100, "cuda": 1}
    RTX_3080 = {"name": "RTX 3080", "vram_mib": 10240, "sms": 68, "max_clock_mhz": 2100, "cuda": 0}

    def setUp(self):
        super().setUp()
        self.cards = [self.RTX_3070, self.RTX_3080]
        self.p.live[HERE] = {"ram_mib": 65536, "gpus": self.cards}
        args = [*pool_apply.without(ARGS, ["--conversation-cache-mib"]), "--prompt-cache", "3"]
        self.p.written = self.p.config = {**self.cfg, "args": args}
        (self.tmp / "main.json").write_text(json.dumps(self.p.written, indent=1))
        self.engine.spawn = (self.engine.spawn[0], args, *self.engine.spawn[2:])
        patch = mock.patch.object(sn, "gpu_info", side_effect=lambda: self.cards)
        patch.start()
        self.addCleanup(patch.stop)

    def pick(self, main=None, member=None) -> None:
        """The owner's pick of the main PC's and Server 2's cards in the cluster file (None: no pick)."""
        cluster = json.loads((self.tmp / "cluster.json").read_text())
        cluster.pop("main", None)
        cluster["nodes"][0].pop("cards", None)
        cluster.update({"main": {"cards": main, "cards_by": "owner"}} if main else {})
        cluster["nodes"][0].update({"cards": member, "cards_by": "owner"} if member else {})
        (self.tmp / "cluster.json").write_text(json.dumps(cluster))

    def pc(self, pid: str) -> dict:
        return next(x for x in self.p.view()["pcs"] if x["id"] == pid)

    def main_json(self) -> str:
        """The run config as written, this test's folder named alike in every run."""
        return (self.tmp / "main.json").read_text().replace(json.dumps(str(self.tmp))[1:-1], "TMP")

    def test_a_two_card_main_with_no_pick_moves_only_on_apply_as_a_tick_moves_it(self):
        """Before Apply the main PC shows both cards on and a pending change, and nothing is written; Apply writes the
        run config an owner's tick of both writes, byte for byte, with --prompt-cache 3 kept."""
        before = self.main_json()
        main = self.pc(HERE)
        self.assertEqual(([c["owner_on"] for c in main["cards"]], main["stale_limit"], main.get("cards_by")),
                         ([True, True], True, None))
        self.assertEqual((self.main_json(), "main" in json.loads((self.tmp / "cluster.json").read_text())),
                         (before, False))
        self.assertEqual(pool_apply.apply(self.p, "Pool A", [HERE, S2], [30]), ("applied", "Pool A serves now."))
        by_default = self.main_json()
        written = json.loads(by_default)
        self.assertEqual((written["gpu"], pool.flags(written["args"])["--layer-split"],
                          pool.flags(written["args"])["--split-device"], pool.flags(written["args"])["--prompt-cache"],
                          self.pc(HERE)["stale_limit"]), ([0, 1], "12,30", "1", "3", False))
        self.doCleanups()
        self.setUp()
        self.pick(main=[0, 1])
        self.assertEqual(pool_apply.apply(self.p, "Pool A", [HERE, S2], [30])[0], "applied")
        self.assertEqual(self.main_json(), by_default)

    def test_moving_the_cut_keeps_the_mains_default_cards(self):
        """With no pick, a main PC on both cards stays on both when the cut moves. Too few layers for two put it on the
        larger card alone, and the next layout with enough layers puts it back on both."""
        for name, cut, want in (("Pool A", 30, ([0, 1], "12,30", "1")), ("Pool B", 32, ([0, 1], "12,32", "1")),
                                ("Pool B", 2, ([1], "2", "0")), ("Pool A", 30, ([0, 1], "12,30", "1"))):
            with self.subTest(cut=cut):
                self.pools[1]["cuts"] = [cut if name == "Pool B" else 32]
                self.save_pools()
                self.assertEqual(pool_apply.apply(self.p, name, [HERE, S2], [cut])[0], "applied")
                written = json.loads(self.main_json())
                on = pool.flags(written["args"])
                self.assertEqual((written["gpu"], on["--layer-split"], on["--split-device"]), want)
                self.assertFalse(self.pc(HERE)["stale_limit"])

    def test_one_usable_card_changes_nothing(self):
        """A 2 GB second card is not usable: with no pick the main PC and Server 2 run as before, no "gpu" written
        for either, no pending change."""
        small = {**self.RTX_3070, "vram_mib": 2048}
        self.cards = [small, self.RTX_3080]
        self.p.live[HERE]["gpus"] = self.cards
        self.agents.info["Server 2"] = {"gpus": self.cards, "start_split": True}
        self.p.live[S2] = {"ram_mib": 65536, "gpus": self.cards, "start_split": True}
        self.assertEqual([self.pc(pid)["stale_limit"] for pid in (HERE, S2)], [False, False])
        self.assertEqual(pool_apply.apply(self.p, "Pool B", [HERE, S2], [32])[0], "applied")
        written, nodes = json.loads(self.main_json()), json.loads((self.tmp / "nodes.json").read_text())
        self.assertEqual(("gpu" in written, pool.flags(written["args"])["--split-device"], "gpu" in nodes[0]),
                         (False, "0", False))

    def test_a_two_card_member_gets_both_and_an_untick_takes_one_off(self):
        """Server 2 with no pick, the main keeping no checkpoints: both cards on and a pending change; Apply starts its
        worker on both with a cut between them.  Unticked to its RTX 3080, Apply starts it on that card alone."""
        (self.tmp / "m.gguf").write_bytes(b"")
        args = [*pool_apply.without(ARGS, ("--conversation-cache-mib", "--native")),
                "--native", str(self.tmp / "m.gguf")]
        self.p.written = self.p.config = {**self.cfg, "args": args}
        self.p.file_layers = 48
        patch = mock.patch.object(stage_tune, "model_layers", return_value=(48, [1] * 48))
        patch.start()
        self.addCleanup(patch.stop)
        (self.tmp / "main.json").write_text(json.dumps(self.p.written, indent=1))
        self.engine.spawn = (self.engine.spawn[0], args, *self.engine.spawn[2:])
        self.agents.info["Server 2"] = {"gpus": self.cards, "start_split": True}
        self.p.live[S2] = {"ram_mib": 65536, "gpus": self.cards, "start_split": True}
        self.pick(main=[1])
        member = self.pc(S2)
        self.assertEqual(([c["owner_on"] for c in member["cards"]], member["stale_limit"]), ([True, True], True))
        self.assertEqual(pool_apply.apply(self.p, "Pool A", [HERE, S2], [30])[0], "applied")
        entry = json.loads((self.tmp / "nodes.json").read_text())[0]
        self.assertEqual((entry["gpu"], entry["split"], self.pc(S2)["stale_limit"]), ([0, 1], [37], False))
        sent = [body for who, path, body in self.calls if (who, path) == ("Server 2", "/start")][-1]
        self.assertEqual((sent["gpu"], sent["split"]), ([0, 1], [37]))
        self.pick(main=[1], member=[1])
        self.assertTrue(self.pc(S2)["stale_limit"])
        self.assertEqual(pool_apply.apply(self.p, "Pool A", [HERE, S2], [30])[0], "applied")
        self.assertEqual(json.loads((self.tmp / "nodes.json").read_text())[0]["gpu"], [1])
        sent = [body for who, path, body in self.calls if (who, path) == ("Server 2", "/start")][-1]
        self.assertEqual((sent["gpu"], "split" in sent), ([1], False))

    def read_member(self, **says) -> dict:
        """Server 2 in GET /pool after the page has read its agent's /info, which gives both cards and the facts in
        `says`. The main PC keeps no checkpoints."""
        self.p.file_layers = 48
        self.engine.spawn = (self.engine.spawn[0], ARGS, *self.engine.spawn[2:])
        self.agents.info["Server 2"] = {"gpus": self.cards, "ram": {"total_mib": 65536}, **says}
        g = self.p.gather()
        self.p.read_pc(S2, next(spec for pid, _, spec, _ in g["pcs"] if pid == S2), g)
        return self.pc(S2)

    def test_a_member_whose_agent_can_split_shows_both_cards(self):
        member = self.read_member(start_split=True)
        self.assertEqual(([c["use"] for c in member["cards"]], member.get("cards_why")), ([True, True], None))

    def test_a_member_whose_agent_is_older_shows_one_card_and_why(self):
        member = self.read_member()
        self.assertEqual(([c["use"] for c in member["cards"]], member["cards_why"]),
                         ([False, True], pool_apply.DEFAULT_WHY[pool_apply.AGENT_CARDS].format(pc="Server 2")))

    def test_the_default_falls_back_to_one_card_and_says_why(self):
        """Where two cards cannot run, the default stays on one card, Apply goes through and the page says why: a
        member whose agent is older, a relay, checkpoints on the main, a main that parks conversations, too few
        layers.  The same cases picked by the owner are refused as before."""
        self.agents.info["Server 2"] = {"gpus": self.cards}
        self.p.live[S2] = {"ram_mib": 65536, "gpus": self.cards}
        self.pick(main=[1])
        self.assertEqual(self.pc(S2)["cards_why"], pool_apply.DEFAULT_WHY[pool_apply.AGENT_CARDS].format(pc="Server 2"))
        self.assertEqual(pool_apply.apply(self.p, "Pool B", [HERE, S2], [32])[0], "applied")
        self.assertNotIn("gpu", json.loads((self.tmp / "nodes.json").read_text())[0])
        info = {"gpus": self.cards, "start_split": True}
        for relay, args, line in ((True, [], pool_apply.RELAY_CARDS),
                                  (False, ["--prompt-cache", "3"], pool_apply.CHECKPOINT_CARDS)):
            self.assertEqual(pool_apply.default_cards(info, [1], "Server 2", True, args, relay=relay),
                             ([1], pool_apply.DEFAULT_WHY[line].format(pc="Server 2")))
        self.assertEqual(pool_apply.default_cards(info, [1], "Server 2", True, [], span=(30, 48)), ([0, 1], None))
        self.assertEqual(pool_apply.default_cards(info, [1], "Main PC", False, [], span=(0, 2)),
                         ([1], pool_apply.FEW_LAYERS.format(pc="Main PC")))
        parking = "parking (--conversation-cache-mib)"
        self.assertEqual(pool_apply.default_cards(info, None, "Main PC", False, ARGS, parking),
                         (None, pool_apply.MAIN_KEEPS.format(pc="Main PC", what=parking)))
        self.assertEqual([pool_apply.main_keeps(self.p, a, e) for a, e in (([], {"STRATA_HC_REQ8": "1"}), ([], {}),
                                                                         (["--pipeline-windows", "0"], {}))],
                         ["STRATA_HC_REQ8", None, None])
        self.p.config["slot_save_path"] = "sessions"
        self.assertEqual(pool_apply.main_keeps(self.p, [], {}), pool_apply.SESSIONS)
        del self.p.config["slot_save_path"]
        self.pick()
        self.p.written = self.p.config = {**self.cfg}
        (self.tmp / "main.json").write_text(json.dumps(self.p.written, indent=1))
        self.engine.spawn = (self.engine.spawn[0], ARGS, *self.engine.spawn[2:])
        self.assertEqual(self.pc(HERE)["cards_why"],
                         pool_apply.MAIN_KEEPS.format(pc="Main PC", what="parking (--conversation-cache-mib)"))
        self.pick(member=[0, 1])
        self.assertEqual(pool_apply.refusal(self.p, self.p.gather(), self.named("Pool A"), serves_ok=True)[0],
                         pool_apply.AGENT_CARDS.format(pc="Server 2"))

    def test_overlap_or_session_files_keep_a_flash_next_main_on_one_card(self):
        for key, value, what in (("env", {**self.cfg["env"], "STRATA_ADAPT_OVERLAP": "1"}, "STRATA_ADAPT_OVERLAP"),
                                 ("slot_save_path", "sessions", pool_apply.SESSIONS)):
            with self.subTest(key=key):
                self.doCleanups()
                self.setUp()
                self.p.written = self.p.config = {**self.p.config, key: value}
                (self.tmp / "main.json").write_text(json.dumps(self.p.written, indent=1))
                self.engine.spawn[4].update(self.p.written["env"])
                self.assertEqual(pool_apply.apply(self.p, "Pool B", [HERE, S2], [32])[0], "applied")
                written = json.loads(self.main_json())
                self.assertEqual(("gpu" in written, pool.flags(written["args"])["--layer-split"],
                                  self.pc(HERE)["cards_why"]),
                                 (False, "32", pool_apply.MAIN_KEEPS.format(pc="Main PC", what=what)))

    def test_two_cards_picked_on_a_main_that_parks_are_applied_and_said(self):
        """The owner picks both cards on a main PC that parks conversations: Apply writes them as before, and the panel
        says parking is off there."""
        self.p.written = self.p.config = {**self.cfg}
        (self.tmp / "main.json").write_text(json.dumps(self.p.written, indent=1))
        self.engine.spawn = (self.engine.spawn[0], ARGS, *self.engine.spawn[2:])
        self.pick(main=[0, 1])
        self.assertEqual(pool_apply.apply(self.p, "Pool A", [HERE, S2], [30])[0], "applied")
        self.assertEqual((json.loads(self.main_json())["gpu"], self.pc(HERE)["cards_why"]),
                         ([0, 1], pool_apply.MAIN_OFF.format(pc="Main PC", what="parking (--conversation-cache-mib)")))

    def alone(self, **config) -> tuple:
        """Pool M, the main PC alone, applied on the run config with `config` added: how it ended, the "gpu" written,
        the cards, cut and split devices its engine starts on."""
        self.p.written = self.p.config = {**self.p.config, **config}
        (self.tmp / "main.json").write_text(json.dumps(self.p.written, indent=1))
        if "Pool M" not in [x["name"] for x in self.pools]:
            self.pools.append({"name": "Pool M", "model": "m", "pcs": [HERE], "cuts": [], "path": "chain"})
            self.save_pools()
        ended = pool_apply.apply(self.p, "Pool M", [HERE], [])
        on = pool.flags(self.engine.spawn[1])
        return (ended[0], json.loads(self.main_json()).get("gpu"), self.engine.spawn[4].get("CUDA_VISIBLE_DEVICES"),
                on.get("--layer-split"), on.get("--split-device"))

    def test_the_main_alone_runs_on_both_cards_by_default(self):
        """With no pick or a pick of both, whatever cards the run config names, the main PC alone shares every layer
        between its two cards at the engine's own cut, which GET /pool shows from the engine's start line with nothing
        pending.  The run config holds no cut, and a server started on it gives the engine the same split and cards, or
        none when it names one card."""
        for picked, named in ((None, {}), (None, {"gpu": [0, 1]}), (None, {"gpu": [0]}), ([1, 0], {}),
                              ([0, 1], {"gpu": [1]})):
            with self.subTest(picked=picked, named=named):
                self.doCleanups()
                self.setUp()
                self.pick(main=picked)
                self.assertEqual(self.alone(pool_args=self.p.config["args"], **named),
                                 ("applied", [0, 1], "0,1", "auto", None))
                self.engine.terminal_stages = parse_engine_stage_line(
                    "strata serve: layer split: layers 0-22 (CUDA0), 23-47 (CUDA1), one hand-off per window")
                cfg = json.loads((self.tmp / "main.json").read_text())
                self.assertFalse({"--layer-split", "--split-device"} & set(cfg["args"]))
                self.assertEqual([[pool.flags(engine_args({**cfg, **one}, announce=False)).get(f) for f in
                                   ("--layer-split", "--split-device")] for one in ({}, {"gpu": 1})],
                                 [["auto", None], [None, None]])
                self.assertEqual(ordered_gpus(cfg, {0: 46, 1: 68}), [0, 1])
                restarted = pool.Pool(self.svc, self.tmp / "cluster.json", cfg["pool_facts"], cfg.get("pool_cuts"), cfg,
                                      copy.deepcopy(cfg), self.tmp / "main.json")
                restarted.waited, restarted.live[HERE] = True, self.p.live[HERE]
                for p in (self.p, restarted):
                    got = p.view()
                    main = next(x for x in got["pcs"] if x["id"] == HERE)
                    self.assertEqual(([(c["owner_on"], c["layers"], c["head"]) for c in main["cards"]],
                                      main["stale_limit"], got["serving"]["cuts"]),
                                     ([(True, [0, 23], False), (True, [23, 48], True)], False, []))
                    self.assertEqual([x["name"] for x in got["pools"] if x["applied"]], ["Pool M"])
                self.assertEqual(pool_apply.apply(self.p, "Pool A", [HERE, S2], [30])[0], "applied")
                self.assertEqual(pool.flags(json.loads(self.main_json())["args"])["--layer-split"], "12,30")

    def test_a_main_alone_on_one_card_moves_to_its_default_on_apply(self):
        """Serving alone on the card its owner picked, then with no pick or both ticked: both cards show as a pending
        change, which an apply of the same layout carries out."""
        for card, then in ((1, None), (1, [0, 1]), (0, [0, 1])):
            with self.subTest(card=card, then=then):
                self.pick(main=[card])
                self.assertEqual(self.alone(), ("applied", [card], str(card), None, None))
                self.pick(main=then)
                self.assertTrue(self.pc(HERE)["stale_limit"])
                self.assertEqual(self.alone(), ("applied", [0, 1], "0,1", "auto", None))

    def test_the_shown_cut_follows_the_order_the_server_started_the_cards_in(self):
        """Card 0 is the larger and faster one and the run config names [0, 1]: a server start runs it last, so it
        shows the later layers and the head.  Beside a remote stage the run config's order stays."""
        self.cards[:] = [self.RTX_3080, self.RTX_3070]
        cfg = {k: v for k, v in self.p.config.items() if k not in pool_apply.POOL_KEYS}
        cfg = {**cfg, "gpu": [0, 1], "args": pool_apply.without(cfg["args"], pool.LAYOUT)}
        self.p.config = self.p.written = cfg
        self.p.cuts = None
        pooled, self.svc.gpus = self.engine.spawn, ordered_gpus(cfg, {0: 68, 1: 46})
        self.engine.spawn = (pooled[0], [*cfg["args"], "--layer-split", "auto"], *pooled[2:])
        self.engine.terminal_stages = parse_engine_stage_line(
            "strata serve: layer split: layers 0-22 (CUDA0), 23-47 (CUDA1), one hand-off per window")
        main = self.pc(HERE)
        self.assertEqual(([(c["layers"], c["head"]) for c in main["cards"]], main["stale_limit"]),
                         ([([23, 48], True), ([0, 23], False)], False))
        infos = {HERE: self.p.live[HERE]}
        self.assertEqual(self.p.runs(HERE, [*cfg["args"], "--layer-split", "12,30", "--split-device", "1",
                                            "--remote-stage", "192.0.2.12:7841"], infos, [])[HERE], ([0, 1], [12]))

    def test_a_main_alone_keeps_the_cut_its_run_config_sets(self):
        """The run config's own "layer_split" and "split_skip_if_fits" reach the engine as at a server start; a
        "layer_split" for another number of cards is refused."""
        self.assertEqual(self.alone(layer_split="24", split_skip_if_fits=True), ("applied", [0, 1], "0,1", "24", None))
        self.assertIn("--split-skip-if-fits", self.engine.spawn[1])
        self.p.config = self.p.written = {**self.p.config, "layer_split": "16,32"}
        (self.tmp / "main.json").write_text(json.dumps(self.p.written))
        self.assertEqual(pool_apply.refusal(self.p, self.p.gather(), self.named("Pool M"), serves_ok=True)[0],
                         pool_apply.NOT_MADE)

    def test_a_main_alone_uses_both_cards_with_what_a_plain_split_runs(self):
        """Parking, pipelined windows, the loop adapter and the overlapped split work on a plain layer split, so they
        keep the main PC alone on both cards, unlike in a pool.  The Qwen4 engine's session files do too."""
        plain = pool_apply.without(ARGS, pool.LAYOUT)
        for picked in (None, [0, 1]):
            for more in ([], ["--pipeline-windows", "2"], ["--loop-adapter", "a.safetensors"]):
                with self.subTest(picked=picked, more=more):
                    self.doCleanups()
                    self.setUp()
                    self.pick(main=picked)
                    args = [*ARGS, *more]
                    self.engine.spawn = (self.engine.spawn[0], args, *self.engine.spawn[2:])
                    self.assertEqual(self.alone(args=args, gpu=[0, 1]), ("applied", [0, 1], "0,1", "auto", None))
                    self.assertEqual(json.loads((self.tmp / "main.json").read_text())["args"],
                                     [*plain, *more])
                    main = self.pc(HERE)
                    self.assertEqual((main["stale_limit"], main.get("cards_why")), (False, None))
        self.assertIsNone(pool_apply.main_keeps(self.p, [], {"STRATA_SPLIT_OVERLAP": "1"}, True))
        self.p.config = {**self.p.config, "slot_save_path": "sessions", "arch": "qwen4"}
        with mock.patch("serve.qwen4_kind.is_qwen4", return_value=True):
            self.assertEqual([pool_apply.main_keeps(self.p, [], {}, alone) for alone in (True, False)],
                             [None, pool_apply.SESSIONS])

    def test_a_main_alone_with_what_a_plain_split_turns_off(self):
        """Session files and the switches a layer split ignores: with no pick the main PC alone runs on its larger
        card and says why, also pending while it still runs on both; with both picked it runs on both and says what
        is off."""
        env = self.cfg["env"]
        for key, value, what in (("slot_save_path", "sessions", pool_apply.SESSIONS),
                                 *(("env", {**env, k: "1"}, k) for k in
                                   ("STRATA_ADAPT_OVERLAP", "STRATA_PCIE_BALANCE", "STRATA_HC_REQ8"))):
            for picked, line, want in ((None, pool_apply.MAIN_KEEPS, ([1], "1", None, None)),
                                       ([0, 1], pool_apply.MAIN_OFF, ([0, 1], "0,1", "auto", None))):
                with self.subTest(what=what, picked=picked):
                    self.doCleanups()
                    self.setUp()
                    self.assertEqual(self.alone()[1], [0, 1])
                    self.pick(main=picked)
                    self.p.config = self.p.written = {**self.p.config, key: value}
                    self.engine.spawn[4].update(self.p.config["env"])
                    main = self.pc(HERE)
                    self.assertEqual((main["stale_limit"], main["cards_why"]),
                                     (picked is None, line.format(pc="Main PC", what=what)))
                    self.assertEqual(self.alone(), ("applied" if picked is None else "unchanged", *want))
                    main = self.pc(HERE)
                    self.assertEqual((main["stale_limit"], main["cards_why"]),
                                     (False, line.format(pc="Main PC", what=what)))

    def test_two_picked_cards_that_cannot_share_run_the_larger_alone(self):
        """A picked card that gives no SMs: the main PC alone runs on the larger one, nothing pending, and says why."""
        self.cards[0] = {k: v for k, v in self.RTX_3070.items() if k != "sms"}
        self.pick(main=[0, 1])
        self.assertEqual(self.alone(), ("applied", [1], "1", None, None))
        main = self.pc(HERE)
        self.assertEqual((main["stale_limit"], main["cards_why"]), (False, pool_apply.NOT_NVIDIA.format(pc="Main PC")))

    def test_the_main_alone_waits_for_its_cards_to_be_read(self):
        """Right after a server start nothing is known of the cards that the pick or the run config names: Apply says
        so and asks for them, and once they are read it runs on them."""
        for picked, named, want in (([1], {}, ([1], "1", None, None)), (None, {"gpu": [0, 1]},
                                                                       ([0, 1], "0,1", "auto", None))):
            with self.subTest(picked=picked):
                self.doCleanups()
                self.setUp()
                self.pick(main=picked)
                read, before = self.p.live.pop(HERE), self.engine.spawn
                self.assertEqual(self.alone(**named)[0], "unchanged")
                self.assertEqual(pool_apply.refusal(self.p, self.p.gather(), self.named("Pool M")),
                                 (pool_apply.NOT_READ, None))
                self.assertIs(self.engine.spawn, before)
                self.p.ask.assert_called()
                self.p.live[HERE] = read
                self.assertEqual(self.alone(**named), ("applied", *want))

    def test_a_main_alone_whose_cards_could_not_be_read_is_asked_again(self):
        """A look that got no card from nvidia-smi: Apply says so and changes nothing, whether the pick or the run
        config names a card.  A PC without nvidia-smi is not refused for it."""
        for picked, named in (([0, 1], {}), (None, {"gpu": [0, 1]})):
            with self.subTest(picked=picked):
                self.doCleanups()
                self.setUp()
                self.pick(main=picked)
                self.p.live[HERE] = {"ram_mib": 65536, "gpus": []}
                with mock.patch("shutil.which", return_value="nvidia-smi"):
                    self.assertEqual(self.alone(**named)[0], "unchanged")
                    self.assertEqual(pool_apply.refusal(self.p, self.p.gather(), self.named("Pool M")),
                                     (pool_apply.NOT_READ, None))
                with mock.patch("shutil.which", return_value=None):
                    self.assertIsNone(pool_apply.refusal(self.p, self.p.gather(), self.named("Pool M"))[0])

    def test_a_start_that_fails_on_a_default_card_names_it(self):
        """The engine does not start on both main PC cards: the old layout comes back, and the line names the card the
        default turned on and says how to turn it off."""
        self.engine.fail = 1
        got = pool_apply.apply(self.p, "Pool A", [HERE, S2], [30])
        self.assertEqual(got[0], "back")
        self.assertTrue(got[1].endswith(pool_apply.DEFAULT_OFF.format(cards="Main PC's RTX 3070", it="it")), got[1])


class OnePcTest(Setup):
    """Pool M, Main PC alone, applied while Pool A serves, then Pool A applied back."""

    def setUp(self):
        super().setUp()
        self.pools.append({"name": "Pool M", "model": "m", "pcs": [HERE], "cuts": [], "path": "chain"})
        self.save_pools()

    def test_main_pc_alone_is_applied_and_put_back(self):
        self.assertEqual(pool_apply.apply(self.p, "Pool M", [HERE], []), ("applied", "Pool M serves now."))
        self.assertEqual([c[:2] for c in self.calls if c[1] != "/info"],
                         [(pool_check.MAIN, "unload"), ("Server 2", "/stop"), (pool_check.MAIN, "restart")])
        args = self.calls[-1][2][0]
        self.assertFalse({"--layer-split", "--split-device", "--remote-stage"} & set(args))
        files = self.files()
        self.assertNotIn("nodes.json", files)
        self.assertNotIn("apply.json", files)
        main = json.loads(files["main.json"])
        self.assertEqual(("pool_cuts" in main, "pool_members" in main, main["pool_facts"]), (False, False, FACTS))
        got = self.p.view()
        self.assertEqual((got["apply"]["result"], got["apply"]["pool"], got["serving"]["pcs"]),
                         ("applied", "Pool M", [HERE]))
        self.assertEqual([x["name"] for x in got["pools"] if x["applied"]], ["Pool M"])
        self.assertEqual((self.svc.applying, self.p.doing), (None, None))
        self.assertEqual(pool_apply.apply(self.p, "Pool M", [HERE], []), ("unchanged", pool_apply.SERVES))
        self.calls.clear()
        self.assertEqual(pool_apply.apply(self.p, "Pool A", [HERE, S2], [30]), ("applied", "Pool A serves now."))
        self.assertEqual(pool.flags(self.calls[-1][2][0])["--remote-stage"], "192.0.2.12:7841")
        self.assertEqual(self.p.view()["serving"]["pcs"], [HERE, S2])

    def test_serving_is_the_layout_the_engine_starts_on(self):
        """While Main PC's engine starts, GET /pool's serving is the layout it starts on: alone, the old chain on the
        way back, alone again, then the chain put back, and never PC 3, which is on standby.  A look that begins
        before the main step's switch and is held in the key folder's read until after the switch still sees the old
        layout whole."""
        seen, across, restart, step, started = [], [], self.engine.restart, pool_apply.step, pool_apply.main_started
        held, go, looks = threading.Event(), threading.Event(), []
        self.engine.restart = lambda tries=3: (seen.append(self.p.view()["serving"]["pcs"]), restart(tries))

        def own_id(keys):
            if threading.current_thread().name == "look":
                held.set()
                go.wait(5)
            return HERE

        def look() -> None:
            got = self.p.view()["serving"]
            across.append((got["pcs"], got["cuts"]))

        def main_step(p, name, *a, **kw):
            step(p, name, *a, **kw)
            if name == "main":
                held.clear(), go.clear(), looks.append(threading.Thread(target=look, name="look"))
                looks[-1].start()
                held.wait(5)

        def main_started(*a, **kw):
            if looks and looks[-1].is_alive():
                go.set()
                looks[-1].join(5)
            return started(*a, **kw)
        with mock.patch.object(sn, "own_id", side_effect=own_id), mock.patch.object(pool_apply, "step", main_step), \
                mock.patch.object(pool_apply, "main_started", main_started):
            self.engine.fail = 1
            self.assertEqual(pool_apply.apply(self.p, "Pool M", [HERE], [])[0], "back")
            self.assertEqual(pool_apply.apply(self.p, "Pool M", [HERE], [])[0], "applied")
            self.assertEqual(pool_apply.apply(self.p, "Pool A", [HERE, S2], [30])[0], "applied")
        self.assertEqual(seen, [[HERE], [HERE, S2], [HERE], [HERE, S2]])
        self.assertEqual(across, [([HERE, S2], [30]), ([HERE, S2], [30]), ([HERE], [])])

    def test_a_restart_on_its_run_config_serves_main_pc_alone(self):
        """The run config the apply leaves has no remote stage, so the server starts the engine alone without asking
        any worker (server.py), and the pool it makes shows Pool M serving."""
        self.assertEqual(pool_apply.apply(self.p, "Pool M", [HERE], []), ("applied", "Pool M serves now."))
        cfg = json.loads((self.tmp / "main.json").read_text())
        self.assertNotIn("--remote-stage", cfg["args"])
        p = pool.Pool(self.svc, self.tmp / "cluster.json", cfg.get("pool_facts"), cfg.get("pool_cuts"), cfg,
                      copy.deepcopy(cfg), self.tmp / "main.json")
        p.waited = True
        got = p.view()
        self.assertEqual((got["serving"]["pcs"], got["apply"]["result"]), ([HERE], None))
        self.assertEqual([x["name"] for x in got["pools"] if x["applied"]], ["Pool M"])

    def test_a_failed_start_alone_puts_the_pool_back(self):
        self.engine.fail = 1
        before = self.files()
        line = pool_apply.BACK.format(pool="Pool M", why=pool_apply.WHY_MAIN)
        self.assertEqual(pool_apply.apply(self.p, "Pool M", [HERE], []), ("back", line))
        self.assertEqual([c[:2] for c in self.calls if c[1] not in ("/info", "/fetch")],
                         [(pool_check.MAIN, "unload"), ("Server 2", "/stop"), (pool_check.MAIN, "restart"),
                          ("Server 2", "/start"), (pool_check.MAIN, "restart")])
        self.assertEqual(pool.flags(self.calls[-1][2][0])["--remote-stage"], "192.0.2.12:7841")
        self.assertEqual(self.files(), before)
        self.assertEqual(self.p.view()["serving"]["pcs"], [HERE, S2])

    def test_main_pc_alone_reads_from_its_drive_unless_that_is_off(self):
        """2 GiB of experts a layer: 64 GiB of RAM, less the main PC's keep, hold about 55 of the 96 GiB."""
        self.p.facts = {**FACTS, "layer_arena_bytes": str(2 * 2**30)}
        self.assertIsNone(pool_apply.refusal(self.p, self.p.gather(), self.named("Pool M"))[0])
        self.assertEqual(pool_members.set_drive(self.tmp / "cluster.json", False), (True, "Reading from the drive is off."))
        self.assertEqual(json.loads((self.tmp / "cluster.json").read_text())["main"], {"drive_read": False})
        line = pool_apply.NO_DRIVE.format(held=55, needed=96)
        self.assertEqual(pool_apply.refusal(self.p, self.p.gather(), self.named("Pool M")), (line, None))
        self.assertFalse(next(x for x in self.p.view()["pcs"] if x["id"] == HERE)["drive_read"])
        pool_members.set_drive(self.tmp / "cluster.json", True)
        self.assertTrue(next(x for x in self.p.view()["pcs"] if x["id"] == HERE)["drive_read"])

    def test_an_unknown_memory_is_refused_only_with_the_switch_off(self):
        del self.facts[HERE]["info"]["ram_mib"]
        (self.tmp / "check.json").write_text(json.dumps({"v": 1, "pcs": self.facts, "links": self.links}))
        self.assertIsNone(pool_apply.refusal(self.p, self.p.gather(), self.named("Pool M"))[0])
        pool_members.set_drive(self.tmp / "cluster.json", False)
        self.assertEqual(pool_apply.refusal(self.p, self.p.gather(), self.named("Pool M")),
                         (pool_apply.NO_RAM.format(pc=pool_check.MAIN), None))

    def test_main_pc_alone_is_refused_without_a_pools_files(self):
        (self.tmp / "nodes.json").unlink()
        self.assertEqual(pool_apply.apply(self.p, "Pool M", [HERE], []), ("unchanged", pool_apply.OLD_CONFIG))


class CopyTest(Setup):
    """Pool C gives PC 3 layers 30 to 47 its drive lacks: the apply copies them first (pool_copy.send stands in for the
    ship), while the old layout serves."""

    def setUp(self):
        super().setUp()
        self.lacking = ["models/owner--m/m.gguf" + stage_ship.LACKS]
        self.item = types.SimpleNamespace(rel="models/owner--m/m.gguf", nbytes=7_000_000_000)
        self.seen, self.answer = [], None
        for patch in (mock.patch.object(stage_ship, "wanted", return_value=[]),
                      mock.patch.object(stage_ship, "to_send", side_effect=lambda ask, items: [self.item] if self.lacking else []),
                      mock.patch.object(pool_copy.stage_tune, "model_layers", return_value=(48, [])),
                      mock.patch.object(pool_copy, "send", side_effect=self.send)):
            patch.__enter__()
            self.addCleanup(patch.__exit__, None, None, None)

    def send(self, job, stop_when):
        """The ship: half the bytes, what GET /pool and svc.applying say then, then the rest unless stopped."""
        stopped = stop_when(job["bytes"] // 2)
        self.seen.append((self.svc.applying, self.p.view()["pcs"][2]["copy"],
                          [c[1] for c in self.calls if c[1] not in ("/info", "/ranges", "/fetch")]))
        if self.answer:
            raise SystemExit(self.answer)
        if stopped:
            raise SystemExit(stage_ship.STOPPED)
        self.lacking = []

    def applied(self) -> tuple[str, str]:
        return pool_apply.apply(self.p, "Pool C", [HERE, S3], [30])

    def test_the_apply_copies_first_while_the_old_layout_serves(self):
        self.assertEqual(self.applied(), ("applied", "Pool C serves now."))
        self.assertEqual(self.seen, [(None, {"state": "copying", "layers": [30, 47], "from": pool_check.MAIN,
                                             "done_bytes": 3_500_000_000, "total_bytes": 7_000_000_000}, [])])
        self.assertEqual((self.p.copies, self.p.view()["pcs"][2]["copy"]), ({}, None))
        self.assertEqual(self.p.apply_state["steps"], 5)

    def test_a_pc_that_names_no_model_gets_this_pcs(self):
        cluster = json.loads((self.tmp / "cluster.json").read_text())
        del cluster["nodes"][1]["model"]
        (self.tmp / "cluster.json").write_text(json.dumps(cluster))
        line, plan = pool_apply.refusal(self.p, self.p.gather(), self.named("Pool C"))
        self.assertEqual((line, plan["reqs"][0]["model"], plan["copies"][0]["bytes"]),
                         (None, {"dir": self.tmp.name, "native": "m.gguf", "pack": "pk", "profile": "p.bin"},
                          7_000_000_000))
        self.assertEqual(self.svc.applying, None)

    def test_too_little_free_disk_is_refused(self):
        self.agents.info["PC 3"] = {"drive": {"free_mib": 1024}}
        self.assertEqual(self.applied(), ("unchanged", "PC 3 has too little free disk for layers 30 to 47: they need "
                                                       "7.0 GB, it has 1.1 GB."))
        self.assertEqual(self.seen, [])

    def test_a_copy_beyond_the_ram_limit_is_refused_before_it_starts(self):
        self.agents.info["PC 3"] = {"limit": {"vram_mib": None, "ram_mib": 16384}}
        with mock.patch.object(pool_copy.stage_node, "experts_mib", return_value=18 * 1024) as size:
            self.assertEqual(self.applied(), ("unchanged", "PC 3 may use at most 16 GB of RAM, and layers 30 to 47 "
                                                           "need 18.0 GB."))
        self.assertEqual(size.call_args.args[1:], (30, 48))
        self.assertEqual(self.seen, [])

    def test_a_cancel_or_a_cut_off_copy_changes_nothing(self):
        for answer, line, state in (
                (None, pool_copy.CANCELLED.format(layers="30 to 47", pc="PC 3"), None),
                ("ship: models/owner--m/m.gguf at 0: ConnectionRefusedError: refused",
                 "Layers 30 to 47 could not be copied to PC 3: its agent stopped answering.", "failed")):
            with self.subTest(line=line):
                self.setUp()
                self.answer = answer
                with mock.patch.object(pool_copy, "stopped", return_value=not answer):
                    self.assertEqual(self.applied(), ("unchanged", line))
                self.assertEqual([c[1] for c in self.calls if c[1] not in ("/info", "/ranges", "/fetch")], [])
                self.assertEqual(((self.p.copies.get(S3) or {}).get("state"), self.p.doing), (state, None))
                self.doCleanups()

    def test_cancel_is_refused_when_no_copy_runs(self):
        self.assertEqual(pool_copy.cancel(self.p), (409, {"error": {"type": "copy_idle", "message": pool_copy.IDLE}}))
        self.p.copies[S3] = {"state": "copying"}
        self.assertEqual(pool_copy.cancel(self.p), (200, {"ok": True}))
        self.assertTrue(self.p.copy_stop.is_set())

    def test_the_source_is_the_fastest_holder_else_the_main_pc(self):
        links = {frozenset((HERE, S3)): 900.0, frozenset((S2, S3)): 2000.0, frozenset((S2, "x")): None}
        self.assertEqual(pool_copy.source(S3, [HERE, S2], links, HERE), S2)
        self.assertEqual(pool_copy.source(S3, [HERE, S2], {**links, frozenset((S2, S3)): 900.0}, HERE), HERE)
        self.assertEqual(pool_copy.source("x", [HERE, S2], links, HERE), HERE)


class FlagTest(unittest.TestCase):
    """While the pool changes: a request that came before is answered, a new one gets 503 with the apply's words."""

    def setUp(self):
        self.engine = MockEngine(ByteTokenizer(), "x" * 40, delay_s=0.02)
        self.svc = Service(self.engine, ByteTokenizer(), ChatTemplate(TEMPLATE), model_name="m")
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def ask(self, out: list, path: str = "/v1/chat/completions") -> None:
        """One request; its status, its Retry-After and its answer's message or text appended to `out`."""
        body = json.dumps({"model": "m", "max_tokens": 40, "messages": [{"role": "user", "content": "hi"}],
                           "prompt": "hi"})
        req = urllib.request.Request(f"http://127.0.0.1:{self.httpd.server_address[1]}{path}",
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

    def test_a_request_while_a_worker_is_gone_gets_503_at_once(self):
        line = pool.NO_WORKER.format(pcs="PC 2", how=pool_apply.RESTART)
        self.svc.pool = types.SimpleNamespace(worker_gone=lambda: line)
        after = []
        for path in ("/v1/chat/completions", "/v1/completions"):
            self.ask(after, path)
        self.assertEqual(after, [(503, "30", line)] * 2)

    def test_a_drain_that_times_out_changes_nothing(self):
        self.svc.applying = pool_apply.WORDS
        with self.svc.status_lock:
            self.svc.status["busy"] = True
        t0 = time.time()
        self.assertFalse(pool_apply.drain(self.svc, 0.3))
        self.assertLess(time.time() - t0, 2)
        self.assertTrue(self.svc.fifo.acquire(blocking=False))
        self.svc.fifo.release()

    def test_an_apply_ends_the_idle_warmup(self):
        """The server's idle warm-up reads the last prompt again after a start: an apply does not wait for all of it."""
        self.svc.idle_warmup_enabled, self.svc._last_warmup_prompt = True, [65] * 16
        self.engine.generate = lambda *a: (time.sleep(0.02) for _ in range(500))
        got = []
        t = threading.Thread(target=lambda: got.append(self.svc._run_idle_warmup_once()))
        t.start()
        time.sleep(0.2)
        self.svc.applying = pool_apply.WORDS
        self.assertTrue(pool_apply.drain(self.svc, 2))
        t.join()
        self.svc.fifo.release()
        self.assertEqual(got, ["cancelled"])

    def test_the_idle_warmup_runs_on_one_pc_only(self):
        self.svc.idle_warmup_enabled, self.svc._last_warmup_prompt = True, [65] * 16
        for remote, got in ((True, "disabled"), (False, "warmed")):
            self.engine.remote_stage = remote
            with mock.patch.object(self.engine, "generate", return_value=iter([None])) as generate:
                self.assertEqual(self.svc._run_idle_warmup_once(), got)
            self.assertEqual(generate.call_count, 0 if remote else 1)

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


class RefusedTest(unittest.TestCase):
    def test_a_refused_link_names_the_worker_that_refused(self):
        """PC 2's relay ends because PC 4's worker refused its link: the line names PC 4, the one that refused."""
        reqs = [{"name": "PC 2", "port": 7841}, {"name": "PC 4", "port": 7841}]
        plan = {"old": [], "gone": [], "strays": [], "reqs": reqs, "node": lambda s: s["name"], "ctx": None}
        p = types.SimpleNamespace(apply_state={"step": None, "done": 0, "steps": 4})
        said = "'the worker exited'\nrelay: remote stage: the worker refused: the main process's window (12) is larger"
        with mock.patch.object(pool_apply.stage_tune, "stop_workers", return_value=[]), \
                mock.patch.object(pool_apply.stage_tune, "start_workers", side_effect=[None, ("PC 2", said, False)]), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(pool_apply.forward(p, plan, []), "PC 4's worker refused PC 2's link")


class UnlinkedTest(unittest.TestCase):
    def test_a_removal_refused_once_is_tried_again(self):
        """Windows refuses the removal while another thread reads the file; the second try removes it."""
        path = Path(tempfile.mkdtemp()) / "nodes.json"
        self.addCleanup(shutil.rmtree, path.parent, True)
        path.write_text("[]")
        real, tries = Path.unlink, []

        def unlink(p):
            tries.append(p)
            if len(tries) == 1:
                raise PermissionError()
            real(p)
        with mock.patch.object(Path, "unlink", unlink):
            pool_apply.unlinked(path)
        self.assertEqual((len(tries), path.exists()), (2, False))


if __name__ == "__main__":
    unittest.main()
