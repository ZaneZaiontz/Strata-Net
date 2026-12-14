"""serve/pool_apply.py: the first layout of a pool whose main PC serves alone, with the stand-in agents and engine of
the apply tests (no hardware)."""
from __future__ import annotations

import contextlib
import copy
import http.client
import io
import json
import os
from pathlib import Path
from unittest import mock

from serve.test_pool_apply import ARGS, FACTS, HERE, S2, S3, Setup
from serve import pool, pool_apply
import pool_check
import stage_tune

ALONE = ARGS[:-6]
NODE = {"kv_host_layer": "1024"}
MAIN = pool_check.MAIN


class First(Setup):
    """The server of the apply tests serving alone: its run config, strata-m.json, names the pool and nothing more
    (as Start a pool leaves it), with no nodes.json, and its engine runs without the layout flags.  The model's facts
    are read by a stand-in pool_facts, which notes the call as ("probe", whether the engine was up)."""

    def setUp(self):
        super().setUp()
        t = self.tmp
        for name in ("main.json", "nodes.json"):
            (t / name).unlink()
        self.run, self.read = t / "strata-m.json", (FACTS, NODE)
        self.one = {"exe": "strata", "cwd": str(t), "model_name": "m", "args": ALONE, "env": {},
                    "pool": str(t / "cluster.json")}
        self.engine.spawn = ("strata", ALONE + ["--draft-costs", "1"], str(t), None, {}, False, None)
        self.started_on(self.one, None)
        patch = mock.patch.object(stage_tune, "pool_facts", side_effect=lambda cfg: (
            self.calls.append((MAIN, "probe", (self.engine.up, cfg["args"]))), self.read)[1])
        patch.start()
        self.addCleanup(patch.stop)

    def started_on(self, cfg: dict, facts: dict | None) -> None:
        """The run config written as `cfg` and the server's pool made from it."""
        self.run.write_text(json.dumps(cfg, indent=1))
        self.svc.config_path = str(self.run)
        self.p = pool.Pool(self.svc, self.tmp / "cluster.json", facts, None, cfg, copy.deepcopy(cfg), self.run)
        self.svc.pool, self.p.waited = self.p, True

    def applied(self, name: str = "Pool C", pcs: tuple = (HERE, S3), cuts: list | None = None) -> tuple[str, str]:
        with mock.patch.object(pool_apply, "MAIN_READY_S", 0.3), mock.patch.object(pool_apply, "END_S", 0.3):
            return pool_apply.apply(self.p, name, list(pcs), [30] if cuts is None else cuts)

    def restarted(self) -> str:
        """The server started again on its files, its engine not loaded yet and its arguments the run config's: its log.
        self.p is its new Pool."""
        cfg = json.loads(self.run.read_text())
        self.engine.up, self.engine.spawn = False, (self.engine.spawn[0], list(cfg["args"]), *self.engine.spawn[2:])
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.started_on(cfg, cfg.get("pool_facts"))
        return out.getvalue()

    def done(self) -> list:
        """What was started, stopped and probed, in order: an engine start as its worker's address (None alone)."""
        out = []
        for who, path, body in self.calls:
            if path == "restart":
                out.append(("restart", pool.flags(body[0]).get("--remote-stage")))
            elif path == "probe":
                out.append(("probe", body[0]))
            elif path in ("unload", "/start", "/stop"):
                out.append((path, who))
        return out

    def alone_again(self) -> None:
        """The engine serves this PC alone on its old arguments, PC 3 runs no worker, the pool is free."""
        args, env, _ = next(c[2] for c in reversed(self.calls) if c[1] == "restart")
        self.assertEqual((args, env, self.engine.up), (ALONE + ["--draft-costs", "1"], {}, True))
        self.assertEqual((self.agents.ports["PC 3"], self.svc.applying, self.p.doing), ({}, None, None))
        self.assertEqual(self.p.gather()["serving"]["pcs"], [HERE])


class FirstApplyTest(First):
    """A first layout: the facts read with the engine down, then the apply as a pool's."""

    def test_a_first_layout_reads_the_facts_then_serves(self):
        self.assertEqual(self.applied(), ("applied", "Pool C serves now."))
        self.assertEqual(self.done(), [("unload", MAIN), ("probe", False), ("restart", None), ("unload", MAIN),
                                       ("/start", "PC 3"), ("restart", "192.0.2.13:7841")])
        probed = next(c[2][1] for c in self.calls if c[1] == "probe")
        self.assertEqual(pool.flags(probed)["--layer-split"], "30")
        args, env, _ = self.calls[-1][2]
        self.assertEqual(env, {"STRATA_STAGE_TLS": str(Path(self.tmp).resolve()), "STRATA_REMOTE_TIMING": "1"})
        files = self.files()
        self.assertNotIn("apply.json", files)
        self.assertEqual([(r["name"], r["begin"]) for r in json.loads(files["nodes.json"])], [("PC 3", 30)])
        run = json.loads(files["strata-m.json"])
        self.assertEqual((run["pool_members"], run["pool_cuts"], run["pool_facts"], run["pool_node_facts"],
                          run["pool_args"], run["model_name"]), ([S3], [30], FACTS, NODE, probed, "m"))
        got = self.p.view()
        self.assertEqual((got["apply"]["done"], got["apply"]["steps"], got["serving"]["pcs"]), (5, 5, [HERE, S3]))
        self.assertEqual((self.svc.applying, self.p.doing, self.p.facts, self.p.node_facts), (None, None, FACTS, NODE))
        self.calls.clear()
        self.assertEqual(self.applied(), ("unchanged", pool_apply.SERVES))

    def test_the_next_apply_keeps_the_model_name(self):
        self.assertEqual(self.applied(), ("applied", "Pool C serves now."))
        self.agents.ports["Server 2"] = {}
        self.assertEqual(self.applied("Pool A", (HERE, S2)), ("applied", "Pool A serves now."))
        self.assertEqual(json.loads(self.run.read_text())["model_name"], "m")

    def test_a_run_config_with_prefill_auto_gets_a_number(self):
        auto = [("auto" if x == "2944" else x) for x in ALONE]
        self.engine.spawn = ("strata", auto + ["--draft-costs", "1"], str(self.tmp), None, {}, False, None)
        self.started_on({**self.one, "args": auto}, None)
        self.assertEqual(self.applied(), ("applied", "Pool C serves now."))
        self.assertEqual(next(c[2]["prefill"] for c in self.calls if c[1] == "/start"), 2048)
        self.assertEqual(pool.flags(json.loads(self.run.read_text())["args"])["--prefill"], "2048")

    def test_the_engine_runs_on_the_chunk_and_context_its_workers_and_files_get(self):
        bare = ["--native", "m.gguf", "--pack", "pk", "--expert-profile", "p.bin", "--prefill", "auto"]
        self.engine.spawn = ("strata", bare + ["--draft-costs", "1"], str(self.tmp), None, {}, False, None)
        self.started_on({**self.one, "args": bare}, None)
        self.assertEqual(self.applied(), ("applied", "Pool C serves now."))
        want = {"--prefill": "2048", "--max-context": "131072"}
        start = next(c[2] for c in self.calls if c[1] == "/start")
        self.assertEqual((start["prefill"], start["extra"][-2:]), (2048, ["--max-context", "131072"]))
        run = json.loads(self.run.read_text())
        for args in (self.calls[-1][2][0], next(c[2][1] for c in self.calls if c[1] == "probe"), run["args"],
                     run["pool_args"]):
            self.assertEqual({f: pool.flags(args)[f] for f in want}, want)

    def test_the_engine_log_stays_where_the_run_config_had_it(self):
        for log in (None, "logs/engine.log"):
            with self.subTest(log=log):
                self.setUp()
                self.started_on({**self.one, **({"log": log} if log else {})}, None)
                self.assertEqual(self.applied(), ("applied", "Pool C serves now."))
                self.assertEqual(json.loads(self.run.read_text()).get("log"), log)
                self.doCleanups()

    def test_the_probe_runs_as_the_engine_runs(self):
        env = {"CUDA_VISIBLE_DEVICES": "1", "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "PATH": "libs"}
        self.engine.spawn = ("engine/strata", ALONE + ["--draft-costs", "1"], str(self.tmp), None, env, False, None)
        seen = []
        with mock.patch.object(stage_tune, "pool_facts", side_effect=lambda cfg: (seen.append(cfg), self.read)[1]):
            self.assertEqual(self.applied(), ("applied", "Pool C serves now."))
        self.assertEqual((seen[0]["exe"], {k: seen[0]["env"][k] for k in env}),
                         (os.path.join(self.tmp, "engine/strata"), env))

    def test_a_probe_that_fails_leaves_this_pc_serving_alone(self):
        real = pool_check.write_results

        def unsaved(path, data):
            if Path(path).name == "strata-m.json":
                raise OSError("disk full")
            real(path, data)

        def busy():
            self.svc.status["busy"] = True
            return mock.patch.object(pool_apply, "WAIT_S", 0.2)

        probe = [("unload", MAIN), ("probe", False), ("restart", None)]
        rows = [
            ("no facts", lambda: setattr(self, "read", ({}, {})), probe, pool_apply.FACTS_LOST),
            ("not saved", lambda: mock.patch.object(pool_check, "write_results", unsaved), probe,
             pool_apply.FACTS_LOST),
            ("no unload", lambda: mock.patch.object(self.engine, "unload", side_effect=RuntimeError("no")),
             [("restart", None)], pool_apply.FACTS_LOST),
            ("busy", busy, [], pool_apply.DRAINED),
        ]
        for name, change, calls, line in rows:
            with self.subTest(name):
                self.setUp()
                before = self.files()
                with change() or mock.MagicMock():
                    self.assertEqual(self.applied(), ("unchanged", line))
                self.svc.status["busy"] = False
                self.assertEqual((self.done(), self.files(), self.p.facts), (calls, before, {}))
                if calls:
                    self.alone_again()
                self.doCleanups()

    def test_a_check_that_needs_the_facts_refuses_after_the_probe(self):
        self.why = f"{S3}'s RAM cannot hold the experts"
        self.assertEqual(self.applied(), ("unchanged", "This layout does not fit: PC 3's RAM cannot hold the experts."))
        self.assertEqual(self.done(), [("unload", MAIN), ("probe", False), ("restart", None)])
        self.assertEqual(json.loads(self.run.read_text())["pool_facts"], FACTS)
        self.alone_again()

    def test_an_engine_that_does_not_come_back_after_the_probe_says_so(self):
        for how, line in (("fail", pool_apply.ALONE_DOWN.format(pool="Pool C", why=pool_apply.WHY_MAIN)),
                          ("stuck", pool_apply.ALONE_STUCK.format(pool="Pool C", why=pool_apply.WHY_UNLOAD))):
            with self.subTest(how):
                self.setUp()
                self.addCleanup(self.engine.freed.set)
                setattr(self.engine, how, 1)
                self.assertEqual(self.applied(), ("down", line))
                self.assertEqual((self.engine.up, self.p.facts, self.svc.applying, self.p.doing),
                                 (False, {}, None, None))
                self.assertNotIn("nodes.json", self.files())
                self.doCleanups()


class FirstFailTest(First):
    """Each failure point of a first layout whose facts were read already: the way back to this PC alone."""

    def setUp(self):
        super().setUp()
        self.started_on({**self.one, "pool_facts": FACTS, "pool_node_facts": NODE, "pool_args": ARGS}, FACTS)

    def test_every_failure_goes_back_to_this_pc_alone(self):
        real = pool_check.write_results

        def no_nodes(path, data):
            if Path(path).name == "nodes.json":
                raise OSError("disk full")
            real(path, data)

        def say(answer):
            return lambda: self.agents.say.__setitem__(("PC 3", "/start"), answer)

        died = {"ok": False, "port": 7841, "exit": 1, "error": "the worker ended while loading"}
        lost = {"ok": False, "error": "https://pc3.example:7840: timed out", "unanswered": True}
        start = [("unload", MAIN), ("/start", "PC 3")]
        stop = [("/stop", "PC 3"), ("restart", None)]
        main = [("restart", "192.0.2.13:7841")]
        rows = [
            (say({"ok": False, "error": "no model"}), start + [("restart", None)], pool_apply.WHY_START),
            (say(died), start + stop, pool_apply.WHY_START),
            (say(lost), start + stop, pool_apply.WHY_START),
            (say(http.client.BadStatusLine("x")), start + stop, pool_apply.WHY_BROKEN),
            (lambda: setattr(self.engine, "fail", 1), start + main + stop, pool_apply.WHY_MAIN),
            (lambda: setattr(self.engine, "hang", 1), start + main + [("unload", MAIN)] + stop, pool_apply.WHY_MAIN),
            (lambda: mock.patch.object(pool_check, "write_results", no_nodes), start + main + stop,
             pool_apply.WHY_FILES),
            (lambda: mock.patch.object(self.engine, "unload", side_effect=RuntimeError("no")), [("restart", None)],
             pool_apply.WHY_UNLOAD),
        ]
        for change, calls, why in rows:
            with self.subTest(why=why, calls=calls):
                self.setUp()
                before = self.files()
                with change() or mock.MagicMock():
                    got = self.applied()
                self.assertEqual(got, ("back", pool_apply.ALONE_BACK.format(pool="Pool C", why=why.format(pc="PC 3"))))
                self.assertEqual((self.done(), self.files()), (calls, before))
                self.alone_again()
                self.doCleanups()

    def test_facts_saved_for_other_engine_args_are_read_again(self):
        kv = ALONE + ["--kv", "q4"]
        self.engine.spawn = ("strata", kv + ["--draft-costs", "1"], str(self.tmp), None, {}, False, None)
        self.started_on({**self.one, "args": kv, "pool_facts": FACTS, "pool_node_facts": NODE, "pool_args": ARGS},
                        FACTS)
        self.assertEqual(self.applied(), ("applied", "Pool C serves now."))
        self.assertEqual(self.done()[:3], [("unload", MAIN), ("probe", False), ("restart", None)])
        self.assertEqual(pool.flags(json.loads(self.run.read_text())["pool_args"])["--kv"], "q4")

    def test_a_run_config_that_cannot_be_written_leaves_no_nodes_json(self):
        real = pool_check.write_results

        def no_run(path, data):
            if Path(path).name == "strata-m.json":
                raise OSError("disk full")
            real(path, data)

        before = self.files()
        with mock.patch.object(pool_check, "write_results", no_run):
            self.assertEqual(self.applied(), ("back", pool_apply.ALONE_BACK.format(pool="Pool C",
                                                                                   why=pool_apply.WHY_FILES)))
        self.assertEqual(self.files(), before)

    def test_apply_json_that_cannot_be_written_changes_nothing(self):
        real = pool_check.write_results
        with mock.patch.object(pool_check, "write_results", lambda path, data: (_ for _ in ()).throw(
                OSError("disk full")) if Path(path).name == "apply.json" else real(path, data)):
            self.assertEqual(self.applied(), ("unchanged", pool_apply.NOT_RECORDED))
        self.assertEqual((self.done(), self.svc.applying, self.p.doing), ([], None, None))

    def test_an_error_nobody_expected_says_this_pc_alone(self):
        real = pool_apply.step
        with mock.patch.object(pool_apply, "step", lambda p, name, *a, **kw: (_ for _ in ()).throw(
                RuntimeError("boom")) if name == "main" else real(p, name, *a, **kw)):
            self.assertEqual(self.applied(), ("down", pool_apply.ALONE_DOWN.format(pool="Pool C",
                                                                                   why=pool_apply.WHY_BROKEN)))
        self.assertEqual((self.svc.applying, self.p.doing), (None, None))

    def test_a_way_back_that_fails_says_so(self):
        why = pool_apply.WHY_START.format(pc="PC 3")
        for how, line in (("fail", pool_apply.ALONE_DOWN.format(pool="Pool C", why=why)),
                          ("stuck", pool_apply.ALONE_STUCK.format(pool="Pool C", why=why))):
            with self.subTest(how):
                self.setUp()
                self.addCleanup(self.engine.freed.set)
                self.agents.say[("PC 3", "/start")] = {"ok": False, "error": "no model"}
                setattr(self.engine, how, 1)
                before = self.files()
                self.assertEqual(self.applied(), ("down", line))
                files = self.files()
                self.assertEqual(json.loads(files.pop("apply.json"))["from"]["nodes"], [])
                self.assertEqual((files, self.engine.up, self.svc.applying, self.p.doing), (before, False, None, None))
                self.doCleanups()

    def test_a_server_stop_in_a_first_apply_is_said_and_the_next_apply_stops_its_worker(self):
        real = pool_apply.main_started
        with mock.patch.object(pool_apply, "main_started", lambda svc, spawn, stop=None, first=None: (_ for _ in ()).throw(
                KeyboardInterrupt) if "--remote-stage" in spawn[1] else real(svc, spawn)), \
                self.assertRaises(KeyboardInterrupt):
            self.applied()
        self.assertEqual(self.agents.ports["PC 3"]["7841"]["begin"], 30)
        out = self.restarted()
        self.assertNotIn("nodes.json", self.files())
        self.assertIn("PC 3", out)
        self.assertEqual(self.p.view()["apply"]["line"], pool.FIRST_CUT_OFF + pool.FIRST_LEFT.format(pcs="PC 3"))
        self.calls.clear()
        self.agents.ports["Server 2"] = {}
        self.assertEqual(self.applied("Pool A", (HERE, S2)), ("applied", "Pool A serves now."))
        self.assertEqual(self.done(), [("unload", MAIN), ("/stop", "PC 3"), ("/start", "Server 2"),
                                       ("restart", "192.0.2.12:7841")])
        self.assertEqual((self.agents.ports["PC 3"], "apply.json" in self.files()), ({}, False))

    def test_each_way_undone_ends(self):
        """Pool C applied, then taken back to this PC alone by undone, as the fastest setup's job does."""
        real_write, real_unlink = pool_check.write_results, Path.unlink

        def fails(name):
            return mock.patch.object(pool_check, "write_results", lambda path, data: (_ for _ in ()).throw(
                OSError("disk full")) if Path(path).name == name else real_write(path, data))

        def busy():
            self.svc.status["busy"] = True
            return mock.patch.object(pool_apply, "WAIT_S", 0.2)

        def stuck():
            self.engine.stuck = 1
            self.addCleanup(self.engine.freed.set)
            return mock.patch.multiple(pool_apply, MAIN_READY_S=0.3, END_S=0.3)

        kept = pool_apply.UNDONE.format(why=pool_apply.WHY_UNLOAD) + pool_apply.RESTART_ALONE
        rows = [
            ("drained", busy, ("unchanged", pool_apply.DRAINED), True),
            ("not recorded", lambda: fails("apply.json"), ("unchanged", pool_apply.NOT_RECORDED), True),
            ("not written", lambda: fails("strata-m.json"), ("unchanged", pool_apply.NOT_WRITTEN), True),
            ("no unload", lambda: mock.patch.object(self.engine, "unload", side_effect=RuntimeError("no")),
             ("back", pool_apply.ALONE_SERVES.lstrip()), False),
            ("nodes.json stays", lambda: mock.patch.object(Path, "unlink", lambda path, *a, **kw: (
                _ for _ in ()).throw(OSError("busy")) if path.name == "nodes.json" else real_unlink(path, *a, **kw)),
             ("back", pool_apply.ALONE_SERVES.lstrip()), False),
            ("stuck", stuck, ("down", kept), False),
        ]
        for name, change, end, same in rows:
            with self.subTest(name):
                self.setUp()
                self.assertEqual(self.applied(), ("applied", "Pool C serves now."))
                before, self.svc.applying = self.files(), pool.BENCH_WORDS
                with change():
                    got = pool_apply.undone(self.p, self.one, ("strata", ALONE + ["--draft-costs", "1"], str(self.tmp),
                                                               None, {}, False, None))
                self.svc.status["busy"] = False
                self.assertEqual(got, end)
                files = self.files()
                if same:
                    self.assertEqual(files, before)
                else:
                    self.assertEqual(({k: v for k, v in json.loads(files["strata-m.json"]).items()
                                       if k not in pool_apply.FACT_KEYS}, "nodes.json" in files),
                                     (self.one, name == "nodes.json stays"))
                self.doCleanups()

    def test_main_pc_alone_starts_again_after_an_apply_ended_down(self):
        self.pools.append({"name": "Pool M", "model": "m", "pcs": [HERE], "cuts": [], "path": "chain"})
        self.save_pools()
        self.engine.fail = 2
        self.assertEqual(self.applied()[0], "down")
        self.assertFalse(self.engine.up)
        self.calls.clear()
        self.assertEqual(self.applied("Pool M", (HERE,), []), ("applied", "Pool M serves now."))
        self.assertEqual(self.done(), [("unload", MAIN), ("restart", None)])
        self.alone_again()

    def test_a_way_back_that_ends_down_leaves_no_foreign_worker(self):
        self.agents.say[("PC 3", "/stop")] = {"ok": False, "error": "no answer"}
        self.engine.fail = 2
        line = pool_apply.ALONE_DOWN.format(pool="Pool C", why=pool_apply.WHY_MAIN)
        self.assertEqual(self.applied(), ("down", line + pool_apply.LEFT.format(pcs="PC 3")))
        self.run.write_text(json.dumps({**json.loads(self.run.read_text()), "fit_max_tokens": False}))
        self.restarted()
        self.assertNotIn("nodes.json", self.files())
        self.assertEqual(self.p.view()["apply"]["line"], pool.FIRST_CUT_OFF + pool.FIRST_LEFT.format(pcs="PC 3"))
        del self.agents.say[("PC 3", "/stop")]
        self.calls.clear()
        self.assertEqual(self.applied(), ("applied", "Pool C serves now."))
        self.assertEqual(self.done(), [("unload", MAIN), ("/start", "PC 3"), ("restart", "192.0.2.13:7841")])
