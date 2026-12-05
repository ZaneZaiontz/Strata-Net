"""serve/pool_apply.py: the first layout of a pool whose main PC serves alone, with the stand-in agents and engine of
the apply tests (no hardware)."""
from __future__ import annotations

import copy
import http.client
import json
from pathlib import Path
from unittest import mock

from serve.test_pool_apply import ARGS, FACTS, HERE, S3, Setup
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

    def applied(self) -> tuple[str, str]:
        with mock.patch.object(pool_apply, "MAIN_READY_S", 0.3), mock.patch.object(pool_apply, "END_S", 0.3):
            return pool_apply.apply(self.p, "Pool C", [HERE, S3], [30])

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
