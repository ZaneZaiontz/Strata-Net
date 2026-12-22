"""serve/pool_fastest.py: the job of "Test and find the fastest setup", with the stand-in agents, engine and
requests of the benchmark tests (no hardware)."""
from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

from serve.test_pool_apply import FACTS, HERE, S2, S3
from serve.test_pool_bench import EST, EXPECTED, Route
from serve.test_pool_first import ALONE, MAIN, First
from serve import pool, pool_apply, pool_bench, pool_copy, pool_fastest
import pool_check
import stage_ship
import stage_tune

S4 = "88bb00cc11dd22ee"
PICKED = ("192.0.2.13:7841", "30")
BACK = ("192.0.2.12:7841", "30")
FOURTH = ("192.0.2.14:7841", "30")
HALF = ("192.0.2.13:7841", "24")
PER_BENCH = 12


class Job(Route):
    """A serving pool of Main PC and Server 2 (Pool A) with PC 3 ready on standby, every PC of `figured` with a
    measured figure (all of them at first).  The link test, the planner and the steps are stand-ins that note each
    step in `order` and what "fastest_run" said then in `said`; the planner picks the main PC and the last PC of the
    row it is given, at cut 30, and estimates other rows as EST with `near` for the row of those PCs put in; a
    benchmark measures EXPECTED, with `prose` for the PCs that serve as its prose, and `start_prose` in step 1 (the
    layout the job starts from, slower than the rest unless a test says otherwise).  `cancel_at` cancels the job when
    that step is reached, `cancel_on` at that note.  A note in `hooks` runs its function first."""

    def setUp(self):
        super().setUp()
        self.p.live = {S2: {"ram_mib": 65536}, S3: {"ram_mib": 65536}}
        self.order, self.said, self.cancel_at, self.cancel_on, self.pick = [], [], None, None, {"ok": True}
        self.figured, self.near, self.prose, self.nows, self.start_prose = {HERE, S2, S3}, {}, {}, [], 40.0
        self.hooks = {}
        apply, measure = pool_apply.apply, pool_bench.measure
        for patch in (mock.patch.object(pool.Pool, "run_check", lambda p, g, wanted: self.mark(
                          "check", sorted(sorted(x) for x in wanted))),
                      mock.patch.object(pool.Pool, "what_if_rows", lambda p, *a, **kw: self.rows(*a, **kw)),
                      mock.patch.object(pool_apply, "apply", lambda p, name, *a, **kw: (
                          self.mark("apply", name), apply(p, name, *a, **kw))[1]),
                      mock.patch.object(pool_bench, "measure", lambda *a: (self.mark("measure"), self.measured(
                          measure(*a)))[1]),
                      mock.patch.object(pool.Pool, "figure_of", lambda p, pc, role, *a: (
                          {"role": role, "layers": 1}, {"sums": {}}, "") if pc in self.figured else
                          (None, None, "nothing measured"))):
            patch.__enter__()
            self.addCleanup(patch.__exit__, None, None, None)

    def mark(self, *what) -> None:
        """A step noted, and the job cancelled when it is in step `cancel_at` or at the note `cancel_on`."""
        for note, hook in self.hooks.items():
            if note == what:
                hook()
        self.order.append(what)
        self.said.append(pool_fastest.shown(self.p)["doing"])
        if self.p.fastest_state["step"] == self.cancel_at or what == self.cancel_on:
            pool_fastest.cancel(self.p)

    def rows(self, g, made, typed, layouts, off=None, now=None):
        self.mark("estimate", [x["pcs"] for x in layouts], [x["cuts"] for x in layouts], type(now))
        self.nows.append(now)
        pcs = layouts[0]["pcs"]
        if layouts[0]["cuts"] is not None:
            return 200, {"v": 1, "estimates": [{**EST, **self.near.get(tuple(x["pcs"]), {})} for x in layouts]}
        return 200, {"v": 1, "estimates": [{**EST, **self.pick, "layout": {"pcs": [pcs[0], pcs[-1]], "cuts": [30]}}]}

    def measured(self, part: dict) -> dict:
        prose = self.start_prose if self.p.fastest_state["step"] == 1 else \
            self.prose.get(tuple(self.p.gather()["serving"]["pcs"]), EXPECTED["prose_tok_s"])
        return {**part, "measured": {**part["measured"], "prose_tok_s": prose}}

    def fourth(self) -> None:
        """PC 4 approved and ready, with its facts and a link to every PC; the planner then picks it."""
        cluster = json.loads((self.tmp / "cluster.json").read_text())
        cluster["nodes"].append({**cluster["nodes"][1], "name": "PC 4", "fingerprint": S4 + "0" * 48,
                                 "agent": "https://pc4.example:7840", "host": "192.0.2.14"})
        (self.tmp / "cluster.json").write_text(json.dumps(cluster))
        self.trusted.add(S4 + "0" * 48)
        self.figured.add(S4)
        self.p.live[S4] = {"ram_mib": 65536}
        links = [{**self.links[0], "a": a, "b": b} for a, b in ((HERE, S4), (S2, S3), (S2, S4), (S3, S4))]
        (self.tmp / "check.json").write_text(json.dumps({"v": 1, "pcs": {**self.facts, S4: self.facts[S2]},
                                                         "links": self.links + links}))

    def ran(self, test=None) -> dict:
        """GET /pool's "fastest_run" once `test` holds for it (by default: the job ended and its thread let go of the
        pool, which comes a moment after "running" turns false)."""
        for _ in range(1000):
            got = self.call("/pool")[1]["fastest_run"]
            if (test or (lambda s: not s["running"] and self.p.fastest_run is None))(got):
                return got
            time.sleep(0.02)
        raise AssertionError(got)

    def found(self) -> dict:
        """The job started and run to its end: GET /pool's "fastest_run" then."""
        self.assertEqual(self.call("/pool/fastest", {}), (202, {"ok": True}))
        return self.ran()

    def applies(self) -> list[tuple[str, str]]:
        """Each start of the main engine as (its worker's address, its split)."""
        return [(pool.flags(c[2][0])["--remote-stage"], pool.flags(c[2][0])["--layer-split"]) for c in self.calls
                if c[1] == "restart"]

    def free(self) -> None:
        self.assertEqual((self.svc.applying, self.p.doing, self.p.fastest_run), (None, None, None))

    def next_start(self) -> dict:
        """GET /pool's "fastest_run" of a server started now on a copy of the pool's folder."""
        copy = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, copy, True)
        shutil.copytree(self.tmp, copy, dirs_exist_ok=True)
        run = copy / self.p.run_config.name
        cfg = json.loads(run.read_text())
        return pool.Pool(self.svc, copy / "cluster.json", None, cfg.get("pool_cuts"), cfg, cfg, run).fastest_state


class StepsTest(Job):
    """The six steps in order, and how the job ends."""

    def test_the_steps_in_order(self):
        """Step 6 has one other setup to try, Main PC and Server 2, measures it alike and keeps the pick."""
        bench = self.call("/pool")[1]["bench"]
        got = self.found()
        self.assertEqual(self.order, [("check", sorted(sorted(x) for x in ([S2, S3], [HERE, S2], [HERE, S3]))),
                                      ("measure",), ("estimate", [[HERE, S2, S3]], [None], int),
                                      ("estimate", [[HERE, S2]], [[30]], int), ("apply", "Fastest setup"),
                                      ("measure",), ("apply", "Setup 2 of 2"), ("measure",),
                                      ("apply", "Fastest setup")])
        self.assertEqual(self.nows[0], self.nows[1])
        self.assertEqual(got, {"running": False, "step": 6, "doing": None, "skipped": [],
                               "measuring": {"pc": None, "n": 0, "of": 0, "skipped": 2},
                               "trying": {"n": 2, "of": 2}, "result": "ok",
                               "line": "The fastest setup serves now. There was only one other setup to try.",
                               "setup": {"pcs": [HERE, S3], "cuts": [30]}, "measured": EXPECTED, "at": got["at"],
                               "seconds": None})
        self.assertEqual(self.applies(), [PICKED, BACK, PICKED])
        self.assertEqual([(r["pool"], r["layout"], r["result"]) for r in self.rows_saved()],
                         [("Pool A", {"pcs": [HERE, S2], "cuts": [30]}, "ok"), ("Fastest setup", got["setup"], "ok"),
                          ("Setup 2 of 2", {"pcs": [HERE, S2], "cuts": [30]}, "ok")])
        self.assertEqual((self.call("/pool")[1]["bench"], self.p.gather()["serving"]["pcs"]), (bench, [HERE, S3]))
        self.free()

    def rows_saved(self) -> list[dict]:
        return [json.loads(x) for x in (self.tmp / pool_bench.ROWS_FILE).read_text().splitlines()]

    def test_a_cancel_in_each_step_puts_the_old_layout_back(self):
        for step in range(1, 6):
            with self.subTest(step=step):
                self.setUp()
                self.cancel_at, self.figured = step, {HERE, S2}
                got = self.found()
                self.assertEqual((got["result"], got["step"], got["line"]),
                                 ("cancelled", step, f"Cancelled at step {step}. Pool A serves, as before."))
                self.assertEqual(self.applies(), [[], [HALF, BACK], [HALF, BACK], [HALF, PICKED, BACK],
                                                  [HALF, PICKED, BACK]][step - 1])
                self.assertEqual(self.p.gather()["serving"]["pcs"], [HERE, S2])
                self.free()
                self.doCleanups()

    def test_a_cancel_while_the_main_engine_loads_ends_the_load_at_once(self):
        """The fastest setup's main engine never says READY; a cancel half a second in ends that load, the old layout
        serves again and the job ends "cancelled", long before the load's own time runs out."""
        def hang():
            self.engine.hang = 1
            threading.Timer(0.5, pool_fastest.cancel, (self.p,)).start()
        self.hooks[("apply", "Fastest setup")] = hang
        with mock.patch.object(pool_apply, "MAIN_READY_S", 20.0):
            t0 = time.monotonic()
            got = self.found()
        self.assertLess(time.monotonic() - t0, 15)
        self.assertEqual((got["result"], got["line"]), ("cancelled", "Cancelled at step 4. Pool A serves, as before."))
        self.assertEqual((self.applies(), self.p.gather()["serving"]["pcs"]), ([PICKED, BACK], [HERE, S2]))
        self.free()

    def test_a_cancel_while_setup_2_loads_still_puts_the_old_layout_back(self):
        """Setup 2's load is cancelled, the fastest setup serves again, and the way back to Pool A is not cut by that
        same cancel."""
        def hang():
            self.engine.hang = 1
            threading.Timer(0.5, pool_fastest.cancel, (self.p,)).start()
        self.hooks[("apply", "Setup 2 of 2")] = hang
        with mock.patch.object(pool_apply, "MAIN_READY_S", 20.0):
            got = self.found()
        self.assertEqual((got["result"], got["line"]), ("cancelled", "Cancelled at step 6. Pool A serves, as before."))
        self.assertEqual((self.applies(), self.p.gather()["serving"]["pcs"]), ([PICKED, BACK, PICKED, BACK], [HERE, S2]))
        self.free()

    def test_a_failure_in_the_middle_puts_the_old_layout_back_and_names_the_step(self):
        def no_setup():
            self.pick = {"ok": False, "why": "needs test"}

        def no_worker():
            self.agents.say[("PC 3", "/start")] = {"ok": False, "error": "no model"}

        def broken():
            patch = mock.patch.object(pool_bench, "collected", side_effect=[None, None, None, RuntimeError()])
            patch.start()
            self.addCleanup(patch.stop)

        def gone():
            patch = mock.patch.object(pool.Pool, "read_pc", lambda p, pid, spec, g: p.live.__setitem__(pid, None))
            patch.start()
            self.addCleanup(patch.stop)

        rows = [
            (gone, 1, pool_fastest.FEW, []),
            (no_setup, 3, "No setup could be worked out: needs test.", []),
            (no_worker, 4, "Fastest setup could not start: PC 3's worker did not start.", [BACK]),
            (lambda: setattr(self.requests, "fail", {PER_BENCH + 3}), 5,
             "Request 3 of 12 failed: the server's log says why.", [PICKED, BACK]),
            (broken, 5, pool_fastest.BROKEN, [PICKED, BACK]),
        ]
        for change, step, why, applies in rows:
            with self.subTest(step=step, why=why):
                self.setUp()
                change()
                got = self.found()
                self.assertEqual((got["result"], got["step"], got["line"]),
                                 ("failed", step, f"Step {step} failed: {why} Pool A serves, as before."))
                self.assertEqual(self.applies(), applies)
                self.free()
                self.doCleanups()

    def test_a_failed_run_keeps_its_result_and_line_at_the_next_start(self):
        """Step 3 finds no setup: the next start shows that end, as GET /pool did before the stop."""
        self.pick = {"ok": False, "why": "needs test"}
        got = self.found()
        self.assertEqual({k: self.next_start()[k] for k in ("running", "result", "line", "at")},
                         {"running": False, "result": "failed", "line": got["line"], "at": got["at"]})

    def test_a_put_back_that_fails_says_so(self):
        real = pool_apply.checked_again
        self.requests.fail = {PER_BENCH + 3}
        with mock.patch.object(pool_apply, "checked_again", lambda p, plan: (pool_apply.HOOKS, None)
                               if plan["pool"]["name"] == "Pool A" else real(p, plan)):
            got = self.found()
        self.assertEqual((got["result"], got["line"]),
                         ("not restored", "Step 5 failed: Request 3 of 12 failed: the server's log says why. Pool A "
                                          f"could not be put back: {pool_apply.HOOKS} Fastest setup serves now."))
        self.assertEqual((self.applies(), self.p.gather()["serving"]["pcs"]), ([PICKED], [HERE, S3]))
        self.assertEqual(self.next_start()["line"], pool_fastest.CUT_OFF + pool_bench.CUT_FROM.format(
            pool="Pool A", pcs="Main PC, Server 2", cuts="30"))
        self.free()

    def test_a_server_stop_in_the_middle_is_said_at_the_next_start(self):
        seen = []
        self.hooks[("apply", "Setup 2 of 2")] = lambda: seen.append(self.next_start())
        got = self.found()
        line = pool_fastest.CUT_OFF + pool_bench.CUT_FROM.format(pool="Pool A", pcs="Main PC, Server 2", cuts="30")
        self.assertEqual((seen[0]["result"], seen[0]["line"], seen[0]["from"]),
                         ("cut off", line, {"pcs": [HERE, S2], "cuts": [30]}))
        self.assertEqual((got["result"], pool_fastest.RECORD in self.files(), self.next_start()),
                         ("ok", False, {**pool_fastest.NO_RUN, "result": "ok", "line": got["line"], "at": got["at"]}))

    def test_while_it_runs_everything_else_waits_then_a_cancel_by_the_route(self):
        self.requests.hang = {PER_BENCH + 2}
        self.assertEqual(self.call("/pool/fastest", {}), (202, {"ok": True}))
        got = self.ran(lambda s: s["doing"] == "Measuring it: request 2 of 12")
        self.assertEqual((got["running"], got["step"], got["skipped"], type(got["seconds"])), (True, 5, [], int))
        busy = (409, {"error": {"type": "fastest_running", "message": pool.FASTEST_RUNNING}})
        for path, body in (("/pool/fastest", {}), ("/pool/apply", {"name": "Pool B", "pcs": [HERE, S2], "cuts": [32]}),
                           ("/pool/bench", {}), ("/pool/check", {})):
            with self.subTest(path=path):
                self.assertEqual(self.call(path, body), busy)
        chat = self.call("/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(chat[1]["error"]["code"], "pool_benchmarking")
        self.assertEqual(self.call("/pool/fastest/cancel", {}), (200, {"ok": True}))
        got = self.ran()
        self.assertEqual((got["result"], got["line"]), ("cancelled", "Cancelled at step 5. Pool A serves, as before."))
        self.assertEqual(self.applies(), [PICKED, BACK])
        self.assertEqual(self.call("/pool/fastest/cancel", {}),
                         (409, {"error": {"type": "fastest_idle", "message": pool_fastest.IDLE}}))
        self.free()

    def test_the_same_inputs_ask_for_the_same_layouts(self):
        """The cluster file lists the PCs in another order the second time, and the page's last look missed PC 3.
        Neither PC has a figure, so each gets a run of its own first."""
        seen = []
        for flip in (False, True):
            self.doCleanups()
            self.setUp()
            self.figured = {HERE}
            if flip:
                cluster = json.loads((self.tmp / "cluster.json").read_text())
                cluster["nodes"].reverse()
                (self.tmp / "cluster.json").write_text(json.dumps(cluster))
                self.p.live[S3] = None
            got = self.found()
            seen.append(([x for x in self.order if x[0] in ("estimate", "apply")], got["setup"], self.applies()))
            self.doCleanups()
        self.assertEqual(seen[0], seen[1])
        self.assertEqual(seen[0][1], {"pcs": [HERE, S3], "cuts": [30]})


class EachTest(Job):
    """Step 2: a run of the main PC and each PC without a figure, in id order.  Step 6 has nothing to try."""

    def setUp(self):
        super().setUp()
        self.near = {(HERE, S2): {"ok": False, "why": "needs test"}}

    def test_only_the_pcs_without_a_figure_get_a_run_in_id_order(self):
        self.figured = {HERE}
        got = self.found()
        steps = [(x, said) for x, said in zip(self.order, self.said) if x[0] in ("apply", "measure")]
        self.assertEqual(steps, [(("measure",), pool_fastest.NOW),
                                 (("apply", "Main PC and Server 2"), "Measuring each PC: Server 2, PC 1 of 2"),
                                 (("measure",), "Measuring each PC: Server 2, PC 1 of 2"),
                                 (("apply", "Main PC and PC 3"), "Measuring each PC: PC 3, PC 2 of 2"),
                                 (("measure",), "Measuring each PC: PC 3, PC 2 of 2"),
                                 (("apply", "Fastest setup"), "Loading it"), (("measure",), "Measuring it")])
        self.assertEqual((got["result"], got["measuring"]), ("ok", {"pc": None, "n": 2, "of": 2, "skipped": 0}))
        self.assertEqual(self.applies(), [(BACK[0], "24"), HALF, PICKED])
        rows = [json.loads(x) for x in (self.tmp / pool_bench.ROWS_FILE).read_text().splitlines()]
        self.assertEqual([(r["pool"], r["layout"]) for r in rows],
                         [("Pool A", {"pcs": [HERE, S2], "cuts": [30]}),
                          ("Measuring each PC", {"pcs": [HERE, S2], "cuts": [24]}),
                          ("Measuring each PC", {"pcs": [HERE, S3], "cuts": [24]}),
                          ("Fastest setup", {"pcs": [HERE, S3], "cuts": [30]})])
        self.free()

    def test_a_pc_with_a_twins_figure_is_skipped(self):
        card = {"name": "NVIDIA GeForce RTX 3080", "vram_mib": 10240}
        for other, runs in ((card, []), ({**card, "name": "NVIDIA GeForce RTX 3070"}, ["Main PC and PC 3"])):
            with self.subTest(other=other["name"]):
                self.doCleanups()
                self.setUp()
                self.figured = {HERE, S2}
                self.agents.info = {"Server 2": {"gpus": [card]}, "PC 3": {"gpus": [other]}}
                got = self.found()
                self.assertEqual([x[1] for x in self.order if x[0] == "apply"], [*runs, "Fastest setup"])
                self.assertEqual(got["measuring"], {"pc": None, "n": len(runs), "of": len(runs),
                                                    "skipped": 2 - len(runs)})
                self.doCleanups()

    def test_a_pc_whose_ram_holds_no_layer_gets_no_run(self):
        self.figured = {HERE}
        self.p.facts = {**FACTS, "layer_arena_bytes": "2"}
        self.facts[S3] = {"info": {"ram_mib": 6144}}
        (self.tmp / "check.json").write_text(json.dumps({"v": 1, "pcs": self.facts, "links": self.links}))
        got = self.found()
        self.assertEqual([x[1] for x in self.order if x[0] == "apply"][:2], ["Main PC and Server 2", "Fastest setup"])
        self.assertEqual(got["measuring"], {"pc": None, "n": 1, "of": 1, "skipped": 1})

    def test_a_cancel_in_the_middle_puts_the_old_layout_back(self):
        self.figured, self.cancel_on = {HERE}, ("apply", "Main PC and PC 3")
        got = self.found()
        self.assertEqual((got["result"], got["step"], got["line"], got["measuring"]),
                         ("cancelled", 2, "Cancelled at step 2. Pool A serves, as before.",
                          {"pc": "PC 3", "n": 2, "of": 2, "skipped": 0}))
        self.assertEqual(self.applies(), [(BACK[0], "24"), HALF, BACK])
        self.assertEqual(self.p.gather()["serving"]["pcs"], [HERE, S2])
        self.free()

    def test_a_pc_whose_run_fails_is_left_out_and_the_job_goes_on(self):
        """PC 3's worker does not start in its run with the main PC: the old layout serves again, PC 3 is left out
        with "no_figure", and the job ends on a setup of the PCs that have a figure."""
        self.figured = {HERE, S2}
        self.agents.say[("PC 3", "/start")] = {"ok": False, "error": "no model"}
        with contextlib.redirect_stdout(io.StringIO()) as out:
            got = self.found()
        self.assertEqual((got["result"], got["setup"]), ("ok", {"pcs": [HERE, S2], "cuts": [30]}))
        self.assertIn(("estimate", [[HERE, S2]], [None], int), self.order)
        self.assertEqual(self.call("/pool")[1]["fastest"]["reasons"][S3], {"code": "no_figure", "figure": None,
                                                                         "pc": None})
        self.assertIn("PC 3 is left out, its run failed: Main PC and PC 3 could not start", out.getvalue())
        self.free()

    def test_a_pc_too_small_to_pair_with_the_main_pc_gets_no_run(self):
        """The main PC's room holds 45 layers and PC 3's RAM 2: a run of the two would give the main PC 46, so PC 3
        gets no run, is left out with "too_small" and its room, and the job ends on the two PCs with figures."""
        self.figured = {HERE, S2}
        self.p.facts = {**FACTS, "layer_arena_bytes": str(2**30)}
        self.p.live[HERE] = {"ram_mib": 55296}
        self.facts[S3] = {"info": {"ram_mib": 8192}}
        (self.tmp / "check.json").write_text(json.dumps({"v": 1, "pcs": self.facts, "links": self.links}))
        got = self.found()
        self.assertEqual((got["result"], got["setup"], got["measuring"]),
                         ("ok", {"pcs": [HERE, S2], "cuts": [30]}, {"pc": None, "n": 0, "of": 0, "skipped": 2}))
        self.assertEqual([x[1] for x in self.order if x[0] == "apply"], ["Fastest setup"])
        self.assertEqual(self.call("/pool")[1]["fastest"]["reasons"][S3], {"code": "too_small", "figure": 2,
                                                                         "pc": None})
        self.free()

    def test_the_pc_gets_what_its_ram_holds_but_at_most_half(self):
        g = self.p.gather()
        for arena, layers in (("1", 24), (str(2**31), 24), (str(2**32), 14), (str(2**36), 0), (None, 24)):
            with self.subTest(arena=arena):
                self.p.facts = {**FACTS, "layer_arena_bytes": arena} if arena else {}
                self.assertEqual(pool_fastest.given(self.p, g, S3, 48), layers)
        self.assertEqual(pool_fastest.given(self.p, g, S3, 47), 23)
        self.p.facts, self.p.live[HERE] = {**FACTS, "layer_arena_bytes": str(2**30)}, {"ram_mib": 32768}
        self.assertEqual((pool_fastest.main_room(self.p, g), pool_fastest.given(self.p, g, S3, 48)), (23, 25))
        self.assertTrue(pool_fastest.paired(self.p, g, S3, 48))


class NearTest(Job):
    """Step 6, the setup kept in fastest.json and its reasons."""

    def kept(self) -> dict | None:
        return self.call("/pool")[1]["fastest"]

    def test_the_list_of_setups_near_a_pick_is_the_same_in_any_order(self):
        pick = {"pcs": [HERE, S2, S3], "cuts": [20, 34]}
        want = [{"pcs": [HERE, S2], "cuts": [20]}, {"pcs": [HERE, S2, S4], "cuts": [20, 34]},
                {"pcs": [HERE, S2, "a1"], "cuts": [20, 34]}]
        for pcs in ([HERE, S2, S3, S4, "a1"], ["a1", S4, S3, S2, HERE], [S3, HERE, "a1", S2, S4]):
            with self.subTest(pcs=pcs):
                self.assertEqual(pool_fastest.nearest(pick, pcs), want)
        self.assertEqual(pool_fastest.nearest({"pcs": [HERE, S2], "cuts": [30]}, [S2, HERE]), [])

    def test_a_tie_or_a_result_within_2_percent_keeps_the_pick(self):
        for prose, best in (([66.0, 66.0, 66.0], 0), ([66.0, 67.3, 60.0], 0), ([66.0, 67.4, 80.0], 2),
                            ([66.0, 80.0, 80.0], 1), ([None, 50.0], 1), ([50.0, None], 0)):
            with self.subTest(prose=prose):
                self.assertEqual(pool_fastest.won([{"prose_tok_s": x} for x in prose]), best)
        self.fourth()
        self.prose = {(HERE, S2): 67.5}
        got = self.found()
        self.assertEqual((got["result"], got["setup"]), ("ok", {"pcs": [HERE, S4], "cuts": [30]}))
        self.assertEqual(self.applies(), [FOURTH, BACK, PICKED, FOURTH])
        self.assertEqual(self.kept()["reasons"][S2], {"code": "within_2pct", "figure": 67.5, "pc": None})

    def test_a_clearly_faster_setup_wins_and_serves_at_the_end(self):
        """The planner picks PC 4; Main PC and PC 3 is estimated faster than Main PC and Server 2, so it is tried
        first, and wins."""
        self.fourth()
        self.near = {(HERE, S3): {"prose_tok_s": [80.0, 80.0]}}
        self.prose = {(HERE, S3): 75.0, (HERE, S2): 60.0}
        got = self.found()
        self.assertEqual([said for x, said in zip(self.order, self.said) if x[0] == "measure"],
                         [pool_fastest.NOW, "Measuring it", "Trying the two nearest setups: setup 2 of 3",
                          "Trying the two nearest setups: setup 3 of 3"])
        self.assertEqual((got["result"], got["line"], got["setup"], got["measured"]["prose_tok_s"]),
                         ("ok", pool_fastest.DONE, {"pcs": [HERE, S3], "cuts": [30]}, 75.0))
        self.assertEqual(self.applies(), [FOURTH, PICKED, BACK, PICKED])
        self.assertEqual(self.p.gather()["serving"]["pcs"], [HERE, S3])
        kept = self.kept()
        self.assertEqual({k: v for k, v in kept.items() if k not in ("at", "measured")},
                         {"v": 1, "pcs": [HERE, S2, S3, S4], "search": "shortcut", "end": "new",
                          "before": {"pcs": [HERE, S2], "cuts": [30], "prose_tok_s": 40.0},
                          "setup": {"pcs": [HERE, S3], "cuts": [30], "path": "chain"},
                          "tried": [{"pcs": [HERE, S4], "cuts": [30], "prose_tok_s": 66.67},
                                    {"pcs": [HERE, S3], "cuts": [30], "prose_tok_s": 75.0},
                                    {"pcs": [HERE, S2], "cuts": [30], "prose_tok_s": 60.0}],
                          "reasons": {HERE: {"code": "head", "figure": 30, "pc": None},
                                      S2: {"code": "measured_slower", "figure": 60.0, "pc": None},
                                      S3: {"code": "won", "figure": 75.0, "pc": S4},
                                      S4: {"code": "measured_slower", "figure": 66.67, "pc": None}}})
        self.assertEqual(kept["measured"], {**EXPECTED, "prose_tok_s": 75.0})
        self.free()

    def test_the_layout_from_before_stays_unless_a_setup_is_more_than_2_percent_faster(self):
        rows = [(70.0, "Pool A is still the fastest: 70.0 tok/s against 66.7 for the best one tried.", "before_faster",
                 "measured_slower"),
                (66.0, "Pool A stays: the best one tried was not more than 2% faster (66.7 against 66.0 tok/s).",
                 "before_within_2pct", "within_2pct")]
        for start, line, end, code in rows:
            with self.subTest(end):
                self.setUp()
                self.start_prose = start
                got = self.found()
                self.assertEqual((got["result"], got["line"], got["setup"], got["measured"]["prose_tok_s"]),
                                 ("ok", line, {"pcs": [HERE, S2], "cuts": [30]}, start))
                self.assertEqual((self.applies(), self.p.gather()["serving"]["pcs"]), ([PICKED, BACK], [HERE, S2]))
                kept = self.kept()
                self.assertEqual((kept["end"], kept["setup"], kept["measured"]["prose_tok_s"], kept["before"]),
                                 (end, {"pcs": [HERE, S2], "cuts": [30], "path": "chain"}, start,
                                  {"pcs": [HERE, S2], "cuts": [30], "prose_tok_s": start}))
                self.assertEqual(kept["reasons"], {HERE: {"code": "head", "figure": 30, "pc": None},
                                                   S2: {"code": "before", "figure": start, "pc": None},
                                                   S3: {"code": code, "figure": 66.67, "pc": None}})
                self.free()
                self.doCleanups()

    def test_with_two_pcs_there_is_nothing_more_to_try(self):
        self.agents.say[("PC 3", "/info")] = {"ok": False, "error": "timed out"}
        got = self.found()
        self.assertEqual((got["result"], got["line"], got["trying"]),
                         ("ok", "The fastest setup serves now. There was no other setup to try.", None))
        self.assertEqual([x for x in self.order if x[0] == "estimate"], [("estimate", [[HERE, S2]], [None], int)])
        self.assertEqual(self.applies(), [])
        self.assertEqual((self.kept()["search"], self.kept()["reasons"]),
                         ("every", {HERE: {"code": "head", "figure": 30, "pc": None},
                                    S2: {"code": "picked", "figure": 66.67, "pc": None},
                                    S3: {"code": "not_answering", "figure": None, "pc": None}}))

    def test_a_pc_that_holds_no_model_is_measured_too(self):
        """PC 3's cluster entry names no model and its drive holds none: it is measured in step 2 as any PC, its apply
        copying it the layers first, which the line under the stepper says."""
        cluster = json.loads((self.tmp / "cluster.json").read_text())
        del cluster["nodes"][1]["model"]
        (self.tmp / "cluster.json").write_text(json.dumps(cluster))
        self.figured, self.lacking, words = {HERE, S2}, ["models/x/m.gguf" + stage_ship.LACKS], []

        def send(job, stop_when):
            stop_when(1)
            words.append(pool_fastest.shown(self.p)["doing"])
            self.lacking = []

        with mock.patch.object(stage_ship, "wanted", return_value=[]), \
                mock.patch.object(stage_ship, "to_send", side_effect=lambda ask, items: [
                    types.SimpleNamespace(nbytes=10)] if self.lacking else []), \
                mock.patch.object(pool_copy, "send", side_effect=send):
            got = self.found()
        self.assertEqual((got["result"], got["measuring"]), ("ok", {"pc": None, "n": 1, "of": 1, "skipped": 1}))
        self.assertIn(("apply", "Main PC and PC 3"), self.order)
        self.assertEqual(words, ["Measuring each PC: copying layers 24 to 47 to PC 3"])

    def test_a_pc_out_of_use_is_left_out(self):
        """The owner took PC 3 out of use: it gets no test, no run and no reason, as if it were not in the pool."""
        cluster = json.loads((self.tmp / "cluster.json").read_text())
        cluster["nodes"][1]["off"] = True
        (self.tmp / "cluster.json").write_text(json.dumps(cluster))
        self.figured = {HERE}
        got = self.found()
        self.assertEqual((got["result"], got["line"]),
                         ("ok", "The fastest setup serves now. There was no other setup to try."))
        self.assertNotIn(("apply", "Main PC and PC 3"), self.order)
        self.assertNotIn(S3, self.kept()["reasons"])
        self.assertEqual(self.kept()["pcs"], [HERE, S2])

    def test_a_cancel_while_the_winner_loads_puts_the_old_layout_back(self):
        self.fourth()
        self.near, self.prose = {(HERE, S3): {"prose_tok_s": [80.0, 80.0]}}, {(HERE, S3): 75.0, (HERE, S2): 60.0}
        self.hooks[("apply", "Fastest setup")] = lambda: self.p.fastest_state["step"] == 6 and pool_fastest.cancel(
            self.p)
        got = self.found()
        self.assertEqual((got["result"], got["step"], got["line"]),
                         ("cancelled", 6, "Cancelled at step 6. Pool A serves, as before."))
        self.assertEqual((self.applies(), self.kept()), ([FOURTH, PICKED, BACK, PICKED, BACK], None))
        self.free()

    def test_a_cancel_in_step_6_puts_the_old_layout_back(self):
        self.fourth()
        self.cancel_on = ("apply", "Setup 3 of 3")
        got = self.found()
        self.assertEqual((got["result"], got["step"], got["line"]),
                         ("cancelled", 6, "Cancelled at step 6. Pool A serves, as before."))
        self.assertEqual(self.applies(), [FOURTH, BACK, PICKED, BACK])
        self.assertEqual((self.p.gather()["serving"]["pcs"], self.kept()), ([HERE, S2], None))
        self.free()

    def test_the_file_round_trips_and_a_wrong_shape_reads_as_none(self):
        self.assertIsNone(self.kept())
        self.found()
        path, kept = self.tmp / pool_fastest.FILE, self.kept()
        self.assertEqual((kept, json.loads(path.read_text())["setup"]), (pool_fastest.saved(self.p), kept["setup"]))
        for bad in ("{", "[]", json.dumps({**kept, "v": 2}), json.dumps({**kept, "pcs": [HERE, 3]}),
                    json.dumps({**kept, "setup": {**kept["setup"], "cuts": []}}),
                    json.dumps({**kept, "setup": {**kept["setup"], "cuts": ["30"]}}),
                    json.dumps({k: v for k, v in kept.items() if k != "reasons"}), json.dumps({**kept, "at": "now"})):
            with self.subTest(bad=bad[:40]):
                path.write_text(bad)
                status, body = self.call("/pool")
                self.assertEqual((status, body["fastest"]), (200, None))

    def test_a_result_that_cannot_be_written_leaves_no_older_one(self):
        self.found()
        real = pool_check.write_results
        with mock.patch.object(pool_check, "write_results", lambda path, data: (_ for _ in ()).throw(OSError(
                "disk full")) if Path(path).name == pool_fastest.FILE else real(path, data)):
            got = self.found()
        self.assertEqual((got["result"], self.kept()), ("ok", None))

    def test_an_older_result_that_is_being_read_is_removed_too(self):
        """Windows refuses the removal while GET /pool reads the file; the next try removes it."""
        path, real, refused = self.tmp / pool_fastest.FILE, Path.unlink, [PermissionError()]
        path.write_text("{}")

        def unlink(p, *a, **kw):
            if p == path and refused:
                raise refused.pop()
            real(p, *a, **kw)
        with mock.patch.object(pool_check, "write_results", side_effect=OSError("disk full")), \
                mock.patch.object(Path, "unlink", unlink), contextlib.redirect_stdout(io.StringIO()):
            pool_fastest.keep(self.p, {})
        self.assertEqual((refused, path.exists()), ([], False))

    @unittest.skipUnless(os.name == "nt", "only Windows refuses a read while the file is replaced")
    def test_get_pool_answers_while_the_cluster_file_is_replaced(self):
        """The first read of the cluster file is refused, as when set_cards replaces it. GET /pool still answers."""
        real, refused = Path.read_text, [PermissionError(13, "Access is denied")]

        def read_text(p, *a, **kw):
            if p == self.p.file and refused:
                raise refused.pop()
            return real(p, *a, **kw)
        with mock.patch.object(Path, "read_text", read_text):
            status, body = self.call("/pool")
        self.assertEqual((refused, status, "fastest_run" in body), ([], 200, True))

    def test_the_kept_setup_can_be_saved_and_applied_again_by_the_routes_that_exist(self):
        self.found()
        self.assertEqual(pool_apply.apply(self.p, "Pool A", [HERE, S2], [30]), ("applied", "Pool A serves now."))
        setup = self.kept()["setup"]
        self.assertEqual(self.call("/pool/layout", {"v": 1, "pools": [{"name": "Pool A", "model": "m", **setup}],
                                                    "standby": [S2]}), (200, {"ok": True}))
        self.assertEqual(self.call("/pool/apply", {"name": "Pool A", "pcs": setup["pcs"], "cuts": setup["cuts"]}),
                         (202, {"ok": True}))
        for _ in range(1000):
            if not self.call("/pool")[1]["apply"]["running"]:
                break
            time.sleep(0.02)
        self.assertEqual(self.p.gather()["serving"]["pcs"], setup["pcs"])

    def test_the_reasons_for_a_small_pool(self):
        """Main PC, A to D and F, G ready, E not answering.  The pick is Main PC, A, B; Main PC, A, C was measured
        1% faster, D's setup estimated slower, F's does not fit and G's has no estimate."""
        speeds = {frozenset(x): v for x, v in (((HERE, "a"), 940.0), ((HERE, "b"), 500.0), ((HERE, "c"), None),
                                               (("a", "b"), 300.0), (("a", "c"), 900.0))}
        found = {"pick": {"pcs": [HERE, "a", "b"], "cuts": [20, 35]}, "choice": [HERE, *"abcdefg"],
                 "ready": [HERE, *"abcdfg"], "speeds": speeds, "rooms": {"f": 0},
                 "rows": {"c": EST, "d": {**EST, "prose_tok_s": [45.0, 50.0]},
                          "f": {**EST, "ok": False, "why": "f's RAM cannot hold its layers"},
                          "g": {**EST, "ok": False, "why": "needs test"}}}
        setups = [{"pcs": [HERE, "a", "b"], "cuts": [20, 35], "prose_tok_s": 50.0},
                  {"pcs": [HERE, "a", "c"], "cuts": [20, 35], "prose_tok_s": 50.5}]

        def why(code, figure=None, pc=None):
            return {"code": code, "figure": figure, "pc": pc}

        self.assertEqual(pool_fastest.reasons(found, setups, 0),
                         {HERE: why("head", 20), "a": why("fastest_link", 940.0), "b": why("picked", 50.0),
                          "c": why("within_2pct", 50.5), "d": why("estimated_slower", 45.0), "e": why("not_answering"),
                          "f": why("does_not_fit", 0), "g": why("no_figure")})
        setups[1]["prose_tok_s"] = 60.0
        self.assertEqual({k: v for k, v in pool_fastest.reasons(found, setups, 1).items() if k in "abc"},
                         {"a": why("fastest_link", 940.0), "b": why("measured_slower", 50.0),
                          "c": why("won", 60.0, "b")})


class CardsTest(Job):
    """Step 6 also tries each PC of the pick that may use two cards with its cards flipped.  The main PC is an RTX 3070
    as card 0 and an RTX 3080 as card 1, its run config naming card 1 and parking no conversations."""

    RTX_3070 = {"name": "RTX 3070", "vram_mib": 8192, "sms": 46, "max_clock_mhz": 2100, "cuda": 1}
    RTX_3080 = {"name": "RTX 3080", "vram_mib": 10240, "sms": 68, "max_clock_mhz": 2100, "cuda": 0}

    def setUp(self):
        super().setUp()
        self.cards, self.gain, self.on_both = [self.RTX_3070, self.RTX_3080], 1.11, None
        self.p.live[HERE] = {"ram_mib": 65536, "gpus": self.cards}
        args = pool_apply.without(self.engine.spawn[1], ("--conversation-cache-mib",))
        self.engine.spawn = (self.engine.spawn[0], args, *self.engine.spawn[2:])
        self.p.written = self.p.config = {**self.p.written, "gpu": [1], "args": args}
        self.p.run_config.write_text(json.dumps(self.p.written, indent=1))
        patch = mock.patch.object(pool_fastest.stage_node, "gpu_info", side_effect=lambda: self.cards)
        patch.start()
        self.addCleanup(patch.stop)

    def measured(self, part: dict) -> dict:
        """The main PC on both cards measures `gain` times its RTX 3080 alone on answers; `on_both` runs then."""
        both = len(self.p.gather()["runs"][HERE][0]) > 1
        if both and self.on_both:
            self.on_both()
        prose = self.start_prose if self.p.fastest_state["step"] == 1 else 74.1 * (self.gain if both else 1.0)
        return {**part, "measured": {**part["measured"], "prose_tok_s": round(prose, 2)}}

    def main(self) -> tuple:
        """The main PC's run config "gpu", --layer-split and --split-device, and its engine's CUDA_VISIBLE_DEVICES."""
        written = json.loads(self.p.run_config.read_text())
        flags = pool.flags(written["args"])
        return (written.get("gpu"), flags["--layer-split"], flags["--split-device"],
                self.engine.spawn[4].get("CUDA_VISIBLE_DEVICES"))

    def test_the_main_pcs_second_card_is_tried_and_kept_when_faster(self):
        """The pick runs the main PC on its RTX 3080; the setup with both its cards is 11% faster, so it serves at the
        end, its cards written as the test's, the reasons (prose and prompt figures) and the benchmark row naming
        them."""
        got = self.found()
        both = {"pcs": [HERE, S3], "cuts": [30], "cards": {HERE: [0, 1]}}
        self.assertEqual((got["result"], got["setup"]), ("ok", both))
        main = json.loads((self.tmp / "cluster.json").read_text())["main"]
        self.assertEqual(main, {"cards": [0, 1], "cards_by": "fastest"})
        reason = pool_fastest.saved(self.p)["reasons"][HERE]["cards"]
        self.assertEqual(reason, {"tried": [[1], [0, 1]], "prose": [74.1, 82.25], "kept": [0, 1],
                                  **{k: [EXPECTED[k]] * 2 for k in pool_fastest.PROMPT_FIGURES}})
        self.assertEqual([r["cards"][HERE] for r in StepsTest.rows_saved(self)][-1], [0, 1])
        self.assertEqual(self.main(), ([0, 1], "12,30", "1", "0,1"))

    def test_a_pending_default_is_the_main_pcs_card_trial(self):
        """The main PC runs its RTX 3080 and its default, both cards, is not applied yet: the pick runs on the RTX 3080
        and both cards are its trial.  Both winning, they serve and are written as the test's; the layout from before
        winning, the main PC ends on the RTX 3080 it ran before and nothing is written, the default still pending."""
        for start, ends, block in ((40.0, [0, 1], {"cards": [0, 1], "cards_by": "fastest"}), (90.0, [1], None)):
            with self.subTest(start=start):
                self.setUp()
                self.start_prose = start
                self.p.written = self.p.config = {k: v for k, v in self.p.written.items() if k != "gpu"}
                self.p.run_config.write_text(json.dumps(self.p.written, indent=1))
                got = self.found()
                self.assertEqual(got["result"], "ok")
                self.assertEqual(pool_fastest.saved(self.p)["reasons"][HERE]["cards"]["tried"], [[1], [0, 1]])
                self.assertEqual((self.main()[3], json.loads((self.tmp / "cluster.json").read_text()).get("main")),
                                 (",".join(map(str, ends)), block))
                self.doCleanups()

    def test_a_cancel_puts_a_pending_default_back_on_the_card_that_ran(self):
        """The main PC's default is not applied yet and the job is cancelled while the pick is measured: the layout
        from before comes back with the main PC on the RTX 3080 it ran, not on its default."""
        self.p.written = self.p.config = {k: v for k, v in self.p.written.items() if k != "gpu"}
        self.p.run_config.write_text(json.dumps(self.p.written, indent=1))
        self.cancel_at = 5
        got = self.found()
        self.assertEqual((got["result"], self.main()[3]), ("cancelled", "1"))

    def test_a_main_that_names_no_card_is_recorded_on_the_card_it_runs(self):
        """A run config that names no card: the record of the layout from before names the card the main PC runs
        (CUDA 0's, the RTX 3080), not nothing."""
        self.p.written = self.p.config = {k: v for k, v in self.p.written.items() if k != "gpu"}
        self.p.run_config.write_text(json.dumps(self.p.written, indent=1))
        seen = []
        self.hooks[("measure",)] = lambda: seen.append(json.loads((self.tmp / pool_fastest.RECORD).read_text()))
        self.found()
        self.assertEqual(seen[0]["from"]["cards"][HERE], [1])

    def test_a_main_that_parks_conversations_is_not_tried_on_two_cards(self):
        """Parking is off on two cards: the main PC is not tried on them, and the reason says why."""
        args = [*self.engine.spawn[1], "--conversation-cache-mib", "2048"]
        self.engine.spawn = (self.engine.spawn[0], args, *self.engine.spawn[2:])
        self.found()
        what = "parking (--conversation-cache-mib)"
        self.assertEqual(pool_fastest.saved(self.p)["reasons"][HERE]["cards"],
                         {"code": "main_keeps", "skipped": pool_apply.MAIN_KEEPS.format(pc="Main PC", what=what)})

    def test_a_card_trial_that_loses_puts_the_old_cards_back(self):
        """The setup with both cards is slower, and so is everything against the layout from before: that layout comes
        back on the RTX 3080 alone, its run config and engine as before the test, and no pick is written."""
        self.gain, self.start_prose = 0.9, 90.0
        before = self.main()
        got = self.found()
        self.assertEqual((got["result"], self.main()), ("ok", (*before[:3], "1")))
        self.assertNotIn("main", json.loads((self.tmp / "cluster.json").read_text()))
        self.assertEqual(pool_fastest.saved(self.p)["reasons"][HERE]["cards"]["kept"], [1])
        self.assertEqual(got["line"], "Pool A is still the fastest: 90.0 tok/s against 74.1 for the best one tried.")

    def test_the_end_line_counts_a_card_trial_as_a_setup(self):
        """With two ready PCs the main PC's card trial is the only other setup.  Kept, the line says what changed with
        both prose figures; beaten by the pick, it is the one other setup; refused by Apply, the line says why."""
        split = stage_tune.main_split

        def refused(block, base, cut):
            if len((block or {}).get("cards") or []) > 1:
                raise SystemExit("stage_tune: the main PC: cannot cut")
            return split(block, base, cut)
        rows = [(1.11, None,
                 "The fastest setup serves now, with Main PC on two graphics cards: 82.2 against 40.0 tok/s before."),
                (0.9, None, "The fastest setup serves now. There was only one other setup to try."),
                (1.11, refused, "The fastest setup serves now. No other setup could be tried. " + pool_apply.NOT_MADE)]
        for gain, side, line in rows:
            with self.subTest(line):
                self.setUp()
                self.gain = gain
                self.agents.say[("PC 3", "/info")] = {"ok": False, "error": "timed out"}
                with mock.patch.object(stage_tune, "main_split", side_effect=side or split):
                    got = self.found()
                self.assertEqual((got["result"], got["line"]), ("ok", line))
                self.doCleanups()

    def test_the_end_line_of_a_card_trial_that_could_not_run_or_ran_on_one_card(self):
        """A PC several() kept out beforehand leaves today's line; a trial Apply refused as not NVIDIA says so without
        the advice; a winner on one card says so."""
        skip = {S2: {"code": "agent_cards", "line": pool_apply.AGENT_CARDS.format(pc="Server 2")}}
        found = {"names": {HERE: "Main PC"}, "refused": {}, "skipped": skip}
        pick = {"pcs": [HERE, S2], "cuts": [30], "prose_tok_s": 50.0}
        self.assertEqual(pool_fastest.done(found, [pick], 0, "50.0", "40.0"),
                         "The fastest setup serves now. There was no other setup to try.")
        found["refused"] = {S2: pool_apply.NOT_NVIDIA.format(pc="Server 2")}
        self.assertEqual(pool_fastest.done(found, [pick], 0, "50.0", "40.0"), "The fastest setup serves now. No other "
                         "setup could be tried. Server 2's graphics cards cannot share its layers.")
        one = {**pick, "cards": {HERE: [1]}, "prose_tok_s": 60.0}
        self.assertEqual(pool_fastest.done(found, [pick, one], 1, "60.0", "40.0"), "The fastest setup serves now, "
                         "with Main PC on one graphics card: 60.0 against 40.0 tok/s before.")

    def test_a_cancel_or_a_server_stop_during_a_card_trial(self):
        """Cancelled while both cards are measured, the layout from before comes back on its card.  A server started
        on the files of that moment says the run was cut off and writes the RTX 3080 as the main PC's pick, so the
        layout it offers runs the main PC on that card alone again (main_split: "gpu" [1], no cut between cards)."""
        before, seen = self.main(), []

        def stopped():
            copy = Path(tempfile.mkdtemp())
            self.addCleanup(shutil.rmtree, copy, True)
            shutil.copytree(self.tmp, copy, dirs_exist_ok=True)
            seen.append(copy)
            pool_fastest.cancel(self.p)
        self.on_both = stopped
        got = self.found()
        self.assertEqual((got["result"], self.main()), ("cancelled", (*before[:3], "1")))
        copy = seen[0]
        cfg = json.loads((copy / self.p.run_config.name).read_text())
        q = pool.Pool(self.svc, copy / "cluster.json", self.p.facts, cfg.get("pool_cuts"), cfg, cfg,
                      copy / self.p.run_config.name)
        self.assertEqual((q.fastest_state["result"], q.fastest_state["from"]),
                         ("cut off", {"pcs": [HERE, S2], "cuts": [30]}))
        self.assertTrue(q.fastest_state["line"].endswith(pool_fastest.CARDS_BACK.format(pool="Pool A")),
                        q.fastest_state["line"])
        self.assertEqual(json.loads((copy / "cluster.json").read_text())["main"],
                         {"cards": [1], "cards_by": "fastest"})
        block = json.loads((copy / "cluster.json").read_text())["main"]
        self.assertEqual(stage_tune.main_split(block, cfg, 30), {"cuts": [], "cards": [1]})

    def test_a_cut_off_test_writes_no_pick_for_a_main_whose_run_config_names_no_card(self):
        """The record of a cut-off test names the card the main PC ran before it; a run config that names no card runs
        that card still, so no pick is written and the line does not ask to put cards back."""
        self.p.written = self.p.config = {k: v for k, v in self.p.written.items() if k != "gpu"}
        record = {"name": "Pool A", "pcs": [HERE, S3], "cuts": [30], "cards": {HERE: [1]}}
        (self.tmp / pool_fastest.RECORD).write_text(json.dumps({"v": 1, "from": record, "at": 1}))
        got = pool_fastest.cut_off(self.p)
        self.assertEqual(got["result"], "cut off")
        self.assertNotIn(pool_fastest.CARDS_BACK.format(pool="Pool A"), got["line"])
        self.assertNotIn("main", json.loads((self.tmp / "cluster.json").read_text()))

    def test_a_way_back_that_fails_after_a_card_trial_says_what_to_do(self):
        """Cancelled during the trial on both cards, and the main engine does not start on the way back: the end is
        "not restored", the RTX 3080 is written as the main PC's pick, and the line says to apply the layout from
        before."""
        def stopped():
            self.engine.fail = 1
            pool_fastest.cancel(self.p)
        self.on_both = stopped
        got = self.found()
        self.assertEqual(got["result"], "not restored")
        self.assertTrue(got["line"].endswith(pool_fastest.CARDS_BACK.format(pool="Pool A")), got["line"])
        self.assertEqual(json.loads((self.tmp / "cluster.json").read_text())["main"],
                         {"cards": [1], "cards_by": "fastest"})

    def test_a_card_trial_that_apply_refuses_is_skipped(self):
        """Apply cannot make the run config of the trial on both cards: the trial is skipped, the test goes on and ends
        on the pick, the reason naming the refusal."""
        split = stage_tune.main_split

        def refused(block, base, cut):
            if len((block or {}).get("cards") or []) > 1:
                raise SystemExit("stage_tune: the main PC: cannot cut")
            return split(block, base, cut)
        with mock.patch.object(stage_tune, "main_split", side_effect=refused):
            got = self.found()
        self.assertEqual(got["result"], "ok")
        reason = pool_fastest.saved(self.p)["reasons"][HERE]["cards"]
        self.assertEqual(reason, {"tried": [[1], [0, 1]], "code": "apply_refused", "refused": pool_apply.NOT_MADE})

    def test_who_may_be_tried_on_other_cards(self):
        """An owner's pick is never tried otherwise, nor the main PC alone; a member is tried only when its agent takes
        "split", it is last and the main keeps no conversation checkpoints, else the reason says why; cards that are
        not NVIDIA are never tried."""
        g = self.p.gather()
        pick = {"pcs": [HERE, S2], "cuts": [30]}
        self.assertEqual(pool_fastest.flips(self.p, g, pick), ([{**pick, "cards": {HERE: [1]}}], {HERE: [0, 1]}, {}))
        self.assertEqual(pool_fastest.flips(self.p, g, pick, {HERE: [1]}),
                         ([{**pick, "cards": {HERE: [0, 1]}}], {HERE: [1]}, {}))
        self.assertEqual(pool_fastest.flips(self.p, g, {"pcs": [HERE], "cuts": []}), ([], {}, {}))
        owner = {**g, "main": {**g["main"], "cards": [1], "cards_by": "owner"}}
        self.assertEqual(pool_fastest.flips(self.p, owner, pick), ([], {}, {}))
        handed = {**g, "main": {**g["main"], "cards": [1], "cards_by": "fastest"}}
        self.assertEqual(pool_fastest.flips(self.p, handed, pick)[0], [{**pick, "cards": {HERE: [0, 1]}}])
        self.p.live[S2] = {"ram_mib": 65536, "gpus": self.cards, "start_split": True}
        self.assertEqual(pool_fastest.flips(self.p, owner, pick)[0], [{**pick, "cards": {S2: [0, 1]}}])
        self.assertEqual(pool_fastest.flips(self.p, owner, {"pcs": [HERE, S2, S3], "cuts": [20, 34]})[2],
                         {S2: {"code": "relay_cards", "line": pool_apply.RELAY_CARDS.format(pc="Server 2")}})
        exe, args, *rest = self.engine.spawn
        self.engine.spawn = (exe, [*args, "--prompt-cache", "3"], *rest)
        self.assertEqual(pool_fastest.flips(self.p, owner, pick)[0::2],
                         ([], {S2: {"code": "checkpoint_cards",
                                    "line": pool_apply.CHECKPOINT_CARDS.format(pc="Server 2")}}))
        self.assertEqual(len(pool_fastest.flips(self.p, g, pick)[0]), 1)
        self.p.live[HERE]["gpus"] = [{k: v for k, v in c.items() if k != "sms"} for c in self.cards]
        self.assertEqual(pool_fastest.flips(self.p, g, pick)[0], [])


class RefusalTest(Job):
    """A start that is refused starts nothing and writes nothing."""

    def test_every_refusal(self):
        def held(lock):
            lock.acquire()
            self.addCleanup(lock.release)

        def alone():
            self.cfg["pool_members"] = []
            self.p.config = self.cfg

        def refused(kind, line):
            return 409, {"error": {"type": kind, "message": line}}

        def unwritable():
            patch = mock.patch.object(pool_check, "write_results", side_effect=OSError("read-only"))
            patch.start()
            self.addCleanup(patch.stop)

        busy = [({}, refused(*pool.BUSY[what]), lambda what=what: setattr(self.p, "doing", {"what": what}))
                for what in ("check", "apply", "members", "bench", "compare", "fastest")]
        rows = busy + [
            ([], (400, {"error": {"message": pool_fastest.BAD_FASTEST}}), None),
            ({}, refused("fastest_refused", pool_fastest.FEW), lambda: setattr(self.p, "live", {S2: None})),
            ({}, refused("fastest_refused", pool_fastest.FEW), lambda: (alone(), setattr(self.p, "live", {S2: None}))),
            ({}, refused("settings_saving", pool_apply.SAVING), lambda: held(self.svc.config_lock)),
            ({}, refused("request_running", pool.SERVING), lambda: self.svc.status.__setitem__("busy", True)),
            ({}, refused("bench_refused", pool_bench.NOT_LOADED), lambda: setattr(self.engine, "up", False)),
            ({}, refused("apply_refused", f"Pool A: {pool_apply.HOOKS}"),
             lambda: setattr(self.svc, "before_load", "x")),
            ({}, (500, {"error": {"message": pool_fastest.NOT_RECORDED}}), unwritable),
            ({}, refused("apply_refused", "PC 3 is downloading a model: try again when it ends."),
             lambda: self.agents.say.__setitem__(("PC 3", "/fetch"), {"ok": True, "fetch": {"state": "running"}})),
        ]
        self.svc.pool = None
        self.assertEqual(self.call("/pool/fastest", {}), (404, {"error": {"message": "no pool data"}}))
        for body, answer, change in rows:
            with self.subTest(answer=answer):
                self.setUp()
                if change:
                    change()
                doing, before = self.p.doing, self.files()
                self.assertEqual(pool_fastest.start(self.p, body), answer)
                self.assertEqual((self.order, self.requests.asked, self.files(), self.svc.applying, self.p.doing,
                                  self.p.fastest_state), ([], [], before, None, doing, pool_fastest.NO_RUN))
                self.assertEqual([c for c in self.calls if c[1] not in ("/info", "/ranges", "/fetch")], [])
                self.doCleanups()


class AloneTest(Job, First):
    """The job started while Main PC serves alone, on First's run config and engine with --prefill auto (as setup
    writes it), Server 2 and PC 3 ready and running no worker."""

    S2W, PC3 = "192.0.2.12:7841", "192.0.2.13:7841"

    def setUp(self):
        super().setUp()
        self.auto = [("auto" if x == "2944" else x) for x in ALONE]
        self.engine.spawn = ("strata", self.auto + ["--draft-costs", "1"], str(self.tmp), None, {}, False, None)
        self.started_on({**self.one, "args": self.auto}, None)
        self.p.live = {S2: {"ram_mib": 65536}, S3: {"ram_mib": 65536}}
        self.agents.ports["Server 2"] = {}
        self.before, self.reading = self.files(), []
        patch = mock.patch.object(stage_tune, "pool_facts", side_effect=lambda cfg: (
            self.calls.append((MAIN, "probe", (self.engine.up, cfg["args"]))),
            self.reading.append((pool_fastest.shown(self.p)["doing"], self.svc.applying)), self.read)[2])
        patch.start()
        self.addCleanup(patch.stop)

    def alone_now(self, facts: bool = True) -> None:
        """Main PC serves alone on its engine and run config from before (with the model's facts, when the job read
        them), no worker runs, no nodes.json or apply.json is left and the pool is free."""
        run, files = json.loads(self.run.read_text()), self.files()
        self.assertEqual({k: v for k, v in run.items() if k not in pool_apply.FACT_KEYS},
                         json.loads(self.before["strata-m.json"]))
        self.assertEqual((run.get("pool_facts"), "nodes.json" in files, "apply.json" in files),
                         (FACTS if facts else None, False, False))
        self.assertEqual((self.engine.spawn[1], self.engine.up), (self.auto + ["--draft-costs", "1"], True))
        self.assertEqual((self.agents.ports, self.p.gather()["serving"]["pcs"]), ({"Server 2": {}, "PC 3": {}}, [HERE]))
        self.free()

    def stop_now(self) -> tuple[dict, str | None]:
        """A server stop now: the run config, nodes.json and apply.json of a copy of the folder once the next start
        cleared it up (pool.cut_off), and the line that start gives."""
        copy = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, copy, True)
        shutil.copytree(self.tmp, copy, dirs_exist_ok=True)
        line = pool.cut_off(copy / "strata-m.json", copy / "cluster.json")
        return {f.name: json.loads(f.read_text()) for f in copy.iterdir()
                if f.name in ("strata-m.json", "nodes.json", "apply.json")}, line

    def test_the_six_steps_from_one_pc_end_on_the_winner(self):
        """Step 2 first gives the pool its first layout, reading the model's facts, then runs each PC; every apply gets
        the prompt chunk of 2048 that --prefill auto becomes."""
        self.figured = {HERE}
        with contextlib.redirect_stdout(io.StringIO()) as out:
            got = self.found()
        self.assertIn("chunks of 2048 tokens: to use another size, set --prefill to a number in Settings",
                      out.getvalue())
        self.assertEqual([x[1] for x in self.order if x[0] == "apply"],
                         ["Main PC and Server 2", "Main PC and Server 2", "Main PC and PC 3", "Fastest setup",
                          "Setup 2 of 2", "Fastest setup"])
        moved = [("unload", MAIN), ("/stop", "PC 3"), ("/start", "PC 3"), ("restart", self.PC3), ("unload", MAIN),
                 ("/stop", "PC 3"), ("/start", "Server 2"), ("restart", self.S2W), ("unload", MAIN),
                 ("/stop", "Server 2"), ("/start", "PC 3"), ("restart", self.PC3)]
        self.assertEqual(self.done(), [("unload", MAIN), ("probe", False), ("restart", None), ("unload", MAIN),
                                       ("/start", "Server 2"), ("restart", self.S2W), ("unload", MAIN),
                                       ("/stop", "Server 2"), ("/start", "PC 3"), ("restart", self.PC3), *moved])
        self.assertEqual(self.reading, [("Measuring each PC: reading the model's facts", pool.BENCH_WORDS)])
        self.assertEqual((got["result"], got["line"], got["setup"]),
                         ("ok", "The fastest setup serves now. There was only one other setup to try.",
                          {"pcs": [HERE, S3], "cuts": [30]}))
        starts = {(c[2]["begin"], c[2]["prefill"]) for c in self.calls if c[1] == "/start"}
        remote = {pool.flags(c[2][0])["--prefill"] for c in self.calls
                  if c[1] == "restart" and "--remote-stage" in c[2][0]}
        self.assertEqual((starts, remote), ({(24, 2048), (30, 2048)}, {"2048"}))
        run, files = json.loads(self.run.read_text()), self.files()
        self.assertEqual((run["pool_members"], run["pool_cuts"], run["pool_facts"], run["model_name"]),
                         ([S3], [30], FACTS, "m"))
        self.assertEqual(([n["name"] for n in json.loads(files["nodes.json"])], "apply.json" in files),
                         (["PC 3"], False))
        self.assertEqual(self.call("/pool")[1]["fastest"]["setup"], {"pcs": [HERE, S3], "cuts": [30], "path": "chain"})
        self.free()

    def test_a_first_layout_that_does_not_fit_is_loaded_again_with_what_the_pc_holds(self):
        """The facts read by the first layout's probe say Server 2's RAM holds 14 layers, so half (24) is refused."""
        self.figured, self.read = {HERE}, ({**FACTS, "layer_arena_bytes": str(2**32)}, {"kv_host_layer": "1024"})
        self.p.live[HERE] = {"ram_mib": 262144}
        unfit = f"{S2}'s RAM cannot hold its layers"
        with mock.patch.object(pool, "probed", side_effect=lambda exe, facts, layout, *a: {
                "why": unfit if layout["cuts"] == [24] else "needs test"}):
            got = self.found()
        self.assertEqual(got["result"], "ok")
        self.assertEqual([x[1] for x in self.order if x[0] == "apply"][:4],
                         ["Main PC and Server 2", "Main PC and Server 2", "Main PC and Server 2", "Main PC and PC 3"])
        self.assertEqual(([c[2]["begin"] for c in self.calls if c[1] == "/start"][:2],
                          [x for x in self.done() if x[0] == "probe"]), ([34, 34], [("probe", False)]))

    def test_a_worker_that_did_not_stop_on_the_way_back_is_stopped_by_the_next_run(self):
        self.cancel_at = 3
        self.agents.say[("Server 2", "/stop")] = {"ok": False, "error": "no answer"}
        got = self.found()
        self.assertEqual(got["line"], "Cancelled at step 3. Main PC serves alone again." +
                         pool_apply.LEFT.format(pcs="Server 2"))
        self.assertEqual(pool.first_left(self.tmp)[0]["name"], "Server 2")
        del self.agents.say[("Server 2", "/stop")]
        got = self.found()
        self.assertEqual((got["result"], got["line"]),
                         ("cancelled", "Cancelled at step 3. Main PC serves alone again."))
        self.alone_now()

    def test_a_server_stop_in_the_middle_names_main_pc_alone(self):
        seen = []
        self.hooks[("apply", "Setup 2 of 2")] = lambda: seen.append(
            (self.next_start(), json.loads((self.tmp / pool_fastest.RECORD).read_text())["main"]))
        self.found()
        self.assertEqual([(s["line"], s["from"], main) for s, main in seen],
                         [(pool_fastest.CUT_OFF + pool_fastest.ONE_FROM.format(pool="Main PC alone"),
                           {"pcs": [HERE], "cuts": []}, json.loads(self.before["strata-m.json"]))])

    def test_the_first_layout_skips_a_pc_whose_ram_holds_no_layer(self):
        for small, first in (((S2,), "Main PC and PC 3"), ((S2, S3), None)):
            with self.subTest(small=small):
                self.setUp()
                self.p.facts = {**FACTS, "layer_arena_bytes": "2"}
                for pid in small:
                    self.facts[pid] = {"info": {"ram_mib": 6144}}
                (self.tmp / "check.json").write_text(json.dumps({"v": 1, "pcs": self.facts, "links": self.links}))
                got = self.found()
                applies = [x[1] for x in self.order if x[0] == "apply"]
                if first:
                    self.assertEqual(applies[0], first)
                else:
                    self.assertEqual((applies, got["line"]), ([], f"Step 2 failed: {pool_fastest.NO_ROOM} Main PC "
                                                                 "alone serves, as before."))
                self.doCleanups()

    def test_main_pc_alone_stays_when_it_is_the_fastest(self):
        self.start_prose = 70.0
        got = self.found()
        self.assertEqual((got["result"], got["line"], got["setup"]),
                         ("ok", "Main PC alone is still the fastest: 70.0 tok/s against 66.7 for the best one tried.",
                          {"pcs": [HERE], "cuts": []}))
        self.alone_now()
        kept = self.call("/pool")[1]["fastest"]
        self.assertEqual((kept["end"], kept["setup"], kept["reasons"][HERE], kept["reasons"][S2]["code"]),
                         ("before_faster", {"pcs": [HERE], "cuts": [], "path": "chain"},
                          {"code": "head", "figure": 48, "pc": None}, "measured_slower"))

    def test_a_cancel_in_each_step_ends_on_one_pc(self):
        for step in range(1, 7):
            with self.subTest(step=step):
                self.setUp()
                self.cancel_at = step
                got = self.found()
                line = "Main PC alone serves, as before." if step == 1 else "Main PC serves alone again."
                self.assertEqual((got["result"], got["step"], got["line"]),
                                 ("cancelled", step, f"Cancelled at step {step}. {line}"))
                self.assertEqual(self.done()[-2:], [("/stop", "PC 3" if step in (4, 5) else "Server 2"),
                                                    ("restart", None)] if step > 1 else [])
                self.alone_now(step > 1)
                self.doCleanups()

    def test_a_failure_in_each_step_ends_on_one_pc(self):
        def no_worker(pc):
            return lambda: self.agents.say.__setitem__((pc, "/start"), {"ok": False, "error": "no model"})

        rows = [
            (no_worker("Server 2"), 2, "Main PC and Server 2 could not start: Server 2's worker did not start. Main "
                                       "PC alone serves, as before."),
            (lambda: setattr(self, "pick", {"ok": False, "why": "needs test"}), 3,
             "No setup could be worked out: needs test."),
            (no_worker("PC 3"), 4, "Fastest setup could not start: PC 3's worker did not start."),
            (lambda: setattr(self.requests, "fail", {PER_BENCH + 3}), 5,
             "Request 3 of 12 failed: the server's log says why."),
            (lambda: self.hooks.__setitem__(("apply", "Setup 2 of 2"), no_worker("Server 2")), 6,
             "Setup 2 of 2 could not start: Server 2's worker did not start."),
        ]
        for change, step, why in rows:
            with self.subTest(step=step, why=why):
                self.setUp()
                change()
                got = self.found()
                end = "" if why.endswith("as before.") else " Main PC serves alone again."
                self.assertEqual((got["result"], got["step"], got["line"]),
                                 ("failed", step, f"Step {step} failed: {why}{end}"))
                self.alone_now()
                self.doCleanups()

    def test_a_way_back_that_fails_is_not_restored(self):
        """The engine does not start again alone: nothing serves, and the files are what a first layout that did not
        finish leaves, which the next start says."""
        real = pool_apply.back
        self.cancel_at = 4
        with mock.patch.object(pool_apply, "back", lambda p, plan, *a, **kw: (
                plan.get("undo") and setattr(self.engine, "fail", 1), real(p, plan, *a, **kw))[1]):
            got = self.found()
        self.assertEqual((got["result"], got["line"]),
                         ("not restored", "Cancelled at step 4. Main PC did not come back serving alone: Main PC's "
                                          "engine did not start. Nothing serves now: send a request, which starts "
                                          "this PC's engine again."))
        files = self.files()
        self.assertEqual((json.loads(files["apply.json"])["from"]["nodes"], "nodes.json" in files, self.engine.up,
                          self.agents.ports["PC 3"]), ([], False, False, {}))
        self.free()
        self.restarted()
        self.assertEqual(self.p.view()["apply"]["line"], pool.FIRST_CUT_OFF + pool.FIRST_LEFT.format(pcs="PC 3"))

    def test_nothing_serving_after_a_layout_of_the_job_ends_on_one_pc(self):
        """Step 2's run of PC 3 fails and Main PC and Server 2 do not come back: the job takes Main PC back alone.  When
        an engine start could not be ended, it does not start the engine again."""
        def broken(stuck):
            if stuck:
                self.engine.stuck = 1
                self.addCleanup(self.engine.freed.set)
                return
            for pc in ("PC 3", "Server 2"):
                self.agents.say[(pc, "/start")] = {"ok": False, "error": "no model"}

        why = "Main PC and PC 3 could not start, and the old layout did not come back either: "
        rows = [(False, "failed", f"{why}PC 3's worker did not start. Main PC serves alone again."),
                (True, "not restored", pool_apply.STUCK.format(pool="Main PC and PC 3", why=pool_apply.WHY_UNLOAD))]
        for stuck, result, line in rows:
            with self.subTest(stuck=stuck), mock.patch.object(pool_apply, "MAIN_READY_S", 0.3), \
                    mock.patch.object(pool_apply, "END_S", 0.3):
                self.setUp()
                self.figured = {HERE}
                self.hooks[("apply", "Main PC and PC 3")] = lambda: broken(stuck)
                got = self.found()
                self.assertEqual((got["result"], got["step"], got["line"]), (result, 2, f"Step 2 failed: {line}"))
                if stuck:
                    self.assertEqual((self.engine.up, [x for x in self.done() if x[0] == "restart"][-1]),
                                     (False, ("restart", self.PC3)))
                else:
                    self.alone_now()
                self.doCleanups()

    def test_a_server_stop_leaves_what_the_next_start_clears_up(self):
        """In the first layout's apply and in the way back, apply.json is a first layout's record; between two
        applies the files hold the job's layout of the moment, which the server then starts on."""
        seen, real, back = {}, pool_apply.main_started, pool_apply.back
        self.cancel_at = 6
        self.hooks[("measure",)] = lambda: self.p.fastest_state["step"] == 5 and seen.setdefault("step 5",
                                                                                                self.stop_now())
        with mock.patch.object(pool_apply, "main_started", lambda svc, spawn, stop=None, first=None: (
                "--remote-stage" in spawn[1] and "pool_members" not in self.p.written and
                seen.setdefault("first layout", self.stop_now()), real(svc, spawn, stop, first))[1]), \
                mock.patch.object(pool_apply, "back", lambda p, plan, *a, **kw: (
                    plan.get("undo") and seen.setdefault("way back", self.stop_now()), back(p, plan, *a, **kw))[1]):
            got = self.found()
        self.assertEqual(got["result"], "cancelled")
        self.alone_now()
        alone = json.loads(self.run.read_text())
        for when, pc, begin in (("first layout", "Server 2", 24), ("way back", "Server 2", 30)):
            with self.subTest(when):
                files, line = seen[when]
                record = files.pop("apply.json")
                self.assertEqual((files, line), ({"strata-m.json": alone},
                                                 pool.FIRST_CUT_OFF + pool.FIRST_LEFT.format(pcs=pc)))
                self.assertEqual((record["from"], [(n["name"], n["begin"]) for n in record["to"]["nodes"]]),
                                 ({"main": alone, "nodes": []}, [(pc, begin)]))
        files, line = seen["step 5"]
        self.assertEqual((files["strata-m.json"]["pool_members"], [n["name"] for n in files["nodes.json"]],
                          "apply.json" in files, line), ([S3], ["PC 3"], False, None))
