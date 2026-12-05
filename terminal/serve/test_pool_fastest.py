"""serve/pool_fastest.py: the job of "Test and find the fastest setup", with the stand-in agents, engine and
requests of the benchmark tests (no hardware)."""
from __future__ import annotations

import json
import time
from unittest import mock

from serve.test_pool_apply import HERE, S2, S3
from serve.test_pool_bench import EST, EXPECTED, Route
from serve import pool, pool_apply, pool_bench, pool_fastest

S4 = "88bb00cc11dd22ee"
PICKED = ("192.0.2.13:7841", "30")
BACK = ("192.0.2.12:7841", "30")
FOURTH = ("192.0.2.14:7841", "30")


class Job(Route):
    """A serving pool of Main PC and Server 2 (Pool A) with PC 3 ready on standby, every PC of `figured` with a
    measured figure (all of them at first).  The link test, the planner and the steps are stand-ins that note each
    step in `order` and what "fastest_run" said then in `said`; the planner picks the main PC and the last PC of the
    row it is given, at cut 30, and estimates other rows as EST with `near` for the row of those PCs put in; a
    benchmark measures EXPECTED, with `prose` for the PCs that serve as its prose.  `cancel_at` cancels the job when
    that step is reached, `cancel_on` at that note."""

    def setUp(self):
        super().setUp()
        self.p.live = {S2: {"ram_mib": 65536}, S3: {"ram_mib": 65536}}
        self.order, self.said, self.cancel_at, self.cancel_on, self.pick = [], [], None, None, {"ok": True}
        self.figured, self.near, self.prose, self.nows = {HERE, S2, S3}, {}, {}, []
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
        prose = self.prose.get(tuple(self.p.gather()["serving"]["pcs"]), EXPECTED["prose_tok_s"])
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


class StepsTest(Job):
    """The six steps in order, and how the job ends."""

    def test_the_steps_in_order(self):
        """Step 6 has one other setup to try, Main PC and Server 2, measures it alike and keeps the pick."""
        bench = self.call("/pool")[1]["bench"]
        got = self.found()
        self.assertEqual(self.order, [("check", sorted(sorted(x) for x in ([S2, S3], [HERE, S2], [HERE, S3]))),
                                      ("estimate", [[HERE, S2, S3]], [None], int),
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
                         [("Fastest setup", got["setup"], "ok"), ("Setup 2 of 2", {"pcs": [HERE, S2], "cuts": [30]},
                                                                  "ok")])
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
                self.assertEqual(self.applies(), [PICKED, BACK] if step >= 2 else [])
                self.assertEqual(self.p.gather()["serving"]["pcs"], [HERE, S2])
                self.free()
                self.doCleanups()

    def test_a_failure_in_the_middle_puts_the_old_layout_back_and_names_the_step(self):
        def no_setup():
            self.pick = {"ok": False, "why": "needs test"}

        def no_worker():
            self.agents.say[("PC 3", "/start")] = {"ok": False, "error": "no model"}

        def broken():
            patch = mock.patch.object(pool_bench, "collected", side_effect=[None, None, RuntimeError()])
            patch.start()
            self.addCleanup(patch.stop)

        def no_pair():
            self.figured = {HERE, S2}
            no_worker()

        def gone():
            patch = mock.patch.object(pool_fastest, "tested", lambda p: p.live.clear())
            patch.start()
            self.addCleanup(patch.stop)

        rows = [
            (no_pair, 2, "Main PC and PC 3 could not start: PC 3's worker did not start.", [BACK]),
            (gone, 3, pool_fastest.FEW, []),
            (no_setup, 3, "No setup could be worked out: needs test.", []),
            (no_worker, 4, "Fastest setup could not start: PC 3's worker did not start.", [BACK]),
            (lambda: setattr(self.requests, "fail", {3}), 5, "Request 3 of 12 failed: the server's log says why.",
             [PICKED, BACK]),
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

    def test_a_put_back_that_fails_says_so(self):
        real = pool_apply.checked_again
        self.requests.fail = {3}
        with mock.patch.object(pool_apply, "checked_again", lambda p, plan: (pool_apply.HOOKS, None)
                               if plan["pool"]["name"] == "Pool A" else real(p, plan)):
            got = self.found()
        self.assertEqual((got["result"], got["line"]),
                         ("not restored", "Step 5 failed: Request 3 of 12 failed: the server's log says why. Pool A "
                                          f"could not be put back: {pool_apply.HOOKS} Fastest setup serves now."))
        self.assertEqual((self.applies(), self.p.gather()["serving"]["pcs"]), ([PICKED], [HERE, S3]))
        self.free()

    def test_while_it_runs_everything_else_waits_then_a_cancel_by_the_route(self):
        self.requests.hang = {2}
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
        """The cluster file lists the PCs in another order the second time.  Neither PC has a figure, so each gets a
        run of its own first."""
        seen = []
        for flip in (False, True):
            self.doCleanups()
            self.setUp()
            self.figured = {HERE}
            if flip:
                cluster = json.loads((self.tmp / "cluster.json").read_text())
                cluster["nodes"].reverse()
                (self.tmp / "cluster.json").write_text(json.dumps(cluster))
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
        self.assertEqual(steps, [(("apply", "Main PC and Server 2"), "Measuring each PC: Server 2, PC 1 of 2"),
                                 (("measure",), "Measuring each PC: Server 2, PC 1 of 2"),
                                 (("apply", "Main PC and PC 3"), "Measuring each PC: PC 3, PC 2 of 2"),
                                 (("measure",), "Measuring each PC: PC 3, PC 2 of 2"),
                                 (("apply", "Fastest setup"), "Loading it"), (("measure",), "Measuring it")])
        self.assertEqual((got["result"], got["measuring"]), ("ok", {"pc": None, "n": 2, "of": 2, "skipped": 0}))
        self.assertEqual(self.applies(), [PICKED])
        rows = [json.loads(x) for x in (self.tmp / pool_bench.ROWS_FILE).read_text().splitlines()]
        self.assertEqual([(r["pool"], r["layout"]) for r in rows],
                         [("Measuring each PC", {"pcs": [HERE, S2], "cuts": [30]}),
                          ("Measuring each PC", {"pcs": [HERE, S3], "cuts": [30]}),
                          ("Fastest setup", {"pcs": [HERE, S3], "cuts": [30]})])
        self.free()

    def test_a_pc_with_a_twins_figure_is_skipped(self):
        card = {"name": "NVIDIA GeForce RTX 3080", "vram_mib": 10240}
        for other, runs in ((card, []), ({**card, "name": "NVIDIA GeForce RTX 3070"}, ["Main PC and PC 3"])):
            with self.subTest(other=other["name"]):
                self.doCleanups()
                self.setUp()
                self.figured = {HERE, S2}
                self.p.live = {S2: {"ram_mib": 65536, "gpus": [card]}, S3: {"ram_mib": 65536, "gpus": [other]}}
                got = self.found()
                self.assertEqual([x[1] for x in self.order if x[0] == "apply"], [*runs, "Fastest setup"])
                self.assertEqual(got["measuring"], {"pc": None, "n": len(runs), "of": len(runs),
                                                    "skipped": 2 - len(runs)})
                self.doCleanups()

    def test_a_cancel_in_the_middle_puts_the_old_layout_back(self):
        self.figured, self.cancel_on = {HERE}, ("apply", "Main PC and PC 3")
        got = self.found()
        self.assertEqual((got["result"], got["step"], got["line"], got["measuring"]),
                         ("cancelled", 2, "Cancelled at step 2. Pool A serves, as before.",
                          {"pc": "PC 3", "n": 2, "of": 2, "skipped": 0}))
        self.assertEqual(self.applies(), [PICKED, BACK])
        self.assertEqual(self.p.gather()["serving"]["pcs"], [HERE, S2])
        self.free()

    def test_the_cut_keeps_the_main_pcs_layers_unless_the_pc_cannot_hold_the_rest(self):
        g, kept = self.p.gather(), {"cuts": [30]}
        for arena, cut in (("1", 30), (str(2**31), 30), (str(2**32), 34), (str(2**36), 47)):
            with self.subTest(arena=arena):
                self.p.facts = {**self.p.facts, "layer_arena_bytes": arena}
                self.assertEqual(pool_fastest.cut(self.p, g, S3, kept), cut)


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
                         ["Measuring it", "Trying the two nearest setups: setup 2 of 3",
                          "Trying the two nearest setups: setup 3 of 3"])
        self.assertEqual((got["result"], got["line"], got["setup"], got["measured"]["prose_tok_s"]),
                         ("ok", pool_fastest.DONE, {"pcs": [HERE, S3], "cuts": [30]}, 75.0))
        self.assertEqual(self.applies(), [FOURTH, PICKED, BACK, PICKED])
        self.assertEqual(self.p.gather()["serving"]["pcs"], [HERE, S3])
        kept = self.kept()
        self.assertEqual({k: v for k, v in kept.items() if k not in ("at", "measured")},
                         {"v": 1, "pcs": [HERE, S2, S3, S4], "search": "shortcut",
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

    def test_with_two_pcs_there_is_nothing_more_to_try(self):
        self.p.live[S3] = None
        got = self.found()
        self.assertEqual((got["result"], got["line"], got["trying"]),
                         ("ok", "The fastest setup serves now. There was no other setup to try.", None))
        self.assertEqual([x for x in self.order if x[0] == "estimate"], [("estimate", [[HERE, S2]], [None], int)])
        self.assertEqual(self.applies(), [])
        self.assertEqual((self.kept()["search"], self.kept()["reasons"]),
                         ("every", {HERE: {"code": "head", "figure": 30, "pc": None},
                                    S2: {"code": "picked", "figure": 66.67, "pc": None},
                                    S3: {"code": "not_answering", "figure": None, "pc": None}}))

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

        busy = [({}, refused(*pool.BUSY[what]), lambda what=what: setattr(self.p, "doing", {"what": what}))
                for what in ("check", "apply", "members", "bench", "compare", "fastest")]
        rows = busy + [
            ([], (400, {"error": {"message": pool_fastest.BAD_FASTEST}}), None),
            ({}, refused("fastest_refused", pool_fastest.FEW), lambda: setattr(self.p, "live", {S2: None})),
            ({}, refused("fastest_refused", pool_fastest.ALONE), alone),
            ({}, refused("settings_saving", pool_apply.SAVING), lambda: held(self.svc.config_lock)),
            ({}, refused("request_running", pool.SERVING), lambda: self.svc.status.__setitem__("busy", True)),
            ({}, refused("bench_refused", pool_bench.NOT_LOADED), lambda: setattr(self.engine, "up", False)),
            ({}, refused("apply_refused", f"Pool A: {pool_apply.HOOKS}"),
             lambda: setattr(self.svc, "before_load", "x")),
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
