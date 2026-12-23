"""The pool with a NemoChonk model on its GGUF file (serve/pool.py, pool_apply.py, pool_bench.py): 40 blocks of which 28
route experts, no pack, one token a window, with stand-in agents, engine and planner (no hardware)."""
from __future__ import annotations

import copy
import itertools
import json
import os
import subprocess
import threading
import time
import types
from pathlib import Path
from unittest import mock

from serve.test_pool import gguf, wait_idle
from serve.test_pool_apply import HERE, MODEL, S2, S3, Setup
from serve.test_pool_apply import ARGS as FLASH_ARGS, FACTS as FLASH_FACTS
from serve.test_pool_bench import Requests
from serve import pool, pool_apply, pool_bench, pool_copy, pool_fastest
from tools.test_stage_node import write_gguf
import pool_check
import pool_estimate
import stage_node as sn
import stage_ship
import stage_tune

ARGS = ["--native", "m.gguf", "--prefill", "2944", "--max-context", "131072", "--layer-split", "23", "--split-device", "0",
        "--remote-stage", "192.0.2.12:7841"]
VERSION = "0.1.89"
PROGRAM_VERSION, PLAN_SPLIT = sn.program_version, pool_estimate.plan_split

EXPERT_BLOCKS = [*range(3, 6), *range(7, 11), *range(12, 16), *range(17, 21), *range(22, 26), *range(27, 31),
                 *range(32, 35), 36, 37]
SLOT = 3342336
ARENA = [SLOT * 512 if b in EXPERT_BLOCKS else 0 for b in range(40)]
ROWS = {"row_bytes": 36864, "prompt_row_bytes": 36864}
FACTS = {"layers": 40, "experts": 512, "slot_bytes": ",".join(str(a // 512) for a in ARENA),
         "layer_arena_bytes": ",".join(map(str, ARENA)), "session_base_bytes": "1", "session_layer_bytes": "1", **ROWS,
         "drafter_rows": 0, "rows": ROWS, "window_tokens": 1, "window_rows": 1, "prompt_chunk": 2944,
         "drafter_row_bytes": 18432, "requests": pool_estimate.FAMILY_REQUESTS["nemochonk"]}
LOG = ["strata remote: 64 windows: mean 9.2 ms a round trip = worker 8.0 + link 1.2 (last: T=1 at 90, 9.2 = 8.0 + 1.2)",
       "strata prefill: layers 0-22, chunk T=2766 at 0: own 900 ms, waited 0 ms",
       "strata remote: chunk T=2766: 900.0 ms from its send to its rows = worker 700.0",
       "strata prefill: layers 0-22, chunk T=2944 at 0: own 940 ms, waited 0 ms",
       "strata remote: chunk T=2944: 900.0 ms from its send to its rows = worker 740.0",
       "strata prefill: layers 0-22, chunk T=904 at 20608: own 320 ms, waited 0 ms",
       "strata remote: chunk T=904: 900.0 ms from its send to its rows = worker 250.0"]


def planner(exe, path, timeout=None):
    """A stand-in planner with the real one's rules for RAM (a PC's layers' experts within its ram_room) and for a
    window's GPU time (layers times layer_ms), 1 ms for the network of 36,864 bytes a window and 1 ms a prompt token."""
    text = Path(path).read_text(encoding="utf-8").splitlines()
    model = dict(x.split("=", 1) for x in text if not x.startswith(("node=", "link=")))
    nodes = [dict(w.split("=", 1) for w in x.split()) for x in text if x.startswith("node=")]
    cuts = [int(c) for c in model["at"].split(",")] if "at" in model else []
    arena = [int(b) for b in model["layer_arena_bytes"].split(",")]
    ms = []
    for n, a, b in zip(nodes, [0, *cuts], [*cuts, len(arena)]):
        ms.append((b - a) * float(n["layer_ms"]))
        if 0 < int(n["ram_room"]) < sum(arena[a:b]):
            why = f"{n['node']}'s RAM cannot hold the experts of layers {a}-{b - 1}"
            return subprocess.CompletedProcess([exe], 3, json.dumps({"ok": False, "why": why}), "")
    window, n = sum(ms) + int(model["window_rows"]) * int(model["row_bytes"]) / 36864, float(model["window_tokens"])
    answer = {"ok": True, "nodes": [{"name": x["node"], "ms": m} for x, m in zip(nodes, ms)], "window_ms": window,
              "decode_tok_s": n * 1000 / window, "prompt_ms": float(model["prompt_tokens"]),
              "inputs": {"window_tokens": n}}
    return subprocess.CompletedProcess([exe], 0, json.dumps(answer), "")


class Nemochonk(Setup):
    """The server of the apply tests with a NemoChonk model on its GGUF file alone: Main PC (64 GiB of RAM) and Server 2
    (32 GiB) at cut 23.  The cluster file still names each member's Flash Next files."""

    def setUp(self):
        real = pool.probed
        super().setUp()
        self.args = [str(self.tmp / x) if x == "m.gguf" else x for x in ARGS]
        self.model = {"dir": self.tmp.name, "native": "m.gguf"}
        self.agents.info["Server 2"] = {"nemochonk": {"version": VERSION}, "extra_allow": sn.allowed_flags({})}
        self.facts[S2]["info"]["ram_mib"] = 32768
        self.check()
        self.cfg.update(exe="strata-nemochonk", args=self.args, pool_args=self.args, pool_cuts=[23], pool_facts=FACTS)
        self.old[0]["model"] = self.model
        self.old[0]["begin"] = self.agents.ports["Server 2"]["7841"]["begin"] = 23
        for name, data in (("main.json", self.cfg), ("nodes.json", self.old)):
            (self.tmp / name).write_text(json.dumps(data))
        self.engine.spawn = ("strata-nemochonk", self.args, *self.engine.spawn[2:])
        self.p = pool.Pool(self.svc, self.tmp / "cluster.json", FACTS, [23], self.cfg, copy.deepcopy(self.cfg),
                           self.tmp / "main.json")
        self.svc.pool, self.p.waited = self.p, True
        for patch in (mock.patch.object(pool, "probed", real),
                      mock.patch.object(sn, "program_version", return_value=VERSION),
                      mock.patch.object(pool_apply, "VERSION_WAIT_S", 0),
                      mock.patch.object(pool_estimate, "plan_split", side_effect=self.plan)):
            patch.start()
            self.addCleanup(patch.stop)
        self.sent = []

    def check(self) -> None:
        (self.tmp / "check.json").write_text(json.dumps({"v": 1, "pcs": self.facts, "links": self.links}))

    def plan(self, exe, path, timeout=None):
        self.sent.append(Path(path).read_text(encoding="utf-8"))
        return planner(exe, path)

    def row(self, *cuts: int) -> list[dict]:
        """POST /pool/estimate's estimates of Main PC and Server 2 at each of `cuts`."""
        status, answer = self.p.what_if({"rows": [{"pcs": [HERE, S2], "cuts": [c]} for c in cuts]})
        self.assertEqual(status, 200)
        return answer["estimates"]


class ModelFileTest(Nemochonk):
    def test_blocks_without_experts_are_layers_of_no_size(self):
        """The header alone gives the 40 layers, 0 for the 12 without experts, and no gate is needed; a block that
        lacks a tensor the others have leaves the sizes unknown."""
        head = {"general.architecture": "nemochonk", "nemochonk.block_count": 40}
        exps = [(f"blk.{b}.ffn_{part}_exps.weight", [32, 4, 512], 39) for b in EXPERT_BLOCKS for part in ("up", "down")]
        model = self.tmp / "m.gguf"
        for tensors, arena in ((exps, ",".join("69632" if b in EXPERT_BLOCKS else "0" for b in range(40))),
                               (exps[1:], None)):
            gguf(model, head, tensors)
            got = pool.held_model(model)
            self.assertEqual((got["layers"], got["arena"]), (40, arena))

    def test_the_file_gives_the_prompt_sizes_before_the_facts(self):
        gguf(self.tmp / "m.gguf", {"general.architecture": "nemochonk", "nemochonk.block_count": 1},
             [(f"blk.0.ffn_{part}_exps.weight", [32], 39) for part in ("up", "down")])
        self.p.facts = {}
        self.assertEqual(self.p.request_sizes(), pool_estimate.REQUESTS)
        self.p.read_shards(self.p.model_file())
        self.assertEqual(self.p.request_sizes(), {"chat": 33, "4k": 2766, "30k": 21512})


class MeasuredTest(Nemochonk):
    """What a chain that drafts nothing measured: windows of one row."""

    def served(self) -> None:
        """Two answers of 150 tokens, the second a code request of the benchmark, and a prompt of each size, gathered
        from the server's history and its engine's log."""
        log = self.tmp / "engine.log"
        log.write_text("\n".join([LOG[1], LOG[2], *LOG]) + "\n", encoding="utf-8")
        self.engine.log_path, self.engine.first_log_start, self.engine.log_start = str(log), 0, 0
        self.engine.gen, self.engine.ready_at = 1, None

        def row(rid: str, tokens: int, decode: float, read: int, prompt: float) -> dict:
            return {"id": rid, "finish": "stop", "gen": 1, "output_tokens": tokens, "drafts_accepted": 0,
                    "drafts_offered": 0, "decode_ms": decode, "prompt_read": read, "prompt_ms": prompt, "pictures": 0}
        self.svc.history.extend([row("prose", 300, 6000.0, 25, 300.0), row("code", 200, 5000.0, 37, 400.0),
                                 row("q", 10, 200.0, 33, 390.0), row("4k", 9, 180.0, 2766, 3000.0),
                                 row("30k", 9, 180.0, 21512, 20000.0)])
        self.p.code_ids.add("code")
        g = self.p.gather()
        self.p.collect(g)
        self.p.make_estimates(g)

    def test_one_row_windows_give_figures_and_an_estimate_of_one_token_a_window(self):
        self.served()
        got = self.p.view()["serving"]
        self.assertEqual(got["measured"], {"prose_tok_s": 50.0, "code_tok_s": 40.0, "first_token_s": 0.39,
                                           "prompt_4k_s": 3.0, "prompt_30k_s": 20.0})
        g = self.p.gather()
        figs = self.p.measured({"pcs": [HERE, S2], "cuts": [23]}, self.p.lines[-1]["at"], self.p.current(g), {})
        self.assertEqual((figs["pcs"][S2]["rows_ms"], figs["pcs"][S2]["rows"]), ([8.0, 0.0], [1, 1]))
        self.assertEqual((figs["pcs"][HERE]["layers"], figs["pcs"][HERE]["rows"]), (23, [1.0, 1.0]))
        est = got["estimate"]
        self.assertEqual((est["ok"], est["prose_tok_s"]), (True, est["code_tok_s"]))
        self.assertEqual(est["prose_tok_s"], [45.45, 45.45])
        self.assertNotIn("code counts", est["assumed"])
        for size in (33, 2766, 21512):
            self.assertTrue(any(f"prompt_tokens={size}\n" in x for x in self.sent), size)

    def test_accepted_drafts_make_code_whatever_was_offered(self):
        """At 2.8 tokens a window with no draft counted as offered; a slower one is code only by the benchmark's mark."""
        def kinds(kept: int, code: set = frozenset()) -> list:
            row = {"id": "r", "finish": "stop", "output_tokens": 280, "drafts_accepted": kept, "drafts_offered": 0,
                   "decode_ms": 1000.0}
            return list(pool.sums([row], code=code)["counts"])
        self.assertEqual((kinds(180), kinds(0), kinds(0, {"r"})), (["code"], ["prose"], ["code"]))

    def test_a_short_prompt_is_never_counted_as_read_in_windows(self):
        """This engine cuts a prompt at the last turn's end, with drafts on (no "window_rows" in the facts) as without,
        so 60 tokens can leave no chunk line of 50 to 64."""
        drafting = {k: v for k, v in FACTS.items() if k not in ("window_tokens", "window_rows")}
        for facts in (FACTS, drafting):
            with self.subTest(drafts=facts is drafting):
                self.p.facts, self.p.counted = facts, set()
                self.svc.history.clear()
                self.svc.history.append({"id": "60", "finish": "stop", "gen": 1, "output_tokens": 9,
                                         "drafts_accepted": 0, "drafts_offered": 0, "decode_ms": 180.0,
                                         "prompt_read": 60, "prompt_ms": 500.0, "pictures": 0})
                self.served()
                main = [x["sums"] for x in self.p.lines if x["key"]["role"] == "main"][-1]
                self.assertIn("counts", main)
                self.assertNotIn("short_prompts", main)

    def test_a_cut_is_moved_or_does_not_fit(self):
        self.served()
        fits, tight = self.row(21, 12)
        self.assertEqual((fits["ok"], "cut" in fits["assumed"]), (True, True))
        self.assertEqual((tight["ok"], tight["why"]),
                         (False, "Server 2's RAM cannot hold the experts of layers 12-39"))

    def test_a_layouts_rows_are_the_models_own_in_its_format(self):
        """bf16 off the LAN and fp32 on it, whatever format the facts were read with."""
        g = self.p.gather()
        self.p.facts = {**FACTS, "row_bytes": 18432, "prompt_row_bytes": 18432}
        for host, size in (("192.0.2.12", 36864), ("100.64.0.2", 18432)):
            g["pcs"][1] = (*g["pcs"][1][:2], {**g["pcs"][1][2], "host": host}, True)
            got = self.p.facts_for(g["serving"], g, {})
            self.assertEqual((got["row_bytes"], got["prompt_row_bytes"], got["drafter_rows"]), (size, size, 0), host)


DRAFTING = {k: v for k, v in FACTS.items() if k not in ("window_tokens", "window_rows")}
DRAFTED = LOG[0].replace("T=1 at 90, 9.2 = 8.0", "T=6 at 154, 14.2 = 13.0")


class DraftedTest(Nemochonk):
    """The same chain with --lookup 3: windows of one row and of up to six."""

    def serve(self, lines: list[str], *rows: dict) -> None:
        """Collects the engine's timing `lines` and the finished requests `rows`, and makes the estimates."""
        self.engine.spawn = (self.engine.spawn[0], [*self.args, "--lookup", "3"], *self.engine.spawn[2:])
        self.p.facts = DRAFTING
        log = self.tmp / "engine.log"
        log.write_text("\n".join([LOG[1], LOG[2], *lines, *LOG[1:]]) + "\n", encoding="utf-8")
        self.engine.log_path, self.engine.first_log_start, self.engine.log_start = str(log), 0, 0
        self.engine.gen, self.engine.ready_at = 1, None
        self.svc.history.extend(rows)
        g = self.p.gather()
        self.p.collect(g)
        self.p.make_estimates(g)

    @staticmethod
    def row(rid: str, tokens: int, kept: int, offered: int, decode: float) -> dict:
        """A finished request that wrote `tokens` tokens and accepted `kept` of `offered` drafts."""
        return {"id": rid, "finish": "stop", "gen": 1, "output_tokens": tokens, "drafts_accepted": kept,
                "drafts_offered": offered, "decode_ms": decode, "prompt_read": 25, "prompt_ms": 300.0, "pictures": 0}

    def test_the_log_reader_takes_drafted_windows_up_to_the_engines_widest(self):
        for more, want in (((), (2, 1, 6)), (("--lookup-max-t", "4"), (1, 1, 1))):
            with self.subTest(more=more):
                self.engine.spawn = (self.engine.spawn[0], [*self.args, "--lookup", "3", *more], *self.engine.spawn[2:])
                log = self.tmp / f"engine-{len(more)}.log"
                log.write_text("\n".join([LOG[0], DRAFTED]) + "\n", encoding="utf-8")
                self.engine.log_path, self.engine.first_log_start, self.engine.log_start = str(log), 0, 0
                self.svc.stages.poll(self.engine)
                got = self.svc.stages.main_log.take()["samples"]
                self.assertEqual((got["n"], got["lo"], got["hi"]), want)

    def test_the_counted_drafts_replace_one_token_a_window(self):
        """Below 200 windows both kinds are priced as if nothing was drafted.  From 200 on each has its own counts:
        prose 250 tokens in 200 windows of 1.5 rows, code 480 in 240 of 2.5.  That is below 2.8 tokens a window, so only
        the benchmark's mark makes it code."""
        self.p.code_ids |= {"code", "code 2"}
        self.serve([LOG[0], DRAFTED], self.row("prose", 200, 40, 80, 4000.0), self.row("code", 80, 40, 60, 1000.0))
        est = self.p.view()["serving"]["estimate"]
        self.assertEqual((est["ok"], est["prose_tok_s"]), (True, est["code_tok_s"]))
        self.assertTrue({"prose counts", "code counts"} <= set(est["assumed"]))
        self.assertTrue(self.sent and all("window_tokens=1\n" in x for x in self.sent))
        self.sent.clear()
        self.serve([LOG[0], DRAFTED], self.row("prose 2", 50, 10, 20, 1000.0),
                   self.row("code 2", 400, 200, 300, 5000.0))
        got = pool.counts([x for x in self.p.lines if x["key"]["role"] == "main"][-1]["sums"])
        self.assertEqual(got, {"code": {"window_tokens": 2.0, "window_rows": 2.5}})
        est = self.p.view()["serving"]["estimate"]
        self.assertFalse({"prose counts", "code counts"} & set(est["assumed"]))
        self.assertTrue({"window_tokens=1.25", "window_tokens=2.0"} <= {x for t in self.sent for x in t.splitlines()})
        self.assertGreater(est["code_tok_s"][0], est["prose_tok_s"][0])

    def test_the_benchmarks_code_counts_as_code_below_the_code_rate(self):
        """Its code requests write 2 tokens a window, its prose 1.25."""
        Requests(self.svc)
        self.p.facts, self.p.bench_state = DRAFTING, {}
        times = {8: (2, 0, 0, 40.0, 22, 30.0), 400: (300, 60, 120, 5000.0, 25, 40.0),
                 500: (500, 250, 375, 6250.0, 37, 40.0), 200: (100, 20, 40, 2000.0, 33, 390.0), 32: (9, 0, 0, 200.0, 2766, 3600.0)}
        run = types.SimpleNamespace(cancel=threading.Event(), request=None)
        with mock.patch.dict("serve.test_pool_bench.TIMES", times):
            got = pool_bench.measure(self.p, run, False)["measured"]
        self.assertEqual((got["prose_tok_s"], got["code_tok_s"]), (57.14, 80.0))

    def test_text_that_never_repeats_still_gives_figures(self):
        """Every sampled window has one row.  Samples of six rows alone give none: they say nothing about one row."""
        self.serve([LOG[0]], self.row("prose", 300, 4, 20, 6000.0))
        self.assertTrue(self.p.view()["serving"]["estimate"]["ok"])
        six = {"n": 3, "x": 18.0, "xx": 108.0, "y": 39.0, "xy": 234.0, "lo": 6, "hi": 6}
        self.assertIsNone(pool.window_line(six, True))


def card_lines(t: int, at: int, first: int, last: int, wait: int, rows: int, worker: int) -> list[str]:
    """The engine's lines of a prompt chunk read by a main on two cards and its worker."""
    return [f"strata prefill: CUDA0 layers 0-8, chunk T={t} at {at}: own {first} ms",
            f"strata prefill: layers 9-22, chunk T={t} at {at}: own {last} ms, waited {wait} ms for the previous send "
            "(CUDA1)", f"strata remote: chunk T={t}: {rows} ms from its send to its rows = worker {worker} + link and "
            f"queue {rows - worker} (0 rows back)"]


RUN = [card_lines(*x) for x in (
    (23, 0, 26, 53, 0, 55, 47), (2, 23, 4, 8, 0, 8, 7), (32, 0, 50, 135, 0, 99, 90), (1024, 0, 520, 2828, 0, 2423, 453),
    (1024, 1024, 369, 2049, 0, 1333, 454), (716, 2048, 216, 1114, 0, 625, 399), (1024, 0, 220, 1172, 0, 1209, 426),
    (1024, 15360, 219, 309, 188, 703, 382), (1024, 20480, 221, 311, 182, 729, 407))]
ASK, READ_ALL = pool.Pool.ask, pool.Pool.read_all


class RealPromptTest(Nemochonk):
    """Cut 23 with the main on two cards on 2026-12-22: lines of the main's log and the times of the requests they are
    from.  The 4K prompt came right after an answer, so many of its experts were not in VRAM."""

    def setUp(self):
        super().setUp()
        log = self.tmp / "engine.log"
        log.write_text("\n".join([*RUN[0], *sum(RUN, []), LOG[0]]) + "\n", encoding="utf-8")
        self.engine.log_path, self.engine.first_log_start, self.engine.log_start = str(log), 0, 0
        self.engine.gen, self.engine.ready_at = 1, None
        self.svc.history.extend(
            {"id": str(read), "finish": "stop", "gen": 1, "output_tokens": tokens, "drafts_accepted": 0,
             "drafts_offered": 0, "decode_ms": decode, "prompt_read": read, "prompt_ms": prompt, "pictures": 0}
            for read, tokens, decode, prompt in ((27, 311, 4414.4, 157.6), (32, 178, 2661.3, 207.2),
                                                 (2766, 9, 148.8, 7765.7), (21512, 9, 138.5, 17473.9)))

    def estimate(self) -> dict:
        """The serving layout's estimate once the run is gathered."""
        g = self.p.gather()
        self.p.collect(g)
        self.p.make_estimates(g)
        return self.p.view()["serving"]["estimate"]

    def test_the_cards_of_the_main_read_a_chunk_one_after_the_other(self):
        """A chunk is the cards' sum, and the figure's chunk of 1024 tokens the 530 ms of those deep in a prompt."""
        self.p.collect(self.p.gather())
        [main] = [x for x in self.p.lines if x["key"]["role"] == "main"]
        self.assertNotIn("first", main["sums"])
        self.assertEqual((main["sums"]["chunks"]["y"], main["sums"]["deep"]["y"]), (9824.0, 1060.0))
        fig, _ = pool.figure(main, "main", True)
        self.assertAlmostEqual(23 * (fig["pf_layer_chunk_ms"] + 1.024 * fig["pf_layer_ms"]), 530, delta=0.1)

    def test_the_worker_takes_a_chunk_in_before_it_reads_it(self):
        """The planner gets the link's time as the worker's: 36,864 bytes a token at 940 Mbit/s over 17 layers."""
        self.estimate()
        text = next(x for x in self.sent if "prompt_tokens=2766\n" in x and "at=23\n" in x)
        worker = dict(w.split("=", 1) for w in text.split("node=")[2].split()[1:] if "=" in w)
        fig, _ = pool.figure([x for x in self.p.lines if x["key"]["role"] == "worker"][-1], "worker", True)
        self.assertIn("prompt_row_bytes=1\n", text)
        self.assertAlmostEqual(float(worker["pf_layer_ms"]), fig["pf_layer_ms"] + 36864 / 117.5 / 17, places=3)

    def test_measured_prompts_correct_the_estimate(self):
        """The layout itself reads what it measured.  Cut 21 adds what the planner left out there (it says 2.88 s for
        the 4K prompt at both), by the main's layers."""
        est = self.estimate()
        self.assertEqual([est[k][0] for k in pool_estimate.PROMPT_FIGURES], [0.21, 7.77, 17.47])
        self.assertEqual(est["assumed"], ["one prompt"])
        same, moved = self.row(23, 21)
        self.assertEqual(same, est)
        self.assertEqual((moved["prompt_4k_s"], moved["assumed"]), ([7.34, 7.34], ["cut", "one prompt"]))

    def test_prompts_measured_twice_are_not_marked(self):
        self.svc.history.extend(list(self.svc.history))
        est = self.estimate()
        self.assertEqual((est["prompt_4k_s"], est["assumed"]), ([7.77, 7.77], []))

    def test_prompts_measured_with_other_pcs_do_not_correct_an_estimate(self):
        """Main PC's own figure counts with PC 3 as well, the prompt times it read with Server 2 do not."""
        self.estimate()
        g = self.p.gather()
        for worker, corrected in ((S2, True), (S3, False)):
            got = self.p.measured({"pcs": [HERE, worker], "cuts": [21]}, int(time.time()), self.p.current(g), {})
            self.assertEqual((HERE in got["pcs"], "prompts" in got), (True, corrected))

    def test_without_a_measured_prompt_the_estimate_says_what_it_leaves_out(self):
        self.svc.history.pop()
        self.svc.history.pop()
        est = self.estimate()
        self.assertEqual((est["prompt_4k_s"], est["assumed"]), ([2.88, 2.88], ["cold experts", "one prompt"]))

    def looking(self) -> None:
        """GET /pool starts its look at the PCs again, one that takes a moment."""
        def slow(p, g):
            time.sleep(0.3)
            READ_ALL(p, g)
        for patch in (mock.patch.object(pool.Pool, "ask", ASK), mock.patch.object(pool.Pool, "read_all", slow),
                      mock.patch.object(sn, "pc_info", return_value={**self.facts[HERE]["info"], "gpus": []})):
            patch.start()
            self.addCleanup(patch.stop)
            self.addCleanup(wait_idle, self.p)

    def test_the_page_and_a_what_if_row_agree_after_a_request(self):
        """The GET that starts the look at the new requests waits for it, so its figures match POST /pool/estimate."""
        self.looking()
        got = self.p.view()["serving"]["estimate"]
        wait_idle(self.p)
        self.assertEqual([got], self.row(23))

    def test_a_worker_reads_runs_right_after_an_apply(self):
        self.pools = [{"name": "Cut 21", "model": "m", "pcs": [HERE, S2], "cuts": [21], "path": "chain"}]
        self.save_pools()
        self.agents.info["Server 2"]["workers"] = ["7841"]
        self.assertEqual(pool_apply.apply(self.p, "Cut 21", [HERE, S2], [21])[0], "applied")
        self.looking()
        self.assertEqual(self.p.view()["serving"]["workers"], {S2: "runs"})


class MemoryTest(Nemochonk):
    def test_the_memory_bars_use_the_engines_cache_bytes_a_token(self):
        """Blocks 3, 7, ... of 1280 bytes a token at 131072 tokens, 160 MiB each: 5 of them in layers 0-22, 4 in 23-39;
        nothing of it in RAM.  Without the engine's figure there are no bars."""
        facts = {**FACTS, "session_base_bytes": str(500 * 2**20), "session_layer_bytes": str(300 * 2**20)}
        kv = {"cache_token_bytes": ",".join("1280" if b % 4 == 3 else "0" for b in range(40))}

        def use(facts: dict, span: tuple, main: bool):
            return pool.memory_use({"ram_mib": 65536}, {}, facts, {"kv_host_layer": "0"}, ARGS, 131072, span, main)
        for span, main, cache in (((0, 23), True, 800), ((23, 40), False, 800)):
            got = use({**facts, **kv}, span, main)
            charge = 500 + 300 * (span[1] - span[0])
            self.assertEqual((got["vram"]["cache_mib"], got["vram"]["layers_mib"]), (cache, charge - cache))
            self.assertEqual((got["ram"]["cache_mib"], got["ram"]["layers_mib"]),
                             (0, round(sum(ARENA[slice(*span)]) / 2**20)))
        self.assertIsNone(use(facts, (0, 23), True))


class ApplyTest(Nemochonk):
    def test_the_cut_moves_from_23_to_21_and_back_and_12_is_refused(self):
        self.pools = [{"name": f"Cut {c}", "model": "m", "pcs": [HERE, S2], "cuts": [c], "path": "chain"}
                      for c in (12, 21, 23)]
        self.save_pools()
        why = "Server 2's RAM cannot hold the experts of layers 12-39"
        self.assertEqual(pool_apply.apply(self.p, "Cut 12", [HERE, S2], [12]),
                         ("unchanged", pool_apply.NO_FIT.format(why=why)))
        for cut in (21, 23):
            self.calls.clear()
            self.assertEqual(pool_apply.apply(self.p, f"Cut {cut}", [HERE, S2], [cut])[0], "applied")
            self.assertEqual([c[2]["begin"] for c in self.calls if c[1] == "/start"], [cut])
            self.assertEqual(pool.flags(self.engine.spawn[1])["--layer-split"], str(cut))
        self.assertEqual(json.loads((self.tmp / "main.json").read_text())["pool_facts"], FACTS)

    def entry(self, **keys) -> None:
        """`keys` in Server 2's entry of the cluster file."""
        cluster = json.loads((self.tmp / "cluster.json").read_text())
        cluster["nodes"][0].update(keys)
        (self.tmp / "cluster.json").write_text(json.dumps(cluster))

    def starts(self) -> list[dict]:
        return [c[2] for c in self.calls if c[1] == "/start"]

    def cut_21(self) -> tuple[str, str]:
        self.pools = [{"name": "Cut 21", "model": "m", "pcs": [HERE, S2], "cuts": [21], "path": "chain"}]
        self.save_pools()
        return pool_apply.apply(self.p, "Cut 21", [HERE, S2], [21])

    def test_the_start_a_member_gets_names_no_pack(self):
        """On both cards of a PC that has two: the model's own file, the cards and the cut between them."""
        card = {"name": "Card", "vram_mib": 12288, "free_mib": 12000, "sms": 60, "max_clock_mhz": 2500}
        self.agents.info["Server 2"].update(gpus=[card, card], start_split=True)
        self.entry(cards=[0, 1])
        gguf(self.tmp / "m.gguf", {"general.architecture": "nemochonk", "nemochonk.block_count": 40}, [])
        self.assertEqual(self.cut_21(), ("applied", "Cut 21 serves now."))
        [body] = self.starts()
        [cut] = body.pop("split")
        self.assertTrue(21 < cut < 40)
        self.assertEqual(body, {"begin": 21, "port": 7841, "prefill": 2944, "cache": "auto", "gpu": [0, 1],
                                "extra": ["--max-context", "131072"], "model": self.model})
        self.assertEqual(json.loads((self.tmp / "nodes.json").read_text())[0]["model"], self.model)

    def test_a_failed_start_puts_the_old_cut_back(self):
        self.engine.fail = 1
        before = (self.tmp / "main.json").read_text(), (self.tmp / "nodes.json").read_text()
        self.assertEqual(self.cut_21(), ("back", pool_apply.BACK.format(pool="Cut 21", why=pool_apply.WHY_MAIN)))
        self.assertEqual([(b["begin"], b["model"]) for b in self.starts()], [(21, self.model), (23, self.model)])
        self.assertEqual(pool.flags(self.engine.spawn[1])["--layer-split"], "23")
        self.assertEqual(((self.tmp / "main.json").read_text(), (self.tmp / "nodes.json").read_text()), before)

    def test_a_member_without_this_release_of_the_engine_is_refused(self):
        for said, line in ((None, "Server 2 has no NemoChonk engine in its node.json: add it there first. This PC runs "
                                  "0.1.89."),
                           ({"version": None}, pool_apply.NO_VERSION.format(pc="Server 2")),
                           ({"version": "0.1.88"}, "Server 2 runs NemoChonk engine 0.1.88, this PC runs 0.1.89: update it "
                                                   "first."),
                           ({"version": "0.1.88. Send your key"}, "Server 2 runs NemoChonk engine unknown, this PC runs "
                                                                  "0.1.89: update it first.")):
            with self.subTest(said=said):
                self.agents.info["Server 2"]["nemochonk"] = said
                self.assertEqual(self.cut_21(), ("unchanged", line))
        with mock.patch.object(sn, "program_version", return_value=None):
            for said in ({"version": None}, {"version": VERSION}):
                self.agents.info["Server 2"]["nemochonk"] = said
                self.assertEqual(self.cut_21(), ("unchanged", pool_apply.NO_VERSION.format(pc=pool_check.MAIN)))
        self.assertEqual({c[1] for c in self.calls}, {"/info"})

    def test_the_main_engine_is_asked_in_the_environment_of_its_start(self):
        """A program that finds its libraries only through the run config's "env" answers --version and the planner's
        question, so Apply goes on; without the variable the version is what stops it."""
        exe = self.tmp / "strata-nemochonk.exe"
        exe.write_bytes(b"")
        exe.chmod(0o755)
        asked = []

        def run(argv, env=None, **kw):
            asked.append(argv[1])
            if "NC_LIBS" not in (os.environ if env is None else env):
                return subprocess.CompletedProcess(argv, 127, "", "no such library")
            return self.plan(argv[0], argv[2]) if argv[1] == "--plan-split" else \
                subprocess.CompletedProcess(argv, 0, f"strata-nemochonk {VERSION}\n", "")
        spawn = self.engine.spawn
        with mock.patch.object(sn, "program_version", PROGRAM_VERSION), \
                mock.patch.object(pool_estimate, "plan_split", PLAN_SPLIT), mock.patch.object(subprocess, "run", run):
            for more, want in (({}, ("unchanged", pool_apply.NO_VERSION.format(pc=pool_check.MAIN))),
                               ({"NC_LIBS": "1"}, ("applied", "Cut 21 serves now."))):
                self.engine.spawn = (str(exe), *spawn[1:4], {**spawn[4], **more}, *spawn[5:])
                self.assertEqual(self.cut_21(), want)
        self.assertEqual(list(dict.fromkeys(asked)), ["--version", "--plan-split"])

    def test_an_engine_that_gave_no_version_once_is_asked_again(self):
        """As when its --version took too long: the next Apply goes on once the agent says it."""
        self.agents.info["Server 2"]["nemochonk"] = {"version": None}
        self.assertEqual(self.cut_21()[0], "unchanged")
        self.agents.info["Server 2"]["nemochonk"] = {"version": VERSION}
        self.assertEqual(self.cut_21()[0], "applied")

    def test_a_version_not_answered_yet_is_asked_once_more(self):
        """The agent's first /info after a slow start may come before its engine said its version."""
        real, asked = self.agents.call, []

        def call(node, path, *a, **kw):
            got = real(node, path, *a, **kw)
            asked.append(path)
            return {**got, "nemochonk": {"version": None}} if path == "/info" and asked.count("/info") == 1 else got
        with mock.patch.object(self.agents, "call", call):
            line, _ = pool_apply.refusal(self.p, self.p.gather(), {"name": "x", "model": "m", "pcs": [HERE, S2],
                                                                         "cuts": [21], "path": "chain"})
        self.assertEqual((line, asked[:2]), (None, ["/info", "/info"]))

    def test_an_agent_that_refuses_the_model_at_the_start_gets_the_old_layout_back(self):
        """It touched no worker, so none is stopped there again: the old one, stopped by the apply, is started."""
        real = self.agents.call

        def call(node, path, body=None, **kw):
            got = real(node, path, body, **kw) if path != "/start" or body["begin"] == 23 else None
            return got or {"ok": False, "error": "this model cannot run here: no m-00002-of-00002.gguf"}
        with mock.patch.object(self.agents, "call", call):
            got = self.cut_21()
        self.assertEqual(got, ("back", pool_apply.BACK.format(pool="Cut 21", why=pool_apply.WHY_START.format(pc="Server 2"))))
        self.assertEqual([(c[1], (c[2] or {}).get("begin")) for c in self.calls if c[1] in ("/stop", "/start")],
                         [("/stop", None), ("/start", 23)])

    def test_flash_next_settings_of_a_member_are_left_out_and_kept(self):
        """Applied for NemoChonk, for Flash Next from its own folder, and for NemoChonk again: only the Flash Next
        worker gets Flash Next's settings, and the cluster file never changes."""
        kept = ["--vram-reserve-mib", "900"]
        extra = ["--kv-resident", "32768", *kept, "--kv", "int8", "--vision", "--prefill", "4096", "--adapt-decay",
                 "-1"]
        self.entry(extra=extra, cache=6000)
        self.agents.info["Server 2"]["extra_allow"] = sn.allowed_flags({"extra_allow": ["--prefill", "-1"]})
        before = (self.tmp / "cluster.json").read_bytes()
        left = ("Cut {} serves now. Saved settings not used for this model: --kv-resident, --kv, --vision, --prefill, "
                "--adapt-decay, \"cache\" (Server 2). They stay saved.")
        self.assertEqual(self.cut_21(), ("applied", left.format(21)))
        self.assertEqual(pool_apply.shown(self.p)["line"], left.format(21))

        folder, spawn = self.tmp / "flash", self.engine.spawn
        folder.mkdir()
        cfg = {**self.cfg, "exe": "strata", "args": FLASH_ARGS, "pool_args": FLASH_ARGS, "pool_cuts": [21],
               "pool_facts": FLASH_FACTS}
        (folder / "main.json").write_text(json.dumps(cfg))
        (folder / "nodes.json").write_bytes((self.tmp / "nodes.json").read_bytes())
        flash = pool.Pool(self.svc, self.tmp / "cluster.json", FLASH_FACTS, [21], cfg, copy.deepcopy(cfg),
                          folder / "main.json")
        self.engine.spawn, self.svc.pool, flash.waited = ("strata", FLASH_ARGS, *spawn[2:]), flash, True
        self.pools = [{"name": "Cut 23", "model": "m", "pcs": [HERE, S2], "cuts": [23], "path": "chain"}]
        self.save_pools()
        with mock.patch.object(pool, "probed", return_value={"why": "needs test"}):
            self.assertEqual(pool_apply.apply(flash, "Cut 23", [HERE, S2], [23]), ("applied", "Cut 23 serves now."))

        self.engine.spawn, self.svc.pool = spawn, self.p
        self.agents.ports["Server 2"]["7841"]["begin"] = 21
        self.assertEqual(pool_apply.apply(self.p, "Cut 23", [HERE, S2], [23]), ("applied", left.format(23)))
        nemochonk = ("auto", [*kept, "--max-context", "131072"])
        self.assertEqual([(b["cache"], b["extra"]) for b in self.starts()],
                         [nemochonk, (6000, [*extra, "--max-context", "131072", "--lookup-max-t", "16"]), nemochonk])
        self.assertEqual((self.tmp / "cluster.json").read_bytes(), before)

    def test_main_pc_alone_needs_the_ram_for_every_expert(self):
        """44.6 GiB of experts fit 64 GiB of RAM; 32 GiB hold 23 of them and nothing is read from the drive, though the
        drive switch is on."""
        self.pools.append({"name": "Pool M", "model": "m", "pcs": [HERE], "cuts": [], "path": "chain"})
        self.save_pools()
        self.assertIsNone(pool_apply.refusal(self.p, self.p.gather(), self.named("Pool M"))[0])
        self.facts[HERE]["info"]["ram_mib"] = 32768
        self.check()
        self.assertEqual(pool_apply.refusal(self.p, self.p.gather(), self.named("Pool M")),
                         (pool_apply.NO_TIER.format(held=23, needed=45), None))
        got = next(x for x in self.p.view()["pcs"] if x["id"] == HERE)
        self.assertEqual((got["drive_read"], got["drive_never"]), (False, True))


RTX_3070 = {"name": "RTX 3070", "vram_mib": 8192, "sms": 46, "max_clock_mhz": 2100, "cuda": 1}
RTX_3080 = {"name": "RTX 3080", "vram_mib": 10240, "sms": 68, "max_clock_mhz": 2100, "cuda": 0}
TIER = ["--peer-device", "1", "--peer-direct", "1"]


class TierTest(Nemochonk):
    """Main PC with an RTX 3070 (card 0) and an RTX 3080 (card 1), nothing picked: the RTX 3080 runs all its layers and
    the RTX 3070 only holds experts for it."""

    def setUp(self):
        super().setUp()
        self.have(RTX_3070, RTX_3080)
        patch = mock.patch.object(sn, "gpu_info", side_effect=lambda: self.cards)
        patch.start()
        self.addCleanup(patch.stop)
        self.pools = [{"name": f"Cut {c}", "model": "m", "pcs": [HERE, S2], "cuts": [c], "path": "chain"}
                      for c in (21, 22, 23)]
        self.pools.append({"name": "Alone", "model": "m", "pcs": [HERE], "cuts": [], "path": "chain"})
        self.save_pools()

    def have(self, *cards: dict) -> None:
        """Main PC's cards."""
        self.cards = list(cards)
        self.p.live[HERE] = {"ram_mib": 65536, "gpus": self.cards}

    def pick(self, *cards: int, expert=None) -> None:
        """The owner's ticks on Main PC's cards and their choice for the experts (None: the pool picks)."""
        cluster = json.loads((self.tmp / "cluster.json").read_text())
        cluster["main"] = {"cards": list(cards), "cards_by": "owner", **({"expert_card": expert} if expert is not None else {})}
        (self.tmp / "cluster.json").write_text(json.dumps(cluster))

    def applied(self, cut: int | None) -> None:
        """The pool cut at `cut`, or Main PC alone, applied: it serves, and nothing is pending after it."""
        name, pcs, cuts = ("Alone", [HERE], []) if cut is None else (f"Cut {cut}", [HERE, S2], [cut])
        self.assertEqual(pool_apply.apply(self.p, name, pcs, cuts), ("applied", f"{name} serves now."))
        self.assertFalse(self.main()["stale_limit"])

    def main(self) -> dict:
        return next(x for x in self.p.view()["pcs"] if x["id"] == HERE)

    def sized(self, layer_mib: int, beside_mib: int) -> None:
        """The model's facts, in the run config too, with a layer of `layer_mib` and `beside_mib` beside the layers."""
        self.p.facts = {**FACTS, "session_layer_bytes": str(layer_mib * 2**20), "vram_keep_main_mib": str(beside_mib)}
        self.p.written = self.p.config = {**self.p.written, "pool_facts": self.p.facts}
        (self.tmp / "main.json").write_text(json.dumps(self.p.written))

    def roles(self) -> list[tuple]:
        """What GET /pool says each of Main PC's cards holds: its layers, the head, only experts."""
        return [(c["layers"], c["head"], c.get("experts", False)) for c in self.main()["cards"]]

    def runs(self) -> tuple:
        """The cards of the run config and of the engine's start, and the arguments after the model's own ones, which
        are the same flags in both."""
        written, spawn = json.loads((self.tmp / "main.json").read_text()), self.engine.spawn
        self.assertEqual(pool.flags(written["args"]), pool.flags(spawn[1]))
        self.assertEqual(spawn[1][:6], self.args[:6])
        return written.get("gpu"), spawn[4].get("CUDA_VISIBLE_DEVICES"), spawn[1][6:]

    @staticmethod
    def chain(cut: int) -> list[str]:
        return ["--layer-split", str(cut), "--split-device", "0", "--remote-stage", "192.0.2.12:7841"]

    def test_the_larger_card_runs_the_layers_wherever_the_cut_is(self):
        for cut in (22, 21, 23):
            with self.subTest(cut=cut):
                self.applied(cut)
                self.assertEqual(self.runs(), ([1, 0], "1,0", self.chain(cut) + TIER))
        self.assertEqual([(c["use"], c["layers"], c["head"]) for c in self.main()["cards"]],
                         [(True, None, False), (True, [0, 23], True)])

    def test_the_order_of_the_cards_does_not_matter(self):
        """The larger card first or last in nvidia-smi's list, and of two equal ones the higher number."""
        for cards, order in (((RTX_3080, RTX_3070), [0, 1]), ((RTX_3070, RTX_3080), [1, 0]),
                             ((RTX_3080, RTX_3080), [1, 0])):
            with self.subTest(order=order):
                self.have(*cards)
                self.applied(22)
                self.assertEqual(self.runs(), (order, ",".join(map(str, order)), self.chain(22) + TIER))
                self.applied(23)

    def test_one_card_gets_no_tier_flags(self):
        """The RTX 3070 unticked after both ran, then a PC whose second card is too small to use."""
        self.applied(22)
        self.pick(1)
        self.assertTrue(self.main()["stale_limit"])
        self.applied(21)
        self.assertEqual(self.runs(), ([1], "1", self.chain(21)))
        self.doCleanups()
        self.setUp()
        self.have({**RTX_3070, "vram_mib": 2048}, RTX_3080)
        self.applied(22)
        self.assertEqual(self.runs(), (None, None, self.chain(22)))

    def test_few_layers_still_get_both_cards(self):
        """Two layers cannot be cut between two cards, and need not be; the pool's own pick keeps them on the larger card
        also when they are too big for it, as they cannot be shared."""
        self.facts[S2]["info"]["ram_mib"] = 65536
        self.check()
        self.pools[0].update(name="Cut 2", cuts=[2])
        self.save_pools()
        self.applied(2)
        self.assertEqual(self.runs()[::2], ([1, 0], self.chain(2) + TIER))
        self.assertNotIn("cards_why", self.main())
        self.applied(22)
        self.sized(300, 10000)
        self.applied(2)
        self.assertEqual(self.runs()[::2], ([1, 0], self.chain(2) + TIER))

    def test_flash_next_settings_keep_the_tier(self):
        """What makes a Flash Next main PC stay on one card (pool_apply.main_keeps) does nothing in this engine."""
        for key, value in (("env", {**self.cfg["env"], "STRATA_ADAPT_OVERLAP": "1"}), ("slot_save_path", "sessions")):
            with self.subTest(key=key):
                self.doCleanups()
                self.setUp()
                self.p.written = self.p.config = {**self.cfg, key: value}
                (self.tmp / "main.json").write_text(json.dumps(self.p.written))
                self.engine.spawn[4].update(self.p.written["env"])
                self.applied(22)
                self.assertEqual(self.runs(), ([1, 0], "1,0", self.chain(22) + TIER))
                self.assertNotIn("cards_why", self.main())

    def test_layers_shared_by_both_cards_are_a_pending_change(self):
        """A layout from before the rule: applying it again moves every layer to the RTX 3080."""
        shared = [*self.args[:6], "--layer-split", "13,23", "--split-device", "1", *self.args[-2:]]
        self.p.written = self.p.config = {**self.cfg, "gpu": [0, 1], "args": shared}
        (self.tmp / "main.json").write_text(json.dumps(self.p.written))
        self.engine.spawn = (self.engine.spawn[0], shared, *self.engine.spawn[2:])
        self.assertTrue(self.main()["stale_limit"])
        self.applied(23)
        self.assertEqual(self.runs(), ([1, 0], "1,0", self.chain(23) + TIER))

    def test_main_pc_alone_keeps_both_picked_cards(self):
        """No pending change is left, and the model's facts, read with the pool's arguments, still count; with the
        RTX 3070 unticked it runs on the RTX 3080 without the tier flags."""
        self.pick(0, 1)
        self.applied(22)
        self.applied(None)
        self.assertEqual(self.runs(), ([1, 0], "1,0", TIER))
        self.assertEqual([c["layers"] for c in self.main()["cards"]], [None, [0, 40]])
        self.p.collect(self.p.gather())
        self.assertIsNone(self.p.blocked)
        self.pick(1)
        self.assertTrue(self.main()["stale_limit"])
        self.applied(None)
        self.assertEqual(self.runs(), ([1], "1", []))

    def test_main_pc_alone_with_no_pick_stays_as_the_pool_left_it(self):
        self.applied(22)
        self.applied(None)
        self.assertEqual(self.runs(), ([1, 0], "1,0", TIER))

    def started_with_no_pick(self) -> None:
        """The pool at cut 22 on both cards, then stage_tune.py start's own run config for it, and a server started on
        that: the tier flags are gone and "gpu" still names both cards."""
        self.applied(22)
        cluster = json.loads((self.tmp / "cluster.json").read_text())
        cfg, _ = stage_tune.prepare(cluster, self.tmp, "22", str(self.tmp / "main.json"), self.tmp / "cluster.json",
                                    "Server 2")
        cfg.update(pool_facts=self.p.facts, pool_args=list(cfg["args"]))
        (self.tmp / "main.json").write_text(json.dumps(cfg))
        self.engine.spawn = (self.engine.spawn[0], cfg["args"], *self.engine.spawn[2:])
        self.p = self.svc.pool = pool.Pool(self.svc, self.tmp / "cluster.json", self.p.facts, [22], cfg,
                                           copy.deepcopy(cfg), self.tmp / "main.json")
        self.have(*self.cards)
        self.p.waited = True
        self.assertEqual(self.runs(), ([1, 0], "1,0", self.chain(22)))

    def test_a_start_with_no_pick_then_main_pc_alone_gets_the_tier(self):
        """stage_tune.py start with no pick, then Main PC alone; both cards ticked before it, after it or never."""
        for before, after in (((), ()), ((0, 1), ()), ((), (0, 1))):
            with self.subTest(before=before, after=after):
                self.doCleanups()
                self.setUp()
                self.started_with_no_pick()
                self.assertTrue(self.main()["stale_limit"])
                if before:
                    self.pick(*before)
                self.applied(None)
                if after:
                    self.pick(*after)
                self.assertEqual(self.runs(), ([1, 0], "1,0", TIER))
                self.assertFalse(self.main()["stale_limit"])
                self.assertEqual(pool_apply.apply(self.p, "Alone", [HERE], []), ("unchanged", pool_apply.SERVES))

    def test_main_pc_alone_with_an_idle_card_is_a_pending_change(self):
        """Main PC already serves alone, and its "gpu" names two cards without the tier flags, picked or not."""
        for picked in (False, True):
            with self.subTest(picked=picked):
                self.doCleanups()
                self.setUp()
                self.applied(None)
                self.p.written = self.p.config = {**self.p.written, "gpu": [1, 0]}
                (self.tmp / "main.json").write_text(json.dumps(self.p.written))
                if picked:
                    self.pick(0, 1)
                self.assertEqual(([c["layers"] for c in self.main()["cards"]], self.main()["stale_limit"]),
                                 ([None, [0, 40]], True))
                self.applied(None)
                self.assertEqual(self.runs(), ([1, 0], "1,0", TIER))

    def test_a_run_config_with_its_own_card_flags_has_no_idle_card(self):
        """Without them its engine runs on the first card "gpu" names."""
        config = {**self.p.config, "gpu": [0, 1]}
        self.assertEqual([pool.idle_card(config, args) for args in (
            [], ["--gpus", "2"], ["--gpu-ids", "0,1"], ["--layer-split", "20", "--split-device", "1"], TIER)],
            [True, False, False, False, False])

    def test_a_card_tick_keeps_the_members_figures(self):
        """The tier flags are in no key; Main PC's own key holds its cards in the order they run.  In a Flash Next run
        config they are settings like any other."""
        keys = []
        for cards in ((0, 1), (1,)):
            self.pick(*cards)
            self.applied(22)
            self.p.gather()
            keys.append((self.p.key(S2, "worker"), self.p.key(HERE, "main")))
        (worker, main), (same, one) = keys
        self.assertEqual((worker, main["engine"], main["cards"], "cards" in one), (same, one["engine"], [1, 0], False))
        flash = {**self.p.config, "exe": "strata"}
        self.assertEqual(pool.layout_flags(flash), pool.LAYOUT)
        self.assertNotEqual(pool.settings(TIER, {}, pool.layout_flags(flash)), pool.settings([], {}))

    def test_the_experts_go_on_the_named_card(self):
        """Each card named in turn, in a pool and alone: the other one runs the layers, and GET /pool says who does what."""
        for expert, order in ((1, [0, 1]), (0, [1, 0])):
            with self.subTest(expert=expert):
                self.doCleanups()
                self.setUp()
                self.pick(0, 1, expert=expert)
                held = [((None, False, True) if c == expert else ([0, 22], True, False)) for c in (0, 1)]
                self.applied(22)
                self.assertEqual(self.runs(), (order, ",".join(map(str, order)), self.chain(22) + TIER))
                self.assertEqual((self.roles(), self.main()["expert_card"]), (held, expert))
                self.applied(None)
                self.assertEqual(self.runs(), (order, ",".join(map(str, order)), TIER))
                self.assertEqual([c.get("experts", False) for c in self.main()["cards"]], [c == expert for c in (0, 1)])

    def test_no_expert_card_shares_the_layers(self):
        """A cut between the cards and no tier flags; alone, where a pool never shares them, the larger card only."""
        self.pick(0, 1, expert="none")
        self.applied(22)
        at = sn.card_cuts(0, 22, self.cards)[0]
        shared = ["--layer-split", f"{at},22", "--split-device", "1", "--remote-stage", "192.0.2.12:7841"]
        self.assertEqual(self.runs(), ([0, 1], "0,1", shared))
        self.assertEqual((self.roles(), self.main()["expert_card"]),
                         ([([0, at], False, False), ([at, 22], True, False)], "none"))
        self.applied(None)
        self.assertEqual((self.runs(), self.roles()), (([1], "1", []), [(None, False, False), ([0, 40], True, False)]))

    def test_a_moved_expert_card_is_pending_until_apply(self):
        """Every change among the three layouts, in a pool and alone; shared layers and experts on the larger card run
        the cards in the same order.  A name for what the pool picked changes nothing."""
        for cut in (22, None):
            for before, after in itertools.permutations((None, 1, "none"), 2):
                with self.subTest(cut=cut, before=before, after=after):
                    self.doCleanups()
                    self.setUp()
                    self.pick(0, 1, expert=before)
                    self.applied(cut)
                    self.pick(0, 1, expert=after)
                    self.assertTrue(self.main()["stale_limit"])
                    self.applied(cut)
        self.pick(0, 1)
        self.applied(22)
        self.pick(0, 1, expert=0)
        self.assertFalse(self.main()["stale_limit"])

    def test_the_pools_own_pick_shares_layers_too_big_for_the_larger_card(self):
        """300 MiB a layer and 4096 MiB beside them: 20 layers fit the RTX 3080's 10240 MiB, 21 do not.  With no choice
        for the experts, cards picked or not, the pool then shares the layers and refuses nothing; the page and the
        engine say so, and nothing is pending."""
        for picked in (False, True):
            with self.subTest(picked=picked):
                self.doCleanups()
                self.setUp()
                self.sized(300, 4096)
                self.pools[0].update(name="Cut 20", cuts=[20])
                self.save_pools()
                if picked:
                    self.pick(0, 1)
                self.assertEqual([x["why"] for x in self.row(20, 22)], ["needs test"] * 2)
                self.applied(20)
                self.assertEqual(self.runs()[0], [1, 0])
                self.applied(22)
                at = sn.card_cuts(0, 22, self.cards)[0]
                self.assertEqual((self.runs()[0], self.runs()[2][1]), ([0, 1], f"{at},22"))
                self.assertEqual((self.roles(), self.main()["expert_card"]),
                                 ([([0, at], False, False), ([at, 22], True, False)], None))

    def test_main_pc_alone_refuses_the_pools_pick_when_it_is_too_big(self):
        """Alone there is no second PC to share the layers beside, so with no choice for the experts Apply and the estimate
        refuse them, nothing is written or stopped, and the same sizes with Server 2 are shared.  So they do with no card
        picked and a run config on both cards, which Apply keeps."""
        self.sized(300, 4096)
        why = "Main PC's RTX 3080 cannot hold layers 0 to 39 and the head (15.7 GiB needed, 10.0 GiB of VRAM), and the " \
              "other card only holds experts"
        alone = {"rows": [{"pcs": [HERE], "cuts": []}]}
        self.pick(0, 1)
        config = (self.tmp / "main.json").read_text()
        self.assertEqual(self.p.what_if(alone)[1]["estimates"][0]["why"], why)
        self.assertEqual(pool_apply.apply(self.p, "Alone", [HERE], []), ("unchanged", pool_apply.NO_FIT.format(why=why)))
        self.assertEqual({c[1] for c in self.calls} - {"/info", "/ranges", "/fetch"}, set())
        self.assertEqual((self.tmp / "main.json").read_text(), config)
        self.applied(22)
        self.assertNotIn("--peer-device", self.runs()[2])
        cluster = json.loads((self.tmp / "cluster.json").read_text())
        (self.tmp / "cluster.json").write_text(json.dumps({**cluster, "main": {}}))
        self.assertEqual(self.p.what_if(alone)[1]["estimates"][0]["why"], why)
        self.assertEqual(pool_apply.apply(self.p, "Alone", [HERE], []), ("unchanged", pool_apply.NO_FIT.format(why=why)))

    def one_card_alone(self, card: str, size: str) -> None:
        """Main PC alone with 300 MiB a layer is refused, by Apply and the estimate, for the one `card` it would run on."""
        why = f"Main PC's {card} cannot hold layers 0 to 39 and the head (15.7 GiB needed, {size} GiB of VRAM)"
        _, answer = self.p.what_if({"rows": [{"pcs": [HERE], "cuts": []}]})
        self.assertEqual(answer["estimates"][0]["why"], why)
        self.assertEqual(pool_apply.apply(self.p, "Alone", [HERE], []), ("unchanged", pool_apply.NO_FIT.format(why=why)))
        self.assertEqual({c[1] for c in self.calls} - {"/info", "/ranges", "/fetch"}, set())

    def test_main_pc_alone_on_one_ticked_card_is_checked(self):
        self.sized(300, 4096)
        self.pick(0)
        self.one_card_alone("RTX 3070", "8.0")

    def test_main_pc_alone_on_its_run_configs_one_card_is_checked(self):
        """With no card picked Apply keeps the run config's card: the one it names, else CUDA 0's."""
        self.sized(300, 4096)
        self.one_card_alone("RTX 3080", "10.0")
        self.p.written = self.p.config = {**self.p.written, "gpu": [0]}
        (self.tmp / "main.json").write_text(json.dumps(self.p.written))
        self.one_card_alone("RTX 3070", "8.0")

    def test_a_stored_expert_card_that_is_no_card_in_use_lets_the_pool_pick(self):
        """A card that is gone, or a value typed by hand that is no card number."""
        for stored in (5, True, 1.0):
            with self.subTest(stored=stored):
                self.assertIsNone(stage_tune.expert_choice({"expert_card": stored}, [0, 1]))

    def test_a_start_shares_layers_too_big_by_the_facts_it_reads(self):
        """stage_tune.py start on a run config whose facts are for a shorter context: the facts it reads anew decide."""
        self.pick(0, 1)
        new = {**FACTS, "session_layer_bytes": str(300 * 2**20), "vram_keep_main_mib": "4096"}
        cluster = json.loads((self.tmp / "cluster.json").read_text())
        with mock.patch.object(stage_tune, "pool_facts", return_value=(new, {})), \
                mock.patch.object(stage_tune, "apply"), mock.patch.object(stage_tune, "check_main"), \
                mock.patch.object(stage_tune, "check_held"):
            stage_tune.start(cluster, self.tmp, "22", str(self.tmp / "main.json"), self.tmp / "cluster.json", "Server 2")
        cfg = json.loads((self.tmp / "main.json").read_text())
        self.assertEqual((cfg["pool_facts"], cfg["pool_args"]), (new, cfg["args"]))
        self.assertNotIn("--peer-device", cfg["args"])

    def test_a_named_card_too_small_for_the_layers_is_refused(self):
        """The RTX 3070 cannot hold 21 layers of 300 MiB, nor the RTX 3080 with the RTX 3070 named.  Apply and a draft's
        estimate give the same line, for Main PC alone too, and nothing is stopped or written."""
        self.sized(300, 4096)
        why = "Main PC's {} cannot hold layers 0 to {} and the head ({} GiB needed, {} GiB of VRAM), and the other " \
              "card only holds experts"
        config = (self.tmp / "main.json").read_text()
        for expert, card, gib in ((1, "RTX 3070", "8.0"), (0, "RTX 3080", "10.0")):
            with self.subTest(expert=expert):
                self.pick(0, 1, expert=expert)
                self.assertEqual(pool_apply.apply(self.p, "Cut 21", [HERE, S2], [21]),
                                 ("unchanged", pool_apply.NO_FIT.format(why=why.format(card, 20, "10.2", gib))))
                self.assertEqual(self.row(21)[0]["why"], why.format(card, 20, "10.2", gib))
                self.assertEqual(pool_apply.apply(self.p, "Alone", [HERE], []),
                                 ("unchanged", pool_apply.NO_FIT.format(why=why.format(card, 39, "15.7", gib))))
        self.assertEqual({c[1] for c in self.calls} - {"/info", "/ranges", "/fetch"}, set())
        self.assertEqual((self.tmp / "main.json").read_text(), config)

    def test_shared_layers_are_checked_on_each_card(self):
        """Each card's own part is named; alone, where the larger card runs every layer, that is what is checked."""
        self.pick(0, 1, expert="none")
        at = sn.card_cuts(0, 21, self.cards)[0]
        for beside, line in ((8000, f"Main PC's RTX 3070 cannot hold layers 0 to {at - 1} ("),
                             (7900 - 300 * at, None)):
            self.sized(300, beside)
            why = self.row(21)[0]["why"]
            self.assertEqual((why.startswith(line or "needs test"), "only holds experts" in why), (True, False))
        self.have({**RTX_3070, "vram_mib": 10240, "sms": 1}, RTX_3080)
        self.sized(300, 8192)
        self.assertIn("RTX 3080 cannot hold layers 2 to 20 and the head (", self.row(21)[0]["why"])
        self.have(RTX_3070, RTX_3080)
        self.sized(150, 4400)
        self.assertEqual(self.row(21)[0]["why"], "needs test")
        why = "Main PC's RTX 3080 cannot hold layers 0 to 39 and the head (10.2 GiB needed, 10.0 GiB of VRAM)"
        self.assertEqual(pool_apply.apply(self.p, "Alone", [HERE], []), ("unchanged", pool_apply.NO_FIT.format(why=why)))
        _, answer = self.p.what_if({"rows": [{"pcs": [HERE], "cuts": []}]})
        self.assertEqual(answer["estimates"][0]["why"], why)

    def test_too_few_layers_to_share_are_refused(self):
        """Two layers cannot be cut between two cards: with "none" Apply and the estimate say why."""
        self.facts[S2]["info"]["ram_mib"] = 65536
        self.check()
        self.pools[0].update(name="Cut 2", cuts=[2])
        self.save_pools()
        self.pick(0, 1, expert="none")
        line = pool_apply.FEW_LAYERS.format(pc="Main PC")
        self.assertEqual(pool_apply.apply(self.p, "Cut 2", [HERE, S2], [2]), ("unchanged", line))
        self.assertEqual(self.row(2)[0]["why"], line)

    def test_figures_of_two_card_roles_are_kept_apart(self):
        """Experts on the larger card and shared layers run the same cards in the same order: their keys and their
        benchmark rows differ, by the card that only holds experts."""
        said = []
        for expert in (1, "none"):
            self.pick(0, 1, expert=expert)
            self.applied(22)
            g = self.p.gather()
            row = pool_bench.made(self.p, g, "Cut 22", g["serving"], None, False, 0, {"result": "ok"}, [])
            key = self.p.key(HERE, "main")
            said.append((key["cards"], key.get("expert_card"), row["cards"][HERE], row.get("expert_card")))
            self.assertNotIn("expert_card", self.p.key(S2, "worker"))
        self.assertEqual(said, [([0, 1], 1, [0, 1], 1), ([0, 1], None, [0, 1], None)])

    def test_flash_next_has_no_expert_card(self):
        """The stored choice is kept and shown nowhere for an engine that cannot keep a card for experts."""
        self.applied(22)
        self.pick(0, 1, expert=1)
        self.p.config = {**self.p.config, "exe": "strata"}
        self.assertNotIn("expert_card", self.main())
        self.assertFalse(any("experts" in c for c in self.main()["cards"]))
        self.assertNotIn("expert_card", self.p.key(HERE, "main"))
        self.assertIsNone(stage_tune.tier_cards(self.p.config, {"expert_card": 1}, self.cards, [0, 1]))

    def test_a_card_tick_renews_a_drafts_estimate(self):
        """The RTX 3080, named by the other card's choice, cannot hold these layers alone: the draft says so until the
        RTX 3070 is unticked."""
        self.sized(300, 4096)
        said = []
        for cards, expert in (((0, 1), 0), ((1,), None)):
            self.pick(*cards, expert=expert)
            self.p.make_estimates(self.p.gather())
            draft = next(x for x in self.p.view()["pools"] if x["name"] == "Cut 21")
            said.append("cannot hold" in draft["estimate"]["why"])
        self.assertEqual(said, [True, False])

    def test_the_facts_say_what_the_engine_keeps_on_the_main_card(self):
        """Only for a model without a pack, and never in the planner's own text."""
        sizes = {"session_base_bytes": "0", "session_layer_bytes": "2", "kv_host_layer": "0",
                 "vram_keep_main_mib": "1658"}
        for own, kept in (({"layers": 40, "rows": ROWS}, "1658"), ({"layers": 48}, None)):
            with mock.patch.object(stage_tune, "model_facts", return_value=own), \
                    mock.patch.object(stage_tune, "engine_facts", return_value=sizes):
                got = stage_tune.pool_facts({"args": [], "exe": "nc"})[0]
            self.assertEqual(got.get("vram_keep_main_mib"), kept)
            self.assertNotIn("vram_keep", pool_estimate.facts_text(got, [], {}, {}))

    def test_the_fastest_test_tries_the_larger_card_alone(self):
        """Also when the cards come in the order they run, the larger first (`held`)."""
        pick = {"pcs": [HERE, S2], "cuts": [22]}
        for held in (None, {HERE: [1, 0]}):
            self.assertEqual(pool_fastest.flips(self.p, self.p.gather(), pick, held)[0],
                             [{**pick, "cards": {HERE: [1]}}])


class SwitchTest(Nemochonk):
    """The server started on the other model's run config, its members still named with the files of the one before."""

    def setUp(self):
        self.covers = stage_ship.covers
        super().setUp()

    def test_a_first_layout_copies_the_new_models_layers_and_starts_them(self):
        """Main PC alone on NemoChonk; Server 2 holds only Flash Next, which its cluster entry names."""
        gguf(self.tmp / "m.gguf", {"general.architecture": "nemochonk", "nemochonk.block_count": 40},
             [(f"blk.{b}.ffn_{part}_exps.weight", [32, 4, 512], 39) for b in EXPERT_BLOCKS for part in ("up", "down")])
        cfg = {k: v for k, v in self.cfg.items() if k not in pool_apply.POOL_KEYS}
        cfg["args"] = cfg["pool_args"] = pool_apply.without(self.args, pool.LAYOUT)
        (self.tmp / "main.json").write_text(json.dumps(cfg))
        (self.tmp / "nodes.json").unlink()
        self.agents.ports["Server 2"] = {}
        self.engine.spawn = ("strata-nemochonk", cfg["args"], *self.engine.spawn[2:])
        self.p = pool.Pool(self.svc, self.tmp / "cluster.json", FACTS, None, cfg, copy.deepcopy(cfg), self.tmp / "main.json")
        self.svc.pool, self.p.waited = self.p, True
        self.pools = [{"name": "Cut 23", "model": "m", "pcs": [HERE, S2], "cuts": [23], "path": "chain"}]
        self.save_pools()
        self.agents.say["Server 2", "/ranges"] = {"ok": True, "recorded": False, "size": None}
        sent = []

        def send(job, stop_when):
            sent.extend(it.rel for it in job["items"])
            self.agents.say["Server 2", "/ranges"] = {"ok": True, "recorded": False,
                                                      "size": (self.tmp / "m.gguf").stat().st_size}
        with mock.patch.object(stage_ship, "covers", self.covers), mock.patch.object(pool_copy, "send", send):
            self.assertEqual(pool_apply.apply(self.p, "Cut 23", [HERE, S2], [23]), ("applied", "Cut 23 serves now."))
        self.assertEqual(sent, [f"models/{self.tmp.name}/m.gguf"])
        self.assertEqual([(c[2]["begin"], c[2]["model"]) for c in self.calls if c[1] == "/start"], [(23, self.model)])

    def test_a_main_that_holds_only_a_part_of_the_model_is_refused(self):
        """Main PC was sent blocks 0 to 22 as a member once: a layout that needs another block of it is refused before
        anything starts or is copied, and without the record its file is whole."""
        path = self.tmp / "m.gguf"
        write_gguf(path, tuple(f"blk.{b}.a" for b in range(40)),
                   {"general.architecture": "nemochonk", "nemochonk.block_count": 40})
        side = Path(f"{path}.ranges.json")
        side.write_text(json.dumps({"fp": None, "ranges": stage_ship.gguf_items(self.tmp, 0, 23)[0].ranges}))
        self.agents.say["Server 2", "/ranges"] = {"ok": True, "recorded": False, "size": None}
        self.pools = [{"name": "Own", "model": "m", "pcs": [HERE, S2], "cuts": [24], "path": "chain"},
                      {"name": "Alone", "model": "m", "pcs": [HERE], "cuts": [], "path": "chain"}]
        self.save_pools()
        with mock.patch.object(stage_ship, "covers", self.covers):
            for x in self.pools:
                with self.subTest(pool=x["name"]):
                    result, line = pool_apply.apply(self.p, x["name"], x["pcs"], x["cuts"])
                    self.assertEqual(result, "unchanged")
                    self.assertIn("The main PC holds only a part of m.gguf", line)
            serving = {**self.pools[0], "cuts": [23]}
            line, _ = pool_apply.refusal(self.p, self.p.gather(), serving, serves_ok=True)
            self.assertIn("The main PC holds only a part of m.gguf", line)
            self.assertEqual({c[1] for c in self.calls} - {"/info", "/ranges", "/fetch"}, set())
            side.unlink()
            line, plan = pool_apply.refusal(self.p, self.p.gather(), serving, serves_ok=True)
            self.assertEqual((line, len(plan["copies"])), (None, 1))

    def test_the_page_shows_the_layers_held_of_the_model_that_serves(self):
        """Server 2's entry names another file, or the same name with a pack: its copy of the serving model is looked for
        under this PC's names, where an apply copies it."""
        gguf(self.tmp / "m.gguf", {"general.architecture": "nemochonk", "nemochonk.block_count": 40},
             [(f"blk.{b}.ffn_up_exps.weight", [32, 4, 512], 39) for b in range(40)])
        self.p.read_shards(self.p.model_file())
        g, asked = self.p.gather(), []

        def call(node, path, *a, **kw):
            asked.append(path)
            return {"ok": True, "recorded": False, "size": (self.tmp / "m.gguf").stat().st_size}
        for native in ("flash-next.gguf", "m.gguf"):
            with self.subTest(native=native), mock.patch.object(self.agents, "call", call):
                spec = {**g["pcs"][1][2], "model": {**MODEL, "native": native}}
                self.assertEqual(self.p.holds_of(S2, spec, g), [[0, 39]])
                self.assertEqual(asked.pop(), f"/ranges?path=models/{self.tmp.name}/m.gguf")


class SwitchBackTest(Setup):
    def test_flash_next_replaces_the_nemochonk_files_an_entry_names(self):
        cluster = json.loads((self.tmp / "cluster.json").read_text())
        cluster["nodes"][0]["model"] = {"dir": "nc", "native": "NemoChonk-x.gguf"}
        (self.tmp / "cluster.json").write_text(json.dumps(cluster))
        line, plan = pool_apply.refusal(self.p, self.p.gather(), self.named("Pool B"))
        self.assertEqual((line, plan["reqs"][0]["model"]), (None, {**MODEL, "dir": self.tmp.name}))


class BenchTest(Nemochonk):
    def test_the_benchmark_says_which_requests_are_code(self):
        """Nothing is drafted, so prose and code answers look the same; the prompts have the model's own sizes, and a
        24K context holds its 30K prompt."""
        self.engine.max_context = 24576
        Requests(self.svc)
        self.p.bench_state = {}
        times = {8: (2, 0, 0, 40.0, 22, 30.0), 400: (300, 0, 0, 6000.0, 25, 40.0), 500: (500, 0, 0, 12500.0, 37, 40.0),
                 200: (100, 0, 0, 2000.0, 33, 390.0), 32: (9, 0, 0, 200.0, 2766, 3600.0)}
        run = types.SimpleNamespace(cancel=threading.Event(), request=None)
        self.assertTrue(pool_bench.long_ok(self.p, [], HERE))
        with mock.patch.dict("serve.test_pool_bench.TIMES", times):
            got = pool_bench.measure(self.p, run, False)
        self.assertEqual(got["measured"], {"prose_tok_s": 50.0, "code_tok_s": 40.0, "first_token_s": 0.39,
                                           "prompt_4k_s": 3.6, "prompt_30k_s": None})
