"""The pool with a NemoChonk model on its GGUF file (serve/pool.py, pool_apply.py, pool_bench.py): 40 blocks of which 28
route experts, no pack, one token a window, with stand-in agents, engine and planner (no hardware)."""
from __future__ import annotations

import copy
import json
import subprocess
import threading
import types
from pathlib import Path
from unittest import mock

from serve.test_pool import gguf
from serve.test_pool_apply import ARGS, HERE, S2, Setup
from serve.test_pool_bench import Requests
from serve import pool, pool_apply, pool_bench
import pool_estimate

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
    """The server of the apply tests with a NemoChonk model: Main PC (64 GiB of RAM) and Server 2 (32 GiB) at cut 23."""

    def setUp(self):
        real = pool.probed
        super().setUp()
        args = ["23" if x == "30" else x for x in ARGS]
        self.facts[S2]["info"]["ram_mib"] = 32768
        self.check()
        self.cfg.update(exe="strata-nemochonk", args=args, pool_args=args, pool_cuts=[23], pool_facts=FACTS)
        self.old[0]["begin"] = self.agents.ports["Server 2"]["7841"]["begin"] = 23
        for name, data in (("main.json", self.cfg), ("nodes.json", self.old)):
            (self.tmp / name).write_text(json.dumps(data))
        self.engine.spawn = ("strata-nemochonk", args, *self.engine.spawn[2:])
        self.p = pool.Pool(self.svc, self.tmp / "cluster.json", FACTS, [23], self.cfg, copy.deepcopy(self.cfg),
                           self.tmp / "main.json")
        self.svc.pool, self.p.waited = self.p, True
        for patch in (mock.patch.object(pool, "probed", real),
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


class ApplyTest(Nemochonk):
    def test_the_cut_moves_from_23_to_21_and_back_and_12_is_refused(self):
        """The run config still names a pack here: stage_tune.model_files needs one until it takes a plain GGUF."""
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
        self.assertFalse(next(x for x in self.p.view()["pcs"] if x["id"] == HERE)["drive_read"])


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
