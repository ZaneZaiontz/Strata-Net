"""Tests for the planner's facts and the estimate built on them (tools/pool_estimate.py).  The planner is a stand-in
here, except in RelayNightTest, which runs the real one named by STRATA_PLAN_EXE (a `strata` that knows split_uplink)
and is skipped without it.

    python -m unittest tools.test_pool_estimate
"""
from __future__ import annotations

import json
import os
import re
import statistics
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import pool_estimate as pp  # noqa: E402

S1, S2, P3, P4 = "9f2c41d07a3be118", "40c1e2aa90b7d355", "c3d5e7f9a1b2c4d6", "5e8a0b3c7d1f9246"
NAMES = {S1: "Server 1", S2: "Server 2", P3: "PC 3", P4: "PC 4"}
NOW = 1764201600
MODEL = {"layers": 48, "experts": 512, "profile": "/p/expert-profile.bin", "slot_bytes": 1, "layer_arena_bytes": 1,
         "session_layer_bytes": 1, "miss_ms": 76}
MEASURED = {"pcs": {p: {"role": "main" if p == S1 else "worker", "layers": 30, "rows_ms": [12.0, 0.0],
                        "rows": [1.0, 6.0], "pf_layer_ms": 10.0} for p in NAMES}}


def link(a: str, b: str, kind: str = "lan", rtt: float = 0.4, mbit=(940.0, 940.0), at: int = NOW) -> dict:
    return {"a": a, "b": b, "at": at, "kind": kind, "region": None,
            "rtt_ms": {"median": rtt, "p90": rtt * 2, "loss": 0.0, "n": 20},
            "mbit": {"1": [9.0, 9.0], "32": list(mbit)}, "bursts": [[25000, 0.9, 0.9]], "both_mbit": [5.0, 6.0]}


def results(*links: dict) -> dict:
    return {"v": 1, "links": list(links),
            "pcs": {p: {"name": n, "at": NOW, "info": {"gpus": [{"name": "RTX 3080", "vram_mib": 10240}],
                                                       "ram_mib": 63488}} for p, n in NAMES.items()}}


class FactsTextTest(unittest.TestCase):
    MODEL = {"layers": 48, "row_bytes": 25608, "miss_ms": 76, "calib": "windows=384 seen=30"}
    PCS = [{"name": "main", "vram_room": 5, "layer_ms": 0.5}, {"name": "worker", "vram_room": 6, "layer_ms": 0.4}]
    LINKS = {"main": {"up_mbit": 22, "down_mbit": 22, "delay": "worker:10.50"}, "worker": {"up_mbit": 21}}

    def test_model_then_calib_then_nodes_with_their_links(self):
        self.assertEqual(pp.facts_text(self.MODEL, self.PCS, self.LINKS, {}),
                         "layers=48\nrow_bytes=25608\nmiss_ms=76\ncalib windows=384 seen=30\n"
                         "node=main vram_room=5 layer_ms=0.5 up_mbit=22 down_mbit=22 delay=worker:10.50\n"
                         "node=worker vram_room=6 layer_ms=0.4 up_mbit=21\n")

    def test_rows_that_are_not_whole_go_in_as_one_larger_row(self):
        text = pp.facts_text(self.MODEL, self.PCS, {}, {"window_tokens": 1.846, "window_rows": 2.319})
        self.assertIn("row_bytes=59385\n", text)
        self.assertIn("window_tokens=1.846\nwindow_rows=1\n", text)
        text = pp.facts_text({"layers": 48}, self.PCS, {}, {"window_tokens": 2.0, "window_rows": 3})
        self.assertIn("window_rows=3\n", text)
        self.assertNotIn("row_bytes", text)
        self.assertIn("row_bytes=102432\n", pp.facts_text({"layers": 48}, self.PCS, {},
                                                         {"window_tokens": 1.0, "window_rows": 2.0000001}))

    def test_names_with_spaces_are_written_with_underscores(self):
        hops = [{"from": "Server 1", "to": "Server 2", "up_mb_s": 117.5, "down_mb_s": 117.5, "rtt_ms": [0.22]}]
        pcs = [{"name": "Server 1", "layer_ms": 0.5}, {"name": "Server 2", "layer_ms": 0.4}]
        text = pp.facts_text({"layers": 48}, pcs, pp.link_facts(hops), {})
        self.assertIn("node=Server_1 layer_ms=0.5 up_mbit=940 down_mbit=940 delay=Server_2:0.11\n", text)
        self.assertIn("node=Server_2 layer_ms=0.4 ", text)
        self.assertTrue(all("=" in w for line in text.splitlines() for w in line.split()))
        with self.assertRaisesRegex(ValueError, "both be named Server_2"):
            pp.facts_text({"layers": 48}, [pcs[1], {"name": "Server_2", "layer_ms": 0.4}], {}, {})

    def test_only_the_planners_name_characters_are_kept(self):
        self.assertEqual(pp.facts_name("PC 3/ü:x,y=z"), "PC_3___x_y_z")
        self.assertEqual(pp.facts_name("Server-1.home_2"), "Server-1.home_2")
        with self.assertRaisesRegex(ValueError, "no name"):
            pp.facts_text({"layers": 48}, [{"name": "", "layer_ms": 0.4}], {}, {})

    def test_ring_and_split_uplink(self):
        text = pp.facts_text({"layers": 48}, self.PCS, {}, {}, path="ring", split_uplink=1)
        self.assertTrue(text.startswith("layers=48\nring=1\nsplit_uplink=1\nnode=main "))
        self.assertNotIn("ring", pp.facts_text({"layers": 48}, self.PCS, {}, {}))


class NoPackTest(unittest.TestCase):
    """A model without a pack (NemoChonk on a GGUF file), its facts from a stand-in engine's --plan-sizes."""
    OUT = ("layers=4\nexperts=512\nslot_bytes=0,256,0,512\nlayer_arena_bytes=0,131072,0,262144\nrow_bytes=36864\n"
           "prompt_row_bytes=36864\ndrafter_rows=0\nsession_base_bytes=5\nsession_layer_bytes=1\nkv_host_layer=0\n"
           "vram_keep_main_mib=1\nvram_keep_node_mib=1\n")

    def facts(self, *args: str, out: str = OUT) -> dict:
        args = ["--native", "m.gguf", "--prefill", "1024", *args]
        done = subprocess.CompletedProcess([], 0, out, "")
        head = mock.Mock(metadata={"general.architecture": "nemochonk"})
        with mock.patch.object(pp.subprocess, "run", return_value=done) as run, \
                mock.patch("gguf_reader.GGUFFile", return_value=head) as read:
            got = pp.model_facts(args, {"exe": "nc", "args": args, "cwd": "/srv"})
        self.assertEqual(run.call_args.args[0], ["nc", "--serve", *args, "--plan-sizes"])
        self.assertEqual(read.call_args.args[0], Path("/srv", "m.gguf"))
        return got

    def test_the_engine_gives_the_facts(self):
        rows = {"row_bytes": 36864, "prompt_row_bytes": 36864}
        got = self.facts()
        self.assertEqual(got, {"layers": 4, "experts": 512, "slot_bytes": "0,256,0,512",
                               "layer_arena_bytes": "0,131072,0,262144", **rows, "drafter_rows": 0, "rows": rows,
                               "window_tokens": 1, "window_rows": 1, "prompt_chunk": 1024,
                               "requests": pp.FAMILY_REQUESTS["nemochonk"]})
        self.assertEqual(self.facts("--lookup", "0", "--mtp", "0"), got)
        self.assertEqual(got.keys() - self.facts("--lookup", "3").keys(), {"window_tokens", "window_rows"})
        for flag in ("--mtp-gguf", "--mtp-dir"):
            self.assertNotIn("window_rows", self.facts(flag, "mtp"))
        self.assertEqual(pp.row_facts({"STRATA_REMOTE_ROWS": "bf16"}, got),
                         {"row_bytes": 18432, "prompt_row_bytes": 18432, "drafter_row_bytes": 18432})
        text = pp.facts_text(got, [], {}, {})
        self.assertIn("window_rows=1\n", text)
        self.assertNotRegex(text, "(?m)^(rows|requests)=")
        text = pp.facts_text(self.facts("--lookup", "3"), [], {}, {})
        self.assertIn("window_tokens=1\nwindow_rows=1\n", text)

    def test_a_question_without_a_server_gets_the_run_configs_libraries(self):
        cfg = {"args": [], "env": {"NC": "1"}, "lib_dirs": ["/nc/lib"]}
        with mock.patch.object(pp.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "a=1\n", "")) as run:
            pp.plan_sizes("nc", cfg, {"a"})
            pp.plan_split(pp.Program("nc", pp.engine_env(cfg)), "facts.txt")
            pp.plan_split("nc", "facts.txt")
        *given, plain = [c.kwargs["env"] for c in run.call_args_list]
        for env in given:
            path = env["PATH" if os.name == "nt" else "LD_LIBRARY_PATH"]
            self.assertEqual((env["NC"], path.split(os.pathsep)[0]), ("1", "/nc/lib"))
        self.assertIsNone(plain)

    def test_the_cache_bytes_a_token_are_read_when_the_engine_prints_them(self):
        """They are for the page's memory bars, so the planner does not get them."""
        got = self.facts(out=self.OUT + "cache_token_bytes=0,1280,0,1280\n")
        self.assertEqual(got["cache_token_bytes"], "0,1280,0,1280")
        self.assertNotIn("cache_token_bytes", pp.facts_text(got, [], {}, {}))
        self.assertNotIn("cache_token_bytes", self.facts())

    def test_an_engine_that_leaves_a_size_out_is_refused(self):
        with self.assertRaisesRegex(SystemExit, "--plan-sizes failed"):
            self.facts(out=self.OUT.replace("drafter_rows=0\n", ""))
        with self.assertRaisesRegex(SystemExit, "names no --pack"):
            pp.model_facts(["--native", "m.gguf"])


class CountsTest(unittest.TestCase):
    def test_tokens_and_rows_per_window(self):
        self.assertEqual(pp.counts({"predicted_n": 300, "draft_n": 250, "draft_n_accepted": 150}),
                         {"window_tokens": 2.0, "window_rows": 1 + 250 / 150})
        self.assertEqual(pp.counts({"predicted_n": 40, "draft_n": 0, "draft_n_accepted": 0}),
                         {"window_tokens": 1.0, "window_rows": 1.0})

    def test_none_without_the_counters(self):
        self.assertIsNone(pp.counts({"predicted_n": 300}))
        self.assertIsNone(pp.counts({"predicted_n": 0, "draft_n": 0, "draft_n_accepted": 0}))
        self.assertIsNone(pp.counts({"predicted_n": 5, "draft_n": 9, "draft_n_accepted": 5}))


class EstimateTest(unittest.TestCase):
    """estimate() against a stand-in planner: 10 ms a window per layer_ms unit on each PC, 4 ms a crossing pair, a
    prompt of 1 ms a token per PC (1.5 with split_uplink), and "does not fit" for a PC with ram_room=1.  Asked to
    search (first_min given) it keeps the first and the last PC and cuts `over` layers past first_min."""

    def setUp(self):
        self.facts, self.over = [], 1
        patcher = mock.patch.object(pp.subprocess, "run", side_effect=self.planner)
        patcher.start()
        self.addCleanup(patcher.stop)

    def planner(self, cmd, **kw):
        text = Path(cmd[2]).read_text(encoding="utf-8")
        self.facts.append(text)
        model, nodes = {}, []
        for line in text.splitlines():
            if line.startswith("node="):
                nodes.append(dict(w.split("=", 1) for w in line.split()))
            else:
                model.update([line.split("=", 1)])
        if any(n.get("ram_room") == "1" for n in nodes):
            return subprocess.CompletedProcess(cmd, 3, '{"ok":false,"why":"Server 1\'s RAM cannot hold it"}\n', "")
        if "first_min" in model:
            nodes = [nodes[0], nodes[-1]]
        ms = [10.0 * float(n["layer_ms"]) for n in nodes]
        window, n = sum(ms) + 4.0 * (len(nodes) - 1), float(model.get("window_tokens", 1))
        answer = {"ok": True, "at": [int(model["first_min"]) + self.over] if "first_min" in model else [],
                  "nodes": [{"name": x["node"], "ms": m} for x, m in zip(nodes, ms)], "window_ms": window,
                  "decode_tok_s": n * 1000 / window, "inputs": {"window_tokens": n},
                  "prompt_ms": int(model["prompt_tokens"]) * len(nodes) * (1.5 if "split_uplink" in model else 1.0)}
        return subprocess.CompletedProcess(cmd, 0, json.dumps(answer) + "\n", "")

    def estimate(self, *links, pcs=(S1, S2), measured=MEASURED, cuts=(30,), current=None) -> dict:
        return pp.estimate("strata", MODEL, {"pcs": list(pcs), "cuts": None if cuts is None else list(cuts),
                                             "path": "chain"}, results(*links), measured, NOW, current)

    def test_a_lan_pair_has_no_range_and_names_its_inputs(self):
        e = self.estimate(link(S1, S2))
        n = pp.REFERENCE_COUNTS["prose"]["window_tokens"]
        self.assertEqual(e["prose_tok_s"], [round(n * 1000 / 12, 2)] * 2)
        self.assertEqual(e["first_token_s"], [0.1, 0.1])
        self.assertEqual(e["prompt_30k_s"], [60.39, 60.39])
        self.assertEqual((e["ok"], e["why"], e["band"], e["untested"]), (True, None, "lan", []))
        self.assertEqual(e["working"], [{"part": "gpu", "pc": S1, "ms": round(4 / n, 2), "source": "measured"},
                                        {"part": "gpu", "pc": S2, "ms": round(4 / n, 2), "source": "measured"},
                                        {"part": "network", "pc": None, "ms": round(4 / n, 2), "source": "measured"},
                                        {"part": "drive", "pc": None, "ms": 0.0, "source": "assumed"}])
        self.assertEqual(len(self.facts), 4)
        for want in ("at=30\n", "miss_ms=76\n", "hop_overhead_ms=0\n", "prompt_tokens=50\n", "prompt_tokens=3804\n",
                     "prompt_tokens=30137\n", "answer_tokens=300\n", f"window_tokens={n}\n", f"delay={S2}:0.20",
                     "up_mbit=940", "ram_room=66571993088", "pf_layer_ms=10.0", "layer_ms=0.4",
                     f"\nlink={S1}:{S2} up_mbit=940 down_mbit=940 delay=0.20 lan=1\n"):
            self.assertTrue(any(want in f for f in self.facts), want)
        self.assertFalse(any("profile" in f or "both" in f or "burst" in f or "split_uplink" in f for f in self.facts))

    def test_a_main_on_several_cards_adds_its_first_chunk_wait_once(self):
        """A main whose last card waits 100 + 0.25·T ms for a prompt's first chunk of T tokens (at most the 2944-token
        chunk, or the pool's PROMPT_CHUNK without a numeric --prefill) has that added once to each prompt figure; a
        main without it is as before."""
        plain = self.estimate(link(S1, S2))
        main = {**MEASURED["pcs"][S1], "prompt_first_ms": [100.0, 0.25]}
        measured = {**MEASURED, "pcs": {**MEASURED["pcs"], S1: main}}
        with mock.patch.dict(MODEL, {"prompt_chunk": 2944}):
            both = self.estimate(link(S1, S2), measured=measured)
        for key, tokens in (("first_token_s", 50), ("prompt_4k_s", 2944), ("prompt_30k_s", 2944)):
            self.assertAlmostEqual(both[key][0] - plain[key][0], (100 + 0.25 * tokens) / 1000, delta=0.006)
        without = self.estimate(link(S1, S2), measured=measured)
        self.assertAlmostEqual(without["prompt_30k_s"][0] - plain["prompt_30k_s"][0],
                               (100 + 0.25 * pp.PROMPT_CHUNK) / 1000, delta=0.006)

    def test_measured_counts_and_rooms_win(self):
        measured = {"counts": {"prose": {"window_tokens": 2.0, "window_rows": 3}},
                    "pcs": {**MEASURED["pcs"], S1: {**MEASURED["pcs"][S1], "ram_room": 5, "model": "x"}}}
        self.estimate(link(S1, S2), measured=measured)
        self.assertIn("window_tokens=2.0\nwindow_rows=3\n", self.facts[0])
        self.assertIn(f"window_tokens={pp.REFERENCE_COUNTS['code']['window_tokens']}\n", self.facts[3])
        self.assertIn(f"node={S1} vram_room=10737418240 ram_room=5 pf_layer_ms=10.0 layer_ms=0.4", self.facts[0])

    def test_a_model_that_drafts_nothing_counts_one_token_a_window(self):
        """Prose and code read the same, the prompts have the model's own sizes, and measured counts still win."""
        own = {"window_tokens": 1, "window_rows": 1, "requests": pp.FAMILY_REQUESTS["nemochonk"]}
        with mock.patch.dict(MODEL, own):
            e = self.estimate(link(S1, S2))
            self.estimate(link(S1, S2), measured={**MEASURED, "counts": {"code": {"window_tokens": 2.0,
                                                                                 "window_rows": 3}}})
        self.assertEqual((e["prose_tok_s"], e["code_tok_s"]), ([83.33, 83.33], [83.33, 83.33]))
        self.assertFalse({"prose counts", "code counts"} & set(e["assumed"]))
        self.assertEqual([re.search(r"prompt_tokens=(\d+)", x)[1] for x in self.facts[:4]],
                         ["33", "2766", "21512", "2766"])
        self.assertTrue(all("window_tokens=1\nwindow_rows=1\n" in x for x in self.facts[:4]))
        self.assertIn("window_tokens=2.0\n", self.facts[7])

    def test_a_model_without_a_pack_that_drafts_counts_one_token_a_window_until_measured(self):
        """Until then its figures are those without drafting, and "assumed" names them.  A measured kind has its own."""
        with mock.patch.dict(MODEL, {"rows": {"row_bytes": 36864, "prompt_row_bytes": 36864}}):
            before = self.estimate(link(S1, S2))
            after = self.estimate(link(S1, S2), measured={**MEASURED, "counts": {"code": {"window_tokens": 2.0,
                                                                                         "window_rows": 3}}})
        self.assertEqual((before["prose_tok_s"], before["code_tok_s"]), ([83.33, 83.33], [83.33, 83.33]))
        self.assertEqual((after["prose_tok_s"], after["code_tok_s"]), ([83.33, 83.33], [166.67, 166.67]))
        self.assertEqual([[x for x in e["assumed"] if "counts" in x] for e in (before, after)],
                         [["prose counts", "code counts"], ["prose counts"]])

    def test_a_relayed_pair_is_a_range_from_the_planner_up(self):
        e = self.estimate(link(S1, S2, "relayed", 21.0, (22.0, 22.0)))
        t = pp.REFERENCE_COUNTS["prose"]["window_tokens"] * 1000 / 12
        self.assertEqual((e["band"], e["prose_tok_s"]), ("relayed", [round(t, 2), round(t * 1.5, 2)]))
        self.assertEqual(e["prompt_4k_s"], [round(7.608 * 0.95 + 0.115, 2), round(7.608 * 1.35 + 0.115, 2)])
        self.assertIn(f"delay={S2}:10.50", self.facts[0])

    def test_three_pcs_off_the_lan_run_both_uplink_splits(self):
        e = self.estimate(link(S1, S2, "direct", 30.0, (300.0, 300.0)), link(S2, P3, "lan"), pcs=(S1, S2, P3),
                          cuts=(16, 32))
        self.assertEqual((e["band"], len(self.facts)), ("direct", 8))
        self.assertEqual(e["prompt_4k_s"], [11.53, 17.23])
        self.assertEqual(e["code_tok_s"][0], e["code_tok_s"][1])
        self.assertEqual(sum("split_uplink=1" in f for f in self.facts), 4)
        e = self.estimate(link(S1, S2, "relayed", 30.0, (30.0, 30.0)), link(S2, P3, "lan"), pcs=(S1, S2, P3),
                          cuts=(16, 32))
        self.assertEqual(e["prompt_4k_s"], [round(11.412 * 0.95 + 0.115, 2), round(17.118 * 1.35 + 0.115, 2)])
        e = self.estimate(link(S1, S2), link(S2, P3), pcs=(S1, S2, P3), cuts=(16, 32))
        self.assertEqual(e["prompt_4k_s"], [11.53, 11.53])

    def test_no_gpu_time_or_no_link_numbers_is_needs_test(self):
        for s2 in ({"role": "worker", "layers": 18, "pf_layer_ms": 10.0}, {**MEASURED["pcs"][S2], "role": "main"}):
            e = self.estimate(link(S1, S2), measured={"pcs": {S1: MEASURED["pcs"][S1], S2: s2}})
            self.assertEqual((e["ok"], e["why"], e["prose_tok_s"], e["untested"]), (False, "needs test", None, [S2]))
        e = self.estimate(link(S1, P3))
        self.assertEqual((e["ok"], e["why"], e["untested"]), (False, "needs test", [f"{S1}-{S2}"]))
        e = self.estimate({"a": S2, "b": S1, "at": NOW, "error": "refused"})
        self.assertEqual((e["ok"], e["untested"]), (False, [f"{S2}-{S1}"]))
        e = self.estimate(link(S1, S2, mbit=(None, None)) | {"mbit": {"1": [None, None]}})
        self.assertEqual(e["why"], "needs test")
        self.assertEqual(self.facts, [])

    def test_a_link_measured_one_way_is_used_both_ways(self):
        e = self.estimate(link(S2, S1, mbit=(None, 22.0)))
        self.assertEqual((e["ok"], e["untested"]), (True, [f"{S2}-{S1}"]))
        self.assertIn(f"node={S1} vram_room=10737418240 ram_room=66571993088 pf_layer_ms=10.0 layer_ms=0.4 "
                      f"up_mbit=22 down_mbit=22 delay={S2}:0.20", self.facts[0])
        self.estimate(link(S1, S2) | {"mbit": {"1": [9.0, 9.0], "8": [12.0, 13.0], "32": [None, None]}})
        self.assertIn("up_mbit=12 down_mbit=13", self.facts[-1])

    def test_a_link_or_pc_that_needs_a_test_is_used_and_listed(self):
        e = self.estimate(link(S1, S2, at=NOW - 8 * 86400))
        self.assertEqual((e["ok"], e["untested"]), (True, [f"{S1}-{S2}"]))
        self.assertEqual(e["working"][2]["source"], "assumed")
        e = self.estimate(link(S1, S2), current={f"{S1}-{S2}": {"kind": "relayed"}, S2: {"gpus": []}})
        self.assertEqual((e["ok"], e["untested"]), (True, [S2, f"{S1}-{S2}"]))

    def test_what_does_not_fit_says_the_planners_reason(self):
        measured = {"pcs": {**MEASURED["pcs"], S1: {**MEASURED["pcs"][S1], "ram_room": 1}}}
        e = self.estimate(link(S1, S2), measured=measured)
        self.assertEqual((e["ok"], e["why"], e["band"]), (False, "Server 1's RAM cannot hold it", "lan"))

    def test_each_kind_from_the_row_model_and_what_is_assumed(self):
        main = {"role": "main", "layers": 30, "rows_ms": [0.0, 7.5], "rows": [2.0, 4.0], "pf_layer_ms": 10.0,
                "long_prompts": True, "short_reads": True}
        worker = {"role": "worker", "layers": 18, "rows_ms": [3.6, 0.9], "rows": [1.0, 6.0], "pf_layer_ms": 10.0,
                  "long_prompts": True}
        measured = {"counts": {"prose": {"window_tokens": 2.0, "window_rows": 3.0}}, "pcs": {S1: main, S2: worker}}
        e = self.estimate(link(S1, S2), measured=measured)
        self.assertEqual((e["prose_tok_s"], e["assumed"]), ([133.33, 133.33], ["code counts", "rows"]))
        self.assertIn(f"node={S1} vram_room=10737418240 ram_room=66571993088 pf_layer_ms=10.0 layer_ms=0.75 ",
                      self.facts[0])
        self.assertIn(f"node={S2} vram_room=10737418240 ram_room=66571993088 pf_layer_ms=10.0 layer_ms=0.35 ",
                      self.facts[0])
        self.assertIn("layer_ms=1.19475 ", self.facts[3])
        self.assertIn("layer_ms=0.43895 ", self.facts[3])
        for empty in (None, {}):
            measured["counts"]["code"] = empty
            self.assertEqual(self.estimate(link(S1, S2), measured=measured)["assumed"], ["code counts", "rows"])
        measured["counts"]["code"] = {"window_tokens": 3.0, "window_rows": 3.5}
        self.assertEqual(self.estimate(link(S1, S2), measured=measured)["assumed"], [])
        measured["pcs"][S2] = {**worker, "long_prompts": False}
        self.assertEqual(self.estimate(link(S1, S2), measured=measured, cuts=(24,))["assumed"], ["cut", "long prompts"])
        self.assertEqual(self.estimate(pcs=(S1,), cuts=(), measured=measured)["assumed"], ["cut"])

    def test_a_short_prompt_is_read_as_windows(self):
        self.assertIn("first token", self.estimate(link(S1, S2))["assumed"])
        self.facts.clear()
        measured = {"pcs": {**MEASURED["pcs"], S1: {**MEASURED["pcs"][S1], "short_reads": True}}}
        e = self.estimate(link(S1, S2), measured=measured)
        self.assertEqual((e["first_token_s"], len(self.facts)), ([round(9 * 12 / 1000, 2)] * 2, 5))
        self.assertIn("window_tokens=6\nwindow_rows=6\n", self.facts[4])
        self.assertNotIn("first token", e["assumed"])
        e = self.estimate(link(S1, S2, "relayed", 21.0, (22.0, 22.0)), measured=measured)
        self.assertEqual(e["first_token_s"], [round(0.108 / 1.5, 2), 0.11])

    def test_facts_without_miss_ms_get_zero(self):
        pp.estimate("strata", {k: v for k, v in MODEL.items() if k != "miss_ms"},
                    {"pcs": [S1, S2], "cuts": [30], "path": "chain"}, results(link(S1, S2)), MEASURED, NOW)
        self.assertTrue(all("miss_ms=0\nhop_overhead_ms=0\n" in f for f in self.facts))

    def test_one_pc_alone(self):
        e = self.estimate(pcs=(S1,), cuts=())
        self.assertEqual((e["ok"], e["band"], e["untested"]), (True, "solo", []))
        self.assertEqual(e["working"][1], {"part": "network", "pc": None, "ms": 0.0, "source": "assumed"})
        self.assertFalse(any("at=" in f or "up_mbit" in f for f in self.facts))

    def test_the_same_inputs_give_the_same_answer(self):
        a = self.estimate(link(S1, S2, "relayed", 21.0, (22.0, 23.0)), link(S2, P3), pcs=(S1, S2, P3), cuts=(16, 32))
        b = self.estimate(link(S1, S2, "relayed", 21.0, (22.0, 23.0)), link(S2, P3), pcs=(S1, S2, P3), cuts=(16, 32))
        self.assertEqual(json.dumps(a), json.dumps(b))
        self.assertEqual(self.facts[:8], self.facts[8:])

    def test_a_planner_failure_says_so_and_names_no_path(self):
        exe = str(Path("/opt", "user", "strata"))
        for fails in (subprocess.CompletedProcess([], 2, "", f"{exe}: line 3: bad\n"),
                      subprocess.CompletedProcess([], 0, "[1, 2]\n", ""), FileNotFoundError(2, "no such file", exe),
                      subprocess.TimeoutExpired([exe], 60)):
            with mock.patch.object(pp.subprocess, "run", side_effect=[fails]):
                with self.assertRaises(ValueError) as e:
                    pp.run_planner(exe, "layers=48\n")
            self.assertNotIn("user", str(e.exception))
            with mock.patch.object(pp.subprocess, "run", side_effect=[fails]):
                got = self.estimate(link(S1, S2))
            self.assertEqual((got["ok"], got["why"]), (False, "the planner failed"))

    def test_a_rate_under_half_a_mbit_is_not_written_as_zero(self):
        self.assertTrue(self.estimate(link(S1, S2, "direct", 30.0, (0.3, 0.3)))["ok"])
        self.assertIn(f"\nlink={S1}:{S2} up_mbit=0.3 down_mbit=0.3 ", self.facts[0])
        self.assertIn(f"node={S2} vram_room=10737418240 ram_room=66571993088 pf_layer_ms=10.0 layer_ms=0.4 "
                      "down_mbit=0.3 up_mbit=0.3\n", self.facts[0])
        self.assertIsNone(re.search(r"_mbit=0\b(?!\.)", "".join(self.facts)))

    def test_a_reversed_entry_keeps_each_direction(self):
        e = self.estimate(link(S2, S1, mbit=(30.0, 900.0)))
        self.assertTrue(e["ok"])
        self.assertIn(f"node={S1} vram_room=10737418240 ram_room=66571993088 pf_layer_ms=10.0 layer_ms=0.4 "
                      f"up_mbit=900 down_mbit=30 delay={S2}:0.20", self.facts[0])
        self.assertIn(f"node={S2} vram_room=10737418240 ram_room=66571993088 pf_layer_ms=10.0 layer_ms=0.4 "
                      "down_mbit=900 up_mbit=30\n", self.facts[0])

    def test_a_pc_with_no_ram_figure_needs_a_test(self):
        r = results(link(S1, S2))
        del r["pcs"][S2]
        e = pp.estimate("strata", MODEL, {"pcs": [S1, S2], "cuts": [30], "path": "chain"}, r, MEASURED, NOW)
        self.assertEqual((e["ok"], e["why"], e["untested"]), (False, "needs test", [S2]))
        measured = {"pcs": {**MEASURED["pcs"], S2: {**MEASURED["pcs"][S2], "ram_room": 5 << 30}}}
        e = pp.estimate("strata", MODEL, {"pcs": [S1, S2], "cuts": [30], "path": "chain"}, r, measured, NOW)
        self.assertEqual((e["ok"], e["untested"]), (True, [S2]))

    def test_a_link_of_unknown_kind_is_direct_and_listed(self):
        e = self.estimate(link(S1, S2, None))
        self.assertEqual((e["ok"], e["band"], e["untested"]), (True, "direct", [f"{S1}-{S2}"]))
        self.assertEqual(e["prose_tok_s"][0], e["prose_tok_s"][1])
        self.assertIn(" lan=0\n", self.facts[0])

    def test_cuts_must_match_the_pcs(self):
        for pcs, cuts in (((S1, S2), ()), ((S1, S2), (16, 32)), ((S1,), (30,))):
            e = self.estimate(link(S1, S2), pcs=pcs, cuts=cuts)
            self.assertEqual((e["ok"], e["why"]), (False, "cuts do not match the PCs"))
        self.assertEqual(self.facts, [])

    def test_cuts_must_rise_within_the_layers(self):
        for pcs, cuts in (((S1, S2), (0,)), ((S1, S2), (48,)), ((S1, S2, P3), (30, 30)), ((S1, S2, P3), (32, 16)),
                          ((S1, S2), (1,)), ((S1, S2), ("30",)), ((S1, S2), (30.0,))):
            e = self.estimate(link(S1, S2), link(S2, P3), pcs=pcs, cuts=cuts)
            self.assertEqual((e["ok"], e["why"]), (False, "cuts do not match the PCs"))
        e = self.estimate(link(S1, S2), link(S2, S1), pcs=(S1, S2, S1), cuts=(16, 32))
        self.assertEqual((e["ok"], e["why"]), (False, "a PC is in the layout twice"))
        e = self.estimate(pcs=(S1, S1))
        self.assertEqual((e["why"], e["untested"]), ("a PC is in the layout twice", [S1]))
        self.assertEqual(self.facts, [])

    def test_a_best_row_searches_once_then_estimates_the_pick(self):
        """Without at= and with first_min 27 for a main measured at 30, on the prose 4K job, every pair with its link
        line; then the pick (the stand-in drops Server 2) as a layout of its own.  At first_min it says near cut."""
        lan = (link(S1, S2), link(S2, P3), link(S1, P3))
        e = self.estimate(*lan, pcs=(S1, S2, P3), cuts=None)
        self.assertEqual((e["ok"], e["layout"], len(self.facts)), (True, {"pcs": [S1, P3], "cuts": [28]}, 5))
        search = self.facts[0]
        self.assertIn("first_min=27\nprompt_tokens=3804\n", search)
        self.assertNotIn("at=", search)
        self.assertEqual(sum(x.startswith(("node=", "link=")) for x in search.splitlines()), 6)
        self.assertTrue(all("at=28\n" in f and S2 not in f for f in self.facts[1:]))
        self.assertEqual((e["untested"], e["assumed"]), ([], ["prose counts", "code counts", "cut", "first token",
                                                              "long prompts"]))
        self.over = 0
        self.assertEqual(self.estimate(*lan, pcs=(S1, S2, P3), cuts=None)["assumed"][-1], "near cut")

    def test_a_best_row_with_a_pair_missing_its_link_needs_a_test(self):
        e = self.estimate(link(S1, S2), link(S2, P3), pcs=(S1, S2, P3), cuts=None)
        self.assertEqual((e["ok"], e["why"], e["untested"]), (False, "needs test", [f"{S1}-{P3}", "three or more PCs"]))
        e = self.estimate(link(S1, S2), cuts=None, measured={"pcs": {S2: MEASURED["pcs"][S2]}})
        self.assertEqual((e["why"], e["untested"]), ("needs test", [S1]))
        self.assertEqual(self.facts, [])

    def test_every_measured_pair_gets_a_link_line(self):
        e = self.estimate(link(S1, S2), link(S2, P3, "direct", 21.0, (22.0, 22.0)), link(P3, P4),
                          link(P4, S1, "relayed", 30.0, (30.0, 40.0)), {"a": S1, "b": P3, "at": NOW, "error": "refused"},
                          pcs=(S1, S2, P3, P4), cuts=(12, 24, 36))
        self.assertEqual((e["ok"], e["untested"], len(self.facts)), (True, ["three or more PCs"], 8))
        self.assertEqual([x for x in self.facts[0].splitlines() if x.startswith("link=")],
                         [f"link={S1}:{S2} up_mbit=940 down_mbit=940 delay=0.20 lan=1",
                          f"link={S1}:{P4} up_mbit=40 down_mbit=30 delay=15.00 lan=0",
                          f"link={S2}:{P3} up_mbit=22 down_mbit=22 delay=10.50 lan=0",
                          f"link={P3}:{P4} up_mbit=940 down_mbit=940 delay=0.20 lan=1"])


def est(prose: float, code: float, first: float, p4: float, p30: float, band: str = "lan", ok: bool = True,
        why: str | None = None) -> dict:
    up, low, high = (1.5, 0.95, 1.35) if band == "relayed" else (1.0, 1.0, 1.0)
    return {"ok": ok, "why": why, "prose_tok_s": [prose, prose * up], "code_tok_s": [code, code * up],
            "first_token_s": [first * low, first * high], "prompt_4k_s": [p4 * low, p4 * high],
            "prompt_30k_s": [p30 * low, p30 * high], "band": band, "working": [], "untested": []}


def cand(pcs: list[str], e: dict, measured: bool = False) -> dict:
    return {"pcs": pcs, "measured": measured, "estimate": e}


class VerdictsTest(unittest.TestCase):
    NEEDS = est(0, 0, 0, 0, 0, ok=False, why="needs test")
    NO_FIT = est(0, 0, 0, 0, 0, ok=False, why="Server 1's RAM cannot hold it")

    def test_the_score_is_the_geometric_mean_of_the_request_times(self):
        e = est(30.0, 40.0, 1.0, 10.0, 100.0)
        times = [1 + 10, 10 + 10, 100 + 10, 1 + 7.5, 10 + 7.5, 100 + 7.5]
        self.assertAlmostEqual(pp.scores(e, "balanced")[0], statistics.geometric_mean(times))
        self.assertAlmostEqual(pp.scores(e, "chat")[0], 11.0)
        self.assertAlmostEqual(pp.scores(est(30.0, 40.0, 1.0, 10.0, 100.0, "relayed"), "chat")[0], 11.0)
        self.assertAlmostEqual(pp.scores({**e, "first_token_s": [1.0, 2.0]}, "chat")[0], 12.0)
        windows = {**est(13.0, 13.0, 2.0, 10.0, 100.0, "relayed"), "first_token_s": [2.0 / 1.5, 2.0], "assumed": []}
        self.assertAlmostEqual(pp.scores(windows, "chat")[0], 2.0 + 300 / 13)
        self.assertAlmostEqual(pp.scores({**windows, "assumed": ["first token"]}, "chat")[0], 2.0 / 1.35 + 300 / 13)

    def test_a_member_that_never_fits_is_no_gain(self):
        cands = [cand([S1], self.NO_FIT), cand([S1, S2], self.NO_FIT), cand([S2], est(30, 30, 1, 40, 300))]
        self.assertEqual(pp.verdicts(cands)["members"], {S1: "no gain", S2: "needed"})
        cands[1] = cand([S1, S2], est(0, 0, 0, 0, 0, ok=False, why="the planner failed"))
        self.assertEqual(pp.verdicts(cands)["members"][S1], "needs test")

    def test_members_by_the_ten_percent_rule(self):
        cands = [cand([S1], est(40, 40, 1, 8, 60)), cand([S1, P3], est(41, 41, 1, 8, 60)),
                 cand([S2], est(20, 20, 1, 8, 60))]
        self.assertEqual(pp.verdicts(cands)["members"], {S1: "helps", P3: "no gain", S2: "slows it"})
        cands[1] = cand([S1, P3], est(10, 10, 1, 30, 300))
        self.assertEqual(pp.verdicts(cands)["members"][P3], "slows it")

    def test_needed_and_needs_test(self):
        cands = [cand([S1], self.NO_FIT), cand([S2], self.NO_FIT), cand([S1, S2], est(30, 30, 1, 40, 300))]
        self.assertEqual(pp.verdicts(cands)["members"], {S1: "needed", S2: "needed"})
        cands[1] = cand([S2], self.NEEDS)
        self.assertEqual(pp.verdicts(cands)["members"], {S1: "needs test", S2: "needed"})
        self.assertEqual(pp.verdicts([cand([S1], self.NEEDS)]),
                         {"members": {S1: "needs test"}, "pool": None, "pool_for": [], "best": None, "tied": []})

    def test_the_pool_wins_some_purposes(self):
        solo, pool = cand([S1], est(46, 41, 0.2, 8, 60)), cand([S1, S2], est(29, 33, 0.3, 45, 300))
        self.assertEqual({k: pp.verdicts([solo, pool])[k] for k in ("pool", "pool_for", "best")},
                         {"pool": "solo", "pool_for": [], "best": [S1]})
        pool = cand([S1, S2], est(70, 80, 0.2, 3, 15))
        self.assertEqual({k: pp.verdicts([solo, pool])[k] for k in ("pool", "pool_for", "best")},
                         {"pool": "pool", "pool_for": ["chat", "code", "long prompts"], "best": [S1, S2]})
        pool = cand([S1, S2], est(40, 80, 0.2, 7, 50))
        v = pp.verdicts([solo, pool], "chat")
        self.assertEqual((v["pool"], v["pool_for"], v["best"]), ("mixed", ["code", "long prompts"], [S1]))

    def test_ties_go_to_the_measured_then_the_smaller(self):
        solo = cand([S1], est(30, 30, 1, 40, 300))
        pool = cand([S1, S2], est(31, 31, 1, 39, 290, "relayed"))
        self.assertEqual({k: pp.verdicts([pool, solo])[k] for k in ("best", "tied")},
                         {"best": [S1], "tied": [[S1], [S1, S2]]})
        pool["measured"] = True
        self.assertEqual(pp.verdicts([pool, solo])["tied"], [[S1, S2], [S1]])
        self.assertEqual(pp.verdicts([cand([S1, S2], est(70, 80, 1, 3, 15)), solo])["tied"], [])
        self.assertEqual(pp.verdicts([cand([S1, S2], est(31, 31, 1, 39, 290)), solo])["tied"], [[S1], [S1, S2]])


def at_tokens(chat: int, model: dict, measured: dict, *links: dict) -> dict:
    """estimate() by the real planner for Server 1 with layers 0-29 and Server 2 with 30-47, its chat request a prompt
    of `chat` tokens instead of REQUESTS["chat"]."""
    runs = tuple((w, chat if t == pp.REQUESTS["chat"] else t) for w, t in pp.RUNS)
    with mock.patch.dict(pp.REQUESTS, chat=chat), mock.patch.object(pp, "RUNS", runs):
        e = pp.estimate(os.environ["STRATA_PLAN_EXE"], model, {"pcs": [S1, S2], "cuts": [30], "path": "chain"},
                        results(*links), measured, NOW)
    assert e["ok"], e["why"]
    return e


@unittest.skipUnless(os.environ.get("STRATA_PLAN_EXE"), "needs STRATA_PLAN_EXE: a strata that runs --plan-split")
class RelayNightTest(unittest.TestCase):
    """The relay night's runs (engine/src/net/stage_split_test.cpp, test_relay_night) through estimate() and the real
    planner: Server 1 with layers 0-29 and Server 2 with 30-47, each decode run with its own counts and the GPU time of
    the LAN run with the same setting and workload (its window less the rows' time on the LAN both ways, as estimate()
    gives the planner no fixed cost per crossing), prompts at the reference sizes.  The LAN decode rows match by
    construction, so they are not a test of the planner: they check that estimate() gives the planner the same facts
    as the C++ test.  The bands are the C++ test's.  The 1884-token prompts are not a reference request and stay in the
    C++ test."""

    ROW, PROMPT_ROW, CHUNK = (51216, 25608, 25608), (40960, 20480, 20480), (2944, 2944, 736)
    LAN = [(0, 0, 65.9, 1.980, 2.853), (0, 1, 80.2, 3.175, 4.008), (0, 2, 71.2, 2.480, 3.519),
           (1, 0, 69.8, 1.967, 2.735), (1, 1, 83.4, 3.158, 3.903), (1, 2, 74.7, 2.490, 3.405),
           (2, 0, 71.7, 1.846, 2.319), (2, 1, 82.6, 3.750, 4.779), (2, 2, 75.6, 2.511, 3.265)]
    SIMULATED = [(0, 0, 10.9, 1.911, 2.845), (0, 1, 14.3, 3.226, 4.046), (0, 2, 12.2, 2.459, 3.445),
                 (1, 0, 15.2, 1.863, 2.769), (1, 1, 20.5, 3.158, 3.919), (1, 2, 18.0, 2.609, 3.500),
                 (2, 0, 16.5, 1.818, 2.229), (2, 1, 21.7, 3.846, 4.810), (2, 2, 18.6, 2.542, 3.238)]
    RELAY = [(0, 0, 15.50, 1.9355, 2.7717), (0, 1, 18.20, 3.1579, 4.0445), (0, 2, 16.50, 2.5641, 3.5028),
             (1, 0, 25.35, 1.9298, 2.8043), (1, 1, 31.95, 3.1947, 3.8711), (1, 2, 29.25, 2.4809, 3.4516),
             (2, 0, 29.40, 1.7751, 2.3243), (2, 1, 34.00, 3.7975, 4.8002), (2, 2, 31.10, 2.4000, 3.2355),
             (2, 0, 28.40, 1.7751, 2.2793), (2, 1, 32.00, 3.4483, 4.5434), (2, 2, 31.40, 2.5000, 3.2116)]
    PROMPTS = {"lan": {(0, "4k"): 3.58, (0, "30k"): 14.70, (1, "4k"): 3.07, (1, "30k"): 14.21, (2, "4k"): 3.92,
                       (2, "30k"): 30.01},
               "simulated": {(0, "4k"): 74.45, (0, "30k"): 468.8, (1, "4k"): 52.40, (1, "30k"): 248.87,
                             (2, "4k"): 35.11, (2, "30k"): 231.60},
               "relay": {(0, "4k"): 82.71, (1, "4k"): 56.20, (2, "4k"): 45.16}}
    LINKS = {"lan": ("lan", 0.0, 940.0), "simulated": ("direct", 44.0, 22.0), "relay": ("relayed", 21.0, 22.0)}

    def run_row(self, path: str, run: tuple) -> dict:
        s, w, _, n, rows = run
        lan = self.LAN[s * 3 + w]
        layer_ms = (lan[3] * 1000 / lan[2] - 2 * lan[4] * self.ROW[s] / 117500) / 48
        model = {"layers": 48, "slot_bytes": 1, "layer_arena_bytes": 1, "session_layer_bytes": 1, "miss_ms": 76,
                 "row_bytes": self.ROW[s], "prompt_row_bytes": self.PROMPT_ROW[s], "drafter_row_bytes": 20480,
                 "prompt_chunk": self.CHUNK[s]}
        times = {"rows": [1, 6], "vram_room": 0, "ram_room": 0}
        measured = {"counts": {"prose": {"window_tokens": n, "window_rows": rows}},
                    "pcs": {S1: {**times, "role": "main", "layers": 30, "rows_ms": [30 * layer_ms, 0],
                                 "pf_layer_ms": 10.0, "pf_layer_chunk_ms": 415 / 30},
                            S2: {**times, "role": "worker", "layers": 18, "rows_ms": [18 * layer_ms, 0],
                                 "pf_layer_ms": 11.73}}}
        kind, rtt, mbit = self.LINKS[path]
        e = pp.estimate(os.environ["STRATA_PLAN_EXE"], model, {"pcs": [S1, S2], "cuts": [30], "path": "chain"},
                        results(link(S1, S2, kind, rtt, (mbit, mbit))), measured, NOW)
        self.assertTrue(e["ok"], e["why"])
        return e

    def check(self, path: str, rows: list, band, prompt_band):
        for run in rows:
            e = self.run_row(path, run)
            low, high = e["prose_tok_s"]
            print(f"{path:9} set {'abc'[run[0]]}, work {run[1]}: decode {low:6.2f} to {high:6.2f} tok/s "
                  f"(measured {run[2]:5.2f})")
            self.assertTrue(band(low, high, run[2]), (path, run, e["prose_tok_s"]))
            if run[1] == 0:
                for (s, req), measured in self.PROMPTS[path].items():
                    if s == run[0]:
                        low, high = e[f"prompt_{req}_s"]
                        print(f"{path:9} set {'abc'[s]}, {req} prompt {low:7.2f} to {high:7.2f} s "
                              f"(measured {measured:6.2f})")
                        self.assertTrue(prompt_band(low, high, measured), (path, s, req, low, high))

    FIRST_TOKEN = {"lan": (0.489, 0.470, 0.448), "simulated": (2.526, 1.720, 1.613), "relay": (2.074, 1.139, 1.141)}

    def test_first_token_of_a_short_prompt(self):
        """The night's 44-token story prompt, read as windows, against the engine's median time to read it.  The row
        model is a stand-in: the night saved no split per PC, so each set's GPU time of a window is a line in its rows
        fitted over that set's three LAN workloads and shared out by layers.  On the relay the figure takes decode's
        range, as it is made of decode windows."""
        for path, band in (("lan", lambda lo, hi, m: lo == hi and abs(lo / m - 1) <= 0.12),
                           ("simulated", lambda lo, hi, m: lo == hi and abs(lo / m - 1) <= 0.05),
                           ("relay", lambda lo, hi, m: lo < hi and lo <= m <= hi)):
            for s in range(3):
                lan = self.LAN[s * 3:s * 3 + 3]
                b, a = statistics.linear_regression([r[4] for r in lan], [r[3] * 1000 / r[2] - 2 * r[4] * self.ROW[s]
                                                                         / 117500 for r in lan])
                model = {"layers": 48, "slot_bytes": 1, "layer_arena_bytes": 1, "session_layer_bytes": 1,
                         "row_bytes": self.ROW[s], "prompt_row_bytes": self.PROMPT_ROW[s], "drafter_row_bytes": 20480,
                         "prompt_chunk": self.CHUNK[s]}
                times = {"rows": [1, 6], "vram_room": 0, "ram_room": 0, "pf_layer_ms": 10.0}
                measured = {"pcs": {S1: {**times, "role": "main", "layers": 30, "rows_ms": [a * 30 / 48, b * 30 / 48],
                                         "short_reads": True},
                                    S2: {**times, "role": "worker", "layers": 18,
                                         "rows_ms": [a * 18 / 48, b * 18 / 48]}}}
                kind, rtt, mbit = self.LINKS[path]
                low, high = at_tokens(44, model, measured, link(S1, S2, kind, rtt, (mbit, mbit)))["first_token_s"]
                print(f"{path:9} set {'abc'[s]}, first token {low:5.2f} to {high:5.2f} s "
                      f"(measured {self.FIRST_TOKEN[path][s]:5.3f})")
                with self.subTest(path=path, set="abc"[s]):
                    self.assertTrue(band(low, high, self.FIRST_TOKEN[path][s]))

    def test_lan(self):
        self.check("lan", self.LAN, lambda lo, hi, m: lo == hi and abs(lo / m - 1) <= 0.001,
                   lambda lo, hi, m: lo == hi and abs(lo / m - 1) <= 0.12)

    def test_simulated_link_as_direct(self):
        self.check("simulated", self.SIMULATED, lambda lo, hi, m: lo == hi and abs(lo / m - 1) <= 0.05,
                   lambda lo, hi, m: lo == hi and abs(lo / m - 1) <= 0.05)

    def test_relay(self):
        inside = lambda lo, hi, m: lo < hi and lo <= m <= hi  # noqa: E731
        self.check("relay", self.RELAY, inside, inside)


@unittest.skipUnless(os.environ.get("STRATA_PLAN_EXE"), "needs STRATA_PLAN_EXE: a strata that runs --plan-split")
class PoolRunsTest(unittest.TestCase):
    """The first token of the two pool runs (2026-11-26 and 11-27, the same two PCs and settings: fp32 rows, chunks of
    2944) by estimate() and the real planner, with run 2's figures: the worker 3.399 + 0.8159 ms a row over its 18
    layers (a line through the engine's per-window samples), the main 7.831 ms a row over its 30 (each request's window
    less the planner's network and the worker, pooled by windows over run 2's 16 requests of 32 windows or more, rows
    2.59 to 3.83).  Measured: the engine's median time to read the bench's 44-, 46- and 56-token prompts (the cold
    first request left out).  The 30-token prompt stays out: the rule does not price the fixed cost of about 120 ms a
    prompt that short carries."""

    MODEL = {"layers": 48, "slot_bytes": 1, "layer_arena_bytes": 1, "session_layer_bytes": 1,
             "drafter_row_bytes": 20480, "prompt_chunk": 2944}
    TIMES = {"vram_room": 0, "ram_room": 0, "long_prompts": True}
    MEASURED = {"pcs": {S1: {**TIMES, "role": "main", "layers": 30, "rows_ms": [0.0, 7.831], "rows": [2.59, 3.83],
                             "pf_layer_ms": 1000 * 0.2452 / 30, "pf_layer_chunk_ms": 477.3 / 30, "short_reads": True},
                        S2: {**TIMES, "role": "worker", "layers": 18, "rows_ms": [3.399, 0.8159], "rows": [1, 6],
                             "pf_layer_ms": 1000 * 0.1053 / 18, "pf_layer_chunk_ms": 177.5 / 18}}}

    RUNS = (("run 2", 0.283, (931.5, 878.8), {44: 0.4916, 46: 0.5255, 56: 0.6099}),
            ("run 1", 0.271, (930.5, 881.2), {44: 0.4879, 46: 0.5232, 56: 0.6084}))

    def test_first_token_of_a_short_prompt(self):
        for run, rtt, mbit, rows in self.RUNS:
            for tokens, measured in rows.items():
                e = at_tokens(tokens, self.MODEL, self.MEASURED, link(S1, S2, "lan", rtt, mbit))
                print(f"{run}, {tokens} tokens: first token {e['first_token_s'][0]:5.2f} s (measured {measured:5.3f})")
                with self.subTest(run=run, tokens=tokens):
                    self.assertEqual(e["first_token_s"][0], e["first_token_s"][1])
                    self.assertLessEqual(abs(e["first_token_s"][0] / measured - 1), 0.12)

    def test_run_2_decode(self):
        """Run 2's own counts give back its measured 66.72 prose and 81.17 code tok/s within 0.1%.  Circular: the
        main's 7.831 ms a row was worked out from the same requests."""
        counts = {"prose": {"window_tokens": 2.0796, "window_rows": 2.8774},
                  "code": {"window_tokens": 3.2328, "window_rows": 3.7866}}
        e = pp.estimate(os.environ["STRATA_PLAN_EXE"], self.MODEL, {"pcs": [S1, S2], "cuts": [30], "path": "chain"},
                        results(link(S1, S2, "lan", 0.283, (931.5, 878.8))), {**self.MEASURED, "counts": counts}, NOW)
        print(f"run 2 decode: prose {e['prose_tok_s'][0]:.2f} (measured 66.72), code {e['code_tok_s'][0]:.2f} "
              f"(measured 81.17), assumed {e['assumed']}")
        self.assertLessEqual(abs(e["prose_tok_s"][0] / 66.72 - 1), 0.001)
        self.assertLessEqual(abs(e["code_tok_s"][0] / 81.17 - 1), 0.001)


@unittest.skipUnless(os.environ.get("STRATA_PLAN_EXE"), "needs STRATA_PLAN_EXE: a strata that knows link= lines")
class SlowLinkTest(unittest.TestCase):
    """A slow link between LAN links, through estimate() and the real planner: every FACTS text it sends gives the
    planner's answer for the same case written as engine/src/net/stage_split_test.cpp writes it (no speeds or delays
    on the node lines, one link line per hop: lan=1 on the LAN pairs, the slow hop's speed and delay), with either
    split_uplink.  A measured pair that is not a hop of the layout changes nothing."""

    MODEL = {"layers": 48, "slot_bytes": 1, "layer_arena_bytes": 1, "session_layer_bytes": 1}

    def check(self, layout: dict, hand: list[str], *links: dict) -> None:
        exe = os.environ["STRATA_PLAN_EXE"]
        with mock.patch.object(pp, "run_planner", wraps=pp.run_planner) as sent:
            e = pp.estimate(exe, self.MODEL, layout, results(*links), MEASURED, NOW)
        self.assertEqual((e["ok"], e["why"], len(sent.call_args_list)), (True, None, 8))
        figures = ("at", "window_ms", "decode_tok_s", "prompt_ms")
        for call in sent.call_args_list:
            text = call.args[1]
            nodes = [re.sub(r" (up_mbit|down_mbit|delay)=\S+", "", x) for x in text.splitlines()
                     if not x.startswith("link=")]
            got, want = pp.run_planner(exe, text), pp.run_planner(exe, "\n".join(nodes + hand) + "\n")
            self.assertEqual([got[k] for k in figures], [want[k] for k in figures], text)
        print(f"{len(layout['pcs'])} PCs, {layout['path']}: prose {e['prose_tok_s']} tok/s, 4K prompt "
              f"{e['prompt_4k_s']} s, untested {e['untested']}")

    def test_four_pcs_slow_middle_link(self):
        self.check({"pcs": [S1, S2, P3, P4], "cuts": [29, 30, 47], "path": "chain"},
                   [f"link={S1}:{S2} up_mbit=900 down_mbit=900 lan=1", f"link={S2}:{P3} up_mbit=22 down_mbit=22 "
                    "delay=10.5", f"link={P3}:{P4} up_mbit=900 down_mbit=900 lan=1"],
                   link(S1, S2, "lan", 0.0, (900.0, 900.0)), link(S2, P3, "relayed", 21.0, (22.0, 22.0)),
                   link(P3, P4, "lan", 0.0, (900.0, 900.0)), link(S1, P4, "direct", 30.0, (5.0, 5.0)))

    def test_ring_one_slow_link(self):
        self.check({"pcs": [S1, S2, P3], "cuts": [16, 32], "path": "ring"},
                   [f"link={S1}:{S2} up_mbit=900 down_mbit=900 lan=1", f"link={S2}:{P3} up_mbit=900 down_mbit=900 "
                    "lan=1", f"link={P3}:{S1} up_mbit=22 down_mbit=22 delay=10.5"],
                   link(S1, S2, "lan", 0.0, (900.0, 900.0)), link(S2, P3, "lan", 0.0, (900.0, 900.0)),
                   link(P3, S1, "direct", 21.0, (22.0, 22.0)))


if __name__ == "__main__":
    unittest.main()
