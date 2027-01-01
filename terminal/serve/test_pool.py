"""serve/pool.py: GET /pool from a cluster file, check.json, pools.json and node agents on 127.0.0.1 over TLS."""
from __future__ import annotations

import contextlib
import email.message
import http.client
import io
import json
import os
import shlex
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from unittest import mock

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, serve
from serve import members, pool, pool_apply, stages

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import pool_check  # noqa: E402
import pool_estimate  # noqa: E402
import pool_members  # noqa: E402
import setup  # noqa: E402
import stage_fetch  # noqa: E402
import stage_join as sj  # noqa: E402
import stage_node as sn  # noqa: E402
import stage_ship  # noqa: E402
import stage_tune  # noqa: E402
from test_stage_node import OPENSSL, make_keys  # noqa: E402

GPUS = [{"name": "RTX 3080", "vram_mib": 10240, "free_mib": 9000, "used_mib": 1240, "pcie_gen": "4",
         "pcie_width": "16", "pcie_width_max": "16", "max_clock_mhz": 1950}]
SAVED = {"system": "Linux", "engine": "0.1.66-net.1", "cpu": {"model": "CPU", "cores": 8},
         "gpus": [{"name": "RTX 5070", "vram_mib": 12227}], "ram_mib": 31000, "drive": None}
FACTS = {"layers": 48, "experts": 256, "slot_bytes": "1", "layer_arena_bytes": "1"}


def gguf(path: Path, meta: dict, tensors: list) -> None:
    """A GGUF v3 file of its header alone: `meta` of text and whole numbers, `tensors` as (name, shape, type)."""
    def text(s: str) -> bytes:
        return struct.pack("<Q", len(s.encode())) + s.encode()
    out = struct.pack("<IIQQ", 0x46554747, 3, len(tensors), len(meta))
    for k, v in meta.items():
        out += text(k) + (struct.pack("<I", 8) + text(v) if isinstance(v, str) else struct.pack("<II", 4, v))
    for name, shape, kind in tensors:
        out += text(name) + struct.pack(f"<I{len(shape)}QIQ", len(shape), *shape, kind, 0)
    path.write_bytes(out + b"\0" * (-len(out) % 32))


def wait_idle(p: pool.Pool) -> None:
    t0 = time.time()
    while p.busy and time.time() - t0 < 20:
        time.sleep(0.02)


def wait_free(p: pool.Pool) -> None:
    """Until the pool is busy with nothing (a check it started by itself ended)."""
    t0 = time.time()
    while p.doing is not None and time.time() - t0 < 60:
        time.sleep(0.02)


class PureTest(unittest.TestCase):
    """The parts of the answer that need no agent."""

    def test_drive_read_is_measured_only_past_the_cache(self):
        d = {"kind": "nvme", "pcie_gen": 4, "writable": True, "total_mib": 1, "free_mib": 1}
        self.assertEqual(pool.drive_view({**d, "read": {"decode_mb_s": 2300.0, "direct": True}}),
                         {"kind": "nvme", "pcie_gen": 4, "writable": True, "read_mb_s": 2300.0, "read": "m"})
        for read in ({"decode_mb_s": 9000.0, "direct": False}, None, "fast"):
            got = pool.drive_view({**d, "read": read})
            self.assertEqual((got["read_mb_s"], got["read"]), (None, "n"))
        self.assertIsNone(pool.drive_view(None))
        self.assertIsNone(pool.drive_view(["nvme"]))

    def test_needs_test_reasons(self):
        now = 1764201600
        entry = {"name": "Server 2", "at": now, "info": SAVED}
        self.assertEqual(pool.pc_view("b", "Server 2", entry, SAVED, True, True, now)["state"], "m")
        moved = pool.pc_view("b", "Server 2", entry, {**SAVED, "engine": "0.1.67-net.1"}, True, True, now)
        self.assertEqual((moved["state"], moved["why"], moved["gpus"][0]["name"]), ("n", "hardware", "RTX 5070"))
        self.assertEqual(pool.pc_view("b", "Server 2", entry, None, True, False, now + 8 * 86400)["why"], "age")
        never = pool.pc_view("b", "PC 3", None, {"gpus": [], "ram_mib": 8000}, False, True, now)
        self.assertEqual((never["why"], never["cpu"], never["drive"], never["tested_at"]), ("never", None, None, None))
        link = {"a": "a", "b": "b", "at": now, "kind": "lan", "rtt_ms": {"median": 0.41, "p90": 0.55, "loss": 0.0},
                "mbit": {"1": [790.0, 800.0], "32": [949.0, None]}, "both_mbit": [604.0, 827.0]}
        got = pool.link_view(link, "relayed", now)
        self.assertEqual((got["why"], got["kind_now"], got["ping_ms"], got["mbit"]), ("kind", "relayed", 0.41,
                                                                                     [949.0, None]))
        self.assertNotIn("both_mbit", got)
        self.assertEqual(pool.link_view(link, None, now)["state"], "m")
        failed = pool.link_view({"a": "a", "b": "b", "at": now, "error": "refused"}, None, now)
        self.assertEqual((failed["why"], failed["mbit"], failed["tested_at"], failed["error"]),
                         ("never", [None, None], None, "refused"))

    def test_a_card_the_lender_keeps_out_is_not_in_use(self):
        """The owner picked card 0, the lending PC lends card 1 only: no card is in use, and none holds layers.  With
        both picked, card 1 is the one in use."""
        info = {"gpus": [{"name": "RTX 3070", "link_gbps": 6.2, "link_at": 1000}, {"name": "RTX 3080"}],
                "limit": {"cards": [1]}}
        got = [{k: c[k] for k in ("owner_on", "use", "lender_off", "layers", "link_gbps", "link_at")}
               for c in pool.cards_view(info, {"cards": [0]}, [30, 48], False)]
        self.assertEqual(pool.used_gpus(info, {"cards": [0]}), [])
        self.assertEqual(pool.used_gpus(info, {"cards": [0, 1]}), [info["gpus"][1]])
        self.assertEqual(sn.served_gpus([{}, {"cuda": 0}], [0], [1]), [])
        self.assertEqual(pool.reserve({**info, "ram_mib": 30623}, {"cards": [0]}, {})["vram_room"], 0)
        self.assertEqual(pool.room(info, {"cards": [0]}, {}, {}, True), 0)
        p = types.SimpleNamespace(lives={"b": (100.0, {"gpus": [{"util": 5}, {"util": 9}], "ram": {}})})
        self.assertEqual(pool.now_view(p, "b", 101, info, {"cards": [0]})["gpus"], [])
        self.assertEqual(got, [{"owner_on": True, "use": False, "lender_off": True, "layers": None,
                                "link_gbps": 6.2, "link_at": 1000},
                               {"owner_on": False, "use": False, "lender_off": False, "layers": None,
                                "link_gbps": None, "link_at": None}])

    def test_a_pc_shows_only_the_cards_the_pool_uses(self):
        """The main PC's are the server's own cards, a member's the one CUDA numbers 0 (or the first its lender lends)
        until its entry names some; an entry that names none of its cards, or none at all, leaves it with none."""
        two = {"gpus": [{"name": "RTX 3080", "cuda": 1}, {"name": "RTX 3070", "cuda": 0}], "ram_mib": 65536}
        names = [[g["name"] for g in pool.pc_view("a", "Main PC", None, two, True, True, 0, spec)["gpus"]]
                 for spec in ({"cards": [0]}, {"cards": [1]}, {"cards": [1, 0]}, {"cards": [5]}, {"cards": []}, None)]
        self.assertEqual(names, [["RTX 3080"], ["RTX 3070"], ["RTX 3080", "RTX 3070"], [], [], ["RTX 3070"]])
        self.assertEqual(sn.served_gpus([{"cuda": 0}, {"cuda": 1}], None, [1]), [1])
        self.assertEqual(sn.served_gpus([{"name": "RTX 5070"}]), [0])
        self.assertEqual(sn.served_gpus([], [0]), [])

    def test_a_main_on_several_cards_has_its_first_chunk_wait(self):
        """The wait for a prompt's first chunk is its fit when that rises with T and stays above 0, else the mean; a
        main without it (one card) has no such figure."""
        def fig(points):
            first = None
            for x, y in points:
                first = stages.MainLog.add_point(first, x, y)
            chunks = stages.MainLog.add_point(stages.MainLog.add_point(None, 1000, 400), 3000, 900)
            sums = {"windows": 300, "main": {"w": 300, "ms": 600.0, "rows": 300, "lo": 1, "hi": 2}, "chunks": chunks,
                    **({"first": first} if first else {})}
            return pool.figure({"sums": sums, "layers": 30}, "main")[0].get("prompt_first_ms")
        self.assertEqual([fig([(100, 150), (2944, 800)]), fig([(100, 800), (2944, 150)]), fig([(2944, 600)]), fig([])],
                         [[127.1449, 0.2286], [475.0, 0.0], [600.0, 0.0], None])

    def test_a_pcs_span_is_cut_between_its_cards(self):
        self.assertEqual(pool.card_spans([0, 30], [0, 1], [12]), {0: [0, 12], 1: [12, 30]})
        self.assertEqual(pool.card_spans([30, 48], [1], []), {1: [30, 48]})
        self.assertEqual(pool.card_spans([0, 30], [0, 1], []), {0: [0, 30], 1: [0, 30]})
        self.assertEqual([pool.checkpoints(a) for a in (["--prompt-cache", "3"], ["--prompt-cache", "0"], [],
                                                        ["--prompt-cache"])], [True, False, False, False])

    def test_pools_json_or_the_serving_pool(self):
        serving = pool.serving_layout(["a", "b"], ["--layer-split", "30", "--remote-stage", "x:1"])
        self.assertEqual(serving, {"pcs": ["a", "b"], "cuts": [30], "path": "chain"})
        self.assertEqual(pool.serving_layout(["a", "b"], ["--layer-split", "16", "--layer-split", "30"])["cuts"], [30])
        self.assertEqual(pool.serving_layout(["a", "b", "c"], ["--layer-split", "24"], [20, 34])["cuts"], [24])
        two_cards = ["--layer-split", "12,30", "--split-device", "1", "--remote-stage", "x:1"]
        self.assertEqual([pool.serving_layout(["a", "b"], two_cards, cuts)["cuts"] for cuts in ([30], None)],
                         [[30], [30]])
        self.assertEqual(pool.size(Path(tempfile.gettempdir(), "no-such-model.gguf")), 0)
        with tempfile.TemporaryDirectory() as t:
            path = Path(t, "pools.json")
            mirror = {"name": "Pool A", "model": "m", "pcs": ["a", "b"], "cuts": [30], "path": "chain"}
            self.assertEqual(pool.read_pools(path, serving, "m", ["c"]), ([mirror], ["c"]))
            path.write_text(json.dumps({"v": 1, "pools": [{"name": "Two", "model": "m", "pcs": ["b", "a"], "cuts": [20]}],
                                        "standby": ["c"]}))
            self.assertEqual(pool.read_pools(path, serving, "m", []),
                             ([{"name": "Two", "model": "m", "pcs": ["b", "a"], "cuts": [20], "path": "chain"}], ["c"]))

    def test_an_engine_path_is_read_from_the_engine_folder(self):
        for exe, want in (("bin/strata", os.path.join("run", "bin/strata")), ("strata", "strata")):
            svc = types.SimpleNamespace(engine=types.SimpleNamespace(spawn=(exe, [], "run", None, {})))
            self.assertEqual(pool.Pool(svc, "cluster.json").spawn()[0], want)

    def test_a_prompt_at_the_edge_of_the_window_counts(self):
        self.assertEqual(pool.prompt_kind({"finish": "stop", "prompt_read": 55, "prompt_ms": 1.0, "pictures": 0}),
                         "first_token_s")

    def test_the_key_takes_the_run_configs_env_only(self):
        """An inherited STRATA_SHUTDOWN_TOKEN changes nothing; STRATA_HC_Q8 changed in the run config's "env" does."""
        def key(token: str, q8: str) -> str:
            env = {"STRATA_SHUTDOWN_TOKEN": token, "STRATA_HC_Q8": q8, "STRATA_ROUTE_TAIL_SKIP": "0"}
            svc = types.SimpleNamespace(model="m", engine=types.SimpleNamespace(spawn=("strata", [], None, None, env)))
            return pool.Pool(svc, "cluster.json", config={"env": {"STRATA_HC_Q8": q8}}).key("pc", "main")["engine"]

        self.assertEqual(key("a", "1"), key("b", "1"))
        self.assertNotEqual(key("a", "1"), key("a", "0"))

    def test_the_settings_key(self):
        """Any other setting is another key; the layout, the flags the server adds, the timing switch and a path's
        folder are not."""
        args, env = ["--kv", "q8", "--mtp", "/data/mtp/rt", "--layer-split", "30"], {"STRATA_HC_Q8": "1", "PATH": "/a"}
        key = pool.settings(args, env)
        self.assertRegex(key, "^[0-9a-f]{12}$")
        for other_args, other_env in ((["--kv", "q4"] + args[2:], env), (args, {**env, "STRATA_ROUTE_TAIL_SKIP": "7"})):
            self.assertNotEqual(pool.settings(other_args, other_env), key)
        for same_args, same_env in ((args[:3] + ["/other/rt", "--layer-split", "24", "--remote-stage", "w:7841",
                                                 "--draft-costs", "/c/x.costs"], env),
                                    (args, {**env, "STRATA_REMOTE_TIMING": "1", "PATH": "/b"})):
            self.assertEqual(pool.settings(same_args, same_env), key)

    def test_made_up_pcs_and_typed_links_as_check_json_entries(self):
        pc = {"id": "new-1", "gpu": "RTX 5070", "vram_mib": 12288, "ram_mib": 32768}
        entry = {"info": {"gpus": [{"name": "RTX 5070", "vram_mib": 12288}], "ram_mib": 32768}}
        self.assertEqual(pool.made_up(pc, {"a"}), ("new-1", entry))
        for bad in ({**pc, "id": "a"}, {**pc, "id": "new 1"}, {**pc, "id": "x" * 33}, {**pc, "gpu": ""},
                    {**pc, "vram_mib": 0}, {**pc, "ram_mib": 1.5}, {**pc, "ram_mib": True}, "new-1"):
            self.assertIsNone(pool.made_up(bad, {"a"}), bad)
        link = {"a": "a", "b": "new-1", "ping_ms": 20, "mbit": [300, 200]}
        self.assertEqual(pool.typed_link(link, {"a", "new-1"}),
                         {"a": "a", "b": "new-1", "kind": "direct", "rtt_ms": {"median": 20},
                          "mbit": {"32": [300, 200]}})
        self.assertEqual(pool.typed_link({**link, "kind": "relayed"}, {"a", "new-1"})["kind"], "relayed")
        for bad in ({**link, "b": "a"}, {**link, "b": "c"}, {**link, "ping_ms": -1}, {**link, "mbit": [300, 0]},
                    {**link, "mbit": [300]}, {**link, "mbit": [300, float("inf")]}, {**link, "kind": "wifi"},
                    {**link, "a": ["a"]}):
            self.assertIsNone(pool.typed_link(bad, {"a", "new-1"}), bad)

    def test_the_same_gpu_is_one_card_of_that_name_and_size(self):
        """Name without nvidia and geforce, VRAM within 10%, exactly one GPU in use, approved; live facts before saved.
        The main PC lists the RTX 5070 first and serves on its RTX 3080."""
        one = {"gpus": [{"name": "NVIDIA GeForce RTX 5070", "vram_mib": 12227}]}
        two = {"gpus": one["gpus"] + [{"name": "RTX 3080", "vram_mib": 10240}]}
        g = {"main": {"cards": [1]},
             "pcs": [("a", "", None, True), ("b", "", {}, True), ("c", "", {}, False), ("d", "", {}, True)],
             "results": {"pcs": {"a": {"info": two}, "b": {"info": one}, "c": {"info": one}, "d": {"info": {}}}}}
        self.assertEqual(pool.same_gpu("RTX 5070", 12288, g, {}), ["b"])
        self.assertEqual(pool.same_gpu("RTX 3080", 10240, g, {}), ["a"])
        self.assertEqual(pool.same_gpu("rtx  5070", 11200, g, {"d": one}), ["b", "d"])
        for gpu, vram in (("RTX 5070 Ti", 12288), ("RTX 5070", 16384), ("RTX 5070", 10900), ("NVIDIA", 12227)):
            self.assertEqual(pool.same_gpu(gpu, vram, g, {}), [], gpu)

    def test_what_if_bodies_that_are_refused(self):
        g = {"pcs": [("a", "Main PC", None, True), ("b", "Server 2", {}, True), ("c", "PC 3", {}, False)],
             "approved": {"a", "b"}, "serving": {"pcs": ["a", "b"], "cuts": [30], "path": "chain"}}
        pc = {"id": "new-1", "gpu": "RTX 5070", "vram_mib": 12288, "ram_mib": 32768}
        link = {"a": "a", "b": "new-1", "ping_ms": 20, "mbit": [300, 300]}
        rows = [{"pcs": ["a", "new-1"], "cuts": [30]}, {"pcs": ["b"]}, {"pcs": ["a", "b"]}, {"pcs": ["b", "a"],
                                                                                            "cuts": None}]
        made, typed, layouts = pool.what_if_body({"new": [pc], "links": [link], "rows": rows}, g)
        self.assertEqual((list(made), [(x["a"], x["b"]) for x in typed]), (["new-1"], [("a", "new-1")]))
        self.assertEqual([(x["pcs"], x["cuts"]) for x in layouts],
                         [(["a", "new-1"], [30]), (["b"], []), (["a", "b"], [30]), (["b", "a"], [30])])
        ring = pool.what_if_body({"rows": [{"pcs": ["a", "b"], "cuts": [30], "path": "ring"}]}, g)[2]
        self.assertEqual(ring, [{"pcs": ["a", "b"], "cuts": [30], "path": "ring"}])
        self.assertIsNone(pool.what_if_body({"rows": [{"pcs": ["a", "b"], "cuts": [30], "path": "mesh"}]}, g))
        self.assertIsNone(pool.what_if_body({"rows": [{"pcs": ["a", "b"], "cuts": "best", "path": "ring"}]}, g))
        for bad in (None, [], {}, {"rows": []}, {"rows": [{"pcs": ["a"]}] * 13}, {"rows": {"pcs": ["a"]}},
                    {"new": [{**pc, "id": f"n{i}"} for i in range(8)], "rows": rows[1:2]},
                    {"new": [{**pc, "id": "b"}], "rows": rows[1:2]}, {"new": [pc, pc], "rows": rows[1:2]},
                    {"links": [{**link, "b": "c"}], "rows": rows[1:2]},
                    {"new": [pc], "links": [link, {**link, "a": "new-1", "b": "a"}], "rows": rows[1:2]},
                    {"rows": [{"pcs": ["c"]}]}, {"rows": [{"pcs": ["x"]}]}, {"rows": [{"pcs": []}]},
                    {"rows": [{"pcs": ["a"] * 9, "cuts": list(range(1, 9))}]}, {"rows": [{"pcs": "a"}]},
                    {"rows": [{"pcs": ["a", "b"], "cuts": [30, 31]}]}, {"rows": [{"pcs": ["a", "b"], "cuts": ["30"]}]},
                    {"new": [pc], "rows": [{"pcs": ["a", "b", "new-1"]}]}):
            self.assertIsNone(pool.what_if_body(bad, g), bad)

    def test_layout_bodies(self):
        """A good body is saved trimmed and with its fields only; a bad shape is 400, another model or an unknown PC
        409.  PC 3 is not approved: it may sit in a pool, and the cuts leave it out."""
        g = {"pcs": [("a", "Main PC", None, True), ("b", "Server 2", {}, True), ("c", "PC 3", {}, False),
                     ("d", "PC 4", {}, True)], "approved": {"a", "b", "d"}}
        one = {"name": " Pool A ", "model": "m", "pcs": ["a", "c", "b"], "cuts": [30], "path": "chain", "x": 1}
        two = {"name": "Pool B", "model": "m", "pcs": ["c"], "cuts": [], "path": "ring"}
        status, saved = pool.layout_body({"v": 1, "pools": [one], "standby": []}, g, "m", 48)
        self.assertEqual((status, saved), (200, {"v": 1, "pools": [{"name": "Pool A", "model": "m", "pcs": ["a", "c", "b"],
                                                                  "cuts": [30], "path": "chain"}], "standby": []}))
        self.assertEqual(pool.layout_body({"v": 1, "pools": [{**one, "pcs": ["a"], "cuts": []}, two],
                                           "standby": ["b"]}, g, "m", None)[0], 200)
        for name in ("Caf\u00e9", "A\u200dB", "Pool\u00a0A", "Pool\u3000A"):
            self.assertEqual(pool.layout_body({"v": 1, "pools": [{**one, "name": name}]}, g, "m", 48)[0], 200, name)
        for bad in (None, [], {"pools": [one]}, {"v": 2, "pools": [one]}, {"v": 1, "pools": []},
                    {"v": 1, "pools": [{**one, "name": f"P{i}", "pcs": [str(i)]} for i in range(9)]},
                    {"v": 1, "pools": [one], "standby": "c"}, {"v": 1, "pools": ["one"]},
                    {"v": 1, "pools": [{**one, "name": "  "}]}, {"v": 1, "pools": [{**one, "name": "x" * 33}]},
                    *({"v": 1, "pools": [{**one, "name": f"Pool{c}A"}]} for c in ("\n", "\x1b", "\u202e")),
                    {"v": 1, "pools": [one, {**two, "name": "Pool A"}]}, {"v": 1, "pools": [{**one, "pcs": []}]},
                    {"v": 1, "pools": [{**one, "pcs": ["a"] * 9}]}, {"v": 1, "pools": [{**one, "cuts": [30, 40]}]},
                    {"v": 1, "pools": [{**one, "cuts": [48]}]}, {"v": 1, "pools": [{**one, "cuts": [0]}]},
                    {"v": 1, "pools": [{**one, "cuts": ["30"]}]}, {"v": 1, "pools": [{**one, "path": "mesh"}]},
                    {"v": 1, "pools": [{**one, "pcs": ["a", "b", "d"], "cuts": [20, 10]}]},
                    {"v": 1, "pools": [{**one, "pcs": ["a", "b", "d"], "cuts": [20, 20]}]},
                    {"v": 1, "pools": [one], "standby": ["c"]}, {"v": 1, "pools": [one, {**two, "pcs": ["a"]}]}):
            self.assertEqual(pool.layout_body(bad, g, "m", 48), (400, None), bad)
        for stale in ({"v": 1, "pools": [{**one, "model": "other"}]}, {"v": 1, "pools": [one], "standby": ["x"]}):
            self.assertEqual(pool.layout_body(stale, g, "m", 48), (409, None), stale)

    def test_a_what_if_room_holds_a_keep_and_the_kv_copies(self):
        kv = {"kv_host_layer": 276825088}
        self.assertEqual(pool.reserve({"ram_mib": 30623}, {}, kv), {**kv, "ram_room": (30623 - 6144) * 2**20})
        self.assertEqual(pool.reserve({"ram_mib": 30623}, {"ram_keep_mib": 2048}, {}),
                         {"ram_room": (30623 - 2048) * 2**20})
        self.assertEqual(pool.reserve({"ram_mib": 2048}, None, {}), {"ram_room": 1})
        self.assertEqual(pool.reserve({}, None, kv), kv)

    def test_free_now_is_the_agents_idle_reading(self):
        idle = {"free_mib": [4915, 900], "available_mib": 19456, "at": 1764201600.5}
        two = {"gpus": [{"name": "RTX 3070"}, {"name": "RTX 3080"}], "idle": idle}
        self.assertEqual(pool.free_now(two), {"vram_mib": 4915, "ram_mib": 19456, "at": 1764201600.5})
        self.assertEqual(pool.free_now(two, {"cards": [1]})["vram_mib"], 900)
        self.assertEqual(pool.free_now({**two, "idle": {"free_mib": []}}),
                         {"vram_mib": None, "ram_mib": None, "at": None})
        self.assertIsNone(pool.free_now({"ram_mib": 30623, "idle": None}))

    def test_free_ram_counts_in_the_room(self):
        """An idle PC (its own system holds 1 GiB) keeps the room of its total; one whose programs hold most of its RAM
        gets the available RAM less FREE_KEEP_MIB, and GET /pool's "free" says the reading set it."""
        idle = {"ram_mib": 30623, "idle": {"free_mib": [], "available_mib": 30623 - 1024, "at": 1}}
        busy = {**idle, "idle": {**idle["idle"], "available_mib": 19456}}
        self.assertEqual(pool.reserve(idle, {}, {}), {"ram_room": (30623 - 6144) * 2**20})
        self.assertEqual(pool.reserve(busy, {}, {}), {"ram_room": (19456 - 4608) * 2**20})
        facts = {"layers": 32, "layer_arena_bytes": 2**30}
        self.assertEqual([pool.room(i, None, facts, {}, True) for i in (idle, busy)], [23, 14])
        self.assertEqual([pool.free_view(i, None, facts, {}, True)["sets_room"] for i in (idle, busy)], [False, True])
        gone = {**idle, "idle": {**idle["idle"], "available_mib": 4000}}
        self.assertEqual((pool.reserve(gone, {}, {}), pool.room(gone, None, facts, {}, True)), ({"ram_room": 1}, 0))

    def test_free_vram_caps_the_vram_room(self):
        """The reading's free VRAM caps vram_room with or without a limit, and the lower one wins; a card that shares
        the system's memory keeps the old rule."""
        info = {"gpus": [{"name": "GPU", "vram_mib": 16384}], "idle": {"free_mib": [4915], "at": 1}}
        self.assertEqual(pool.reserve(info, {}, {}), {"vram_room": 4915 * 2**20})
        self.assertEqual(pool.reserve(info, {"max_vram_mib": 8192}, {}), {"vram_room": 4915 * 2**20})
        self.assertEqual(pool.reserve(info, {"max_vram_mib": 4096}, {}), {"vram_room": 4096 * 2**20})
        self.assertEqual(pool.reserve({**info, "gpus": [{"vram_mib": 16384, "shared": True}]}, {}, {}), {})

    def test_room_is_the_most_layers_any_run_of_which_fits_the_ram(self):
        """1 GiB of experts a layer and a quarter GiB of K/V on every fourth, within RAM less the 6 GiB keep (8.5 GiB
        on the main PC); a Windows member pins half its RAM at most, and room stops at the model's 32 layers."""
        facts = {"layers": 32, "layer_arena_bytes": 2**30,
                 "layer_kv": ",".join("1" if layer % 4 == 3 else "0" for layer in range(32))}
        kv = {"kv_host_layer": str(2**28)}
        rooms = [pool.room({"ram_mib": ram}, None, facts, kv, True) for ram in (16384, 32768, 65536)]
        self.assertEqual(rooms, [9, 24, 32])
        windows = {"ram_mib": 32768, "system": "Windows-11-10.0.26200-SP0"}
        self.assertEqual((pool.room(windows, None, facts, kv, True), pool.room(windows, None, facts, kv, False)),
                         (15, 22))
        self.assertIsNone(pool.room({}, None, facts, kv, True))

    def test_a_member_with_no_usable_card_has_no_room(self):
        """Its agent lists no card its engine can use, so no worker can start there, whatever its RAM."""
        facts = {"layers": 32, "layer_arena_bytes": 2**30}
        self.assertEqual(pool.room({"ram_mib": 65536, "gpus": []}, None, facts, {}, True), 0)
        self.assertEqual(pool.room({"ram_mib": 65536, "gpus": []}, None, {}, {}, True), 0)
        self.assertEqual(pool.room({"ram_mib": 65536, "gpus": [{"name": "GPU"}]}, None, facts, {}, True), 32)

    def test_the_lower_limit_counts_in_the_room(self):
        """The lender's limit (the facts' "limit") and the owner's (the entry's max_*_mib): the lower one, each kind on
        its own, caps ram_room and gives a vram_room no larger than the card; a PC out of use has no room."""
        info = {"ram_mib": 65536, "gpus": [{"name": "GPU", "vram_mib": 10240}],
                "limit": {"vram_mib": 8192, "ram_mib": None}}
        owner = {"max_vram_mib": 12288, "max_ram_mib": 16384}
        self.assertEqual(pool.limits(info, owner), {"vram_mib": 8192, "ram_mib": 16384})
        self.assertEqual(pool.limits({}, None), {"vram_mib": None, "ram_mib": None})
        self.assertEqual(pool.reserve(info, owner, {}), {"vram_room": 8192 * 2**20, "ram_room": 16384 * 2**20})
        self.assertEqual(pool.reserve({**info, "limit": None}, {"max_vram_mib": 20480}, {}),
                         {"vram_room": 10240 * 2**20, "ram_room": (65536 - 6144) * 2**20})
        facts = {"layers": 32, "layer_arena_bytes": 2**30}
        self.assertEqual([pool.room(info, spec, facts, {}, True) for spec in (None, owner, {"off": True})], [32, 16, 0])


@unittest.skipIf(OPENSSL is None, "no openssl command to make the keys")
class AnswerTest(unittest.TestCase):
    """The whole answer, with this PC's key and one node agent on 127.0.0.1."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        t = Path(self.tmp)
        self.main, self.node = make_keys(t / "main", "main"), make_keys(t / "node", "node")
        for a, b in ((self.main, self.node), (self.node, self.main)):
            (b / "peers" / f"{a.name}.pem").write_bytes((a / "cert.pem").read_bytes())
        self.here = sn.own_id(self.main)
        self.fp = min(sn.fingerprints((self.node / "cert.pem").read_text()))
        self.id = self.fp[:16]
        model = t / "model"
        model.mkdir()
        (model / "m-00001-of-00002.gguf").write_bytes(b"x" * 1000)
        (model / "m-00002-of-00002.gguf").write_bytes(b"x" * 24)
        (model / "draft.gguf").write_bytes(b"x" * 5)
        self.engine = MockEngine(ByteTokenizer(), "x")
        self.engine.spawn = ("strata", ["--native", str(model / "m-00001-of-00002.gguf"), "--layer-split", "30",
                                        "--remote-stage", "127.0.0.1:7841"], None, None,
                             {"STRATA_STAGE_TLS": str(self.main)}, False, None)
        self.svc = Service(self.engine, ByteTokenizer(), ChatTemplate(Path(__file__).parent / "chat_template.jinja"),
                           model_name="m")
        for p in (mock.patch.object(sn, "gpu_info", return_value=GPUS), mock.patch.object(pool, "FIRST_WAIT_S", 10.0),
                  mock.patch.object(sn, "ram_info", return_value={"total_mib": 65536, "available_mib": 61440}),
                  mock.patch.object(sys, "stderr", io.StringIO())):
            p.start()
            self.addCleanup(p.stop)
        self.now = now = int(time.time())
        self.check = {"v": 1, "pcs": {self.here: {"name": "this PC", "at": now, "info": SAVED},
                                      self.id: {"name": "Server 2", "at": now, "info": SAVED}},
                      "links": [{"a": self.here, "b": self.id, "at": now, "kind": "lan", "region": None,
                                 "rtt_ms": {"median": 0.41, "p90": 0.55, "loss": 0.0, "n": 20},
                                 "mbit": {"1": [790.0, 800.0], "8": [930.0, 940.0], "32": [949.0, 952.0]},
                                 "both_mbit": [604.0, 827.0]}]}
        (t / "check.json").write_text(json.dumps(self.check))

    def agent(self, drive_read: dict | None = None) -> str:
        """A node agent with the node's key and a data_dir, its last drive probe's result `drive_read`."""
        data = Path(self.tmp, "data")
        data.mkdir(exist_ok=True)
        cfg = {"_tls": self.node, "bind": "127.0.0.1", "log_dir": self.tmp, "data_dir": str(data)}
        if drive_read:
            cfg["_drive_read"] = drive_read
        srv = sn.TlsServer(("127.0.0.1", 0), sn.make_handler(cfg, sn.Workers(cfg), sn.Store(cfg)),
                           sn.tls_context(self.node, True))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        return f"https://127.0.0.1:{srv.server_address[1]}"

    def pool(self, url: str, facts: dict | None = None) -> pool.Pool:
        nodes = [{"name": "Server 2", "fingerprint": self.fp, "agent": url, "host": "127.0.0.1", "port": 7841},
                 {"name": "Server 9", "agent": url, "host": "127.0.0.1"}]
        Path(self.tmp, "cluster.json").write_text(json.dumps({"tls_dir": str(self.main), "nodes": nodes}))
        self.svc.pool = pool.Pool(self.svc, Path(self.tmp, "cluster.json"), facts)
        return self.svc.pool

    def test_lists_this_pc_and_a_node_with_their_link(self):
        p = self.pool(self.agent({"decode_mb_s": 9000.0, "prompt_mb_s": 9000.0, "direct": False, "at": 1}))
        with contextlib.redirect_stdout(io.StringIO()) as log:
            got = p.view()
        self.assertIn("Server 9 is left out", log.getvalue())
        self.assertEqual(got["self"], self.here)
        self.assertEqual([(x["id"], x["name"], x["approved"], x["online"]) for x in got["pcs"]],
                         [(self.here, "Main PC", True, True), (self.id, "Server 2", True, True)])
        node = got["pcs"][1]
        self.assertEqual((node["gpus"][0]["name"], node["cpu"], node["drive"]["read"], node["drive"]["read_mb_s"]),
                         ("RTX 3080", sn.cpu_info(), "n", None))
        self.assertEqual((node["why"], node["state"]), ("hardware", "n"))
        link = got["links"][0]
        self.assertEqual((link["kind_now"], link["ping_ms"], link["mbit"], link["state"]), ("lan", 0.41,
                                                                                            [949.0, 952.0], "m"))
        self.assertEqual(got["pools"], [{"name": "Pool A", "model": "m", "pcs": [self.here, self.id], "cuts": [30],
                                         "path": "chain", "applied": True, "estimate": None, "measured": None}])
        self.assertEqual(got["models"], [{"name": "m", "layers": None, "bytes": 1024}])
        self.assertEqual((got["standby"], got["protection"], got["check"]["running"]), ([], ["tls", "relay"], False))
        self.svc.api_key = "k"
        self.assertEqual(p.view()["protection"], ["tls", "relay", "api_key"])

    def test_other_models_this_pc_holds_with_each_pcs_room(self):
        """A model whose headers give its experts' sizes gets each PC's room by the room rule (7 of its 10 layers of 3.2
        GiB in 31000 MiB less the keep, 6 on the main PC, which keeps more), one with no experts no rooms; a file that does not read or misses a shard is
        left out, and so are the serving model's shards; a file is read once until it changes."""
        model = Path(self.tmp, "model")
        roles = ("gate", "up", "down")
        exps = [(f"blk.{b}.ffn_{r}_exps.weight", [4096, 1024, 256], 8) for b in range(11) for r in roles]
        head = {"general.architecture": "qwen4exp", "qwen4exp.block_count": 11, "qwen4exp.nextn_predict_layers": 1}
        gguf(model / "moe-00001-of-00002.gguf", head, exps[:15])
        gguf(model / "moe-00002-of-00002.gguf", {}, exps[15:])
        gguf(model / "lost-00001-of-00002.gguf", head, exps)
        gguf(model / "dense.gguf", {"general.architecture": "llama", "llama.block_count": 2}, [("blk.0.q", [64], 0)])
        moe = sum((model / f"moe-0000{k}-of-00002.gguf").stat().st_size for k in (1, 2))
        now = {**SAVED, "gpus": GPUS, "ram": {"total_mib": 31000}}
        with mock.patch.object(sn, "pc_info", return_value=now):
            got = self.pool(self.agent()).view()["other_models"]
        dense = (model / "dense.gguf").stat().st_size
        self.assertEqual(got, [{"name": "dense", "layers": 2, "bytes": dense, "rooms": None},
                               {"name": "moe", "layers": 10, "bytes": moe, "rooms": {self.here: 6, self.id: 7}}])
        with mock.patch.object(pool, "held_model", side_effect=AssertionError):
            self.assertEqual(len(self.svc.pool.held(model / "m-00001-of-00002.gguf")), 2)
        gguf(model / "dense.gguf", {"general.architecture": "llama", "llama.block_count": 3}, [])
        self.assertEqual(self.svc.pool.held(model / "m-00001-of-00002.gguf")[0]["layers"], 3)

    def test_each_pc_says_the_layers_its_drive_holds_and_its_room_before_any_layout(self):
        """Server 2's agent holds the first shard whole and not the second, so it holds layer 0 only; this PC holds
        every layer.  With no facts saved yet, each PC's room is counted from the model file's experts."""
        model = Path(self.tmp, "model")
        exps = [(f"blk.{b}.ffn_{r}_exps.weight", [4096, 1024, 256], 8) for b in range(2) for r in ("gate", "up", "down")]
        gguf(model / "m-00001-of-00002.gguf", {"general.architecture": "q", "q.block_count": 2}, exps[:3])
        gguf(model / "m-00002-of-00002.gguf", {}, exps[3:])
        gguf(model / "draft.gguf", {}, [])
        held = Path(self.tmp, "data", "models", "model")
        held.mkdir(parents=True)
        shutil.copy(model / "m-00001-of-00002.gguf", held)
        p = self.pool(self.agent())
        cluster = json.loads(p.file.read_text())
        cluster["nodes"][0]["model"] = {"dir": "model", "native": "m-00001-of-00002.gguf", "pack": "p", "profile": "e"}
        p.file.write_text(json.dumps(cluster))
        with mock.patch.object(sn, "pc_info", return_value={**SAVED, "gpus": GPUS, "ram": {"total_mib": 31000}}):
            p.view()
            wait_idle(p)
            got = {x["id"]: x for x in p.view()["pcs"]}
        self.assertEqual((got[self.here]["holds"], got[self.id]["holds"]), ([[0, 1]], [[0, 0]]))
        self.assertEqual((got[self.here]["room"], got[self.id]["room"]), (2, 2))

    def test_the_room_before_any_layout_counts_the_most_the_kv_copies_can_take(self):
        """With --kv-resident and no facts saved yet, every layer of a model with full attention throughout carries a
        bf16 K/V copy of 131072 cells (80 heads of 256: 10 GiB), so each PC holds one layer of experts, not two."""
        model = Path(self.tmp, "model")
        exps = [(f"blk.{b}.ffn_{r}_exps.weight", [4096, 1024, 256], 8) for b in range(2) for r in ("gate", "up", "down")]
        meta = {"general.architecture": "q", "q.block_count": 2, "q.full_attention_interval": 1,
                "q.attention.head_count_kv": 80, "q.attention.key_length": 256}
        gguf(model / "m-00001-of-00002.gguf", meta, exps[:3])
        gguf(model / "m-00002-of-00002.gguf", {}, exps[3:])
        self.engine.spawn = (self.engine.spawn[0], [*self.engine.spawn[1], "--kv-resident", "32768"],
                             *self.engine.spawn[2:])
        p = self.pool(self.agent())
        with mock.patch.object(sn, "pc_info", return_value={**SAVED, "gpus": GPUS, "ram": {"total_mib": 31000}}):
            p.view()
            wait_idle(p)
            got = {x["id"]: x["room"] for x in p.view()["pcs"]}
        self.assertEqual((got[self.here], got[self.id]), (1, 1))
        self.assertEqual(p.room_facts()[1], {"kv_host_layer": 10 * 2**30 + 1024})

    def test_the_layers_a_drive_holds_are_read_from_its_ranges(self):
        """A shard of another size holds nothing; one shipped from the same copy holds the blocks whose bytes all
        arrived; a whole one holds every block; a shard of another copy holds nothing."""
        shard = Path(self.tmp, "s.gguf")
        shard.write_bytes(b"x" * 100)
        shards = [(shard, "fp", {0: [[0, 10], [10, 20]], 1: [[0, 10], [40, 20]], 2: [[0, 10], [70, 20]]})]
        for have, runs in (({"size": 99, "recorded": False}, []),
                           ({"size": 100, "recorded": True, "fp": "fp", "ranges": [[0, 30], [70, 20]]}, [[0, 0], [2, 2]]),
                           ({"size": 100, "recorded": False}, [[0, 2]]),
                           ({"size": 100, "recorded": True, "fp": "other", "ranges": [[0, 100]]}, [])):
            self.assertEqual(pool.drive_layers(lambda rel: {"ok": True, **have}, shards, "models/m", 3), runs)
        with self.assertRaises(ValueError):
            pool.drive_layers(lambda rel: {"ok": False}, shards, "models/m", 3)

    def test_the_models_layers_come_from_its_file_until_the_facts_are_read(self):
        """Before a first layout reads the facts, the serving model's layers are counted from its file, as that layout
        counts them; the facts win once there."""
        model = Path(self.tmp, "model")
        gguf(model / "m-00001-of-00002.gguf", {"general.architecture": "q", "q.block_count": 49,
                                               "q.nextn_predict_layers": 1}, [])
        for name in ("m-00002-of-00002.gguf", "draft.gguf"):
            gguf(model / name, {}, [])
        self.assertEqual(self.pool(self.agent()).view()["models"][0]["layers"], 48)
        self.assertEqual(self.pool(self.agent(), {"layers": 40}).view()["models"][0]["layers"], 40)

    def test_room_is_made_from_the_facts_now(self):
        """A check made while Server 2's agent listed no card gave it no room; once its agent lists one, its room is
        made from the facts now."""
        self.check["pcs"][self.id]["info"] = {**SAVED, "gpus": []}
        Path(self.tmp, "check.json").write_text(json.dumps(self.check))
        p = self.pool(self.agent(), FACTS)
        with contextlib.redirect_stdout(io.StringIO()):
            p.view()
            wait_idle(p)
            self.assertEqual(p.view()["pcs"][1]["room"], 48)

    def test_each_serving_pc_carries_its_memory_use(self):
        """Both PCs serve, with the engine's context and each agent's used VRAM now.  This PC's engine runs on its
        second card, so that one is shown there; the member shows its first.  This PC's expert cache is its engine's;
        the member's agent runs no worker, so its is null.  A PC on standby gets no block."""
        idle = {**GPUS[0], "name": "RTX 3070", "vram_mib": 8192, "free_mib": 8188, "used_mib": 4}
        self.engine.info = {"expert_cache_mib": 4300}
        p = self.pool(self.agent(), RUN_3["facts"])
        p.config["gpu"] = 1
        p.node_facts = RUN_3["node_facts"]
        with contextlib.redirect_stdout(io.StringIO()), mock.patch.object(sn, "gpu_info", return_value=[idle, *GPUS]):
            p.view()
            wait_idle(p)
            got = {x["id"]: x.get("use") for x in p.view()["pcs"]}
        main, node = got[self.here], got[self.id]
        self.assertEqual((main["context"], main["vram"]["used_mib"], main["vram"]["total_mib"],
                          main["vram"]["expert_cache_mib"]), (32768, 1240, 10240, 4300))
        self.assertEqual((node["vram"]["used_mib"], node["vram"]["total_mib"], node["vram"]["expert_cache_mib"],
                          node["ram"]["cache_mib"]), (4, 8192, None, 0))
        self.assertEqual((main["ram"]["layers_mib"], node["ram"]["layers_mib"]), (35462, 22125))
        self.assertIsInstance(node["ram"]["available_mib"], int)
        p.config = {"pool_members": []}
        self.assertNotIn("use", {x["id"]: x for x in p.view()["pcs"]}[self.id])

    def test_a_down_agent_keeps_its_saved_facts_and_no_error_text(self):
        p = self.pool("https://127.0.0.1:1")
        got = p.view()
        node = got["pcs"][1]
        self.assertEqual((node["online"], node["gpus"], node["ram_mib"], node["why"]),
                         (False, SAVED["gpus"], 31000, None))
        self.assertEqual((got["serving"]["workers"], got["serving"]["line"]),
                         ({self.id: "silent"}, pool.NO_ANSWER.format(pcs="Server 2")))
        self.assertTrue(got["serving"]["line"].endswith("Check that the PC is on and someone is logged in there, or run "
                                                        "stratanet resume on it."))
        text = json.dumps(got)
        for word in ("127.0.0.1", self.tmp, "refused", "Errno", "https"):
            self.assertNotIn(word, text)

    def test_serving_says_what_each_agent_says_of_its_worker(self):
        """An agent that answers and runs no worker on the entry's port: "gone", with the line and the command in the
        log; one that runs it: "runs"; one that did not answer: "silent" with a warning; an agent of an older build
        that does not list its workers: "unknown", never "gone"; so are a look older than LOOK_KEPT_S and one from
        before the last apply ended."""
        p = self.pool(self.agent())
        p.run_config = Path(self.tmp, "main.json")
        with contextlib.redirect_stdout(io.StringIO()) as log:
            p.view()
            wait_idle(p)
            got = p.view()["serving"]
        self.assertEqual((got["workers"], got["line"]),
                         ({self.id: "gone"}, pool.NO_WORKER.format(pcs="Server 2", how=pool_apply.RESTART)))
        self.assertEqual(p.worker_gone(), got["line"])
        self.assertIn(f"no worker runs on Server 2: start the agent of every worker that does not answer, then run: "
                      f"{pool.restart_command(p.file, p.run_config)}", log.getvalue())
        for report, state, line in ((members.report({"workers": [7841]}), "runs", None),
                                    (members.report({"ok": True}), "unknown", None),
                                    (None, "silent", pool.NO_ANSWER.format(pcs="Server 2"))):
            p.reports[self.id] = report
            got = p.view()["serving"]
            self.assertEqual((got["workers"], got["line"]), ({self.id: state}, line), state)
        p.reports[self.id] = members.report({"workers": []})
        p.read_at -= pool.LOOK_KEPT_S
        self.assertIsNone(p.worker_gone())
        self.assertEqual((p.view()["serving"]["workers"], p.view()["serving"]["line"]), ({self.id: "unknown"}, None))
        p.read_at = time.time()
        p.apply_state = {**pool.NO_APPLY, "result": "applied", "at": int(time.time()) + 1}
        self.assertEqual((p.view()["serving"]["workers"], p.view()["serving"]["line"]), ({self.id: "unknown"}, None))

    def test_a_silent_agent_refuses_requests_only_when_the_main_engine_lost_its_worker(self):
        """Server 2's agent does not answer: requests go on while the engine has said nothing; once it says that a
        request waits for its worker, or its last link error came after its READY, new requests get NO_REACH.  GET
        /pool's line and "refused" say the same each time."""
        p = self.pool("https://127.0.0.1:1")
        p.view()
        wait_idle(p)

        def same(line):
            serving = p.view()["serving"]
            self.assertEqual((p.worker_gone(), serving["line"], serving["not_serving"]),
                             (line, line or pool.NO_ANSWER.format(pcs="Server 2"), line is not None))
        same(None)
        self.engine.stage_wait_at = time.time()
        same(pool.NO_REACH.format(pcs="Server 2"))
        self.engine.stage_wait_at = time.time() - pool.LOST_S
        same(None)
        self.engine.ready_at, self.engine.stage_err = time.time() - 9, ("lost", time.time(), 0)
        same(pool.NO_REACH.format(pcs="Server 2"))
        self.engine.ready_at = time.time()
        same(None)

    def test_the_workers_that_are_down_are_known_before_the_engine_starts(self):
        """Server 2's agent runs no worker on its port, PC 3's agent is not in the cluster file: both are down; an
        agent that runs it, or a folder without nodes.json, gives none."""
        url = self.agent()
        self.pool(url)
        run, cfg = Path(self.tmp, "main.json"), {"pool": "cluster.json"}
        nodes = [{"name": "Server 2", "agent": url, "port": 7841}, {"name": "PC 3", "agent": "https://pc3:1", "port": 1}]
        Path(self.tmp, "nodes.json").write_text(json.dumps(nodes))
        self.assertEqual(pool.workers_down(run, cfg, {}), ["Server 2", "PC 3"])
        Path(self.tmp, "nodes.json").write_text(json.dumps(nodes[:1]))
        with mock.patch.object(members, "call", return_value={"ok": True, "workers": [7841]}):
            self.assertEqual(pool.workers_down(run, cfg, {}), [])
        Path(self.tmp, "nodes.json").unlink()
        self.assertEqual(pool.workers_down(run, cfg, {}), [])

    def test_the_server_knows_a_gone_worker_without_the_page(self):
        """The server's own look, with no GET /pool: Server 2's agent runs no worker, so worker_gone has the line; the
        watch asks only while this is the server's pool."""
        p = self.svc.pool = self.pool(self.agent())
        p.run_config = Path(self.tmp, "main.json")
        with mock.patch.object(pool.stages, "AGENT_EVERY_S", 0.01), contextlib.redirect_stdout(io.StringIO()):
            t = threading.Thread(target=p.watched)
            t.start()
            t0 = time.time()
            while p.worker_gone() is None and time.time() - t0 < 20:
                time.sleep(0.02)
            self.svc.pool = None
            t.join(5)
            wait_idle(p)
        self.assertEqual(p.worker_gone(), pool.NO_WORKER.format(pcs="Server 2", how=pool_apply.RESTART))
        self.assertFalse(t.is_alive())

    def test_a_pc_approved_after_an_older_start_is_not_judged(self):
        """A run config from before "pool_members" serves the members it had then, one for each cut: PC 3, approved
        since and with no worker, reads "unknown", never "gone"."""
        p = self.pool(self.agent())
        third = make_keys(Path(self.tmp, "pc3"), "pc3")
        (self.main / "peers" / "pc3.pem").write_bytes((third / "cert.pem").read_bytes())
        fp = min(sn.fingerprints((third / "cert.pem").read_text()))
        cluster = json.loads(p.file.read_text())
        cluster["nodes"].append({"name": "PC 3", "fingerprint": fp, "agent": "https://127.0.0.1:1", "host": "127.0.0.1",
                                 "port": 7841})
        p.file.write_text(json.dumps(cluster))
        p.view()
        wait_idle(p)
        p.reports.update({self.id: members.report({"workers": [7841]}), fp[:16]: members.report({"workers": []})})
        got = p.view()["serving"]
        self.assertEqual((got["pcs"], got["workers"], got["line"]),
                         ([self.here, self.id, fp[:16]], {self.id: "runs", fp[:16]: "unknown"}, None))

    def test_no_worker_is_judged_while_an_apply_runs(self):
        """A look that finds no worker while an apply runs (it stops the old ones on purpose): "unknown" and nothing
        in the log; the same look once the apply ended: "gone" and the log line."""
        p = self.pool(self.agent())
        p.run_config = Path(self.tmp, "main.json")
        p.apply_state = {**pool.NO_APPLY, "running": True}
        with contextlib.redirect_stdout(io.StringIO()) as log:
            p.view()
            wait_idle(p)
            got = p.view()["serving"]
            self.assertEqual((got["workers"], got["line"]), ({self.id: "unknown"}, None))
            self.assertNotIn("no worker runs", log.getvalue())
            p.apply_state = {**pool.NO_APPLY, "result": "applied", "at": int(p.read_at)}
            self.assertEqual(p.view()["serving"]["workers"], {self.id: "gone"})
        self.assertIn("no worker runs on Server 2", log.getvalue())

    def test_the_first_answer_waits_a_bounded_time(self):
        quiet = socket.socket()
        quiet.bind(("127.0.0.1", 0))
        quiet.listen(1)
        self.addCleanup(quiet.close)
        p = self.pool(f"https://127.0.0.1:{quiet.getsockname()[1]}")
        with mock.patch.object(pool, "FIRST_WAIT_S", 0.5), mock.patch.object(stages, "AGENT_TIMEOUT_S", 3.0):
            t0 = time.time()
            got = p.view()
            took = time.time() - t0
            wait_idle(p)
        self.assertLess(took, 2.0)
        self.assertFalse(got["pcs"][1]["online"])
        self.assertTrue(got["pcs"][0]["online"])

    def test_a_chain_of_three_mirrors_every_cut(self):
        third = make_keys(Path(self.tmp, "pc3"), "pc3")
        (self.main / "peers" / "pc3.pem").write_bytes((third / "cert.pem").read_bytes())
        fp3 = min(sn.fingerprints((third / "cert.pem").read_text()))
        nodes = [{"name": "Server 2", "fingerprint": self.fp, "agent": "https://127.0.0.1:1"},
                 {"name": "PC 3", "fingerprint": fp3, "agent": "https://127.0.0.1:1"}]
        Path(self.tmp, "cluster.json").write_text(json.dumps({"tls_dir": str(self.main), "nodes": nodes}))
        p = pool.Pool(self.svc, Path(self.tmp, "cluster.json"), None, [30, 34])
        self.assertEqual(p.what_if({"rows": [{"pcs": [self.here]}]}), (404, {"error": {"message": pool.NO_FACTS}}))
        self.assertEqual(p.view()["pools"], [{"name": "Pool A", "model": "m", "pcs": [self.here, self.id, fp3[:16]],
                                              "cuts": [30, 34], "path": "chain", "applied": True, "estimate": None,
                                              "measured": None}])
        Path(self.tmp, "pools.json").write_text(json.dumps({"v": 1, "pools": [
            {"name": "Pool B", "model": "m", "pcs": [self.id, self.here, fp3[:16]], "cuts": [20, 34]}]}))
        self.assertEqual([(x["name"], x["applied"]) for x in p.view()["pools"]], [("Pool B", False)])

    def test_files_of_the_wrong_shape_read_as_missing(self):
        t, p = Path(self.tmp), self.pool("https://127.0.0.1:1")
        mirror = [{"name": "Pool A", "model": "m", "pcs": [self.here, self.id], "cuts": [30], "path": "chain",
                   "applied": True, "estimate": None, "measured": None}]
        for bad in ({"pools": [{"pcs": [self.id], "cuts": 30}]}, {"pools": [], "standby": 5}, {"pools": {}}):
            (t / "pools.json").write_text(json.dumps({"v": 1, **bad}))
            self.assertEqual(p.view()["pools"], mirror)
        (t / "pools.json").write_text(json.dumps({"v": 1, "pools": [7, {"name": "Pool B", "model": "m",
                                                  "pcs": [self.id, 5, [self.here]], "cuts": [20, "x", True]}],
                                                  "standby": ["c", 5]}))
        got = p.view()
        self.assertEqual([(x["pcs"], x["cuts"]) for x in got["pools"]], [([self.id], [20])])
        self.assertEqual(got["standby"], ["c"])

        (t / "cluster.json").write_text(json.dumps({"tls_dir": str(self.main), "nodes": ["Server 2", 5, {
            "name": "Server 2", "fingerprint": self.fp, "agent": "https://127.0.0.1:1"}]}))
        with contextlib.redirect_stdout(io.StringIO()) as log:
            got = p.view()
        self.assertEqual([x["name"] for x in got["pcs"]], ["Main PC", "Server 2"])
        self.assertIn("PC 2 is left out", log.getvalue())

        self.check["pcs"][self.id] = "Server 2"
        self.check["pcs"][self.here] = {"at": 1, "info": 5}
        self.check["links"] += ["x", {"a": [self.here], "b": self.id}]
        (t / "check.json").write_text(json.dumps(self.check))
        got = p.view()
        self.assertEqual([x["why"] for x in got["pcs"]], ["never", "never"])
        self.assertEqual(len(got["links"]), 1)
        self.check["pcs"][self.id] = {"name": "Server 2", "at": "x", "info": SAVED}
        first = self.check["links"][0]
        self.check["links"] += [{**first, "mbit": {"big": [1.0, 2.0]}}, {**first, "rtt_ms": [1]}]
        (t / "check.json").write_text(json.dumps(self.check))
        got = p.view()
        self.assertEqual((got["pcs"][1]["why"], got["links"][0]["ping_ms"]), ("never", 0.41))

    def post_check(self, url: str, body: bytes, kind: str = "application/json") -> tuple[int, dict]:
        """POST /pool/check with `body`: the status and the answer."""
        req = urllib.request.Request(url, data=body, headers={"Content-Type": kind}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def test_the_check_route_refuses_what_it_cannot_start(self):
        httpd = serve(self.svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        url = f"http://127.0.0.1:{httpd.server_address[1]}/pool/check"
        self.assertEqual(self.post_check(url, b"{}")[0], 404)
        third = make_keys(Path(self.tmp, "pc3"), "pc3")
        fp3 = min(sn.fingerprints((third / "cert.pem").read_text()))
        nodes = [{"name": "Server 2", "fingerprint": self.fp, "agent": "https://127.0.0.1:1"},
                 {"name": "PC 3", "fingerprint": fp3, "agent": "https://127.0.0.1:1"}]
        Path(self.tmp, "cluster.json").write_text(json.dumps({"tls_dir": str(self.main), "nodes": nodes}))
        p = self.svc.pool = pool.Pool(self.svc, Path(self.tmp, "cluster.json"))
        for body in ({"pcs": [self.id], "pair": [self.here, self.id]}, {"pcs": ["ffffffffffffffff"]},
                     {"pair": [self.here, fp3[:16]]}, {"pair": [self.id, self.id]}, {"pcs": self.id}, [], None):
            self.assertEqual(self.post_check(url, json.dumps(body).encode()), (400, {"error": {"message": pool.BAD_CHECK}}))
        self.assertEqual(self.post_check(url, b"{}", "text/plain")[0], 415)
        self.assertEqual(self.post_check(url, b"{}"), (200, {"ok": True, "pairs": 0}))
        self.assertFalse(p.check["running"])
        self.svc.status["busy"] = True
        self.assertEqual(self.post_check(url, json.dumps({"pcs": [self.id]}).encode()),
                         (409, {"error": {"type": "request_running", "message": pool.SERVING}}))
        self.svc.status["busy"] = False
        p.doing = {"what": "check"}
        self.assertEqual(self.post_check(url, json.dumps({"pcs": [self.id]}).encode()),
                         (409, {"error": {"type": "check_running", "message": pool.RUNNING}}))
        p.doing = {"what": "apply"}
        self.assertEqual(self.post_check(url, json.dumps({"pcs": [self.id]}).encode()),
                         (409, {"error": {"type": "apply_running", "message": pool.APPLY_RUNNING}}))

    def test_the_estimate_route(self):
        httpd = serve(self.svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        url = f"http://127.0.0.1:{httpd.server_address[1]}/pool/estimate"
        body = json.dumps({"rows": [{"pcs": [self.here]}]}).encode()
        self.assertEqual(self.post_check(url, body)[0], 404)
        self.pool("https://127.0.0.1:1")
        self.assertEqual(self.post_check(url, body)[0], 404)
        self.pool("https://127.0.0.1:1", FACTS)
        self.assertEqual(self.post_check(url, b"{}"), (400, {"error": {"message": pool.BAD_ESTIMATE}}))
        self.assertEqual(self.post_check(url, body, "text/plain")[0], 415)
        with mock.patch.object(pool_estimate, "plan_split", fake_planner):
            status, answer = self.post_check(url, body)
        self.assertEqual((status, answer["v"], [x["why"] for x in answer["estimates"]]), (200, 1, ["needs test"]))

    def test_the_layout_route_saves_a_draft(self):
        """The saved pools come back from GET /pool, the one equal to the serving layout applied and the other a
        draft; the file is written whole and the answers say what they refuse."""
        httpd = serve(self.svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        url = f"http://127.0.0.1:{httpd.server_address[1]}/pool/layout"
        serving = {"name": "Pool A", "model": "m", "pcs": [self.here, self.id], "cuts": [30], "path": "chain"}
        apart = [{**serving, "name": "Pool B", "pcs": [self.here], "cuts": []},
                 {**serving, "name": "Pool C", "pcs": [self.id], "cuts": []}]
        body = json.dumps({"v": 1, "pools": [serving], "standby": []}).encode()
        self.assertEqual(self.post_check(url, body)[0], 404)
        p = self.pool("https://127.0.0.1:1")
        self.assertEqual(self.post_check(url, body, "text/plain")[0], 415)
        self.assertEqual(self.post_check(url, b"[]"), (400, {"error": {"message": pool.BAD_LAYOUT}}))
        stale = json.dumps({"v": 1, "pools": [{**serving, "model": "other"}]}).encode()
        self.assertEqual(self.post_check(url, stale), (409, {"error": {"type": "layout_stale", "message": pool.STALE}}))
        self.assertFalse(Path(self.tmp, "pools.json").exists())
        p.asked_at = time.time()
        self.assertEqual(self.post_check(url, body), (200, {"ok": True}))
        self.assertEqual(p.asked_at, 0.0)
        for pools, applied in (([serving], [True]), ([{**serving, "cuts": [20]}], [False]), (apart, [False, False])):
            body = json.dumps({"v": 1, "pools": pools, "standby": []}).encode()
            self.assertEqual(self.post_check(url, body)[0], 200, pools)
            got = p.view()
            self.assertEqual([(x["name"], x["applied"]) for x in got["pools"]],
                             [(x["name"], a) for x, a in zip(pools, applied)])
        self.assertEqual(sorted(f.name for f in Path(self.tmp).iterdir() if f.name.startswith("pools")), ["pools.json"])

    def checked(self, p: pool.Pool, body: dict) -> dict:
        """The check `body` asks for, started and waited for: GET /pool's "check" after it."""
        self.assertEqual(p.start_check(body)[0], 200)
        t0 = time.time()
        while p.check["running"] and time.time() - t0 < 120:
            time.sleep(0.1)
        return p.view()["check"]

    def test_a_check_tests_its_pair_and_keeps_every_other_result(self):
        other = {**self.check["links"][0], "b": "ffffffffffffffff"}
        self.check["links"].append(other)
        Path(self.tmp, "check.json").write_text(json.dumps(self.check))
        p = self.pool(self.agent())
        self.assertEqual(self.checked(p, {"pair": [self.here, self.id]}),
                         {"running": False, "round": 1, "rounds": 1, "error": None, "failed": 0, "pairs": 1})
        saved = pool_check.read_results(Path(self.tmp, "check.json"))
        self.assertIn(other, saved["links"])
        pair = [e for e in saved["links"] if {e["a"], e["b"]} == {self.here, self.id}]
        self.assertEqual((len(pair), pair[0]["kind"], pair[0]["rtt_ms"]["n"]), (1, "lan", 20))
        self.assertGreaterEqual(pair[0]["at"], self.now)
        self.assertEqual(saved["pcs"][self.id]["info"]["gpus"][0]["name"], "RTX 3080")
        self.assertEqual(p.start_check({}), (200, {"ok": True, "pairs": 0}))

    def test_a_failed_test_keeps_what_was_measured(self):
        p, path = self.pool("https://127.0.0.1:1"), Path(self.tmp, "check.json")
        ended = {"running": False, "error": None, "failed": 1, "pairs": 1}
        got = self.checked(p, {"pair": [self.here, self.id]})
        self.assertEqual({k: got[k] for k in ended}, ended)
        saved = pool_check.read_results(path)
        self.assertEqual((saved["links"], saved["pcs"][self.id]), (self.check["links"], self.check["pcs"][self.id]))
        path.write_text(json.dumps({**self.check, "links": []}))
        got = self.checked(p, {"pair": [self.here, self.id]})
        self.assertEqual({k: got[k] for k in ended}, ended)
        self.assertEqual([e.get("error") for e in pool_check.read_results(path)["links"]], ["refused"])

    def test_a_check_that_dies_says_it_stopped(self):
        p = self.pool("https://127.0.0.1:1")
        with mock.patch.object(pool_check, "check_links", side_effect=RuntimeError("boom")), \
                contextlib.redirect_stdout(io.StringIO()) as log:
            got = self.checked(p, {"pair": [self.here, self.id]})
        self.assertEqual((got["running"], got["error"]), (False, pool.STOPPED))
        self.assertIn("boom", log.getvalue())

    def test_a_pc_approved_here_is_tested_by_itself_once(self):
        """Not while an apply runs or a request is served, then once; a pair still untested after it (a failed test)
        is not started again by itself."""
        Path(self.tmp, "check.json").write_text(json.dumps({**self.check, "links": []}))
        p = self.pool("https://127.0.0.1:1")
        g = p.gather()
        p.untested.add(self.id)
        with mock.patch.object(pool.Pool, "run_check") as run:
            p.doing = {"what": "apply"}
            p.test_new(g)
            p.doing, self.svc.status["busy"] = None, True
            p.test_new(g)
            self.svc.status["busy"] = False
            self.assertEqual((run.call_count, p.untested), (0, {self.id}))
            for _ in range(2):
                p.test_new(g)
                wait_free(p)
        run.assert_called_once_with(g, {frozenset((self.here, self.id))})
        self.assertEqual((p.untested, p.pairs_to_test({}, g)), (set(), {frozenset((self.here, self.id))}))

    def test_a_pc_that_needs_a_test_is_tested_with_its_links_current(self):
        self.check["pcs"][self.id]["at"] = self.now - 8 * 86400
        Path(self.tmp, "check.json").write_text(json.dumps(self.check))
        p = self.pool("https://127.0.0.1:1")
        self.assertEqual(p.pairs_to_test({}, p.gather()), {frozenset((self.here, self.id))})

    def test_the_route(self):
        httpd = serve(self.svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        url = f"http://127.0.0.1:{httpd.server_address[1]}/pool"
        with self.assertRaises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(url, timeout=10)
        self.assertEqual(e.exception.code, 404)
        e.exception.close()
        self.pool("https://127.0.0.1:1")
        with urllib.request.urlopen(url, timeout=10) as r:
            self.assertEqual(json.loads(r.read())["self"], self.here)
        self.svc.api_key = "k"
        with self.assertRaises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(url, timeout=10)
        self.assertEqual(e.exception.code, 401)
        e.exception.close()

    def estimated(self, answer: dict | None, stderr: str = "", between=None) -> tuple[dict, list, str]:
        """GET /pool's answer with made-up measured GPU times, the planner faked to print `answer` (exit 2 with
        `stderr` when None), the clock held, `between()` called between the two refreshes: the answer, the planner's
        calls and the server's log."""
        gpu = {"layers": 30, "rows_ms": [9.0, 0.0], "pf_layer_ms": 2.0, "pf_layer_chunk_ms": 1.0}
        made_up = {"pcs": {self.here: {**gpu, "role": "main"}, self.id: {**gpu, "role": "worker"}}}
        calls = []

        def planner(exe, path, timeout=None):
            calls.append(Path(path).read_text())
            return subprocess.CompletedProcess([exe], 2 if answer is None else 0, json.dumps(answer), stderr)
        p = self.pool(self.agent(), FACTS)
        with mock.patch.object(pool.Pool, "measured", return_value=made_up), \
                mock.patch.object(pool_estimate, "plan_split", planner), \
                mock.patch.object(pool, "time", types.SimpleNamespace(time=lambda: float(self.now))), \
                contextlib.redirect_stdout(io.StringIO()) as log:
            p.view()
            wait_idle(p)
            if between:
                between()
            p.asked_at = 0.0
            got = p.view()
            wait_idle(p)
        return got, calls, log.getvalue()

    def test_estimate_is_kept_not_made_per_request(self):
        nodes = [{"name": self.here, "ms": 9.0}, {"name": self.id, "ms": 5.4}]
        got, calls, _ = self.estimated({"ok": True, "decode_tok_s": 40.0, "prompt_ms": 1000.0, "window_ms": 20.0,
                                        "inputs": {"window_tokens": 2.0}, "nodes": nodes})
        est = got["pools"][0]["estimate"]
        self.assertEqual((est["ok"], est["prose_tok_s"]), (True, [40.0, 40.0]))
        self.assertEqual(len(calls), len(pool_estimate.RUNS))
        self.assertEqual([x["room"] for x in got["pcs"]], [48, 48])

    def test_serving_and_a_renamed_pool_share_one_estimate(self):
        """The saved pool that equals the serving layout and "serving" are one estimate, and renaming the pool asks
        the planner nothing new."""
        saved = {"name": "Pool Z", "model": "m", "pcs": [self.here, self.id], "cuts": [30], "path": "chain"}

        def write(name: str) -> None:
            Path(self.tmp, "pools.json").write_text(json.dumps({"v": 1, "pools": [{**saved, "name": name}]}))
        write("Pool Z")
        nodes = [{"name": self.here, "ms": 9.0}, {"name": self.id, "ms": 5.4}]
        got, calls, _ = self.estimated({"ok": True, "decode_tok_s": 40.0, "prompt_ms": 1000.0, "window_ms": 20.0,
                                        "inputs": {"window_tokens": 2.0}, "nodes": nodes}, between=lambda: write("Pool Y"))
        [named] = got["pools"]
        self.assertEqual((named["name"], named["applied"], named["estimate"]["ok"]), ("Pool Y", True, True))
        self.assertEqual(got["serving"], {"model": "m", "pcs": [self.here, self.id], "cuts": [30], "path": "chain",
                                          "estimate": named["estimate"], "measured": None,
                                          "workers": {self.id: "gone"},
                                          "line": pool.NO_WORKER.format(pcs="Server 2", how=pool_apply.RESTART),
                                          "not_serving": True})
        self.assertEqual(len(calls), len(pool_estimate.RUNS))

    def test_nothing_measured_reads_needs_test(self):
        p = self.pool(self.agent(), FACTS)
        p.view()
        wait_idle(p)
        est = p.view()["pools"][0]["estimate"]
        self.assertEqual((est["ok"], est["why"]), (False, "needs test"))
        self.assertIn(self.here, est["untested"])
        self.assertIn(self.id, est["untested"])

    def test_the_serving_pool_never_reads_as_not_fitting(self):
        why = f"{self.id}'s RAM cannot hold the experts of layers 30-47 (40.0 GiB, 24.0 GiB free)"
        got, _, log = self.estimated({"ok": False, "why": why})
        est = got["pools"][0]["estimate"]
        self.assertEqual((est["ok"], est["why"]), (False, "needs test"))
        self.assertIn(why, log)

    def test_a_drafts_reason_names_each_pc(self):
        """The planner names a PC by its id; a draft's reason in GET /pool names it as the cluster file does."""
        Path(self.tmp, "pools.json").write_text(json.dumps({"v": 1, "pools": [
            {"name": "Pool B", "model": "m", "pcs": [self.here, self.id], "cuts": [32], "path": "chain"}]}))
        why = "{}'s RAM cannot hold the experts of layers 32-47 (40.0 GiB, 24.0 GiB free)"
        got, _, _ = self.estimated({"ok": False, "why": why.format(self.id)})
        self.assertEqual(got["pools"][0]["estimate"]["why"], why.format("Server 2"))

    def test_a_failed_planner_says_only_so(self):
        said = "strata: --plan-split FACTS: line 3: layer_ms must be one whole number"
        got, _, log = self.estimated(None, f"loading\n{said}\n")
        self.assertEqual(got["pools"][0]["estimate"]["why"], pool_estimate.FAILED)
        self.assertIn(said, log)
        self.assertNotIn("line 3", json.dumps(got))



S1, S2, S3 = "9f2c41d07a3be118", "40c1e2aa90b7d355", "c3a1f0e29b7d4c58"
RUN_2 = json.loads((Path(__file__).parent / "fixtures" / "pool_run_2.json").read_text(encoding="utf-8"))
RUN_2_LINK = {"a": S1, "b": S2, "at": 0, "kind": "lan", "region": None,
              "rtt_ms": {"median": 0.283, "p90": 0.366, "loss": 0.0, "n": 20},
              "mbit": {"1": [772.3, 785.7], "8": [917.7, 888.1], "32": [931.5, 878.8]}}
RUN_2_INFO = {S1: {**SAVED, "gpus": [{"name": "RTX 3070", "vram_mib": 8192}, {"name": "RTX 3080", "vram_mib": 10240}],
                   "ram_mib": 62162},
              S2: {**SAVED, "gpus": [{"name": "RTX 5070", "vram_mib": 12227}], "ram_mib": 30623}}
MODEL = {"layers": 48, "slot_bytes": 1, "layer_arena_bytes": 1, "session_layer_bytes": 1, "drafter_row_bytes": 20480,
         "prompt_chunk": 2944}
ENGINE_ARGS = ["--prefill", "2944", "--spec", "4", "--spec-min-p", "0.5", "--mtp", "/data/mtp/rt", "--layer-split",
               "30", "--remote-stage", "127.0.0.1:7841"]


def fake_planner(exe, path, timeout=None):
    """A stand-in planner: 10 ms a window per layer_ms unit on each PC and run 2's network, 0.28 + 0.9058 ms a row
    (what the real planner gives on run 2's link with no fixed cost per crossing), a prompt of 1 ms a token."""
    text = Path(path).read_text(encoding="utf-8").splitlines()
    model = dict(x.split("=", 1) for x in text if not x.startswith(("node=", "calib ")))
    nodes = [dict(w.split("=", 1) for w in x.split()) for x in text if x.startswith("node=")]
    ms = [10.0 * float(n["layer_ms"]) for n in nodes]
    rows = float(model.get("window_rows", 1)) * float(model.get("row_bytes", 51216)) / 51216
    window, n = sum(ms) + 0.28 + 0.9058 * rows, float(model.get("window_tokens", 1))
    answer = {"ok": True, "nodes": [{"name": x["node"], "ms": m} for x, m in zip(nodes, ms)], "window_ms": window,
              "decode_tok_s": n * 1000 / window, "prompt_ms": float(model["prompt_tokens"]),
              "inputs": {"window_tokens": n}}
    return subprocess.CompletedProcess([exe], 0, json.dumps(answer), "")


class MeasuredTest(unittest.TestCase):
    """What a serving two-PC chain measured, from the pool run of 2026-11-27 (fixtures/pool_run_2.json: its timing
    lines and request records, numbers only): Server 1 the main with layers 0-29, Server 2 the worker with 30-47."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.log = Path(self.tmp, "main-engine.log")
        self.log.write_text("\n".join(RUN_2["log"]) + "\n", encoding="utf-8")
        self.now = int(time.time())
        for p in (mock.patch.object(sn, "gpu_info", return_value=GPUS), mock.patch.object(pool, "FIRST_WAIT_S", 10.0)):
            p.start()
            self.addCleanup(p.stop)

    def server(self, exe: str = "strata", env: dict | None = None, args: list | None = None,
               history: list | None = None, added: tuple = ()) -> pool.Pool:
        """A Pool of a server whose engine ran run 2 (its history `history`, all of run 2 by default), check.json
        holding run 2's link and both PCs' facts.  `args` are the run config's "args" (its "pool_args" are
        ENGINE_ARGS), `added` what the server added to them at the engine's start."""
        engine = types.SimpleNamespace(spawn=(exe, (args or ENGINE_ARGS) + list(added), None, str(self.log),
                                              {"STRATA_REMOTE_TIMING": "1"} if env is None else env, False, None),
                                       gen=1, log_path=str(self.log), first_log_start=0, log_start=0, stage_err=None)
        svc = types.SimpleNamespace(engine=engine, model="m", api_key="", status_lock=threading.Lock(), status={},
                                    loaded=lambda: True,
                                    history=RUN_2["history"] if history is None else history,
                                    stages=stages.StageMonitor())
        results = {"v": 1, "pcs": {p: {"name": p, "at": self.now, "info": i} for p, i in RUN_2_INFO.items()},
                   "links": [{**RUN_2_LINK, "at": self.now}]}
        self.g = {"keys": "", "here": S1, "pcs": [(S1, "Server 1", None, True), (S2, "Server 2", {"agent": ""}, True)],
                  "serving": {"pcs": [S1, S2], "cuts": [30], "path": "chain"},
                  "pools": [{"name": "Pool A", "model": "m", "pcs": [S1, S2], "cuts": [30], "path": "chain"}],
                  "standby": [], "approved": {S1, S2}, "results": results}
        p = pool.Pool(svc, Path(self.tmp, "cluster.json"), MODEL, [30],
                      {"args": args or ENGINE_ARGS, "pool_args": ENGINE_ARGS, "pool_node_facts": {"kv_host_layer": 7}})
        patcher = mock.patch.object(p, "gather", return_value=self.g)
        patcher.start()
        self.addCleanup(patcher.stop)
        return p

    def answer(self, p: pool.Pool, planner=fake_planner) -> tuple[dict, str]:
        """GET /pool's answer after a refresh that gathered and estimated: the answer and the server's log."""
        with mock.patch.object(pool_estimate, "plan_split", planner) if planner else contextlib.nullcontext(), \
                contextlib.redirect_stdout(io.StringIO()) as log:
            p.view()
            wait_idle(p)
            got = p.view()
        return got, log.getvalue()

    def test_the_main_is_priced_by_the_card_it_serves_on(self):
        """Server 1 lists its RTX 3070 first and serves on its RTX 3080 (its run config's card 1); the 3070 only holds
        a helper cache, which the Monitor watches.  The serving pool and a draft both give the planner the 3080's VRAM
        alone for it."""
        p, texts = self.server(), []
        p.config["gpu"], p.svc.gpu_indices = 1, [1, 0]
        self.g["main"] = {"cards": p.main_cards()}
        self.g["pools"].append({"name": "Pool B", "model": "m", "pcs": [S1, S2], "cuts": [32], "path": "chain"})
        self.answer(p)

        def planner(exe, path, timeout=None):
            texts.append(Path(path).read_text(encoding="utf-8"))
            return fake_planner(exe, path)
        p.estimates, p.asked_at = {}, 0.0
        self.answer(p, planner)
        lines = [x for t in texts for x in t.splitlines()]
        self.assertEqual(sorted({x for x in lines if x.startswith("at=")}), ["at=30", "at=32"])
        mains = [x for x in lines if x.startswith(f"node={S1} ")]
        self.assertTrue(mains)
        for line in mains:
            self.assertIn(f"vram_room={10240 * 2**20} ", line)

    def test_the_main_pc_on_its_larger_second_card_is_as_before(self):
        """An RTX 3070 8 GB as card 0 and an RTX 3080 10 GB as card 1, only card 1 in use (CUDA numbers it 0): the
        default card, the first card's VRAM reserve, the "gpu" the pool sends and the results key are one card's,
        as before the order rule."""
        p = self.server()
        p.config["gpu"] = 1
        gpus = [{**GPUS[0], "name": "RTX 3070", "vram_mib": 8192, "sms": 46, "cuda": 1},
                {**GPUS[0], "sms": 68, "cuda": 0}]
        self.assertEqual([sn.served_gpus(gpus), sn.served_gpus(gpus, p.main_cards()), sn.served_gpus(gpus, [1], [1]),
                          sn.worker_cards({"gpu": [1]}, gpus, None)], [[1]] * 4)
        self.assertEqual(sn.vram_reserve([], 6144, gpus, cards=[1]), ["--vram-reserve-mib", "4096"])
        before = p.key(S1, "main")
        p.card_sets = {S1: pool.cards_in_use({"gpus": gpus}, {"cards": p.main_cards()})}
        self.assertEqual((p.card_sets[S1], p.key(S1, "main")), ([1], before))

    def test_a_figure_counts_only_for_the_card_set_it_was_measured_on(self):
        """Server 2 measured run 2 on one card; once it uses two its key names them and run 2's figure is not its
        own, while Server 1, still on one card, keeps its figure and its key as before."""
        p = self.server()
        self.answer(p)
        layout, now = {"pcs": [S1, S2], "cuts": [30]}, int(time.time())
        self.assertEqual(sorted(p.measured(layout, now, p.current(self.g), {})["pcs"]), sorted([S1, S2]))
        p.card_sets = {S1: [1], S2: [0, 1]}
        self.assertEqual((p.key(S2, "worker")["cards"], "cards" in p.key(S1, "main")), ([0, 1], False))
        self.assertEqual(list(p.measured(layout, now, p.current(self.g), {})["pcs"]), [S1])

    def test_each_pc_lists_its_cards_and_what_each_runs(self):
        """GET /pool's "cards": Server 1 serves layers 0-29 and the head on its second card (its first only holds a
        helper cache), Server 2 30-47 on its only one.  Nothing is lent out of use or measured yet."""
        p = self.server()
        p.config["gpu"], p.svc.gpu_indices = 1, [1, 0]
        self.g["main"] = {"cards": p.main_cards()}
        x4 = {**GPUS[0], "name": "RTX 3070", "vram_mib": 8192, "pcie_width": "4"}
        with mock.patch.object(sn, "gpu_info", return_value=[x4, GPUS[0]]):
            got = {x["id"]: x["cards"] for x in self.answer(p)[0]["pcs"]}
        none = {"free_mib": None, "lender_off": False, "link_gbps": None, "link_at": None}
        on, out = {"owner_on": True, "use": True}, {"owner_on": False, "use": False}
        slot = {"pcie_gen": "4", "pcie_width_max": "16", **none}
        self.assertEqual(got[S1], [{"index": 0, "name": "RTX 3070", "vram_mib": 8192, "pcie_width": "4", **slot,
                                    **out, "layers": None, "head": False},
                                   {"index": 1, "name": "RTX 3080", "vram_mib": 10240, "pcie_width": "16", **slot,
                                    **on, "layers": [0, 30], "head": True}])
        self.assertEqual(got[S2], [{"index": 0, "name": "RTX 5070", "vram_mib": 12227, "pcie_gen": None,
                                    "pcie_width": None, "pcie_width_max": None, **none, **on,
                                    "layers": [30, 48], "head": False}])

    def test_each_card_shows_the_layers_it_runs(self):
        """Server 1 runs layers 0-11 on its RTX 3070 and 12-29 with the head on its RTX 3080 (its run config's "gpu" and
        --layer-split 12,30), Server 2 its layers on the card nodes.json names.  Server 1 is stale while its pick is
        one card, and not once its pick is both.  The engine asks for checkpoints."""
        args = [*ENGINE_ARGS[:9], "12,30", "--split-device", "1", *ENGINE_ARGS[10:], "--prompt-cache", "3"]
        p = self.server(args=args)
        p.config["gpu"], p.run_config = [0, 1], Path(self.tmp, "main.json")
        Path(self.tmp, "nodes.json").write_text(json.dumps([{"agent": "https://192.0.2.12:7840", "gpu": [0]}]))
        x4 = {**GPUS[0], "name": "RTX 3070", "vram_mib": 8192, "pcie_width": "4"}
        self.g["pcs"][1] = (S2, "Server 2", {"agent": "https://192.0.2.12:7840"}, True)
        self.g["runs"] = p.runs(S1, args, {S1: {"gpus": [x4, GPUS[0]]}, S2: {"gpus": [GPUS[0]]}}, self.g["pcs"])
        self.assertEqual(self.g["runs"], {S1: ([0, 1], [12]), S2: ([0], [])})
        for pick, stale in (([1], True), ([0, 1], False)):
            self.g["main"] = {"cards": pick}
            with mock.patch.object(sn, "gpu_info", return_value=[x4, GPUS[0]]):
                got, _ = self.answer(p)
            main = got["pcs"][0]
            self.assertEqual([(c["layers"], c["head"]) for c in main["cards"]], [([0, 12], False), ([12, 30], True)])
            self.assertEqual((main["stale_limit"], got["checkpoints"]), (stale, True))
        self.assertEqual([c["layers"] for c in got["pcs"][1]["cards"]], [[30, 48]])

    def test_a_pool_main_runs_only_the_cards_its_split_names(self):
        """A two-card main whose run config's "gpu" lists both cards serves a pool with --layer-split 30 and no
        --split-device: its engine runs on its first card alone, so that is what it runs and what keys its figures."""
        p = self.server()
        p.config["gpu"] = [0, 1]
        x4 = {**GPUS[0], "name": "RTX 3070", "vram_mib": 8192}
        self.assertEqual(p.runs(S1, ENGINE_ARGS, {S1: {"gpus": [x4, GPUS[0]]}}, [])[S1], ([0], []))
        self.assertEqual(p.runs(S1, [*ENGINE_ARGS[:9], "12,30", "--split-device", "1", *ENGINE_ARGS[10:]],
                                {S1: {"gpus": [x4, GPUS[0]]}}, [])[S1], ([0, 1], [12]))

    def test_the_main_pcs_transfer_speed_comes_from_its_engine_log(self):
        """Server 1's engine runs on its card 1 and printed its probe at its start: GET /pool gives it on that card,
        and the file beside the cluster file keeps it."""
        self.log.write_text("strata generate: PCIe probe: 25.7 GB/s host->device (best of 25.7) -> pcie_frac 0.55\n"
                            + "\n".join(RUN_2["log"]) + "\n", encoding="utf-8")
        p = self.server()
        p.config["gpu"] = 1
        self.g["main"] = {"cards": p.main_cards()}
        with mock.patch.object(sn, "gpu_info", return_value=[{**GPUS[0], "name": "RTX 3070"}, GPUS[0]]):
            cards = next(x for x in self.answer(p)[0]["pcs"] if x["id"] == S1)["cards"]
        self.assertEqual([(c["link_gbps"], type(c["link_at"])) for c in cards], [(None, type(None)), (25.7, int)])
        self.assertEqual(sn.card_links(Path(self.tmp, sn.LINKS_FILE))["1"][0], 25.7)

    def test_a_main_that_names_no_card_gets_the_speed_of_cuda_0s_card(self):
        self.log.write_text("strata generate: PCIe probe: 25.7 GB/s host->device (best of 25.7) -> pcie_frac 0.55\n"
                            + "\n".join(RUN_2["log"]) + "\n", encoding="utf-8")
        p = self.server()
        self.g["main"] = {"cards": p.main_cards()}
        with mock.patch.object(sn, "gpu_info", return_value=[{**GPUS[0], "name": "RTX 3070"}, {**GPUS[0], "cuda": 0}]):
            cards = next(x for x in self.answer(p)[0]["pcs"] if x["id"] == S1)["cards"]
        self.assertEqual([c["link_gbps"] for c in cards], [None, 25.7])

    def test_a_main_on_two_cards_maps_cuda_n_as_its_run_config_orders_them(self):
        """A run config written by hand runs the larger card 0 as CUDA0 and card 1 as CUDA1: each speed goes to the
        card that ran it, not to the order the pool would pick.  A number the PC does not have is left out."""
        self.log.write_text("strata generate: PCIe probe: 25.7 GB/s host->device (best of 25.7) -> pcie_frac 0.55\n"
                            "strata generate: layer split: CUDA1 PCIe probe 6.2 GB/s (best of 6.2) -> pcie_frac 0.17\n"
                            + "\n".join(RUN_2["log"]) + "\n", encoding="utf-8")
        p = self.server()
        p.config["gpu"] = [0, 1]
        self.g["main"] = {"cards": p.main_cards()}
        p.main_links([GPUS[0], {**GPUS[0], "name": "RTX 3070", "vram_mib": 8192}])
        self.assertEqual({k: v[0] for k, v in sn.card_links(Path(self.tmp, sn.LINKS_FILE)).items()},
                         {"0": 25.7, "1": 6.2})
        p.config["gpu"], p.links_run = [5, 1], None
        p.main_links([GPUS[0], {**GPUS[0], "name": "RTX 3070", "vram_mib": 8192}])
        self.assertEqual({k: v[0] for k, v in sn.card_links(Path(self.tmp, sn.LINKS_FILE)).items()},
                         {"0": 25.7, "1": 25.7})

    def test_run_2_figures(self):
        """The figures match run 2 worked out by hand: the main 7.831 ms a row, the worker 3.40 + 0.816 ms a row through
        the samples of decode windows, the prompt fits of 19 chunk lines, the counts per kind, and what the pool itself
        measured."""
        p = self.server()
        got, log = self.answer(p)
        main = p.measured({"pcs": [S1, S2], "cuts": [30]}, int(time.time()), p.current(self.g), {})
        figs = main["pcs"]
        self.assertEqual(figs[S1], {"role": "main", "layers": 30, "rows_ms": [0.0, 7.8311], "rows": [2.59, 3.833],
                                    "pf_layer_ms": 8.1725, "pf_layer_chunk_ms": 15.9105, "long_prompts": True,
                                    "short_reads": True})
        self.assertEqual(figs[S2], {"role": "worker", "layers": 18, "rows_ms": [3.3986, 0.8159], "rows": [1, 4],
                                    "pf_layer_ms": 5.8526, "pf_layer_chunk_ms": 9.8623, "long_prompts": True})
        self.assertEqual({k: [round(v, 4) for v in c.values()] for k, c in main["counts"].items()},
                         {"prose": [2.0796, 2.8774], "code": [3.2328, 3.7866]})
        self.assertEqual(got["pools"][0]["measured"], {"prose_tok_s": 66.72, "code_tok_s": 81.17,
                                                       "first_token_s": 0.53, "prompt_4k_s": 3.59,
                                                       "prompt_30k_s": 14.73})
        est = got["pools"][0]["estimate"]
        self.assertEqual((est["ok"], est["assumed"]), (True, []))
        self.assertNotIn("has no measured figure", log)
        lines = Path(self.tmp, pool.RESULTS).read_text(encoding="utf-8")
        self.assertEqual(len(lines.splitlines()), 2)
        for word in ("/data", "127.0.0.1", "Server 1", "Server 2", self.tmp, "story"):
            self.assertNotIn(word, lines)
        p.asked_at = 0.0
        self.answer(p)
        self.assertEqual(len(Path(self.tmp, pool.RESULTS).read_text(encoding="utf-8").splitlines()), 2)

    def test_requests_from_before_the_engine_was_ready_are_not_counted(self):
        """The same engine run, but every request started before its engine said READY (a layout from before): the
        pool's own figure is absent, not mixed; started after it, they count."""
        history = [{**r, "time": 1000.0} for r in RUN_2["history"]]
        for ready, prose in ((2000.0, None), (500.0, 66.72)):
            with self.subTest(ready=ready):
                p = self.server(history=history)
                p.svc.engine.ready_at = ready
                got, _ = self.answer(p)
                self.assertEqual((got["pools"][0]["measured"] or {}).get("prose_tok_s"), prose)
                Path(self.tmp, pool.RESULTS).unlink(missing_ok=True)

    def test_a_weakened_engine_is_not_measured(self):
        """An engine started weaker than its own arguments (StrataEngine.cautious) adds no line, and the log says why
        once; one whose arguments an apply set anew does."""
        p = self.server()
        engine = p.svc.engine
        engine.cautious = (engine.spawn, ("strata", [], None, None, {}, False, None))
        _, log = self.answer(p)
        p.asked_at = 0.0
        _, again = self.answer(p)
        self.assertEqual((log.count("runs with weaker settings"), again.count("runs with weaker settings")), (1, 0))
        self.assertFalse(Path(self.tmp, pool.RESULTS).exists())
        p.asked_at = 0.0
        engine.spawn = (engine.spawn[0], list(engine.spawn[1]), *engine.spawn[2:])
        self.answer(p)
        self.assertEqual(len(pool.read_lines(Path(self.tmp, pool.RESULTS))), 2)

    def test_a_member_that_serves_nothing_is_on_standby(self):
        """A member that joined but serves nothing (made-up ids): the cluster file lists Server 2 and PC 3, and
        stage_tune.py start started Server 2 alone.  Server 1 and Server 2 are the pool as before, measured and
        estimated, and PC 3 is on standby with its facts and links kept.  A run config without "pool_members" reads as
        every PC serving, and a started member that left the cluster file does not break the answer."""
        p = self.server()
        nodes = [{"name": name, "fingerprint": pc + "0" * 48, "agent": "https://127.0.0.1:1"}
                 for name, pc in (("Server 2", S2), ("PC 3", S3))]
        Path(self.tmp, "cluster.json").write_text(json.dumps({"tls_dir": self.tmp, "nodes": nodes}))
        results, pc3 = self.g["results"], {"gpus": [{"name": "RTX 5080", "vram_mib": 16303}], "ram_mib": 63081}
        results["pcs"][S3] = {"name": "PC 3", "at": self.now, "info": {**SAVED, **pc3}}
        results["links"] += [{**RUN_2_LINK, "a": a, "b": S3, "at": self.now,
                              "rtt_ms": {**RUN_2_LINK["rtt_ms"], "median": ms}} for a, ms in ((S1, 1.001), (S2, 0.56))]
        Path(self.tmp, "check.json").write_text(json.dumps(results))
        p.config["pool_members"] = [S2]
        p.gather.side_effect = lambda: pool.Pool.gather(p)
        with mock.patch.object(sn, "own_id", return_value=S1), mock.patch.object(sn, "accepted_certs"), \
                mock.patch.object(sn, "fingerprints", return_value={n["fingerprint"] for n in nodes}):
            got, _ = self.answer(p)
            self.assertEqual(([x["id"] for x in got["pcs"]], len(got["links"]), got["standby"]),
                             ([S1, S2, S3], 3, [S3]))
            [serving] = got["pools"]
            self.assertEqual((serving["pcs"], serving["cuts"], serving["applied"]), ([S1, S2], [30], True))
            self.assertEqual((serving["estimate"]["ok"], serving["estimate"]["assumed"]), (True, []))
            lines = pool.read_lines(Path(self.tmp, pool.RESULTS))
            self.assertEqual([(x["key"]["pc"], x["layout"]["pcs"]) for x in lines], [(S1, [S1, S2]), (S2, [S1, S2])])
            del p.config["pool_members"]
            p.asked_at = 0.0
            got, _ = self.answer(p)
            self.assertEqual((got["pools"][0]["pcs"], got["pools"][0]["estimate"]["why"], got["standby"]),
                             ([S1, S2, S3], "cuts do not match the PCs", []))
            p.config["pool_members"], p.cuts = [S2, "ffffffffffffffff"], [30, 40]
            got, _ = self.answer(p)
            self.assertEqual((got["pools"][0]["pcs"], got["pools"][0]["cuts"], got["standby"]),
                             ([S1, S2, "ffffffffffffffff"], [30, 40], [S3]))
            p.cuts = [30]
            for name, members in (("upper case", [S2.upper()]), ("this PC's own id", [S1, S2, S2]),
                                  ("empty or not text", ["", 5, None, S2])):
                with self.subTest(name):
                    p.config["pool_members"] = members
                    got = p.view()
                    self.assertEqual((got["pools"][0]["pcs"], got["standby"]), ([S1, S2], [S3]))

    def test_a_chain_of_three_is_not_measured_and_says_so_once(self):
        """Three PCs serve: nothing is written to RESULTS, and the log says why once for the engine run."""
        p = self.server()
        self.g["serving"] = {"pcs": [S1, S2, S3], "cuts": [20, 36], "path": "chain"}
        _, log = self.answer(p)
        p.asked_at = 0.0
        _, again = self.answer(p)
        said = "serves a chain of 3 PCs, and this build measures a chain of two PCs only"
        self.assertEqual((log.count(said), again.count(said)), (1, 0))
        self.assertFalse(Path(self.tmp, pool.RESULTS).exists())

    def test_a_made_up_pc_takes_the_figure_of_a_pc_with_its_gpu(self):
        """In its role and with "like"; none when no PC of `like` was measured in that role."""
        p = self.server()
        self.answer(p)
        now, current = int(time.time()), p.current(self.g)
        real = p.measured({"pcs": [S1, S2]}, now, current, {})
        got = p.measured({"pcs": [S1, "new-1"]}, now, current, {}, {"new-1": [S1, S2]})
        self.assertEqual(got["pcs"], {S1: real["pcs"][S1], "new-1": {**real["pcs"][S2], "like": S2}})
        self.assertEqual(got["counts"], real["counts"])
        with contextlib.redirect_stdout(io.StringIO()):
            got = p.measured({"pcs": ["new-1", S1]}, now, current, {}, {"new-1": [S2]})
            said = set(p.said)
            for pc in ("new-2", "new-3", "new-4"):
                self.assertEqual(p.measured({"pcs": [pc]}, now, current, {}, {pc: []}), {"pcs": {}})
        self.assertEqual(list(got["pcs"]), [])
        self.assertEqual(p.said, said)
        self.assertFalse([m for m in said if m.startswith("new-")])

    def test_the_fit_probe_finds_the_planners_reason(self):
        """A layout without a GPU time asks again with stand-ins and the rooms kept: the planner's no-fit reason, or
        still "needs test" when it fits; a missing link calls no planner."""
        calls, room = [], pool.reserve(RUN_2_INFO[S2], {}, {"kv_host_layer": 7})
        why = f"{S2}'s RAM cannot hold the experts of layers 0-47"

        def planner(exe, path, timeout=None):
            text = Path(path).read_text(encoding="utf-8")
            calls.append(text)
            if f"ram_room={room['ram_room']}" in text and "kv_host_layer=7" in text and "layer_ms=1.0" in text:
                return subprocess.CompletedProcess([exe], 3, json.dumps({"ok": False, "why": why}), "")
            return fake_planner(exe, path)
        results = {"v": 1, "pcs": {p: {"at": self.now, "info": i} for p, i in RUN_2_INFO.items()},
                   "links": [{**RUN_2_LINK, "at": self.now}]}
        with mock.patch.object(pool_estimate, "plan_split", planner), contextlib.redirect_stdout(io.StringIO()):
            for layout, rooms, want in (({"pcs": [S2], "cuts": []}, {S2: room}, why),
                                        ({"pcs": [S2], "cuts": []}, {}, "needs test"),
                                        ({"pcs": [S1, "new-1"], "cuts": [30]}, {S1: room}, "needs test")):
                est = pool_estimate.estimate("strata", MODEL, layout, results, {}, self.now)
                got = pool.probed("strata", MODEL, layout, results, est, rooms, self.now, {})
                self.assertEqual((got["ok"], got["why"], got["untested"]), (False, want, est["untested"]))
        self.assertEqual(len(calls), 1 + len(pool_estimate.RUNS))
        ok = {"ok": True, "why": None}
        self.assertIs(pool.probed("strata", MODEL, {"pcs": [S1]}, results, ok, {}, self.now, {}), ok)

    def what_if(self, p: pool.Pool, body: dict) -> tuple[int, dict, list]:
        """POST /pool/estimate's (status, answer) for `body`, with the stand-in planner, and the FACTS it was sent."""
        calls = []

        def planner(exe, path, timeout=None):
            calls.append(Path(path).read_text(encoding="utf-8"))
            return fake_planner(exe, path)
        with mock.patch.object(pool_estimate, "plan_split", planner), contextlib.redirect_stdout(io.StringIO()):
            return *p.what_if(body), calls

    def test_a_what_if_of_the_serving_layout_is_get_pools_estimate(self):
        """No keep, no K/V copies; nothing written, no agent asked, no state changed."""
        p = self.server()
        got, _ = self.answer(p)
        files = {f: f.read_bytes() for f in Path(self.tmp).iterdir()}
        state = json.dumps([p.estimates, p.lines, p.seen, p.live], sort_keys=True)
        with mock.patch.object(p, "ask") as ask, mock.patch.object(pool, "gaps") as gaps:
            status, answer, calls = self.what_if(p, {"rows": [{"pcs": [S1, S2]}]})
        self.assertEqual((status, answer), (200, {"v": 1, "estimates": [got["pools"][0]["estimate"]]}))
        gaps.assert_not_called()
        self.assertTrue(calls)
        for text in calls:
            self.assertNotIn("kv_host_layer", text)
            self.assertIn(f"ram_room={62162 * 2**20}", text)
        ask.assert_not_called()
        self.assertEqual({f: f.read_bytes() for f in Path(self.tmp).iterdir()}, files)
        self.assertEqual(json.dumps([p.estimates, p.lines, p.seen, p.live], sort_keys=True), state)

    def test_a_draft_is_estimated_as_its_what_if_row(self):
        """A saved pool at cut 28 is a draft: its estimate is POST /pool/estimate's row of the same PCs and cut, keep
        included, and "serving" still holds the serving layout's own estimate.  While a request is served the draft
        waits: it keeps what it had and is estimated at the next refresh once the server is idle."""
        p = self.server()
        self.g["pools"] = [{"name": "Draft", "model": "m", "pcs": [S1, S2], "cuts": [28], "path": "chain"}]
        p.svc.status["busy"] = True
        got, _ = self.answer(p)
        self.assertEqual((got["pools"][0]["applied"], got["pools"][0]["estimate"]), (False, None))
        self.assertTrue(got["serving"]["estimate"]["ok"])
        p.svc.status["busy"], p.asked_at = False, 0.0
        got, _ = self.answer(p)
        status, answer, calls = self.what_if(p, {"rows": [{"pcs": [S1, S2], "cuts": [28]}]})
        self.assertEqual((status, answer["estimates"]), (200, [got["pools"][0]["estimate"]]))
        self.assertIn("cut", answer["estimates"][0]["assumed"])
        self.assertIn(f"ram_room={(30623 - pool.RAM_KEEP_MIB) * 2**20}", calls[0])
        self.assertNotEqual(got["serving"]["estimate"], got["pools"][0]["estimate"])

    def test_a_draft_that_starts_serving_is_estimated_again(self):
        """The draft at cut 28 is applied by hand (the engine restarted with that split): its estimate is worked out
        again the serving way, without the what-if keep, not kept from when it was a draft."""
        p = self.server()
        self.g["pools"] = [{"name": "Draft", "model": "m", "pcs": [S1, S2], "cuts": [28], "path": "chain"}]
        self.answer(p)
        calls = []

        def planner(exe, path, timeout=None):
            calls.append(Path(path).read_text(encoding="utf-8"))
            return fake_planner(exe, path)
        self.g["serving"]["cuts"], p.cuts, p.asked_at = [28], [28], 0.0
        got, _ = self.answer(p, planner)
        self.assertTrue(got["pools"][0]["applied"])
        self.assertTrue(calls)
        self.assertTrue(all(f"ram_room={30623 * 2**20}" in text for text in calls))

    def test_made_up_pcs_and_typed_links(self):
        """A made-up 5070 takes Server 2's worker figure; a typed relay replaces the measured LAN link; a made-up GPU
        no PC has needs a test.  Every PC holds the keep and the K/V copies."""
        p = self.server()
        self.answer(p)
        p.live.clear()
        new = [{"id": "new-1", "gpu": "RTX 5070", "vram_mib": 12288, "ram_mib": 32768},
               {"id": "new-2", "gpu": "RTX 4090", "vram_mib": 24564, "ram_mib": 65536}]
        links = [{"a": S1, "b": "new-1", "ping_ms": 20, "mbit": [300, 300]},
                 {"a": S1, "b": "new-2", "ping_ms": 20, "mbit": [300, 300]}]
        status, answer, calls = self.what_if(p, {"new": new, "links": links, "rows": [
            {"pcs": [S1, "new-1"], "cuts": [30]}, {"pcs": [S1, "new-2"], "cuts": [30]}]})
        made, unknown = answer["estimates"]
        self.assertEqual((status, made["ok"], made["band"]), (200, True, "direct"))
        self.assertEqual([(w["pc"], w["source"], w.get("like")) for w in made["working"]],
                         [(S1, "measured", None), ("new-1", "assumed", S2), (None, "assumed", None),
                          (None, "assumed", None)])
        self.assertEqual((made["untested"], made["assumed"][-2:]),
                         (["new-1", f"{S1}-new-1"], ["same GPU", "typed link"]))
        self.assertEqual(made["prose_tok_s"][0], made["prose_tok_s"][1])
        for word in ("lan=0", "up_mbit=300", "delay=10.00", f"ram_room={(62162 - 8704) * 2**20} ",
                     f"ram_room={(32768 - 6144) * 2**20} ", "kv_host_layer=7"):
            self.assertIn(word, calls[0])
        self.assertEqual((unknown["ok"], unknown["why"], unknown["assumed"]), (False, "needs test", []))
        self.assertIn("new-2", unknown["untested"])
        status, answer, calls = self.what_if(p, {"links": [{"a": S2, "b": S1, "ping_ms": 30, "mbit": [100, 50],
                                                            "kind": "relayed"}], "rows": [{"pcs": [S1, S2]}]})
        relayed = answer["estimates"][0]
        self.assertEqual((relayed["band"], relayed["assumed"][-1:], relayed["untested"]), ("relayed", ["typed link"],
                                                                                           [f"{S2}-{S1}"]))
        self.assertAlmostEqual(relayed["prose_tok_s"][1], relayed["prose_tok_s"][0] * 1.5, delta=0.01)
        self.assertIn(f"link={S1}:{S2} up_mbit=50 down_mbit=100 delay=15.00 lan=0", calls[0])
        self.assertIn("kv_host_layer=7", calls[0])

    def with_server_3(self) -> pool.Pool:
        """A Pool of run 2 after a refresh, with Server 3 added: approved, Server 2's GPU, a tested relayed link to
        Server 1, never served."""
        p = self.server()
        self.answer(p)
        p.live.clear()
        self.g["pcs"].append((S3, "Server 3", {"agent": ""}, True))
        self.g["approved"].add(S3)
        self.g["results"]["pcs"][S3] = {"name": S3, "at": self.now, "info": RUN_2_INFO[S2]}
        self.g["results"]["links"].append({**RUN_2_LINK, "b": S3, "at": self.now, "kind": "relayed"})
        return p

    def test_a_pc_that_never_served_takes_the_figure_of_its_gpu(self):
        """Server 3's row is worked out from Server 2's worker figure, marked assumed.  Without the link, or with its
        GPU unknown, it still needs a test."""
        p = self.with_server_3()
        row = {"rows": [{"pcs": [S1, S3], "cuts": [30]}]}
        est = self.what_if(p, row)[1]["estimates"][0]
        self.assertEqual((est["ok"], est["band"], est["assumed"][-1:]), (True, "relayed", ["same GPU"]))
        self.assertEqual([(w["pc"], w["source"], w.get("like")) for w in est["working"][:2]],
                         [(S1, "measured", None), (S3, "assumed", S2)])
        self.g["results"]["links"].pop()
        self.assertEqual(self.what_if(p, row)[1]["estimates"][0]["why"], "needs test")
        self.g["results"]["links"].append({**RUN_2_LINK, "b": S3, "at": self.now, "kind": "relayed"})
        self.g["results"]["pcs"][S3] = {"name": S3, "at": self.now, "info": {**SAVED, "gpus": []}}
        self.assertEqual(self.what_if(p, row)[1]["estimates"][0]["why"], "needs test")

    def test_no_figure_is_taken_without_a_matching_gpu_in_use_on_an_approved_pc(self):
        """A PC with two cards uses the one CUDA numbers 0, else its first: here the RTX 5070 Ti."""
        five, other = {"name": "RTX 5070", "vram_mib": 12227}, {"name": "RTX 5070 Ti", "vram_mib": 12227}
        for pc, change in ((S3, {"gpus": [other]}), (S3, {"gpus": [{**five, "vram_mib": 16384}]}),
                           (S3, {"gpus": [other, five]}), (S2, {"gpus": [other, five]}), (S2, None)):
            with self.subTest(pc=pc, change=change):
                p = self.with_server_3()
                if change is None:
                    self.g["pcs"][1] = (S2, "Server 2", {"agent": ""}, False)
                    self.g["approved"].discard(S2)
                else:
                    entry = self.g["results"]["pcs"][pc]
                    self.g["results"]["pcs"][pc] = {**entry, "info": {**entry["info"], **change}}
                est = self.what_if(p, {"rows": [{"pcs": [S1, S3], "cuts": [30]}]})[1]["estimates"][0]
                self.assertEqual((est["why"], est["assumed"]), ("needs test", []))

    def test_a_pcs_own_figure_wins(self):
        """Server 2 keeps its own figure beside its twin Server 3.  With Server 2's figure gone and Server 3 holding
        one, the serving layout's row and a row at another cut both take Server 3's."""
        p = self.with_server_3()
        est = self.what_if(p, {"rows": [{"pcs": [S1, S2], "cuts": [28]}]})[1]["estimates"][0]
        self.assertEqual((est["working"][1]["source"], "like" in est["working"][1], "same GPU" in est["assumed"]),
                         ("measured", False, False))
        real = p.figure_of
        with mock.patch.object(p, "figure_of", side_effect=lambda src, *a: (None, None, "none") if src == S2
                               else real(S2 if src == S3 else src, *a)):
            serving, other = self.what_if(p, {"rows": [{"pcs": [S1, S2]}, {"pcs": [S1, S2], "cuts": [28]}]})[1][
                "estimates"]
        self.assertEqual((serving["ok"], serving["working"][1].get("like"), serving["assumed"][-1:]),
                         (True, S3, ["same GPU"]))
        self.assertEqual((other["ok"], other["working"][1].get("like")), (True, S3))

    def test_the_serving_layout_takes_a_figure_of_its_gpu(self):
        """GET /pool's serving estimate takes Server 3's figure while Server 2 has none, marked assumed as a draft's
        is.  With Server 2's own figure it is the same as without any twin."""
        p = self.with_server_3()
        real, p.asked_at = p.figure_of, 0.0
        with mock.patch.object(p, "figure_of", side_effect=lambda src, *a: (None, None, "none") if src == S2
                               else real(S2 if src == S3 else src, *a)):
            est = self.answer(p)[0]["serving"]["estimate"]
        self.assertEqual((est["ok"], est["working"][1]["source"], est["working"][1].get("like"), est["assumed"][-1:]),
                         (True, "assumed", S3, ["same GPU"]))
        p.asked_at = 0.0
        own = self.answer(p)[0]["serving"]["estimate"]
        p.estimates.clear()
        with mock.patch.object(p, "twins", return_value={}):
            p.asked_at = 0.0
            self.assertEqual(self.answer(p)[0]["serving"]["estimate"], own)
        self.assertNotIn("like", own["working"][1])

    def test_a_draft_is_estimated_again_once_a_pc_with_its_gpu_has_a_figure(self):
        """The draft holding Server 3 needs a test while Server 2 has no figure, and gets one at the next refresh
        after Server 2's appears, with nothing else changed."""
        p = self.with_server_3()
        self.g["pools"].append({"name": "Draft", "model": "m", "pcs": [S1, S3], "cuts": [30], "path": "chain"})
        real, p.asked_at = p.figure_of, 0.0
        with mock.patch.object(p, "figure_of", side_effect=lambda src, *a: (None, None, "none")
                               if src == S2 else real(src, *a)):
            got, _ = self.answer(p)
        self.assertEqual(got["pools"][1]["estimate"]["why"], "needs test")
        p.asked_at = 0.0
        got, _ = self.answer(p)
        self.assertEqual((got["pools"][1]["estimate"]["ok"], got["pools"][1]["estimate"]["assumed"][-1:]),
                         (True, ["same GPU"]))

    def test_the_log_gives_a_pcs_own_reason_for_no_figure(self):
        p = self.with_server_3()
        with mock.patch.object(p, "figure_of", side_effect=lambda src, *a: (None, None, f"reason of {src}")),                 contextlib.redirect_stdout(io.StringIO()) as log:
            p.measured({"pcs": [S1, S3], "cuts": [30]}, self.now, {}, {S3: "Server 3"}, {S3: [S3, S2]})
        self.assertIn(f"Server 3 has no measured figure as the worker yet: reason of {S3}", log.getvalue())
        self.assertNotIn(f"reason of {S2}", log.getvalue())

    def test_rows_are_priced_as_apply_would_run_the_layout(self):
        """Server 2 off the LAN gets bf16 rows, as apply would write them, and on the LAN fp32, even when the facts
        were read with bf16.  A format set in the run config is kept either way, unless it is a bf16 that start wrote
        itself ("pool_rows")."""
        p = self.server()
        self.answer(p)
        row = {"rows": [{"pcs": [S1, S2], "cuts": [28]}]}
        bf16_env = {"STRATA_REMOTE_ROWS": "bf16"}
        for host, cfg, facts, bf16 in (("100.64.0.2", {}, {}, True), ("192.0.2.10", {}, {}, False),
                                       ("192.0.2.10", {}, {"row_bytes": 25608, "prompt_row_bytes": 20480}, False),
                                       ("100.64.0.2", {"env": {"STRATA_REMOTE_ROWS": "fp32"}}, {}, False),
                                       ("192.0.2.10", {"env": bf16_env}, {}, True),
                                       ("192.0.2.10", {"env": bf16_env, "pool_rows": "bf16"}, {}, False),
                                       ("100.64.0.2", {"env": bf16_env, "pool_rows": "bf16"}, {}, True)):
            with self.subTest(host=host, cfg=cfg, facts=facts):
                self.g["pcs"][1] = (S2, "Server 2", {"agent": "", "host": host}, True)
                p.written, p.facts = {**p.config, "env": {}, **cfg}, {**MODEL, **facts}
                calls = self.what_if(p, row)[2]
                self.assertTrue(calls)
                self.assertEqual({"prompt_row_bytes=20480" in text for text in calls}, {bf16})

    def test_each_host_name_is_looked_up_once_per_call_and_refresh(self):
        """Three rows and then a refresh with two drafts: each PC's name is looked up once each time, and the
        address it gives (off the LAN) prices the rows as bf16."""
        p = self.with_server_3()
        self.g["pcs"][1] = (S2, "Server 2", {"agent": "", "host": "pc2.example"}, True)
        self.g["pcs"][2] = (S3, "Server 3", {"agent": "", "host": "pc3.example"}, True)
        looked = []

        def lookup(host, *a, **k):
            looked.append(host)
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("100.64.0.2", 0))]
        rows = [{"pcs": [S1, S2], "cuts": [28]}, {"pcs": [S1, S2], "cuts": [26]}, {"pcs": [S1, S3], "cuts": [30]}]
        with mock.patch.object(stage_tune.socket, "getaddrinfo", lookup), mock.patch.object(p, "read_all"):
            calls = self.what_if(p, {"rows": rows})[2]
            self.assertEqual(sorted(looked), ["pc2.example", "pc3.example"])
            self.assertTrue(all("prompt_row_bytes=20480" in text for text in calls))
            looked.clear()
            self.g["pools"] += [{"name": n, "model": "m", "pcs": r["pcs"], "cuts": r["cuts"], "path": "chain"}
                                for n, r in zip(("A2", "A3"), rows[1:])]
            p.asked_at = 0.0
            self.answer(p)
        self.assertEqual(sorted(looked), ["pc2.example", "pc3.example"])

    def test_the_serving_layout_is_priced_with_the_facts_it_started_with(self):
        """GET /pool's estimate and the serving layout's what-if row keep the saved facts' row sizes, on or off the
        LAN."""
        p = self.server()
        self.answer(p)
        p.facts = {**MODEL, "prompt_row_bytes": 12345}
        for host in ("192.0.2.10", "100.64.0.2"):
            with self.subTest(host=host):
                self.g["pcs"][1] = (S2, "Server 2", {"agent": "", "host": host}, True)
                calls, p.asked_at = [], 0.0

                def planner(exe, path, timeout=None):
                    calls.append(Path(path).read_text(encoding="utf-8"))
                    return fake_planner(exe, path)
                with mock.patch.object(p, "read_all"):
                    self.answer(p, planner)
                calls += self.what_if(p, {"rows": [{"pcs": [S1, S2]}]})[2]
                self.assertTrue(calls)
                self.assertTrue(all("prompt_row_bytes=12345" in text for text in calls))

    def test_this_pcs_keep_comes_from_the_main_block(self):
        """The cluster file's "main" block holds this PC's ram_keep_mib."""
        p = self.server()
        self.answer(p)
        self.g["main"] = {"ram_keep_mib": 2048}
        _, _, calls = self.what_if(p, {"rows": [{"pcs": [S1]}]})
        self.assertIn(f"ram_room={(62162 - 2048) * 2**20} ", calls[0])

    def test_an_older_run_config_says_the_kv_copies_are_left_out(self):
        """Once per server run, when the run config has no "pool_node_facts"."""
        p = self.server()
        p.node_facts = {}
        with mock.patch.object(pool_estimate, "plan_split", fake_planner), \
                contextlib.redirect_stdout(io.StringIO()) as log:
            p.what_if({"rows": [{"pcs": [S2]}]})
            p.what_if({"rows": [{"pcs": [S1]}]})
        self.assertEqual(log.getvalue().count('leave out the K/V copies: the run config has no "pool_node_facts"'), 1)

    def test_a_pair_without_a_link_needs_a_test(self):
        """Server 1 and a made-up PC are not neighbours in this row and have no link."""
        p = self.server()
        self.answer(p)
        new = [{"id": "new-1", "gpu": "RTX 5070", "vram_mib": 12288, "ram_mib": 32768}]
        links = [{"a": S2, "b": "new-1", "ping_ms": 1, "mbit": [900, 900]}]
        status, answer, _ = self.what_if(p, {"new": new, "links": links,
                                             "rows": [{"pcs": [S1, S2, "new-1"], "cuts": [20, 34]}]})
        est = answer["estimates"][0]
        self.assertEqual((status, est["ok"], est["why"]), (200, False, "needs test"))
        self.assertIn(f"{S1}-new-1", est["untested"])

    def test_a_planner_failure_stops_the_rest_and_busy_gets_409(self):
        p = self.server()
        self.answer(p)
        calls = []

        def broken(exe, path, timeout=None):
            calls.append(path)
            return subprocess.CompletedProcess([exe], 2, "", "bad facts")
        rows = [{"pcs": [S1, S2], "cuts": [29]}, {"pcs": [S1, S2], "cuts": [31]}, {"pcs": [S2]}]
        with mock.patch.object(pool_estimate, "plan_split", broken), contextlib.redirect_stdout(io.StringIO()):
            status, answer = p.what_if({"rows": rows})
        self.assertEqual((status, [x["why"] for x in answer["estimates"]], len(calls)),
                         (200, [pool_estimate.FAILED] * 3, 1))
        busy = (409, {"error": {"type": "request_running", "message": pool.SERVING}})
        with mock.patch.object(p, "serving", side_effect=[False, True]), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(p.what_if({"rows": [{"pcs": [S2]}, {"pcs": [S2]}]}), busy)
        p.svc.status["queued"] = 1
        self.assertEqual(p.what_if({"rows": [{"pcs": [S2]}]}), busy)
        p.svc.status.clear()
        with p.estimating:
            self.assertEqual(p.what_if({"rows": [{"pcs": [S2]}]}),
                             (409, {"error": {"type": "estimate_running", "message": pool.ESTIMATING}}))

    def test_a_huge_number_answers_400(self):
        """A whole number past what a float holds, or an absurd float, is refused before anything reads it."""
        p = self.server()
        pc = {"id": "new-1", "gpu": "RTX 5070", "vram_mib": 12288, "ram_mib": 32768}
        link = {"a": S1, "b": S2, "ping_ms": 20, "mbit": [300, 300]}
        rows = [{"pcs": [S1, "new-1"], "cuts": [30]}]
        for body in ({"links": [{**link, "ping_ms": 10**400}], "rows": [{"pcs": [S1, S2]}]},
                     {"links": [{**link, "mbit": [300, 10**400]}], "rows": [{"pcs": [S1, S2]}]},
                     {"new": [{**pc, "ram_mib": 10**400}], "rows": rows},
                     {"new": [{**pc, "vram_mib": 10**400}], "rows": rows},
                     {"links": [{**link, "ping_ms": 1e300}], "rows": [{"pcs": [S1, S2]}]}):
            self.assertEqual(p.what_if(body), (400, {"error": {"message": pool.BAD_ESTIMATE}}))

    def test_one_best_row_a_call(self):
        """A second best row, or cuts of another word, answers 400."""
        p = self.server()
        for rows in ([{"pcs": [S1, S2], "cuts": "best"}, {"pcs": [S2, S1], "cuts": "best"}],
                     [{"pcs": [S1, S2], "cuts": "worst"}]):
            self.assertEqual(p.what_if({"rows": rows}), (400, {"error": {"message": pool.BAD_ESTIMATE}}))

    def test_what_makes_no_figure_says_why_once(self):
        few = [r for r in RUN_2["history"] if r["output_tokens"] < 300]
        for history, env, args, said in (
                ([], None, None, "as the main yet: nothing measured"),
                (few, None, None, "as the main yet: 66 of 200 windows measured"),
                (None, {}, None, "runs without STRATA_REMOTE_TIMING=1"),
                (None, None, ENGINE_ARGS + ["--spec", "3"], "other --spec than"),
                (None, None, ENGINE_ARGS + ["--kv", "q8"], "other --kv than")):
            with self.subTest(said=said):
                self.log.write_text("\n".join(RUN_2["log"]) + "\n" if history != [] else "", encoding="utf-8")
                Path(self.tmp, pool.RESULTS).unlink(missing_ok=True)
                p = self.server(env=env, args=args, history=history)
                got, log = self.answer(p)
                self.assertEqual(got["pools"][0]["estimate"]["why"], "needs test")
                self.assertEqual(log.count(said), 1, log)

    def test_what_the_server_adds_and_a_moved_split_do_not_block(self):
        for args, added in ((None, ["--draft-costs", "/data/costs/m-1a2b.costs", "--vision", "/data/v.gguf"]),
                            (ENGINE_ARGS + ["--layer-split", "24"], [])):
            with self.subTest(args=args, added=added):
                Path(self.tmp, pool.RESULTS).unlink(missing_ok=True)
                got, log = self.answer(self.server(args=args, added=added))
                self.assertEqual((got["pools"][0]["estimate"]["ok"], got["pools"][0]["estimate"]["assumed"]),
                                 (True, []))
                self.assertNotIn("pool_args", log)

    def test_short_reads_are_summed_over_looks(self):
        """A 60-token prompt read as a chunk, its chunk line in one look and its request in the next, reads false; a
        50-token prompt read as windows stays true after an 80-token one that left a chunk line."""
        long = [r for r in RUN_2["history"] if r["output_tokens"] >= 300 and not 50 <= r["prompt_read"] <= 64]

        def prompt(n: int) -> dict:
            return {"finish": "stop", "output_tokens": 10, "drafts_accepted": 0, "drafts_offered": 0,
                    "decode_ms": 100.0, "prompt_ms": 300.0, "prompt_read": n, "prompt_total": n, "pictures": 0,
                    "id": f"p{n}", "gen": 1}

        def chunk(n: int) -> str:
            return f"strata prefill: layers 0-29, chunk T={n} at 0: own 300 ms, waited 0 ms for the previous send (CUDA0), CPU share busy\n"

        other_card = "strata prefill: CUDA0 layers 0-1, chunk T=50 at 0: own 30 ms, CPU share held\n"
        for looks, want in (([[], [chunk(60)], [prompt(60)]], False),
                            ([[prompt(50), other_card], [prompt(80), chunk(80)]], True)):
            with self.subTest(want=want):
                Path(self.tmp, pool.RESULTS).unlink(missing_ok=True)
                self.log.write_text("\n".join(RUN_2["log"]) + "\n", encoding="utf-8")
                p = self.server(history=list(long))
                for look in looks:
                    p.svc.history.extend(x for x in look if isinstance(x, dict))
                    with open(self.log, "a", encoding="utf-8") as f:
                        f.writelines(x for x in look if isinstance(x, str))
                    p.asked_at = 0.0
                    self.answer(p)
                got = p.measured({"pcs": [S1, S2], "cuts": [30]}, int(time.time()), p.current(self.g), {})
                self.assertIs(got["pcs"][S1]["short_reads"], want)

    def test_figures_that_no_longer_count(self):
        p = self.server()
        self.answer(p)
        path = Path(self.tmp, pool.RESULTS)
        lines = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
        path.write_text("".join(json.dumps({**x, "at": x["at"] - 8 * 86400}) + "\n" for x in lines), encoding="utf-8")
        self.log.write_text("", encoding="utf-8")
        q = self.server(history=[])
        got, log = self.answer(q)
        self.assertEqual(got["pools"][0]["estimate"]["why"], "needs test")
        self.assertIn("its figures no longer count (age)", log)
        self.assertIsNone(got["pools"][0]["measured"])

    def test_lines_it_does_not_understand_are_skipped(self):
        p = self.server()
        self.answer(p)
        path = Path(self.tmp, pool.RESULTS)
        good = path.read_text(encoding="utf-8").splitlines()
        main = json.loads(good[0])
        bad = ["not json", "[1]", json.dumps({**main, "v": 2}), json.dumps({**main, "layers": 0}),
               json.dumps({**main, "sums": {**main["sums"], "windows": "many"}}),
               json.dumps({**main, "sums": {**main["sums"], "main": 5}})]
        path.write_text("\n".join(good + bad) + "\n", encoding="utf-8")
        lines = pool.read_lines(path)
        self.assertEqual(len(lines), 3)
        line, _ = pool.gathered(lines, main["key"], int(time.time()), None)
        self.assertEqual(line["sums"]["windows"], main["sums"]["windows"])

    def test_the_trim_keeps_every_key(self):
        """Past LINES_MAX lines a busy key keeps the lines that hold KEEP_WINDOWS, the other key keeps its own, a line
        too old to count goes and one stamped a minute ahead stays."""
        p = self.server()
        self.answer(p)
        path = Path(self.tmp, pool.RESULTS)
        main, _ = pool.read_lines(path)
        old = {**main, "key": {**main["key"], "engine": "0" * 12}, "at": main["at"] - 8 * 86400}
        ahead = {**main, "key": {**main["key"], "engine": "f" * 12}, "at": main["at"] + 60}
        pool.write_lines(path, [old, ahead] + [main] * 1000)
        self.assertEqual([x["key"]["role"] for x in pool.read_lines(path)], ["worker", "main", "main", "main"])
        self.assertIn(ahead, pool.read_lines(path))
        self.assertEqual(list(Path(self.tmp).glob("*.tmp")), [])

    def test_a_failing_estimate_keeps_the_others(self):
        p = self.server()
        self.g["pools"].append({"name": "Pool B", "model": "m", "pcs": [S2, S1], "cuts": [18], "path": "chain"})
        real = pool_estimate.estimate

        def estimate(exe, model, layout, *rest):
            if layout["pcs"][0] == S1:
                raise ValueError("a bad figure")
            return real(exe, model, layout, *rest)
        with mock.patch.object(pool_estimate, "estimate", estimate):
            got, log = self.answer(p)
        self.assertEqual([x["estimate"] and x["estimate"]["why"] for x in got["pools"]], [None, "needs test"])
        self.assertIn("Pool A's estimate failed: ValueError('a bad figure')", log)

    @unittest.skipUnless(os.environ.get("STRATA_PLAN_EXE"), "needs STRATA_PLAN_EXE: a strata that runs --plan-split")
    def test_run_2_through_the_real_planner(self):
        """The estimate of run 2's own layout from its own figures: decode within 0.1% of the measured 66.72 and 81.17
        tok/s (circular: the main's figure comes from those requests; code reads 81.12, -0.06%), the 3,804- and
        30,114-token prompts within 12% of the measured 3.587 and 14.733 s."""
        got, _ = self.answer(self.server(os.environ["STRATA_PLAN_EXE"]), None)
        est = got["pools"][0]["estimate"]
        print(f"run 2 by the server's figures: prose {est['prose_tok_s']}, code {est['code_tok_s']}, first token "
              f"{est['first_token_s']}, 4K {est['prompt_4k_s']}, 30K {est['prompt_30k_s']}, assumed {est['assumed']}")
        self.assertEqual((est["ok"], est["assumed"]), (True, []))
        self.assertLessEqual(abs(est["prose_tok_s"][0] / 66.72 - 1), 0.001)
        self.assertEqual(est["code_tok_s"][0], 81.12)
        self.assertLessEqual(abs(est["prompt_4k_s"][0] / 3.5874 - 1), 0.12)
        self.assertLessEqual(abs(est["prompt_30k_s"][0] / 14.733 - 1), 0.12)


RUN_3 = json.loads((Path(__file__).parent / "fixtures" / "pool_run_3.json").read_text(encoding="utf-8"))
RUN_5 = json.loads((Path(__file__).parent / "fixtures" / "pool_run_5.json").read_text(encoding="utf-8"))


def saved_pool(run: dict, cut: int = 30, exe: str = "") -> tuple[pool.Pool, dict]:
    """A Pool of Server 1 and Server 2 serving at `cut` from a saved run (its RESULTS lines, check.json and model
    facts, moved to now) and Pool.gather's answer for it."""
    shift = int(time.time()) - run["end"]
    engine = types.SimpleNamespace(spawn=(exe, [], None, None, {}, False, None))
    svc = types.SimpleNamespace(engine=engine, model="m", status_lock=threading.Lock(), status={})
    p = pool.Pool(svc, "cluster.json", run["facts"], [cut], {"pool_node_facts": run["node_facts"]})
    p.lines = [{**x, "at": x["at"] + shift, "key": p.key(x["key"]["pc"], x["key"]["role"])} for x in run["lines"]]
    check = run["check"]
    results = {"v": 1, "pcs": {k: {**v, "at": v["at"] + shift} for k, v in check["pcs"].items()},
               "links": [{**e, "at": e["at"] + shift} for e in check["links"]]}
    serving = {"pcs": [S1, S2], "cuts": [cut], "path": "chain"}
    return p, {"here": S1, "pcs": [(S1, "Server 1", None, True), (S2, "Server 2", {}, True)], "serving": serving,
               "pools": [{"name": "Pool A", "model": "m", **serving}], "approved": {S1, S2}, "results": results}


class Run5Test(unittest.TestCase):
    """Two cuts of the same two PCs, measured one after the other (fixtures/pool_run_5.json: the RESULTS lines,
    check.json and model facts, numbers only): Server 1 and Server 2 served at cut 30, then at cut 32.  Cut 32's lines
    hold prompt chunks of one size only."""

    def test_a_served_cut_is_priced_from_its_own_lines(self):
        """The serving cut 30 takes its own lines though cut 32's are newer.  Cut 32's own lines give no figure and a
        cut never served (31) has none, so both take the newest layout that gives one: cut 30's."""
        p, g = saved_pool(RUN_5)
        now = int(time.time())
        for cut in (30, 32, 31):
            got = p.measured({"pcs": [S1, S2], "cuts": [cut]}, now, {}, {})
            self.assertEqual([(f["layers"], f["rows_ms"]) for f in got["pcs"].values()],
                             [(30, [0.0, 7.7443]), (18, [3.1104, 0.8831])], cut)

    def other_cut(self, measured_at: int, cut: int) -> tuple[dict, dict]:
        """The estimate of `cut` by the real planner from the figures measured at `measured_at` (cut 32's prompt fit
        from cut 30's chunks, as its lines hold one chunk size), and what `cut` itself measured."""
        exe, now = os.environ["STRATA_PLAN_EXE"], int(time.time())
        p, g = saved_pool(RUN_5)
        got = {"pcs": {}}
        for pc, role in ((S1, "main"), (S2, "worker")):
            line, chunks = (pool.gathered(p.lines, p.key(pc, role), now, None, {"pcs": [S1, S2], "cuts": [c]})[0]
                            for c in (measured_at, 30))
            sums = {**line["sums"], **{k: chunks["sums"][k] for k in ("chunks", "deepest")}}
            got["pcs"][pc] = pool.figure({**line, "sums": sums}, role)[0]
            got["counts"] = got.get("counts") or pool.counts(sums)
        est = pool_estimate.estimate(exe, RUN_5["facts"], {"pcs": [S1, S2], "cuts": [cut], "path": "chain"},
                                     g["results"], got, now)
        main, _ = pool.gathered(p.lines, p.key(S1, "main"), now, None, {"pcs": [S1, S2], "cuts": [cut]})
        seen = pool.seen(main["sums"])
        print(f"run 5, cut {cut} from cut {measured_at}'s figures: " + ", ".join(
            f"{k} {est[k][0]} (measured {seen[k]})" for k in pool_estimate.FIGURES) + f", assumed {est['assumed']}")
        return est, seen

    @unittest.skipUnless(os.environ.get("STRATA_PLAN_EXE"), "needs STRATA_PLAN_EXE: a strata that runs --plan-split")
    def test_cut_32_from_cut_30s_figures(self):
        """The planner's 65.19 / 80.80 tok/s, 0.56, 3.49 and 15.13 s (the prompts with 0.115 s added); decode within
        5% and the first token and 4K prompt within 12% of what cut 32 measured."""
        est, seen = self.other_cut(30, 32)
        self.assertEqual({k: est[k][0] for k in pool_estimate.FIGURES},
                         {"prose_tok_s": 65.19, "code_tok_s": 80.8, "first_token_s": 0.56, "prompt_4k_s": 3.61,
                          "prompt_30k_s": 15.25})
        for k, band in (("prose_tok_s", 0.05), ("code_tok_s", 0.05), ("first_token_s", 0.12), ("prompt_4k_s", 0.12)):
            self.assertLessEqual(abs(est[k][0] / seen[k] - 1), band, k)

    @unittest.skipUnless(os.environ.get("STRATA_PLAN_EXE"), "needs STRATA_PLAN_EXE: a strata that runs --plan-split")
    def test_cut_30_from_cut_32s_figures(self):
        """The planner's 67.17 / 81.36 tok/s, within 5% of what cut 30 measured."""
        est, seen = self.other_cut(32, 30)
        self.assertEqual((est["prose_tok_s"][0], est["code_tok_s"][0]), (67.17, 81.36))
        for k in ("prose_tok_s", "code_tok_s"):
            self.assertLessEqual(abs(est[k][0] / seen[k] - 1), 0.05, k)

    def best(self, body: dict, run: dict = RUN_5) -> list[dict]:
        """POST /pool/estimate's rows for `body` by the real planner, from `run`'s lines (all of RUN_5's by default),
        Server 1 and Server 2 serving at cut 30.  The search's FACTS go in self.search."""
        p, g = saved_pool(run, 30, os.environ["STRATA_PLAN_EXE"])
        real, self.search = pool_estimate.plan_split, []

        def planner(exe, path, timeout=None):
            text = Path(path).read_text(encoding="utf-8")
            self.search += [text] if "first_min=" in text else []
            return real(exe, path, timeout)
        with mock.patch.object(p, "gather", return_value=g), mock.patch.object(pool_estimate, "plan_split", planner), \
                contextlib.redirect_stdout(io.StringIO()):
            status, answer = p.what_if(body)
        self.assertEqual(status, 200)
        for est in answer["estimates"]:
            print(f"run 5 row: {est.get('layout')} " + (", ".join(f"{k} {est[k]}" for k in pool_estimate.FIGURES)
                                                         if est["ok"] else est["why"]) + f", assumed {est['assumed']}")
        return answer["estimates"]

    @unittest.skipUnless(os.environ.get("STRATA_PLAN_EXE"), "needs STRATA_PLAN_EXE: a strata that runs --plan-split")
    def test_the_best_row_of_the_two_servers_is_what_serves(self):
        """With the 6 GiB keep the search from cut 30 (first_min 27) picks cut 30, though cut 32's lines are newer,
        and the row equals the serving layout's: the planner's 67.04 / 83.33 tok/s, 0.55 s, 3.464 and 14.375 s (the
        prompts with 0.115 s added)."""
        best, fixed = self.best({"rows": [{"pcs": [S1, S2], "cuts": "best"}, {"pcs": [S1, S2], "cuts": [30]}]})
        self.assertEqual(best.pop("layout"), {"pcs": [S1, S2], "cuts": [30]})
        self.assertEqual([("first_min=27" in x, "at=" in x) for x in self.search], [(True, False)])
        self.assertEqual(best, fixed)
        self.assertEqual({k: best[k][0] for k in pool_estimate.FIGURES},
                         {"prose_tok_s": 67.04, "code_tok_s": 83.33, "first_token_s": 0.55, "prompt_4k_s": 3.58,
                          "prompt_30k_s": 14.49})

    @unittest.skipUnless(os.environ.get("STRATA_PLAN_EXE"), "needs STRATA_PLAN_EXE: a strata that runs --plan-split")
    def test_the_best_row_after_a_later_cut_still_searches_from_the_serving_cut(self):
        """Lines of a cut 36 measured after the pool went back to cut 30 (cut 30's own, moved) leave the search on
        cut 30: first_min 27, and it picks cut 30."""
        later = [{**x, "at": x["at"] + 600, "layers": 36 if x["key"]["role"] == "main" else 12,
                  "layout": {"pcs": [S1, S2], "cuts": [36]}} for x in RUN_5["lines"] if x["layout"]["cuts"] == [30]]
        run = {**RUN_5, "end": RUN_5["end"] + 600, "lines": RUN_5["lines"] + later}
        [best] = self.best({"rows": [{"pcs": [S1, S2], "cuts": "best"}]}, run)
        self.assertEqual(best["layout"], {"pcs": [S1, S2], "cuts": [30]})
        self.assertIn("first_min=27\n", self.search[0])

    @unittest.skipUnless(os.environ.get("STRATA_PLAN_EXE"), "needs STRATA_PLAN_EXE: a strata that runs --plan-split")
    def test_a_what_if_at_cut_32_takes_cut_30s_figures(self):
        """Cut 32's own lines give no figure, so the row is priced from cut 30's: the same as cut 32 from cut 30's
        figures, marked cut."""
        [est] = self.best({"rows": [{"pcs": [S1, S2], "cuts": [32]}]})
        self.assertEqual(({k: est[k][0] for k in pool_estimate.FIGURES}, est["assumed"]),
                         ({"prose_tok_s": 65.19, "code_tok_s": 80.8, "first_token_s": 0.56, "prompt_4k_s": 3.61,
                           "prompt_30k_s": 15.25}, ["cut"]))

    @unittest.skipUnless(os.environ.get("STRATA_PLAN_EXE"), "needs STRATA_PLAN_EXE: a strata that runs --plan-split")
    def test_the_best_row_with_a_made_up_5070(self):
        """A made-up 5070 on the LAN: Server 1 and the 5070 at cut 28, Server 2 dropped, as the planner gives it:
        68.90 / 85.94 tok/s, 0.53, 3.442 and 13.625 s (the prompts with 0.115 s added).  Behind a slow link the 5070
        is dropped instead, and the row says nothing of it."""
        new = [{"id": "new-1", "gpu": "RTX 5070", "vram_mib": 12288, "ram_mib": 32768}]
        links = [{"a": pc, "b": "new-1", "ping_ms": 0.3, "mbit": [900, 900], "kind": "lan"} for pc in (S1, S2)]
        [est] = self.best({"new": new, "links": links, "rows": [{"pcs": [S1, S2, "new-1"], "cuts": "best"}]})
        self.assertEqual(est["layout"], {"pcs": [S1, "new-1"], "cuts": [28]})
        self.assertEqual({k: est[k][0] for k in pool_estimate.FIGURES},
                         {"prose_tok_s": 68.9, "code_tok_s": 85.94, "first_token_s": 0.53, "prompt_4k_s": 3.56,
                          "prompt_30k_s": 13.74})
        self.assertEqual((est["untested"], est["assumed"][-2:]), (["new-1", f"{S1}-new-1"], ["same GPU", "typed link"]))
        slow = [{**x, "ping_ms": 40, "mbit": [20, 20], "kind": "relayed"} for x in links]
        [est] = self.best({"new": new, "links": slow, "rows": [{"pcs": [S1, S2, "new-1"], "cuts": "best"}]})
        self.assertEqual((est["layout"], est["assumed"]), ({"pcs": [S1, S2], "cuts": [30]}, []))


@unittest.skipUnless(os.environ.get("STRATA_PLAN_EXE"), "needs STRATA_PLAN_EXE: a strata that runs --plan-split")
class WhatIfRun3Test(unittest.TestCase):
    """What-if rows through the real planner, from the end state of the third pool run of 2026-11-27
    (fixtures/pool_run_3.json: its RESULTS lines, check.json and model facts, numbers only), with a kv_host_layer of
    276,825,088 bytes."""

    def test_run_3_what_ifs(self):
        p, g = saved_pool(RUN_3, RUN_3["cuts"][0], os.environ["STRATA_PLAN_EXE"])
        serving = g["pools"][0]
        new = [{"id": "new-1", "gpu": "RTX 5070", "vram_mib": 12288, "ram_mib": 32768},
               {"id": "new-3", "gpu": "RTX 5070", "vram_mib": 12288, "ram_mib": 32768},
               {"id": "new-2", "gpu": "RTX 4090", "vram_mib": 24564, "ram_mib": 65536}]
        links = [{"a": S1, "b": pc, "ping_ms": 20, "mbit": [300, 300], **({"kind": "relayed"} if pc == "new-3" else {})}
                 for pc in ("new-1", "new-3", "new-2")]
        rows = [{"pcs": [S1, S2]}, {"pcs": [S1, "new-1"], "cuts": [30]}, {"pcs": [S1, "new-3"], "cuts": [30]},
                {"pcs": [S1]}, {"pcs": [S2]}, {"pcs": [S1, "new-2"], "cuts": [30]}]
        with mock.patch.object(p, "gather", return_value=g), contextlib.redirect_stdout(io.StringIO()):
            p.make_estimates(g)
            status, answer = p.what_if({"new": new, "links": links, "rows": rows})
        same, made, relayed, one, two, unknown = answer["estimates"]
        for name, est in zip(("serving", "made-up", "relayed", "Server 1", "Server 2", "new GPU"), answer["estimates"]):
            print(f"run 3 what-if, {name}: " + (", ".join(f"{k} {est[k]}" for k in pool_estimate.FIGURES)
                                                 if est["ok"] else est["why"]))
        self.assertEqual((status, same), (200, p.found(serving, g)["estimate"]))
        figures = {k: same[k][0] for k in pool_estimate.FIGURES}
        self.assertEqual(figures, {"prose_tok_s": 67.42, "code_tok_s": 81.28, "first_token_s": 0.55,
                                   "prompt_4k_s": 3.6, "prompt_30k_s": 14.64})
        self.assertEqual({k: made[k] for k in pool_estimate.FIGURES},
                         {"prose_tok_s": [37.71, 37.71], "code_tok_s": [48.82, 48.82], "first_token_s": [0.82, 0.82],
                          "prompt_4k_s": [7.15, 7.15], "prompt_30k_s": [36.0, 36.0]})
        self.assertEqual((made["assumed"][-2:], made["working"][2]["ms"]), (["same GPU", "typed link"], 13.09))
        self.assertEqual((relayed["prose_tok_s"], relayed["code_tok_s"]), ([37.71, 56.57], [48.82, 73.23]))
        self.assertEqual((one["ok"], one["why"]), (False, "Server 1's RAM cannot hold the experts and the K/V copies of "
                                                          "layers 0-47 (56.2 + 3.1 GiB, 52.2 GiB free)"))
        self.assertEqual((two["ok"], two["why"]), (False, "Server 2's RAM cannot hold the experts and the K/V copies of "
                                                          "layers 0-47 (56.2 + 3.1 GiB, 23.9 GiB free)"))
        self.assertEqual((unknown["ok"], unknown["why"]), (False, "needs test"))
        self.assertIn("new-2", unknown["untested"])


class MemoryUseRun3Test(unittest.TestCase):
    """memory_use on the third pool run's facts (fixtures/pool_run_3.json): the main engine at 262144 tokens of
    INT8 K/V, streamed with --kv-resident 32768, Server 1 running layers 0-29 (7 attention layers), Server 2 30-47
    (5)."""

    ARGS = ["--max-context", "262144", "--kv", "int8", "--kv-resident", "32768"]
    NOW = {"used_mib": 7900, "available_mib": 20000, "expert_cache_mib": 4300}

    def use(self, pc: str, span: tuple, main: bool, node_facts: dict | None = None, facts: dict | None = None,
            args: list | None = None, ctx: int | None = 262144) -> dict | None:
        info = RUN_3["check"]["pcs"][pc]["info"]
        info = {**info, "gpus": pool.used_gpus(info, None)}
        return pool.memory_use(info, self.NOW, RUN_3["facts"] if facts is None else facts,
                               RUN_3["node_facts"] if node_facts is None else node_facts, args or self.ARGS, ctx,
                               span, main)

    def test_the_main_pcs_layers_and_cache_add_up_to_its_session_bytes(self):
        """Its cache: 7 x (32768 x 1056 + 262144 x 128) + 262144 x 256 bytes, 519 MiB; its layers the rest of
        session_base_bytes and layers 0-29's session_layer_bytes, 2955 MiB in all.  In RAM: 7 pinned copies of
        kv_host_layer."""
        facts = RUN_3["facts"]
        whole = int(facts["session_base_bytes"]) + sum(map(int, facts["session_layer_bytes"].split(",")[:30]))
        got = self.use(S1, (0, 30), True)
        self.assertEqual(got, {"context": 262144,
                               "vram": {"layers_mib": 2436, "cache_mib": 519, "expert_cache_mib": 4300,
                                        "used_mib": 7900, "total_mib": 8192},
                               "ram": {"layers_mib": 35462, "cache_mib": 1848, "available_mib": 20000,
                                       "total_mib": 62162}})
        self.assertEqual(got["vram"]["layers_mib"] + got["vram"]["cache_mib"], round(whole / 2**20))

    def test_a_worker_keeps_its_whole_kv_on_its_card(self):
        """Its cache: 5 states of 262144 x (1056 + 128) bytes and the position table, 1480 + 64 MiB.  Its layers: the
        planner's charge, session_base_bytes and layers 30-47's session_layer_bytes, less the 6 states it holds
        under the main's args (the base's and 5 of its own, 65 MiB each) and the table, 1479 MiB.  No pinned copy."""
        got = self.use(S2, (30, 48), False)
        self.assertEqual((got["vram"]["cache_mib"], got["vram"]["layers_mib"]), (1544, 1479))
        self.assertEqual((got["ram"]["layers_mib"], got["ram"]["cache_mib"], got["ram"]["total_mib"]),
                         (22125, 0, 30623))

    def test_a_range_without_an_attention_layer_still_has_one_state(self):
        """Layers 0-2 and 0-3 both hold one state, 65 MiB, and the table, 64 MiB; in RAM one 264 MiB copy.  A middle
        worker on 32-34 keeps one whole state, 296 MiB, and the table."""
        for hi in (3, 4):
            got = self.use(S1, (0, hi), True)
            self.assertEqual((got["vram"]["cache_mib"], got["ram"]["cache_mib"]), (129, 264), hi)
        self.assertEqual(self.use(S2, (32, 35), False)["vram"]["cache_mib"], 360)

    def test_a_three_pc_layout_gives_each_pc_its_own_range(self):
        """Cuts 20 and 36: the experts of layers 0-19, 20-35 and 36-47 in RAM; on the cards the main's 5 windowed
        states and the table, then 4 and 3 whole states of 296 MiB and the table.  Cuts that do not give every PC
        its own range give no block."""
        p, _ = saved_pool(RUN_3)
        p.svc.loaded = lambda: False
        p.svc.engine.spawn = ("", self.ARGS, None, None, {}, False, None)
        info = RUN_3["check"]["pcs"][S2]["info"]
        facts = {S1: (RUN_3["check"]["pcs"][S1]["info"], None), S2: (info, {}), S3: (info, {})}
        g = {"here": S1, "serving": {"pcs": [S1, S2, S3], "cuts": [20, 36]}}
        got = p.uses(g, facts)
        self.assertEqual([(got[pc]["ram"]["layers_mib"], got[pc]["vram"]["cache_mib"]) for pc in (S1, S2, S3)],
                         [(23325, 389), (20138, 1248), (14125, 952)])
        p.config["pool_members"] = [S2, S3]
        self.assertEqual(p.uses({**g, "serving": {"pcs": [S1, S2, S3], "cuts": [20]}}, facts), {})

    def test_a_figure_below_zero_gives_no_block(self):
        """Facts read with INT8 against an engine now on fp16 with its whole K/V on the card: -1029 MiB of layers."""
        self.assertIsNone(self.use(S1, (0, 30), True, {"kv_host_layer": "0"}, args=["--kv", "fp16"]))

    def test_kv_q4_is_q4_0(self):
        """7 windows of 576 bytes a cell, the indexer keys and the table: 414 MiB."""
        got = self.use(S1, (0, 30), True, args=["--kv", "q4", "--kv-resident", "32768"])
        self.assertEqual(got["vram"]["cache_mib"], 414)

    def test_a_main_that_does_not_stream_keeps_no_copy_in_ram(self):
        """kv_host_layer 0: the whole K/V of its 7 layers and the position table on its card, 2136 MiB."""
        got = self.use(S1, (0, 30), True, {"kv_host_layer": "0"})
        self.assertEqual((got["vram"]["cache_mib"], got["ram"]["cache_mib"]), (2136, 0))

    def test_a_workers_expert_cache_comes_from_its_agents_port(self):
        """The ports entry of the port it serves on; an older agent that does not send it gives null."""
        info = {"gpus": [{"vram_mib": 12227, "used_mib": 11264}], "ram": {"available_mib": 6000},
                "ports": {"7841": {"running": True, "expert_cache_mib": 7168}, "7842": {"running": True}}}
        self.assertEqual(pool.reading(info, None, 7841),
                         {"used_mib": 11264, "available_mib": 6000, "expert_cache_mib": 7168})
        self.assertIsNone(pool.reading(info, None, 7842)["expert_cache_mib"])

    def test_a_members_bad_info_reads_as_nothing(self):
        bad = ({"gpus": {"used_mib": 5}, "ram": [1], "ports": []},
               {"gpus": [{"used_mib": -1}], "ram": {"available_mib": 10**13}, "ports": {"7841": "x"}},
               {"gpus": ["x"], "ram": {"available_mib": "5"}, "ports": {"7841": {"expert_cache_mib": "7168"}}},
               {"gpus": [{"used_mib": True}], "ports": {"7841": {"expert_cache_mib": float("nan")}}})
        for info in bad:
            self.assertEqual(pool.reading(info, None, 7841),
                             {"used_mib": None, "available_mib": None, "expert_cache_mib": None}, info)

    def test_a_missing_fact_gives_no_block(self):
        facts = {k: v for k, v in RUN_3["facts"].items() if k != "session_layer_bytes"}
        self.assertIsNone(self.use(S1, (0, 30), True, facts=facts))
        self.assertIsNone(self.use(S1, (0, 30), True, node_facts={}))
        self.assertIsNone(self.use(S1, (0, 30), True, ctx=None))
        self.assertIsNone(self.use(S1, (0, 30), True, args=["--kv", "fp4"]))


def headers(**given) -> email.message.Message:
    """Request headers as the server's handler holds them, a name's "_" read as "-"."""
    m = email.message.Message()
    for k, v in given.items():
        m[k.replace("_", "-")] = v
    return m


class InviteEndTest(unittest.TestCase):
    def test_a_cancelled_invite_admits_nobody(self):
        """A join that is let through after the cancel finds the invite closed."""
        inv, stop = sj.Invite(), threading.Event()
        p = types.SimpleNamespace(lock=threading.Lock(), invite={"stop": stop})
        srv = mock.Mock()
        self.assertTrue(inv.admits(f"Bearer {inv.token}"))
        stop.set()
        with contextlib.redirect_stdout(io.StringIO()) as log:
            members.listen(p, srv, inv, stop)
        self.assertFalse(inv.admits(f"Bearer {inv.token}"))
        self.assertEqual((p.invite, srv.server_close.called, log.getvalue()),
                         (None, True, "[strata] pool: the invite was cancelled\n"))


class GuardTest(unittest.TestCase):
    def test_only_this_pc_itself_manages_members(self):
        h = {"Host": "127.0.0.1:8080"}
        for peer in ("127.0.0.1", "::1", "::ffff:127.0.0.1", "127.3.4.5"):
            self.assertTrue(members.on_this_pc(peer, headers(**h)), peer)
        for host in ("localhost", "localhost:1", "[::1]:8080", "127.0.0.1"):
            self.assertTrue(members.on_this_pc("127.0.0.1", headers(Host=host, Origin=f"http://{host}")), host)
        self.assertTrue(members.on_this_pc("127.0.0.1", headers(**h, Origin="https://127.0.0.1:8080/")))
        for peer in ("192.0.2.5", "::ffff:192.0.2.5", "fe80::1", "not an address", ""):
            self.assertFalse(members.on_this_pc(peer, headers(**h)), peer)
        for bad in ({"Host": "evil.example"}, {"Host": "evil.example:8080"}, {"Host": "127.0.0.1.evil.example"},
                    {"Host": "localhost.:80"}, {}, {**h, "Origin": "http://evil.example"}, {**h, "Origin": "null"},
                    {**h, "Origin": "http://localhost:8080"}, {**h, "X-Forwarded-For": "127.0.0.1"},
                    {**h, "Forwarded": "for=127.0.0.1"}, {**h, "CF-Connecting-IP": ""}, {**h, "X-Real-IP": "x"}):
            self.assertFalse(members.on_this_pc("127.0.0.1", headers(**bad)), bad)
        two = headers(**h)
        two["Host"] = "evil.example"
        self.assertFalse(members.on_this_pc("127.0.0.1", two))

    def test_the_local_network_manages_the_pool_by_address(self):
        """A private peer may manage the pool with a private or loopback address as Host and no proxy header; a name as
        Host, a public or tailnet peer, a missing API key or the switch off is refused, and loopback is unchanged."""
        lan = {"Host": "10.0.0.2:8081"}
        for peer, host in (("10.0.0.5", "10.0.0.2:8081"), ("192.168.1.5", "192.168.1.2"), ("172.16.0.5", "127.0.0.1"),
                           ("169.254.3.4", "169.254.1.1:80"), ("::ffff:10.0.0.5", "10.0.0.2"),
                           ("fd00::5", "[fd00::2]:8081"), ("fe80::5", "[fe80::2]")):
            self.assertIsNone(members.refusal(peer, headers(Host=host, Origin=f"http://{host}")), peer)
        for host in ("pc.example:8081", "pc.local", "10.0.0.2.evil.example", "[fd00::2"):
            self.assertEqual(members.refusal("10.0.0.5", headers(Host=host)), members.BY_ADDRESS, host)
        for peer in ("192.0.2.5", "100.64.0.5", "100.100.1.2", "::ffff:192.0.2.5", "2001:db8::5", "not an address"):
            self.assertEqual(members.refusal(peer, headers(**lan)), members.ONLY_HERE, peer)
        for bad in ({"Host": "192.0.2.1:8081"}, {"Host": "100.64.0.1"}, {**lan, "X-Forwarded-For": "10.0.0.5"},
                    {**lan, "Forwarded": "for=10.0.0.5"}, {**lan, "Origin": "http://evil.example"}, {}):
            self.assertEqual(members.refusal("10.0.0.5", headers(**bad)), members.ONLY_HERE, bad)
        self.assertEqual(members.refusal("10.0.0.5", headers(**lan), "k"), members.ONLY_HERE)
        self.assertEqual(members.refusal("10.0.0.5", headers(**lan, Authorization="Bearer x"), "k"), members.ONLY_HERE)
        self.assertIsNone(members.refusal("10.0.0.5", headers(**lan, Authorization="Bearer k"), "k"))
        self.assertIsNone(members.refusal("10.0.0.5", headers(**lan, X_Api_Key="k"), "k"))
        self.assertEqual(members.refusal("10.0.0.5", headers(**lan), from_lan=False), members.ONLY_MAIN)
        local = headers(Host="127.0.0.1:8081")
        self.assertIsNone(members.refusal("127.0.0.1", local, "k", from_lan=False))
        self.assertIsNone(members.refusal("::1", local, "k"))
        self.assertEqual(members.refusal("127.0.0.1", headers(Host="10.0.0.2:8081")), members.ONLY_HERE)


class LookTest(unittest.TestCase):
    """What a look at the PCs leaves behind, with the members' files and agents stood in for."""

    def test_a_member_without_a_trust_report_is_never_clean(self):
        p = types.SimpleNamespace(removed_seen=None, clean=set(), reports={"a": {"trust": None, "workers": []}})
        g = {"pcs": [("a", "Server 2", {}, True)]}
        with mock.patch.object(members, "hand_out"), mock.patch.object(members, "removed_fps", return_value=("f",)):
            members.after_reads(p, g, ("f",))
            self.assertEqual(p.clean, set())
            p.reports["a"]["trust"] = {"peers": [], "link_test": [], "drivers": None}
            members.after_reads(p, g, ("f",))
        self.assertEqual(p.clean, {"a"})

    def test_recover_is_tried_at_each_look_until_it_ran(self):
        """A key folder that is not the cluster file's, then a lock held elsewhere: the third look recovers, the fourth
        asks nothing."""
        p = types.SimpleNamespace(recovered=False, file=Path("cluster.json"), say=lambda msg: None)
        with mock.patch.object(members, "keys_of", side_effect=[None, Path("k"), Path("k")]), \
                mock.patch.object(pool_members, "recover", side_effect=[TimeoutError("held"), []]) as recover:
            for _ in range(4):
                members.recover_once(p, {})
        self.assertEqual((recover.call_count, p.recovered), (2, True))


@unittest.skipIf(OPENSSL is None, "no openssl command to make the keys")
class MembersTest(unittest.TestCase):
    """POST /pool/members and the handout, with this PC's key folder, members' key folders as a join leaves them (this
    PC in their peers/ and overseers/) and stand-in agents on 127.0.0.1."""

    def setUp(self):
        gates = mock.patch.dict(stages._gates, clear=True)
        gates.start()
        self.addCleanup(gates.stop)
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        t = Path(self.tmp)
        self.main = make_keys(t / "main", "main")
        (self.main / "overseers").mkdir()
        self.here = sn.own_id(self.main)
        self.pem = {}
        for name in ("a", "b", "c", "h"):
            d = make_keys(t / name, name)
            for folder in ("peers", "overseers"):
                (d / folder).mkdir(exist_ok=True)
                (d / folder / "main.pem").write_bytes((self.main / "cert.pem").read_bytes())
            self.pem[name] = (d / "cert.pem").read_text()
        self.fp = {k: sj.fingerprint(v) for k, v in self.pem.items()}
        self.id = {k: v[:16] for k, v in self.fp.items()}
        self.cluster = t / "pool" / "cluster.json"
        self.cluster.parent.mkdir()
        self.engine = MockEngine(ByteTokenizer(), "x")
        self.engine.spawn = ("strata", [], None, None, {"STRATA_STAGE_TLS": str(self.main)}, False, None)
        self.svc = Service(self.engine, ByteTokenizer(), ChatTemplate(Path(__file__).parent / "chat_template.jinja"),
                           model_name="m")
        self.err = io.StringIO()
        for p in (mock.patch.object(sn, "gpu_info", return_value=GPUS), mock.patch.object(sys, "stderr", self.err),
                  mock.patch.object(pool, "FIRST_WAIT_S", 10.0)):
            p.start()
            self.addCleanup(p.stop)
        self.urls, self.seen = {}, {}

    def agent(self, name: str, port: int = 0, running: list | None = None) -> str:
        """`name`'s stand-in agent (its workers running on the ports `running`, each request's path kept in
        self.seen[name]), its address."""
        d = Path(self.tmp, name)
        cfg = {"_tls": d, "bind": "127.0.0.1", "data_dir": self.tmp, "drop_cache": False, "_stamp": sn.trust_stamp(d)}
        cfg["_server_ctx"], cfg["_client_ctx"] = sn.agent_contexts(d)
        workers = sn.Workers(cfg)
        workers.running = lambda: list(running or [])
        seen = self.seen.setdefault(name, [])

        class Handler(sn.make_handler(cfg, workers, sn.Store(cfg))):
            def log_message(self, fmt, *args):
                seen.append(self.path)
        srv = sn.TlsServer(("127.0.0.1", port), Handler, cfg["_server_ctx"], cfg)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        self.urls[name] = f"https://127.0.0.1:{srv.server_address[1]}"
        return self.urls[name]

    def pool(self, names: list[str], agents: dict | None = None, serving: list | None = None) -> pool.Pool:
        """A pool of this PC and the members `names` (approved: in this PC's peers/), each at its stand-in's address
        unless `agents` gives another; `serving` the ids of the run config's "pool_members"."""
        nodes = []
        for n in names:
            (self.main / "peers" / f"{n}.pem").write_text(self.pem[n])
            nodes.append({"name": {"a": "Server 2", "b": "PC 3", "h": "PC 5"}[n], "fingerprint": self.fp[n],
                          "agent": (agents or {}).get(n) or self.urls.get(n) or "https://127.0.0.1:1"})
        self.cluster.write_text(json.dumps({"tls_dir": str(self.main), "nodes": nodes}))
        config = {"pool_members": serving} if serving is not None else {}
        self.svc.pool = pool.Pool(self.svc, self.cluster, None, None, config)
        return self.svc.pool

    def link_test(self, name: str) -> set[str]:
        """The ids in `name`'s link-test/ folder."""
        d = Path(self.tmp, name, sn.LINK_DIR)
        return {sj.fingerprint(p.read_text())[:16] for p in d.iterdir()} if d.is_dir() else set()

    def look(self, p: pool.Pool) -> dict:
        """GET /pool after a fresh look at every PC."""
        p.asked_at = 0.0
        with contextlib.redirect_stdout(io.StringIO()):
            p.view()
            wait_idle(p)
            return p.view()

    def act(self, p: pool.Pool, body) -> tuple[int, dict]:
        with contextlib.redirect_stdout(io.StringIO()):
            return p.manage_members(body)

    def post(self, body: bytes, kind: str = "application/json", **extra) -> tuple[int, dict, dict]:
        """POST /pool/members through the server: the status, the answer and its headers."""
        if not hasattr(self, "url"):
            httpd = serve(self.svc, port=0)
            self.addCleanup(httpd.server_close)
            self.addCleanup(httpd.shutdown)
            self.url = f"http://127.0.0.1:{httpd.server_address[1]}/pool/members"
        req = urllib.request.Request(self.url, data=body, method="POST",
                                     headers={"Content-Type": kind, **{k.replace("_", "-"): v for k, v in extra.items()}})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read()), dict(r.headers)
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read()), dict(e.headers)

    def join(self, invite: str, name: str = "c", agent: str = "127.0.0.1:7840") -> int:
        """`name` joins with `invite`, as stage_join.py join sends it: the listener's status."""
        got = sj.parse_invite(invite)
        host, port = sj.split_address(got["addr"])
        c = http.client.HTTPSConnection(host, port, timeout=10, context=sj.client_context(got["fp"]))
        try:
            c.request("POST", "/join", json.dumps({"cert": self.pem[name], "agent": agent}),
                      {"Authorization": f"Bearer {got['token']}"})
            return c.getresponse().status
        finally:
            c.close()

    def free_port(self) -> int:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            return s.getsockname()[1]

    def test_the_route_refuses_any_other_caller_and_changes_nothing(self):
        p = self.pool([])
        before = sorted(f.name for f in Path(self.tmp, "pool").iterdir())
        body = json.dumps({"invite": {"address": f"127.0.0.1:{self.free_port()}"}}).encode()
        self.svc.allowed_hosts = ["*"]
        for extra in ({"X_Forwarded_For": "192.0.2.5"}, {"Forwarded": "for=192.0.2.5"}, {"CF_Connecting_IP": "x"},
                      {"X_Real_IP": "192.0.2.5"},
                      {"Host": "evil.example"}, {"Origin": "http://evil.example"}):
            status, answer, _ = self.post(body, **extra)
            self.assertEqual(status, 403, extra)
            if "Origin" not in extra:
                self.assertEqual(answer["error"]["message"], members.ONLY_HERE)
        self.assertEqual(self.post(body, "text/plain")[0], 415)
        self.svc.api_key = "k"
        self.assertEqual(self.post(body)[0], 401)
        self.assertEqual(self.post(body, Authorization="Bearer k", Host="evil.example")[0], 403)
        self.assertEqual((p.invite, sorted(f.name for f in Path(self.tmp, "pool").iterdir())), (None, before))
        self.assertEqual(self.post(json.dumps({"cancel": True}).encode(), Authorization="Bearer k")[:2],
                         (409, {"error": {"type": "members_refused", "message": members.NO_INVITE}}))
        self.assertEqual(self.post(b"[]", Authorization="Bearer k")[:2], (400, {"error": {"message": members.BAD_BODY}}))

    def test_the_route_answers_a_pc_of_the_local_network(self):
        """From a private peer by the server's address the route is answered; by a name it is told to use the address,
        and with "pool_lan" false it gets the main PC's line."""
        self.pool([])
        httpd = serve(self.svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        port = httpd.server_address[1]
        self.url = f"http://127.0.0.1:{port}/pool/members"
        finish = httpd.finish_request
        httpd.finish_request = lambda request, address: finish(request, ("10.0.0.5", address[1]))
        cancel, lan = json.dumps({"cancel": True}).encode(), f"10.0.0.2:{port}"
        self.assertEqual(self.post(cancel, Host=lan)[:2],
                         (409, {"error": {"type": "members_refused", "message": members.NO_INVITE}}))
        self.svc.allowed_hosts = ["*"]
        self.assertEqual(self.post(cancel, Host="pc.example")[:2],
                         (403, {"error": {"type": "forbidden", "message": members.BY_ADDRESS}}))
        self.svc.pool_lan = False
        self.assertEqual(self.post(cancel, Host=lan)[:2],
                         (403, {"error": {"type": "forbidden", "message": members.ONLY_MAIN}}))

    def test_show_is_refused_to_any_other_caller(self):
        """The open line goes only to this PC itself: a foreign Host or Origin gets 403 and no line."""
        p = self.pool([])
        status, answer = self.act(p, {"invite": {"address": f"127.0.0.1:{self.free_port()}", "minutes": 30}})
        self.addCleanup(self.act, p, {"cancel": True})
        self.svc.allowed_hosts = ["*"]
        for extra in ({"Host": "evil.example"}, {"Origin": "http://evil.example"}):
            got = self.post(json.dumps({"show": True}).encode(), **extra)
            self.assertEqual(got[0], 403, extra)
            self.assertNotIn(sj.parse_invite(answer["invite"])["token"], json.dumps(got[1]))
        self.assertEqual(self.post(json.dumps({"show": True}).encode())[1]["invite"], answer["invite"])

    def test_an_invite_is_shown_once_and_a_join_waits(self):
        p, port = self.pool(["a"]), self.free_port()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            status, answer, sent = self.post(json.dumps({"invite": {"address": f"127.0.0.1:{port}"}}).encode())
            self.assertEqual((status, sent.get("Cache-Control")), (200, "no-store"))
            token = sj.parse_invite(answer["invite"])["token"]
            got = p.view()
            self.assertEqual((got["invite"], got["waiting"]), ({"until": answer["until"], "many": False, "joined": 0}, []))
            self.assertEqual(p.manage_members({"invite": {"address": f"127.0.0.1:{self.free_port()}"}}),
                             (409, {"error": {"type": "members_refused", "message": members.OPEN}}))
            for body in ({"show": True}, {"more": 30}):
                self.assertEqual(p.manage_members(body), (409, {"error": {"type": "members_refused",
                                                                          "message": members.ONE_PC}}))
            self.assertEqual(self.join(answer["invite"]), 200)
            t0 = time.time()
            while p.invite is not None and time.time() - t0 < 10:
                time.sleep(0.05)
            got = p.view()
        self.assertEqual((got["invite"], got["waiting"]), (None, [{"id": self.id["c"], "name": "PC 3",
                                                                   "at": got["waiting"][0]["at"], "code": None}]))
        self.assertNotIn(self.id["c"], [x["id"] for x in got["pcs"]])
        self.assertTrue((self.main / "overseers").is_dir())
        self.assertFalse((self.main / "peers" / f"PC3-{self.id['c']}.pem").exists())
        for text in (out.getvalue(), self.err.getvalue(), json.dumps(got)):
            self.assertNotIn(token, text)
            self.assertNotIn(answer["invite"], text)
        self.assertIn("an invite is open until", out.getvalue())
        self.assertIn(f"[strata] pool: a PC joined and waits for approval: {self.id['c']}\n", out.getvalue())
        self.assertNotIn("approve", out.getvalue())
        with self.assertRaises(OSError):
            socket.create_connection(("127.0.0.1", port), timeout=2).close()

    def test_cancel_closes_the_listener(self):
        p, port = self.pool([]), self.free_port()
        status, answer = self.act(p, {"invite": {"address": f"127.0.0.1:{port}"}})
        self.assertEqual(status, 200)
        socket.create_connection(("127.0.0.1", port), timeout=2).close()
        self.assertEqual(self.act(p, {"cancel": True}), (200, {"ok": True, "message": members.CANCELLED}))
        self.assertIsNone(p.invite)
        with self.assertRaises(OSError):
            socket.create_connection(("127.0.0.1", port), timeout=2).close()
        self.assertEqual(self.act(p, {"invite": {"address": "[::1]:7839"}}),
                         (400, {"error": {"message": members.BAD_ADDRESS}}))

    def test_an_invite_for_many_pcs_is_open_until_it_is_closed(self):
        """Two PCs join on one line and both wait, the same certificate again makes no second waiting PC, "+30 min"
        moves the deadline (never past two hours from now), the line is shown again on this route and never in GET
        /pool, and after Close nobody joins on it and the PCs that joined on it no longer wait; a PC of another invite
        still does."""
        p, port = self.pool([]), self.free_port()
        status, answer = self.act(p, {"invite": {"address": f"127.0.0.1:{port}", "minutes": 30}})
        self.assertEqual(status, 200)
        self.assertAlmostEqual(answer["until"], time.time() + 1800, delta=5)
        self.assertEqual([self.join(answer["invite"], n) for n in ("c", "h", "c")], [200, 200, 403])
        got = p.view()
        self.assertEqual(([w["id"] for w in got["waiting"]], got["invite"]),
                         ([self.id["c"], self.id["h"]], {"until": answer["until"], "many": True, "joined": 2}))
        self.assertNotIn(sj.parse_invite(answer["invite"])["token"], json.dumps(got))
        self.assertEqual(self.act(p, {"show": True}), (200, {"ok": True, **answer}))
        self.assertEqual(self.act(p, {"more": 30}), (200, {"ok": True, "until": answer["until"] + 1800}))
        self.assertEqual(p.view()["invite"]["until"], answer["until"] + 1800)
        self.assertLessEqual(self.act(p, {"more": 120})[1]["until"], time.time() + 7200)
        for body in ({"more": 0}, {"more": 121}, {"more": True}, {"invite": {"minutes": "30"}}, {"show": 1},
                     {"refuse_all": 1}):
            self.assertEqual(self.act(p, body), (400, {"error": {"message": members.BAD_BODY}}), body)
        pool_members.add_waiting(self.cluster, self.main, self.pem["b"], "192.0.2.13:7840")
        self.assertEqual(self.act(p, {"cancel": True})[0], 200)
        with self.assertRaises(OSError):
            self.join(answer["invite"], "a")
        self.assertEqual((self.act(p, {"show": True}), p.view()["invite"]),
                         ((409, {"error": {"type": "members_refused", "message": members.NO_INVITE}}), None))
        self.assertEqual([w["fingerprint"] for w in pool_members.load(self.cluster)["waiting"]], [self.fp["b"]])

    def test_an_approve_with_the_code_it_showed_is_refused_once_the_pc_joined_again(self):
        p = self.pool([])
        main = sj.fingerprint((self.main / "cert.pem").read_text())
        agent = f"127.0.0.1:{self.free_port()}"
        pool_members.add_waiting(self.cluster, self.main, self.pem["c"], agent, "aa" * 16)
        shown = p.view()["waiting"][0]["code"]
        pool_members.add_waiting(self.cluster, self.main, self.pem["c"], agent, "bb" * 16)
        for body in ({"approve": self.id["c"], "code": 5}, {"approve": 1, "code": shown}):
            self.assertEqual(self.act(p, body), (400, {"error": {"message": members.BAD_BODY}}), body)
        self.assertEqual(self.act(p, {"approve": self.id["c"], "code": shown}),
                         (409, {"error": {"type": "members_refused", "message": pool_members.CHANGED}}))
        self.assertEqual(pool_members.read_nodes(self.cluster), [])
        status, answer = self.act(p, {"approve": self.id["c"], "code": sj.short_code("bb" * 16, self.fp["c"], main)})
        self.assertEqual((status, answer["message"]), (200, "PC 2 approved."))

    def test_more_time_stops_at_the_invites_longest(self):
        """+30 min never moves the end past MAX_OPEN_MINUTES after the invite opened; there it is refused."""
        p = self.pool([])
        self.assertEqual(self.act(p, {"invite": {"address": f"127.0.0.1:{self.free_port()}", "minutes": 30}})[0], 200)
        self.addCleanup(self.act, p, {"cancel": True})
        latest = p.invite["latest"]
        self.assertAlmostEqual(latest, time.time() + members.MAX_OPEN_MINUTES * 60, delta=5)
        p.invite["latest"] = p.invite["inv"].deadline + 600
        self.assertEqual(self.act(p, {"more": 30}), (200, {"ok": True, "until": int(p.invite["latest"])}))
        self.assertEqual(self.act(p, {"more": 30}), (409, {"error": {"type": "members_refused", "message": members.LONGEST}}))

    def test_refuse_all_drops_every_waiting_pc(self):
        p = self.pool([])
        for name in ("c", "h"):
            pool_members.add_waiting(self.cluster, self.main, self.pem[name], "192.0.2.12:7840")
        self.assertEqual(self.act(p, {"refuse_all": True}),
                         (200, {"ok": True, "message": "2 waiting PCs refused: nothing of them is kept here."}))
        self.assertEqual((p.view()["waiting"], self.act(p, {"refuse_all": True})),
                         ([], (409, {"error": {"type": "members_refused", "message": "No PC is waiting."}})))

    def test_the_drive_switch_is_kept_in_the_main_block(self):
        p = self.pool([])
        self.assertEqual(self.act(p, {"drive": False}), (200, {"ok": True, "message": "Reading from the drive is off."}))
        self.assertEqual(json.loads(self.cluster.read_text())["main"]["drive_read"], False)
        self.assertEqual(self.act(p, {"drive": 1}), (400, {"error": {"message": members.BAD_BODY}}))

    def test_a_waiting_pc_shows_the_code_of_its_join(self):
        p = self.pool([])
        pool_members.add_waiting(self.cluster, self.main, self.pem["c"], "192.0.2.12:7840", "ab" * 16)
        main = sj.fingerprint((self.main / "cert.pem").read_text())
        self.assertEqual([(w["id"], w["code"]) for w in p.view()["waiting"]],
                         [(self.id["c"], sj.short_code("ab" * 16, sj.fingerprint(self.pem["c"]), main))])

    def test_a_waiting_pc_gets_no_call(self):
        quiet = socket.socket()
        quiet.bind(("127.0.0.1", 0))
        quiet.listen(4)
        quiet.settimeout(1.0)
        self.addCleanup(quiet.close)
        self.agent("a")
        p = self.pool(["a"])
        pool_members.add_waiting(self.cluster, self.main, self.pem["c"], f"127.0.0.1:{quiet.getsockname()[1]}")
        got = self.look(p)
        self.assertEqual([x["id"] for x in got["waiting"]], [self.id["c"]])
        self.assertEqual([x["id"] for x in got["pcs"]], [self.here, self.id["a"]])
        self.assertEqual(self.link_test("a"), set())
        with self.assertRaises(socket.timeout):
            quiet.accept()

    def test_approve_hands_the_certificates_out(self):
        self.agent("a")
        p = self.pool(["a"])
        pool_members.add_waiting(self.cluster, self.main, self.pem["c"], self.agent("c")[len("https://"):])
        status, answer = self.act(p, {"approve": self.id["c"]})
        self.assertEqual((status, answer["message"]), (200, "PC 3 approved."))
        self.assertIn(f"stage_fetch.py start --agent {self.urls['c']} ", answer["fetch"])
        self.assertEqual((self.link_test("a"), self.link_test("c")), ({self.id["c"]}, {self.id["a"]}))
        got = self.look(p)
        self.assertEqual((got["waiting"], got["protection"]), ([], ["tls", "control", "invite", "relay"]))
        self.assertEqual((got["check"]["pairs"], p.untested), (2, set()))
        wait_free(p)
        self.assertEqual(self.act(p, {"refuse": self.id["c"]}),
                         (409, {"error": {"type": "members_refused", "message": pool_members.NOT_WAITING}}))

    def test_approve_with_a_bad_run_config_still_answers_with_placeholders(self):
        """A run config of wrong types does not stop an approve that succeeded: the hand-out runs and the download
        command has placeholders."""
        self.agent("a")
        p = self.pool(["a"])
        bad = Path(self.tmp, "bad.json")
        bad.write_text(json.dumps({"args": 5, "cwd": 3}))
        self.cluster.write_text(json.dumps({**json.loads(self.cluster.read_text()), "main": {"config": str(bad)}}))
        pool_members.add_waiting(self.cluster, self.main, self.pem["c"], self.agent("c")[len("https://"):])
        status, answer = self.act(p, {"approve": self.id["c"]})
        self.assertEqual(status, 200)
        self.assertIn("REPO FILES --pack PACK --profile PROFILE", answer["fetch"])
        self.assertEqual(self.link_test("c"), {self.id["a"]})

    def served(self) -> Path:
        """A run config named in the cluster file's "main" that serves owner/Model-GGUF from this PC, pinned, with a
        bf16 pack; its path."""
        run = Path(self.tmp, "run.json")
        Path(self.tmp, "packs", "p1").mkdir(parents=True)
        Path(self.tmp, "packs", "p1", "conversions.json").write_text('{"compat_bf16": true}')
        run.write_text(json.dumps({"cwd": self.tmp, "args": [
            "--native", "models/owner--Model-GGUF/Model-Q4-00001-of-00002.gguf", "--pack", "packs/p1",
            "--expert-profile", "data/expert-profile.bin"]}))
        self.cluster.write_text(json.dumps({**json.loads(self.cluster.read_text()), "main": {"config": str(run)}}))
        return run

    @contextlib.contextmanager
    def fetching(self, code: int = 200):
        """setup's pin for the repository, Hugging Face's files of it (stage_fetch.resolve, each call kept in
        self.resolved), what each PC lacks (stage_ship.covers asks the agent, then gives self.lacking) and each stand-in
        agent's /fetch: a POST body kept in self.posts by PC and, when `code` is 200, a running job of it; GET answers
        self.jobs' job of that PC."""
        self.posts, self.jobs, self.resolved, self.lacking = {}, {}, [], ["a file is not there"]
        files = ["Q4/Model-Q4-00001-of-00002.gguf", "Q4/Model-Q4-00002-of-00002.gguf"]

        def resolve(source, patterns):
            self.resolved.append((source, patterns))
            return "owner/Model-GGUF", "c" * 40, files

        def request(f, req):
            name = Path(f.cfg["_tls"]).name
            self.posts.setdefault(name, []).append(req)
            if code != 200:
                return code, {"ok": False, "error": "downloads are turned off here (node.json allow_fetch)"}
            self.jobs[name] = {**req, "state": "running", "error": None, "files": {
                n.split("/")[-1]: {"size": 100, "done_bytes": 40, "state": "downloading"} for n in req["files"]}}
            return 200, {"ok": True, "fetch": self.jobs[name]}

        with mock.patch.dict(setup.HF_REVISIONS, {"owner/Model-GGUF": "c" * 40}), \
                mock.patch.object(stage_fetch, "resolve", side_effect=resolve), \
                mock.patch.object(stage_ship, "covers",
                                  side_effect=lambda ask, *a: ask("data/p.bin") and self.lacking), \
                mock.patch.object(sn.Fetcher, "request", request), \
                mock.patch.object(sn.Fetcher, "status", lambda f: {"ok": True,
                                                                   "fetch": self.jobs.get(Path(f.cfg["_tls"]).name)}):
            yield

    def until(self, test) -> None:
        t0 = time.time()
        while not test():
            self.assertLess(time.time() - t0, 20)
            time.sleep(0.02)

    def cli_body(self, run: Path, agent: str) -> tuple[str, dict]:
        """The download command approve gives for `agent` and the /fetch body tools/stage_fetch.py start sends when it
        is run."""
        with mock.patch.object(sj, "command_line", side_effect=lambda args, windows=None: shlex.join(map(str, args))):
            argv = shlex.split(sj.fetch_command(agent, self.main, self.cluster, json.loads(run.read_text())))
        with mock.patch.object(sys, "argv", ["stage_fetch.py", *argv[2:]]), \
                mock.patch.object(stage_fetch, "call", return_value={"ok": True}) as sent, \
                mock.patch.object(stage_fetch, "watch", return_value={}), mock.patch.object(sn, "client_context"), \
                mock.patch.object(stage_fetch, "record_models"), contextlib.redirect_stdout(io.StringIO()):
            stage_fetch.main()
        return sj.command_line(argv), sent.call_args.args[2]

    def fetch_of(self, got: dict) -> dict:
        return {x["id"]: x["fetch"] for x in got["pcs"]}

    def test_approve_starts_the_model_download_by_itself(self):
        """One /fetch, off the request's thread, with the body the command approve gives sends; GET /pool shows it."""
        self.agent("a")
        p = self.pool(["a"])
        run = self.served()
        pool_members.add_waiting(self.cluster, self.main, self.pem["c"], self.agent("c")[len("https://"):])
        with self.fetching():
            status, answer = self.act(p, {"approve": self.id["c"]})
            self.assertEqual(status, 200)
            self.until(lambda: self.id["c"] not in p.fetches)
            got = self.look(p)
            command, body = self.cli_body(run, self.urls["c"][len("https://"):])
        self.assertEqual((answer["fetch"], self.posts), (command, {"c": [body]}))
        self.assertEqual(self.resolved[0], self.resolved[1])
        self.assertEqual(self.fetch_of(got), {self.here: None, self.id["a"]: None,
                                              self.id["c"]: {"state": "getting", "done_bytes": 80, "total_bytes": 200}})

    def test_no_download_after_a_refuse_or_onto_a_pc_that_has_the_files(self):
        """A refused PC gets no call; a PC whose agent holds every file gets its model named in the cluster file."""
        self.agent("a")
        p = self.pool(["a"])
        self.served()
        pool_members.add_waiting(self.cluster, self.main, self.pem["c"], self.agent("c")[len("https://"):])
        pool_members.add_waiting(self.cluster, self.main, self.pem["h"], self.agent("h")[len("https://"):])
        with self.fetching():
            self.assertEqual(self.act(p, {"refuse": self.id["c"]})[0], 200)
            self.lacking = []
            self.assertEqual(self.act(p, {"approve": self.id["h"]})[0], 200)
            self.until(lambda: self.id["h"] not in p.fetches)
            got = self.look(p)
        self.assertEqual((self.posts, self.fetch_of(got)[self.id["h"]]), ({}, None))
        self.assertNotIn("/fetch", self.seen["c"])
        entry = next(n for n in json.loads(self.cluster.read_text())["nodes"] if n["fingerprint"] == self.fp["h"])
        self.assertEqual(entry["model"], {"dir": "owner--Model-GGUF", "native": "Model-Q4-00001-of-00002.gguf",
                                          "pack": "p1", "profile": "expert-profile.bin"})

    def test_a_pc_with_shipped_parts_of_the_model_gets_no_download(self):
        """A PC that holds the model's files as parts of the same copy gets its model named and no call to Hugging
        Face, also in a pool started from the page, whose cluster file has no "main" block."""
        self.agent("a")
        p = self.pool(["a"])
        p.written = json.loads(self.served().read_text())
        self.cluster.write_text(json.dumps({k: v for k, v in json.loads(self.cluster.read_text()).items()
                                            if k != "main"}))
        pool_members.add_waiting(self.cluster, self.main, self.pem["h"], self.agent("h")[len("https://"):])
        with self.fetching():
            self.lacking = ["models/x/m.gguf" + stage_ship.LACKS]
            self.assertEqual(self.act(p, {"approve": self.id["h"]})[0], 200)
            self.until(lambda: self.id["h"] not in p.fetches)
        self.assertEqual((self.posts, self.resolved), ({}, []))
        entry = next(n for n in json.loads(self.cluster.read_text())["nodes"] if n["fingerprint"] == self.fp["h"])
        self.assertEqual(entry["model"]["dir"], "owner--Model-GGUF")

    def test_a_start_that_fails_leaves_the_pc_approved_with_its_line(self):
        """An agent that refuses downloads holds no model on purpose, so nothing failed; one that does not answer says
        why.  Both PCs are approved."""
        self.agent("a")
        p = self.pool(["a"])
        self.served()
        pool_members.add_waiting(self.cluster, self.main, self.pem["c"], self.agent("c")[len("https://"):])
        pool_members.add_waiting(self.cluster, self.main, self.pem["h"], f"127.0.0.1:{self.free_port()}")
        with self.fetching(403):
            self.assertEqual(self.act(p, {"approve": self.id["c"]})[0], 200)
            self.until(lambda: self.id["c"] not in p.fetches)
            self.assertEqual(self.act(p, {"approve": self.id["h"]})[0], 200)
            self.until(lambda: p.fetches[self.id["h"]]["state"] == "failed")
            got = self.look(p)
        self.assertEqual([n["fingerprint"] for n in json.loads(self.cluster.read_text())["nodes"]],
                         [self.fp["a"], self.fp["c"], self.fp["h"]])
        self.assertEqual((self.fetch_of(got)[self.id["c"]], self.fetch_of(got)[self.id["h"]]),
                         (None, {"state": "failed", "line": members.NO_AGENT}))
        self.assertEqual([x["has_model"] for x in got["pcs"]], [True, False, False, False])

    def test_a_model_shipped_after_the_approve_is_found(self):
        """PC 3 held no model when it was approved; once its files are there, the next look names its model."""
        self.agent("b")
        p = self.pool(["b"])
        self.served()
        with self.fetching(), mock.patch.object(stage_tune, "model_layers", return_value=(2, [1, 1])):
            self.lacking = []
            self.assertEqual([x["has_model"] for x in self.look(p)["pcs"]], [True, False])
            first = Path(self.tmp, "models", "owner--Model-GGUF", "Model-Q4-00001-of-00002.gguf")
            first.parent.mkdir(parents=True)
            first.write_bytes(b"x")
            self.assertEqual([x["has_model"] for x in self.look(p)["pcs"]], [True, True])
        self.assertEqual(self.posts, {})

    def test_a_download_is_read_from_the_agent_and_not_started_again(self):
        """A server started while PC 3 downloads shows its job and sends no /fetch; once done its model is named, and
        a failed job says why."""
        self.agent("a")
        self.agent("b")
        p = self.pool(["a", "b"])
        self.served()
        with self.fetching():
            self.jobs["b"] = {"repo": "owner/Model-GGUF", "revision": "c" * 40, "pack": "p1",
                              "pack_args": ["--compat-bf16"], "profile": "expert-profile.bin", "state": "running",
                              "error": None, "files": {"Model-Q4-00001-of-00002.gguf": {"size": 100, "done_bytes": 7},
                                                       "Model-Q4-00002-of-00002.gguf": {"size": None, "done_bytes": 0}}}
            self.assertEqual(self.fetch_of(self.look(p))[self.id["b"]],
                             {"state": "getting", "done_bytes": 7, "total_bytes": None})
            self.jobs["b"]["state"] = "done"
            self.assertEqual(self.fetch_of(self.look(p))[self.id["b"]], {"state": "done"})
            self.jobs["b"].update(state="failed", error="not enough disk space in /x: 30.0 GB to download")
            self.assertEqual(self.fetch_of(self.look(p))[self.id["b"]], {"state": "failed", "line": members.NO_DISK})
        self.assertEqual(self.posts, {})
        self.assertEqual(json.loads(self.cluster.read_text())["nodes"][1]["model"]["pack"], "p1")

    def test_a_done_download_names_the_model_only_with_exactly_its_shards(self):
        """A file name with more in front, or one shard missing, names no model; the two shards do."""
        self.agent("b")
        p = self.pool(["b"])
        self.served()
        with self.fetching():
            for names in (["x/\nModel-Q4-00001-of-00002.gguf", "Model-Q4-00002-of-00002.gguf"],
                          ["Model-Q4-00001-of-00002.gguf"],
                          ["Model-Q4-00002-of-00002.gguf", "Model-Q4-00001-of-00002.gguf"]):
                self.jobs["b"] = {"repo": "owner/Model-GGUF", "revision": "c" * 40, "pack": "p1",
                                  "pack_args": ["--compat-bf16"], "profile": "expert-profile.bin", "state": "done",
                                  "error": None, "files": {n: {"size": 1, "done_bytes": 1} for n in names}}
                self.look(p)
                models = [n.get("model") for n in json.loads(self.cluster.read_text())["nodes"]]
                self.assertEqual(models[0] is not None, names[0].startswith("Model-Q4-00002"), names)
        self.assertEqual(models[0]["native"], "Model-Q4-00001-of-00002.gguf")

    def test_a_pc_getting_the_model_is_not_ready(self):
        """Not for the fastest setup's job, and a row with it reads "needs test" with it in "untested"."""
        from serve import pool_fastest
        self.agent("a")
        self.agent("b")
        p = self.pool(["a", "b"])
        cluster = json.loads(self.cluster.read_text())
        cluster["nodes"] = [{**n, "model": {"dir": "x"}} for n in cluster["nodes"]]
        self.cluster.write_text(json.dumps(cluster))
        with self.fetching():
            self.jobs["b"] = {"state": "running", "files": {}}
            self.look(p)
            g = p.gather()
            self.assertEqual(pool_fastest.ready(p, g), [self.here, self.id["a"]])
            p.facts = dict(FACTS)
            est = p.what_if_rows(g, {}, [], [{"pcs": [self.here, self.id["b"]], "cuts": [24], "path": "chain"}])[1]
            self.jobs["b"]["state"] = "done"
            self.look(p)
            self.assertEqual(pool_fastest.ready(p, g), [self.here, *sorted((self.id["a"], self.id["b"]))])
        self.assertEqual(est["estimates"][0]["why"], "needs test")
        self.assertIn(self.id["b"], est["estimates"][0]["untested"])

    def test_an_entry_at_another_members_address_reaches_nobody(self):
        """PC 5's entry gives Server 2's agent address: every call meant for PC 5 fails, so Server 2 never reads as PC
        5, and its list holds only what its own handout gives it."""
        p = self.pool(["a", "h"], {"h": self.agent("a")})
        got = self.look(p)
        self.assertEqual([(x["id"], x["online"]) for x in got["pcs"]],
                         [(self.here, True), (self.id["a"], True), (self.id["h"], False)])
        self.assertEqual((self.link_test("a"), p.reports[self.id["h"]]), ({self.id["h"]}, None))
        self.assertEqual(got["protection"], ["tls", "relay"])

    def test_an_offline_member_is_told_when_it_answers(self):
        self.agent("a")
        port = self.free_port()
        p = self.pool(["a", "b"], {"b": f"https://127.0.0.1:{port}"})
        self.look(p)
        self.assertEqual((self.link_test("a"), self.link_test("b")), ({self.id["b"]}, set()))
        self.agent("b", port)
        got = self.look(p)
        self.assertEqual(self.link_test("b"), {self.id["a"]})
        self.assertEqual(got["protection"], ["tls", "control", "invite", "relay"])

    def test_remove(self):
        """Refused for a PC that serves, for this PC and while a link test runs; then gone from every list, with the
        copy by hand named, and "invite" back only once that copy is gone and Server 2 was seen with no worker that
        may have started before the removal."""
        busy = [7841]
        self.agent("a", running=busy)
        self.agent("b")
        p = self.pool(["a", "b"], serving=[self.id["a"]])
        self.look(p)
        self.assertEqual(self.act(p, {"remove": self.id["a"]})[1]["error"]["message"],
                         "Server 2 serves now. Apply a layout without it first, then remove it.")
        self.assertEqual(self.act(p, {"remove": self.here})[1]["error"]["message"], "The main PC cannot be removed.")
        p.doing = {"what": "check"}
        self.assertEqual(self.act(p, {"remove": self.id["b"]}), p.busy_answer())
        p.doing = None
        (Path(self.tmp, "a", "peers") / "b-by-hand.pem").write_text(self.pem["b"])
        with contextlib.redirect_stdout(io.StringIO()) as log:
            status, answer = p.manage_members({"remove": self.id["b"]})
        self.assertEqual((status, answer["message"]), (200, members.REMOVED.format("PC 3")))
        self.assertIn("after removing PC 3: Server 2 keeps a copy in its peers/", log.getvalue())
        self.assertEqual(answer["still"], ["Server 2 keeps a copy in its peers/ that this PC cannot delete: delete it "
                                           "there by hand."])
        self.assertEqual(self.link_test("a"), set())
        self.assertNotIn(self.fp["b"], pool_members.trusted(self.main))
        self.assertEqual([n["name"] for n in pool_members.read_nodes(self.cluster)], ["Server 2"])
        self.assertEqual(self.look(p)["protection"], ["tls", "relay"])
        (Path(self.tmp, "a", "peers") / "b-by-hand.pem").unlink()
        self.assertEqual(self.look(p)["protection"], ["tls", "control", "relay"])
        busy.clear()
        self.assertEqual(self.look(p)["protection"], ["tls", "control", "invite", "relay"])

    def test_remove_takes_back_what_an_apply_handed_out(self):
        self.agent("a")
        self.agent("b")
        p = self.pool(["a", "b"], serving=[self.id["a"]])
        handed = Path(self.tmp, "a", "peers", f"{self.fp['b']}.pem")
        handed.write_text(sj.canonical_pem(self.pem["b"]))
        self.look(p)
        with contextlib.redirect_stdout(io.StringIO()) as log:
            status, answer = p.manage_members({"remove": self.id["b"]})
        self.assertEqual((status, answer["still"]), (200, []))
        self.assertIn("after removing PC 3: no other member keeps a copy of its certificate.", log.getvalue())
        self.assertNotIn("keep their copy", log.getvalue())
        self.assertFalse(handed.exists())
        self.assertEqual(p.reports[self.id["a"]]["trust"]["peers"], [self.here])
        by_hand = Path(self.tmp, "a", "peers", "b-by-hand.pem")
        by_hand.write_text(self.pem["b"])
        self.look(p)
        self.assertTrue(by_hand.exists())
        self.assertEqual(members.still(p, p.gather(), self.fp["b"]),
                         ["Server 2 keeps a copy in its peers/ that this PC cannot delete: delete it there by hand."])
        (self.main / "peers" / "b-again.pem").write_text(self.pem["b"])
        self.assertNotIn(self.fp["b"], members.held_certs(p, p.gather()))

    def test_a_bad_answer_does_not_stop_the_take_back_for_the_next_member(self):
        for n in ("a", "b", "h"):
            self.agent(n)
        p = self.pool(["a", "b", "h"], serving=[self.id["a"]])
        handed = [Path(self.tmp, n, "peers", f"{self.fp['h']}.pem") for n in ("a", "b")]
        for f in handed:
            f.write_text(sj.canonical_pem(self.pem["h"]))
        self.look(p)
        real, dropped = members.call, []

        def call(keys, spec, path, body=None):
            if path == "/trust" and (body or {}).get("peers"):
                dropped.append(spec["fingerprint"])
            if path == "/info" and dropped[-1:] == [self.fp["a"]] == [spec["fingerprint"]]:
                raise ValueError("not JSON")
            return real(keys, spec, path, body)
        with mock.patch.object(members, "call", call):
            status, _ = self.act(p, {"remove": self.id["h"]})
        self.assertEqual((status, [f.exists() for f in handed]), (200, [False, False]))
        self.assertEqual(dropped, [self.fp["a"], self.fp["b"]])

    def test_a_worker_started_while_a_copy_by_hand_was_there_holds_invite_back(self):
        """Server 2 keeps a copy of the removed PC 3 in its peers/ and runs no worker; a worker starts (an apply), the
        copy is deleted: that worker still accepts PC 3, so "invite" stays out until Server 2 is seen without it."""
        busy = []
        self.agent("a", running=busy)
        self.agent("b")
        p = self.pool(["a", "b"], serving=[self.id["a"]])
        self.look(p)
        (Path(self.tmp, "a", "peers") / "b-by-hand.pem").write_text(self.pem["b"])
        self.assertEqual(self.act(p, {"remove": self.id["b"]})[0], 200)
        self.assertNotIn("invite", self.look(p)["protection"])
        busy.append(7841)
        (Path(self.tmp, "a", "peers") / "b-by-hand.pem").unlink()
        self.assertNotIn("invite", self.look(p)["protection"])
        busy.clear()
        self.assertIn("invite", self.look(p)["protection"])

    def test_a_removed_pc_left_as_a_driver_or_in_this_pcs_folders_holds_invite_back(self):
        self.agent("a")
        self.agent("b")
        p = self.pool(["a", "b"], serving=[self.id["a"]])
        self.look(p)
        self.assertEqual(self.act(p, {"remove": self.id["b"]})[0], 200)
        self.assertIn("invite", self.look(p)["protection"])
        for folder in (Path(self.tmp, "a", "overseers"), self.main / sn.LINK_DIR, self.main / "overseers"):
            folder.mkdir(exist_ok=True)
            (folder / "b.pem").write_text(self.pem["b"])
            self.assertNotIn("invite", self.look(p)["protection"], folder)
            (folder / "b.pem").unlink()
        self.assertIn("invite", self.look(p)["protection"])

    def test_a_cut_off_removal_is_never_handed_out(self):
        """PC 3's removal stopped after members.json: the handout leaves it out even before the first look's recover(),
        and that look finishes the removal."""
        self.agent("a")
        p = self.pool(["a", "b"])
        pool_members.save(self.cluster, {"v": 1, "waiting": [], "removed": [self.fp["b"]]})
        p.recovered = True
        self.look(p)
        self.assertEqual(self.link_test("a"), set())
        p.recovered = False
        self.look(p)
        self.assertEqual(([n["name"] for n in pool_members.read_nodes(self.cluster)], self.link_test("a")),
                         (["Server 2"], set()))
        self.assertNotIn(self.fp["b"], pool_members.trusted(self.main))

    def test_link_tests_and_applies_reach_no_other_member(self):
        """PC 5's entry gives Server 2's agent address: a link test of PC 5 and an apply with it send Server 2 nothing,
        the apply is refused as PC 5 not answering, and a worker entry at that address reaches nobody, Server 2's own
        name included, nor does one without a cluster entry."""
        url = self.agent("a")
        p = self.pool(["a", "h"], {"h": url})
        Path(self.cluster.parent, "check.json").write_text(json.dumps({"v": 1, "pcs": {}, "links": []}))
        g = p.gather()
        self.seen["a"].clear()
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(p.start_check({"pair": [self.here, self.id["h"]]})[0], 200)
            t0 = time.time()
            while p.check["running"] and time.time() - t0 < 60:
                time.sleep(0.05)
            self.assertEqual(pool_apply.refusal(p, g, {"name": "Pool B", "model": "m", "pcs": [self.here, self.id["h"]],
                                                       "cuts": [30], "path": "chain"}),
                             (pool_apply.SILENT.format(pc="PC 5"), None))
            stopped = stage_tune.stop_workers([(pool_apply.member_node(g, {"name": name, "agent": agent}), 7841)
                                               for name, agent in (("PC 5", url), ("Server 2", url), ("Server 9", url),
                                                                   ("Server 9", "https://127.0.0.1:1"))], 5)
        self.assertEqual(self.seen["a"], [])
        self.assertTrue(all(" still runs " in line for line in stopped), stopped)
        saved = pool_check.read_results(Path(self.cluster.parent, "check.json"))
        self.assertNotIn("info", saved["pcs"].get(self.id["h"], {}))

    def test_a_redirect_is_not_followed(self):
        """Server 2's agent sends its /info, and the link test's transfer to it, to another address with its own key:
        the call stops there."""
        other = self.agent("a")
        self.pool(["a"])
        d = Path(self.tmp, "a")

        class Moved(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(302)
                self.send_header("Location", other + "/info")
                self.send_header("Content-Length", "0")
                self.end_headers()

            do_POST = do_GET

            def log_message(self, fmt, *args):
                pass
        srv = sn.TlsServer(("127.0.0.1", 0), Moved, sn.tls_context(d, True))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        self.assertEqual(members.call(str(self.main), {"fingerprint": self.fp["a"], "agent": other}, "/info")["ok"],
                         True)
        moved = members.call(str(self.main), {"fingerprint": self.fp["a"],
                                              "agent": f"https://127.0.0.1:{srv.server_address[1]}"}, "/info")
        self.assertEqual((moved["ok"], moved["error"][:8]), (False, "HTTP 302"))
        moved = members.node(str(self.main), {"fingerprint": self.fp["a"],
                                              "agent": f"https://127.0.0.1:{srv.server_address[1]}"})
        with self.assertRaises(urllib.error.HTTPError):
            pool_check.sink_mb_s(moved, 0)
        nothing = members.call(str(self.main), {"agent": other}, "/info")
        self.assertEqual((nothing["ok"], nothing.get("unanswered")), (False, True))

    def test_a_members_words_never_reach_the_log(self):
        """A /trust refusal is logged as a fixed line, and a removed PC left in the link-test/ of a member this PC does
        not drive is named as a copy to delete by hand."""
        p = self.pool(["a", "b"], serving=[])
        report = {"peers": [self.here], "link_test": [self.id["b"]], "drivers": [self.id["a"], self.here]}
        answers = {"/info": {"ok": True, "trust": report, "workers": []},
                   "/trust": {"ok": False, "error": "evil\x1b[31m words\nnext line"}}
        with mock.patch.object(members, "call", side_effect=lambda keys, spec, path, body=None: answers[path]), \
                contextlib.redirect_stdout(io.StringIO()) as log:
            p.view()
            wait_idle(p)
            answers["/info"] = {"ok": True, "trust": {**report, "drivers": None}, "workers": []}
            status, answer = p.manage_members({"remove": self.id["b"]})
        self.assertIn("PC 3 did not take the other members' certificates: its agent refused or did not answer.",
                      log.getvalue())
        self.assertNotIn("evil", log.getvalue())
        self.assertEqual((status, answer["still"]), (200, ["Server 2 keeps a copy in its link-test/ that this PC cannot "
                                                           "delete: delete it there by hand."]))

    def test_an_action_reads_the_pool_only_once_it_holds_it(self):
        p = self.pool(["a"])
        p.doing = {"what": "apply"}
        with mock.patch.object(p, "gather", wraps=p.gather) as read:
            self.assertEqual(self.act(p, {"remove": self.id["a"]}), p.busy_answer())
        read.assert_not_called()

    def test_a_members_odd_answers_break_nothing(self):
        """A "trust" of the wrong inner shape is kept as unknown, and a /trust answer that is not an object reads as
        refused: GET /pool and the approve's answer still come."""
        p = self.pool(["a"])
        odd = {"ok": True, "trust": {"peers": [{}], "link_test": [[]], "drivers": [1]}, "workers": "x"}
        fine = {"ok": True, "trust": {"peers": [self.here], "link_test": [], "drivers": [self.id["a"], self.here]},
                "workers": []}
        answers = {"/info": odd, "/trust": ["not", "an object"]}
        with mock.patch.object(members, "call", side_effect=lambda keys, spec, path, body=None: answers[path]):
            got = self.look(p)
            self.assertEqual((p.reports[self.id["a"]], got["protection"]), ({"trust": None, "workers": None},
                                                                            ["tls", "relay"]))
            answers["/info"] = fine
            pool_members.add_waiting(self.cluster, self.main, self.pem["c"], "127.0.0.1:7840")
            status, answer = self.act(p, {"approve": self.id["c"]})
            self.assertEqual(status, 200)
            self.look(p)
            wait_free(p)

    def test_control_needs_every_member_driven_by_this_pc_alone(self):
        self.agent("a")
        p = self.pool(["a"])
        self.assertEqual(self.look(p)["protection"], ["tls", "control", "invite", "relay"])
        (Path(self.tmp, "a", "peers") / "c-by-hand.pem").write_text(self.pem["c"])
        self.assertEqual(self.look(p)["protection"], ["tls", "invite", "relay"])
        (Path(self.tmp, "a", "peers") / "c-by-hand.pem").unlink()
        (Path(self.tmp, "a", "overseers") / "c.pem").write_text(self.pem["c"])
        self.assertEqual(self.look(p)["protection"], ["tls", "invite", "relay"])
        shutil.rmtree(Path(self.tmp, "a", "overseers"))
        self.assertEqual(self.look(p)["protection"], ["tls", "relay"])

    def test_rename_refuse_and_a_key_folder_that_is_not_the_cluster_files(self):
        p = self.pool(["a"])
        pool_members.add_waiting(self.cluster, self.main, self.pem["c"], "127.0.0.1:7840")
        self.assertEqual(self.act(p, {"rename": self.id["a"], "name": "Big PC"})[0], 200)
        self.assertEqual(self.act(p, {"refuse": self.id["c"]})[0], 200)
        got = self.look(p)
        self.assertEqual(([x["name"] for x in got["pcs"]], got["waiting"]), (["Main PC", "Big PC"], []))
        self.engine.spawn = ("strata", [], None, None, {"STRATA_STAGE_TLS": str(Path(self.tmp, "a"))}, False, None)
        self.assertEqual(self.act(p, {"refuse": self.id["c"]}),
                         (409, {"error": {"type": "members_refused", "message": members.KEYS}}))


    def test_a_network_name_is_kept_on_each_of_its_pcs(self):
        """{"network": IDS, "name": NAME} names this PC and a member alike and GET /pool shows it on both; a name with a
        line break and an id of no PC are refused with the cluster file left as it was, and "" takes a name away."""
        p = self.pool(["a", "b"])
        self.assertEqual(self.act(p, {"network": [self.here, self.id["a"]], "name": " Sam's home "}),
                         (200, {"ok": True, "message": "The network is Sam's home now."}))
        self.assertEqual([x["network"] for x in self.look(p)["pcs"]], ["Sam's home", "Sam's home", None])
        before = self.cluster.read_text()
        self.assertEqual(self.act(p, {"network": [self.here], "name": "Home\nAway"}),
                         (409, {"error": {"type": "members_refused", "message": pool_members.NETWORK_RULE}}))
        self.assertEqual(self.act(p, {"network": [self.id["c"]], "name": "Home"})[0], 409)
        self.assertEqual(self.act(p, {"network": self.here, "name": "Home"})[0], 400)
        self.assertEqual(self.cluster.read_text(), before)
        self.assertEqual(self.act(p, {"network": [self.id["a"]], "name": ""})[0], 200)
        self.assertEqual([x["network"] for x in self.look(p)["pcs"]], ["Sam's home", None, None])

    def test_the_owners_limits_are_kept_on_the_member(self):
        """{"limit": ID, "vram_mib", "ram_mib", "off"} goes on the member's cluster entry and GET /pool shows it as
        "cap", "limit" and "off"; a PC out of use gets no link test; null takes a limit away, this PC and a body of
        another shape are refused."""
        p = self.pool(["a"])
        self.assertEqual(self.act(p, {"limit": self.id["a"], "vram_mib": 6144, "ram_mib": None, "off": True})[0], 200)
        pc = self.look(p)["pcs"][1]
        self.assertEqual((pc["cap"], pc["limit"]["vram_mib"], pc["off"]),
                         ({"vram_mib": 6144, "ram_mib": None}, 6144, True))
        self.assertEqual(p.pairs_to_test({}, p.gather()), set())
        self.assertEqual(self.act(p, {"limit": self.here, "vram_mib": 6144, "ram_mib": None, "off": False})[0], 409)
        for bad in ({"limit": self.id["a"], "vram_mib": 0, "ram_mib": None, "off": False},
                    {"limit": self.id["a"], "vram_mib": None, "ram_mib": None, "off": 1}):
            self.assertEqual(self.act(p, bad)[0], 400, bad)
        self.assertEqual(self.act(p, {"limit": self.id["a"], "vram_mib": None, "ram_mib": 8192, "off": False})[0], 200)
        entry = json.loads(self.cluster.read_text())["nodes"][0]
        self.assertEqual((entry.get("max_vram_mib"), entry["max_ram_mib"], "off" in entry), (None, 8192, False))

    def test_the_owners_cards_are_kept_on_the_member(self):
        """"cards" is kept as given, [] too (no card of the PC), with "cards_by": "owner"; a save without it keeps the
        entry's; a card number twice, below 0 or not a whole number is refused, and more than GET /pool's
        "cards_per_pc" with its own line."""
        p, body = self.pool(["a"]), {"limit": self.id["a"], "vram_mib": None, "ram_mib": None, "off": False}
        self.assertEqual(self.look(p)["cards_per_pc"], 2)
        self.assertEqual(self.act(p, {**body, "cards": [0, 1, 2]}), (400, {"error": {"message": members.ONE_CARD}}))
        for cards, kept in (([0, 1], [0, 1]), ([1], [1]), ([], []), (None, [])):
            self.assertEqual(self.act(p, body if cards is None else {**body, "cards": cards})[0], 200)
            entry = json.loads(self.cluster.read_text())["nodes"][0]
            self.assertEqual((entry["cards"], entry["cards_by"]), (kept, "owner"))
        self.assertEqual(next(x for x in self.look(p)["pcs"] if x["id"] == self.id["a"])["cards_by"], "owner")
        for bad in ([0, 0], [-1], [True], "0", [0.5]):
            self.assertEqual(self.act(p, {**body, "cards": bad})[0], 400, bad)
        cluster = json.loads(self.cluster.read_text())
        cluster["nodes"][0]["cards"] = [2, 1, 0]
        self.cluster.write_text(json.dumps(cluster))
        self.assertEqual(next(s for pid, _, s, _ in p.gather()["pcs"] if pid == self.id["a"])["cards"], [2, 1])

    def test_cards_null_hands_the_owners_pick_to_the_fastest_test(self):
        """"cards": null keeps a PC's cards and makes them the fastest test's: on a member and on the main PC; a PC with
        no pick is left as it is (no "main" block is written) and the answer says nothing changed.  Nothing goes
        stale."""
        p, body = self.pool(["a"]), {"limit": self.id["a"], "vram_mib": None, "ram_mib": None, "off": False}
        main = {**body, "limit": self.here}
        name = json.loads(self.cluster.read_text())["nodes"][0]["name"]
        self.assertEqual([self.act(p, {**x, "cards": None})[1]["message"] for x in (body, main)],
                         [f"Nothing changed on {name}.", members.MAIN_SAME])
        cluster = json.loads(self.cluster.read_text())
        self.assertNotIn("cards", cluster["nodes"][0])
        self.assertNotIn("main", cluster)
        for asked in ({**body, "cards": [0, 1]}, {**main, "cards": [1, 0]}):
            self.assertEqual(self.act(p, asked)[0], 200)
        self.assertEqual(self.act(p, {**body, "cards": None})[1]["message"],
                         f"The fastest test may change {name}'s graphics cards now.")
        said = "The fastest test may change the main PC's graphics cards now."
        self.assertEqual(self.act(p, {**main, "cards": None}), (200, {"ok": True, "message": said}))
        cluster = json.loads(self.cluster.read_text())
        self.assertEqual((cluster["nodes"][0]["cards"], cluster["nodes"][0]["cards_by"], cluster["main"]),
                         ([0, 1], "fastest", {"cards": [1, 0], "cards_by": "fastest"}))
        self.assertEqual([(x["cards_by"], x["stale_limit"]) for x in self.look(p)["pcs"][:2]],
                         [("fastest", False), ("fastest", False)])

    def test_the_main_pcs_cards_are_kept_in_the_main_block(self):
        """The main PC's id takes "cards" alone, one at least, into the cluster file's "main" block, which then is its
        pick; without "cards" nothing changes; limits, "off" or no card are refused with one line."""
        p, body = self.pool(["a"]), {"limit": self.here, "vram_mib": None, "ram_mib": None, "off": False}
        self.assertEqual(self.act(p, {**body, "cards": [1, 0]})[0], 200)
        self.assertEqual(json.loads(self.cluster.read_text())["main"], {"cards": [1, 0], "cards_by": "owner"})
        self.assertEqual((p.gather()["main"]["cards"], self.look(p)["pcs"][0]["cards_by"]), ([1, 0], "owner"))
        self.cluster.write_text(json.dumps({**json.loads(self.cluster.read_text()), "main": {}}))
        p.config["gpu"] = [0, 1]
        self.engine.spawn = ("strata", ["--layer-split", "30", "--remote-stage", "x:1"], *self.engine.spawn[2:])
        self.assertEqual(p.gather()["main"]["cards"], [0])
        self.cluster.write_text(json.dumps({**json.loads(self.cluster.read_text()), "main": {"cards": [1, 0],
                                                                                             "cards_by": "owner"}}))
        self.assertEqual(self.act(p, body), (200, {"ok": True, "message": members.MAIN_SAME}))
        self.assertEqual(json.loads(self.cluster.read_text())["main"], {"cards": [1, 0], "cards_by": "owner"})
        for bad in ({**body, "cards": []}, {**body, "vram_mib": 4096, "cards": [0]},
                    {**body, "off": True, "cards": [0]}):
            self.assertEqual(self.act(p, bad), (409, members.refused(members.MAIN_CARDS)), bad)

    def test_the_expert_card_is_saved_with_the_cards(self):
        """"expert_card" goes beside the main PC's "cards": a card, "none", or null to take it away.  A card that is not
        one of two ticked, or that this PC does not have, and a member's are refused; a save without the field keeps the
        choice while it still names one of two cards, and says when it took it away; the hand-back takes it away.
        Another shape, or the field without a list of cards, is no body."""
        p, body = self.pool(["a"]), {"limit": self.here, "vram_mib": None, "ram_mib": None, "off": False}

        def main() -> dict:
            return json.loads(self.cluster.read_text())["main"]
        saved = "The main PC's graphics cards are saved."
        dropped = saved + pool_members.EXPERT_DROPPED
        for asked, kept, said in (({"cards": [0, 1], "expert_card": 1}, 1, saved), ({"cards": [1, 0]}, 1, saved),
                                  ({"cards": [0, 2]}, None, dropped), ({"cards": [0, 1], "expert_card": 0}, 0, saved),
                                  ({"cards": [0]}, None, dropped), ({"cards": [0, 1], "expert_card": "none"}, "none", saved),
                                  ({"cards": [0]}, "none", saved), ({"cards": [0, 1], "expert_card": None}, None, saved)):
            self.assertEqual(self.act(p, {**body, **asked}), (200, {"ok": True, "message": said}), asked)
            self.assertEqual(main(), {"cards": asked["cards"], "cards_by": "owner",
                                      **({} if kept is None else {"expert_card": kept})})
        before = self.cluster.read_text()
        for asked in ({"cards": [1], "expert_card": 1}, {"cards": [0, 1], "expert_card": 2}):
            self.assertEqual(self.act(p, {**body, **asked}), (409, members.refused(members.EXPERT_CARD)), asked)
        p.live[self.here] = {"gpus": [{"name": "RTX 3080", "vram_mib": 10240}]}
        self.assertEqual(self.act(p, {**body, "cards": [0, 1], "expert_card": 0}),
                         (409, members.refused(members.EXPERT_CARD)))
        p.live.pop(self.here)
        self.assertEqual(self.act(p, {**body, "limit": self.id["a"], "cards": [0, 1], "expert_card": 0}),
                         (409, members.refused(members.EXPERT_MAIN)))
        for bad in ({"cards": [0, 1], "expert_card": True}, {"cards": [0, 1], "expert_card": "0"}, {"expert_card": 0},
                    {"cards": [0, 1], "expert_card": [0]}, {"cards": None, "expert_card": None}):
            self.assertEqual(self.act(p, {**body, **bad})[0], 400, bad)
        self.assertEqual(self.cluster.read_text(), before)
        self.act(p, {**body, "cards": [0, 1], "expert_card": 1})
        self.assertEqual(self.act(p, {**body, "cards": None})[0], 200)
        self.assertEqual(main(), {"cards": [0, 1], "cards_by": "fastest"})


class ReadyLineTest(unittest.TestCase):
    def test_a_pool_server_prints_the_pools_page(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "cluster.json").write_text('{"nodes": []}')
            Path(d, "main.json").write_text('{"pool": "cluster.json", "args": []}')
            p = subprocess.Popen([sys.executable, "-m", "serve.server", "--engine", "mock", "--port", "0", "--config",
                                  str(Path(d, "main.json"))], cwd=Path(__file__).resolve().parents[1],
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            try:
                lines = [p.stdout.readline() for _ in range(3)]
            finally:
                p.kill()
                p.communicate()
        port = lines[0].split("/v1")[0].rsplit(":", 1)[1]
        self.assertEqual(lines[2].strip(), f"open http://127.0.0.1:{port}/#pool for the Pools page; adding and approving "
                                           "PCs works on this PC and from its LAN, by its IP address", lines)


if __name__ == "__main__":
    unittest.main()
