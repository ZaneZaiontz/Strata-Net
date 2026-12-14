"""serve/test_health.py - the Monitor's problems (serve/health.py): each kind, the margin before one ends, "since"
kept, a healthy pool under load, PCs that drop out, what a member may send, and GET /metrics carrying the list.

    python -m unittest serve.test_health
"""
from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace

from serve.frontend import ChatTemplate
from serve.health import Health
from serve.server import ByteTokenizer, MockEngine, Service

GIB = 1 << 30


def worker(**kw) -> dict:
    """A worker under load: VRAM 10.8 / 12 GB, RAM 26.4 / 30 GB used, 64 °C, its link up."""
    w = {"address": "192.0.2.10:7841", "state": "connected", "since": 1764201600, "agent": {"ok": True},
         "gpu": {"name": "GPU B", "vram_mib": 12288, "used_mib": 11059, "temp": 64},
         "ram": {"total_mib": 30720, "available_mib": 3686}}
    return {**w, **kw}


def metrics(*workers, state="generating", **hw) -> dict:
    """GET /metrics with this PC under load (VRAM 9.5 / 10 GB at 78 °C) and `workers` in "stages"."""
    h = {"gpu_mem_used": int(9.5 * GIB), "gpu_mem_total": 10 * GIB, "gpu_temp": 78, "ram_used": 40 * GIB,
         "ram_total": 64 * GIB}
    return {"live": {"state": state}, "hardware": {**h, **hw}, "stages": {"workers": list(workers)}}


def kinds(problems) -> list:
    return [(p["pc"], p["kind"], p["value"]) for p in problems]


class Judge(unittest.TestCase):
    def test_a_healthy_pool_under_load_has_no_problem(self):
        self.assertEqual(Health().judge(metrics(worker())), [])

    def test_each_kind(self):
        m = metrics(worker(gpu={"vram_mib": 12288, "used_mib": 12100, "temp": 91},
                           ram={"total_mib": 32768, "available_mib": 400}), gpu_temp=86, ram_used=64 * GIB - 300 * 1048576)
        got = Health().judge(m, now=100)
        self.assertEqual(kinds(got), [(0, "hot", 86), (0, "ram", 300), (1, "hot", 91), (1, "vram", 188), (1, "ram", 400)])
        self.assertTrue(all(p["since"] == 100 for p in got))

    def test_healthy_pcs_keep_their_ram(self):
        """A main PC serving the whole model alone, idle (4262 of 62162 MiB available), a worker under load (about 3.6
        of 30 GiB) and an APU sharing its RAM (about 3.8 of 14.4 GiB): no RAM problem; under 512 MiB is one, until 1 GiB."""
        self.assertEqual(Health().judge(metrics(ram_used=(62162 - 4262) * 1048576, ram_total=62162 * 1048576)), [])
        self.assertEqual(Health().judge(metrics(worker(ram={"total_mib": 30720, "available_mib": 3686}))), [])
        self.assertEqual(Health().judge(metrics(worker(ram={"total_mib": 14745, "available_mib": 3891}))), [])
        h = Health()
        self.assertEqual(kinds(h.judge(metrics(worker(ram={"available_mib": 500})), now=0)), [(1, "ram", 500)])
        self.assertEqual(kinds(h.judge(metrics(worker(ram={"available_mib": 1000})), now=15)), [(1, "ram", 1000)])
        self.assertEqual(h.judge(metrics(worker(ram={"available_mib": 1100})), now=30), [])

    def test_several_cards_are_judged_each(self):
        cards = [{"mem_used": 7 * GIB, "mem_total": 10 * GIB, "temp": 60}, {"mem_used": 8 * GIB - 100 * 1048576, "mem_total": 8 * GIB, "temp": 88}]
        self.assertEqual([(p["kind"], p["value"]) for p in Health().judge(metrics(gpus=cards))], [("hot", 88), ("vram", 100)])

    def test_a_problem_keeps_its_since_and_ends_only_past_the_margin(self):
        h = Health()
        self.assertEqual(h.judge(metrics(gpu_temp=85), now=100)[0]["since"], 100)
        self.assertEqual(h.judge(metrics(gpu_temp=83), now=160)[0]["since"], 100)
        self.assertEqual(h.judge(metrics(gpu_temp=81.9), now=220), [])
        self.assertEqual(h.judge(metrics(gpu_temp=84), now=280), [])
        self.assertEqual(h.judge(metrics(gpu_temp=85), now=340)[0]["since"], 340)

    def test_a_figure_missing_for_one_check_ends_nothing(self):
        h = Health()
        h.judge(metrics(worker(gpu={"temp": 90})), now=100)
        self.assertEqual(kinds(h.judge(metrics(worker(gpu={})), now=102)), [(1, "hot", 90)])
        self.assertEqual(h.judge(metrics(worker(gpu={"temp": 83})), now=104)[0]["since"], 100)
        self.assertEqual(kinds(h.judge(metrics(worker(gpu={})), now=134)), [(1, "hot", 83)])
        self.assertEqual(h.judge(metrics(worker(gpu={})), now=135), [])

    def test_the_vram_limit_is_free_room_and_not_judged_on_a_shared_card(self):
        h = Health()
        self.assertEqual(kinds(h.judge(metrics(worker(gpu={"vram_mib": 32768, "used_mib": 32600})), now=0)), [(1, "vram", 168)])
        self.assertEqual(kinds(h.judge(metrics(worker(gpu={"vram_mib": 32768, "used_mib": 32300})), now=2)), [(1, "vram", 468)])
        self.assertEqual(h.judge(metrics(worker(gpu={"vram_mib": 32768, "used_mib": 32256})), now=4), [])
        self.assertEqual(Health().judge(metrics(worker(gpu={"vram_mib": 32768, "used_mib": 32068}))), [])

    def test_a_shared_memory_pc_under_load_is_fine(self):
        """An APU sharing its 14435 MiB of RAM, serving with 4 GiB kept for the desktop: about 3.8 GiB available at
        the least, its card's memory all in use."""
        apu = worker(gpu={"vram_mib": 10339, "used_mib": 10339, "temp": 70, "shared": True},
                     ram={"total_mib": 14435, "available_mib": 3891})
        self.assertEqual(Health().judge(metrics(apu)), [])

    def test_a_pc_that_drops_out(self):
        """Switched off while idle (the link says connected, its agent stops answering), after a failed request (the
        link went back to idle), a link down or waiting, each only after its grace; links not while unloaded."""
        cases = [(worker(agent={"ok": False}), "idle", "agent", "silent", 20),
                 (worker(state="idle"), "idle", "link", "idle", 10),
                 (worker(state="reconnecting", since=None), "idle", "link", "reconnecting", 10),
                 (worker(state="down"), "generating", "link", "down", 10)]
        for w, state, kind, value, grace in cases:
            h = Health()
            self.assertEqual(h.judge(metrics(w, state=state), now=100), [], kind)
            self.assertEqual(h.judge(metrics(w, state=state), now=100 + grace - 1), [], kind)
            self.assertEqual(h.judge(metrics(w, state=state), now=100 + grace), [{"pc": 1, "id": None, "kind": kind, "value": value, "since": 100}])
        h = Health()
        for t in (0, 30):
            got = h.judge(metrics(worker(state="down", agent={"ok": False}), state="unloaded"), now=t)
        self.assertEqual(kinds(got), [(1, "agent", "silent")])

    def test_the_pools_own_read_of_its_workers(self):
        ids = ["a" * 16, "b" * 16, "c" * 16]
        pool = SimpleNamespace(workers_seen=(100.0, ids, {ids[1]: "silent", ids[2]: "gone"}))
        h = Health()
        m = metrics(worker(), worker(address="192.0.2.11:7841"))
        h.judge(m, pool, now=100)
        got = h.judge(m, pool, now=120)
        self.assertEqual([(p["pc"], p["id"], p["kind"], p["value"]) for p in got],
                         [(1, ids[1], "agent", "silent"), (2, ids[2], "worker", "gone")])
        self.assertEqual(h.judge(m, pool, now=131), [])
        h.judge(metrics(), pool, now=100)
        self.assertEqual([(p["pc"], p["id"]) for p in h.judge(metrics(), pool, now=120)], [(None, ids[1]), (None, ids[2])])

    def test_what_a_member_may_send(self):
        odd = [worker(gpu={"used_mib": 100, "vram_mib": None}), worker(gpu={"used_mib": 100}), worker(gpu={"used_mib": 100, "vram_mib": 0}),
               worker(gpu={"temp": "91"}), worker(ram={"total_mib": "30000", "available_mib": "10"}), worker(gpu=[1], ram="x", agent=5),
               worker(gpu={"temp": float("nan"), "vram_mib": True, "used_mib": 2})]
        for w in odd:
            self.assertEqual(Health().judge(metrics(w)), [], w)
        self.assertEqual(Health().judge(metrics(ram_total=None)), [])
        self.assertEqual(Health().judge(metrics(gpu_mem_used=12 * GIB, gpu_mem_total=10 * GIB)), [])
        self.assertEqual(Health().judge({"live": {"state": "idle"}, "hardware": None, "stages": {"workers": [None, 3]}}), [])
        two = Health().judge(metrics(worker(address=None, gpu={"temp": 90}), worker(address=None, gpu={"temp": 50})))
        self.assertEqual(kinds(two), [(1, "hot", 90)])


class Endpoint(unittest.TestCase):
    def test_metrics_returns_problems_only_with_workers(self):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "x"), tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        self.assertNotIn("problems", svc.metrics())
        self.assertIsInstance(svc.metrics(workers=True)["problems"], list)


if __name__ == "__main__":
    unittest.main()
