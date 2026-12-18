"""serve/test_health.py - the Monitor's problems (serve/health.py): each kind, the margin before one ends, "since"
kept, a healthy pool under load, PCs that drop out, what a member may send, the server's own check as the one judge,
the one /live gate per agent, what the pool asks and of whom, the problem log, and the routes that serve them.

    python -m unittest serve.test_health
"""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from serve.frontend import ChatTemplate
from serve.health import LOG_KEPT_S, Health
from serve.server import ByteTokenizer, MockEngine, Service, serve

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from serve import members, pool as pools, stages  # noqa: E402

GIB = 1 << 30
A, B, C, D, E = ("a" * 16, "b" * 16, "c" * 16, "d" * 16, "e" * 16)


def worker(**kw) -> dict:
    """A worker under load: VRAM 10.8 / 12 GB, RAM 26.4 / 30 GB used, 64 °C, its link up, its figures from its /live."""
    w = {"address": "192.0.2.10:7841", "state": "connected", "since": 1764201600, "agent": {"ok": True},
         "gpu": {"name": "GPU B", "vram_mib": 12288, "used_mib": 11059, "temp": 64},
         "ram": {"total_mib": 30720, "available_mib": 3686}, **kw}
    return {**w, "live": {"gpu": w["gpu"], "ram": w["ram"]}}


def metrics(*workers, state="generating", **hw) -> dict:
    """GET /metrics with this PC under load (VRAM 9.5 / 10 GB at 78 °C) and `workers` in "stages"."""
    h = {"gpu_mem_used": int(9.5 * GIB), "gpu_mem_total": 10 * GIB, "gpu_temp": 78, "ram_used": 40 * GIB,
         "ram_total": 64 * GIB}
    return {"live": {"state": state}, "hardware": {**h, **hw}, "stages": {"workers": list(workers)}}


def kinds(problems) -> list:
    return [(p["pc"], p["kind"], p["value"]) for p in problems]


def service() -> Service:
    tok = ByteTokenizer()
    return Service(MockEngine(tok, "x"), tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))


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
        apu = worker(gpu={"vram_mib": 10339, "used_mib": 10339, "temp": 70, "shared": True}, ram={"total_mib": 14435, "available_mib": 3891})
        self.assertEqual(Health().judge(metrics(apu)), [])

    def test_a_pc_that_drops_out(self):
        """Switched off while idle (the link says connected, its agent stops answering), after a failed request (the
        link went back to idle), a link down or waiting, each only after its grace; links not while unloaded."""
        cases = [(worker(agent={"ok": False}), "idle", "agent", "silent", 20),
                 (worker(state="idle", agent={"ok": False}), "idle", "link", "idle", 10),
                 (worker(state="reconnecting", since=None), "idle", "link", "reconnecting", 10),
                 (worker(state="down"), "generating", "link", "down", 10)]
        for w, state, kind, value, grace in cases:
            h = Health()
            self.assertEqual(h.judge(metrics(w, state=state), now=100), [], kind)
            self.assertEqual(h.judge(metrics(w, state=state), now=100 + grace - 1), [], kind)
            self.assertEqual(h.judge(metrics(w, state=state), now=100 + grace),
                             [{"pc": 1, "id": None, "name": "GPU B", "kind": kind, "value": value, "since": 100}])
        h = Health()
        for t in (0, 30):
            got = h.judge(metrics(worker(state="down", agent={"ok": False}), state="unloaded"), now=t)
        self.assertEqual(kinds(got), [(1, "agent", "silent")])

    def test_an_idle_link_to_a_pc_that_answers_is_no_problem(self):
        """A link closed after a request is a problem only while its PC's agent does not answer or no worker runs."""
        p = SimpleNamespace(workers_seen=(100.0, [A, B], {B: "runs"}), serving_seen=[A, B], addresses={"192.0.2.10:7841": B})
        h = Health()
        for now in (100, 130):
            self.assertEqual(h.judge(metrics(worker(state="idle"), state="idle"), p, now=now), [])
        p.workers_seen = (130.0, [A, B], {B: "gone"})
        h.judge(metrics(worker(state="idle"), state="idle"), p, now=130)
        self.assertEqual(sorted(x["kind"] for x in h.judge(metrics(worker(state="idle"), state="idle"), p, now=150)),
                         ["link", "worker"])

    def test_a_link_stuck_at_start(self):
        """A first link still being made is a problem once it took as long as an apply gives the engine to start."""
        from serve.pool_apply import MAIN_READY_S
        h, w = Health(), worker(state="connecting", since=None)
        self.assertEqual(h.judge(metrics(w, state="idle"), now=0), [])
        self.assertEqual(h.judge(metrics(w, state="idle"), now=MAIN_READY_S - 1), [])
        self.assertEqual(kinds(h.judge(metrics(w, state="idle"), now=MAIN_READY_S)), [(1, "link", "connecting")])

    def test_the_pools_own_read_of_its_workers(self):
        pool = SimpleNamespace(workers_seen=(100.0, [A, B, C], {B: "silent", C: "gone"}), serving_seen=[A, B, C],
                               addresses={"192.0.2.10:7841": B, "192.0.2.11:7841": C})
        h = Health()
        m = metrics(worker(), worker(address="192.0.2.11:7841"))
        h.judge(m, pool, now=100)
        got = h.judge(m, pool, now=120)
        self.assertEqual([(p["pc"], p["id"], p["kind"], p["value"]) for p in got], [(1, B, "agent", "silent"), (2, C, "worker", "gone")])
        self.assertEqual(h.judge(m, pool, now=131), [])
        h.judge(metrics(), pool, now=100)
        self.assertEqual([(p["pc"], p["id"]) for p in h.judge(metrics(), pool, now=120)], [(None, B), (None, C)])

    def test_one_key_per_pc_while_the_chain_is_found(self):
        """A worker goes by its pool id, matched by its address in the cluster file, from the first check on (the chain
        shows one worker, then both), with its figures from the pool's /live alone: one problem, one "since".  A
        worker in no pool goes by its address, else its place as text."""
        p = pool_with({B: (100.0, live(temp=90)), C: (100.0, live())}, serving=(A, B, C))
        p.addresses = {"192.0.2.10:7841": B, "192.0.2.11:7841": C}
        h = Health()
        for now, ws in ((100, [worker()]), (115, [worker(), worker(address="192.0.2.11:7841", gpu={"temp": 95})])):
            got = h.judge(metrics(*ws), p, now=now)
            self.assertEqual([(x["pc"], x["id"], x["name"], x["kind"], x["since"]) for x in got], [(1, B, "PC 2", "hot", 100)])
        h.judge(metrics(worker(address="192.0.2.99:7841", gpu={"temp": 90}), worker(address=None, gpu={"temp": 90})), now=0)
        self.assertEqual(sorted(h.current), [("#2", "hot"), ("192.0.2.99:7841", "hot")])

    def test_a_worker_is_matched_by_place_only_in_a_pool_members_chain(self):
        p = pool_with({}, serving=(A, B))
        p.addresses = {"pc2.example:7841": B}
        for by_members, key in ((False, "192.0.2.10:7841"), (True, B)):
            p.by_members, h = by_members, Health()
            h.judge(metrics(worker(gpu={"temp": 90})), p, now=100)
            self.assertEqual(sorted(h.current), [(key, "hot")] if not by_members else [], by_members)
            h.judge(metrics(worker(state="down")), p, now=100)
            self.assertEqual([k for k, kind in h.seen], [key])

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


def pool_with(lives: dict, standby=(), serving=(A, B)) -> SimpleNamespace:
    """A pool as the judge reads it: its serving PCs, those on standby, and each PC's last /live (Pool.read_lives)."""
    return SimpleNamespace(serving_seen=list(serving), standby_seen=set(standby), lives=lives, live={}, readings={},
                           read_at=0.0, workers_seen=(0.0, [], {}), names={A: "Main PC", B: "PC 2", C: "PC 3"})


def live(temp=60, available=8000, used=700) -> dict:
    return {"ok": True, "gpus": [{"util": 50, "temp": temp, "power": 100, "used_mib": used, "vram_mib": 12288}], "cpu_load": 5,
            "ram": {"total_mib": 32768, "available_mib": available}}


class Pool(unittest.TestCase):
    def test_pcs_on_standby_are_judged_and_offline_or_unknown_is_no_problem(self):
        p = pool_with({B: (100.0, live()), C: (100.0, live(temp=90)), D: (100.0, None), E: (100.0, {"error": "HTTP 403"})}, standby=(C, D, E))
        self.assertEqual([(x["id"], x["pc"], x["kind"], x["value"]) for x in Health().judge(metrics(), p, now=100)], [(C, None, "hot", 90)])
        p.lives[B] = (100.0, None)
        h = Health()
        h.judge(metrics(), p, now=100)
        self.assertEqual([(x["id"], x["kind"]) for x in h.judge(metrics(), p, now=120)], [(B, "agent"), (C, "hot")])
        self.assertEqual(Health().judge(metrics(), p, now=131), [])
        p.lives[C], p.live, p.read_at = (125.0, None), {C: None}, 125.0
        self.assertEqual([(x["id"], x["kind"]) for x in h.judge(metrics(), p, now=125)], [(B, "agent")])

    def test_every_card_is_judged_and_a_negative_figure_is_not_known(self):
        two = {"ok": True, "gpus": [{"temp": 60, "used_mib": 100, "vram_mib": 12288}, {"temp": 91, "used_mib": 8100, "vram_mib": 8192}],
               "ram": {"available_mib": -5}}
        p = pool_with({B: (100.0, two)}, standby=(B,))
        self.assertEqual([(x["kind"], x["value"]) for x in Health().judge(metrics(), p, now=100)], [("hot", 91), ("vram", 92)])

    def test_during_a_pool_job_an_agent_problem_ends_when_its_live_answers(self):
        """A PC that stopped answering comes back during a long pool job: its "not answering" ends at its first fresh
        /live, not when the job ends."""
        h, seen = Health(), []
        for now, answer, state, busy in ((100, None, "silent", False), (130, None, "silent", False), (145, live(), "runs", True)):
            p = pool_with({B: (now, answer)})
            p.workers_seen = (now, [A, B], {B: state})
            seen.append([x["kind"] for x in h.judge(metrics(), p, now=now, figures_only=busy)])
        self.assertEqual(seen, [[], ["agent"], []])

    def test_a_failed_live_on_standby_keeps_the_problem_until_the_pool_finds_the_pc_offline(self):
        """One /live that fails on a PC on standby is a missing figure: its problem keeps its since; only the pool's
        own read of its agent finding it offline ends it at once."""
        p = pool_with({C: (100.0, live(temp=90))}, standby=(C,))
        h = Health()
        h.judge(metrics(), p, now=100)
        p.lives[C] = (115.0, None)
        self.assertEqual([(x["kind"], x["since"]) for x in h.judge(metrics(), p, now=115)], [("hot", 100)])
        p.live, p.read_at = {C: None}, 115.0
        self.assertEqual(h.judge(metrics(), p, now=116), [])

    def test_a_problem_is_held_from_its_figures_last_read(self):
        p = pool_with({C: (100.0, live(temp=90))}, standby=(C,))
        h = Health()
        h.judge(metrics(), p, now=110)
        p.lives[C] = (131.0, {"ok": True, "gpus": [{}], "ram": {}})
        self.assertEqual(h.judge(metrics(), p, now=131), [])

    def test_vram_comes_from_live_alone(self):
        """A PC's VRAM is judged from its /live, on a card of its own; an agent whose /live has no VRAM is not judged."""
        p = pool_with({B: (100.0, live(used=12200)), C: (100.0, {"ok": True, "gpus": [{"temp": 60}], "ram": {}})}, standby=(B, C))
        self.assertEqual([(x["id"], x["kind"], x["value"]) for x in Health().judge(metrics(), p, now=100)], [(B, "vram", 88)])
        p.lives[B][1]["gpus"][0]["shared"] = True
        self.assertEqual(Health().judge(metrics(), p, now=100), [])

    def test_the_pool_asks_the_pcs_in_use_through_their_gates(self):
        """Every approved PC in use with an agent is asked once; one taken out of use, or not approved, is neither asked
        nor kept; a PC whose /live the chain's read just got through its gate is not asked again."""
        g = {"keys": "k", "pcs": [(A, "Main PC", None, True), (B, "PC 2", {"n": 2, "agent": "https://b:7840"}, True),
                                  (C, "PC 3", {"n": 3, "agent": "https://c:7840"}, True), (D, "PC 4", {"n": 4, "agent": "https://d:7840"}, True),
                                  (E, "PC 5", {"n": 5, "agent": "https://e:7840", "off": True}, True), ("f" * 16, "PC 6", {"n": 6}, False)]}
        self.assertEqual(sorted(pools.in_use(g)), [B, C, D])
        asked = []
        answers = {3: {"ok": False, "error": "HTTP 404: unknown path"}, 4: {"ok": False, "error": "x", "unanswered": True}}
        p = SimpleNamespace(lives={E: (0.0, live())}, lock=threading.Lock())
        with mock.patch.dict(stages._gates, clear=True), \
                mock.patch.object(members, "call", lambda keys, spec, path: asked.append(spec["n"]) or answers[spec["n"]]):
            stages.live_gate("https://b:7840", live)
            pools.Pool.read_lives(p, g)
        self.assertEqual(sorted(asked), [3, 4])
        self.assertEqual({k: v[1] for k, v in p.lives.items()}, {B: live(), C: {"error": "HTTP 404"}, D: None})

    def test_a_page_between_checks_changes_nothing_the_judge_sees(self):
        """GET /pool keeps its read of the serving workers stamped with when that read began, so a page that asks 40 s
        after it does not make an old "silent" new for the judge."""
        p = SimpleNamespace(read_at=100.0, fresh=lambda: True, config={"pool_members": [A, B]}, reports={B: None},
                            run_config=None, chain_broken=lambda: False, serving_seen=[A, B], addresses={})
        g = {"pcs": [(A, "Main PC", None, True), (B, "PC 2", {"port": 7841}, True)], "serving": {"pcs": [A, B], "cuts": [26]}}
        with mock.patch.object(time, "time", return_value=140.0):
            self.assertEqual(pools.Pool.workers(p, g)["workers"], {B: "silent"})
        self.assertEqual(p.workers_seen[0], 100.0)
        h = Health()
        self.assertEqual([h.judge(metrics(), p, now=now) for now in (110, 140)][1], [])

    def test_now_view(self):
        p = SimpleNamespace(lives={B: (100.0, live()), C: (100.0, {"error": "HTTP 404"}), D: (100.0, None), E: (10.0, live())})
        card = {"util": 50, "temp": 60, "power": 100, "used_mib": 700}
        self.assertEqual(pools.now_view(p, B, 110), {**card, "gpus": [{"index": 0, **card}], "cpu_load": 5,
                                                     "ram": {"total_mib": 32768, "available_mib": 8000}})
        self.assertEqual([pools.now_view(p, x, 110) for x in (C, D, E, "x")], [{"error": "HTTP 404"}, None, None, None])


class OwnLook(unittest.TestCase):
    def svc(self, **hw) -> SimpleNamespace:
        tel = SimpleNamespace(snapshot=lambda: {"now": {"gpu_temp": 78, **hw}, "static": {}})
        return SimpleNamespace(draining=False, pool=None, telemetry=tel, engine=SimpleNamespace(unloaded=False), loaded=lambda: False)

    def test_it_runs_with_no_page_once_and_stops_with_the_server(self):
        mon, svc, looked = stages.StageMonitor(), self.svc(gpu_temp=91), threading.Event()
        real = mon.look
        mon.look = lambda s: (real(s), looked.set())
        self.addCleanup(lambda: (mon.stop.set(), mon.thread and mon.thread.join(5)))
        with mock.patch.object(stages, "ROUND_S", 0.01):
            mon.watch(svc)
            first = mon.thread
            mon.watch(svc)
            self.assertIs(mon.thread, first)
            self.assertTrue(looked.wait(5))
            self.assertEqual([(x["kind"], x["value"]) for x in mon.health.current.values()], [("hot", 91)])
            svc.draining = True
            first.join(5)
        self.assertFalse(first.is_alive())

    def test_the_check_asks_for_what_it_judges_and_metrics_judges_nothing(self):
        mon, svc = stages.StageMonitor(), self.svc()
        svc.pool = SimpleNamespace(gather=lambda: {"pcs": []}, read_lives=mock.Mock(), file=Path(tempfile.mkdtemp()) / "c.json",
                                   names={}, serving_seen=[], lives={}, doing=None)
        with mock.patch.object(mon, "view", return_value={"workers": [worker(state="connecting", since=None)]}) as view, \
                mock.patch.object(mon.health, "judge") as judge, mock.patch.object(stages.time, "time", side_effect=[1000.0] + [1060.0] * 9):
            mon.look(svc)
        self.assertEqual(view.call_args.kwargs, {"ask": True, "wait": True, "log": False})
        svc.pool.read_lives.assert_called_once()
        self.assertEqual((judge.call_args.args[0]["live"], judge.call_args.kwargs["now"]), ({"state": "idle"}, 1000.0))


    def test_during_a_pool_job_the_check_judges_the_cards_alone(self):
        """While the pool runs a job: /live is still asked and a hot card judged, no agent is asked for /info, and a
        link problem stays as it was."""
        mon, svc = stages.StageMonitor(), self.svc(gpu_temp=91)
        svc.pool = SimpleNamespace(gather=lambda: {"pcs": []}, read_lives=mock.Mock(), file=Path(tempfile.mkdtemp()) / "c.json",
                                   names={}, serving_seen=[], lives={}, doing=None)
        down = {"workers": [worker(state="down")]}
        with mock.patch.object(mon, "view", return_value=down), mock.patch.object(stages.time, "time", return_value=1000.0):
            mon.look(svc)
        with mock.patch.object(mon, "view", return_value=down), mock.patch.object(stages.time, "time", return_value=1015.0):
            mon.look(svc)
        svc.pool.doing = {"what": "apply"}
        with mock.patch.object(mon, "view", return_value={"workers": [worker(state="connected")]}) as view, \
                mock.patch.object(stages.time, "time", return_value=1030.0):
            mon.look(svc)
        self.assertEqual(view.call_args.kwargs["ask"], False)
        self.assertEqual(svc.pool.read_lives.call_count, 3)
        self.assertEqual(sorted(p["kind"] for p in mon.health.last), ["hot", "link"])
        s = service()
        s.stages.health.last, s.stages.health.last_at = [{"pc": 0, "id": None, "kind": "hot", "value": 90, "since": 1}], 5.0
        with mock.patch.object(Health, "judge", side_effect=AssertionError("metrics judged")):
            m = s.metrics(workers=True)
        self.assertEqual((m["problems"], m["checked_at"]), (s.stages.health.last, 5.0))
        self.assertNotIn("problems", s.metrics())

    def test_old_facts_are_not_known(self):
        """A worker's state past the first and its agent's answer count only while they are FRESH_S old at most."""
        mon = stages.StageMonitor()
        mon.agents_cfg = True
        for addr in ("192.0.2.10:7841", "192.0.2.11:7841"):
            mon.agent_for(addr)
        first, second = (mon.agents[x] for x in ("192.0.2.10:7841", "192.0.2.11:7841"))
        first.ok, first.facts, second.ok = True, {"next": "192.0.2.11:7841", "next_ok": False, "next_error": "down"}, False
        chain = ["192.0.2.10:7841", "192.0.2.11:7841"]
        for at, state, ok in ((time.time(), "down", False), (time.time() - 100, "unknown", None)):
            first.at = second.at = first.log_at = at
            w = mon.worker_view(1, chain[1], chain, None, {}, True)
            self.assertEqual((w["state"], w["agent"]["ok"]), (state, ok))


class Gate(unittest.TestCase):
    """One /live gate per agent: a kept answer inside LIVE_KEEP_S, one call for callers at once, and an agent without
    /live not asked again until its release changes."""
    URL = "https://192.0.2.20:7840"

    def setUp(self):
        gates = mock.patch.dict(stages._gates, clear=True)
        gates.start()
        self.addCleanup(gates.stop)

    def test_an_answer_is_kept_inside_the_window(self):
        ask = mock.Mock(return_value=live())
        first = stages.live_gate(self.URL, ask)
        self.assertEqual(stages.live_gate(self.URL, ask), first)
        stages.gate_of(self.URL)["at"] -= stages.LIVE_KEEP_S
        stages.live_gate(self.URL, ask)
        self.assertEqual(ask.call_count, 2)

    def test_two_callers_at_once_get_one_call(self):
        go, asked, got = threading.Event(), [], []
        self.addCleanup(go.set)

        def ask():
            asked.append(1)
            go.wait(5)
            return live()
        threads = [threading.Thread(target=lambda: got.append(stages.live_gate(self.URL, ask))) for _ in range(2)]
        for th in threads:
            th.start()
        go.set()
        for th in threads:
            th.join(5)
        self.assertEqual((len(asked), len(got), got[0] == got[1]), (1, 2, True))

    def info(self, release):
        """A new /info answer naming `release`, past the /info gate's window."""
        stages.gate_of(self.URL)["info_at"] = 0.0
        return stages.info_gate(self.URL, lambda: {"ok": True, "engine": release})

    def test_an_agent_without_live_is_asked_again_only_after_another_release(self):
        """A remembered 404 is given with when the agent last answered, never as new; the same release keeps it, and
        another one asks again."""
        ask = mock.Mock(return_value={"error": "HTTP 404"})
        self.info("0.1.74-net.1")
        first = stages.live_gate(self.URL, ask)
        stages.gate_of(self.URL)["at"] -= 60
        self.assertEqual(stages.live_gate(self.URL, ask), (first[0] - 60, {"error": "HTTP 404"}))
        at = self.info("0.1.74-net.1")[0]
        self.assertEqual(stages.live_gate(self.URL, ask), (at, {"error": "HTTP 404"}))
        self.assertEqual(ask.call_count, 1)
        self.info("0.1.78-net.1")
        ask.return_value = live()
        self.assertEqual(stages.live_gate(self.URL, ask)[1], live())
        self.assertEqual(ask.call_count, 2)

    def test_only_the_check_takes_a_kept_info(self):
        """The pool's reads always ask; the check takes an answer kept less than INFO_KEEP_S ago and asks past it."""
        ask = mock.Mock(return_value={"ok": True, "engine": "x"})
        stages.info_gate(self.URL, ask)
        stages.info_gate(self.URL, ask)
        self.assertEqual(ask.call_count, 2)
        self.assertEqual(stages.info_gate(self.URL, ask, reuse=True)[0], stages.gate_of(self.URL)["info_at"])
        self.assertEqual(ask.call_count, 2)
        stages.gate_of(self.URL)["info_at"] -= stages.INFO_KEEP_S
        stages.info_gate(self.URL, ask, reuse=True)
        self.assertEqual(ask.call_count, 3)

    def test_the_check_asks_the_chain_at_once_and_reads_no_log(self):
        """Two agents of the chain are asked at the same time (each waits for the other), and without `log` no
        worker's log is read."""
        mon = stages.StageMonitor()
        mon.agents_cfg = {"192.0.2.10:7841": "https://192.0.2.10:7840", "192.0.2.11:7841": "https://192.0.2.11:7840"}
        both = threading.Barrier(2, timeout=5)

        def get(agent, path, keys):
            if path == "/info":
                both.wait()
            return {"ok": True, "engine": "x", "workers": [7841]} if path == "/info" else live()
        with mock.patch.object(stages.Agent, "get", get), \
                mock.patch.object(stages.Agent, "log", side_effect=AssertionError("read a log")):
            mon.ask_agents(list(mon.agents_cfg), "k", wait=True, log=False)
        self.assertEqual([(a.ok, a.log_at) for a in mon.agents.values()], [(True, None), (True, None)])


class Log(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name) / "health-log.json"

    def tearDown(self):
        self.dir.cleanup()

    def look(self, h: Health, temp, now) -> None:
        h.open_log(self.path, now)
        h.judge(metrics(gpu_temp=temp), None, now=now)
        h.note(None, now=now)

    def entries(self) -> list:
        return json.loads(self.path.read_text(encoding="utf-8"))["entries"]

    def test_start_end_and_written_only_on_a_change(self):
        h = Health()
        self.look(h, 90, 100)
        with mock.patch.object(Health, "write") as write:
            self.look(h, 90, 115)
        write.assert_not_called()
        self.assertEqual([(e["kind"], e["start"], e["end"]) for e in self.entries()], [("hot", 100, None)])
        self.look(h, 70, 130)
        self.assertEqual([(e["start"], e["end"], e["down"]) for e in self.entries()], [(100, 130, False)])
        self.assertEqual(h.log_view()["entries"][0]["kind"], "hot")
        self.look(h, 70, 130 + LOG_KEPT_S + 1)
        self.assertEqual(self.entries(), [])

    def test_a_restart_goes_on_only_with_a_problem_seen_again(self):
        self.look(Health(), 90, 100)
        self.look(Health(), 90, 400)
        self.assertEqual([(e["start"], e["end"]) for e in self.entries()], [(100, None)])
        self.look(Health(), 70, 700)
        self.assertEqual([(e["start"], e["end"], e["down"]) for e in self.entries()], [(100, 700, True)])
        self.path.unlink()
        self.look(Health(), 90, 100)
        h = Health()
        for t in (7300, 7315):
            h.open_log(self.path, 7300)
            h.judge(metrics(gpu_temp=None), None, now=t)
            h.note(None, now=t)
        self.assertEqual([(e["start"], e["end"], e["down"]) for e in self.entries()], [(100, 7300, True)])

    def test_a_file_that_cannot_be_read(self):
        """A broken, half-written or other-version file is kept aside (a second one beside the first), an invalid entry
        is dropped and writing goes on, and a read that fails for a passing reason moves nothing."""
        for text in ("{", '{"v": 1, "entries": [{"start": 1, "kind": "ho', "[]", '{"entries": 5}', '{"v": 2, "entries": []}',
                     "[" * 100000):
            self.path.write_text(text, encoding="utf-8")
            self.look(Health(), 90, 100)
            self.assertEqual([e["kind"] for e in self.entries()], ["hot"], text)
            self.path.unlink()
        self.assertEqual(sorted(p.name for p in self.path.parent.glob("*.bad*")),
                         ["health-log.json.bad"] + [f"health-log.json.bad.{n}" for n in range(2, 7)])
        self.assertEqual(self.path.with_name("health-log.json.bad").read_text(encoding="utf-8"), "{")
        bad = {"key": "here", "kind": "hot", "id": None, "pc": 0, "name": None, "value": 90, "start": 1, "end": "x", "down": False}
        self.path.write_text(json.dumps({"v": 1, "entries": [bad]}), encoding="utf-8")
        self.look(Health(), 90, 100)
        self.assertEqual([(e["start"], e["end"]) for e in self.entries()], [(100, None)])
        h = Health()
        with mock.patch.object(Path, "read_text", side_effect=PermissionError(13, "in use")):
            h.open_log(self.path, 100)
        self.assertIsNone(h.log)
        self.assertTrue(self.path.exists())
        h.open_log(self.path, 115)
        self.assertEqual(len(h.log), 1)

    def test_the_page_asks_for_the_newest_n(self):
        h = Health()
        h.open_log(self.path, 0)
        h.log = [{"key": "here", "kind": "hot", "id": None, "pc": 0, "name": None, "value": 90, "start": 1000 + (i // 2) * 10,
                  "end": None, "down": False} for i in range(250)]
        first = h.log_view()
        self.assertEqual((len(first["entries"]), first["older"], first["entries"][0]["start"]), (10, True, 2240))
        self.assertEqual((len(h.log_view("240")["entries"]), h.log_view("240")["older"]), (240, True))
        self.assertEqual([len(h.log_view(n)["entries"]) for n in ("x", None, "-3", "9999")], [10, 10, 1, 250])

    def test_a_failed_write_is_tried_again_at_the_next_check(self):
        h = Health()
        with mock.patch("os.replace", side_effect=PermissionError(13, "in use")):
            self.look(h, 90, 100)
        self.assertFalse(self.path.exists())
        self.look(h, 90, 115)
        self.assertEqual([(e["start"], e["end"]) for e in self.entries()], [(100, None)])

    def test_a_restart_while_the_chain_is_found_keeps_one_entry(self):
        """The server restarts while PC 2 is hot; the first check sees one worker of the chain, the next both: the
        entry goes on under PC 2's id with its old start."""
        self.path.write_text(json.dumps({"v": 1, "entries": [{"key": B, "kind": "hot", "id": B, "pc": 1, "name": "PC 2",
                                                              "value": 90.0, "start": 1000, "end": None, "down": False}]}))
        p = pool_with({B: (2015.0, live(temp=90)), C: (2015.0, live())}, serving=(A, B, C))
        p.addresses = {"192.0.2.10:7841": B, "192.0.2.11:7841": C}
        h = Health()
        h.open_log(self.path, 2000)
        for now, ws in ((2015, [worker()]), (2030, [worker(), worker(address="192.0.2.11:7841")])):
            p.lives = {pid: (now, v) for pid, (_, v) in p.lives.items()}
            self.assertEqual([(x["id"], x["kind"], x["since"]) for x in h.judge(metrics(*ws), p, now=now)], [(B, "hot", 1000)])
            h.note(p, now=now)
        self.assertEqual([(e["key"], e["name"], e["start"], e["end"]) for e in self.entries()], [(B, "PC 2", 1000, None)])


class Routes(unittest.TestCase):
    def get(self, base: str, path: str, key: str | None = None):
        req = urllib.request.Request(base + path, headers={"Authorization": f"Bearer {key}"} if key else {})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, None

    def test_pool_log_and_pool_live(self):
        svc = service()
        svc.api_key = "k"
        httpd = serve(svc, port=0)
        self.addCleanup(lambda: (httpd.shutdown(), httpd.server_close()))
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        self.assertEqual(self.get(base, "/pool/log")[0], 401)
        self.assertEqual(self.get(base, "/pool/log", "k")[0], 404)
        svc.pool = SimpleNamespace(health_log=lambda n: (200, {"n": n}), view=lambda live: {"live": live})
        self.assertEqual(self.get(base, "/pool/log?n=20", "k"), (200, {"n": "20"}))
        self.assertEqual([self.get(base, x, "k")[1] for x in ("/pool", "/pool?live=1")], [{"live": False}, {"live": True}])


if __name__ == "__main__":
    unittest.main()
