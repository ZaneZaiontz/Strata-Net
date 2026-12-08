"""The Pools tab (read-only). Overview: the pool's PCs in layer order from GET /metrics?workers=1's "stages", the layer map
sized from the real layer total, the average decode window's split, and a one-PC pool when there is no remote stage.
Above those, one card per pool from GET /pool with its map, protection line, five figures (estimated beside measured)
and links, then the standby PCs.
PCs and links: every PC's hardware and every link's test result from GET /pool, and a PC's details panel.
Estimator: the POST /pool/estimate body built from the form, the answer drawn, and a line for each failed call.
Layout: the draft's lanes, estimate and save, and Apply: the page's own refusals, the dialog, the POST /pool/apply
answers, the progress and the result's banner.
Security: a sentence for each protection key GET /pool lists, the missing ones under "Not confirmed", and what it does
not cover.
Runs pool.js (and the app.js helpers it shares) under node with stand-ins for the page.

    python -m pytest serve/test_web_pool.py
"""
import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from serve import members, pool as pools, pool_apply, pool_bench, pool_fastest  # noqa: E402

WEB = Path(__file__).resolve().parent / "web"
NODE = shutil.which("node")


def block(text: str, start: str, end: str) -> str:
    a = text.index(start)
    return text[a:text.index(end, a)]


def worker(**kw) -> dict:
    w = {"address": "192.0.2.10:7841", "host": "worker-a", "state": "connected", "layers": [26, 47],
         "round_trip_ms": 23.04, "worker_ms": 21.87, "link_ms": 1.17, "version": "0.2.20", "error": None,
         "gpu": {"name": "GPU B", "vram_mib": 10240, "used_mib": 9216}, "agent": {"ok": True}}
    return {**w, **kw}


def metrics(stages=None) -> dict:
    m = {"live": {"state": "generating"}, "hardware": {"gpu_mem_used": 18 << 30, "gpu_mem_total": 24 << 30},
         "hardware_static": {"gpu_name": "GPU A"},
         "totals": {"since": 1764000000, "requests": 3, "output_tokens": 600, "decode_ms": 10000,
                    "prompt_tokens": 9000, "reused": 1000, "prompt_ms": 10000}}
    if stages is not None:
        m["stages"] = stages
    return m


def two_pc(**kw) -> dict:
    return {"local_layers": [0, 25], "gap_ms": 11.1, "rows": "bf16", "agents": True, "timing": True,
            "provisional": False, "workers": [worker(**kw)]}


S1, S2, PC3 = "a1b2c3d4e5f60718", "0f1e2d3c4b5a6978", "77aa88bb99cc0011"


def pool_state() -> dict:
    """GET /pool: Server 1 with two GPUs and a measured drive, Server 2 from an older agent (no cpu, no drive), PC 3
    never tested; a measured LAN link, a link whose kind changed, and no result for Server 1 to PC 3."""
    return {"v": 1, "self": S1, "check": {"running": False, "round": 0, "rounds": 0, "error": None},
            "pcs": [{"id": S1, "name": "Server 1", "approved": True, "online": True,
                     "gpus": [{"name": "RTX 3080", "vram_mib": 10240}, {"name": "RTX 3070", "vram_mib": 8192}],
                     "ram_mib": 63488, "cpu": {"model": "Ryzen 7 3700X", "cores": 8},
                     "drive": {"kind": "nvme", "pcie_gen": 4, "writable": True, "read_mb_s": 2300.0, "read": "m"},
                     "state": "m", "why": None, "tested_at": 1764201600,
                     "solo": [{"model": "Model A", "memory_mib": 86835, "drive_mib": 3277, "prose_tok_s": 46.0, "state": "m"}]},
                    {"id": S2, "name": "Server 2", "approved": True, "online": True,
                     "gpus": [{"name": "RTX 5070", "vram_mib": 12288}], "ram_mib": 32768, "cpu": None, "drive": None,
                     "state": "m", "why": None, "tested_at": 1764201600, "solo": []},
                    {"id": PC3, "name": "PC 3", "approved": True, "online": True,
                     "gpus": [{"name": "RTX 4060 Ti", "vram_mib": 16384}], "ram_mib": 32768,
                     "cpu": {"model": "Core i5", "cores": 10}, "drive": None,
                     "state": "n", "why": "never", "tested_at": None, "solo": []}],
            "links": [{"a": S1, "b": S2, "kind": "lan", "region": None, "kind_now": "lan", "ping_ms": 0.41,
                       "p90_ms": 0.55, "loss": 0.0, "mbit": [949.0, 952.0], "state": "m", "why": None,
                       "tested_at": 1764201600},
                      {"a": PC3, "b": S2, "kind": "relayed", "region": "fra", "kind_now": "direct", "ping_ms": 19.2,
                       "p90_ms": 24.0, "loss": 0.001, "mbit": [85.0, 290.0], "state": "n", "why": "kind",
                       "tested_at": 1764100000}],
            "models": [{"name": "Model A", "layers": 48, "bytes": 94489280512}],
            "pools": [{"name": "Pool A", "model": "Model A", "pcs": [S1, S2], "cuts": [30], "path": "chain",
                       "applied": True, "estimate": None, "measured": None}],
            "standby": [PC3], "protection": ["tls", "control"]}


def chain_state(n: int) -> dict:
    """GET /pool with one pool of n made-up PCs in order, no cuts, and a measured LAN link between each two neighbours."""
    ids = [f"{k:016x}" for k in range(1, n + 1)]
    pcs = [{"id": i, "name": f"PC {k + 1}", "approved": True, "online": True, "gpus": [], "ram_mib": None, "cpu": None,
            "drive": None, "state": "n", "why": "never", "tested_at": None, "solo": []} for k, i in enumerate(ids)]
    links = [{"a": a, "b": b, "kind": "lan", "region": None, "kind_now": "lan", "ping_ms": 0.5, "p90_ms": 0.6, "loss": 0.0,
              "mbit": [940.0, 941.0], "state": "m", "why": None, "tested_at": 1764201600} for a, b in zip(ids, ids[1:])]
    return {"v": 1, "self": ids[0], "check": {"running": False, "round": 0, "rounds": 0, "error": None}, "pcs": pcs,
            "links": links, "models": [{"name": "Model A", "layers": 48, "bytes": 94489280512}],
            "pools": [{"name": "Pool A", "model": "Model A", "pcs": ids, "cuts": [], "path": "chain", "applied": True,
                       "estimate": None, "measured": None}], "standby": [], "protection": []}


NO_APPLY = {"running": False, "pool": None, "step": None, "pc": None, "step_s": None, "done": 0, "steps": 0, "result": None,
            "line": None, "at": None}


def apply_state() -> dict:
    """pool_state() as the server can give it: Server 1 and Server 2 serving at cut 30 with no saved pool of that
    layout, and Pool B saved as a draft, Server 1 at the head and PC 3 from layer 24."""
    p = pool_state()
    p["pools"] = [{"name": "Pool B", "model": "Model A", "pcs": [S1, PC3], "cuts": [24], "path": "chain", "applied": False,
                   "estimate": None, "measured": None}]
    p["serving"] = {"model": "Model A", "pcs": [S1, S2], "cuts": [30], "path": "chain", "estimate": None, "measured": None}
    p["standby"], p["apply"] = [], dict(NO_APPLY)
    return p


W4, UNTIL = "5e6f7a8b9c0d1e2f", 1764205200
INVITE = "strata-net:bWFkZS11cCBpbnZpdGUgZm9yIHRlc3Rz"
ONLY_HERE = members.ONLY_HERE
NO_ANSWER = "No answer from the server. The change may still have been made: the lists below show what is true now."
OPEN = "It cannot be shown again: if you do not have it, cancel it and make a new one."
HOST_NAME = ("A PC's certificate holds the PC's host name, or the name given to --stage-keygen when its key was made, so "
             "whoever reaches one of these ports sees that name in the TLS handshake.")


def members_state(**kw) -> dict:
    """apply_state() with PC 4 waiting since its join, an open invite, PC 3 not answering, and control and invite among
    the protection lines."""
    p = apply_state()
    p["pcs"][2]["online"] = False
    p.update(waiting=[{"id": W4, "name": "PC 4", "at": 1764201600}], invite={"until": UNTIL},
             protection=["tls", "control", "invite"])
    return {**p, **kw}


NO_FAST = {"running": False, "step": None, "doing": None, "skipped": [], "measuring": None, "trying": None, "seconds": None,
           "result": None, "line": None, "setup": None, "measured": None, "at": None}


def fastest_state(**run) -> dict:
    """apply_state() with rooms 48, 18 and 16, the fastest setup kept as Server 1 and Server 2 at cut 32 (measured
    52.3, PC 3 slower when tried), and "fastest_run" idle updated by `run`."""
    p = apply_state()
    for pc, room in zip(p["pcs"], (48, 18, 16)):
        pc["room"] = room
    p["fastest_run"] = {**NO_FAST, **run}
    p["fastest"] = {"v": 1, "at": 1764201600, "pcs": [S1, S2, PC3], "search": "every",
                    "setup": {"pcs": [S1, S2], "cuts": [32], "path": "chain"}, "measured": dict(SEEN, prose_tok_s=52.3),
                    "tried": [], "reasons": {S1: {"code": "head", "figure": 32, "pc": None},
                                             S2: {"code": "fastest_link", "figure": 949.0, "pc": None},
                                             PC3: {"code": "measured_slower", "figure": 40.25, "pc": None}}}
    return p


def esc(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;").replace("'", "&#39;")


def estimate(**kw) -> dict:
    """An estimate object with numbers: ranges for prose and the 30K prompt, one number for the rest."""
    e = {"ok": True, "why": None, "prose_tok_s": [38.8, 53.5], "code_tok_s": [70.0, 70.0],
         "first_token_s": [0.49, 0.49], "prompt_4k_s": [3.2, 3.2], "prompt_30k_s": [61.0, 84.0], "band": "lan",
         "working": [], "untested": [], "assumed": []}
    return {**e, **kw}


SEEN = {"prose_tok_s": 46.21, "code_tok_s": 71.7, "first_token_s": 0.47, "prompt_4k_s": 3.1, "prompt_30k_s": 66.0}
NO_BENCH = {"running": False, "kind": None, "pool": None, "step": None, "request": 0, "requests": 0, "layout": 0, "layouts": 0,
            "seconds": None, "result": None, "line": None, "at": None}


def bench_row(**kw) -> dict:
    """A benchmark row of GET /pool/history: Pool A, Server 1 and Server 2 cut at 30, its link as check.json keeps it
    (Server 2 first), the estimate taken before it, what it measured and the differences."""
    r = {"type": "bench", "v": 1, "at": 1764201600, "run": 1764201000, "pool": "Pool A",
         "model": {"name": "Model A", "layers": 48, "bytes": 94489280512}, "engine": "0.1.66", "settings": {},
         "layout": {"pcs": [S1, S2], "cuts": [30]}, "links": [{"a": S2, "b": S1, "kind": "lan", "ping_ms": 0.41, "mbit": [952.0, 949.0]}],
         "estimate": estimate(), "own_lines": True, "measured": dict(SEEN),
         "diff": {"prose_tok_s": 0.0, "code_tok_s": 2.4, "first_token_s": -4.1, "prompt_4k_s": -3.1, "prompt_30k_s": 0.0},
         "requests": [12, 12], "wall_s": 312.5, "result": "ok", "line": None, "old": False}
    return {**r, **kw}


SERVED = {"type": "served", "at": 1764190000, "model": "Model A", "layout": {"pcs": [S1, S2], "cuts": [30]}, "measured": SEEN}


def link_row() -> dict:
    """A quick test of the link between Server 1 and Server 2 as GET /pool/history gives it."""
    return {"type": "link", **pool_state()["links"][0], "error": None, "at": 1764180000}


def banner(els: dict, page: str = "lay") -> str:
    """The apply's banner on the Layout page ("lay") or the Overview ("over"): its line, then the seconds beside it."""
    return els[f"pool-apply-{page}-line"]["innerHTML"] + els[f"pool-apply-{page}-time"]["textContent"]


def numbers(tag: str, *names: str) -> list:
    return [float(re.search(f' {name}="([-0-9.]+)"', tag).group(1)) for name in names]


def row(html: str, name: str) -> str:
    return next(r for r in html.split("<tr") if f">{name}<" in r.split("</td>")[0] + "</td>")


@unittest.skipUnless(NODE, "node is needed to run the page's own code")
class PoolTab(unittest.TestCase):
    def run_page(self, calls: str) -> dict:
        app = (WEB / "app.js").read_text(encoding="utf-8")
        code = ("const els = {}; const $ = (id) => (els[id] ||= {id, textContent: '', innerHTML: '', value: '', hidden: false,\n"
                "  setAttribute(k, v) { this[k] = v; }, showModal() { this.open = true; }, close() { this.open = false; },\n"
                "  querySelectorAll() { return []; }, querySelector() { return null; }, contains() { return false; },\n"
                "  scrollIntoView() {}, classList: {toggle() {}, contains() { return false; }}});\n"
                "const fmt = (n, d = 0) => (n == null ? '–' : Number(n).toFixed(d));\n"
                "globalThis.buttons = []; globalThis.document = {querySelectorAll: () => buttons, querySelector: () => null};\n"
                "globalThis.CSS = {escape: (s) => s}; globalThis.handlers = {};\n"
                "globalThis.addEventListener = (k, f) => { handlers[k] = f; };\n"
                "globalThis.matchMedia = () => ({matches: false}); globalThis.innerWidth = 1280;\n"
                "globalThis.ResizeObserver = class { observe() {} };\n"
                "globalThis.headers = (json) => (json ? {'Content-Type': 'application/json'} : {});\n"
                "globalThis.location = {protocol: 'http:', hostname: 'localhost', port: '8081'};\n"
                "globalThis.fetch = () => new Promise(() => {});\n"
                + block(app, "const store = ", "\n};") + "\n};\n"
                + block(app, "const esc = ", "\n") + "\n"
                + block(app, "const gb = ", "\n") + "\n"
                + block(app, "const SPRITE = ", "\n") + "\n"
                + block(app, "const icon = ", "\n") + "\n"
                + block(app, "const WK_STATE", "// #596")
                + (WEB / "pool.js").read_text(encoding="utf-8") + "\n"
                + (WEB / "pool-map.js").read_text(encoding="utf-8") + "\n"
                + f"(async () => {{ {calls} }})().then(() => console.log(JSON.stringify(els)));\n")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pool.js"
            path.write_text(code, encoding="utf-8")
            out = subprocess.run([NODE, str(path)], capture_output=True, text=True, encoding="utf-8", timeout=60, check=True)
        return json.loads(out.stdout)

    def render(self, m: dict) -> dict:
        return self.run_page(f"renderPool({json.dumps(m)});")

    def render_state(self, p, after: str = "") -> dict:
        return self.run_page(f"renderPoolState({json.dumps(p)}); {after}")

    def test_two_pcs(self):
        els = self.render(metrics(two_pc()))
        cells = els["pool-map"]["innerHTML"]
        self.assertFalse(els["pool-map"]["hidden"])
        self.assertEqual((cells.count("<span"), cells.count('data-node="0"'), cells.count('data-node="1"')), (48, 26, 22))
        self.assertIn("Main PC · layers 0–25 · 54.2%", els["pool-legend"]["innerHTML"])
        self.assertIn("Worker PC · layers 26–47 · 45.8%", els["pool-legend"]["innerHTML"])
        self.assertEqual(els["pool-sum"]["textContent"], "2 PCs · 48 layers")
        body = els["pool-body"]["innerHTML"]
        for text in ("overseer + head", "stage", ">v0.2.20<", "18.0 / 24 GB", "9.0 / 10 GB",
                     "21.9 ms on the next PC + 1.2 ms network", "Connected", ">54.2%<", ">45.8%<"):
            self.assertIn(text, body)
        self.assertFalse(els["pool-split-card"]["hidden"])
        self.assertEqual(els["pool-split-sum"]["textContent"], "34.1 ms a window")
        self.assertIn("decode 60.0 tok/s · prompt 800 tok/s", els["pool-speed"]["textContent"])

    def test_cells_follow_the_layer_total(self):
        s = two_pc(layers=[20, 39], host="worker-b")
        s["local_layers"] = [0, 19]
        s["workers"].append(worker(address="192.0.2.11:7841", host="worker-c", layers=[40, 63]))
        els = self.render(metrics(s))
        self.assertIn("Worker PC · layers 40–63 · 37.5%", els["pool-legend"]["innerHTML"])
        self.assertIn("Main PC · layers 0–19 · 31.3%", els["pool-legend"]["innerHTML"])
        self.assertEqual(els["pool-map"]["innerHTML"].count("<span"), 64)
        self.assertIn("The other PCs", els["pool-split-legend"]["innerHTML"])

    def test_a_link_that_is_down_shows_no_times(self):
        els = self.render(metrics(two_pc(state="down", error={"text": "connection refused", "at": 1})))
        self.assertNotIn("ms on the next PC", els["pool-body"]["innerHTML"])
        self.assertIn(">Down<", els["pool-body"]["innerHTML"])
        self.assertTrue(els["pool-split-card"]["hidden"])

    def test_the_older_cards_name_a_worker_by_its_pc(self):
        w = worker(address="worker.example:7841", host="worker.example:7841", state="down",
                   error={"text": "worker.example:7841 refused", "at": 1},
                   agent={"ok": False, "url": "http://worker.example:7842", "error": "timed out"})
        m = metrics({**two_pc(), "workers": [w]})
        els = self.run_page(f"renderPoolState({json.dumps(pool_state())}); renderPool({json.dumps(m)});")
        self.assertIn("Server 2 · layers 26–47 · 45.8%", els["pool-legend"]["innerHTML"])
        self.assertIn(">Server 2<", els["pool-body"]["innerHTML"])
        self.assertIn("No node agent answered on Server 2. See the Monitor tab's Pools card for why.",
                      els["pool-note"]["textContent"])
        for bad in ("worker.example", "7841"):
            self.assertNotIn(bad, json.dumps(els))

    def test_a_stage_never_carries_another_pcs_name(self):
        p = pool_state()
        p["pcs"][1]["approved"] = False
        p["pools"][0].update(pcs=[S1, S2, PC3], cuts=[20, 36])
        s = two_pc(layers=[20, 35])
        s["local_layers"] = [0, 19]
        s["workers"].append(worker(address="worker-c.example:7841", layers=[36, 47]))
        els = self.run_page(f"renderPoolState({json.dumps(p)}); renderPool({json.dumps(metrics(s))});")
        html = els["pool-legend"]["innerHTML"] + els["pool-body"]["innerHTML"]
        self.assertIn("Worker PC · layers 20–35", html)
        self.assertIn("Worker PC · layers 36–47", html)
        self.assertNotIn("PC 3", html)

    def test_monitor_pools_card(self):
        p = apply_state()
        p["serving"].update(measured=dict(SEEN), workers={S2: "runs"}, line=None, not_serving=False)
        m = json.dumps(metrics(two_pc()))
        els = self.run_page(f"renderPoolState({json.dumps(p)}); renderMonitorPools({m});")
        self.assertFalse(els["mon-pool-card"]["hidden"])
        html = els["mon-pool-body"]["innerHTML"]
        for text in ("Serving now", ">Serving<", "2 PCs · 46.2 tok/s prose", ">0–29<", ">30–47<", ">This PC<",
                     ">Connected<", "18.0 / 24 GB", "9.0 / 10 GB", ">1.2 ms<", "On standby: PC 3.", 'href="#pool/map"'):
            self.assertIn(text, html)
        p["serving"].update(workers={S2: "silent"}, line="Server 2 does not answer.", not_serving=True)
        p["pcs"][2]["off"] = True
        html = self.run_page(f"renderPoolState({json.dumps(p)}); renderMonitorPools({m});")["mon-pool-body"]["innerHTML"]
        for text in (">Not serving<", '<p class="pool-banner down">Server 2 does not answer.</p>', ">Not answering<",
                     "Out of use: PC 3."):
            self.assertIn(text, html)
        self.assertNotIn("On standby", html)
        none = json.dumps(metrics())
        self.assertTrue(self.run_page(f"renderPoolState(null); renderMonitorPools({none});")["mon-pool-card"]["hidden"])

    def test_the_monitor_pool_block_shows_a_workers_figures_and_error(self):
        p = apply_state()
        p["serving"].update(measured=dict(SEEN), workers={S2: "runs"}, line=None, not_serving=False)
        s = two_pc(version="0.1.74", since=1764201600, reconnects=3, own_ms=20.5, cache_slots=96, cache_gib=4.5,
                   error={"text": "remote stage: timed out", "at": 1764201600},
                   agent={"ok": False, "url": "https://192.0.2.10:7840", "error": "timed out"})
        s["provisional"] = True
        html = self.run_page(f"renderPoolState({json.dumps(p)}); renderMonitorPools({json.dumps(metrics(s))});")["mon-pool-body"]["innerHTML"]
        for text in ("2 PCs · 46.2 tok/s prose · hand-off rows bf16", ">Own layers<", ">Expert cache<",
                     ">v0.1.74<", ">≥ 3 reconnects<", ">catching up<", ">11.1 ms<", ">20.5 ms<", ">96<", ">4.5 GB<",
                     'title="21.9 ms on this PC + 1.2 ms network">1.2 ms<', 'class="wk-err"', "remote stage: timed out",
                     "No node agent answered at https://192.0.2.10:7840 (timed out): the Own layers, VRAM, Expert cache and engine version come"):
            self.assertIn(text, html)
        self.assertNotIn("Workers set in the run config", html)

    def test_the_monitor_shows_a_remote_stage_without_a_pool_in_a_plain_block(self):
        m = json.dumps(metrics(two_pc(worker_ms=None, link_ms=None)))
        self.assertTrue(self.run_page(f"renderMonitorPools({m});")["mon-pool-card"]["hidden"])
        els = self.run_page(f"poolText = null; renderPoolState(null); renderMonitorPools({m});")
        self.assertFalse(els["mon-pool-card"]["hidden"])
        html = els["mon-pool-body"]["innerHTML"]
        for text in ("Workers set in the run config, not in a pool", ">This PC<", ">GPU B<", ">0–25<", ">26–47<",
                     "title=\"23.0 ms a window, this PC's work included\">23.0 ms<", "9.0 / 10 GB"):
            self.assertIn(text, html)
        self.assertNotIn("#pool/map", html)
        alone = json.dumps(metrics({**two_pc(), "workers": []}))
        html = self.run_page(f"poolText = null; renderMonitorPools({alone});")["mon-pool-body"]["innerHTML"]
        self.assertIn('wk-note">No worker yet', html)
        self.assertNotIn("1 PCs", html)
        p = apply_state()
        p["serving"].update(workers={S2: "runs"}, line=None, not_serving=False)
        s = two_pc()
        s["workers"].append(worker(address="192.0.2.11:7841", gpu={"name": "GPU C", "vram_mib": 8192, "used_mib": 4096}))
        blocks = self.run_page(f"renderPoolState({json.dumps(p)}); renderMonitorPools({json.dumps(metrics(s))});")[
            "mon-pool-body"]["innerHTML"].split('<div class="wk-card">')[1:]
        self.assertEqual(len(blocks), 2)
        self.assertNotIn("9.0 / 10 GB", blocks[0])
        self.assertIn(">GPU C<", blocks[1])

    def test_the_workers_card_is_gone(self):
        page = (WEB / "index.html").read_text(encoding="utf-8") + (WEB / "app.js").read_text(encoding="utf-8")
        for gone in ('id="wk-card"', ">Workers<", "renderWorkers"):
            self.assertNotIn(gone, page)

    def test_link_kind(self):
        body = self.render(metrics(two_pc(link_kind={"kind": "relayed", "region": "fra"})))["pool-body"]["innerHTML"]
        self.assertIn("Tailscale: relayed via fra", body)
        body = self.render(metrics(two_pc(link_kind={"kind": "direct"})))["pool-body"]["innerHTML"]
        self.assertIn("Tailscale: direct", body)
        self.assertNotIn("Tailscale", self.render(metrics(two_pc()))["pool-body"]["innerHTML"])

    def test_text_from_other_pcs_is_escaped(self):
        w = {"host": "<b>host</b>", "gpu": {"name": "<i>gpu</i>", "vram_mib": 10240, "used_mib": 1024},
             "version": "<s>1</s>", "error": {"text": "<img src=x>", "at": 1}, "link_kind": {"kind": "relayed", "region": "<u>r</u>"}}
        els = self.render(metrics(two_pc(**w)))
        html = els["pool-body"]["innerHTML"] + els["pool-legend"]["innerHTML"] + els["pool-map"]["innerHTML"]
        for raw in ("<b>", "<i>", "<s>", "<img", "<u>"):
            self.assertNotIn(raw, html)
        for escaped in ("&lt;i&gt;gpu&lt;/i&gt;", "v&lt;s&gt;1&lt;/s&gt;", "&lt;u&gt;r&lt;/u&gt;"):
            self.assertIn(escaped, html)

    def test_one_pc(self):
        els = self.render(metrics())
        self.assertEqual(els["pool-sum"]["textContent"], "The main PC runs every layer")
        self.assertTrue(els["pool-map"]["hidden"])
        self.assertTrue(els["pool-split-card"]["hidden"])
        self.assertIn("overseer + every layer", els["pool-body"]["innerHTML"])
        self.assertIn("100%", els["pool-body"]["innerHTML"])
        self.assertEqual(els["pool-body"]["innerHTML"].count("<tr>"), 1)
        line = self.run_page("els.t = {textContent: protectText(['tls', 'control'], 1, 0, false)};")["t"]["textContent"]
        self.assertEqual(line, "Members take orders only from this PC and themselves")

    def test_the_pcs_table_shows_specs_and_states(self):
        els = self.render_state(pool_state())
        s1 = row(els["pool-pcs"]["innerHTML"], "Server 1")
        for text in ("RTX 3080", "RTX 3070", "62 GB", "2.3 GB/s", '<span class="pool-trust m">Measured</span>'):
            self.assertIn(text, s1)
        self.assertNotIn(S1, els["pool-pcs"]["innerHTML"].replace(f'data-pc="{S1}"', ""))
        self.assertIn('Model A: <span class="muted">Not served yet</span>', row(els["pool-pcs"]["innerHTML"], "PC 3"))
        self.assertFalse(els["pool-pages"]["hidden"])
        self.assertTrue(els["pool-none"]["hidden"])

    def test_a_pc_from_an_older_agent_shows_unknown(self):
        els = self.render_state(pool_state())
        html = els["pool-pcs"]["innerHTML"]
        cells = row(html, "Server 2").split("<td")
        self.assertIn("Unknown", cells[4])
        self.assertIn("Unknown", cells[5])
        pc3 = row(html, "PC 3")
        self.assertIn("Needs test", pc3)
        self.assertIn("Never tested", pc3)
        for bad in ("undefined", "null", "NaN"):
            self.assertNotIn(bad, html + els["pool-links"]["innerHTML"])

    def test_the_matrix_marks_what_needs_a_test(self):
        html = self.render_state(pool_state())["pool-links"]["innerHTML"]
        rows = {r.split("</th>")[0]: r for r in html.split("<tr><th>")[2:]}
        s1, s2 = rows["Server 1"].split("<td"), rows["Server 2"].split("<td")
        self.assertIn("0.4 ms · 949 / 952 Mbit/s", s1[2])
        self.assertIn("Direct, LAN · 0% loss", s1[2])
        self.assertIn("Measured", s1[2])
        self.assertIn("Needs test", s1[3])
        self.assertIn("Never tested", s1[3])
        self.assertIn("Needs test", s2[3])
        self.assertIn("Was relayed, now direct", s2[3])
        self.assertIn("290 / 85 Mbit/s", s2[3])
        p = pool_state()
        p["links"].append({"a": S1, "b": PC3, "state": "n", "why": "never", "tested_at": None, "error": "<b>refused"})
        s1 = self.render_state(p)["pool-links"]["innerHTML"].split("<tr><th>")[2].split("<td")
        self.assertIn("Test failed: &lt;b&gt;refused", s1[3])
        self.assertNotIn("Never tested", s1[3])

    def test_the_details_panel_lists_hardware_drive_and_links(self):
        els = self.render_state(pool_state(), f"showPc({json.dumps(S1)});")
        panel = els["pc-panel"]
        self.assertTrue(panel["open"])
        for text in ("Ryzen 7 3700X · 8 cores", "RTX 3080", "RTX 3070", "18 GB (10 + 8)", "2.3 GB/s",
                     "Head of Pool A · layers 0–29", "84.8 / 3.2 GB", "46.0 tok/s"):
            self.assertIn(text, panel["innerHTML"])
        links = panel["innerHTML"].split("Links to the other PCs")[1]
        self.assertEqual(links.count("<tr>"), 2)
        self.assertIn("0.4 ms · 949 / 952 Mbit/s", row(links, "Server 2"))
        self.assertIn("Never tested", row(links, "PC 3"))
        links = self.render_state(pool_state(), f"showPc({json.dumps(S2)});")["pc-panel"]["innerHTML"]
        self.assertIn("Was relayed, now direct", row(links.split("Links to the other PCs")[1], "PC 3"))

    def test_no_pool_data_shows_only_the_no_pool_card(self):
        els = self.run_page(f"renderPool({json.dumps(metrics(two_pc()))}); renderPoolState(null);")
        self.assertFalse(els["pool-none"]["hidden"])
        self.assertTrue(els["pool-pages"]["hidden"])
        for name in ("map", "overview", "pcs", "results", "security"):
            self.assertTrue(els[f"pool-page-{name}"]["hidden"])
        self.assertTrue(els["pool-loading"]["hidden"])
        self.assertIn('<p class="muted small" id="pool-loading" role="status">Loading the pool…</p>',
                      (WEB / "index.html").read_text(encoding="utf-8"))
        html = (WEB / "index.html").read_text(encoding="utf-8")
        self.assertIn("No pool yet", html)
        self.assertIn('<div class="monitor" dir="ltr">', html)

    def test_the_no_pool_card_gives_commands_the_tools_take(self):
        """Each command on the card names a tool, a subcommand and flags that tool has, and the cluster file is the
        one POST /pool/start makes."""
        from serve import pool_start
        card = block((WEB / "index.html").read_text(encoding="utf-8"), 'id="pool-none"', 'id="pool-page-overview"')
        commands = re.findall(r'<code class="pool-invite">python (tools/\S+\.py) (\S+)([^<]*)</code>', card)
        self.assertEqual([c[:2] for c in commands], [("tools/stage_join.py", "invite"), ("tools/stage_join.py", "approve"),
                                                     ("tools/stage_fetch.py", "start"), ("tools/stage_tune.py", "start")])
        self.assertIn('<code class="pool-invite">strata-net-join strata-net:...</code>', card)
        self.assertLess(card.index('id="pool-start"'), card.index("<summary>By hand instead</summary>"))
        self.assertLess(card.index("<summary>By hand instead</summary>"), card.index('class="pool-invite"'))
        for tool, sub, rest in commands:
            source = (Path(__file__).resolve().parents[1] / tool).read_text(encoding="utf-8")
            for word in [*([] if "/" in sub else [sub]), *re.findall(r"--[a-z-]+", rest)]:
                self.assertIn(f'"{word}"', source, tool)
        self.assertEqual(pool_start.CLUSTER.relative_to(Path(__file__).resolve().parents[1]).as_posix(),
                         "pool/cluster.json")
        self.assertEqual(card.count("pool/cluster.json"), 4)

    def test_start_a_pool_shows_the_map_or_says_why_not(self):
        p = json.dumps(members_state(waiting=[], invite=None))
        els = self.run_page(
            "renderPoolState(null); const sent = [];\n"
            "globalThis.fetch = async (url, opts) => { sent.push([url, opts && opts.method, opts && opts.body]);\n"
            "  if (url === 'pool/start') return {ok: true, status: 200, json: async () => ({ok: true, saved: false,\n"
            "    line: 'Gone after a <restart>.'})};\n"
            "  if (url === 'pool') return {ok: true, text: async () => " + json.dumps(p) + "};\n"
            "  return new Promise(() => {}); };\n"
            "await $('pool-start').onclick(); els.sent = {innerHTML: sent.slice(0, 2)};")
        self.assertEqual(els["sent"]["innerHTML"], [["pool/start", "POST", "{}"], ["pool", None, None]])
        self.assertTrue(els["pool-none"]["hidden"])
        self.assertFalse(els["pool-page-map"]["hidden"])
        self.assertEqual(els["pool-start-line"]["textContent"], "")
        self.assertEqual((els["pool-map-note"]["innerHTML"], els["pool-map-note"]["className"]),
                         ("Gone after a &lt;restart&gt;.", "pool-est-note"))
        els = self.run_page(
            "renderPoolState(null);\n"
            "globalThis.fetch = async () => ({ok: false, status: 403, json: async () => ({error: {message: 'Only here.'}})});\n"
            "await $('pool-start').onclick();")
        self.assertEqual(els["pool-start-line"]["textContent"], "Only here.")
        self.assertFalse(els["pool-none"]["hidden"])
        self.assertFalse(els["pool-start"]["disabled"])

    def test_the_no_pool_card_from_another_pc_gives_the_tunnel(self):
        """Opened by an address outside the LAN, the card says where a pool is started and gives the tunnel built from
        that address, with USER to fill, and the local address; Copy copies the command. On localhost or a LAN address
        it is today's card."""
        els = self.run_page("""location.hostname = '192.0.2.5'; renderPoolState(null); let copied = '';
            Object.defineProperty(globalThis, 'navigator', {value: {clipboard: {writeText: async (t) => { copied = t; }}}});
            const code = {textContent: 'ssh x'}, status = {textContent: ''}, button = {nextElementSibling: status,
              closest: (s) => (s === '[data-tunnel]' ? button : {querySelector: () => code})};
            handlers.click({target: button}); await new Promise((r) => setTimeout(r, 5)); els.copied = {innerHTML: [copied, status.textContent]};""")
        away = els["pool-none-away"]["innerHTML"]
        self.assertTrue(els["pool-none-here"]["hidden"])
        self.assertFalse(els["pool-none-away"]["hidden"])
        self.assertIn("<span>A pool is started on the main PC, or from its LAN by its IP address.</span>", away)
        self.assertIn('<code class="pool-invite">ssh -N -L 8081:127.0.0.1:8081 USER@192.0.2.5</code>', away)
        self.assertIn('Then open <a href="http://localhost:8081/#pool">http://localhost:8081/#pool</a>', away)
        self.assertEqual(els["copied"]["innerHTML"], ["ssh x", "Copied."])
        for host in ("", "10.0.0.2", "[fd00::2]"):
            els = self.run_page(f"location.hostname = '{host}' || location.hostname; renderPoolState(null);")
            self.assertFalse(els["pool-none-here"]["hidden"], host)
            self.assertTrue(els["pool-none-away"]["hidden"], host)

    def test_text_from_other_pcs_on_the_pcs_page_is_escaped(self):
        p = pool_state()
        p["pcs"][1]["name"] = "<s>pc</s>"
        p["pcs"][1]["gpus"][0]["name"] = "<i>gpu</i>"
        p["links"][0]["region"] = "<u>r</u>"
        els = self.render_state(p, f"showPc({json.dumps(S2)});")
        html = els["pool-pcs"]["innerHTML"] + els["pool-links"]["innerHTML"] + els["pc-panel"]["innerHTML"]
        for raw in ("<s>", "<i>", "<u>"):
            self.assertNotIn(raw, html)
        for escaped in ("&lt;s&gt;pc&lt;/s&gt;", "&lt;i&gt;gpu&lt;/i&gt;", "&lt;u&gt;r&lt;/u&gt;"):
            self.assertIn(escaped, html)

    def test_a_number_never_shows_without_its_badge(self):
        p = pool_state()
        p["pcs"][0]["drive"]["read"] = "x"
        p["pcs"][0]["drive"]["kind"] = "constructor"
        p["pcs"][0]["solo"][0].update(state="constructor", drive_mib=None)
        p["pools"][0]["cuts"] = ["<s>"]
        els = self.render_state(p, f"showPc({json.dumps(S1)});")
        s1 = row(els["pool-pcs"]["innerHTML"], "Server 1")
        self.assertNotIn("2.3 GB/s", s1)
        self.assertIn('84.8 GB / Unknown <span class="pool-trust n">Needs test</span>', s1)
        self.assertNotIn("native code", s1)
        self.assertIn("Head of Pool A<", els["pc-panel"]["innerHTML"])
        self.assertNotIn("<s>", els["pc-panel"]["innerHTML"])

    def test_the_same_answer_twice_draws_once(self):
        changed = pool_state()
        changed["pcs"][0]["name"] = "Server 9"
        els = self.run_page(
            f"let body = {json.dumps(json.dumps(pool_state()))}; let asked = 0;\n"
            "globalThis.headers = () => ({}); globalThis.fetch = async (url) => { if (url === 'pool/history') return new Promise(() => {});\n"
            "  asked++; return {ok: true, text: async () => body}; };\n"
            "await loadPoolState(); els['pool-pcs'].innerHTML = 'kept'; poolAskedAt = 0; await loadPoolState();\n"
            "els.first = {innerHTML: els['pool-pcs'].innerHTML};\n"
            f"body = {json.dumps(json.dumps(changed))}; poolAskedAt = 0; await loadPoolState(); els.asked = {{innerHTML: asked}};")
        self.assertEqual(els["first"]["innerHTML"], "kept")
        self.assertIn("Server 9", els["pool-pcs"]["innerHTML"])
        self.assertEqual(els["asked"]["innerHTML"], 3)

    def test_a_running_check_changes_only_its_line(self):
        running = pool_state()
        running["check"] = {"running": True, "round": 1, "rounds": 3, "error": None}
        els = self.run_page(
            f"let body = {json.dumps(json.dumps(pool_state()))};\n"
            "globalThis.fetch = async () => ({ok: true, text: async () => body});\n"
            "await loadPoolState(); els['pool-pcs'].innerHTML = 'kept'; els['pool-links'].innerHTML = 'kept';\n"
            f"body = {json.dumps(json.dumps(running))}; poolAskedAt = 0; await loadPoolState();\n"
            "els.state = {innerHTML: poolState.check.round};")
        self.assertEqual((els["pool-pcs"]["innerHTML"], els["pool-links"]["innerHTML"]), ("kept", "kept"))
        self.assertEqual(els["pool-check"]["textContent"], "Testing links: round 2 of 3")
        self.assertEqual(els["state"]["innerHTML"], 1)

    def test_a_running_check_is_asked_about_every_second(self):
        running = pool_state()
        running["check"] = {"running": True, "round": 0, "rounds": 2, "error": None, "failed": 0, "pairs": 1}
        els = self.run_page(
            f"let body = {json.dumps(json.dumps(running))}; let asked = 0;\n"
            "globalThis.fetch = async (url) => { if (url === 'pool/history') return new Promise(() => {});\n"
            "  asked++; return {ok: true, text: async () => body}; };\n"
            "const after = async (ms) => { poolAskedAt = Date.now() - ms; await loadPoolState(); return asked; };\n"
            "const counts = [await after(9999), await after(1500)];\n"
            f"body = {json.dumps(json.dumps(pool_state()))};\n"
            "counts.push(await after(1500), await after(1500), await after(5500)); els.asked = {innerHTML: counts};")
        self.assertEqual(els["asked"]["innerHTML"], [1, 2, 3, 3, 4])

    def test_closing_the_panel_gives_focus_to_the_pcs_button_on_the_page(self):
        els = self.render_state(pool_state(), f"""const asked = []; const button = {{focus() {{ els.focused = {{innerHTML: true}}; }}}};
            document.querySelector = (q) => {{ asked.push(q); return button; }};
            showPc({json.dumps(S2)}); $('pc-panel').onclose(); els.asked = {{innerHTML: asked}};""")
        self.assertEqual(els["asked"]["innerHTML"], [f'[data-pc="{S2}"]'])
        self.assertTrue(els["focused"]["innerHTML"])

    def test_a_focused_test_button_keeps_focus_across_a_redraw(self):
        els = self.render_state(pool_state(), """const copy = {focus() { els.focused = {innerHTML: true}; }};
            Object.assign($('pool-page-pcs'), {contains: () => true, querySelector: (q) => { els.asked = {innerHTML: q}; return copy; }});
            document.activeElement = {dataset: {check: '{"pair":["a","b"]}'}}; renderPoolState(poolState);""")
        self.assertEqual(els["asked"]["innerHTML"], '[data-check="{"pair":["a","b"]}"]')
        self.assertTrue(els["focused"]["innerHTML"])

    def test_the_map_is_the_first_page_and_the_old_ones_stay(self):
        """#pool and an unknown page show the Map; #pool/overview and #pool/members typed by hand still show theirs, but
        the nav shows only the Map, Tests and results and Security, with the Map chosen."""
        for page, place, shown in (("undefined", "pool", "map"), ("'nope'", "pool", "map"),
                                   ("'overview'", "pool/overview", "overview"), ("'members'", "pool/members", "members")):
            with self.subTest(page=page):
                els = self.render_state(pool_state(), f"poolPage = 'map'; els.place = {{innerHTML: showPoolPage({page})}};")
                self.assertEqual(els["place"]["innerHTML"], place)
                for name in ("map", "overview", "members", "pcs"):
                    self.assertEqual(els[f"pool-page-{name}"]["hidden"], name != shown)
                    self.assertEqual(els[f"pool-btn-{name}"]["aria-selected"], str(name == shown).lower())
        self.assertIn(">Pool A</h2>", self.render_state(pool_state())["pool-map-head"]["innerHTML"])
        html = " ".join((WEB / "index.html").read_text(encoding="utf-8").split())
        self.assertIn('id="pool-btn-map" aria-controls="pool-page-map" aria-selected="true"', html)
        self.assertIn('<span class="pool-older" aria-hidden="true" hidden>Older pages</span>', html)
        for name in ("overview", "pcs", "layout", "estimator", "members"):
            self.assertRegex(html, rf'id="pool-btn-{name}" [^>]* hidden>')
        self.assertIn('id="pool-page-overview" role="tabpanel" aria-labelledby="pool-btn-overview" hidden>', html)
        self.assertIn('<script src="web/pool.js"></script> <script src="web/pool-map.js"></script>', html)

    def map(self, p, view: str = "rows") -> dict:
        """The Map drawn from p in Rows or Stops: the chain, the strip, the delay line and the totals."""
        els = self.render_state(p, f"mapView = '{view}'; drawMap(poolState);")
        return {k: els[f"pool-map-{k}"]["innerHTML"] for k in ("chain", "strip", "delay", "totals")}

    def test_the_map_draws_the_chain_with_its_strip_delay_and_totals(self):
        """Four PCs in Rows and Stops: a card and a stop each, a two-way link between neighbours, the strip's parts sum
        to the model's layers, the delay is the sum of the pings shown, "N of ROOM" only where GET pool gives a room."""
        p = chain_state(4)
        p["pools"][0]["cuts"] = [12, 24, 36]
        p["pcs"][1]["room"], p["pcs"][3]["room"], p["pcs"][2]["name"] = 20, 5, "<i>PC</i>"
        for view, card in (("rows", r'class="pc"'), ("stops", r'class="stop"')):
            with self.subTest(view=view):
                m = self.map(p, view)
                self.assertEqual(len(re.findall(card, m["chain"])), 4)
                self.assertEqual(m["chain"].count('class="ah back"'), 3)
                self.assertEqual(sum(map(int, re.findall(r'data-n="(\d+)"', m["strip"]))), 48)
                self.assertEqual(re.findall(r'data-ping="([\d.]+)"', m["chain"]), ["0.5"] * 3)
                self.assertIn('data-total="1.5"', m["delay"])
                self.assertIn("1 to 4: <b>0.8 ms</b> · there and back <b>1.5 ms</b> · links only", m["delay"])
                self.assertIn("12 of 20", m["chain"])
                self.assertIn("over by 7", m["chain"])
                self.assertEqual(m["chain"].count('<span class="hold">12 layers</span>'), 2)
                self.assertNotIn("<i>PC", json.dumps(m))
                self.assertIn(">4 PCs · space for 25 layers · the model has 48<", m["totals"])

    def test_the_map_outlines_each_run_of_pcs_on_one_network(self):
        """Two LAN groups joined by an internet link are two runs; Home, Away, Home is three, the first and last on
        the same network; one network is none."""
        two, back, one = chain_state(4), chain_state(3), chain_state(4)
        two["links"][1]["kind"] = "direct"
        for l in back["links"]:
            l["kind"] = "direct"
        back["links"].append({**back["links"][0], "a": back["pcs"][0]["id"], "b": back["pcs"][2]["id"], "kind": "lan"})
        runs = self.run_page("".join(f"els.{name} = mapNets({json.dumps(p['links'])}, {json.dumps([pc['id'] for pc in p['pcs']])});"
                                     for name, p in (("two", two), ("back", back), ("one", one))))
        ids = [f"{k:016x}" for k in range(1, 5)]
        self.assertEqual(runs["two"], [{"net": 0, "ids": ids[:2]}, {"net": 1, "ids": ids[2:]}])
        self.assertEqual(runs["back"], [{"net": 0, "ids": ids[:1]}, {"net": 1, "ids": ids[1:2]}, {"net": 0, "ids": ids[2:3]}])
        self.assertEqual(runs["one"], [])

    def test_each_outline_carries_the_name_most_of_its_pcs_have(self):
        """Two networks: the unnamed one reads "Network 1", the other the name two of its three PCs have, escaped; a tie
        takes the first PC's name."""
        p = chain_state(5)
        p["links"][1]["kind"] = "direct"
        for pc, name in zip(p["pcs"][2:], ("<b>Home</b>", "Away", "<b>Home</b>")):
            pc["network"] = name
        els = self.render_state(p, "const runs = mapNets(poolState.links, poolState.pcs.map((pc) => pc.id));"
                                   "els.names = {innerHTML: runs.map((run) => mapNetName(poolState, run))};"
                                   "els.tags = {innerHTML: runs.map((run, i) => netTagHtml({...run, name: mapNetName(poolState, run)}, i))};"
                                   "delete poolState.pcs[4].network; els.tie = {innerHTML: mapNetName(poolState, runs[1])};")
        self.assertEqual(els["names"]["innerHTML"], ["", "<b>Home</b>"])
        first, second = els["tags"]["innerHTML"]
        self.assertIn('title="Rename this network">Network 1</button>', first)
        self.assertIn(">&lt;b&gt;Home&lt;/b&gt;</button>", second)
        self.assertNotIn("<b>", second)
        self.assertEqual(els["tie"]["innerHTML"], "<b>Home</b>")

    def test_renaming_a_network_sends_each_of_its_pcs_and_the_name(self):
        """Its name opens a field holding the name, for every PC on that network; Enter sends the trimmed name for those
        PCs, Escape leaves and sends nothing."""
        p = chain_state(4)
        p["links"][1]["kind"] = "direct"
        p["pcs"][2]["network"] = "Home"
        ids = [pc["id"] for pc in p["pcs"]]
        els = self.map_page("""const sent = [];
            globalThis.fetch = async (url, opts) => { if (url === 'pool') return {ok: false, status: 500};
              sent.push(JSON.parse(opts.body)); return {ok: true, status: 200, json: async () => ({ok: true, message: 'done'})}; };
            const runs = mapNets(poolState.links, mapIds), field = (value) => ({closest: (s) => (s === 'input[data-rename]'
              ? {dataset: {ids: netTagHtml(runs[1], 1).match(/data-ids="([^"]+)"/)[1]}, value} : null)});
            press('button[data-rename]', {rename: '1', name: 'Home'}); els.open = {innerHTML: [mapNaming, netTagHtml(runs[1], 1)]};
            handlers.keydown({key: 'Escape', target: field('Away')}); els.left = {innerHTML: mapNaming};
            press('button[data-rename]', {rename: '1', name: 'Home'});
            handlers.keydown({key: 'Enter', target: field(" Sam's home "), preventDefault() {}}); await settle();
            els.sent = {innerHTML: sent};""", p)
        naming, field = els["open"]["innerHTML"]
        self.assertEqual(naming, {"i": 1, "value": "Home"})
        self.assertIn(f'data-ids="{",".join(ids[2:])}" maxlength="32" value="Home"', field)
        self.assertIsNone(els["left"]["innerHTML"])
        self.assertEqual(els["sent"]["innerHTML"], [{"network": ids[2:], "name": "Sam's home"}])

    def test_the_model_panel_says_how_the_pool_fits_each_other_model(self):
        """One line for each other model this PC holds: every PC can hold it, the PC that cannot, does not fit with the
        room against its layers, and a model whose experts' sizes are not known says so in place of a fit."""
        p = pool_state()
        p["other_models"] = [{"name": "Model B", "layers": 40, "bytes": 31 << 30, "rooms": {S1: 40, S2: 20, PC3: 12}},
                             {"name": "Model D", "layers": 40, "bytes": 20 << 30, "rooms": {S1: 40, S2: 10, PC3: 0}},
                             {"name": "Model C", "layers": 60, "bytes": 140 << 30, "rooms": {S1: 30, S2: 8, PC3: 3}},
                             {"name": "<i>Model E</i>", "layers": 32, "bytes": 9 << 30, "rooms": None}]
        side = " ".join(self.map_page("mapChoose('model');", p)["pool-map-side"]["innerHTML"].split())
        lines = re.findall(r"<li><b>(.*?)</b> <span class=\"muted small\">(.*?)</span><span>(.*?)</span></li>", side)
        self.assertEqual(lines, [("Model B", "31 GB, 40 layers", "Every PC can hold it"),
                                 ("Model D", "20 GB, 40 layers", "PC 3 cannot hold it"),
                                 ("Model C", "140 GB, 60 layers", "Does not fit this pool: room for 41 of its 60 layers"),
                                 ("&lt;i&gt;Model E&lt;/i&gt;", "9 GB, 32 layers", "Room not known for this model")])
        self.assertNotIn("<h3>Other models</h3>", " ".join(self.map_page("mapChoose('model');")["pool-map-side"]["innerHTML"].split()))

    def test_the_totals_with_a_limit_a_shared_card_and_a_pc_out_of_use(self):
        """PC 3 has a card that shares its memory and limits above its own card's VRAM and below its RAM: it adds its own
        card alone and its RAM up to the limit; Server 2 is out of use and adds nothing."""
        p = pool_state()
        p["pcs"][1]["off"] = True
        p["pcs"][2]["gpus"].append({"name": "Shared chip", "vram_mib": 7217, "shared": True})
        p["pcs"][2]["limit"] = {"vram_mib": 20480, "ram_mib": 8192}
        vram = sum(g["vram_mib"] for g in p["pcs"][0]["gpus"]) + 16384
        ram = p["pcs"][0]["ram_mib"] + 8192
        self.assertIn(f'data-pcs="2" data-vram="{vram}" data-ram="{ram}"', self.map(p)["totals"])

    def test_the_map_counts_the_pool_and_breaks_a_link_to_a_silent_pc(self):
        """The totals add up the approved PCs' VRAM, RAM and room, a card that shares its PC's memory only in the RAM;
        a PC that stops answering is not counted and its link reads Broken, and the delay line says so instead of a
        sum."""
        p = pool_state()
        p["pcs"][0]["room"], p["pcs"][1]["room"] = 48, 13
        p["pcs"][2]["gpus"].append({"name": "Shared chip", "vram_mib": 7217, "shared": True})
        m = self.map(p)
        vram = sum(g["vram_mib"] for pc in p["pcs"] for g in pc["gpus"] if not g.get("shared"))
        ram = sum(pc["ram_mib"] for pc in p["pcs"])
        self.assertIn(f'data-pcs="3" data-vram="{vram}" data-ram="{ram}" data-room="61"', m["totals"])
        self.assertIn(">3 PCs · 46 GB VRAM · 126 GB RAM · 172 GB in all · space for 61 layers · the model has 48<", m["totals"])
        self.assertIn("1 to 2: <b>0.2 ms</b> · there and back <b>0.4 ms</b>", m["delay"])
        self.assertEqual(re.findall(r'data-n="(\d+)"', m["strip"]), ["30", "18"])
        self.assertIn("30 of 48", m["chain"])
        self.assertIn("over by 5", m["chain"])
        p["pcs"][1]["online"] = False
        m = self.map(p)
        self.assertIn('title="Server 2 not answering, not counted">2 PCs', m["totals"])
        self.assertIn(">Broken<", m["chain"])
        self.assertIn("1 to 2: a link is broken", m["delay"])

    def test_a_limited_pc_and_one_out_of_use(self):
        """A limit shows where the memory does and the totals count what is lent; Save sends the limits in MiB (an empty
        field as none); a PC out of use says so on the shelf and its panel, is not counted, and stops a draft."""
        p = members_state(waiting=[])
        p["pcs"][1].update(room=13, limit={"vram_mib": 8192, "ram_mib": 16384}, cap={"vram_mib": 8192, "ram_mib": None})
        p["pcs"][2].update(online=True, room=0, off=True)
        els = self.map_page(f"""const sent = [];
            globalThis.fetch = async (url, opts) => {{ if (url === 'pool') return {{ok: false, status: 500}};
              sent.push(JSON.parse(opts.body)); return {{ok: true, status: 200, json: async () => ({{ok: true, message: 'saved'}})}}; }};
            mapChoose('pc:{S2}'); els.side = {{innerHTML: $('pool-map-side').innerHTML}};
            mapChoose('pc:{PC3}'); els.out = {{innerHTML: $('pool-map-side').innerHTML}};
            els.shelf = {{innerHTML: $('pool-shelf-groups').innerHTML}}; els.totals = {{innerHTML: $('pool-map-totals').innerHTML}};
            const fields = {{'[data-limit="vram"]': {{value: '6'}}, '[data-limit="ram"]': {{value: ''}}, '[data-limit="on"]': {{checked: false}}}};
            const box = {{dataset: {{id: '{S2}'}}, querySelector: (q) => fields[q]}};
            mapClick({{target: {{closest: (s) => (s === '[data-limits]' ? {{}} : s === '.limit' ? box : null)}}}}); await settle();
            els.sent = {{innerHTML: sent}}; mapEdit([['{S1}', 24], ['{PC3}', 24]]); els.block = {{innerHTML: mapBlock(poolState)}};""", p)
        side, out = (" ".join(els[k]["innerHTML"].split()) for k in ("side", "out"))
        for text in ("<dt>Card</dt><dd>RTX 5070 8 of 12 GB</dd>", "<dt>RAM</dt><dd>16 of 32 GB</dd>",
                     "<dd>13 layers, set by its limit</dd>", 'data-limit="vram" value="8"', 'data-limit="ram" value=""',
                     'data-limit="on" checked> In use'):
            self.assertIn(text, side)
        self.assertIn('st-badge">Out of use<', out)
        self.assertNotIn("<dt>Room</dt>", out)
        self.assertIn('data-limit="on"> In use', out)
        self.assertIn('<span class="chip__why">Out of use</span>', els["shelf"]["innerHTML"])
        self.assertIn(">2 PCs · 26 GB VRAM · 78 GB RAM · 104 GB in all", els["totals"]["innerHTML"])
        self.assertEqual(els["sent"]["innerHTML"], [{"limit": S2, "vram_mib": 6144, "ram_mib": None, "off": True}])
        self.assertEqual(els["block"]["innerHTML"], "PC 3 is out of use.")

    def test_the_drive_switch_sits_in_the_main_pcs_panel(self):
        """The main PC's panel has the switch and sends it; a member's says it cannot read from its drive yet."""
        p = members_state(waiting=[])
        p["pcs"][0]["drive_read"] = True
        els = self.map_page(f"""const sent = [];
            globalThis.fetch = async (url, opts) => {{ if (url === 'pool') return {{ok: false, status: 500}};
              sent.push(JSON.parse(opts.body)); return {{ok: true, status: 200, json: async () => ({{ok: true, message: 'off'}})}}; }};
            mapChoose('pc:{S1}'); els.main = {{innerHTML: $('pool-map-side').innerHTML}};
            mapChoose('pc:{S2}'); els.member = {{innerHTML: $('pool-map-side').innerHTML}};
            mapClick({{target: {{closest: (s) => (s === '[data-drive]' ? {{checked: false}} : null)}}}}); await settle();
            els.sent = {{innerHTML: sent}};""", p)
        self.assertIn("data-drive checked", els["main"]["innerHTML"])
        self.assertIn("Read from the drive when memory is short</label>", els["main"]["innerHTML"])
        self.assertNotIn("data-drive", els["member"]["innerHTML"])
        self.assertIn("Only the main PC reads from its drive, and only when it serves alone.",
                      els["member"]["innerHTML"])
        self.assertEqual(els["sent"]["innerHTML"], [{"drive": False}])

    def map_page(self, after: str, p: dict | None = None) -> dict:
        """The Map drawn from `p` (members_state() by default), then `after`, which can press(selector, dataset) one of
        its buttons and settle() until what that sent is answered."""
        return self.render_state(p or members_state(), "const press = (sel, dataset) => mapClick({target: {closest: (s) => (s === sel ? "
                                 "{dataset, isConnected: true, focus() {}, nextElementSibling: {}} : null)}});\n"
                                 "const settle = (ms = 5) => new Promise((r) => setTimeout(r, ms));\n"
                                 "showPoolPage('map');\n" + after)

    def test_the_shelf_groups_the_pcs_not_in_the_chain(self):
        """The waiting PC shows its id with Approve and Refuse, a silent PC Try again, a PC with no room one line; an
        empty group is not drawn, and the search field shows from eight PCs on, with the groups folded."""
        shelf = self.map_page("")["pool-shelf-groups"]["innerHTML"]
        self.assertEqual(re.findall(r'data-group="(\w+)" open', shelf), ["wait", "down"])
        self.assertIn(f'<code class="code">{W4}</code>', shelf)
        self.assertEqual(re.findall(r'data-act="(\w+)" data-id="(\w+)"', shelf), [("approve", W4), ("refuse", W4)])
        self.assertIn(f'data-check="{esc(json.dumps({"pcs": [PC3]}, separators=(",", ":")))}"', shelf)
        p = members_state(waiting=[])
        p["pcs"][2].update(online=True, room=0)
        els = self.map_page("", p)
        self.assertEqual(re.findall(r'data-group="(\w+)"', els["pool-shelf-groups"]["innerHTML"]), ["ready"])
        self.assertIn("No room for a layer", els["pool-shelf-groups"]["innerHTML"])
        self.assertTrue(els["pool-shelf-find"]["hidden"])
        p = chain_state(8)
        p["pools"][0]["pcs"], p["waiting"] = p["pools"][0]["pcs"][:6], [{"id": W4, "name": "PC 9", "at": UNTIL}]
        els = self.map_page("", p)
        self.assertFalse(els["pool-shelf-find"]["hidden"])
        self.assertEqual(re.findall(r'data-group="(\w+)"( open)?', els["pool-shelf-groups"]["innerHTML"]), [("wait", ""), ("ready", "")])
        self.assertTrue(self.map_page("", chain_state(3))["pool-shelf"]["hidden"])

    def test_the_map_panel_follows_the_choice(self):
        """Nothing chosen shows the pool; a PC its state, room and link from the PC before it; a link its result and Test
        again; the model its size and room; choosing again or Escape lets go, and a PC with no room says so."""
        p = members_state()
        p["pcs"][1]["room"], p["pcs"][2]["room"] = 13, 0
        els = self.map_page(f"""const seen = [], side = () => seen.push($('pool-map-side').innerHTML);
            side(); mapChoose('pc:{S2}'); side(); mapChoose('pc:{S2}'); side(); mapChoose('link:{S2}'); side(); mapChoose('model'); side();
            handlers.keydown({{key: 'Escape', target: {{}}}}); side(); mapChoose('pc:{PC3}'); side(); mapChoose('pc:{W4}'); side();
            els.seen = {{innerHTML: seen}};""", p)
        pool, pc, again, link, model, esc_, silent, waiting = [" ".join(x.split()) for x in els["seen"]["innerHTML"]]
        self.assertIn("<summary>All figures</summary>", pool)
        for text in ('st-badge--generating">Serving<', "<dt>Room</dt><dd>13 layers, set by its RAM</dd>",
                     "<dt>Layers</dt><dd>30 to 47</dd>", "<dt>Link from Server 1</dt><dd>LAN, 0.4 ms</dd>", 'data-act="remove"'):
            self.assertIn(text, pc)
        self.assertEqual((again, esc_), (pool, pool))
        self.assertIn("<h2>Server 1 and Server 2</h2>", link)
        self.assertIn("<dd>0.4 ms there and back</dd>", link)
        self.assertIn(f'data-check="{esc(json.dumps({"pair": [S1, S2]}, separators=(",", ":")))}"', link)
        self.assertIn("<dt>Size</dt><dd>88 GB</dd>", model)
        self.assertIn("Its RAM holds no layer of Model A.", silent)
        self.assertIn(">Not answering<", silent)
        self.assertIn(f'Approve if its screen shows<code class="code">{W4}</code>', waiting)

    def test_a_pcs_panel_shows_what_is_free_now(self):
        """The agent's reading as a Free now row, with its time while a worker runs there, free RAM in the Room row
        and in the line of a PC with no room; a PC without a reading has no such row."""
        p = members_state()
        p["pcs"][1].update(room=11, free={"vram_mib": 4915, "ram_mib": 19456, "at": 1764201600, "sets_room": True})
        p["pcs"][2].update(online=True, room=0,
                           free={"vram_mib": 16000, "ram_mib": 4000, "at": 1764201600, "sets_room": True})
        els = self.map_page(f"""const seen = [], side = () => seen.push($('pool-map-side').innerHTML);
            mapChoose('pc:{S2}'); side(); mapChoose('pc:{PC3}'); side(); mapChoose('pc:{S1}'); side();
            els.seen = {{innerHTML: seen, when: clock(1764201600)}};""", p)
        s2, pc3, s1 = [" ".join(x.split()) for x in els["seen"]["innerHTML"]]
        self.assertIn(f"<dt>Free now</dt><dd>4.8 of 12 GB VRAM, 19 of 32 GB RAM, read at {els['seen']['when']}</dd>", s2)
        self.assertIn("<dt>Room</dt><dd>11 layers, set by its free RAM</dd>", s2)
        self.assertIn("<dt>Free now</dt><dd>15.6 of 16 GB VRAM, 4 of 32 GB RAM</dd>", pc3)
        self.assertIn("Its free RAM holds no layer of Model A.", pc3)
        self.assertNotIn("Free now", s1)

    def test_the_map_buttons_send_what_the_older_pages_send(self):
        """Approve at once, Remove through the Members dialog, Refuse, Close, Test again, Try again and Benchmark send
        the bodies the Members, PCs and Overview pages send, Add PCs opens an invite for 30 minutes; the invite's line
        shows as text with Copy, and an approve's line has no download command, since the server starts it."""
        p = members_state(invite=None)
        els = self.map_page(f"""const sent = []; $('pool-map-copy').focus = () => {{}};
            globalThis.fetch = async (url, opts) => {{ if (url === 'pool') return {{ok: false, status: 500}};
              sent.push([url, JSON.parse(opts.body)]); const answer = url === 'pool/check' ? {{ok: true, pairs: 1}}
                : JSON.parse(opts.body).invite ? {{ok: true, invite: {json.dumps(INVITE)}, until: {UNTIL}}}
                : {{ok: true, message: 'done', fetch: 'python tools/stage_fetch.py start'}};
              return {{ok: true, status: url === 'pool/bench' ? 202 : 200, json: async () => answer}}; }};
            press('[data-act]', {{act: 'approve', id: '{W4}'}}); await settle(); els.approved = {{innerHTML: $('pool-map-note').innerHTML}};
            press('[data-act]', {{act: 'refuse', id: '{W4}'}}); await settle();
            press('[data-act]', {{act: 'remove', id: '{PC3}'}}); await $('pool-mem-go').onclick();
            press('[data-act]', {{act: 'invite'}}); await settle(); els.line = {{innerHTML: $('pool-map-line').textContent}};
            press('[data-act]', {{act: 'cancel'}}); await settle();
            press('[data-check]', {{check: '{{"pair":["{S1}","{S2}"]}}'}}); await settle(); poolRunning = false;
            press('[data-check]', {{check: '{{"pcs":["{PC3}"]}}'}}); await settle();
            press('[data-bench]', {{bench: ''}}); await $('pool-bench-go').onclick();
            els.sent = {{innerHTML: sent}};""", p)
        self.assertEqual(els["sent"]["innerHTML"], [
            ["pool/members", {"approve": W4, "code": None}], ["pool/members", {"refuse": W4}], ["pool/members", {"remove": PC3}],
            ["pool/members", {"invite": {"minutes": 30}}], ["pool/members", {"cancel": True}], ["pool/check", {"pair": [S1, S2]}],
            ["pool/check", {"pcs": [PC3]}], ["pool/bench", {}]])
        self.assertEqual(els["line"]["innerHTML"], f"strata-net-join {INVITE}")
        self.assertNotIn(INVITE, els["pool-map-invite"]["innerHTML"])
        self.assertEqual(els["approved"]["innerHTML"], "done")

    def test_a_pcs_panel_renames_a_member_or_a_waiting_pc(self):
        """Rename shows for a member and a waiting PC, never for this PC, and sends the typed name from the Members dialog."""
        els = self.map_page(f"""const sent = [], side = (id) => {{ mapChoose('pc:' + id); return $('pool-map-side').innerHTML; }};
            globalThis.fetch = async (url, opts) => {{ if (url === 'pool') return {{ok: false, status: 500}};
              sent.push(JSON.parse(opts.body)); return {{ok: true, status: 200, json: async () => ({{ok: true, message: 'ok'}})}}; }};
            els.sides = {{innerHTML: [side('{S1}'), side('{S2}'), side('{W4}')]}};
            press('[data-act]', {{act: 'rename', id: '{W4}'}}); $('pool-mem-name').value = ' Server 4 '; await $('pool-mem-go').onclick();
            els.sent = {{innerHTML: sent}};""")
        here, member, waiting = els["sides"]["innerHTML"]
        self.assertNotIn('data-act="rename"', here)
        self.assertIn(f'data-act="rename" data-id="{S2}"', member)
        self.assertIn(f'data-act="rename" data-id="{W4}"', waiting)
        self.assertEqual(els["sent"]["innerHTML"], [{"rename": W4, "name": "Server 4"}])

    def test_a_pcs_panel_tests_an_answering_pc(self):
        """An approved PC that answers has Test, which sends the test of it and its links; a waiting PC has none."""
        els = self.map_page(f"""const sent = [];
            globalThis.fetch = async (url, opts) => {{ if (url === 'pool') return {{ok: false, status: 500}};
              sent.push([url, JSON.parse(opts.body)]); return {{ok: true, status: 200, json: async () => ({{ok: true, pairs: 2}})}}; }};
            mapChoose('pc:{S2}'); els.side = {{innerHTML: $('pool-map-side').innerHTML}};
            mapChoose('pc:{W4}'); els.wait = {{innerHTML: $('pool-map-side').innerHTML}};
            press('[data-check]', {{check: '{{"pcs":["{S2}"]}}'}}); await settle();
            els.sent = {{innerHTML: sent}};""")
        test = esc(json.dumps({"pcs": [S2]}, separators=(",", ":")))
        self.assertIn(f'data-check="{test}" aria-label="Test Server 2 and its links">Test</button>', els["side"]["innerHTML"])
        self.assertNotIn("data-check", els["wait"]["innerHTML"])
        self.assertEqual(els["sent"]["innerHTML"], [["pool/check", {"pcs": [S2]}]])

    def test_the_pools_panel_tests_every_link_that_needs_it(self):
        """Test links sends the test of everything that needs one; with nothing to test the line beside it says so, and
        a test that starts shows its progress under the panel."""
        els = self.map_page("""const sent = [], note = {}; let pairs = 0;
            globalThis.fetch = async (url, opts) => { if (url === 'pool') return {ok: false, status: 500};
              sent.push([url, JSON.parse(opts.body)]); return {ok: true, status: 200, json: async () => ({ok: true, pairs})}; };
            const testLinks = () => mapClick({target: {closest: (s) => (s === '[data-check]' ? {dataset: {check: '{}'}, nextElementSibling: note} : null)}});
            els.side = {innerHTML: $('pool-map-side').innerHTML};
            testLinks(); await settle(); els.none = {textContent: note.textContent};
            pairs = 3; testLinks(); await settle(); els.sent = {innerHTML: sent};""")
        self.assertIn('data-check="{}" aria-label="Test every link that needs a test">Test links</button>', els["side"]["innerHTML"])
        self.assertEqual(els["none"]["textContent"], "Nothing to test.")
        self.assertEqual(els["sent"]["innerHTML"], [["pool/check", {}], ["pool/check", {}]])
        self.assertEqual(els["pool-map-check"]["textContent"], "Testing links: reading the PCs")

    def test_the_add_pcs_box_keeps_one_line_open_for_many_pcs(self):
        """The box of an invite for many PCs says until when and how many joined (the count alone changes nothing
        else), with +30 min, Close, the line, Copy, the join files and the line on sending it privately; +30 min moves
        the end and keeps the line, Close empties the box.  Other address, hidden while it is open, goes in the next
        invite."""
        later = UNTIL + 1800
        els = self.map_page(f"""const sent = [], seen = (k) => els[k] = {{innerHTML: $('pool-map-invite').innerHTML,
              line: $('pool-map-line').textContent, joined: $('pool-map-joined').textContent, addr: $('pool-map-addr').hidden}};
            $('pool-map-copy').focus = () => {{}}; els.when = {{innerHTML: [clock({UNTIL}), clock({later})]}};
            globalThis.fetch = async (url, opts) => {{ if (url === 'pool') return {{ok: false, status: 500}};
              const body = JSON.parse(opts.body); sent.push(body);
              const answer = body.invite ? {{ok: true, invite: {json.dumps(INVITE)}, until: {UNTIL}}} : body.more ? {{ok: true, until: {later}}} : {{ok: true, message: 'closed'}};
              return {{ok: true, status: 200, json: async () => answer}}; }};
            press('[data-act]', {{act: 'invite'}}); await settle(); seen('open');
            poolState.invite.joined = 2; drawMap(poolState); seen('two');
            press('[data-act]', {{act: 'more'}}); await settle(); seen('more');
            press('[data-act]', {{act: 'cancel'}}); await settle(); seen('closed');
            $('pool-map-addr-in').value = ' 192.0.2.30:17839 '; press('[data-act]', {{act: 'invite'}}); await settle();
            els.sent = {{innerHTML: sent}};""", members_state(invite=None))
        now, later_text = els["when"]["innerHTML"]
        self.assertEqual(els["sent"]["innerHTML"], [{"invite": {"minutes": 30}}, {"more": 30}, {"cancel": True},
                                                    {"invite": {"minutes": 30, "address": "192.0.2.30:17839"}}])
        self.assertEqual((els["open"]["addr"], els["closed"]["addr"]), (True, False))
        box = " ".join(els["open"]["innerHTML"].split())
        for text in (">Add PCs</h3>", f"Open until {now}<", ">+30 min</button>", 'data-act="cancel"', ">Copy</button>",
                     "Send privately: it lets PCs ask to join.",'data-save="cmd"', 'data-save="sh"'):
            self.assertIn(text, box)
        self.assertIn("<summary>This PC must accept TCP 7839 while the invite is open.</summary>", box)
        self.assertEqual(els["open"]["line"], f"strata-net-join {INVITE}")
        self.assertEqual((els["open"]["joined"], els["two"]["joined"]), ("0 joined", "2 joined"))
        self.assertEqual(els["two"]["innerHTML"], els["open"]["innerHTML"])
        self.assertIn(f"Open until {later_text}<", els["more"]["innerHTML"])
        self.assertEqual(els["more"]["line"], els["open"]["line"])
        self.assertEqual(els["closed"]["innerHTML"], "")

    def test_the_add_pcs_box_names_the_invites_port(self):
        """The port is read from the invite's own address, 7839 when the text is not one, and the firewall rules use it."""
        import stage_join
        real = stage_join.make_invite("192.0.2.30:17839", "a" * 64, "t" * 30)
        els = self.map_page(f"els.fw = {{innerHTML: [invitePort('{real}'), invitePort('{INVITE}'), firewallHtml('17839')]}};")
        port, fallback, fw = els["fw"]["innerHTML"]
        self.assertEqual((port, fallback), ("17839", "7839"))
        self.assertIn("This PC must accept TCP 17839 while the invite is open.", fw)
        self.assertIn("sudo ufw allow proto tcp to any port 17839<", fw)
        self.assertIn("-Protocol TCP -LocalPort 17839 -Action Allow<", fw)

    def test_after_a_reload_the_map_asks_for_the_line_again(self):
        """An invite for many PCs the Map does not hold is asked for once with show and then drawn; one that cannot be
        shown is not asked for again; a one-PC invite is never asked for; a line of another shape gets no join file."""
        many = {"until": UNTIL, "many": True, "joined": 1}
        for name, answer, invite in (("shown", f"{{ok: true, invite: {json.dumps(INVITE)}, until: {UNTIL}}}", many),
                                     ("refused", "{ok: false, error: {message: 'closed'}}", many),
                                     ("odd", f"{{ok: true, invite: 'strata-net:a b', until: {UNTIL}}}", many),
                                     ("one", "{}", {"until": UNTIL})):
            with self.subTest(name=name):
                els = self.map_page(f"""const sent = [];
                    globalThis.fetch = async (url, opts) => {{ sent.push(JSON.parse(opts.body)); const answer = {answer};
                      return {{ok: answer.ok, status: answer.ok ? 200 : 409, json: async () => answer}}; }};
                    mapShowing = false; drawMap(poolState); await settle(); drawMap(poolState); await settle();
                    els.sent = {{innerHTML: sent}}; els.line = {{innerHTML: $('pool-map-line').textContent}};""",
                                    members_state(invite=invite))
                self.assertEqual(els["sent"]["innerHTML"], [] if name == "one" else [{"show": True}])
                box = els["pool-map-invite"]["innerHTML"]
                self.assertEqual(els["line"]["innerHTML"], {"shown": f"strata-net-join {INVITE}",
                                                            "odd": "strata-net-join strata-net:a b"}.get(name, ""))
                self.assertEqual("data-save" in box, name == "shown")
                self.assertEqual("Shown once" in box, name == "one")

    def test_leaving_the_page_forgets_the_line_without_asking_again(self):
        """pagehide forgets the line and takes it off the Map with no show (a reload asks once, from the new page);
        the Members page says the Map shows the line of an invite for many PCs again."""
        many = {"until": UNTIL, "many": True, "joined": 1}
        els = self.map_page(f"""const sent = [];
            globalThis.fetch = async (url, opts) => {{ sent.push(JSON.parse(opts.body)); return {{ok: true, status: 200,
              json: async () => ({{ok: true, invite: {json.dumps(INVITE)}, until: {UNTIL}}})}}; }};
            mapShowing = false; poolInvite = {{text: {json.dumps(INVITE)}, until: {UNTIL}}}; drawMap(poolState);
            handlers.pagehide(); await settle(); els.sent = {{innerHTML: sent}};""", members_state(invite=many))
        self.assertEqual(els["sent"]["innerHTML"], [])
        self.assertNotIn("data-save", els["pool-map-invite"]["innerHTML"])
        self.assertEqual(els["pool-inv-until"]["textContent"],
                         f"An invite for many PCs is open until {self.run_page(f'els.c = {{innerHTML: clock({UNTIL})}};')['c']['innerHTML']}. "
                         "The Map shows its line again.")

    def test_the_join_files_run_the_join_with_the_invite_inside(self):
        """The Windows file goes to its own folder, runs the join tool with the invite and waits so the code stays on
        screen; the Linux file does the same through sh."""
        els = self.run_page(f"els.f = {{innerHTML: [joinFile('cmd', {json.dumps(INVITE)}), joinFile('sh', {json.dumps(INVITE)})]}};")
        say = ("Joins this PC to the pool. Put it in the Strata-Net folder and run it. Keep it private: whoever has "
               "it can ask to join.")
        self.assertEqual(els["f"]["innerHTML"], [
            {"name": "strata-join.cmd", "body": f'@echo off\r\nrem {say}\r\ncd /d "%~dp0"\r\ncall strata-net-join.cmd {INVITE}\r\npause\r\n'},
            {"name": "strata-join.sh", "body": f"#!/bin/sh\n# {say}\ncd \"$(dirname \"$0\")\" || exit 1\nexec sh ./strata-net-join.sh '{INVITE}'\n"}])

    def test_a_waiting_pc_shows_its_code_and_approve_ticked_sends_each(self):
        """A waiting PC with a code shows it large with its long id behind "Show the long id", one without its long id;
        one line above the group says what to compare. Approve ticked sends nothing with none ticked, then one approve
        per ticked PC and no other; Approve and Refuse send at once."""
        w5, w6 = "6a7b8c9d0e1f2a3b", "7b8c9d0e1f2a3b4c"
        p = members_state(waiting=[{"id": W4, "name": "PC 4", "at": UNTIL, "code": "amber-kite-42"},
                                   {"id": w5, "name": "PC 5", "at": UNTIL, "code": None},
                                   {"id": w6, "name": "PC 6", "at": UNTIL, "code": "cedar-moon-17"}])
        els = self.map_page(f"""const sent = [];
            globalThis.fetch = async (url, opts) => {{ if (url === 'pool') return {{ok: false, status: 500}};
              sent.push(JSON.parse(opts.body)); return {{ok: true, status: 200, json: async () => ({{ok: true, message: 'done'}})}}; }};
            els.shelf = {{innerHTML: $('pool-shelf-groups').innerHTML}};
            press('[data-ticked]', {{}}); await settle();
            const tick = (id, checked) => mapClick({{target: {{closest: (s) => (s === '[data-tick]' ? {{dataset: {{tick: id}}, checked}} : null)}}}});
            tick('{W4}', true); tick('{w5}', true); tick('{w6}', true); tick('{w5}', false); els.count = {{innerHTML: $('pool-map-ticked').textContent}};
            press('[data-ticked]', {{}}); await settle(50);
            press('[data-act]', {{act: 'approve', id: '{w5}'}}); await settle();
            press('[data-act]', {{act: 'refuse', id: '{w5}'}}); await settle();
            els.sent = {{innerHTML: sent}};""", p)
        shelf = " ".join(els["shelf"]["innerHTML"].split())
        self.assertIn('<span class="big-code">amber-kite-42</span>', shelf)
        self.assertIn(f'<summary>Show the long id</summary><code class="code">{W4}</code>', shelf)
        self.assertIn(f'<code class="code">{w5}</code>', shelf)
        self.assertEqual(shelf.count("Show the long id"), 2)
        self.assertEqual(shelf.count("Approve when codes match."), 1)
        self.assertEqual(re.findall(r'data-tick="(\w+)"', shelf), [W4, w5, w6])
        self.assertIn('aria-disabled="true">Approve ticked (0)</button>', shelf)
        self.assertEqual(els["count"]["innerHTML"], "Approve ticked (2)")
        self.assertEqual(els["sent"]["innerHTML"], [{"approve": W4, "code": "amber-kite-42"}, {"approve": w6, "code": "cedar-moon-17"},
                                                       {"approve": w5, "code": None}, {"refuse": w5}])
        one = self.map_page("", members_state(waiting=[{"id": W4, "name": "PC 4", "at": UNTIL, "code": "amber-kite-42"}]))
        self.assertNotIn("data-tick", one["pool-shelf-groups"]["innerHTML"])
        self.assertNotIn("Approve ticked", one["pool-shelf-groups"]["innerHTML"])

    def test_an_approve_names_the_code_that_was_shown(self):
        """Approve sends the code shown when it was pressed; Approve ticked the code shown when the PC was ticked, also
        when a later look shows another (the server then refuses it)."""
        p = members_state(waiting=[{"id": W4, "name": "PC 4", "at": UNTIL, "code": "amber-kite-42"},
                                   {"id": "6a7b8c9d0e1f2a3b", "name": "PC 5", "at": UNTIL, "code": None}])
        els = self.map_page(f"""const sent = [];
            globalThis.fetch = async (url, opts) => {{ if (url === 'pool') return {{ok: false, status: 500}};
              sent.push(JSON.parse(opts.body)); return {{ok: true, status: 200, json: async () => ({{ok: true, message: 'done'}})}}; }};
            mapClick({{target: {{closest: (s) => (s === '[data-tick]' ? {{dataset: {{tick: '{W4}'}}, checked: true}} : null)}}}});
            poolState.waiting[0].code = 'cedar-moon-17'; drawMap(poolState);
            press('[data-act]', {{act: 'approve', id: '{W4}'}}); await settle();
            press('[data-ticked]', {{}}); await settle(50); els.sent = {{innerHTML: sent}};""", p)
        self.assertEqual(els["sent"]["innerHTML"], [{"approve": W4, "code": "cedar-moon-17"},
                                                    {"approve": W4, "code": "amber-kite-42"}])

    def test_refuse_all_sends_once_from_two_waiting_pcs_on(self):
        """Beside Approve ticked from two waiting PCs on, disabled while the pool is busy; it sends one refuse_all."""
        two = [{"id": W4, "name": "PC 4", "at": UNTIL, "code": None}, {"id": "6a7b8c9d0e1f2a3b", "name": "PC 5", "at": UNTIL,
                                                                        "code": None}]
        els = self.map_page("""const sent = [];
            globalThis.fetch = async (url, opts) => { if (url === 'pool') return {ok: false, status: 500};
              sent.push(JSON.parse(opts.body)); return {ok: true, status: 200, json: async () => ({ok: true, message: 'done'})}; };
            els.shelf = {innerHTML: $('pool-shelf-groups').innerHTML};
            poolRunning = true; press('[data-act]', {act: 'refuse_all'}); await settle(); poolRunning = false;
            press('[data-act]', {act: 'refuse_all'}); await settle(); els.sent = {innerHTML: sent};""", members_state(waiting=two))
        self.assertIn('data-act="refuse_all" aria-disabled="false">Refuse all</button>', els["shelf"]["innerHTML"])
        self.assertEqual(els["sent"]["innerHTML"], [{"refuse_all": True}])
        self.assertNotIn("Refuse all", self.map_page("", members_state(waiting=two[:1]))["pool-shelf-groups"]["innerHTML"])

    def test_an_approved_pc_gets_ready_one_state_at_a_time(self):
        """After approval a PC is under Getting ready: the model as a bar and "18 of 29 GB", only the bytes so far while
        the total is not known, a failed download's line (it stays there), or testing its link while a test runs and it
        has no tested link; then it is on standby. Its panel says the same state."""
        p = members_state(waiting=[])
        p["pcs"][2]["online"] = True
        fetches = [{"state": "getting", "done_bytes": 18 * 2**30 + 5, "total_bytes": 29 * 2**30},
                   {"state": "getting", "done_bytes": 18 * 2**30, "total_bytes": None},
                   {"state": "failed", "line": "Free some disk space on PC 7, then try again."}, {"state": "done"}]
        ids = [f"{k:016x}" for k in range(5, 9)]
        p["pcs"] += [dict(p["pcs"][2], id=i, name=f"PC {k + 5}", fetch=f) for k, (i, f) in enumerate(zip(ids, fetches))]
        els = self.map_page(f"""const shelf = () => $('pool-shelf-groups').innerHTML;
            poolRunning = true; drawMap(poolState); els.testing = {{innerHTML: shelf()}};
            mapChoose('pc:{ids[0]}'); els.getting = {{innerHTML: $('pool-map-side').innerHTML}};
            mapChoose('pc:{ids[2]}'); els.failed = {{innerHTML: $('pool-map-side').innerHTML}};
            poolRunning = false; mapChoose(null); els.after = {{innerHTML: shelf()}};""", p)
        groups = lambda html: {g.split('"')[0]: re.findall(r'data-choose="pc:(\w+)"', g) for g in html.split('data-group="')[1:]}
        self.assertEqual(groups(els["testing"]["innerHTML"]), {"prep": ids, "ready": [PC3]})
        self.assertEqual(groups(els["after"]["innerHTML"]), {"prep": ids[:3], "ready": [PC3, ids[3]]})
        shelf = " ".join(els["testing"]["innerHTML"].split())
        for text in ('Model 18 of 29 GB</span> <span class="st-progress" data-tone="info" aria-hidden="true"><span class="st-progress__bar" style="width:62%">',
                     'Model, 18 GB so far</span> <span class="st-progress busy"', '<span class="chip__why bad">Free some disk space on PC 7, then try again.</span>',
                     '<span class="chip__why">Testing link</span><span class="st-progress busy"'):
            self.assertIn(text, shelf)
        self.assertIn('st-badge--reading">Getting the model<', els["getting"]["innerHTML"])
        self.assertIn('st-badge--error">Model not downloaded<', els["failed"]["innerHTML"])
        self.assertNotIn("Use this PC", els["getting"]["innerHTML"])

    def test_a_pc_just_approved_with_nothing_fetched_holds_no_model(self):
        """Right after Approve the server gives a download with no byte and no total while it looks whether one can
        start: the PC is on standby with "No model here", and its panel says its layers come when it is used."""
        p = members_state(waiting=[])
        p["pcs"][2].update(online=True, has_model=False, fetch={"state": "getting", "done_bytes": 0, "total_bytes": None})
        els = self.map_page(f"mapChoose('pc:{PC3}');", p)
        shelf = els["pool-shelf-groups"]["innerHTML"]
        self.assertNotIn("so far", shelf)
        self.assertNotIn('data-group="prep"', shelf)
        self.assertIn('<span class="chip__why">No model here</span>', shelf)
        self.assertIn("No model here: its layers are copied to it when it is used.", els["pool-map-side"]["innerHTML"])

    def test_the_first_steps_show_until_the_pool_serves_on_two_pcs(self):
        """Three marks while the main PC serves alone: Add PCs done once another PC joined, Approve them once none
        waits; none once two PCs serve or a test kept its fastest setup."""
        alone, waiting, approved = chain_state(1), chain_state(1), chain_state(1)
        waiting["waiting"] = [{"id": W4, "name": "PC 4", "at": UNTIL, "code": None}]
        approved["pcs"].append(dict(approved["pcs"][0], id=PC3, name="PC 3"))
        for p, done in ((alone, ["false"] * 3), (waiting, ["true", "false", "false"]), (approved, ["true", "true", "false"])):
            firsts = self.map_page("", p)["pool-map-firsts"]["innerHTML"]
            self.assertEqual(re.findall(r'data-done="(\w+)"', firsts), done)
            self.assertEqual(re.findall(r"</span>([\w ]+)", firsts), ["Add PCs", "Approve them", "Find fastest"])
        self.assertEqual(self.map_page("", chain_state(2))["pool-map-firsts"]["innerHTML"], "")
        approved["fastest"] = fastest_state()["fastest"]
        self.assertEqual(self.map_page("", approved)["pool-map-firsts"]["innerHTML"], "")

    def test_the_sheet_head_has_find_fastest_while_the_first_steps_show(self):
        """On a phone the closed sheet's head holds Find fastest while the first steps show; pressing it opens the sheet
        on the pool's panel, also while the button is off, so its reason shows. Gone once the pool serves on two PCs."""
        alone = chain_state(1)
        els = self.map_page(f"mapChoose('pc:{S1}'); openSheet(false); press('[data-fast]', {{fast: 'ask'}});", alone)
        self.assertFalse(els["pool-sheet-fast"]["hidden"])
        self.assertIn("pool-sheet-fast", (WEB / "index.html").read_text(encoding="utf-8").split('id="pool-sheet-close"')[0])
        self.assertEqual((els["pool-sheet-toggle"]["aria-expanded"], els["pool-sheet-fast"]["aria-disabled"]), ("true", "true"))
        self.assertIn("Test and find the fastest setup", els["pool-map-side"]["innerHTML"])
        self.assertTrue(self.map_page("", chain_state(2))["pool-sheet-fast"]["hidden"])

    def test_one_pc_can_be_laid_out_by_hand_once_the_layers_are_known(self):
        """From one PC the Map offers Use this PC once GET pool counts the model's layers, and the PC goes in with
        half of them, at most its room when GET pool gives one; while it does not, the main PC's card names no layers."""
        p = chain_state(1)
        p["pcs"].append(dict(p["pcs"][0], id=PC3, name="PC 3"))
        els = self.map_page(f"""els.shelf = {{innerHTML: $('pool-shelf-groups').innerHTML}};
            press('[data-edit]', {{edit: 'use:{PC3}'}}); els.strip = {{innerHTML: $('pool-map-strip').innerHTML}};""", p)
        self.assertIn("Use this PC", els["shelf"]["innerHTML"])
        self.assertEqual(re.findall(r'data-n="(\d+)"', els["strip"]["innerHTML"]), ["24", "24"])
        p["pcs"][1]["room"] = 18
        els = self.map_page(f"press('[data-edit]', {{edit: 'use:{PC3}'}}); els.strip = {{innerHTML: $('pool-map-strip').innerHTML}};", p)
        self.assertEqual(re.findall(r'data-n="(\d+)"', els["strip"]["innerHTML"]), ["30", "18"])
        p["models"][0]["layers"] = None
        els = self.map_page("", p)
        self.assertNotIn("Layers 0 to", els["pool-map-chain"]["innerHTML"])
        self.assertNotIn("Use this PC", els["pool-shelf-groups"]["innerHTML"])

    def test_the_draft_rules(self):
        """The half rule takes from the PC placed after only, at least one and at most the new PC's room; taking out gives
        the PC before what fits; a border keeps both PCs at one layer; sharing out fills the most room left first; only
        a PC over its room is over; one layer fewer goes to the next PC, the last PC's to the one before; Undo steps
        back one change at a time."""
        els = self.run_page("""const rooms = {m: null, a: 20, b: 10, c: 0};
            els.r = {innerHTML: [draftInsert([['m', 30], ['a', 18]], 'b', undefined, rooms), draftInsert([['m', 30], ['a', 18]], 'b', 1, rooms),
              draftInsert([['m', 47], ['a', 1]], 'b', undefined, rooms), draftInsert([['m', 30], ['a', 18]], 'c', undefined, rooms),
              draftInsert([['m', 30], ['a', 3]], 'x', 0, rooms),
              draftTakeOut([['m', 20], ['a', 16], ['b', 12]], 1, {m: 24}, 48), draftTakeOut([['m', 30], ['a', 18]], 1, {m: 20}, 48),
              draftBorder([['m', 20], ['a', 16], ['b', 12]], 1, 50), draftBorder([['m', 20], ['a', 16], ['b', 12]], 0, -3),
              draftShare([['m', 24], ['a', 12]], {m: 25, a: 20}, 48), draftShare([['m', 20], ['a', 10]], {m: null, a: 20}, 48),
              draftOvers([['m', 30], ['a', 18], ['b', 0]], {m: 25, a: 20, b: null}), draftOvers([['m', 48]], {m: 10}),
              draftPlus([['m', 30], ['a', 18]], 1, 48), draftPlus([['m', 30], ['a', 17]], 1, 48), draftMinus([['m', 30], ['a', 1]], 1),
              draftMinus([['m', 30], ['a', 18]], 1), draftMinus([['m', 30], ['a', 18]], 0),
              draftMove([['m', 1], ['a', 2], ['b', 3]], 2, 1), draftCuts([['m', 20], ['a', 16], ['b', 12]])]};
            const d = draftWith(draftWith({rows: [['m', 48]], undo: []}, [['m', 30], ['a', 18]]), [['m', 29], ['a', 19]]);
            els.u = {innerHTML: [draftBack(d).rows, draftBack(draftBack(d)).rows, draftBack(draftBack(draftBack(d))).rows]};""")
        self.assertEqual(els["r"]["innerHTML"], [
            [["m", 30], ["a", 9], ["b", 9]], [["m", 20], ["b", 10], ["a", 18]], None, None, [["m", 15], ["x", 15], ["a", 3]],
            [["m", 24], ["b", 12]], [["m", 48]], [["m", 20], ["a", 27], ["b", 1]], [["m", 1], ["a", 35], ["b", 12]],
            [["m", 25], ["a", 20]], [["m", 38], ["a", 10]], [["m", 5]], [],
            [["m", 29], ["a", 19]], [["m", 30], ["a", 18]], [["m", 30], ["a", 1]], [["m", 31], ["a", 17]], [["m", 29], ["a", 19]],
            [["m", 1], ["b", 3], ["a", 2]], [20, 36]])
        self.assertEqual(els["u"]["innerHTML"], [[["m", 30], ["a", 18]], [["m", 48]], [["m", 48]]])

    def draft_page(self, after: str, apply=(202, {"ok": True}), p: dict | None = None) -> dict:
        """The Map of pool_state() with rooms 48, 18 and 16, where every POST is kept in `sent` and answered: an estimate
        with prose 49 to 51 for two PCs and 44 to 46 for three, a save with 200, an apply with `apply`."""
        if p is None:
            p = pool_state()
            for pc, room in zip(p["pcs"], (48, 18, 16)):
                pc["room"] = room
        return self.map_page(f"""const sent = [], seen = (k) => els[k] = {{innerHTML: $('pool-map-draft').innerHTML,
              say: $('pool-map-say').innerHTML, strip: $('pool-map-strip').innerHTML, shelf: $('pool-shelf-groups').innerHTML}};
            globalThis.fetch = async (url, opts) => {{ if (url === 'pool') return {{ok: false, status: 500}};
              const body = JSON.parse(opts.body); sent.push([url, body]); const status = url === 'pool/apply' ? {apply[0]} : 200;
              const answer = url === 'pool/apply' ? {json.dumps(apply[1])} : url === 'pool/estimate'
                ? {{v: 1, estimates: body.rows.map((r) => ({{ok: true, prose_tok_s: r.pcs.length > 2 ? [44, 46] : [49, 51]}}))}} : {{ok: true}};
              return {{ok: status < 300, status, json: async () => answer}}; }};
            drawMap(poolState); await settle();
            {after}
            els.sent = {{innerHTML: sent}};""", p)

    def test_the_draft_sends_what_the_layout_page_sends(self):
        """One estimate call gives the standby PC's cost; "Use this PC" adds it by the half rule; Apply's confirm step
        says what it costs, then saves the layout under the serving pool's name and applies it with the Layout page's
        bodies, and the draft is gone. A refused apply keeps the draft and shows the server's line."""
        els = self.draft_page(f"""seen('start'); press('[data-edit]', {{edit: 'use:{PC3}'}}); await settle(); seen('draft');
            press('[data-edit]', {{edit: 'apply:'}}); seen('confirm'); press('[data-edit]', {{edit: 'go:'}}); await settle(20); seen('after');""")
        three = {"pcs": [S1, S2, PC3], "cuts": [30, 39]}
        self.assertEqual(els["sent"]["innerHTML"], [
            ["pool/estimate", {"rows": [{"pcs": [S1, S2], "cuts": [30]}, three]}],
            ["pool/layout", {"v": 1, "pools": [{"name": "Pool A", "model": "Model A", **three, "path": "chain"}], "standby": []}],
            ["pool/apply", {"name": "Pool A", **three}]])
        self.assertIn('data-cost="77aa88bb99cc0011" title="Placed last with half the last PC\'s layers, prose estimate">costs 10%<', els["start"]["shelf"])
        self.assertIn("Draft <b>44.0 to 46.0</b> estimated tok/s", els["draft"]["innerHTML"])
        self.assertEqual(re.findall(r'data-n="(\d+)"', els["draft"]["strip"]), ["30", "9", "9"])
        self.assertIn('Loading takes 1 to 2 minutes. Clients get "try again" meanwhile.', els["confirm"]["innerHTML"])
        self.assertIn('data-edit="go:"', els["confirm"]["innerHTML"])
        self.assertEqual((els["after"]["innerHTML"], els["after"]["say"]), ("", ""))
        refused = {"error": {"type": "apply_refused", "message": "Server 2 <is> busy"}}
        els = self.draft_page(f"""press('[data-edit]', {{edit: 'use:{PC3}'}}); press('[data-edit]', {{edit: 'apply:'}});
            press('[data-edit]', {{edit: 'go:'}}); await settle(20); seen('after');""", (409, refused))
        self.assertEqual(els["after"]["say"], "Server 2 &lt;is&gt; busy")
        self.assertIn('data-edit="apply:"', els["after"]["innerHTML"])

    def test_a_draft_of_a_saved_pools_pcs_keeps_its_name(self):
        """The layout that serves has no saved name, and Pool B is saved with Server 1 and PC 3: a draft of those PCs
        is saved and applied as Pool B, not as a new pool."""
        p = apply_state()
        for pc, room in zip(p["pcs"], (48, 18, 16)):
            pc["room"] = room
        els = self.draft_page(f"""mapEdit([['{S1}', 32], ['{PC3}', 16]]); press('[data-edit]', {{edit: 'apply:'}});
            press('[data-edit]', {{edit: 'go:'}}); await settle(20);""", p=p)
        self.assertEqual(els["sent"]["innerHTML"][-1], ["pool/apply", {"name": "Pool B", "pcs": [S1, PC3], "cuts": [32]}])

    def test_the_draft_stops_only_a_layout_that_cannot_work(self):
        """The main PC stays first; a PC over its room says by how much and Apply is off; layers left to place offer
        Share out the rest; a draft back at the serving layout is gone. A refresh keeps the draft and says when the
        serving layout changed under it; Undo steps back; a ninth PC is refused."""
        els = self.draft_page(f"""press('[data-edit]', {{edit: 'earlier:{S2}'}}); seen('head');
            press('[data-edit]', {{edit: 'plus:{S2}'}}); seen('over'); press('[data-edit]', {{edit: 'apply:'}}); seen('refused');
            mapEdit([['{S1}', 29], ['{S2}', 18]]); seen('left'); press('[data-edit]', {{edit: 'share:'}}); seen('back');
            mapEdit([['{S1}', 29], ['{S2}', 18]]); mapEdit([['{S1}', 28], ['{S2}', 18]]);
            renderPoolState({{...poolState, check: {{running: false}}}}); seen('kept');
            press('[data-edit]', {{edit: 'undo:'}}); seen('undo'); press('[data-edit]', {{edit: 'undo:'}}); seen('start');
            press('[data-edit]', {{edit: 'minus:{S1}'}}); renderPoolState({{...poolState, pools: [{{...poolState.pools[0], cuts: [24]}}]}}); seen('moved');""")
        self.assertEqual(els["head"]["say"], "The main PC stays first: it holds the first layers.")
        self.assertIn('class="draft stop"', els["over"]["innerHTML"])
        self.assertIn(">Server 2: 1 over its room<", els["over"]["innerHTML"])
        self.assertIn('data-edit="apply:" aria-disabled="true" title="Server 2 is 1 over its room."', els["over"]["innerHTML"])
        self.assertEqual(els["refused"]["say"], "Server 2 is 1 over its room.")
        self.assertIn('data-left="1">1 layer left to place<', els["left"]["innerHTML"])
        self.assertIn('data-edit="share:"', els["left"]["innerHTML"])
        self.assertEqual(els["back"]["innerHTML"], "")
        self.assertIn(">2 left<", els["kept"]["strip"])
        self.assertIn(">1 left<", els["undo"]["strip"])
        self.assertEqual(els["start"]["innerHTML"], "")
        self.assertIn("The layout that serves changed.", els["moved"]["innerHTML"])
        p = chain_state(9)
        p["pools"][0]["pcs"], p["pools"][0]["cuts"] = p["pools"][0]["pcs"][:8], [6, 12, 18, 24, 30, 36, 42]
        els = self.draft_page(f"press('[data-edit]', {{edit: 'use:{p['pcs'][8]['id']}'}}); seen('full');", p=p)
        self.assertEqual(els["full"]["say"], "A pool holds at most 8 PCs.")

    def fast_page(self, after: str, p: dict | None = None, start=(202, {"ok": True}), kept: dict | None = None) -> dict:
        """The Map of `p` (fastest_state() by default) with a stand-in localStorage holding `kept`, where every POST is
        kept in `sent` and answered: POST pool/fastest with `start`, an estimate with prose 49 to 51, an apply with 202."""
        return self.map_page(f"""globalThis.localStorage = {{data: {json.dumps(kept or {})}, getItem(k) {{ return k in this.data ? this.data[k] : null; }},
              setItem(k, v) {{ this.data[k] = String(v); }}}};
            const sent = [], seen = (k) => els[k] = {{innerHTML: $('pool-map-draft').innerHTML, side: $('pool-map-side').innerHTML,
              run: $('pool-map-run').innerHTML, chain: $('pool-map-chain').innerHTML, strip: $('pool-map-strip').innerHTML, say: $('pool-map-say').innerHTML}};
            globalThis.fetch = async (url, opts) => {{ if (url === 'pool') return {{ok: false, status: 500}};
              const body = JSON.parse(opts.body); sent.push([url, body]);
              const [status, answer] = url === 'pool/fastest' ? {json.dumps(list(start))} : url === 'pool/apply' ? [202, {{ok: true}}]
                : url === 'pool/estimate' ? [200, {{v: 1, estimates: body.rows.map(() => ({{ok: true, prose_tok_s: [49, 51]}}))}}] : [200, {{ok: true}}];
              return {{ok: status < 300, status, json: async () => answer}}; }};
            drawMap(poolState); await settle();
            {after}
            els.sent = {{innerHTML: sent.filter(([url]) => url !== 'pool/estimate')}}; els.store = {{innerHTML: localStorage.data}};""", p or fastest_state())

    def test_the_fastest_button_asks_first_then_starts(self):
        """The button opens its confirm step with the six steps, what it costs and the promise; Start sends {} and keeps
        the layout on the Map (a draft, which is dropped) for later; a refused start shows its line."""
        els = self.fast_page(f"""seen('idle'); press('[data-fast]', {{fast: 'ask'}}); seen('ask');
            press('[data-edit]', {{edit: 'minus:{S2}'}}); press('[data-fast]', {{fast: 'go'}}); await settle(); seen('started');""")
        self.assertIn('data-fast="ask" aria-disabled="false">Test and find the fastest setup</button>', els["idle"]["side"])
        ask = " ".join(els["ask"]["side"].split())
        for word in ("Check", "PCs", "Plan", "Load", "Measure", "Compare"):
            self.assertIn(f'<span aria-hidden="true">{word}</span>', ask)
        for text in ("Measures the layout now, then each new PC (about 6 min each), then a few minutes more.",
                     'Clients get "try again" until it ends.', "Your layout stays unless another is over 2% faster.",
                     '<p class="promise">Same PCs, test results and starting point: same setup.</p>', 'data-fast="go"', 'data-fast="notnow"'):
            self.assertIn(text, ask)
        self.assertNotIn("model's facts", ask)
        self.assertEqual(els["sent"]["innerHTML"], [["pool/fastest", {}]])
        self.assertEqual(json.loads(els["store"]["innerHTML"]["strata.poolMapKept"]), [[S1, 31], [S2, 17]])
        self.assertNotIn('class="draft', els["started"]["innerHTML"])
        self.assertIn('data-fast="ask"', els["started"]["side"])
        refused = {"error": {"type": "fastest_refused", "message": "The main PC serves <alone>."}}
        els = self.fast_page("press('[data-fast]', {fast: 'ask'}); press('[data-fast]', {fast: 'go'}); await settle(); seen('no');",
                             start=(409, refused))
        self.assertIn('<p class="say" role="status">The main PC serves &lt;alone&gt;.</p>', els["no"]["side"])
        self.assertNotIn("strata.poolMapKept", els["store"]["innerHTML"])

    def test_the_fastest_button_from_one_pc(self):
        """From the main PC alone the confirm step says it reads the model's facts first; a refusal that the record
        could not be written shows the server's line; without a second ready PC the button is off and opens nothing."""
        p = fastest_state()
        p["serving"] = {**p["serving"], "pcs": [S1], "cuts": []}
        not_recorded = {"error": {"message": "Nothing was run: fastest-run.json could not be written beside the cluster file."}}
        els = self.fast_page("press('[data-fast]', {fast: 'ask'}); seen('ask'); press('[data-fast]', {fast: 'go'}); await settle(); seen('no');",
                             p, start=(500, not_recorded))
        self.assertIn("With the main PC alone it first reads the model's facts.", els["ask"]["side"])
        self.assertIn(not_recorded["error"]["message"] + "</p>", els["no"]["side"])
        for pc in p["pcs"][1:]:
            pc["online"] = False
        els = self.fast_page("press('[data-fast]', {fast: 'ask'}); seen('off');", p)
        self.assertIn('data-fast="ask" aria-disabled="true" title="A second ready PC is needed."', els["off"]["side"])
        self.assertIn('<p class="small muted">A second ready PC is needed.</p>', els["off"]["side"])
        self.assertNotIn('data-fast="go"', els["off"]["side"])

    def test_the_run_card_while_the_test_runs(self):
        """Six marks with the step's state, the server's words, the seconds and Cancel, which sends {}; editing is off
        with one line, a draft waits, the PC being measured is marked, the apply's banner stays hidden, and Add PCs is off
        (the server refuses members actions meanwhile)."""
        p = fastest_state(running=True, step=2, doing="Measuring each PC: <PC 3>", seconds=400,
                          measuring={"pc": "Server 2", "n": 1, "of": 1, "skipped": 0})
        p["apply"] = {**NO_APPLY, "running": True, "pool": "Server 1 and Server 2", "step": "worker", "pc": "Server 2"}
        els = self.fast_page(f"""mapDraft = {{rows: [['{S1}', 29], ['{S2}', 19]], base: '', undo: [], confirm: false}}; drawMap(poolState);
            showPoolApply(poolState.apply); seen('run'); els.time = {{innerHTML: $('pool-map-run-time').textContent}};
            els.banner = {{innerHTML: $('pool-apply-map').hidden}}; press('[data-fast]', {{fast: 'cancel'}}); await settle(); seen('cancel');""", p)
        run = els["run"]["run"]
        self.assertEqual(re.findall(r'data-s="(\w+)"', run), ["done", "now", "wait", "wait", "wait", "wait"])
        self.assertIn("Finding the fastest setup", run)
        self.assertIn(">Measuring each PC: &lt;PC 3&gt;</p>", run)
        self.assertEqual(els["time"]["innerHTML"], "6 min 40 s")
        self.assertTrue(els["banner"]["innerHTML"])
        self.assertEqual(els["sent"]["innerHTML"], [["pool/fastest/cancel", {}]])
        self.assertIn('aria-disabled="true">Cancelling…', els["cancel"]["run"])
        self.assertIn("Editing is off meanwhile.", els["run"]["innerHTML"])
        for mark in ("data-edit", "data-edge", "draggable"):
            self.assertNotIn(mark, els["run"]["innerHTML"] + els["run"]["chain"] + els["run"]["strip"])
        self.assertEqual(re.findall(r'data-n="(\d+)"', els["run"]["strip"]), ["30", "18"])
        self.assertIn('<span class="pc__st now">Measuring</span>', els["run"]["chain"])
        self.assertEqual(" ".join(els["run"]["side"].split()), "<h2>Not serving now</h2>")
        self.assertIn('data-act="invite" aria-disabled="true"', self.map_page("", p)["pool-map-head"]["innerHTML"])

    def test_the_map_titles_say_not_serving_while_it_does_not_serve(self):
        """The Map card's, the panel's and the sheet's title read "Not serving now" while a PC of what serves does not
        answer or nothing serves after an apply, and "Serving now" otherwise."""
        for change, word in (({}, "Serving now"), ({"serving": {"workers": {S2: "silent"}, "not_serving": True}}, "Not serving now"),
                             ({"apply": {**NO_APPLY, "result": "down", "line": "Nothing serves now.", "at": UNTIL}}, "Not serving now")):
            p = fastest_state()
            for key, value in change.items():
                p[key] = {**(p.get(key) or {}), **value}
            els = self.map_page("", p)
            self.assertIn(f'id="pool-map-title">{word}</h2>', els["pool-map-head"]["innerHTML"])
            self.assertIn(f"<h2>{word}</h2>", els["pool-map-side"]["innerHTML"])
            self.assertEqual(els["pool-sheet-title"]["textContent"], word)

    def test_each_end_of_the_test(self):
        """"ok" shows nothing loud and the measured figure; "cancelled" its line once seen from this page; "failed" its
        line; "not restored" the loud line, the server's words as they come."""
        def end(result, line, after=""):
            return self.fast_page(after + "drawMap(poolState); seen('end');", fastest_state(result=result, line=line, at=UNTIL, step=4))["end"]
        ok = fastest_state(result="ok", line="The fastest setup serves now.", at=UNTIL)
        ok["serving"]["cuts"] = [32]
        els = self.fast_page("seen('end');", ok)["end"]
        self.assertEqual(els["run"], "")
        self.assertIn("<strong>52.3</strong>", els["side"])
        self.assertEqual(end("cancelled", "Cancelled at step 4.")["run"], "")
        self.assertIn(": Cancelled at step 4.</p>", end("cancelled", "Cancelled at step 4.", "mapFast.seen = true;")["run"])
        failed = end("failed", "Step 4 failed: <why>.")["run"]
        self.assertIn('class="pool-banner back"', failed)
        self.assertIn("Step 4 failed: &lt;why&gt;.</p>", failed)
        line = "Step 4 failed: Pool A could not be put back. Main PC serves now."
        loud = end("not restored", line)["run"]
        self.assertIn('class="pool-banner down loud" role="alert"', loud)
        self.assertTrue(loud.endswith(f": {line}</p>"))

    def test_an_end_that_keeps_the_layout_from_before(self):
        """An "ok" end that kept the layout from before shows the server's line calmly, a new setup's says nothing; "Why
        this setup?" opens with how it ended, both figures, eight words at most."""
        line = "Pool A is still the fastest: 70.0 tok/s against 66.7 for the best one tried."
        p = fastest_state(result="ok", line=line, at=UNTIL)
        f = p["fastest"]
        f.update(before={"pcs": [S1, S2], "cuts": [30], "prose_tok_s": 70.0}, tried=[{"pcs": [S1, S2], "cuts": [32], "prose_tok_s": 66.7},
                                                                                  {"pcs": [S1, PC3], "cuts": [32], "prose_tok_s": 61.0}])
        whys = {}
        for end in ("before_faster", "before_within_2pct", "new"):
            f["end"] = end
            got = self.fast_page("mapWhyOpen = true; drawMap(poolState); seen('end');", p)["end"]
            whys[end] = re.search(r'<summary>Why this setup\?</summary><p class="small">([^<]+)</p>', got["side"]).group(1)
            self.assertLessEqual(len(whys[end].split()), 8)
            if end == "new":
                self.assertEqual(got["run"], "")
            else:
                self.assertTrue(got["run"].startswith('<p class="pool-banner ">At ') and got["run"].endswith(f": {line}</p>"))
        self.assertEqual(whys, {"before_faster": "Kept: 70.0 tok/s, best tried 66.7", "before_within_2pct": "Kept: 70.0 tok/s, best tried 66.7, within 2%",
                                "new": "Faster than before: 52.3 against 70.0 tok/s"})
        del f["before"]
        self.assertNotIn("<summary>Why this setup?</summary><p class=", self.fast_page("seen('old');", p)["old"]["side"])

    def test_a_run_cut_off_by_a_restart(self):
        """The loud line as the server says it, with Put it back, which makes the layout from before the draft and opens
        Apply's confirm step; no button for a layout of one PC or one that already serves."""
        line = "A search for the fastest setup was cut off <here>."
        p = fastest_state(result="cut off", line=line, at=UNTIL, **{"from": {"pcs": [S1, PC3], "cuts": [34]}})
        els = self.fast_page("seen('cut'); press('[data-fast]', {fast: 'before'}); seen('put');", p)
        self.assertIn('class="pool-banner down loud" role="alert"', els["cut"]["run"])
        self.assertIn(esc(line) + '<button class="st-btn st-btn--secondary pool-btn-sm" type="button" data-fast="before">Put it back</button>',
                      els["cut"]["run"])
        self.assertEqual(re.findall(r'data-n="(\d+)"', els["put"]["strip"]), ["34", "14"])
        self.assertIn('data-edit="go:"', els["put"]["innerHTML"])
        self.assertNotIn('data-fast="before"', els["put"]["run"])
        for layout in ({"pcs": [S1], "cuts": []}, {"pcs": [S1, S2], "cuts": [30]}, None):
            p["fastest_run"]["from"] = layout
            run = self.fast_page("seen('cut');", p)["cut"]["run"]
            self.assertIn(esc(line), run)
            self.assertNotIn("Put it back", run)

    def test_why_this_setup_has_a_short_line_for_every_reason(self):
        """Closed by default; one line per PC, the setup's first, each reason eight words at most; a reason for a PC that
        is gone is left out; the shortcut gets one line."""
        p = fastest_state()
        names = {"a": "PC A", "b": "PC B"}
        p["pcs"] += [{**p["pcs"][2], "id": k, "name": v} for k, v in names.items()]
        f = p["fastest"]
        f["search"], f["pcs"] = "shortcut", [S1, S2, PC3, "a", "b", "gone"]
        codes = [("won", 52.3, PC3), ("before", 70.0, None), ("picked", 52.3, None), ("within_2pct", 53.0, None), ("estimated_slower", 48.04, None),
                 ("does_not_fit", 0, None), ("too_small", 5, None), ("no_figure", None, None), ("not_answering", None, None)]
        expected = {"won": "beat PC 3 in step 6", "before": "in the layout from before, 70.0 tok/s", "picked": "placed by the measured figures", "within_2pct": "out, under 2% faster at 53.0 tok/s",
                    "estimated_slower": "out, estimated slower, 48.0 tok/s", "does_not_fit": "out, does not fit, room 0",
                    "too_small": "out, too small to test alone, room 5",
                    "no_figure": "out, a figure or link test is missing", "not_answering": "out, not answering at the test"}
        side = []
        for code, figure, other in codes:
            f["reasons"]["a"] = {"code": code, "figure": figure, "pc": other}
            f["reasons"]["gone"] = {"code": code, "figure": figure, "pc": other}
            side.append(self.fast_page("seen('why');", p)["why"]["side"])
        why = block(side[0], '<details class="why"', "</details>")
        self.assertNotIn(" open", why.split(">")[0])
        lines = re.findall(r"<li><b>([^<]+):</b> ([^<]+)</li>", why)
        self.assertEqual([n for n, _ in lines], ["Server 1", "Server 2", "PC 3", "PC A"])
        self.assertEqual(lines[:3], [("Server 1", "main PC, first 32 layers"), ("Server 2", "fastest link, 949 Mbit/s"),
                                     ("PC 3", "out, slower when tried, 40.3 tok/s")])
        self.assertIn("With four or more PCs, not every setup was tried.", why)
        for (code, _, _), html in zip(codes, side):
            text = dict(re.findall(r"<li><b>([^<]+):</b> ([^<]+)</li>", html))["PC A"]
            self.assertEqual(text, expected[code])
            self.assertLessEqual(len(text.split()), 8)
        p["fastest"]["search"] = "every"
        self.assertNotIn("not every setup", self.fast_page("seen('why');", p)["why"]["side"])

    def test_back_to_the_fastest_setup_and_the_notice_that_pcs_changed(self):
        """A layout other than the fastest setup gets one quiet line with both figures and the button, which goes through
        the draft's confirm step and its save and apply bodies; the PCs changed line shows until Not now for that set;
        "Bring back your last layout" makes the kept layout the draft; none of it shows on the fastest setup itself."""
        p = fastest_state()
        p["serving"]["measured"] = dict(SEEN)
        p["pcs"].append({**p["pcs"][2], "id": W4, "name": "PC 4"})
        kept = {"strata.poolMapKept": json.dumps([[S1, 34], [S2, 14]])}
        els = self.fast_page("""seen('lines'); press('[data-fast]', {fast: 'back'}); seen('confirm'); press('[data-edit]', {edit: 'go:'});
            await settle(20); press('[data-fast]', {fast: 'later'}); seen('later'); poolState.apply = {running: false};
            press('[data-fast]', {fast: 'kept'}); seen('kept');""", p, kept=kept)
        lines = " ".join(els["lines"]["innerHTML"].split())
        self.assertIn("Your layout <b>46.2</b> · fastest <b>52.3</b> tok/s</span>", lines)
        self.assertIn('data-fast="back">Back to the fastest setup</button>', lines)
        self.assertIn("PCs changed, so the fastest setup may differ.", lines)
        self.assertIn('data-fast="again"', lines)
        self.assertIn('data-edit="go:"', els["confirm"]["innerHTML"])
        self.assertIn("Bring back your last layout", els["lines"]["side"])
        two = {"pcs": [S1, S2], "cuts": [32]}
        self.assertEqual(els["sent"]["innerHTML"], [
            ["pool/layout", {"v": 1, "pools": [{"name": "Pool B", "model": "Model A", "pcs": [PC3], "cuts": [], "path": "chain"},
                                               {"name": "Pool A", "model": "Model A", **two, "path": "chain"}], "standby": [W4]}],
            ["pool/apply", {"name": "Pool A", **two}]])
        self.assertNotIn("PCs changed", els["later"]["innerHTML"])
        self.assertEqual(els["store"]["innerHTML"]["strata.poolMapNag"], json.dumps(",".join(sorted([S1, S2, PC3, W4]))))
        self.assertEqual(re.findall(r'data-n="(\d+)"', els["kept"]["strip"]), ["34", "14"])
        self.assertIn('data-edit="go:"', els["kept"]["innerHTML"])
        p["serving"]["cuts"], p["pcs"] = [32], p["pcs"][:3]
        els = self.fast_page("seen('same');", p, kept={"strata.poolMapKept": json.dumps([[S1, 32], [S2, 16]])})
        self.assertEqual(els["same"]["innerHTML"], "")
        self.assertNotIn("Bring back", els["same"]["side"])

    def test_a_pc_that_holds_no_model_can_be_used_and_gets_its_layers(self):
        """PC 3 holds no model: the shelf says so as a fact beside Use this PC, its room counts, its panel says its
        layers come when it is used and makes the button ready, and Apply's confirm step says what is copied first and
        about how long over its link from the main PC."""
        p = fastest_state()
        p["pcs"][2].update(has_model=False, online=True)
        p["links"].append({**p["links"][0], "b": PC3, "mbit": [400.0, 800.0]})
        els = self.fast_page(f"""els.shelf = {{innerHTML: $('pool-shelf-groups').innerHTML}};
            els.totals = {{innerHTML: $('pool-map-totals').innerHTML}}; mapChoose('pc:{PC3}'); seen('panel');
            mapEdit([['{S1}', 30], ['{S2}', 10], ['{PC3}', 8]]); press('[data-edit]', {{edit: 'apply:'}}); seen('confirm');""", p)
        shelf = " ".join(els["shelf"]["innerHTML"].split())
        self.assertIn('<span class="chip__why">No model here</span>', shelf)
        self.assertIn("Use this PC", shelf + els["panel"]["side"])
        self.assertIn('data-room="82"', els["totals"]["innerHTML"])
        self.assertIn('<span class="st-badge">On standby</span>', els["panel"]["side"])
        self.assertIn("No model here: its layers are copied to it when it is used.", els["panel"]["side"])
        self.assertIn("<dt>Room</dt>", els["panel"]["side"])
        self.assertIn("<span data-copy-note>First copies layers 40 to 47 to PC 3, about 5 min.</span>",
                      els["confirm"]["innerHTML"])
        p["pcs"] = p["pcs"][:1] + p["pcs"][2:]
        p["serving"]["pcs"], p["serving"]["cuts"] = [S1], []
        self.assertIn('data-fast="ask" aria-disabled="false"', self.fast_page("seen('one');", p)["one"]["side"])

    def test_a_copy_shows_on_the_card_and_the_shelf_and_can_be_cancelled(self):
        """Layers copied to PC 3 on the shelf: its chip is getting ready with the line, a bar from its bytes and Cancel,
        which sends POST pool/copy/cancel once; in the chain its card has the line and the bar but no Cancel; a failed
        copy is its line on the chip and "Copy failed" on the card; Apply's confirm step names only the layers a PC that
        serves does not serve now."""
        p = fastest_state()
        copying = {"state": "copying", "layers": [40, 47], "from": "Server 1", "done_bytes": 50, "total_bytes": 200}
        p["pcs"][2].update(online=True, copy=copying)
        els = self.fast_page("""els.shelf = {innerHTML: $('pool-shelf-groups').innerHTML};
            press('[data-fast]', {fast: 'copycancel'}); press('[data-fast]', {fast: 'copycancel'}); await settle();""", p)
        shelf = " ".join(els["shelf"]["innerHTML"].split())
        self.assertIn('data-group="prep"', shelf)
        self.assertIn('<span class="chip__why" data-copy="25">Copying layers 40 to 47 from Server 1</span>', shelf)
        self.assertIn('style="width:25%"', shelf)
        self.assertIn('data-fast="copycancel"', shelf)
        self.assertEqual(els["sent"]["innerHTML"], [["pool/copy/cancel", {}]])
        p["serving"]["pcs"], p["serving"]["cuts"] = [S1, PC3], [40]
        chain = self.fast_page("seen('chain');", p)["chain"]["chain"]
        self.assertIn('<span class="pc__st now" data-copy="25">Copying layers 40 to 47 from Server 1</span>', chain)
        self.assertNotIn("copycancel", chain)
        failed = {"state": "failed", "layers": [40, 47], "from": "Server 1", "line": "Layers 40 to 47 could not be copied."}
        p["pcs"][2]["copy"] = failed
        self.assertIn('<span class="pc__st bad" title="Layers 40 to 47 could not be copied.">Copy failed</span>',
                      self.fast_page("seen('chain');", p)["chain"]["chain"])
        p["serving"]["pcs"], p["serving"]["cuts"] = [S1, S2], [30]
        shelf = self.fast_page("els.shelf = {innerHTML: $('pool-shelf-groups').innerHTML};", p)["shelf"]["innerHTML"]
        self.assertIn('<span class="chip__why bad">Layers 40 to 47 could not be copied.</span>', shelf)
        p["pcs"][1]["room"] = 48
        els = self.fast_page(f"""mapEdit([['{S1}', 32], ['{S2}', 16]]); press('[data-edit]', {{edit: 'apply:'}}); seen('inside');
            mapEdit([['{S1}', 28], ['{S2}', 20]]); press('[data-edit]', {{edit: 'apply:'}}); seen('more');""", p)
        self.assertNotIn("data-copy-note", els["inside"]["innerHTML"])
        self.assertIn("First copies layers 28 to 29 to Server 2, about 35 s.", els["more"]["innerHTML"])

    def test_the_copy_lines_name_only_the_layers_a_pc_lacks(self):
        """With "holds" the confirm step names only the PCs that lack layers on their drive, and without it the guess from
        what each serves; one layer reads "layer 30"; a copy that goes on names the layers still to come."""
        p = fastest_state()
        p["pcs"][2].update(online=True, has_model=False)
        p["links"].append({**p["links"][0], "b": PC3})
        go = f"mapEdit([['{S1}', 22], ['{S2}', 18], ['{PC3}', 8]]); press('[data-edit]', {{edit: 'apply:'}}); seen('two');"
        self.assertIn("First copies layers to Server 2 and PC 3, about 4 min.", self.fast_page(go, p)["two"]["innerHTML"])
        p["pcs"][1]["holds"], p["pcs"][2]["holds"] = [[1, 47]], [[30, 30], [42, 43]]
        self.assertIn("First copies layers 40 to 41 and 44 to 47 to PC 3, about 2 min.", self.fast_page(go, p)["two"]["innerHTML"])
        one = f"mapEdit([['{S1}', 30], ['{PC3}', 1], ['{S2}', 17]]); press('[data-edit]', {{edit: 'apply:'}}); seen('one');"
        p["pcs"][2]["holds"] = []
        self.assertIn("First copies layer 30 to PC 3, about 15 s.", self.fast_page(one, p)["one"]["innerHTML"])
        p["pcs"][2]["copy"] = {"state": "copying", "layers": [30, 30], "from": "Server 1", "done_bytes": 0, "total_bytes": 9}
        shelf = self.fast_page("els.shelf = {innerHTML: $('pool-shelf-groups').innerHTML};", p)["shelf"]["innerHTML"]
        self.assertIn(">Copying layer 30 from Server 1</span>", shelf)
        p["pcs"][2].update(holds=[[28, 28]], copy={**p["pcs"][2]["copy"], "layers": [28, 29]})
        shelf = self.fast_page("els.shelf = {innerHTML: $('pool-shelf-groups').innerHTML};", p)["shelf"]["innerHTML"]
        self.assertIn(">Copying layer 29 from Server 1</span>", shelf)

    def test_a_pc_out_of_use_never_shows_a_copy(self):
        """PC 3 is out of use while GET pool still has a copy to it: its chip, panel and card say "Out of use" only."""
        p = fastest_state()
        copying = {"state": "copying", "layers": [40, 47], "from": "Server 1", "done_bytes": 50, "total_bytes": 200}
        p["pcs"][2].update(online=True, off=True, room=0, has_model=False, copy=copying)
        els = self.fast_page(f"""els.shelf = {{innerHTML: $('pool-shelf-groups').innerHTML}}; mapChoose('pc:{PC3}');
            seen('panel');""", p)
        p["serving"]["pcs"], p["serving"]["cuts"] = [S1, PC3], [40]
        chain = self.fast_page("seen('chain');", p)["chain"]["chain"]
        shelf, panel = " ".join(els["shelf"]["innerHTML"].split()), els["panel"]["side"]
        self.assertIn('<span class="chip__why">Out of use</span>', shelf)
        self.assertIn('st-badge">Out of use<', panel)
        self.assertIn('<span class="pc__st bad">Out of use</span>', chain)
        for html in (shelf, panel, chain):
            self.assertNotIn("Copying", html)
            self.assertNotIn("No model here", html)

    def test_a_pc_out_of_use_that_does_not_answer_says_both(self):
        """PC 3 is out of use and not answering: its chip under Not answering and its panel also say Out of use."""
        p = fastest_state()
        p["pcs"][2].update(online=False, off=True, room=0)
        els = self.fast_page(f"els.shelf = {{innerHTML: $('pool-shelf-groups').innerHTML}}; mapChoose('pc:{PC3}'); seen('panel');", p)
        down = els["shelf"]["innerHTML"].split('data-group="down"')[1]
        self.assertIn('<span class="chip__why">Out of use</span>', down)
        self.assertIn('st-badge--error">Not answering · Out of use<', els["panel"]["side"])

    def test_the_room_total_counts_a_pc_without_a_model_by_its_limit_and_no_pc_out_of_use(self):
        """PC 4 holds no model and has a RAM limit (room 10), PC 3 is out of use: the total is 48 + 18 + 10."""
        p = fastest_state()
        p["pcs"].append({**p["pcs"][2], "id": W4, "name": "PC 4", "online": True, "room": 10, "has_model": False,
                         "limit": {"vram_mib": None, "ram_mib": 16384}})
        p["pcs"][2].update(online=True, off=True, room=0)
        els = self.fast_page("els.totals = {innerHTML: $('pool-map-totals').innerHTML};", p)
        self.assertIn('data-room="76"', els["totals"]["innerHTML"])
        self.assertIn(">3 PCs ·", els["totals"]["innerHTML"])

    def test_the_confirm_step_gives_way_to_a_limit_or_the_off_switch(self):
        """Apply's confirm step says what is copied to PC 3; once PC 3 is out of use or its limit leaves it too little
        room, the draft bar says that instead and no longer promises the copy."""
        p = fastest_state()
        p["pcs"][2].update(online=True, has_model=False)
        els = self.fast_page(f"""mapEdit([['{S1}', 30], ['{S2}', 10], ['{PC3}', 8]]); press('[data-edit]', {{edit: 'apply:'}});
            seen('confirm'); poolState.pcs[2].room = 4; drawMap(poolState); seen('over');
            poolState.pcs[2].room = 16; poolState.pcs[2].off = true; drawMap(poolState); seen('off');""", p)
        self.assertIn("First copies layers 40 to 47 to PC 3", els["confirm"]["innerHTML"])
        self.assertIn("PC 3: 4 over its room", els["over"]["innerHTML"])
        self.assertIn('<span class="why">PC 3 is out of use.</span>', els["off"]["innerHTML"])
        for k in ("over", "off"):
            self.assertNotIn("First copies", els[k]["innerHTML"])

    def test_a_pc_with_no_usable_card_says_so_and_is_kept_out(self):
        """PC 3's agent lists no card (room 0): its chip and panel say why in a few words, with no Use this PC and no
        room figure, and it does not make the button ready."""
        p = fastest_state()
        p["pcs"][2].update(gpus=[], room=0, online=True)
        els = self.fast_page(f"""els.shelf = {{innerHTML: $('pool-shelf-groups').innerHTML}}; mapChoose('pc:{PC3}');
            seen('panel');""", p)
        shelf = " ".join(els["shelf"]["innerHTML"].split())
        self.assertIn('<span class="chip__why">No usable card</span>', shelf)
        self.assertNotIn("Use this PC", shelf + els["panel"]["side"])
        self.assertIn('<span class="st-badge">Cannot serve</span>', els["panel"]["side"])
        self.assertIn("It has no card its engine can use, so it cannot serve.", els["panel"]["side"])
        self.assertNotIn("<dt>Room</dt>", els["panel"]["side"])
        p["pcs"] = p["pcs"][:1] + p["pcs"][2:]
        p["serving"]["pcs"], p["serving"]["cuts"] = [S1], []
        self.assertIn('data-fast="ask" aria-disabled="true"', self.fast_page("seen('one');", p)["one"]["side"])

    def test_a_gone_worker_is_said_on_the_map_with_one_button(self):
        """A worker of the layout that serves is gone: one loud line names the PC, its card says No worker, and Start it
        again saves and applies that layout as it is."""
        p = fastest_state()
        p["serving"]["workers"] = {S2: "gone"}
        els = self.fast_page("seen('gone'); press('[data-fast]', {fast: 'reload'}); await settle(20);", p)
        self.assertIn("Not serving: no worker runs on Server 2.", els["gone"]["run"])
        self.assertIn('data-fast="reload" aria-disabled="false">Start it again</button>', els["gone"]["run"])
        self.assertIn('<span class="pc__st bad">No worker</span>', els["gone"]["chain"])
        self.assertEqual(els["sent"]["innerHTML"][-1], ["pool/apply", {"name": "Pool A", "pcs": [S1, S2], "cuts": [30]}])
        p["serving"]["workers"] = {S2: "runs"}
        self.assertNotIn("Not serving", self.fast_page("seen('ok');", p)["ok"]["run"])

    def test_a_pc_that_does_not_answer_while_requests_are_refused_is_said_without_a_button(self):
        """Server 2 does not answer and the server refuses requests: one loud line asks to switch it on, with no button,
        and no older line says the pool serves; a silent PC alone, while requests go on, says nothing loud."""
        p = fastest_state(result="failed", line="It could not start. Pool A serves, as before.", at=1764170000)
        p["serving"].update(workers={S2: "silent"}, not_serving=True)
        show = "showPoolApply({running: false, result: 'applied', line: 'Pool A serves now.', at: 1}); seen('down'); els.apply = {innerHTML: $('pool-apply-map').hidden};"
        els = self.fast_page(show, p)
        self.assertIn("Not serving: Server 2 does not answer. Switch it on.</p>", els["down"]["run"])
        self.assertNotIn("Start it again", els["down"]["run"])
        self.assertNotIn("serves, as before", els["down"]["run"])
        self.assertTrue(els["apply"]["innerHTML"])
        p["serving"]["not_serving"] = False
        els = self.fast_page(show, p)
        self.assertNotIn("Not serving", els["down"]["run"])
        self.assertIn("serves, as before", els["down"]["run"])
        self.assertFalse(els["apply"]["innerHTML"])

    def test_a_limit_that_waits_for_the_next_load_has_one_button(self):
        """Server 2's worker runs with its old limit: its panel says the limit counts from the next load, and Load again
        saves and applies the layout that serves as it is; nothing without stale_limit."""
        p = fastest_state()
        p["pcs"][1]["stale_limit"] = True
        els = self.fast_page(f"mapChoose('pc:{S2}'); seen('panel'); press('[data-fast]', {{fast: 'reload'}}); await settle(20);", p)
        self.assertIn('<p class="need">Its new limit counts from the next load. <button', els["panel"]["side"])
        self.assertIn('data-fast="reload" aria-disabled="false">Load again</button>', els["panel"]["side"])
        self.assertEqual(els["sent"]["innerHTML"][-1], ["pool/apply", {"name": "Pool A", "pcs": [S1, S2], "cuts": [30]}])
        p["pcs"][1]["room"] = 12
        side = self.fast_page(f"mapChoose('pc:{S2}'); seen('panel');", p)["panel"]["side"]
        self.assertIn('<p class="need bad">It holds 6 layers more than its new limit leaves room for. Move layers off it, or press '
                      "Test and find the fastest setup.</p>", side)
        self.assertNotIn("Load again", side)
        del p["pcs"][1]["stale_limit"]
        self.assertNotIn("next load", self.fast_page(f"mapChoose('pc:{S2}'); seen('panel');", p)["panel"]["side"])

    def test_a_first_layout_that_did_not_finish_is_said_on_the_map(self):
        """The line GET /pool's apply gives after a first layout was cut off shows on the Map's banner, as a failure; a
        start whose first layout found no PC with room for a layer shows its server line."""
        p = fastest_state()
        p["serving"] = {**p["serving"], "pcs": [S1], "cuts": []}
        line = pools.FIRST_CUT_OFF + pools.FIRST_LEFT.format(pcs="Server 2")
        p["apply"] = {**NO_APPLY, "result": "down", "line": line, "at": UNTIL}
        els = self.map_page("showPoolApply(poolState.apply);", p)
        self.assertFalse(els["pool-apply-map"]["hidden"])
        self.assertEqual(els["pool-apply-map"]["className"], "pool-banner down")
        self.assertTrue(els["pool-apply-map-line"]["innerHTML"].endswith(f": {line}"))
        no_room = pool_fastest.FAILED.format(step=2, why=pool_fastest.NO_ROOM) + pool_apply.ALONE_SERVES
        p.update(apply=dict(NO_APPLY), fastest_run={**NO_FAST, "result": "failed", "line": no_room, "step": 2, "at": UNTIL})
        run = self.fast_page("seen('end');", p)["end"]["run"]
        self.assertIn('class="pool-banner back"', run)
        self.assertIn(f": {no_room}</p>", run)

    def test_the_main_pc_alone_is_applied_as_any_layout(self):
        """A fastest setup of the main PC alone gets its way back, a kept layout of one PC "Bring back", and a draft of
        one PC an Apply that saves and applies it."""
        p = fastest_state()
        p["fastest"]["setup"] = {"pcs": [S1], "cuts": [], "path": "chain"}
        els = self.fast_page(f"seen('one'); press('[data-edit]', {{edit: 'out:{S2}'}}); seen('out');"
                             "press('[data-edit]', {edit: 'apply:'}); press('[data-edit]', {edit: 'go:'}); await settle();", p,
                             kept={"strata.poolMapKept": json.dumps([[S1, 48]])})
        self.assertIn('data-fast="back"', els["one"]["innerHTML"])
        self.assertIn("Bring back", els["one"]["side"])
        self.assertIn('data-edit="apply:" aria-disabled="false"', els["out"]["innerHTML"])
        self.assertNotIn('class="why"', els["out"]["innerHTML"])
        layout, apply = els["sent"]["innerHTML"]
        mine = next(x for x in layout[1]["pools"] if S1 in x["pcs"])
        self.assertEqual(apply, ["pool/apply", {"name": mine["name"], "pcs": [S1], "cuts": []}])

    def test_the_main_pc_alone_short_of_memory_reads_from_its_drive(self):
        """47.5 of 54 GiB in memory: the draft, the Overview and the Estimator say about how much and that the rest is
        read from the drive, with no figure; with the switch off the draft is stopped with the switch's name. A memory not
        known is said too, and a member ticked alone in the Estimator gets why it cannot serve alone."""
        p = fastest_state()
        p["pcs"][0]["memory"] = [int(47.5 * 2**30), 54 * 2**30]
        line = "Server 1's RAM holds about 47 of the 54 GiB the model needs there. The rest is read from its drive, which is slower."
        els = self.fast_page(f"press('[data-edit]', {{edit: 'out:{S2}'}}); seen('out');", p)
        self.assertIn(f"<span>{line}</span>", els["out"]["innerHTML"])
        self.assertNotIn("estimated", els["out"]["innerHTML"])
        p["pcs"][0]["drive_read"] = False
        els = self.fast_page(f"press('[data-edit]', {{edit: 'out:{S2}'}}); seen('out');", p)
        self.assertIn('aria-disabled="true" title="Server 1\'s RAM holds about 47 of the 54 GiB the model needs there. Turn on '
                      '&quot;Read from the drive when memory is short&quot; in its panel to apply this layout.">Apply', els["out"]["innerHTML"])
        p["pcs"][0]["drive_read"] = True
        what = f"""startWhatIf(); poolWhat.pcs.forEach((pc) => pc.on = pc.id === '{S1}'); drawWhatIf(); els.one = {{innerHTML: $('pool-est-form').innerHTML}};
            poolWhat.pcs.forEach((pc) => pc.on = pc.id === '{S2}'); drawWhatIf(); els.member = {{innerHTML: $('pool-est-form').innerHTML}};"""
        els = self.render_state(p, what)
        self.assertIn(line, els["one"]["innerHTML"])
        self.assertIn("Server 2 cannot serve alone: the main PC runs the first and last part of the model.", els["member"]["innerHTML"])
        p["serving"] = {**p["serving"], "pcs": [S1], "cuts": []}
        p["pools"] = [{**p["pools"][0], "pcs": [S1], "cuts": [], "applied": True}]
        self.assertIn(line, self.render_state(p)["pool-maps"]["innerHTML"])
        p["pcs"][0]["memory"] = None
        self.assertIn("Server 1's RAM is not known yet. If the model does not fit, the rest is read from its drive, which is slower.",
                      self.render_state(p)["pool-maps"]["innerHTML"])

    def test_the_layout_page_refuses_the_main_pc_alone_with_the_switch_off(self):
        p = apply_state()
        p["pcs"][0].update(drive_read=False, memory=None)
        p["pools"][0].update(pcs=[S1], cuts=[])
        self.assertEqual(self.apply_page("openApply();", p)["pool-lay-note"]["innerHTML"],
                         "Server 1's RAM is not known yet, so the fit cannot be checked: run a link test first.")

    def test_the_test_buttons_sit_where_they_test(self):
        p = pool_state()
        els = self.render_state(p, f"showPc({json.dumps(S1)});")
        rows = {r.split("</th>")[0]: r for r in els["pool-links"]["innerHTML"].split("<tr><th>")[2:]}
        cell = rows["Server 1"].split("<td")[2]
        self.assertIn(f'data-check="{{&quot;pair&quot;:[&quot;{S1}&quot;,&quot;{S2}&quot;]}}"', cell)
        self.assertIn('aria-label="Test the link from Server 1 to Server 2">Test link</button>', cell)
        self.assertEqual(els["pool-links"]["innerHTML"].count(">Test link<"), 3)
        self.assertIn(f'data-check="{{&quot;pcs&quot;:[&quot;{S1}&quot;]}}"', els["pc-panel"]["innerHTML"])
        self.assertIn(">Test system<", els["pc-panel"]["innerHTML"])
        p["pcs"][2]["approved"] = False
        els = self.render_state(p, f"showPc({json.dumps(PC3)});")
        self.assertEqual(els["pool-links"]["innerHTML"].count(">Test link<"), 1)
        self.assertNotIn("Test system", els["pc-panel"]["innerHTML"])
        html = (WEB / "index.html").read_text(encoding="utf-8")
        self.assertIn('data-check="{}">Test everything that needs a test</button>', html)
        self.assertIn('id="pool-check" role="status"', html)
        self.assertNotIn("drive", els["pool-links"]["innerHTML"] + els["pc-panel"]["innerHTML"].split("Storage")[0])

    def test_a_running_check_shows_its_round_and_disables_the_buttons(self):
        els = self.run_page(
            "const line = (c) => { showPoolCheck(c); return $('pool-check').textContent; };\n"
            "const seen = [line({running: false, error: 'the check stopped', pairs: 3}), line({running: false, failed: 1, pairs: 3})];\n"
            "buttons = [0, 1].map(() => ({setAttribute(k, v) { this[k] = v; }})); const note = {textContent: 'old'};\n"
            "document.querySelectorAll = (q) => (q === '.pool-check-note' ? [note] : buttons); seen.push(note.textContent);\n"
            "showPoolCheck({running: true, round: 1, rounds: 3, error: null});\n"
            "els.running = {innerHTML: $('pool-check').textContent, disabled: buttons.map((b) => b['aria-disabled']), note: note.textContent};\n"
            "showPoolCheck({running: true, round: 0, rounds: 0, error: null}); els.first = {innerHTML: $('pool-check').textContent};\n"
            "showPoolCheck({running: false, round: 1, rounds: 1, error: 'the check stopped', pairs: 1});\n"
            "els.stopped = {innerHTML: $('pool-check').textContent, disabled: buttons.map((b) => b['aria-disabled'])};\n"
            "els.ended = {innerHTML: [...seen, line({running: false, failed: 0, pairs: 3}), line({running: false, failed: 1, pairs: 3}),\n"
            "  line({running: false, round: 0, rounds: 0, error: null, failed: 0, pairs: 0})]};")
        self.assertEqual(els["running"], {"innerHTML": "Testing links: round 2 of 3", "disabled": ["true", "true"], "note": ""})
        self.assertEqual(els["first"]["innerHTML"], "Testing links: reading the PCs")
        self.assertEqual(els["stopped"], {"innerHTML": "The test stopped.", "disabled": ["false", "false"]})
        self.assertEqual(els["ended"]["innerHTML"], ["", "", "old", "Test finished.", "Test finished. 1 of 3 links could not be tested.", ""])

    def test_a_test_that_cannot_start_says_why_next_to_its_button(self):
        answers = [[409, {"error": {"type": "check_running"}}], [409, {"error": {"type": "request_running"}}],
                   [400, {"error": {"message": "x"}}], "down", [200, {"ok": True, "pairs": 0}], [200, {"ok": True, "pairs": 2}]]
        els = self.run_page(
            f"const answers = {json.dumps(answers)}; const sent = []; const notes = [];\n"
            "const running = JSON.stringify({pcs: [], check: {running: true, round: 0, rounds: 0}});\n"
            "globalThis.fetch = async (url, opts) => { if (url === 'pool') return {ok: true, text: async () => running};\n"
            "  if (url === 'pool/history') return new Promise(() => {});\n"
            "  sent.push([url, opts.method, opts.headers['Content-Type'], opts.body]); const a = answers.shift();\n"
            "  if (a === 'down') throw new TypeError('network');\n"
            "  return {ok: a[0] === 200, status: a[0], json: async () => a[1]}; };\n"
            "for (let i = 0; i < 6; i++) { const button = {nextElementSibling: {textContent: 'old'}};\n"
            "  document.querySelectorAll = (q) => (q === '.pool-check-note' ? [button.nextElementSibling] : []);\n"
            "  await startPoolCheck({pair: ['a', 'b']}, button); notes.push(button.nextElementSibling.textContent); }\n"
            "await startPoolCheck({}, {nextElementSibling: {}});\n"
            "els.notes = {innerHTML: notes}; els.sent = {innerHTML: sent[0], count: sent.length};")
        self.assertEqual(els["notes"]["innerHTML"], ["A check is already running.", "A request is being served. Try again in a moment.",
                                                     "Could not start the test.", "Could not start the test.", "Nothing to test.", ""])
        self.assertEqual(els["sent"]["innerHTML"], ["pool/check", "POST", "application/json", '{"pair":["a","b"]}'])
        self.assertEqual(els["sent"]["count"], 6)
        self.assertEqual(els["pool-check"]["textContent"], "Testing links: reading the PCs")

    def map_svg(self, p: dict, path: str = "chain") -> str:
        call = f"const p = {json.dumps(p)}; els.svg = {{innerHTML: poolMapSvg(p.pools[0], p.pcs, p.links, {json.dumps(path)}, p.models, p.protection)}};"
        return self.run_page(call)["svg"]["innerHTML"]

    def test_a_two_pc_pool_draws_one_link_and_two_control_lines(self):
        svg = self.map_svg(pool_state())
        self.assertEqual(svg.count('class="pool-map-data'), 1)
        self.assertEqual(svg.count('class="pool-map-ctl"'), 2)
        self.assertIn('marker-start="url(#pool-arrow)"', svg)
        self.assertEqual(svg.count('href="#pool-lock"'), 1)
        for text in (">0.4 ms<", ">Server 1<", ">Head · 0–29<", ">Server 2<", ">Stage · 30–47<", ">Overseer<"):
            self.assertIn(text, svg)
        cards = self.render_state(pool_state())["pool-maps"]["innerHTML"]
        for text in ("Pool A", "Model A · 88 GB · 48 layers", "1 encrypted link · members take orders only from this PC and themselves",
                     "Server 1 to Server 2", "0.4 ms · 949 / 952 Mbit/s", "Standby", "PC 3"):
            self.assertIn(text, cards)
        for text in ("approved", "API key", "relay", 'data-path="ring"', "undefined", "null", "NaN"):
            self.assertNotIn(text, cards)
        p = pool_state()
        p["links"][0]["ping_ms"] = None
        self.assertIn('<g class="pool-map-pill n">', self.map_svg(p))

    def test_standby_is_every_pc_that_neither_serves_nor_sits_in_a_saved_pool(self):
        """A saved draft puts serving Server 2 on standby: the Overview lists only PC 3 there, and Server 2 stays in
        Serving now.  PC 4 joined after the save, so the answer's standby does not name it, yet it is listed; an id of
        the saved standby that is no longer a PC is not."""
        p = pool_state()
        p["pools"] = [{**p["pools"][0], "pcs": [S1], "cuts": [], "applied": False}]
        p["standby"] = [S2, PC3, "ffffffffffffffff"]
        p["serving"] = {"model": "Model A", "pcs": [S1, S2], "cuts": [30], "path": "chain", "estimate": None, "measured": None}
        p["pcs"].append({**p["pcs"][2], "id": "5e6f7a8b9c0d1e2f", "name": "PC 4"})
        serving, standby = self.render_state(p)["pool-maps"]["innerHTML"].split(">Standby<")
        self.assertIn(">Server 2<", serving.split("Pool A")[0])
        names = re.findall(r'wk-name">([^<]+)<', standby)
        self.assertEqual(names, ["PC 3", "PC 4"])
        self.assertNotIn("Not in the PC list", standby)

    def test_a_standby_member_is_never_a_stage(self):
        """PC 3 joined, the pool serves on Server 1 and Server 2, and GET /pool lists PC 3 on standby."""
        p = pool_state()
        els = self.run_page(f"renderPoolState({json.dumps(p)}); renderPool({json.dumps(metrics(two_pc()))});"
                            f"showPc({json.dumps(PC3)});")
        card, standby = els["pool-maps"]["innerHTML"].split(">Standby<")
        self.assertNotIn("PC 3", card + els["pool-legend"]["innerHTML"] + els["pool-body"]["innerHTML"])
        self.assertIn("Server 2 · layers 26–47", els["pool-legend"]["innerHTML"])
        self.assertIn("PC 3", standby)
        self.assertIn("Joined, not in a pool, holds no layers", standby)
        self.assertIn("On standby, holds no layers", els["pc-panel"]["innerHTML"])

    def test_drafts_are_marked_and_what_serves_comes_first(self):
        """No saved pool is applied: a "Serving now" card for GET pool's serving comes first, and each saved pool reads
        as a draft, with its own line while it has no estimate.  The Estimator still starts from what serves."""
        p = pool_state()
        p["pools"] = [{**p["pools"][0], "name": "Pool B", "cuts": [24], "applied": False},
                      {**p["pools"][0], "name": "Pool C", "pcs": [S1], "cuts": [], "applied": False,
                       "estimate": estimate(ok=False, why="needs test", **{k: None for k in SEEN})}]
        p["serving"] = {"model": "Model A", "pcs": [S1, S2], "cuts": [30], "path": "chain", "estimate": estimate(),
                        "measured": None}
        els = self.render_state(p, "showPoolPage('estimator');")
        cards = els["pool-maps"]["innerHTML"].split('<div class="st-card wk-card" data-pool=')[1:]
        self.assertEqual([re.search(r'card-title">([^<]+)<', c).group(1) for c in cards], ["Serving now", "Pool B", "Pool C"])
        self.assertNotIn("Draft, not applied", cards[0])
        self.assertIn("38.8 to 53.5 tok/s", cards[0])
        self.assertIn("Draft, not applied", cards[1])
        self.assertIn("No estimate yet. A draft's estimate is worked out while no request is being served.", cards[1])
        self.assertIn("No estimate: something it needs has not been measured yet.", cards[2])
        self.assertIn('data-cut="0" value="30"', els["pool-est-form"]["innerHTML"])
        p["pools"][0]["applied"] = True
        cards = self.render_state(p)["pool-maps"]["innerHTML"]
        self.assertNotIn("Serving now", cards)

    def test_nothing_reads_as_serving_while_the_engines_are_down(self):
        """While an apply has stopped the engines and after "down", GET pool's serving and applied still name the old
        layout: its card is named or marked as not serving, the details panel says so, and Apply does not call it
        serving.  While the apply only waits for requests, the old layout still serves.  A "down" that comes with no
        other change draws the cards again."""
        down = {**NO_APPLY, "result": "down", "line": "Nothing serves now.", "at": 1764201600}
        stopping = {**NO_APPLY, "running": True, "pool": "Pool B", "step": "stopping", "done": 1, "steps": 4, "step_s": 2}
        waiting = {**stopping, "step": "waiting", "done": 0}
        seen = []
        for apply in (down, stopping, waiting):
            saved, mirror = pool_state(), pool_state()
            mirror["pools"] = []
            mirror["serving"] = {"model": "Model A", "pcs": [S1, S2], "cuts": [30], "path": "chain", "estimate": None,
                                 "measured": None}
            for p in (saved, mirror):
                p["apply"] = apply
                els = self.layout(f"showPc({json.dumps(S1)}); poolLayout.selected = 0; openApply();", p)
                seen.append([els["pool-maps"]["innerHTML"].split("</span>")[0].split(">")[-1],
                             "Not serving now: see the line above" in els["pool-maps"]["innerHTML"],
                             els["pc-panel"]["innerHTML"].split('<p class="muted">')[1].split("</p>")[0],
                             els["pool-lay-note"]["innerHTML"]])
        busy = "An apply is running. Try again when it ends."
        self.assertEqual(seen, [
            ["Pool A", True, "Head of Pool A · layers 0–29 (not serving now)", ""],
            ["Not serving now", False, "Head of Not serving now · layers 0–29", "Add a pool with New pool."],
            ["Pool A", True, "Head of Pool A · layers 0–29 (not serving now)", busy],
            ["Not serving now", False, "Head of Not serving now · layers 0–29", busy],
            ["Pool A", False, "Head of Pool A · layers 0–29", busy],
            ["Serving now", False, "Head of Serving now · layers 0–29", busy]])
        after = {**pool_state(), "apply": down}
        els = self.run_page(f"""let body = {json.dumps(json.dumps(pool_state()))};
            globalThis.fetch = async () => ({{ok: true, text: async () => body}});
            await loadPoolState(); body = {json.dumps(json.dumps(after))}; poolAskedAt = 0; await loadPoolState();""")
        self.assertIn("Not serving now: see the line above", els["pool-maps"]["innerHTML"])

    def test_the_new_cut_does_not_read_as_serving_while_main_starts(self):
        """GET /pool's serving holds the new cut once Main PC starts on it; the apply still runs, so it reads as not
        serving."""
        p = apply_state()
        p["serving"]["cuts"] = [32]
        p["apply"] = {**NO_APPLY, "running": True, "pool": "Pool C", "step": "main", "done": 3, "steps": 4, "step_s": 9}
        cards = self.render_state(p)["pool-maps"]["innerHTML"]
        self.assertEqual(re.search(r'card-title">([^<]+)<', cards).group(1), "Not serving now")

    def test_the_overview_says_what_the_agents_say_of_the_workers(self):
        """A worker known gone: the card no longer reads "Serving now" (a saved pool is marked "Not serving now") and
        shows the server's line, escaped; an agent that does not answer: "Serving now" stays, with the server's
        warning; an agent of an older build: "Serving now" and no line.  While an apply's line says nothing serves, the
        worker line is left out."""
        gone = "No worker runs on Server <2>, so requests are not answered until the pool is started again: start it."
        silent = "No answer from Server <2>: the pool may not be serving."
        seen = []
        for state, line, apply in (("gone", gone, NO_APPLY), ("silent", silent, NO_APPLY), ("unknown", None, NO_APPLY),
                                   ("gone", gone, {**NO_APPLY, "result": "down", "line": "Nothing serves now."})):
            mirror, saved = apply_state(), pool_state()
            for p in (mirror, saved):
                p["serving"] = {**apply_state()["serving"], "workers": {S2: state}, "line": line}
                p["apply"] = apply
            cards = [self.render_state(p)["pool-maps"]["innerHTML"].split('<div class="st-card wk-card" data-pool=')[1]
                     for p in (mirror, saved)]
            seen.append([re.search(r'card-title">([^<]+)<', cards[0]).group(1), *[re.findall(r'pool-ex">([^<]+)<', c) for c in cards],
                         [re.findall(r'<p class="pool-est-note">([^<]*)</p>', c) for c in cards]])
        self.assertEqual(seen, [
            ["Not serving now", [], ["Not serving now"], [[esc(gone)], [esc(gone)]]],
            ["Serving now", [], [], [[esc(silent)], [esc(silent)]]],
            ["Serving now", [], [], [[], []]],
            ["Not serving now", [], ["Not serving now: see the line above"], [[], []]]])

    def test_a_draft_that_can_never_be_applied_says_so_on_its_card(self):
        """A ring and a draft headed by another PC than this one say why in the Layout page's words; a draft that can
        be applied and the pool that serves say nothing of it."""
        ring, head = apply_state(), apply_state()
        ring["pools"][0].update(name="Pool C", pcs=[S1, S2, PC3], cuts=[16, 32], path="ring")
        head["pools"][0].update(name="Pool D", pcs=[S2, PC3])
        drawn = [self.render_state(p)["pool-maps"]["innerHTML"].split('<div class="st-card wk-card" data-pool=')[1:]
                 for p in (apply_state(), ring, head)]
        cards = drawn[0] + drawn[1][1:] + drawn[2][1:]
        never = ("can be saved but never applied", "A ring can never be applied.")
        self.assertEqual([[w in c for w in never] for c in cards], [[False, False], [False, False], [False, True], [True, False]])
        self.assertIn("This pool can be saved but never applied: its first PC must be Server 1, which holds the first layers.", cards[3])
        self.assertIn("Pool D", cards[3])
        self.assertIn("Ring preview: the estimate is for a ring, which the engine does not have yet. A ring can never be applied.", cards[2])

    def test_the_details_panel_says_what_serves_before_a_draft(self):
        """Screenshot 57's state: a draft Pool A of Server 1 alone, Server 2 on its standby, and Server 1 and Server 2
        serving at cut 30.  The panel says what serves first and names the draft after it."""
        p = pool_state()
        p["pools"] = [{**p["pools"][0], "pcs": [S1], "cuts": [], "applied": False}]
        p["standby"] = [S2, PC3]
        p["serving"] = {"model": "Model A", "pcs": [S1, S2], "cuts": [30], "path": "chain", "estimate": None, "measured": None}

        def panel(pc: str) -> str:
            return self.render_state(p, f"showPc({json.dumps(pc)});")["pc-panel"]["innerHTML"]
        self.assertIn('<p class="muted">Stage of Serving now · layers 30–47</p>', panel(S2))
        self.assertIn('<p class="muted">Head of Serving now · layers 0–29. Head of Pool A · layers 0–47 (draft, not applied)</p>',
                      panel(S1))
        self.assertIn('<p class="muted">On standby, holds no layers</p>', panel(PC3))

    def test_the_estimator_opens_on_the_serving_pool(self):
        """The serving pool's PCs ticked with the serving cut, a standby member's row there and not ticked."""
        els = self.what_if("")
        form = els["pool-est-form"]["innerHTML"]
        picks = {re.search(r"<b>([^<]+)</b>", x).group(1): " checked" in x.split("<span")[0]
                 for x in form.split('<label class="pool-pick"')[1:]}
        self.assertEqual(picks, {"Server 1": True, "Server 2": True, "PC 3": False})
        self.assertIn('data-cut="0" value="30"', form)
        self.assertEqual(form.count("data-cut="), 1)

    def test_a_relayed_link_is_dashed_and_carries_its_ping(self):
        p = pool_state()
        p["pools"][0]["pcs"] = [S2, PC3]
        p["pcs"][2]["name"] = "<s>pc</s>"
        p["standby"] = [S1]
        p["protection"] = ["invite", "tls", "relay", "api_key"]
        svg = self.map_svg(p)
        self.assertIn('class="pool-map-data pool-map-relay"', svg)
        self.assertIn('marker-end="url(#pool-arrow-relay)"', svg)
        self.assertIn(">19.2 ms<", svg.split('class="pool-map-pill n"')[1])
        self.assertNotIn("<s>", svg)
        self.assertIn("&lt;s&gt;pc&lt;/s&gt;", svg)
        cards = self.render_state(p)["pool-maps"]["innerHTML"]
        self.assertIn("3 PCs approved · 1 encrypted link · the relay only passes encrypted data on · requests need an API key", cards)
        self.assertIn("Was relayed, now direct", cards)
        p["links"][1]["mbit"] = [934, None]
        els = self.render_state(p, f"showPc({json.dumps(S2)});")
        for html in (els["pool-maps"]["innerHTML"], els["pool-links"]["innerHTML"], els["pc-panel"]["innerHTML"]):
            self.assertIn("19.2 ms · not measured / 934 Mbit/s", html)
            self.assertNotIn("null", html)

    def test_the_approved_count_on_a_card_with_one_and_two_pcs_approved(self):
        p = apply_state()
        p["protection"] = ["invite"]
        p["pcs"][2]["approved"] = False
        self.assertIn("2 PCs approved", self.render_state(p)["pool-maps"]["innerHTML"])
        p["pcs"][1]["approved"] = False
        self.assertIn("1 PC approved", self.render_state(p)["pool-maps"]["innerHTML"])

    def test_a_comparison_names_the_card_of_the_layout_it_benchmarks(self):
        """The applied pool's card takes the name of the comparison's layout while that layout is benchmarked, and its
        own name otherwise."""
        p = apply_state()
        p["pools"] = [{**p["serving"], "name": "Pool A", "applied": True}]
        running = {**NO_BENCH, "running": True, "kind": "compare", "pool": "PC 3, cut at 20", "step": "bench", "layout": 1,
                   "layouts": 2, "request": 3, "requests": 12, "seconds": 40}
        for bench, name in ((running, "PC 3, cut at 20"), ({**running, "step": "apply"}, "Pool A"), (dict(NO_BENCH), "Pool A")):
            with self.subTest(step=bench["step"]):
                cards = self.render_state({**p, "bench": bench})["pool-maps"]["innerHTML"]
                self.assertEqual(re.findall(r'<span class="card-title">(.*?)</span>', cards)[0], name)

    def test_three_pcs_as_a_ring_draw_three_links_and_as_a_chain_two(self):
        p = pool_state()
        p["pools"][0]["pcs"] = [S1, S2, PC3]
        p["pools"][0]["cuts"] = [20, 34]
        chain, ring = self.map_svg(p, "chain"), self.map_svg(p, "ring")
        self.assertEqual(chain.count('class="pool-map-data'), 2)
        self.assertEqual(ring.count('class="pool-map-data'), 3)
        self.assertNotIn("marker-start", ring)
        self.assertEqual(ring.count(">Needs test<"), 1)
        self.assertIn(">Stage · 34–47<", ring)
        p["pools"][0]["path"] = "loop"
        cards = self.render_state(p)["pool-maps"]["innerHTML"]
        self.assertIn('data-path="ring"', cards)
        self.assertIn("Ring (preview)", cards)
        self.assertIn('data-path="chain" aria-checked="true"', cards)

    def test_an_unapproved_pc_sits_outside_with_no_link(self):
        p = pool_state()
        p["pcs"][2]["approved"] = False
        p["pools"][0]["pcs"] = [S1, PC3, S2, "ffffffffffffffff"]
        svg = self.map_svg(p)
        self.assertIn(">Unknown PC<", svg)
        self.assertNotIn("ffffffffffffffff", svg)
        self.assertEqual(svg.count('class="pool-map-data'), 1)
        self.assertEqual(svg.count('class="pool-map-ctl"'), 2)
        self.assertIn(">0.4 ms<", svg)
        self.assertIn(">Stage · 30–47<", svg)
        wait = svg.split('<g class="pool-map-wait">')[1]
        self.assertIn(">PC 3<", wait)
        self.assertIn(">Not approved yet<", wait)
        self.assertEqual([svg.count(t) for t in (">Not approved yet<", ">Not in the PC list<", "Unknown PC is not in the PC list")], [1, 1, 1])
        top, height = numbers(re.search(r'<rect class="pool-map-out"[^>]*>', svg).group(0), "y", "height")
        self.assertGreater(numbers(re.search(r'<rect class="pool-map-box"[^>]*>', wait).group(0), "y")[0], top + height)
        self.assertIn("Not approved yet", self.render_state(p, f"showPc({json.dumps(PC3)});")["pc-panel"]["innerHTML"])
        self.assertIn("Stage of Pool A · layers 30–47", self.render_state(p, f"showPc({json.dumps(S2)});")["pc-panel"]["innerHTML"])
        p["pools"][0]["pcs"] = [S1, S2]
        self.assertIn("Waiting for approval", self.render_state(p)["pool-maps"]["innerHTML"])

    def test_eight_pcs_fit_and_a_ninth_falls_back_to_the_list(self):
        svg = self.map_svg(chain_state(8))
        x0, y0, width, height = map(float, re.search(r'viewBox="([^"]+)"', svg).group(1).split())
        boxes = re.findall(r'<rect class="pool-map-box"[^>]*>', svg)
        self.assertEqual(len(boxes), 9)
        for box in boxes:
            x, y, w, h = numbers(box, "x", "y", "width", "height")
            self.assertTrue(x0 <= x and x + w <= x0 + width and y0 <= y and y + h <= y0 + height, box)
        self.assertEqual(svg.count('class="pool-map-data'), 7)
        self.assertNotIn("pool-lock", svg)
        self.assertIn(">Head<", svg)
        self.assertNotIn("Stage ·", svg)
        p = chain_state(9)
        self.assertEqual(self.map_svg(p), "")
        cards = self.render_state(p)["pool-maps"]["innerHTML"]
        self.assertNotIn("<svg", cards)
        self.assertEqual([f"PC {k} to PC {k + 1}" in cards for k in range(1, 9)], [True] * 8)

    def figures(self, est, seen) -> str:
        p = pool_state()
        p["pools"][0].update(estimate=est, measured=seen)
        return self.render_state(p)["pool-maps"]["innerHTML"].split(">Standby<")[0]

    def test_a_pool_card_shows_the_estimate_beside_what_it_measured(self):
        card = self.figures(estimate(), SEEN)
        e, m = '<span class="pool-trust e">Estimated</span>', '<span class="pool-trust m">Measured</span>'
        for name, est, seen in (("Prose", "38.8 to 53.5 tok/s", "46.2 tok/s"), ("Code", "70.0 tok/s", "71.7 tok/s"),
                                ("First token", "0.49 s", "0.47 s"), ("4K prompt", "3.2 s", "3.1 s"),
                                ("30K prompt", "61.0 to 84.0 s", "66.0 s")):
            cells = row(card, name).split("<td")
            self.assertIn(f"{est} {e}", cells[2])
            self.assertIn(f"{seen} {m}", cells[3])
        self.assertNotIn("None yet", card)
        self.assertNotIn("No estimate", card)
        self.assertNotIn("pool-figures", self.figures(None, None))
        self.assertIn('class="num">0.49 s ', row(self.figures(estimate(first_token_s=[0.491, 0.494]), SEEN), "First token"))

    def test_what_was_not_measured_reads_plainly(self):
        card = self.figures(estimate(), None)
        self.assertEqual(card.count('<span class="muted">None yet</span>'), 5)
        self.assertIn('<th class="num">While serving</th>', card)
        self.assertNotIn(">0.0 tok/s", card)
        card = self.figures(estimate(), {**SEEN, "code_tok_s": None})
        self.assertIn('<span class="muted">None yet</span>', row(card, "Code"))
        self.assertEqual(card.count("None yet"), 1)
        unfit = estimate(ok=False, why="cuts do not match the PCs", **{k: None for k in SEEN})
        card = self.figures(unfit, SEEN)
        self.assertEqual(card.count('<span class="muted">No estimate</span>'), 5)
        self.assertNotIn("Needs test", card)
        self.assertIn("No estimate: cuts do not match the PCs", card)
        waiting = "No estimate yet. Press Benchmark, or keep this page open while the pool serves requests."
        for est, seen, line in ((estimate(ok=False, why="needs test", **{k: None for k in SEEN}), None, waiting),
                                (None, None, waiting),
                                (None, {k: None for k in SEEN}, waiting),
                                (unfit, None, "No estimate: cuts do not match the PCs")):
            card = self.figures(est, seen)
            self.assertNotIn("pool-figures", card)
            self.assertIn(line, card)
            self.assertNotIn("Needs test", card)
            for bad in ("undefined", "null", "NaN"):
                self.assertNotIn(bad, card)

    def test_an_untested_link_asks_for_a_test_before_an_estimate(self):
        waiting = estimate(ok=False, why="needs test", **{k: None for k in SEEN})
        p = pool_state()
        p["pools"][0].update(pcs=[S1, PC3], estimate=waiting, measured={**SEEN, "code_tok_s": None})
        card = self.render_state(p)["pool-maps"]["innerHTML"].split(">Standby<")[0]
        self.assertIn("No estimate yet. Press Test links first.", card)
        self.assertNotIn("Press Benchmark", card)
        self.assertIn("No estimate yet. Press Benchmark", self.figures(waiting, None))
        p["pools"][0].update(pcs=[S1, S2, PC3], cuts=[20, 36])
        ring = self.run_page(f"const p = {json.dumps(p)}; els.ring = {{innerHTML: poolDrawHtml(p, p.pools[0], 'ring')}};")
        self.assertNotIn("Press Benchmark", ring["ring"]["innerHTML"])

    def test_a_serving_pool_of_three_says_it_is_not_measured(self):
        """Three PCs serve and nothing is measured: the card says why instead of asking to keep the page open.  The
        same three PCs as a draft wait as drafts do."""
        waiting = estimate(ok=False, why="needs test", **{k: None for k in SEEN})
        p = pool_state()
        p["links"].append({**p["links"][0], "a": S1, "b": PC3})
        p["pools"][0].update(pcs=[S1, S2, PC3], cuts=[20, 36], estimate=waiting)
        line = "No estimate yet. This build does not measure a pool of three or more PCs while it serves, so it cannot work one out."
        self.assertIn(line, self.render_state(p)["pool-maps"]["innerHTML"])
        p["pools"][0]["estimate"] = None
        self.assertIn(line, self.render_state(p)["pool-maps"]["innerHTML"])
        p["pools"][0]["estimate"] = waiting
        p["pcs"][2]["approved"] = False
        self.assertIn(line, self.render_state(p)["pool-maps"]["innerHTML"])
        p["serving"] = {"model": "Model A", "pcs": [S1, S2], "cuts": [30], "path": "chain", "estimate": None, "measured": None}
        self.assertNotIn(line, self.render_state(p)["pool-maps"]["innerHTML"])
        p["serving"]["pcs"] = [S1, S2, PC3]
        self.assertIn(line, self.render_state(p)["pool-maps"]["innerHTML"])
        del p["serving"]
        p["pcs"][2]["approved"] = True
        p["pools"][0]["applied"] = False
        cards = self.render_state(p)["pool-maps"]["innerHTML"]
        self.assertNotIn(line, cards)
        self.assertIn("No estimate: something it needs has not been measured yet.", cards)

    def test_what_an_estimate_assumed_is_said_in_words(self):
        card = self.figures(estimate(assumed=["long prompts", "<b>new word"]), SEEN)
        items = card.split('<ul class="pool-list">')[1].split("</ul>")[0]
        self.assertEqual(items.count("<li>"), 2)
        self.assertIn("Prompts past 15K tokens were not measured, so the 30K prompt may read about 9% low.", items)
        self.assertIn("<li>&lt;b&gt;new word</li>", items)
        self.assertNotIn("<b>", card)
        card = self.figures(estimate(ok=False, why="<i>slow", **{k: None for k in SEEN}), None)
        self.assertIn("No estimate: &lt;i&gt;slow", card)
        self.assertNotIn("<i>", card)
        card = self.figures(estimate(ok=False, why=f"{S2}'s RAM cannot hold the experts", **{k: None for k in SEEN}), None)
        self.assertIn("No estimate: Server 2&#39;s RAM cannot hold the experts", card)

    def what_if(self, after: str) -> dict:
        return self.render_state(pool_state(), "showPoolPage('estimator'); $('pool-est-form').querySelector = () => ({focus() {}});\n"
                                 "const add = {target: {closest: (q) => (q === '[data-add]' ? {} : null)}};\n" + after)

    def test_the_estimator_sends_the_form_as_one_request(self):
        els = self.what_if(f"""els.first = {{innerHTML: whatIfBody(poolWhat, poolState)}};
            whatIfClick(add); els.form = {{innerHTML: $('pool-est-form').innerHTML}};
            poolWhat.pcs.at(-1).on = false; drawWhatIf(); els.off = {{innerHTML: $('pool-est-form').innerHTML}};
            poolWhat.pcs.at(-1).on = true; drawWhatIf();
            Object.assign(poolWhat.pcs.at(-1), {{gpu: ' RTX 5070 ', vram: '12', ram: '31.5'}});
            poolWhat.cuts = ['20', '36'];
            poolWhat.links['{S1} new-1'] = {{ping: '20', ab: '300', ba: '280', kind: 'relayed'}};
            poolWhat.links['{S2} new-1'] = {{ping: '0.5', ab: '900', ba: '900', kind: 'lan'}};
            els.made = {{innerHTML: whatIfBody(poolWhat, poolState)}};
            poolWhat.links['{S1} {S2}'] = {{ping: '30', ab: '50', ba: '60', kind: 'direct'}};
            els.typed = {{innerHTML: whatIfBody(poolWhat, poolState).links.map((l) => l.a + ' ' + l.b)}};""")
        self.assertEqual(els["first"]["innerHTML"], {"new": [], "links": [], "rows": [{"pcs": [S1, S2], "cuts": [30]},
                                                                                     {"pcs": [S1]}, {"pcs": [S2]}]})
        form = els["form"]["innerHTML"]
        self.assertIn("PC A", form)
        self.assertEqual(form.count("Last test"), 1)
        self.assertEqual(form.count("Typed in"), 2)
        self.assertIn("16", form.split("data-cut=\"0\"")[1][:20])
        self.assertEqual(els["off"]["innerHTML"].count('data-made="new-1" value="" disabled'), 3)
        made = els["made"]["innerHTML"]
        self.assertEqual(made["new"], [{"id": "new-1", "gpu": "RTX 5070", "vram_mib": 12288, "ram_mib": 32256}])
        self.assertEqual(made["links"], [{"a": S1, "b": "new-1", "ping_ms": 20, "mbit": [300, 280], "kind": "relayed"},
                                         {"a": S2, "b": "new-1", "ping_ms": 0.5, "mbit": [900, 900], "kind": "lan"}])
        self.assertEqual(made["rows"], [{"pcs": [S1, S2, "new-1"], "cuts": [20, 36]}, {"pcs": [S1]}, {"pcs": [S2]}, {"pcs": ["new-1"]}])
        self.assertEqual(els["typed"]["innerHTML"], [f"{S1} {S2}", f"{S1} new-1", f"{S2} new-1"])
        self.assertNotIn(PC3, json.dumps(made))

    def test_a_link_reads_each_way_in_the_forms_order(self):
        els = self.what_if(f"""const [s2, pc3] = ['{S2}', '{PC3}'].map((id) => poolWhat.pcs.find((pc) => pc.id === id));
            els.links = {{innerHTML: [whatIfLink(poolWhat, poolState, s2, pc3), whatIfLink(poolWhat, poolState, pc3, s2)]}};""")
        self.assertEqual(els["links"]["innerHTML"], [{"ping": 19.2, "ab": 290, "ba": 85, "kind": "relayed", "typed": False},
                                                     {"ping": 19.2, "ab": 85, "ba": 290, "kind": "relayed", "typed": False}])

    def test_a_second_press_during_a_call_sends_nothing(self):
        els = self.what_if("let sent = 0, answer; globalThis.fetch = (url, opts) => { sent++; return new Promise((r) => { answer = r; }); };\n"
                           "const first = askWhatIf(); await askWhatIf(); const during = sent;\n"
                           "answer({ok: false, status: 409, json: async () => ({})}); await first;\n"
                           "els.sent = {innerHTML: [during, sent]};")
        self.assertEqual(els["sent"]["innerHTML"], [1, 1])

    def test_the_default_cuts(self):
        p = pool_state()
        els = self.run_page(f"const p = {json.dumps(p)}; els.cuts = {{innerHTML: [0, 1, 2, 3, 4].map((n) => whatIfCuts(p, n))}};")
        self.assertEqual(els["cuts"]["innerHTML"], [[], [], [30], [16, 32], [12, 24, 36]])
        p["pools"][0]["cuts"] = []
        els = self.run_page(f"const p = {json.dumps(p)}; els.cuts = {{innerHTML: whatIfCuts(p, 2)}};")
        self.assertEqual(els["cuts"]["innerHTML"], [24])

    def what_if_html(self, estimates: list, rows: list) -> str:
        names = {S1: "Server 1", S2: "Server 2", "new-1": "PC A"}
        model = {"name": "Model A", "layers": 48}
        call = f"els.out = {{innerHTML: whatIfHtml({json.dumps(estimates)}, {json.dumps({'rows': rows})}, {json.dumps(names)}, {json.dumps(model)})}};"
        return self.run_page(call)["out"]["innerHTML"]

    def test_an_estimate_shows_its_figures_working_and_what_it_rests_on(self):
        none = {k: None for k in SEEN}
        made = estimate(working=[{"part": "gpu", "pc": S1, "ms": 9.31, "source": "measured"},
                                 {"part": "gpu", "pc": "new-1", "ms": 4.12, "source": "assumed", "like": S2},
                                 {"part": "network", "pc": None, "ms": 13.09, "source": "assumed"},
                                 {"part": "drive", "pc": None, "ms": 0.0, "source": "assumed"}],
                        assumed=["same GPU", "typed link", "<b>odd"],
                        untested=["new-1", f"{S1}-new-1", "three or more PCs"])
        full = estimate(ok=False, why=f"{S1}'s RAM cannot hold the experts (56.7 GiB free)", **none)
        needs = estimate(ok=False, why="needs test", **none)
        html = self.what_if_html([made, full, needs], [{"pcs": [S1, "new-1"], "cuts": [30]}, {"pcs": [S1]}, {"pcs": ["new-1"]}])
        for text in ("Server 1 layers 0–29, PC A layers 30–47", ">38.8 to 53.5 tok/s<", ">0.49 s<", ">61.0 to 84.0 s<",
                     "<td>GPU work</td><td>PC A</td>", "Assumed, same GPU as Server 2", "<b>26.5</b>",
                     "<li>PC A has no measured GPU time yet, so it takes it from Server 2 (same GPU).</li>",
                     "A typed-in link stands in for a tested one.", "<li>&lt;b&gt;odd</li>",
                     "Not tested yet: PC A · Server 1 and PC A · three or more PCs.",
                     "<td>Server 1 alone</td><td colspan=\"2\">No estimate: Server 1&#39;s RAM cannot hold the experts (56.7 GiB free)</td>",
                     "<td>PC A alone</td><td colspan=\"2\">No estimate: something it needs has not been measured yet.</td>"):
            self.assertIn(text, html)
        self.assertIn("38.8 to 53.5 tok/s", row(html, "Pooled"))
        self.assertEqual(html.split("pool-outs")[1].split("</div></div>")[0].count("Estimated"), 5)
        self.assertNotIn(S1, html)
        self.assertNotIn("<b>odd", html)
        gaps = estimate(code_tok_s=None, working=[{"part": "network", "pc": None, "ms": None, "source": "assumed"}])
        html = self.what_if_html([gaps], [{"pcs": [S1]}])
        self.assertEqual(html.split("pool-outs")[1].split("</div></div>")[0].count("Estimated"), 4)
        self.assertIn('<td class="num">–</td>', html)

    def test_a_row_that_does_not_fit_shows_its_reason(self):
        why = f"{S2}'s RAM cannot hold the experts"
        html = self.what_if_html([estimate(ok=False, why=why, **{k: None for k in SEEN})], [{"pcs": [S2]}])
        self.assertIn('<p class="pool-cell-main">No estimate: Server 2&#39;s RAM cannot hold the experts</p>', html)
        self.assertIn("Server 2 layers 0–47", html)
        for gone in ("pool-outs", "The working", "Alone and pooled", "tok/s", S2):
            self.assertNotIn(gone, html)

    def test_a_reason_names_each_pc_as_typed(self):
        names = {"new-1": "Ca$'sh", "new-10": "PC J", S1: "Server 1"}
        els = self.run_page(f"els.why = {{innerHTML: whyText('new-10 and new-1 are short of RAM', {json.dumps(names)})}};")
        self.assertEqual(els["why"]["innerHTML"], "No estimate: PC J and Ca$&#39;sh are short of RAM")

    def test_each_failed_estimate_says_why_and_keeps_the_form(self):
        answers = [[409, {"error": {"type": "request_running", "message": "x"}}],
                   [409, {"error": {"type": "estimate_running", "message": "x"}}],
                   [400, {"error": {"message": "send <rows>"}}], [404, {"error": {"message": "no pool data"}}],
                   [404, {"error": {"message": "a made-up <reason>"}}], [500, {}], "down",
                   [200, {"v": 1, "estimates": [estimate(), estimate(), estimate()]}]]
        els = self.what_if(
            f"const answers = {json.dumps(answers)}; const sent = []; const lines = [];\n"
            "globalThis.fetch = async (url, opts) => { sent.push([url, opts.method, opts.body]); const a = answers.shift();\n"
            "  if (a === 'down') throw new TypeError('network');\n"
            "  return {ok: a[0] === 200, status: a[0], json: async () => a[1]}; };\n"
            "const form = $('pool-est-form').innerHTML, w = poolWhat;\n"
            "for (let i = 0; i < 7; i++) { await askWhatIf(); lines.push($('pool-est-note').innerHTML); }\n"
            "els.kept = {innerHTML: [form === $('pool-est-form').innerHTML, w === poolWhat, $('pool-est-go').disabled, $('pool-est-go').textContent]};\n"
            "await askWhatIf(); els.lines = {innerHTML: lines}; els.sent = {innerHTML: sent[0]};")
        self.assertEqual(els["lines"]["innerHTML"], ["The pool is serving a request. Try again when it is idle.",
                                                     "Another estimate is running. Try again in a moment.",
                                                     "The server refused the form: send &lt;rows&gt;",
                                                     "No pool data: the server has no pool to estimate for.",
                                                     "No pool data: a made-up &lt;reason&gt;",
                                                     "The server could not work out an estimate (status 500).",
                                                     "No answer from the server."])
        self.assertEqual(els["kept"]["innerHTML"], [True, True, False, "Estimate"])
        self.assertEqual(els["sent"]["innerHTML"][:2], ["pool/estimate", "POST"])
        self.assertEqual(els["pool-est-note"]["innerHTML"], "")
        self.assertIn("Server 1 layers 0–29, Server 2 layers 30–47", els["pool-est-out"]["innerHTML"])

    def layout(self, after: str, p: dict | None = None) -> dict:
        """The Layout page opened on `p` (pool_state() by default) with timers held and the handles focusable, then
        `after`."""
        return self.render_state(p or pool_state(), "globalThis.setTimeout = () => 0;\n"
                                 "$('pool-lanes').querySelector = () => ({focus() {}}); $('pool-lay-new').focus = () => {};\n"
                                 "showPoolPage('layout');\n" + after)

    def test_the_layout_starts_from_get_pool(self):
        """The saved pool's lane with its head and stage, the standby lane with PC 3, the map, the rows the estimate
        asks for, and a saved PC that is no longer in the PC list left out with a line."""
        els = self.layout("els.ask = {innerHTML: layoutAsk(poolLayout)};")
        lanes = els["pool-lanes"]["innerHTML"]
        pool, standby = lanes.split('data-lane="standby"')
        self.assertFalse(els["pool-page-layout"]["hidden"])
        for text in ('value="Pool A"', "<b>Server 1</b> <span class=\"muted\">· Head</span>", "Layers 0 to <span data-end>29</span>",
                     "<b>Server 2</b> <span class=\"muted\">· Stage</span>", 'data-cut="0:0" value="30"', "<span data-end>47</span>",
                     "Model A · 88 GB · 48 layers", 'aria-label="Move Server 2"', '<span class="pool-hop m" title="0.4 ms · 949 / 952 Mbit/s · Direct, LAN"'):
            self.assertIn(text, pool)
        self.assertNotIn("PC 3", pool)
        self.assertIn("<b>PC 3</b>", standby)
        self.assertIn("Holds no layers", standby)
        self.assertIn('Never tested <span class="pool-trust n">Needs test</span>', standby)
        self.assertIn("Pool A map", els["pool-lay-map"]["innerHTML"])
        self.assertIn("Working out the estimate…", els["pool-lay-est"]["innerHTML"])
        self.assertEqual(els["ask"]["innerHTML"], {"rows": [{"pcs": [S1, S2], "cuts": [30], "path": "chain"},
                                                            {"pcs": [S1, S2], "cuts": "best"}, {"pcs": [S1]}, {"pcs": [S2]}]})
        p = pool_state()
        p["pools"][0]["pcs"] = [S1, "ffffffffffffffff", S2]
        p["pools"][0]["cuts"] = [16, 32]
        els = self.layout("els.pools = {innerHTML: poolLayout.pools};", p)
        self.assertEqual(els["pools"]["innerHTML"], [{"name": "Pool A", "pcs": [S1, S2], "cuts": [24], "path": "chain"}])
        self.assertEqual(els["pool-lay-note"]["innerHTML"], "A PC of the saved layout is no longer in the PC list and was left out.")

    def test_a_card_moves_with_the_keys_and_the_cuts_follow(self):
        """Up from standby to the end of Pool A, left one place, then Server 2 to standby: each move fills the cuts in
        again and says where the PC is.  A full pool takes no more."""
        key = ("const key = (id, k) => layoutKey({key: k, target: {dataset: {grip: id}}, preventDefault() {}});\n"
               "const snap = (x) => ({innerHTML: JSON.parse(JSON.stringify(x))});\n")
        els = self.layout(key + f"""key('{PC3}', 'ArrowUp'); els.up = snap([poolLayout.pools[0].pcs, poolLayout.pools[0].cuts, $('pool-lay-moved').innerHTML]);
            key('{PC3}', 'ArrowLeft'); els.left = snap([poolLayout.pools[0].pcs, $('pool-lay-moved').innerHTML]);
            key('{S2}', 'ArrowDown'); els.down = snap([poolLayout.pools[0].pcs, poolLayout.pools[0].cuts, $('pool-lay-moved').innerHTML]);
            key('{S2}', 'ArrowDown'); key('{S1}', 'ArrowLeft'); els.same = snap([poolLayout.pools[0].pcs, $('pool-lay-moved').innerHTML]);""")
        self.assertEqual(els["up"]["innerHTML"], [[S1, S2, PC3], [16, 32], "PC 3 is now in Pool A, place 3 of 3."])
        self.assertEqual(els["left"]["innerHTML"], [[S1, PC3, S2], "PC 3 is now in Pool A, place 2 of 3."])
        self.assertEqual(els["down"]["innerHTML"], [[S1, PC3], [30], "Server 2 is now on standby."])
        self.assertEqual(els["same"]["innerHTML"], [[S1, PC3], "Server 2 is now on standby."])
        p = chain_state(8)
        p["pcs"].append({**p["pcs"][0], "id": "ffff000000000009", "name": "PC 9"})
        els = self.layout("els.moved = {innerHTML: moveLayoutPc('ffff000000000009', 0)};", p)
        self.assertEqual((els["moved"]["innerHTML"], els["pool-lay-note"]["innerHTML"]), (False, "A pool holds at most 8 PCs."))

    def test_the_layout_estimate_beside_the_planners_best_and_the_best_pc_alone(self):
        """One call answers the layout, the best row (moved to cut 32, at the near-cut limit) and each PC alone; the
        figures sit in three columns and the best layout can be copied into the draft, which applies nothing."""
        none = {k: None for k in SEEN}
        best = estimate(prose_tok_s=[40.0, 55.0], layout={"pcs": [S1, S2], "cuts": [32]}, assumed=["near cut"])
        answer = {"v": 1, "estimates": [estimate(assumed=["cut"]), best, estimate(prose_tok_s=[46.0, 46.0]),
                                        estimate(ok=False, why=f"{S2}'s RAM cannot hold the experts", **none)]}
        els = self.layout(f"""const sent = []; globalThis.fetch = async (url, opts) => {{ sent.push([url, JSON.parse(opts.body)]); return {{ok: true, status: 200, json: async () => ({json.dumps(answer)})}}; }};
            await askLayoutEstimate(poolLayout); els.est = {{innerHTML: $('pool-lay-est').innerHTML, best: $('pool-lay-best').disabled}};
            useLayoutBest(); els.used = {{innerHTML: poolLayout.pools[0], sent: sent, wait: $('pool-lay-est').innerHTML}};""")
        html = els["est"]["innerHTML"]
        for text in ("Pool A estimates", "<th class=\"num\">This layout</th><th class=\"num\">Planner's best</th></tr>",
                     "Planner's best: Server 1 layers 0–31, Server 2 layers 32–47.",
                     "The planner searched only within 3 layers of the cut the main was measured with. A wider search was not tried.",
                     "Best PC alone: Server 1.", "A PC holds a different number of layers than it was measured with.",
                     "Alone and pooled", "No estimate: Server 2&#39;s RAM cannot hold the experts"):
            self.assertIn(text, html)
        cells = row(html, "Prose").split("<td")
        self.assertIn("38.8 to 53.5 tok/s", cells[2])
        self.assertIn("40.0 to 55.0 tok/s", cells[3])
        self.assertEqual(len(cells), 4)
        self.assertNotIn(S2, html)
        self.assertFalse(els["est"]["best"])
        used = els["used"]["innerHTML"]
        self.assertEqual((used["pcs"], used["cuts"]), ([S1, S2], [32]))
        self.assertEqual(els["used"]["sent"], [["pool/estimate", {"rows": [{"pcs": [S1, S2], "cuts": [30], "path": "chain"},
                                                                     {"pcs": [S1, S2], "cuts": "best"}, {"pcs": [S1]}, {"pcs": [S2]}]}]])
        self.assertIn("pool-lay-wait", els["used"]["wait"])

    def test_the_best_button_says_when_the_draft_is_the_planners_best(self):
        same = estimate(layout={"pcs": [S1, S2], "cuts": [30]})
        els = self.layout(f"""globalThis.fetch = async () => ({{ok: true, status: 200, json: async () => ({{v: 1, estimates: {json.dumps([estimate(), same, estimate(), estimate()])}}})}});
            await askLayoutEstimate(poolLayout); els.b = {{textContent: $('pool-lay-best').textContent, disabled: $('pool-lay-best').disabled}};""")
        self.assertEqual((els["b"]["textContent"], els["b"]["disabled"]), ("Planner's best in use", True))

    def test_each_case_without_an_estimate_says_why(self):
        """An empty pool, a pool of a PC waiting for approval, cuts that do not rise, a head that is not this PC, a
        ring, and a busy pool (the last answer kept and asked again later)."""
        reason = "els[name] = {innerHTML: $('pool-lay-est').innerHTML + $('pool-lay-note').innerHTML};\n"
        p = pool_state()
        p["pcs"][2]["approved"] = False
        p["pools"].append({"name": "Pool B", "model": "Model A", "pcs": [PC3], "cuts": [], "path": "chain", "applied": False})
        p["standby"] = []
        els = self.layout(f"""let name;
            newLayoutPool(); name = 'empty'; {reason}
            await saveLayout(); name = 'save'; {reason}
            poolLayout.selected = 1; askLayoutSoon(); name = 'waiting'; {reason}
            poolLayout.selected = 0; poolLayout.pools[0].cuts = [50]; askLayoutSoon(); name = 'cuts'; {reason}
            moveLayoutPc('{S1}', 'standby'); askLayoutSoon(); name = 'head'; {reason}""", p)
        self.assertIn("Drag a PC onto this pool.", els["empty"]["innerHTML"])
        self.assertIn("Pool C has no PCs: add one or remove it.", els["save"]["innerHTML"])
        self.assertIn("No PC of this pool is approved yet, so it has no estimate.", els["waiting"]["innerHTML"])
        self.assertIn("PC 3 waits for approval and holds no layers.", els["waiting"]["innerHTML"])
        self.assertIn("Each start must be higher than the one before and at most 47.", els["cuts"]["innerHTML"])
        self.assertIn("This pool can be saved but never applied: its first PC must be Server 1, which holds the first layers.",
                      els["head"]["innerHTML"])
        p = pool_state()
        p["links"].append({**p["links"][0], "a": S1, "b": PC3})
        p["pools"][0].update(pcs=[S1, S2, PC3], cuts=[20, 36], path="ring")
        answers = [[200, {"v": 1, "estimates": [estimate()] * 5}], [409, {"error": {"type": "request_running"}}],
                   [409, {"error": {"type": "estimate_running"}}]]
        els = self.layout(f"""let retry = 0; globalThis.setTimeout = () => {{ retry++; return 0; }};
            const answers = {json.dumps(answers)}; globalThis.fetch = async () => {{ const a = answers.shift(); return {{ok: a[0] === 200, status: a[0], json: async () => a[1]}}; }};
            await askLayoutEstimate(poolLayout); askLayoutSoon(); const before = retry; await askLayoutEstimate(poolLayout);
            els.busy = {{innerHTML: $('pool-lay-est').innerHTML, retry: retry - before, map: $('pool-lay-map').innerHTML}};
            await askLayoutEstimate(poolLayout); els.other = {{innerHTML: $('pool-lay-est').innerHTML}};""", p)
        busy = els["busy"]["innerHTML"]
        self.assertIn("Ring preview: the estimate is for a ring, which the engine does not have yet. A ring can never be applied.", busy)
        self.assertIn("The pool is serving a request. Try again when it is idle.", busy)
        self.assertIn("Another estimate is running. Try again in a moment.", els["other"]["innerHTML"])
        self.assertIn("38.8 to 53.5 tok/s", busy)
        self.assertEqual(els["busy"]["retry"], 1)
        self.assertIn('data-path="ring" aria-checked="true"', els["busy"]["map"])

    def test_an_answer_for_an_older_layout_stays_greyed_after_a_failed_call(self):
        """The cut changes after an answer and the next call fails: the old answer stays greyed and Use planner's best
        stays off, so it cannot undo the change.  A failed call for the same layout keeps the answer as current."""
        best = estimate(layout={"pcs": [S1, S2], "cuts": [32]})
        answers = [[200, {"v": 1, "estimates": [estimate(), best, estimate(), estimate()]}], [500, {}], [500, {}]]
        els = self.layout(f"""const answers = {json.dumps(answers)}; globalThis.fetch = async () => {{ const a = answers.shift(); return {{ok: a[0] === 200, status: a[0], json: async () => a[1]}}; }};
            await askLayoutEstimate(poolLayout); await askLayoutEstimate(poolLayout);
            els.same = {{innerHTML: $('pool-lay-est').innerHTML, best: $('pool-lay-best').disabled}};
            poolLayout.pools[0].cuts = [26]; askLayoutSoon(); await askLayoutEstimate(poolLayout);
            els.older = {{innerHTML: $('pool-lay-est').innerHTML, best: $('pool-lay-best').disabled}};""")
        self.assertNotIn("pool-lay-wait", els["same"]["innerHTML"])
        self.assertFalse(els["same"]["best"])
        self.assertIn("pool-lay-wait", els["older"]["innerHTML"])
        self.assertIn("The server could not work out an estimate (status 500).", els["older"]["innerHTML"])
        self.assertTrue(els["older"]["best"])

    def test_the_layout_asks_again_when_the_servers_estimates_change(self):
        """On a real run on two PCs the Layout's 30K figure (17.0 s) was asked between two long prompts at another cut
        and kept, while the server's estimate of the same draft moved on to 17.31 s.  An answer with the same
        estimates asks nothing; one whose estimates changed asks the Layout's estimate again."""
        p = pool_state()
        changed = pool_state()
        changed["pools"][0]["estimate"] = estimate(prompt_30k_s=[17.31, 17.31])
        els = self.layout(f"""const n = [poolLayout.n]; renderPoolState({json.dumps(p)}); n.push(poolLayout.n);
            renderPoolState({json.dumps(changed)}); n.push(poolLayout.n, poolLayout.est.waiting); els.n = {{innerHTML: n}};""", p)
        self.assertEqual(els["n"]["innerHTML"], [1, 1, 2, True])

    def test_a_failed_first_call_says_why_and_waits_no_longer(self):
        """The first call fails: its line shows and "Working out the estimate…" goes."""
        els = self.layout("globalThis.fetch = async () => ({ok: false, status: 500, json: async () => ({})}); await askLayoutEstimate(poolLayout);")
        html = els["pool-lay-est"]["innerHTML"]
        self.assertIn("The server could not work out an estimate (status 500).", html)
        self.assertNotIn("Working out the estimate", html)

    def test_a_ring_of_two_is_sent_and_saved_as_a_chain(self):
        """A ring of three loses PC 3 to standby: with no switch shown for two PCs, the estimate and the save use the
        chain.  Use planner's best puts the chain it searched back."""
        p = pool_state()
        p["pools"][0].update(pcs=[S1, S2, PC3], cuts=[20, 36], path="ring")
        best = estimate(layout={"pcs": [S1, S2, PC3], "cuts": [18, 34]})
        answer = {"v": 1, "estimates": [estimate(), best, estimate(), estimate(), estimate()]}
        els = self.layout(f"""const sent = []; globalThis.fetch = async (url, opts) => {{ sent.push(JSON.parse(opts.body)); return {{ok: true, status: 200, json: async () => ({json.dumps(answer)})}}; }};
            els.three = {{innerHTML: layoutAsk(poolLayout).rows[0].path}};
            await askLayoutEstimate(poolLayout); useLayoutBest(); els.best = {{innerHTML: poolLayout.pools[0].path}};
            poolLayout.pools[0].path = 'ring'; moveLayoutPc('{PC3}', 'standby');
            els.two = {{innerHTML: layoutAsk(poolLayout).rows[0].path}}; await saveLayout(); els.saved = {{innerHTML: sent.at(-1).pools[0].path}};""", p)
        self.assertEqual([els[k]["innerHTML"] for k in ("three", "best", "two", "saved")], ["ring", "chain", "chain", "chain"])

    def test_cuts_follow_an_approval_that_changed(self):
        """PC 3 waits for approval in Pool A, then is approved while the page is open: the estimate asks with three
        PCs and two cuts, not the body the server would refuse, and the lanes are drawn again with a line, so the boxes
        show those cuts.  A save in that state draws the new cuts, saves nothing and says so; the next save sends them."""
        p = pool_state()
        p["pcs"][2]["approved"] = False
        p["pools"][0]["pcs"] = [S1, S2, PC3]
        els = self.layout("poolState.pcs[2].approved = true; els.rows = {innerHTML: layoutAsk(poolLayout).rows[0]};", p)
        self.assertEqual(els["rows"]["innerHTML"], {"pcs": [S1, S2, PC3], "cuts": [16, 32], "path": "chain"})
        self.assertIn('data-cut="0:1" value="32"', els["pool-lanes"]["innerHTML"])
        self.assertEqual(els["pool-lay-note"]["innerHTML"], "Pool A: the cuts were filled in again because a PC's approval changed.")
        els = self.layout("""const sent = []; globalThis.fetch = async (url, opts) => { if (url === 'pool/layout') sent.push(JSON.parse(opts.body).pools[0].cuts); return {ok: true, status: 200, json: async () => ({ok: true})}; };
            poolState.pcs[2].approved = true; await saveLayout(); const first = [sent.length, $('pool-lay-note').innerHTML]; await saveLayout();
            els.sent = {innerHTML: [first, sent]};""", p)
        self.assertEqual(els["sent"]["innerHTML"], [[0, "Pool A: the cuts were filled in again because a PC's approval changed. "
                                                        "Nothing was saved: check the cuts and save again."], [[16, 32]]])

    def test_focus_stays_in_its_box_across_a_redraw_an_approval_forced(self):
        """The admin is in Pool A's first cut box, then in its name, then in a cut box the new cuts no longer have, when a
        PC's approval changes the cuts: after each redraw focus is in the same box, or in the pool's name."""
        p = pool_state()
        p["pcs"][2]["approved"] = False
        p["pools"][0]["pcs"] = [S1, S2, PC3]
        els = self.layout("""const asked = [], have = ['[data-cut="0:0"]', '[data-name="0"]'];
            Object.assign($('pool-lanes'), {contains: () => true, querySelector: (q) => { asked.push(q); return have.includes(q) ? {focus() { asked.push('focus'); }} : null; }});
            for (const [i, at] of [[true, {cut: '0:0'}], [false, {name: '0'}], [true, {cut: '0:2'}]]) {
              document.activeElement = {dataset: at}; poolState.pcs[2].approved = i; layoutAsk(poolLayout); asked.push('|'); }
            els.asked = {innerHTML: asked};""", p)
        self.assertEqual(els["asked"]["innerHTML"], ['[data-cut="0:0"]', "focus", "|", '[data-cut="0"]', '[data-name="0"]', "focus", "|",
                                                     '[data-cut="0:2"]', '[data-name="0"]', "focus", "|"])

    def test_saving_a_draft(self):
        """The body is the file's shape with standby and the serving model; a name used twice is caught first; 409 and
        400 say why; a save says it is a draft and asks GET pool again."""
        answers = [[409, {}], [400, {"error": {"message": "send <pools>"}}], [200, {"ok": True}]]
        els = self.layout(f"""const answers = {json.dumps(answers)}, sent = [], lines = [];
            globalThis.fetch = async (url, opts) => {{ sent.push([url, opts && opts.body ? JSON.parse(opts.body) : null]);
              if (url !== 'pool/layout') return {{ok: false, status: 500}}; const a = answers.shift(); return {{ok: a[0] === 200, status: a[0], json: async () => a[1]}}; }};
            newLayoutPool(); poolLayout.pools[1].name = 'Pool A '; await saveLayout(); lines.push($('pool-lay-note').innerHTML);
            moveLayoutPc('{PC3}', 1); poolLayout.pools[1].name = '<i>B'; poolAskedAt = Date.now();
            for (let i = 0; i < 3; i++) {{ await saveLayout(); lines.push([$('pool-lay-note').innerHTML, $('pool-lay-note').className]); }}
            els.saved = {{innerHTML: lines, sent}};""")
        lines, sent = els["saved"]["innerHTML"], els["saved"]["sent"]
        self.assertEqual(lines[0], "Two pools are called Pool A.")
        self.assertEqual(lines[1:], [["The pool changed since this page read it. Reload the page and try again.", "pool-est-note"],
                                     ["The server refused the layout: send &lt;pools&gt;", "pool-est-note"],
                                     ["Saved as a draft.", "muted small"]])
        self.assertEqual(sent[0], ["pool/layout", {"v": 1, "pools": [
            {"name": "Pool A", "model": "Model A", "pcs": [S1, S2], "cuts": [30], "path": "chain"},
            {"name": "<i>B", "model": "Model A", "pcs": [PC3], "cuts": [], "path": "chain"}], "standby": []}])
        self.assertEqual([x[0] for x in sent], ["pool/layout"] * 3 + ["pool"])

    def test_saving_the_pool_that_serves_says_so(self):
        """Saved as it serves, the line says it is the pool that serves and nothing changes until Apply; with another
        cut, or while nothing serves, it is a draft."""
        p = {**pool_state(), "serving": apply_state()["serving"]}
        els = self.layout("""globalThis.fetch = async () => ({ok: true, status: 200, json: async () => ({ok: true})}); const lines = [];
            await saveLayout(); lines.push($('pool-lay-note').innerHTML);
            poolLayout.pools[0].cuts = [32]; await saveLayout(); lines.push($('pool-lay-note').innerHTML); poolLayout.pools[0].cuts = [30];
            poolState.apply = {result: 'down'}; await saveLayout(); lines.push($('pool-lay-note').innerHTML);
            els.lines = {innerHTML: lines};""", p)
        self.assertEqual(els["lines"]["innerHTML"], ["Saved. This is the pool that serves now: nothing changes until Apply.",
                                                     "Saved as a draft.", "Saved as a draft."])

    def test_a_pool_name_is_checked_before_it_is_sent(self):
        """A control character, a direction mark or more than 32 characters after trimming get the page's own line and
        nothing is sent; 32 characters (counted as the server counts them) with spaces round them are sent trimmed."""
        bad = ["A\tB", "A\u200fB", "\u202eB", "\u2066B", "x" * 33]
        good = [f"  {'y' * 32}  ", "\U0001F642" * 32]
        els = self.layout(f"""const sent = [], lines = [];
            globalThis.fetch = async (url, opts) => {{ if (url === 'pool/layout') sent.push(JSON.parse(opts.body).pools[0].name); return {{ok: true, status: 200, json: async () => ({{ok: true}})}}; }};
            for (const name of {json.dumps(bad + good)}) {{ poolLayout.pools[0].name = name; await saveLayout(); lines.push($('pool-lay-note').innerHTML); }}
            els.saved = {{innerHTML: lines, sent}};""")
        lines = els["saved"]["innerHTML"]
        self.assertEqual(lines[:5], ["A pool's name can be up to 32 characters long, with no control characters or direction marks."] * 5)
        self.assertEqual(lines[5:], ["Saved as a draft."] * 2)
        self.assertEqual(els["saved"]["sent"], ["y" * 32, "\U0001F642" * 32])

    def apply_page(self, after: str, p: dict | None = None) -> dict:
        """The Layout page on apply_state() (or `p`) with Pool B selected and the Apply button focusable, then `after`."""
        return self.layout("$('pool-lay-apply').focus = () => { els.focused = {innerHTML: 'apply'}; };\n"
                           "poolLayout.selected = 0;\n" + after, p or apply_state())

    def test_the_page_refuses_an_apply_before_any_request(self):
        """An apply, a link test or a save in flight, an unsaved change, a ring, a head that is not this PC and a pool that
        serves each get their line under the buttons, and nothing is sent or opened.  Pool B as saved opens the dialog."""
        ring, head = apply_state(), apply_state()
        ring["pools"][0].update(name="Pool C", pcs=[S1, S2, PC3], cuts=[16, 32], path="ring")
        head["pools"][0].update(name="Pool D", pcs=[S2, PC3])
        first = [self.apply_page("openApply();", p)["pool-lay-note"]["innerHTML"] for p in (pool_state(), ring, head)]
        els = self.apply_page("""const sent = [], lines = []; globalThis.fetch = async (url) => { sent.push(url); return {ok: false, status: 500}; };
            const tryIt = () => { openApply(); lines.push($('pool-lay-note').innerHTML); };
            poolLayout.pools[0].cuts = [20]; tryIt(); poolLayout.pools[0].cuts = [24];
            poolState.apply = {running: true}; tryIt(); poolState.apply = null;
            poolRunning = true; tryIt(); poolRunning = false; poolSaving = true; tryIt(); poolSaving = false;
            els.refused = {innerHTML: [...lines], sent, open: Boolean($('pool-apply').open)};
            tryIt(); els.opened = {innerHTML: lines.at(-1), open: $('pool-apply').open};""")
        self.assertEqual(first + els["refused"]["innerHTML"], [
            "This layout is already serving.",
            "Ring preview: the estimate is for a ring, which the engine does not have yet. A ring can never be applied.",
            "This pool can be saved but never applied: its first PC must be Server 1, which holds the first layers.",
            "Save the draft first: Apply uses the saved layout.",
            "An apply is running. Try again when it ends.",
            "A link test is running. Apply when it ends.",
            "The draft is being saved. Apply when it is saved."])
        self.assertEqual((els["refused"]["sent"], els["refused"]["open"]), ([], False))
        self.assertEqual(els["opened"], {"innerHTML": "", "open": True})

    def test_the_dialog_says_what_stops_and_closes_back_to_the_button(self):
        els = self.apply_page("""openApply(); els.title = {innerHTML: $('pool-apply-title').innerHTML};
            let stopped = false; const kept = $('pool-apply').oncancel({preventDefault() { stopped = true; }}) === false;
            $('pool-apply-cancel').onclick(); $('pool-apply').onclose(); els.closed = {innerHTML: [$('pool-apply').open, stopped || kept]};""")
        text = els["pool-apply-text"]["innerHTML"]
        self.assertEqual(els["title"]["innerHTML"], "Apply Pool B?")
        for words in ("The engines on Server 1 and PC 3 start again with the new layers, and the engine on Server 2 stops.",
                      'nothing is served, and requests get "try again".',
                      "A request that is running is waited for first, up to five minutes.",
                      "the layout serving now is put back."):
            self.assertIn(words, " ".join(text.split()))
        self.assertNotIn("Only one pool", text)
        self.assertNotIn("neighbours' certificates", text)
        chain = apply_state()
        chain["pools"][0].update(pcs=[S1, S2, PC3], cuts=[16, 32])
        self.assertIn("<p>When this is started on the main PC or from its LAN, the main PC gives each worker in the "
                      "chain its chain neighbours' certificates. From then on those neighbours can drive that worker's "
                      "engine, until they are removed from the pool.</p>",
                      self.apply_page("openApply();", chain)["pool-apply-text"]["innerHTML"])
        self.assertEqual(els["closed"]["innerHTML"], [False, False])
        self.assertEqual(els["focused"]["innerHTML"], "apply")
        self.assertEqual(els["pool-apply-cancel"]["aria-disabled"], "false")

    def test_the_request_and_each_answer(self):
        """The saved pool's name, PCs and cuts, sent once from the dialog: a refusal line with "<" shows escaped and keeps
        the dialog open, stale gets the reload line, 400, 404 and another status a plain line each, and the buttons are
        usable after every one.  202 closes the dialog and the progress shows from GET pool."""
        running = {**apply_state(), "apply": {**NO_APPLY, "running": True, "pool": "Pool B", "step": "stopping", "step_s": 3,
                                             "done": 1, "steps": 4}}
        answers = [[409, {"error": {"type": "apply_refused", "message": "PC 3 runs release <a>, this PC runs b: update it first."}}],
                   [409, {"error": {"type": "layout_stale", "message": "stale"}}], [400, {}], [404, {}], [500, {}],
                   [202, {"ok": True}]]
        els = self.apply_page(f"""const answers = {json.dumps(answers)}, sent = [], seen = [];
            globalThis.fetch = async (url, opts) => {{ if (url === 'pool') return {{ok: true, text: async () => {json.dumps(json.dumps(running))}}};
              sent.push([url, opts.method, JSON.parse(opts.body)]); const a = answers.shift();
              return {{ok: a[0] < 300, status: a[0], json: async () => a[1]}}; }};
            openApply(); const pool = poolState.pools[0];
            for (let i = 0; i < 5; i++) {{ await sendApply(pool);
              seen.push([$('pool-apply-note').innerHTML, $('pool-apply').open, $('pool-apply-go')['aria-disabled'], $('pool-lay-apply')['aria-disabled']]); }}
            const first = sendApply(pool); await sendApply(pool); await first;
            els.seen = {{innerHTML: seen, sent}}; els.after = {{innerHTML: [$('pool-apply').open, $('pool-lay-apply')['aria-disabled'], $('pool-lay-save')['aria-disabled']]}};""")
        usable = [True, "false", "false"]
        self.assertEqual(els["seen"]["innerHTML"], [
            ["PC 3 runs release &lt;a&gt;, this PC runs b: update it first.", *usable],
            ["The pool changed since this page read it. Reload the page and try again.", *usable],
            ["The server could not read the request. Reload the page and try again.", *usable],
            ["The server has no saved pool of that name. Reload the page and try again.", *usable],
            ["The server could not start the apply (status 500).", *usable]])
        self.assertEqual(els["seen"]["sent"], [["pool/apply", "POST", {"name": "Pool B", "pcs": [S1, PC3], "cuts": [24]}]] * 6)
        self.assertEqual(els["after"]["innerHTML"], [False, "true", "true"])
        self.assertEqual(banner(els), "Applying Pool B: stopping the engines (step 2 of 4) · 3 s")
        self.assertEqual(banner(els, "over"), banner(els))
        self.assertFalse(els["pool-apply-over"]["hidden"])

    def test_a_refusal_for_a_dialog_closed_meanwhile_shows_under_the_buttons(self):
        """A second Escape closed the dialog while the request was out: the refusal that comes back shows under the
        Layout's buttons, where the admin sees it."""
        answer = {"error": {"type": "apply_refused", "message": "PC 3 is downloading a model: try again when it ends."}}
        els = self.apply_page(f"""globalThis.fetch = async () => ({{ok: false, status: 409, json: async () => ({json.dumps(answer)})}});
            openApply(); const pending = sendApply(poolState.pools[0]); $('pool-apply').close(); await pending;""")
        self.assertEqual(els["pool-lay-note"]["innerHTML"], "PC 3 is downloading a model: try again when it ends.")

    def test_no_answer_asks_whether_the_apply_started_after_all(self):
        """The request gets no answer: the line says the apply may still start and GET pool is asked at once.  With
        nothing running the dialog stays open and usable; once GET pool shows the apply running, the dialog closes and
        the progress shows."""
        idle = apply_state()
        running = {**idle, "apply": {**NO_APPLY, "running": True, "pool": "Pool B", "step": "waiting", "step_s": 1, "steps": 4}}
        els = self.apply_page(f"""let body = {json.dumps(json.dumps(idle))}, asked = 0;
            globalThis.fetch = async (url) => {{ if (url === 'pool') {{ asked++; return {{ok: true, text: async () => body}}; }} throw new TypeError('timed out'); }};
            openApply(); const pool = poolState.pools[0]; await sendApply(pool);
            els.idle = {{innerHTML: [$('pool-apply-note').innerHTML, $('pool-apply').open, asked, $('pool-apply-go')['aria-disabled']]}};
            body = {json.dumps(json.dumps(running))}; await sendApply(pool);
            els.running = {{innerHTML: [$('pool-apply').open, asked, $('pool-lay-apply')['aria-disabled']]}};""")
        line = "No answer from the server. It may still start the apply: its progress shows here if it does."
        self.assertEqual(els["idle"]["innerHTML"], [line, True, 1, "false"])
        self.assertEqual(els["running"]["innerHTML"], [False, 2, "true"])
        self.assertEqual(banner(els), "Applying Pool B: waiting for a running request (step 1 of 4) · 1 s")

    def test_a_poll_sent_before_the_apply_started_keeps_it_running(self):
        """GET pool was already out when the 202 came: its answer, from before the apply, does not bring the idle state
        back, so the progress stays and the buttons stay disabled."""
        els = self.apply_page(f"""let release; const out = new Promise((r) => {{ release = r; }});
            globalThis.fetch = async (url) => {{ if (url !== 'pool') return {{ok: true, status: 202, json: async () => ({{ok: true}})}};
              await out; return {{ok: true, text: async () => {json.dumps(json.dumps(apply_state()))}}}; }};
            poolAskedAt = 0; const poll = loadPoolState(); openApply(); await sendApply(poolState.pools[0]); release(); await poll;
            els.after = {{innerHTML: [poolState.apply, $('pool-lay-apply')['aria-disabled']]}};""")
        self.assertEqual(els["after"]["innerHTML"], [{"running": True, "pool": "Pool B", "step": None}, "true"])
        self.assertEqual(banner(els), "Applying Pool B…")

    def test_each_step_in_words_while_every_apply_and_save_button_waits(self):
        """GET pool's apply as another browser sees it: each step's line on both pages, the pages not drawn again, Apply,
        Save and the dialog's Apply disabled, a save refused, and GET pool asked every second until it ends.  When only
        the seconds change, the announced line is not written again."""
        steps = [{"step": "waiting", "done": 0, "steps": 4, "step_s": 12},
                 {"step": "stopping", "done": 1, "steps": 4, "step_s": 0},
                 {"step": "worker", "pc": "Server <2>", "done": 2, "steps": 4, "step_s": 41},
                 {"step": "main", "done": 3, "steps": 4, "step_s": 7.6},
                 {"step": "back", "done": 4, "steps": 5, "step_s": 30}]
        states = [{**apply_state(), "apply": {**NO_APPLY, "running": True, "pool": "Pool B", **s}} for s in steps]
        later = {**states[0], "apply": {**states[0]["apply"], "step_s": 13}}
        els = self.apply_page(f"""const states = {json.dumps(states)}, seen = []; let body, asked = 0, posted = 0;
            const shown = (w) => $(`pool-apply-${{w}}-line`).innerHTML + $(`pool-apply-${{w}}-time`).textContent;
            globalThis.fetch = async (url) => {{ if (url !== 'pool') {{ posted++; return {{ok: true, status: 200, json: async () => ({{}})}}; }}
              asked++; return {{ok: true, text: async () => body}}; }};
            body = JSON.stringify(states[0]); poolAskedAt = 0; await loadPoolState(); $('pool-apply-lay-line').innerHTML = 'kept';
            body = {json.dumps(json.dumps(later))}; poolAskedAt = 0; await loadPoolState(); els.tick = {{innerHTML: shown('lay')}};
            for (const s of states) {{ body = JSON.stringify(s); poolAskedAt = Date.now() - 1500; await loadPoolState(); els['pool-pcs'].innerHTML = 'kept';
              seen.push([shown('lay'), shown('over') === shown('lay'),
                         ...['pool-lay-apply', 'pool-lay-save', 'pool-apply-go'].map((id) => $(id)['aria-disabled'])]); }}
            await saveLayout(); els.seen = {{innerHTML: seen, asked, posted, note: $('pool-lay-note').innerHTML, pcs: els['pool-pcs'].innerHTML}};""")
        on = [True, "true", "true", "true"]
        self.assertEqual(els["seen"]["innerHTML"], [
            ["kept · 12 s", False, "true", "true", "true"],
            ["Applying Pool B: stopping the engines (step 2 of 4) · 0 s", *on],
            ["Applying Pool B: starting Server &lt;2&gt; (step 3 of 4) · 41 s", *on],
            ["Applying Pool B: starting Server 1 (step 4 of 4) · 8 s", *on],
            ["Applying Pool B: putting the old layout back (step 5 of 5) · 30 s", *on]])
        self.assertEqual(els["tick"]["innerHTML"], "kept · 13 s")
        self.assertEqual((els["seen"]["asked"], els["seen"]["posted"], els["seen"]["pcs"]), (7, 0, "kept"))
        self.assertEqual(els["seen"]["note"], "An apply is running. Try again when it ends.")

    def test_the_way_back_counts_as_the_server_does(self):
        """A two-PC apply whose worker did not start: the way back is step 4 of 4, as the server counts it."""
        back = {**NO_APPLY, "running": True, "pool": "Pool B", "step": "back", "done": 3, "steps": 4, "step_s": 5}
        els = self.apply_page(f"poolState.apply = {json.dumps(back)}; showPoolApply(poolState.apply);")
        self.assertEqual(banner(els), "Applying Pool B: putting the old layout back (step 4 of 4) · 5 s")
        copying = {**back, "step": "copying", "pc": "PC 3", "done": 0, "steps": 5}
        els = self.apply_page(f"poolState.apply = {json.dumps(copying)}; showPoolApply(poolState.apply);")
        self.assertEqual(banner(els), "Applying Pool B: copying layers to PC 3 (step 1 of 5) · 5 s")

    def test_each_result_stays_as_a_banner(self):
        """Applied, the old layout back, nothing serves (as an error) and nothing changed show when they ended and the
        server's line as it comes, escaped, and so does the line after a cut-off apply; with no result there is no
        banner."""
        ended = [("applied", "Pool B", "Pool B serves now."),
                 ("back", "Pool B", "Pool B could not start: Server 2's worker did not start. The old layout serves again."),
                 ("down", "Pool B", "Pool B could not start, and the old layout did not come back either: an agent's answer "
                                    "could not be read. Nothing serves now: start the old workers <by hand>."),
                 ("unchanged", "Pool B", "Nothing was changed: a request still ran after 5 minutes. Try again when the server is idle."),
                 ("down", None, "An apply was cut off when the server stopped: the old layout's files are whole, but its workers may be down.")]
        states = [{**NO_APPLY, "pool": pool, "result": result, "line": line, "at": 1764201600} for result, pool, line in ended]
        els = self.apply_page(f"""const seen = [];
            for (const a of [...{json.dumps(states)}, {json.dumps(NO_APPLY)}]) {{ poolState.apply = a; showPoolApply(a);
              seen.push([$('pool-apply-over-line').innerHTML + $('pool-apply-over-time').textContent, $('pool-apply-over').className, $('pool-apply-over').hidden, $('pool-lay-apply')['aria-disabled']]); }}
            els.seen = {{innerHTML: seen, when: clock(1764201600)}};""")
        seen, when = els["seen"]["innerHTML"], els["seen"]["when"]
        self.assertEqual([s[1] for s in seen], ["pool-banner applied", "pool-banner back", "pool-banner down",
                                                "pool-banner unchanged", "pool-banner down", "pool-banner"])
        self.assertTrue(when)
        self.assertEqual([s[0] for s in seen[:5]], [f"At {when}: " + line.replace("<", "&lt;").replace(">", "&gt;").replace("'", "&#39;")
                                                    for _, _, line in ended])
        self.assertEqual([s[2] for s in seen], [False] * 5 + [True])
        self.assertEqual({s[3] for s in seen}, {"false"})
        html = (WEB / "index.html").read_text(encoding="utf-8")
        self.assertIn("<p class=\"muted small\">A saved draft does not serve until it is applied.</p>", html)

    def test_a_failed_poll_keeps_the_last_pool_data(self):
        els = self.run_page(
            f"const body = {json.dumps(json.dumps(pool_state()))}; let answer = 'ok';\n"
            "globalThis.headers = () => ({});\n"
            "globalThis.fetch = async () => { if (answer === 'down') throw new TypeError('network'); "
            "if (answer === 'bad') return {ok: true, status: 200, text: async () => '{\"pcs\": 5}'}; "
            "return answer === 'ok' ? {ok: true, status: 200, text: async () => body} : {ok: false, status: answer}; };\n"
            "await loadPoolState(); answer = 'bad'; poolAskedAt = 0; await loadPoolState();\n"
            "els.bad = {innerHTML: poolText, pcs: els['pool-pcs'].innerHTML, maps: els['pool-maps'].innerHTML, state: poolState};\n"
            "poolRunning = true; answer = 'down'; poolAskedAt = 0; await loadPoolState(); const down = poolRunning;\n"
            "poolRunning = true; answer = 500; poolAskedAt = 0; await loadPoolState();\n"
            "els.kept = {hidden: els['pool-pages'].hidden, running: [down, poolRunning]};\n"
            "answer = 404; poolAskedAt = 0; await loadPoolState();")
        bad = els["bad"]
        self.assertEqual(bad["innerHTML"], '{"pcs":5,"check":null,"apply":null,"bench":null,"down":false}')
        self.assertIn("Server 1", bad["pcs"])
        self.assertIn("Pool A", bad["maps"])
        self.assertEqual(bad["state"], pool_state())
        self.assertFalse(els["kept"]["hidden"])
        self.assertEqual(els["kept"]["running"], [False, False])
        self.assertTrue(els["pool-pages"]["hidden"])
        self.assertEqual(els["pool-maps"]["innerHTML"], "")

    def members(self, after: str, p: dict | None = None) -> dict:
        """The Members page drawn from `p` (members_state() by default), then `after`, which can press(act, id) one of
        its buttons and settle() until what that sent is answered."""
        return self.render_state(p or members_state(), "const press = (act, id) => $('pool-page-members').onclick("
                                 "{target: {closest: () => ({dataset: {act, id}, isConnected: true, focus() {}})}});\n"
                                 "const settle = (ms = 5) => new Promise((r) => setTimeout(r, ms));\n"
                                 "$('pool-inv-addr').value = ''; showPoolPage('members');\n" + after)

    def test_the_members_page_from_get_pool(self):
        """Every PC with its place and whether it answers, Rename and Remove for all but this PC, and the protection
        line; the waiting PC with its id, when it joined and its three buttons; the open invite without its text; the
        Overview's "1 waiting" linking here, and no waiting PC on the PCs page.  With none of them the page says so, and
        with nothing serving the protection line still says what holds."""
        els = self.members("els.when = {innerHTML: [clock(1764201600), clock(1764205200)]};")
        joined, until = els["when"]["innerHTML"]
        body, wait = els["pool-mem-body"]["innerHTML"], els["pool-mem-wait"]["innerHTML"]
        s1, s2, pc3 = row(body, "Server 1"), row(body, "Server 2"), row(body, "PC 3")
        self.assertFalse(els["pool-page-members"]["hidden"])
        for text in ("This PC", "Head of Serving now · layers 0–29", ">Answers<"):
            self.assertIn(text, s1)
        self.assertNotIn("data-act", s1)
        for text in ("Stage of Serving now · layers 30–47", 'data-act="rename"', 'aria-label="Remove Server 2"'):
            self.assertIn(text, s2)
        self.assertIn("On standby", pc3)
        self.assertIn(">No answer<", pc3)
        self.assertFalse(any(i in re.sub(r' data-id="[^"]*"', "", body) for i in (S1, S2, PC3)))
        self.assertEqual(els["pool-mem-protect"]["textContent"],
                         "Protection now: 3 PCs approved · 1 encrypted link · members take orders only from this PC and themselves")
        self.assertIn(">PC 4<", wait)
        self.assertIn(f"<code>{W4}</code>", wait)
        self.assertIn(f">{joined}<", wait)
        self.assertEqual(re.findall(r'data-act="(\w+)" data-id="([0-9a-f]+)"', wait), [("approve", W4), ("refuse", W4), ("rename", W4)])
        self.assertEqual([els[k]["hidden"] for k in ("pool-inv-form", "pool-inv-new", "pool-inv-open")], [True, True, False])
        self.assertEqual(els["pool-inv-until"]["textContent"], f"An invite is open until {until}. {OPEN}")
        self.assertEqual(els["pool-wait"]["innerHTML"], ' · <a href="#pool/map">1 waiting</a>')
        self.assertNotIn("PC 4", els["pool-pcs"]["innerHTML"] + els["pool-links"]["innerHTML"])
        p = apply_state()
        p["waiting"], p["invite"], p["protection"] = [], None, []
        p["pcs"][1]["name"] = "<i>Server 2</i>"
        els = self.members("", p)
        self.assertIn("No PC is waiting.", els["pool-mem-wait"]["innerHTML"])
        self.assertEqual([els[k]["hidden"] for k in ("pool-inv-form", "pool-inv-new", "pool-inv-open")], [False, True, True])
        self.assertEqual((els["pool-wait"]["innerHTML"], els["pool-mem-protect"]["textContent"]), ("", ""))
        idle = members_state()
        del idle["serving"]
        self.assertEqual(self.members("", idle)["pool-mem-protect"]["textContent"],
                         "Protection now: 3 PCs approved · members take orders only from this PC and themselves")
        self.assertIn('aria-label="Remove &lt;i&gt;Server 2&lt;/i&gt;"', els["pool-mem-body"]["innerHTML"])
        self.assertNotIn("<i>", els["pool-mem-body"]["innerHTML"])
        html = " ".join((WEB / "index.html").read_text(encoding="utf-8").split())
        for text in ('data-tab="pool/members" hidden>Members</button>',
                     "Compare each id with the one the new PC printed when it joined, and approve it only when the two match.",
                     "Left empty, the server puts in this PC's address on its default route.",
                     "The new PC must reach this PC at the address and port in the invite, and a firewall on this PC must let it in.",
                     '<label class="st-field">Address the new PC reaches this PC at <input class="st-input" id="pool-inv-addr"'):
            self.assertIn(text, html)

    def test_each_request_the_page_builds(self):
        """Approve and Remove open their dialog and send nothing before its button; Rename sends the typed name from its
        dialog; Refuse and Cancel invite send at once, once for two quick clicks; an invite with the typed address, or
        none for the server's own."""
        els = self.members("""const sent = [], seen = [];
            globalThis.fetch = async (url, opts) => { if (url === 'pool') return {ok: false, status: 500};
              sent.push([url, opts.method, opts.headers['Content-Type'], JSON.parse(opts.body)]);
              return {ok: true, status: 200, json: async () => ({ok: true, message: 'done'})}; };
            const dialog = () => [sent.length, $('pool-mem-dialog').open, $('pool-mem-title').innerHTML, $('pool-mem-go').textContent];
            press('approve', '5e6f7a8b9c0d1e2f'); seen.push(dialog(), $('pool-mem-text').innerHTML); await $('pool-mem-go').onclick();
            press('remove', '77aa88bb99cc0011'); seen.push(dialog(), $('pool-mem-text').innerHTML); await $('pool-mem-go').onclick();
            press('rename', '5e6f7a8b9c0d1e2f'); seen.push(dialog()); $('pool-mem-name').value = '  Server 4 '; await $('pool-mem-go').onclick();
            press('refuse', '5e6f7a8b9c0d1e2f'); press('refuse', '5e6f7a8b9c0d1e2f'); await settle();
            press('cancel'); await settle();
            for (const typed of [' 192.0.2.5:7900 ', '']) { $('pool-inv-addr').value = typed; $('pool-inv-form').onsubmit({preventDefault() {}}); await settle(); }
            els.seen = {innerHTML: seen, sent, open: $('pool-mem-dialog').open};""")
        seen, sent = els["seen"]["innerHTML"], els["seen"]["sent"]
        self.assertEqual([seen[0], seen[2], seen[4]], [[0, True, "Approve PC 4?", "Approve"], [1, True, "Remove PC 3?", "Remove"],
                                                       [2, True, "Rename PC 4", "Rename"]])
        approve, remove = " ".join(seen[1].split()), " ".join(seen[3].split())
        self.assertIn(f"Its id is <code>{W4}</code>. Approve it only when PC 4 printed this same id when it joined.", approve)
        self.assertIn("PC 4 then becomes a member of the pool: it can be given layers and its links can be tested.", approve)
        self.assertIn("its certificate leaves this PC's key folder, its entry leaves the cluster file", remove)
        self.assertIn("Engines started before now still accept it until they restart", remove)
        self.assertEqual([s[:3] for s in sent], [["pool/members", "POST", "application/json"]] * 7)
        self.assertEqual([s[3] for s in sent], [{"approve": W4, "code": None}, {"remove": PC3}, {"rename": W4, "name": "Server 4"},
                                                {"refuse": W4}, {"cancel": True}, {"invite": {"address": "192.0.2.5:7900"}},
                                                {"invite": {}}])
        self.assertFalse(els["seen"]["open"])

    def test_an_approve_shows_the_download_command_to_copy(self):
        """An approve's answer with "fetch" shows where to run it, the command (escaped) and Copy, which copies it."""
        els = self.members("""Object.defineProperty(globalThis, 'navigator', {value: {clipboard: {writeText: async (t) => { els.copied = {textContent: t}; }}}});
            globalThis.fetch = async (url) => (url === 'pool' ? {ok: false, status: 500}
              : {ok: true, status: 200, json: async () => ({ok: true, message: 'PC 4 approved.', fetch: 'python stage_fetch.py <x>'})});
            press('approve', '5e6f7a8b9c0d1e2f'); await $('pool-mem-go').onclick(); await $('pool-fetch-copy').onclick();""")
        note = " ".join(els["pool-mem-note"]["innerHTML"].split())
        self.assertIn("PC 4 approved.<span class=\"pool-stack\"><span>Next, PC 4 needs the model. Run this in a terminal on "
                      "the main PC: it downloads the model onto PC 4.</span>", note)
        self.assertIn("python stage_fetch.py &lt;x&gt;</code>", note)
        self.assertEqual((els["copied"]["textContent"], els["pool-fetch-copied"]["textContent"]),
                         ("python stage_fetch.py <x>", "Copied."))

    def test_a_held_enter_in_the_rename_field_sends_nothing(self):
        """Enter held on Rename opens the dialog and its repeats reach the name field: neither a repeat nor an Enter that
        ends a composition sends; a fresh Enter sends the typed name once."""
        els = self.members("""const sent = [];
            globalThis.fetch = async (url, opts) => { if (url === 'pool') return {ok: false, status: 500};
              sent.push(JSON.parse(opts.body)); return {ok: true, status: 200, json: async () => ({ok: true, message: 'ok'})}; };
            press('rename', '5e6f7a8b9c0d1e2f'); $('pool-mem-name').value = 'Server 4';
            const key = (more) => $('pool-mem-dialog').onkeydown({key: 'Enter', target: {id: 'pool-mem-name'}, ...more});
            key({repeat: true}); key({isComposing: true}); await settle(); const before = sent.length;
            key({}); await settle(); els.sent = {innerHTML: [before, sent]};""")
        self.assertEqual(els["sent"]["innerHTML"], [0, [{"rename": W4, "name": "Server 4"}]])

    def test_a_poll_sent_before_an_answer_draws_nothing_old(self):
        """Refuse is answered while a GET pool is out: that poll's answer, from before the refusal, is not drawn, and no
        second Refuse can leave until a GET asked after the answer is drawn, which shows PC 4 gone."""
        old = members_state()
        old["pcs"][1]["name"] = "Old name"
        els = self.members(f"""let release, gets = 0; const out = new Promise((r) => {{ release = r; }}), sent = [], seen = [];
            globalThis.fetch = async (url, opts) => {{ if (url === 'pool') {{ if (++gets === 1) {{ await out; return {{ok: true, text: async () => {json.dumps(json.dumps(old))}}}; }}
                return {{ok: true, text: async () => {json.dumps(json.dumps(members_state(waiting=[])))}}}; }}
              sent.push(JSON.parse(opts.body)); return {{ok: true, status: 200, json: async () => ({{ok: true, message: 'PC 4 refused: nothing of it is kept here.'}})}}; }};
            poolAskedAt = 0; const poll = loadPoolState();
            press('refuse', '5e6f7a8b9c0d1e2f'); await settle(); press('refuse', '5e6f7a8b9c0d1e2f'); seen.push(sent.length, poolMemSending);
            release(); await poll; seen.push($('pool-mem-body').innerHTML.includes('Old name'));
            await settle(200); press('refuse', '5e6f7a8b9c0d1e2f'); await settle();
            els.seen = {{innerHTML: seen, sent, gets, wait: $('pool-mem-wait').innerHTML, busy: poolMemSending, note: $('pool-mem-note').innerHTML}};""")
        seen = els["seen"]
        self.assertEqual(seen["innerHTML"], [1, True, False])
        self.assertEqual((seen["sent"], seen["gets"], seen["busy"]), ([{"refuse": W4}], 2, False))
        self.assertIn("No PC is waiting.", seen["wait"])
        self.assertEqual(seen["note"], "PC 4 refused: nothing of it is kept here.")

    def test_after_refuse_focus_goes_to_the_members_tab(self):
        """Refuse has no dialog: once its answer is drawn and its button is gone, focus goes to the Members page's tab,
        as after a dialog."""
        els = self.members(f"""globalThis.fetch = async (url) => {{ if (url === 'pool') return {{ok: true, text: async () => {json.dumps(json.dumps(members_state(waiting=[])))}}};
              return {{ok: true, status: 200, json: async () => ({{ok: true, message: 'PC 4 refused: nothing of it is kept here.'}})}}; }};
            $('pool-btn-members').focus = () => {{ els.focused = {{innerHTML: 'tab'}}; }};
            $('pool-page-members').onclick({{target: {{closest: () => ({{dataset: {{act: 'refuse', id: '{W4}'}}, isConnected: false}})}}}});
            await settle(300);""")
        self.assertEqual((els.get("focused", {}).get("innerHTML"), els["pool-mem-note"]["innerHTML"]),
                         ("tab", "PC 4 refused: nothing of it is kept here."))

    def test_the_invite_is_shown_once_and_only_in_the_page(self):
        """The 200's invite shows in its box, also when a GET pool asked before it answers with no invite; it stays
        through a redraw while it is open; it is gone once the page leaves Members (back there, only "open until"), once
        GET pool says the invite closed, when the browser hides the page and when the Pools tab is left (app.js).  It is
        in no URL, storage call, log line or element attribute."""
        p = apply_state()
        p["waiting"], p["invite"] = [], None
        opened = {**p, "invite": {"until": UNTIL}}
        renamed = {**opened, "pcs": [*opened["pcs"][:2], {**opened["pcs"][2], "name": "PC 9"}]}
        els = self.members(f"""const urls = [], stored = [], logged = [], seen = [], secret = {json.dumps(INVITE)};
            const store = {{setItem: (...a) => stored.push(a), getItem: () => null}};
            Object.assign(globalThis, {{localStorage: store, sessionStorage: store, history: {{replaceState: (...a) => urls.push(a), pushState: (...a) => urls.push(a)}}}});
            console.error = console.warn = (...a) => logged.push(a.join(' '));
            let body = {json.dumps(json.dumps(p))}, release;
            const out = new Promise((r) => {{ release = r; }});
            globalThis.fetch = async (url, opts) => {{ urls.push(url); if (url === 'pool') {{ if (body === null) {{ body = 'x'; await out; return {{ok: true, text: async () => {json.dumps(json.dumps(p))}}}; }}
                return {{ok: true, text: async () => body}}; }}
              const req = JSON.parse(opts.body); return {{ok: true, status: 200, json: async () => (req.cancel ? {{ok: true, message: 'The invite is cancelled.'}} : {{ok: true, invite: secret, until: {UNTIL}}})}}; }};
            const shown = () => [$('pool-inv-text').textContent, $('pool-inv-new').hidden, $('pool-inv-form').hidden, $('pool-inv-until').textContent];
            const attributes = () => Object.values(els).flatMap((e) => Object.entries(e)).filter(([k, v]) => typeof v === 'string' && v.includes(secret)).map(([k]) => k)
              .concat(Object.values(els).filter((e) => /="[^"]*strata-net:/.test(e.innerHTML)).map(() => 'attribute'));
            let copyFocus = 0; $('pool-inv-copy').focus = () => copyFocus++;
            body = null; poolAskedAt = 0; const poll = loadPoolState();
            $('pool-inv-form').onsubmit({{preventDefault() {{}}}}); await settle(); release(); await poll; await settle(200);
            seen.push(shown(), attributes(), copyFocus);
            body = {json.dumps(json.dumps(renamed))}; poolAskedAt = 0; await loadPoolState(); seen.push(shown());
            els.place = {{innerHTML: showPoolPage('overview')}}; seen.push(shown()); showPoolPage('members'); seen.push(shown());
            press('cancel'); await settle(); seen.push(shown());
            $('pool-inv-form').onsubmit({{preventDefault() {{}}}}); await settle(); seen.push(shown()[0]);
            body = {json.dumps(json.dumps(p))}; poolAskedAt = 0; await loadPoolState(); seen.push(shown());
            for (const leave of [() => handlers.pagehide(), () => forgetInvite()]) {{ body = {json.dumps(json.dumps(opened))}; poolAskedAt = 0; await loadPoolState();
              press('cancel'); await settle(200); $('pool-inv-form').onsubmit({{preventDefault() {{}}}}); await settle(200);
              const made = shown()[0]; leave(); seen.push([made, ...shown()]); }}
            els.seen = {{innerHTML: seen, leaks: [urls, stored, logged].map((x) => JSON.stringify(x).includes(secret))}};""", p)
        seen = els["seen"]["innerHTML"]
        until = seen[0][3].removeprefix("It runs out at ").removesuffix(".")
        self.assertEqual(seen[0], [INVITE, False, True, f"It runs out at {until}."])
        self.assertEqual(seen.pop(2), 1)
        self.assertEqual(seen[1], ["textContent"])
        self.assertEqual(seen[2], seen[0])
        self.assertEqual(seen[3], ["", True, True, f"An invite is open until {until}. {OPEN}"])
        self.assertEqual(seen[4], seen[3])
        self.assertEqual(seen[5], ["", True, False, ""])
        self.assertEqual(seen[6], INVITE)
        self.assertEqual(seen[7], ["", True, False, ""])
        self.assertEqual(seen[8:], [[INVITE, "", True, True, seen[3][3]]] * 2)
        self.assertEqual(els["seen"]["leaks"], [False, False, False])
        self.assertIn('  if (tab !== "pool") forgetInvite();\n', (WEB / "app.js").read_text(encoding="utf-8"))
        self.assertNotIn(INVITE, json.dumps({k: v for k, v in els.items() if k != "seen"}))

    def test_each_answer_and_the_buttons_after_it(self):
        """200 shows the message escaped; a removal's still lines are listed under it and stay through a redraw until
        the next action; the members guard's 403 adds the tunnel to the main PC's page, and no other 403 does; 409
        and 400 show the server's line; no answer has a plain line.  Every button waits while a request is out and is
        usable after each answer."""
        bad = 'send one of {"invite": {"address": "HOST[:PORT]"}}'
        still = ["Server 2 did not answer and may still trust it: it is told when it answers.",
                 "Server 2 keeps a copy in its peers/ that this PC cannot delete: delete it there by hand."]
        answers = [[200, {"ok": True, "message": "PC 4 is now <b>Server 4</b>. A --members list with the old name stops working."}],
                   [200, {"ok": True, "message": "PC 3 removed. Engines started before now still accept it until they restart.",
                          "still": still}],
                   [403, {"error": {"type": "forbidden", "message": ONLY_HERE}}],
                   [403, {"error": {"type": "forbidden", "message": members.ONLY_MAIN}}],
                   [403, {"error": {"type": "forbidden", "message": members.BY_ADDRESS}}],
                   [409, {"error": {"type": "members_refused", "message": "That name is taken."}}],
                   [400, {"error": {"message": bad}}], None,
                   [403, {"error": {"message": "members can be managed only from Strata's own page"}}],
                   [403, {"error": {"type": "forbidden", "message": "Host 'pc.example' is not allowed"}}], [403, {}]]
        els = self.members(f"""const answers = {json.dumps(answers)}, seen = [], during = [];
            const button = {{dataset: {{act: 'refuse'}}, setAttribute(k, v) {{ this[k] = v; }}}};
            $('pool-page-members').querySelectorAll = () => [button];
            let n = 0; globalThis.fetch = async (url) => {{ if (url === 'pool') return {{ok: true, text: async () => JSON.stringify({{...poolState, n: n++}})}};
              during.push([button['aria-disabled'], $('pool-mem-go')['aria-disabled'], $('pool-mem-note').innerHTML]);
              const a = answers.shift(); if (!a) throw new TypeError('timed out'); return {{ok: a[0] < 300, status: a[0], json: async () => a[1]}}; }};
            for (let i = 0; i < 11; i++) {{ await sendMembers({{refuse: '5e6f7a8b9c0d1e2f'}}); await settle();
              seen.push([$('pool-mem-note').innerHTML, $('pool-mem-note').className, button['aria-disabled'], $('pool-mem-go')['aria-disabled']]); }}
            els.seen = {{innerHTML: seen, during}};""")
        seen = els["seen"]["innerHTML"]
        lines = [esc(answers[0][1]["message"]),
                 f'{answers[1][1]["message"]}<ul class="pool-list">{"".join(f"<li>{x}</li>" for x in still)}</ul>',
                 esc(ONLY_HERE), esc(members.ONLY_MAIN), esc(members.BY_ADDRESS), "That name is taken.", esc(bad), NO_ANSWER,
                 "members can be managed only from Strata&#39;s own page", "Host &#39;pc.example&#39; is not allowed",
                 "The server could not do it (status 403)."]
        self.assertEqual([s[0].split('<span class="pool-stack">')[0] for s in seen], lines)
        self.assertEqual(["ssh -N -L" in s[0] for s in seen], [False, False, True, True] + [False] * 7)
        self.assertEqual([s[1] for s in seen], ["muted small"] + ["pool-est-note"] * 10)
        self.assertEqual({(s[2], s[3]) for s in seen}, {("false", "false")})
        self.assertEqual(els["seen"]["during"], [["true", "true", ""]] * 11)
        page = (WEB / "pool.js").read_text(encoding="utf-8")
        self.assertIn(f'MEM_ONLY_HERE = "{ONLY_HERE}"', page)
        self.assertIn(f'MEM_ONLY_MAIN = "{members.ONLY_MAIN}"', page)

    def test_an_invite_with_no_answer_says_only_that_one_is_open(self):
        """The invite's answer never came but the server opened it: the line says the change may have been made, and the
        next GET pool shows the invite open, without its text, with a line that is true for this case too."""
        p = members_state(waiting=[], invite=None)
        els = self.members(f"""globalThis.fetch = async (url) => {{ if (url === 'pool') return {{ok: true, text: async () => {json.dumps(json.dumps(members_state(waiting=[])))}}};
              throw new TypeError('timed out'); }};
            $('pool-inv-form').onsubmit({{preventDefault() {{}}}}); await settle(200); els.when = {{innerHTML: clock({UNTIL})}};""", p)
        self.assertEqual(els["pool-mem-note"]["innerHTML"], NO_ANSWER)
        self.assertEqual(els["pool-inv-until"]["textContent"], f"An invite is open until {els['when']['innerHTML']}. {OPEN}")
        self.assertEqual((els["pool-inv-text"]["textContent"], els["pool-inv-new"]["hidden"]), ("", True))

    def test_the_buttons_while_the_pool_is_busy(self):
        """A link test or an apply, as GET pool says: every action but Cancel invite is marked disabled with the reason
        above, a press sends nothing (also the dialog's button, which says why), and Cancel invite still sends.  Once the
        pool is idle again every button is usable."""
        testing = members_state(check={"running": True, "round": 0, "rounds": 2, "error": None})
        applying = members_state(apply={**NO_APPLY, "running": True, "pool": "Pool B", "step": "waiting", "steps": 4})
        els = self.members(f"""const sent = [], seen = [];
            const buttons = ['approve', 'cancel', 'invite'].map((act) => ({{dataset: {{act}}, setAttribute(k, v) {{ this[k] = v; }}}}));
            $('pool-page-members').querySelectorAll = () => buttons;
            let body = {json.dumps(json.dumps(testing))};
            globalThis.fetch = async (url, opts) => {{ if (url === 'pool') return {{ok: true, text: async () => body}};
              sent.push(JSON.parse(opts.body)); return {{ok: true, status: 200, json: async () => ({{ok: true, message: 'ok'}})}}; }};
            const state = () => [$('pool-mem-busy').textContent, ...buttons.map((b) => b['aria-disabled']), $('pool-mem-go')['aria-disabled']];
            press('approve', '5e6f7a8b9c0d1e2f');
            poolAskedAt = 0; await loadPoolState(); seen.push(state()); renderPoolState(poolState);
            seen.push(/data-act="approve"[^>]*aria-disabled="true"/.test($('pool-mem-wait').innerHTML));
            await $('pool-mem-go').onclick(); seen.push($('pool-mem-why').textContent);
            press('refuse', '5e6f7a8b9c0d1e2f'); $('pool-inv-form').onsubmit({{preventDefault() {{}}}}); await settle();
            body = {json.dumps(json.dumps(applying))}; poolAskedAt = 0; await loadPoolState(); seen.push(state());
            press('cancel'); await settle(); seen.push(JSON.stringify(sent));
            body = {json.dumps(json.dumps(members_state()))}; poolAskedAt = 0; await loadPoolState(); seen.push(state());
            els.seen = {{innerHTML: seen}};""")
        seen = els["seen"]["innerHTML"]
        self.assertEqual(seen[0], ["A link test is running. Try again when it ends.", "true", "false", "true", "true"])
        self.assertTrue(seen[1])
        self.assertEqual(seen[2], "A link test is running. Try again when it ends.")
        self.assertEqual(seen[3], ["An apply is running. Try again when it ends.", "true", "false", "true", "true"])
        self.assertEqual(json.loads(seen[4]), [{"cancel": True}])
        self.assertEqual(seen[5], ["", "false", "false", "false", "false"])

    def security(self, keys) -> dict:
        """The Security page drawn from pool_state() with `keys` as its protection, and the page's own sentences."""
        p = pool_state()
        p["protection"] = keys
        return self.render_state(p, "showPoolPage('security'); els.sec = {innerHTML: [SEC_YES, SEC_NO, SEC_NONE, SEC_WHO, SEC_CAN, SEC_NOT]};")

    def test_the_security_page_says_a_line_only_with_its_key(self):
        """For each set of keys: every line shown as protecting the pool is the line of a key the server listed, in the
        page's order; every key this build can leave out that is not listed is under "Not confirmed" with what would make
        it true, each key's first line saying it is not confirmed, and that heading is hidden when none is missing."""
        def lines(table, ks):
            return [x for k in ks for x in ([table[k]] if isinstance(table[k], str) else table[k])]

        everything = ["tls", "control", "invite", "relay", "api_key"]
        cases = [everything, ["tls", "invite", "relay", "api_key"], ["api_key", "relay", "control", "tls"],
                 ["tls", "control", "invite", "relay"], ["tls"], []]
        for keys in cases:
            with self.subTest(keys=keys):
                els = self.security(keys)
                says, maybe, none = els["sec"]["innerHTML"][:3]
                shown = re.findall(r"<li>(.*?)</li>", els["pool-sec-yes"]["innerHTML"])
                apart = re.findall(r"<li>(.*?)</li>", els["pool-sec-no"]["innerHTML"])
                self.assertFalse(els["pool-page-security"]["hidden"])
                missing = [k for k in ("control", "invite", "api_key") if k not in keys]
                self.assertEqual(shown, lines(says, [k for k in everything if k in keys]) or [none])
                self.assertEqual(apart, lines(maybe, missing))
                self.assertTrue(all(lines(maybe, [k])[0].startswith("Not confirmed: ") for k in missing))
                self.assertEqual(els["pool-sec-maybe"]["hidden"], not apart)
                page = els["pool-sec-yes"]["innerHTML"] + els["pool-sec-not"]["innerHTML"]
                self.assertFalse([x for x in lines(says, [k for k in everything if k not in keys]) if x in page])
        els = self.security(everything)
        shown = els["pool-sec-yes"]["innerHTML"]
        for text in ("uses TLS 1.3", "and each member itself can start, stop or load", "A removed PC is trusted by no member",
                     "This PC's own engine, if it started before the removal",
                     "the page marks it relayed when Tailscale", "Requests to this server need its API key",
                     "waits until an admin approves it on the Map,"):
            self.assertIn(text, shown)
        apart = self.security(["tls"])["pool-sec-no"]["innerHTML"]
        for text in ("overseers/ folder that names no other PC", "seen with no worker of its agent running", 'set "api_key" in its run config',
                     "an agent new enough to say whom it trusts", "read its key folder and members.json",
                     "this PC gives each member in the chain its neighbours' certificates for its peers/ folder",
                     "The Map marks a member that does not answer. When", "The Map marks a member that does not answer, and a removal"):
            self.assertIn(text, apart)

    def test_the_security_page_says_when_its_lines_may_be_old(self):
        """A GET pool that fails, or gets no answer, keeps the last lines and says they may be out of date; the next
        answer takes that back."""
        els = self.run_page(
            f"const body = {json.dumps(json.dumps(pool_state()))}; let answer = 'ok'; const seen = [];\n"
            "globalThis.fetch = async () => { if (answer === 'down') throw new TypeError('network'); "
            "return answer === 'ok' ? {ok: true, status: 200, text: async () => body} : {ok: false, status: answer}; };\n"
            "for (const a of ['ok', 500, 'ok', 'down', 'ok']) { answer = a; poolAskedAt = 0; await loadPoolState(); "
            "seen.push(els['pool-sec-stale'].hidden); }\n"
            "els.seen = {innerHTML: seen, yes: els['pool-sec-yes'].innerHTML};")
        self.assertEqual(els["seen"]["innerHTML"], [True, False, True, False, True])
        self.assertIn("uses TLS 1.3", els["seen"]["yes"])
        html = " ".join((WEB / "index.html").read_text(encoding="utf-8").split())
        for text in ('id="pool-sec-stale" role="status" hidden>This page\'s last request to the server failed, so these lines may be out of date.',
                     "Lines about the members are what they reported at the server's last look."):
            self.assertIn(text, html)

    def test_the_map_says_when_the_server_is_not_reachable(self):
        """A GET pool that fails, or gets no answer, shows the Map's loud line and greys the Map out; the next answer
        takes both back."""
        els = self.run_page(
            f"const body = {json.dumps(json.dumps(pool_state()))}; let answer = 'ok'; const seen = [];\n"
            "globalThis.fetch = async () => { if (answer === 'down') throw new TypeError('network'); "
            "return answer === 'ok' ? {ok: true, status: 200, text: async () => body} : {ok: false, status: answer}; };\n"
            "$('pool-map-work').classList = {on: false, toggle(k, v) { this.on = v; }, contains() { return false; }};\n"
            "for (const a of ['ok', 500, 'ok', 'down', 'ok']) { answer = a; poolAskedAt = 0; await loadPoolState(); "
            "seen.push([els['pool-map-lost'].hidden, els['pool-map-work'].classList.on]); }\n"
            "els.seen = {innerHTML: seen};")
        self.assertEqual(els["seen"]["innerHTML"], [[True, False], [False, True], [True, False], [False, True], [True, False]])
        html = " ".join((WEB / "index.html").read_text(encoding="utf-8").split())
        self.assertIn('id="pool-map-lost" role="alert" hidden>Server not reachable. The Map shows its last answer.</p>', html)

    def test_what_the_protection_does_not_cover(self):
        """Always shown: what the server's callers can do first, said of anyone who reaches its port without an API key
        and of every key holder with one, then members are trusted, the plain HTTP of this server and the rest."""
        for keys, who in ((["tls", "relay"], "This server has no API key, so anyone who can reach its port can do everything"),
                          (["tls", "relay", "api_key"], "Whoever holds this server's API key can do everything")):
            with self.subTest(keys=keys):
                els = self.security(keys)
                _, _, _, _, can, rest = els["sec"]["innerHTML"]
                items = re.findall(r"<li>(.*?)</li>", els["pool-sec-not"]["innerHTML"])
                self.assertTrue(items[0].startswith(who))
                self.assertEqual(items[1:], can[1:] + rest)
                self.assertIn("MCP tools", items[1])
                self.assertTrue(items[2].startswith("Members are trusted. This PC reads every prompt and answer"))
                self.assertIn("plain HTTP", items[-1])
                for text in ("off the links between PCs", "this PC's peers/ folder", "key folder can act as that PC",
                             "ports take connections from anyone", "after 30 minutes for one from the Map",
                             "only when the short code on its screen matches"):
                    self.assertIn(text, " ".join(items))
                self.assertIn(HOST_NAME, items)

    def test_the_protection_lines_link_to_the_security_page(self):
        """The Overview's protection line under each pool and the Members page's both link here, and the page switch
        has Security after Tests and results, and the address can name it."""
        link = '<a href="#pool/security">What this means</a>'
        self.assertIn(f"members take orders only from this PC and themselves {link}</p>", self.render_state(pool_state())["pool-maps"]["innerHTML"])
        html = " ".join((WEB / "index.html").read_text(encoding="utf-8").split())
        self.assertIn(f'<span id="pool-mem-protect"></span> {link}', html)
        self.assertIn('data-tab="pool/results">Tests and results</button> <button class="st-tab" role="tab" id="pool-btn-security"', html)
        self.assertEqual(self.render_state(pool_state(), "els.place = {innerHTML: showPoolPage('security')};")["place"]["innerHTML"],
                         "pool/security")

    def test_nothing_from_the_server_reaches_the_security_page(self):
        """Only the page's fixed sentences: a key it does not know, or markup in a key, is never shown and shows nothing
        as protecting the pool."""
        els = self.security(["<img src=x onerror=alert(1)>", "tls<b>"])
        page = "".join(els[k]["innerHTML"] for k in ("pool-sec-yes", "pool-sec-no", "pool-sec-not"))
        self.assertNotIn("<img", page)
        self.assertNotIn("<b>", page)
        self.assertEqual(re.findall(r"<li>(.*?)</li>", els["pool-sec-yes"]["innerHTML"]), [els["sec"]["innerHTML"][2]])

    def results(self, after: str, p: dict | None = None, rows: list | None = None) -> dict:
        """The Tests and results page opened on `p` (apply_state() by default) with GET pool/history answering `rows`
        (histAsked counts the calls) and GET pool answering poolState, then `after`."""
        return self.render_state(p or apply_state(), f"""const history = {json.dumps({"v": 1, "rows": rows or []})}; let histAsked = 0;
            globalThis.fetch = async (url) => {{ if (url === 'pool/history') {{ histAsked++; return {{ok: true, status: 200, json: async () => history}}; }}
              return {{ok: true, status: 200, text: async () => JSON.stringify(poolState)}}; }};
            const settle = (ms = 5) => new Promise((r) => setTimeout(r, ms));
            $('pool-hist').querySelector = () => ({{focus() {{}}}});
            showPoolPage('results'); await settle();
            {after}""")

    def board_state(self) -> dict:
        """fastest_state() after a test that kept Pool A (Server 1 and Server 2 at cut 30, 70.0 tok/s) against two other
        setups and the pick, which was Pool A again."""
        p = fastest_state()
        p["pools"].append({"name": "Pool A", "model": "Model A", "pcs": [S1, S2], "cuts": [30], "path": "chain", "applied": True,
                           "estimate": None, "measured": None})
        p["fastest"].update(end="before_faster", setup={"pcs": [S1, S2], "cuts": [30], "path": "chain"}, measured=dict(SEEN, prose_tok_s=70.0),
                            before={"pcs": [S1, S2], "cuts": [30], "prose_tok_s": 70.0},
                            tried=[{"pcs": [S1, S2, PC3], "cuts": [26, 42], "prose_tok_s": 61.0}, {"pcs": [S1, S2], "cuts": [30], "prose_tok_s": 69.0},
                                   {"pcs": [S1, S2], "cuts": [32], "prose_tok_s": 66.7}])
        return p

    def test_the_scoreboard_lists_the_setups_tried_fastest_first(self):
        """The kept figure large with its setup's name, the other figures in one line, then each setup once, fastest first,
        with its strip, a bar against the fastest, how much slower it is (in words for a screen reader) and Serving on
        the one that serves."""
        els = self.results("els.when = {innerHTML: clock(poolState.fastest.at)};", self.board_state())
        board = els["pool-res-board"]["innerHTML"]
        self.assertIn(f'<strong>70.0</strong><span class="muted">tok/s · Pool A · {els["when"]["innerHTML"]}</span>', board)
        self.assertIn('<p class="res-figs"><span>Code <b>71.7 tok/s</b></span><span>First token <b>0.47 s</b></span>', board)
        self.assertNotIn("<span>Prose", board)
        rows = board.split("<li")[1:]
        self.assertEqual([re.search(r'<span class="name">([^<]+)<', x).group(1) for x in rows], ["Pool A", "Cut at 32", "Cut at 26, 42"])
        self.assertEqual([re.search(r'width:(\d+)%"></i>', x).group(1) for x in rows], ["100", "95", "87"])
        self.assertTrue(rows[0].startswith(' class="on">'))
        self.assertIn('<span class="tag">Serving</span><b>70.0</b>', rows[0])
        self.assertIn('<span class="muted small" aria-hidden="true">−4.7%</span><span class="sr">4.7% slower</span><b>66.7</b>', rows[1])
        self.assertIn('<span class="sr">12.9% slower</span><b>61.0</b>', rows[2])
        self.assertNotIn("Serving", rows[1] + rows[2])
        self.assertIn('aria-label="Server 1 layers 0–25, Server 2 layers 26–41, PC 3 layers 42–47"', rows[2])
        strip = [(c, round(float(w), 1)) for c, w in re.findall(r'--c:(#\w+);width:([\d.]+)%', rows[2])]
        self.assertEqual(strip, [("#34d399", 54.2), ("#60a5fa", 33.3), ("#fbbf24", 12.5)])

    def test_the_scoreboard_without_a_result_and_while_the_test_runs(self):
        """No result: one line and the button. While the test runs: what it does and the way to the Map, no button and
        no second stepper."""
        board = self.results("", apply_state())["pool-res-board"]["innerHTML"]
        self.assertIn('<p class="muted">No test yet.</p>', board)
        self.assertIn('data-again aria-disabled="false" title="Test and find the fastest setup">Test and find the fastest setup</button>', board)
        board = self.results("", fastest_state(running=True, step=2, doing="Measuring each PC: <PC 3>"))["pool-res-board"]["innerHTML"]
        self.assertIn('Finding the fastest setup: Measuring each PC: &lt;PC 3&gt;. <a href="#pool">Open the Map</a>', board)
        self.assertNotIn("data-again", board)
        self.assertNotIn("stepper", board)

    def test_test_again_opens_the_maps_confirm_step(self):
        """Test again opens the Map with the confirm step of the Map's own button; without a second ready PC it is off
        and opens nothing."""
        again = """globalThis.showTab = (t) => { els.tab = {innerHTML: t}; showPoolPage(t.split('/')[1]); };
            $('pool-res-board').onclick({target: {closest: (s) => (s === '[data-again]' ? {} : null)}});"""
        els = self.results(again, fastest_state())
        self.assertIn('title="Test and find the fastest setup">Test again</button>', els["pool-res-board"]["innerHTML"])
        self.assertEqual(els["tab"]["innerHTML"], "pool/map")
        self.assertIn('data-fast="go"', els["pool-map-side"]["innerHTML"])
        p = fastest_state()
        for pc in p["pcs"][1:]:
            pc["online"] = False
        els = self.results(again, p)
        self.assertIn('data-again aria-disabled="true" title="A second ready PC is needed."', els["pool-res-board"]["innerHTML"])
        self.assertIn('<p class="small muted">A second ready PC is needed.</p>', els["pool-res-board"]["innerHTML"])
        self.assertNotIn("tab", els)

    def test_the_scoreboard_says_when_the_last_test_failed_and_the_fastest_does_not_serve(self):
        """A last test that did not finish has the server's line under the top; a fastest setup that does not serve says
        so, and its button opens the Map's confirm step of the same layout. Neither line while it serves and the last
        test ended well."""
        line = "Step 2 failed: PC 3 could not start. Pool A serves, as before."
        back = """globalThis.showTab = (t) => { els.tab = {innerHTML: t}; showPoolPage(t.split('/')[1]); };
            $('pool-res-board').onclick({target: {closest: (s) => (s === '[data-back]' ? {} : null)}});"""
        els = self.results(back + "els.when = {innerHTML: clock(1764205200)};", fastest_state(result="failed", step=2, line=line, at=1764205200))
        board = els["pool-res-board"]["innerHTML"]
        self.assertIn(f'<p class="res-end">The last test did not finish ({els["when"]["innerHTML"]}). {line}</p>', board)
        self.assertIn("The fastest setup does not serve now. <button", board)
        self.assertEqual(els["tab"]["innerHTML"], "pool/map")
        self.assertIn('data-edit="go:"', els["pool-map-draft"]["innerHTML"])
        self.assertIn('data-n="32"', els["pool-map-strip"]["innerHTML"])
        board = self.results("", self.board_state())["pool-res-board"]["innerHTML"]
        self.assertNotIn("res-end", board)
        p = apply_state()
        p["fastest_run"] = {**NO_FAST, "result": "cancelled", "line": "Cancelled at step 1."}
        board = self.results("", p)["pool-res-board"]["innerHTML"]
        self.assertIn('<p class="muted">No result yet.</p>', board)
        self.assertIn("The last test did not finish. Cancelled at step 1.</p>", board)

    def test_more_holds_compare_and_share_closed(self):
        """Compare in turn and Share a result sit behind one closed More at the bottom of the page."""
        html = (WEB / "index.html").read_text(encoding="utf-8")
        more = block(html, '<details class="st-card wk-card res-fold" id="pool-res-more"><summary>More</summary>', "</details>")
        for part in ('id="pool-cmp"', 'id="pool-cmp-run"', "Share a result", 'id="pool-share-out"', 'id="pool-share-save"'):
            self.assertIn(part, more)
        page = block(html, 'id="pool-page-results"', 'id="pool-page-members"')
        self.assertLess(page.index('id="pool-res-board"'), page.index('id="pool-res-hist"'))
        self.assertLess(page.index('id="pool-res-hist"'), page.index('id="pool-res-more"'))

    def test_the_history_lists_each_kind_of_row(self):
        """One line per row, newest first: a benchmark with its pool, served requests and the quick tests of one time as
        one line with the slowest ping; a bar against the fastest prose; a refused benchmark without a figure, an old
        row muted and marked."""
        none = dict.fromkeys(SEEN)
        slow = {**link_row(), "a": S2, "b": PC3, "kind": "relayed", "ping_ms": 19.2, "mbit": [85.0, 290.0]}
        rows = [bench_row(), SERVED, link_row(), slow,
                bench_row(at=1764170000, result="refused", measured=none, diff=none, requests=[0, 0],
                          line="Server 2 is downloading a model: try again when it ends."),
                bench_row(at=1764160000, result="failed", measured={**none, "prose_tok_s": 23.1}, diff={**none, "prose_tok_s": -5.2},
                          line="Request 4 of 12 failed: the server's log says why."),
                bench_row(at=1764150000, old=True)]
        els = self.results("els.when = {innerHTML: history.rows.map((r) => clock(r.at))};", rows=rows)
        lines = els["pool-hist"]["innerHTML"].split("<li ")[1:]
        self.assertEqual([re.search(r'data-fig="(\d+)"', x).group(1) for x in lines], ["0", "1", "2", "4", "5", "6"])
        ok, served, links, refused, failed, old = lines
        self.assertIn(f'<span class="when">{els["when"]["innerHTML"][0]}</span><span class="what">Real benchmark · Pool A</span>', ok)
        self.assertIn('style="width:100%"></i></span><span class="fig">46.2 <small>tok/s</small>', ok)
        self.assertIn('<span class="what">Served requests</span>', served)
        self.assertIn('<span class="what">Quick test · 2 links</span><span></span><span class="fig">19.2 <small>ms</small>', links)
        self.assertIn('<span class="fig">–</span>', refused)
        self.assertIn('style="width:50%"', failed)
        self.assertTrue(old.startswith('class="bench old"'))
        self.assertIn('Real benchmark · Pool A <span class="pool-ex">Old</span>', old)
        self.assertNotIn("res-more", els["pool-hist"]["innerHTML"])

    def test_history_is_closed_and_a_line_opens_its_figures(self):
        """History and More start closed; a line opens under it: a benchmark its model and layout, links, estimate,
        figures, line and file to share, served requests no file, quick tests each link; pressed again it closes."""
        html = " ".join((WEB / "index.html").read_text(encoding="utf-8").split())
        self.assertIn('<details class="st-card wk-card res-fold" id="pool-res-hist"><summary>History</summary>', html)
        rows = [bench_row(line="Request <4> was slow."), SERVED, link_row(), {**link_row(), "a": S2, "b": PC3, "error": "no answer"}]
        els = self.results("""const press = (fig) => $('pool-hist').onclick({target: {closest: () => ({dataset: {fig}})}});
            press('0'); press('1'); press('2'); els.open = {innerHTML: $('pool-hist').innerHTML}; press('0');""", rows=rows)
        bench, served, links = els["open"]["innerHTML"].split("<li ")[1:]
        self.assertIn('data-fig="0" aria-expanded="true"', bench)
        for text in ("<p>Model A: Server 1 layers 0–29, Server 2 layers 30–47</p>", "<p>Direct, LAN · 0.4 ms · 949 / 952 Mbit/s</p>",
                     "<p>Estimated 38.8 to 53.5 tok/s · difference 0.0%</p>", "<span>Prose <b>46.2 tok/s</b></span>",
                     "<span>30K prompt <b>66.0 s</b></span>", "<p>Request &lt;4&gt; was slow.</p>", 'data-at="1764201600" data-share="0"'):
            self.assertIn(text, bench)
        self.assertIn("<span>Code <b>71.7 tok/s</b></span>", served)
        self.assertNotIn("data-share", served + links)
        self.assertIn("Server 1 to Server 2: Direct, LAN · 0.4 ms · 949 / 952 Mbit/s<br>Server 2 to PC 3: Test failed: no answer", links)
        self.assertIn('data-fig="0" aria-expanded="false"', els["pool-hist"]["innerHTML"])
        self.assertNotIn("Model A: Server 1", els["pool-hist"]["innerHTML"].split('data-fig="1"')[0])

    def test_a_focused_history_button_keeps_focus_across_a_redraw(self):
        """A poll that draws the page again, or a new history with a row on top, puts focus back on the same row's
        button; when that row's figures were closed by the new history, on the row's Figures button."""
        els = self.results("""const focused = [], on = (dataset) => { document.activeElement = {dataset}; };
            $('pool-hist').contains = () => true;
            $('pool-hist').querySelector = (s) => { const [, kind, at] = /^(?:\\[data-(\\w+)\\])?\\[data-at="(\\d+)"\\]$/.exec(s) || [];
              const there = !at || new RegExp(`data-at="${at}" data-${kind || '\\\\w+'}=`).test($('pool-hist').innerHTML);
              return there ? {focus() { focused.push(s); }} : null; };
            $('pool-hist').onclick({target: {closest: () => ({dataset: {fig: '0'}})}});
            on({share: '0', at: '1764201600'}); renderPoolState(poolState);
            on({fig: '1', at: '1764190000'}); history.rows.unshift(history.rows[0]); history.rows[0] = {...history.rows[0], at: 1764209000};
            await askHistory();
            on({share: '0', at: '1764201600'}); await askHistory();
            els.focused = {innerHTML: focused};""", rows=[bench_row(), SERVED])
        self.assertEqual(els["focused"]["innerHTML"], ['[data-share][data-at="1764201600"]', '[data-fig][data-at="1764190000"]',
                                                       '[data-at="1764201600"]'])

    def test_the_history_is_asked_when_the_page_opens(self):
        """Once when the page opens, not on a poll, and again when it opens after another page; an empty history and a
        failed call each say so in one line."""
        els = self.results("""poolAskedAt = 0; await loadPoolState(); poolAskedAt = 0; await loadPoolState(); const once = histAsked;
            showPoolPage('overview'); showPoolPage('results'); await settle(); els.asked = {innerHTML: [once, histAsked]};
            els.empty = {innerHTML: $('pool-hist').innerHTML};
            globalThis.fetch = async () => ({ok: false, status: 500}); showPoolPage('overview'); showPoolPage('results'); await settle();
            els.failed = {innerHTML: $('pool-hist').innerHTML};
            globalThis.fetch = async () => { throw new TypeError('timed out'); }; showPoolPage('overview'); showPoolPage('results'); await settle();""")
        self.assertEqual(els["asked"]["innerHTML"], [1, 2])
        self.assertIn(">No tests or benchmarks yet.<", els["empty"]["innerHTML"])
        failed = "The history could not be read from the server."
        self.assertIn(failed, els["failed"]["innerHTML"])
        self.assertIn(failed, els["pool-hist"]["innerHTML"])
        html = " ".join((WEB / "index.html").read_text(encoding="utf-8").split())
        self.assertIn('data-tab="pool/map">Map</button> <button class="st-tab" role="tab" id="pool-btn-results" '
                      'aria-controls="pool-page-results" aria-selected="false" data-tab="pool/results">Tests and results</button> '
                      '<button class="st-tab" role="tab" id="pool-btn-security"', html)

    def test_the_serving_card_runs_one_benchmark_behind_a_dialog(self):
        """The serving pool's card has the button and no draft has one; it opens a dialog that says what clients get
        meanwhile and how long it takes; Run sends {} once while it waits; each refusal shows the server's line escaped
        and keeps the dialog open and usable; 202 closes it."""
        p = {**apply_state(), "bench": dict(NO_BENCH)}
        answers = [[409, {"error": {"type": "bench_refused", "message": "The model is not loaded: send it a request, then run the benchmark."}}],
                   [409, {"error": {"type": "request_running", "message": "A request is being served. Try again in a moment."}}],
                   [409, {"error": {"type": "apply_running", "message": "A layout is being applied. Try again when it ends."}}],
                   [409, {"error": {"type": "settings_saving", "message": "Settings are being <saved>."}}],
                   [500, {"error": {"message": "Nothing was run: bench.json could not be written beside the cluster file."}}],
                   [404, {}], [202, {"ok": True}]]
        els = self.render_state(p, f"""const answers = {json.dumps(answers)}, sent = [], seen = [], during = [];
            globalThis.fetch = async (url, opts) => {{ if (url === 'pool') return {{ok: true, text: async () => JSON.stringify(poolState)}};
              sent.push([url, opts.method, opts.body]); during.push([$('pool-bench-go')['aria-disabled'], $('pool-bench-go').textContent]);
              const a = answers.shift(); return {{ok: a[0] < 300, status: a[0], json: async () => a[1]}}; }};
            $('pool-maps').onclick({{target: {{closest: (s) => (s === '[data-bench]' ? {{dataset: {{bench: ''}}}} : null)}}}});
            els.title = {{innerHTML: [$('pool-bench-title').innerHTML, $('pool-bench').open]}};
            for (let i = 0; i < 6; i++) {{ await $('pool-bench-go').onclick();
              seen.push([$('pool-bench-note').innerHTML, $('pool-bench').open, $('pool-bench-go')['aria-disabled'], $('pool-bench-go').textContent]); }}
            const first = $('pool-bench-go').onclick(); await $('pool-bench-go').onclick(); await first;
            els.seen = {{innerHTML: seen, sent, during, open: $('pool-bench').open}};""")
        cards = els["pool-maps"]["innerHTML"].split('class="st-card wk-card"')
        self.assertEqual([("data-bench" in c) for c in cards[1:]], [True, False])
        self.assertIn(">Run a real benchmark<", cards[1])
        self.assertEqual(els["title"]["innerHTML"], ["Run a real benchmark of Serving now?", True])
        text = " ".join(els["pool-bench-text"]["innerHTML"].split())
        for words in ('every other request gets "try again in a few minutes"', "stops after 15 minutes at most", "Nothing is stopped or applied."):
            self.assertIn(words, text)
        usable = [True, "false", "Run benchmark"]
        self.assertEqual(els["seen"]["innerHTML"], [
            ["The model is not loaded: send it a request, then run the benchmark.", *usable],
            ["A request is being served. Try again in a moment.", *usable],
            ["A layout is being applied. Try again when it ends.", *usable],
            ["Settings are being &lt;saved&gt;.", *usable],
            ["Nothing was run: bench.json could not be written beside the cluster file.", *usable],
            ["The server could not start the benchmark (status 404).", *usable]])
        self.assertEqual(els["seen"]["sent"], [["pool/bench", "POST", "{}"]] * 7)
        self.assertEqual(els["seen"]["during"], [["true", "Checking…"]] * 7)
        self.assertFalse(els["seen"]["open"])

    def test_one_pc_alone_or_a_pool_that_does_not_serve_gets_a_line(self):
        """A serving pool of one PC alone gets the line of this build and no button; so does a pool the Overview reads as
        not serving, with its own line.  Compare says the same instead of its form.  Only the one-PC card points to
        the Map."""
        gone = {**apply_state(), "bench": dict(NO_BENCH)}
        gone["serving"]["workers"] = {S2: "gone"}
        for p, line in ((chain_state(1), "One PC alone is not benchmarked in this build."),
                        (gone, "A benchmark runs only while the pool serves.")):
            with self.subTest(line=line):
                els = self.render_state(p, "els.maps = {innerHTML: $('pool-maps').innerHTML}; showPoolPage('results');")
                for html in (els["maps"]["innerHTML"], els["pool-cmp"]["innerHTML"]):
                    self.assertIn(f'<p class="muted small wk-note">{line}</p>', html)
                    self.assertNotIn("data-bench", html)
                self.assertEqual('href="#pool/map"' in els["maps"]["innerHTML"], p is not gone)

    def test_the_card_shows_the_newest_current_benchmark_of_its_layout(self):
        """The serving card's figures get a Benchmark column from the newest row of its layout that is not old, with the
        difference to the estimate and when it ran; an old row or a row of another layout gives no column."""
        def card(rows):
            return self.results("showPoolPage('overview'); els.when = {innerHTML: clock(1764201600)};", rows=rows)

        els = card([bench_row(old=True, at=1764209000), bench_row(layout={"pcs": [S1, S2], "cuts": [32]}, at=1764205000),
                    bench_row(), bench_row(at=1764100000, measured={**SEEN, "prose_tok_s": 30.0})])
        first = els["pool-maps"]["innerHTML"].split('class="st-card wk-card"')[1]
        self.assertIn('<th class="num">Benchmark</th>', first)
        self.assertIn('46.2 tok/s <span class="pool-trust m">Measured</span><span class="wk-sub muted small">0.0%</span>', first)
        self.assertIn('71.7 tok/s <span class="pool-trust m">Measured</span><span class="wk-sub muted small">+2.4%</span>', first)
        self.assertIn('0.47 s <span class="pool-trust m">Measured</span><span class="wk-sub muted small">-4.1%</span>', first)
        self.assertIn(f"Benchmark: the real benchmark at {els['when']['innerHTML']}, with its difference to the estimate.", first)
        self.assertNotIn("30.0", first)
        for rows in ([bench_row(old=True)], [bench_row(layout={"pcs": [S1, S2], "cuts": [32]})], []):
            with self.subTest(rows=len(rows)):
                self.assertNotIn("Benchmark", card(rows)["pool-maps"]["innerHTML"].replace("Press Benchmark", ""))

    def test_the_card_has_its_benchmark_after_a_reload_on_the_overview(self):
        """The history is asked once when the first pool data comes, so the serving card has its Benchmark column with no
        visit to Tests and results; a poll with new data does not ask again, and a reload on Tests and results asks once."""
        for page in ("overview", "results"):
            with self.subTest(page=page):
                els = self.run_page(f"""const history = {{v: 1, rows: [{json.dumps(bench_row())}]}}; let histAsked = 0, n = 0;
                    globalThis.fetch = async (url) => {{ if (url === 'pool/history') {{ histAsked++; return {{ok: true, status: 200, json: async () => history}}; }}
                      return {{ok: true, text: async () => JSON.stringify({{...{json.dumps(apply_state())}, n: ++n}})}}; }};
                    const settle = () => new Promise((r) => setTimeout(r, 5));
                    poolPage = '{page}'; await loadPoolState(); await settle(); poolAskedAt = 0; await loadPoolState(); await settle();
                    els.asked = {{innerHTML: [histAsked, n]}};""")
                self.assertEqual(els["asked"]["innerHTML"], [1, 2])
                self.assertIn('<th class="num">Benchmark</th>', els["pool-maps"]["innerHTML"])

    def test_each_step_of_a_benchmark_and_a_comparison(self):
        """GET pool's bench as another browser sees it: which layout of how many, the step, request n of the total and the
        time so far on the Overview and on Tests and results, with Cancel, the pages not drawn again and GET pool asked
        every second; the line is written only when it changes."""
        run = {**NO_BENCH, "running": True, "pool": "Serving now", "layouts": 1, "layout": 1}
        steps = [{**run, "kind": "one", "seconds": 0},
                 {**run, "kind": "one", "step": "bench", "request": 3, "requests": 12, "seconds": 75},
                 {**run, "kind": "compare", "step": "apply", "pool": "Pool B", "layouts": 3, "seconds": 20},
                 {**run, "kind": "compare", "step": "bench", "pool": "Cut at 24", "layout": 2, "layouts": 3, "request": 5,
                  "requests": 12, "seconds": 400},
                 {**run, "kind": "compare", "step": "restore", "layout": 1, "layouts": 3, "seconds": 900}]
        states = [{**apply_state(), "bench": b} for b in steps]
        els = self.render_state(apply_state(), f"""const states = {json.dumps(states)}, seen = []; let body, asked = 0;
            const shown = (w) => $(`pool-bench-${{w}}-line`).innerHTML + $(`pool-bench-${{w}}-time`).textContent;
            globalThis.fetch = async () => {{ asked++; return {{ok: true, text: async () => body}}; }};
            body = JSON.stringify(states[0]); poolAskedAt = 0; await loadPoolState(); els['pool-maps'].innerHTML = 'kept'; $('pool-bench-over-line').innerHTML = 'kept';
            body = JSON.stringify({{...states[0], bench: {{...states[0].bench, seconds: 1}}}}); poolAskedAt = 0; await loadPoolState(); els.tick = {{innerHTML: shown('over')}};
            for (const s of states) {{ body = JSON.stringify(s); poolAskedAt = Date.now() - 1500; await loadPoolState();
              seen.push([shown('over'), shown('res') === shown('over'), $('pool-bench-over').hidden, $('pool-bench-over-stop').hidden, $('pool-bench-res-stop').hidden]); }}
            els.seen = {{innerHTML: seen, asked, maps: els['pool-maps'].innerHTML}};""")
        self.assertEqual(els["tick"]["innerHTML"], "kept · 1 s so far")
        shown = [False, False, False]
        self.assertEqual(els["seen"]["innerHTML"], [
            ["kept · 0 s so far", False, *shown],
            ["Benchmark of Serving now: request 3 of 12 · 1 min 15 s so far", True, *shown],
            ["Comparison, layout 1 of 3, Pool B: applying it · 20 s so far", True, *shown],
            ["Comparison, layout 2 of 3, Cut at 24: benchmarking, request 5 of 12 · 6 min 40 s so far", True, *shown],
            ["Comparison: putting Serving now back · 15 min 0 s so far", True, *shown]])
        self.assertEqual((els["seen"]["asked"], els["seen"]["maps"]), (7, "kept"))
        starting = self.render_state({**apply_state(), "bench": steps[0]}, "showPoolBench(poolState.bench);")
        self.assertEqual(starting["pool-bench-over-line"]["innerHTML"] + starting["pool-bench-over-time"]["textContent"],
                         "Benchmark of Serving now: starting · 0 s so far")

    def test_a_comparison_just_started_draws_no_count_it_does_not_have(self):
        """Right after the 202 the page knows only that a comparison runs: it says it is starting, with no layout count,
        until an answer brings the counts."""
        els = self.compare("pick(0); act('run'); await $('pool-bench-go').onclick();")
        self.assertEqual(els["pool-bench-over-line"]["innerHTML"], "Comparison: starting")

    def test_cancel_asks_the_server_to_stop(self):
        """Cancel sends POST pool/bench/cancel once and says what happens next in the step the run is in, and waits
        until the run ends; a refusal shows the server's line and Cancel is usable again."""
        def press(kind, answer, **step):
            p = {**apply_state(), "bench": {**NO_BENCH, "running": True, "kind": kind, "pool": "Pool B", "seconds": 3,
                                            "step": "bench", **step}}
            return self.render_state(p, f"""const sent = []; globalThis.fetch = async (url, opts) => {{ sent.push([url, opts.method]);
                  return {{ok: {json.dumps(answer[0])} === 200, status: {answer[0]}, json: async () => ({json.dumps(answer[1])})}}; }};
                showPoolBench(poolState.bench); const first = $('pool-bench-res-stop').onclick(); await $('pool-bench-over-stop').onclick(); await first;
                els.seen = {{innerHTML: [$('pool-bench-over-note').innerHTML, $('pool-bench-res-note').innerHTML, $('pool-bench-over-stop')['aria-disabled']], sent}};""")["seen"]

        one = press("one", [200, {"ok": True}])
        self.assertEqual(one["innerHTML"], ["Cancelling: the request that runs stops now."] * 2 + ["true"])
        self.assertEqual(one["sent"], [["pool/bench/cancel", "POST"]])
        back = ", then the layout that served is put back."
        for step, layout, note in (("apply", 1, f"Cancelling: a layout that is being applied is finished first{back}"),
                                   ("bench", 2, f"Cancelling: the request that runs stops now{back}"),
                                   ("bench", 3, "Cancelling: the request that runs stops now."),
                                   ("apply", 3, "Cancelling: a layout that is being applied is finished first."),
                                   ("restore", 3, "Cancelling: the layout that served is already being put back."),
                                   (None, 0, "Cancelling: nothing has started yet, so it stops now.")):
            many = press("compare", [200, {"ok": True}], step=step, layout=layout, layouts=3 if layout else 0)
            self.assertEqual(many["innerHTML"][0], note)
        idle = press("one", [409, {"error": {"type": "bench_idle", "message": "No benchmark is <running>."}}])
        self.assertEqual(idle["innerHTML"], ["No benchmark is &lt;running&gt;."] * 2 + ["false"])

    def test_each_result_as_a_banner(self):
        """ok and cancelled plain, failed and capped a warning, not restored, down and cut off an error, each with when it
        ended and the server's line escaped; after a reload the two warnings and the three errors stay, as they look when
        watched.  A run that ends asks for the history again."""
        ended = [("ok", "The comparison ran: Pool A serves again."), ("cancelled", "The benchmark was cancelled at request 2 of 12."),
                 ("failed", "Request 4 of 12 failed: the server's log says why."),
                 ("capped", "Request 9 of 12 took longer than 300 s, so the benchmark stopped there."),
                 ("not restored", "Pool A could not be put back after the comparison: Server 2 <did not start>. Cut at 24 serves now."),
                 ("down", "Pool A could not start, and the old layout did not come back either. Nothing serves now."),
                 ("cut off", "A comparison was cut off when the server stopped, so the last layout it applied may still serve.")]
        states = [{**NO_BENCH, "kind": "compare", "pool": "Pool A", "result": r, "line": line, "at": 1764201600} for r, line in ended]
        running = {**NO_BENCH, "running": True, "kind": "compare", "pool": "Pool A", "seconds": 5}
        script = f"""const seen = [];
            for (const b of {json.dumps(states)}) {{ poolState.bench = b; showPoolBench(b);
              seen.push([$('pool-bench-over-line').innerHTML, $('pool-bench-over').className, $('pool-bench-over').hidden, $('pool-bench-res').hidden]); }}
            els.seen = {{innerHTML: seen, when: clock(1764201600)}};"""
        fresh = self.results(script)["seen"]
        watched = self.results(f"poolState.bench = {json.dumps(running)}; showPoolBench(poolState.bench); {script} els.asked = {{innerHTML: histAsked}};")
        when = fresh["when"]
        lines = [f"At {when}: " + esc(line) for _, line in ended]
        self.assertEqual([s[0] for s in watched["seen"]["innerHTML"]], lines)
        self.assertEqual([s[1] for s in watched["seen"]["innerHTML"]],
                         ["pool-banner", "pool-banner", "pool-banner back", "pool-banner back"] + ["pool-banner down"] * 3)
        self.assertEqual({(s[2], s[3]) for s in watched["seen"]["innerHTML"]}, {(False, False)})
        self.assertEqual([s[2] for s in fresh["innerHTML"]], [True] * 2 + [False] * 5)
        self.assertEqual([s[:2] for s in fresh["innerHTML"][2:]], [s[:2] for s in watched["seen"]["innerHTML"][2:]])
        self.assertEqual(watched["asked"]["innerHTML"], 2)

    def test_no_apply_banner_for_a_comparisons_turns(self):
        """While a comparison runs, GET pool's apply moves with its turns but only the comparison's progress shows; after it
        the apply of its last turn shows no banner either.  A later apply shows its own, and so does an apply beside a
        single benchmark, or a cut-off apply.  A comparison that ends down shows its own banner only, not its turn's too."""
        turn = {**NO_APPLY, "running": True, "pool": "Cut at 24", "step": "stopping", "done": 1, "steps": 4, "step_s": 2}
        comparing = {**NO_BENCH, "running": True, "kind": "compare", "pool": "Cut at 24", "step": "apply", "layout": 1, "layouts": 2, "seconds": 9}
        done = {**NO_BENCH, "kind": "compare", "result": "ok", "line": "The comparison ran: Serving now serves again.", "at": 1764201700}
        applied = {**NO_APPLY, "pool": "Serving now", "result": "applied", "line": "Serving now serves now.", "at": 1764201690}
        later = {**applied, "pool": "Pool B", "line": "Pool B serves now.", "at": 1764201800}
        one = {**NO_BENCH, "running": True, "kind": "one", "pool": "Pool B", "seconds": 3}
        cut = {**NO_APPLY, "result": "down", "line": "An apply was cut off when the server stopped.", "at": 1764201600}
        down = {**NO_APPLY, "pool": "Cut at 24", "result": "down", "line": "Cut at 24 could not start. Nothing serves now.", "at": 1764201690}
        cases = [(turn, comparing, True), (applied, done, True), (later, done, False), (applied, one, False),
                 (cut, {**done, "result": "cut off", "at": 1764201600}, False), (down, {**done, "result": "down", "line": down["line"]}, True)]
        for a, b, hidden in cases:
            with self.subTest(apply=a["line"], bench=b["kind"]):
                els = self.render_state({**apply_state(), "apply": a, "bench": b}, "showPoolApply(poolState.apply); showPoolBench(poolState.bench);")
                self.assertEqual((els["pool-apply-over"]["hidden"], els["pool-apply-lay"]["hidden"]), (hidden, hidden))
        self.assertFalse(self.render_state({**apply_state(), "apply": turn, "bench": comparing}, "showPoolBench(poolState.bench);")["pool-bench-over"]["hidden"])

    def compare(self, after: str, p: dict | None = None, rows: list | None = None) -> dict:
        """Tests and results opened on `p` (apply_state() by default) with the planner's best at cut 32 and GET
        pool/history answering `rows`; pick(i, on), cut(j, value) and act(cmp, i) work the Compare card, and sent holds
        every POST."""
        best = {**estimate(), "layout": {"pcs": [S1, S2], "cuts": [32]}}
        return self.render_state({"bench": dict(NO_BENCH), **(p or apply_state())}, f"""const sent = [], history = {json.dumps({"v": 1, "rows": rows or []})};
            globalThis.fetch = async (url, opts) => {{ if (url === 'pool') return {{ok: true, text: async () => JSON.stringify(poolState)}};
              if (url === 'pool/history') return {{ok: true, status: 200, json: async () => history}};
              sent.push([url, JSON.parse(opts.body)]);
              if (url === 'pool/estimate') return {{ok: true, status: 200, json: async () => ({{estimates: [{json.dumps(best)}]}})}};
              return {{ok: true, status: 202, json: async () => ({{ok: true}})}}; }};
            const settle = (ms = 5) => new Promise((r) => setTimeout(r, ms));
            $('pool-hist').querySelector = () => ({{focus() {{}}}});
            const pick = (i, checked = true) => $('pool-cmp').oninput({{target: {{dataset: {{pick: String(i)}}, checked}}}});
            const cut = (j, value) => $('pool-cmp').oninput({{target: {{dataset: {{cut: String(j)}}, value: String(value)}}}});
            const act = (cmp, i = 0) => $('pool-cmp').onclick({{target: {{closest: () => ({{dataset: {{cmp, i: String(i)}}}})}}}});
            showPoolPage('results'); await settle();
            {after}""")

    def test_compare_sends_the_serving_layout_the_best_and_an_own_cut(self):
        """The card offers the planner's best (asked for the serving PCs), each saved pool Apply would take and the
        serving layout, always in and measured last; with the best ticked and cut 24 added, the dialog names every layout
        in the order they run, says the pool is down and for how long, and Compare sends all three."""
        els = self.compare("""els.list = {innerHTML: $('pool-cmp').innerHTML}; pick(0); cut(0, 24); act('add'); act('run');
            els.dialog = {innerHTML: [$('pool-bench-title').innerHTML, $('pool-bench-text').innerHTML, $('pool-bench').open, $('pool-bench-go').textContent]};
            await $('pool-bench-go').onclick(); els.sent = {innerHTML: sent};""")
        first = els["list"]["innerHTML"]
        self.assertEqual(re.findall(r"<b>(.*?)</b>", first), ["Planner&#39;s best", "Pool B", "Serving now"])
        self.assertIn('data-pick="2" checked disabled', first)
        self.assertNotIn('data-pick="0" checked', first)
        self.assertIn("Server 1 layers 0–31, Server 2 layers 32–47", first)
        self.assertIn('data-cut="0" value="30"', first)
        title, text, opened, go = els["dialog"]["innerHTML"]
        self.assertEqual((title, opened, go), ("Compare 3 layouts?", True, "Compare"))
        self.assertEqual(re.findall(r"<li><b>(.*?)</b>", text), ["Planner&#39;s best", "Cut at 24", "Serving now"])
        for words in ("a minute or two per layout", "The pool is down while each layout is applied and answers no client until the comparison ends",
                      "Serving now is measured last, so the layout serving now is put back at the end."):
            self.assertIn(words, " ".join(text.split()))
        self.assertNotIn("neighbours' certificates", text)
        layouts = [{"name": "Planner's best", "pcs": [S1, S2], "cuts": [32]}, {"name": "Cut at 24", "pcs": [S1, S2], "cuts": [24]},
                   {"name": "Serving now", "pcs": [S1, S2], "cuts": [30]}]
        self.assertEqual(els["sent"]["innerHTML"], [["pool/estimate", {"rows": [{"pcs": [S1, S2], "cuts": "best"}]}],
                                                    ["pool/bench", {"layouts": layouts}]])
        self.assertFalse(els["pool-bench"]["open"])

    def test_compare_adds_a_layout_of_other_pcs(self):
        """Server 2 unticked alone is not added; with PC 3 ticked the planner's best for Server 1 and PC 3 fills the cut,
        Add lists the layout after PC 3, and Compare sends it before the serving layout.  With no best a line says
        to check the cuts."""
        member = "(id, checked) => $('pool-cmp').oninput({target: {dataset: {member: id}, checked}})"
        els = self.compare(f"""const tick = {member}, notes = [];
            const was = globalThis.fetch, mine = {json.dumps({"pcs": [S1, PC3], "cuts": [20]})};
            globalThis.fetch = async (url, opts) => url === 'pool/estimate' && JSON.parse(opts.body).rows[0].pcs.includes({json.dumps(PC3)})
              ? (sent.push([url, JSON.parse(opts.body)]), {{ok: true, status: 200, json: async () => ({{estimates: [{{ok: true, layout: mine}}]}})}})
              : was(url, opts);
            tick({json.dumps(S2)}, false); act('add'); notes.push($('pool-cmp-note').innerHTML);
            tick({json.dumps(PC3)}, true); notes.push($('pool-cmp').innerHTML.includes('Asking the planner')); await settle();
            els.card = {{innerHTML: $('pool-cmp').innerHTML}}; act('add'); notes.push($('pool-cmp').innerHTML.includes('are filled in'));
            act('run'); await $('pool-bench-go').onclick();
            els.sent = {{innerHTML: sent}}; els.notes = {{innerHTML: notes}};""")
        self.assertEqual(els["notes"]["innerHTML"], ["One PC alone is not benchmarked in this build.", True, False])
        self.assertIn('data-cut="0" value="20"', els["card"]["innerHTML"])
        self.assertIn("The planner's best cuts for these PCs are filled in.", els["card"]["innerHTML"])
        self.assertEqual(els["sent"]["innerHTML"][-2:], [
            ["pool/estimate", {"rows": [{"pcs": [S1, PC3], "cuts": "best"}]}],
            ["pool/bench", {"layouts": [{"name": "PC 3, cut at 20", "pcs": [S1, PC3], "cuts": [20]},
                                        {"name": "Serving now", "pcs": [S1, S2], "cuts": [30]}]}]])
        even = self.compare(f"const tick = {member}; tick({json.dumps(S2)}, false); tick({json.dumps(PC3)}, true); await settle();")
        self.assertIn("The planner has no best cuts for these PCs yet. Check the cuts, then press Add.", even["pool-cmp"]["innerHTML"])

    def test_the_layout_builder_refuses_what_it_cannot_add(self):
        """Add does nothing while the planner is asked; a layout equal to a listed one is refused; a ticked PC that is
        no longer approved is unticked with its cut field."""
        member = "(id, checked) => $('pool-cmp').oninput({target: {dataset: {member: id}, checked}})"
        els = self.compare(f"""const tick = {member}, seen = [];
            tick({json.dumps(S2)}, false); tick({json.dumps(PC3)}, true);
            seen.push(/data-cmp="add" aria-disabled="true"/.test($('pool-cmp').innerHTML)); act('add');
            seen.push($('pool-cmp').innerHTML.includes('PC 3, cut at')); await settle();
            cut(0, 24); act('add'); seen.push($('pool-cmp-note').innerHTML);
            poolState.pcs[2].approved = false; drawCompare(); els.card = {{innerHTML: $('pool-cmp').innerHTML}};
            els.seen = {{innerHTML: seen}};""")
        self.assertEqual(els["seen"]["innerHTML"], [True, False, "That layout is already in the list."])
        self.assertNotIn("data-cut=", els["card"]["innerHTML"])
        self.assertNotIn("PC 3 starts at layer", els["card"]["innerHTML"])

    def test_the_dialogs_say_only_what_the_servers_caps_allow(self):
        """Every number in both dialogs comes from the server's caps: a benchmark stops after RUN_S, the main's engine is
        waited for MAIN_READY_S and each other PC's worker CALL_S, so a layout of k PCs can take (k - 1) CALL_S +
        MAIN_READY_S + RUN_S and a comparison the sum of its layouts.  When a cap changes, this test fails."""
        worker, main, run = pool_apply.CALL_S / 60, pool_apply.MAIN_READY_S / 60, pool_bench.RUN_S / 60

        def numbers_in(html):
            return [float(n) for n in re.findall(r"\d+", html.replace("Server 1", ""))]

        one = self.render_state({**apply_state(), "bench": dict(NO_BENCH)}, "openOneBench();")
        self.assertEqual(numbers_in(one["pool-bench-text"]["innerHTML"]), [run])
        self.assertIn("It takes a few minutes", one["pool-bench-text"]["innerHTML"])
        p = apply_state()
        p["pools"].append({"name": "Pool C", "model": "Model A", "pcs": [S1, S2, PC3], "cuts": [16, 32], "path": "chain",
                           "applied": False, "estimate": None, "measured": None})
        els = self.compare("pick(2); act('run');", p)
        text = " ".join(els["pool-bench-text"]["innerHTML"].split("</ol>")[1].split())
        three, two = 2 * worker + main + run, worker + main + run
        self.assertEqual(numbers_in(text), [main, worker, run, 3, three, 2, three + two])
        for words in ("Usually an apply takes a minute or two and a benchmark a few minutes.",
                      "A PC that is slow to start, one that loads the model from a USB drive say, can stretch that:",
                      "longer still if a PC is slow to stop or a start fails and the layout before it is started again.",
                      "When this is started on the main PC or from its LAN, the main PC gives each worker in the "
                      "chain its chain neighbours' certificates. From then on those neighbours can drive that worker's "
                      "engine, until they are removed from the pool."):
            self.assertIn(words, text)

    def test_compare_takes_two_to_four_layouts_with_cuts_that_fit(self):
        """A cut outside the model or not a number, or the layout that serves again, is not added and says why; at four
        layouts Add and the boxes not ticked are disabled and a fifth is not added; Remove takes an added one away; Compare
        with the serving layout alone opens nothing and says why."""
        els = self.compare("""const seen = [], note = () => $('pool-cmp-note').innerHTML;
            act('run'); seen.push([note(), Boolean($('pool-bench').open)]);
            for (const v of [0, 48, 'x', 30]) { cut(0, v); act('add'); seen.push(note()); }
            cut(0, 24); act('add'); pick(0); pick(1); seen.push([note(), /data-cmp="add" aria-disabled="true"/.test($('pool-cmp').innerHTML)]);
            cut(0, 20); act('add'); seen.push(note());
            els.full = {innerHTML: $('pool-cmp').innerHTML}; act('remove', 0); seen.push(note());
            els.seen = {innerHTML: seen};""")
        seen = els["seen"]["innerHTML"]
        self.assertEqual(seen[0], ["Pick at least one more layout to compare with the one that serves.", False])
        self.assertEqual(seen[1:4], ["Each start must be higher than the one before and at most 47."] * 3)
        self.assertEqual(seen[4], "That layout is already in the list.")
        self.assertEqual(seen[5], ["", True])
        self.assertEqual(seen[6], "A comparison takes at most four layouts.")
        self.assertEqual(re.findall(r"<b>(.*?)</b>", els["full"]["innerHTML"]), ["Planner&#39;s best", "Pool B", "Cut at 24", "Serving now"])
        self.assertNotIn("Cut at", els["pool-cmp"]["innerHTML"])
        p = {**apply_state(), "pools": apply_state()["pools"] + [{"name": "Pool C", "model": "Model A", "pcs": [S2, PC3], "cuts": [24],
                                                                   "path": "chain", "applied": False, "estimate": None, "measured": None}]}
        self.assertNotIn("Pool C", self.compare("", p)["pool-cmp"]["innerHTML"])

    def test_a_run_that_starts_with_focus_in_compare_draws_its_line(self):
        """Focus in Compare's form when a benchmark starts: the form gives way to the benchmark's line with nothing left to
        focus, and the page goes on."""
        els = self.compare("""document.activeElement = {dataset: {cmp: 'run'}}; $('pool-cmp').contains = () => true; $('pool-cmp').querySelector = () => null;
            poolState.bench = {running: true, kind: 'compare'}; showPoolBench(poolState.bench); els.done = {innerHTML: true};""")
        self.assertTrue(els["done"]["innerHTML"])
        self.assertIn("A benchmark is running. Try again when it ends.", els["pool-cmp"]["innerHTML"])

    def test_a_comparison_that_starts_hands_focus_to_its_cancel(self):
        """The dialog closes on the 202 and Compare in turn is gone by then, so focus goes to the progress line's Cancel."""
        els = self.compare("""$('pool-bench-res-stop').focus = () => { els.focused = {innerHTML: 'cancel'}; };
            pick(0); act('run'); await $('pool-bench-go').onclick(); $('pool-bench').onclose();""")
        self.assertEqual(els["focused"]["innerHTML"], "cancel")
        self.assertFalse(els["pool-bench-res-stop"]["hidden"])

    def test_compare_never_uses_a_name_twice(self):
        """A saved pool called as the serving layout or as an added cut gets a number after its name, and so does the
        body that is sent."""
        for name, more, names in (("Serving now", "", ["Planner&#39;s best", "Serving now (2)", "Serving now"]),
                                  ("Cut at 24", "cut(0, 24); act('add');", ["Planner&#39;s best", "Cut at 24", "Cut at 24 (2)", "Serving now"])):
            with self.subTest(name=name):
                p = apply_state()
                p["pools"][0]["name"] = name
                els = self.compare(f"{more} pick(1); els.list = {{innerHTML: $('pool-cmp').innerHTML}}; act('run');"
                                   "await $('pool-bench-go').onclick(); els.sent = {innerHTML: sent.at(-1)};", p)
                self.assertEqual(re.findall(r"<b>(.*?)</b>", els["list"]["innerHTML"]), names)
                self.assertIn("A benchmark is running. Try again when it ends.", els["pool-cmp"]["innerHTML"])
                sent = [x["name"] for x in els["sent"]["innerHTML"][1]["layouts"]]
                self.assertEqual(len(sent), len(set(sent)))

    def test_an_added_cut_is_named_within_the_servers_limit(self):
        """The name the page makes for added cuts is whole up to the server's limit for a name and past it leaves its last
        cuts out, so the comparison's body never carries a name the server refuses."""
        p = chain_state(8)
        p["pools"][0]["cuts"] = [6, 12, 18, 24, 30, 36, 42]

        def add(cuts):
            return "".join(f"cut({j}, {c});" for j, c in enumerate(cuts)) + "act('add');"

        els = self.compare(add([9, 20, 30, 40, 44, 45, 46]) + add([10, 20, 30, 40, 44, 45, 46])
                           + "act('run'); await $('pool-bench-go').onclick(); els.sent = {innerHTML: sent.at(-1)};", p)
        names = [x["name"] for x in els["sent"]["innerHTML"][1]["layouts"]][:2]
        self.assertEqual(names, ["Cut at 9, 20, 30, 40, 44, 45, 46", "Cut at 10, 20, 30, 40, 44, 45, …"])
        self.assertEqual([len(n) for n in names], [pools.NAME_MAX] * 2)

    def test_the_last_comparison_side_by_side(self):
        """The rows of the newest run with more than one row, in the order they ran, each layout's figures with its
        layers, and a layout that was refused with its line instead of figures.  A 30K prompt left out of a run that
        finished reads "Left out", one missing from a run that stopped early "Not run"."""
        run, none = 1764200000, dict.fromkeys(SEEN)
        rows = [bench_row(at=run + 900, run=run + 800, pool="Alone"),
                bench_row(at=run + 600, run=run, pool="Serving now", result="capped", measured={**SEEN, "prompt_30k_s": None}),
                bench_row(at=run + 400, run=run, pool="Cut at 24", layout={"pcs": [S1, S2], "cuts": [24]},
                          measured={**SEEN, "prose_tok_s": 40.5, "prompt_30k_s": None}),
                bench_row(at=run + 100, run=run, pool="Pool B", layout={"pcs": [S1, PC3], "cuts": [24]}, result="refused",
                          measured=none, diff=none, line="PC 3 does not answer: start its agent, then try again.")]
        els = self.compare("els.when = {innerHTML: clock(%d)};" % run, rows=rows)
        html = els["pool-cmp-run"]["innerHTML"]
        self.assertIn(f"Last comparison, {els['when']['innerHTML']}", html)
        self.assertEqual(re.findall(r'<th class="num">(.*?)</th>', html), ["Pool B", "Cut at 24", "Serving now"])
        self.assertNotIn("Alone", html)
        prose = row(html, "Prose")
        self.assertEqual(re.findall(r'<td class="num">(.*?)</td>', prose),
                         ["–", '40.5 tok/s <span class="pool-trust m">Measured</span>', '46.2 tok/s <span class="pool-trust m">Measured</span>'])
        self.assertEqual(re.findall(r'<td class="num">(.*?)</td>', row(html, "30K prompt"))[1:],
                         ['<span class="muted" title="The 30K prompt is sent only when every link between neighbouring PCs is a LAN and '
                          "the engine's context holds it.\">Left out</span>", 'Not run <span class="pool-trust n">Needs test</span>'])
        self.assertIn("Server 1 layers 0–23, PC 3 layers 24–47", row(html, "Layout"))
        self.assertIn(">PC 3 does not answer: start its agent, then try again.<", row(html, "Result"))

    def test_save_apply_and_members_during_a_benchmark(self):
        """While a comparison runs the Layout's Save and Apply and the Members actions each say the server's line without a
        request; a Save the server refuses with a busy line shows that line, and a stale one still asks to reload; a link
        test refused for a benchmark says so."""
        busy = "A benchmark is running. Try again when it ends."
        els = self.apply_page(f"""const sent = [], lines = []; let answer;
            globalThis.fetch = async (url, opts) => {{ sent.push(url); return {{ok: false, status: 409, json: async () => answer}}; }};
            poolState.bench = {{...{json.dumps(NO_BENCH)}, running: true, kind: 'compare'}};
            openApply(); lines.push($('pool-lay-note').innerHTML); await saveLayout(); lines.push($('pool-lay-note').innerHTML, membersRefusal());
            els.during = {{innerHTML: [...lines], sent: [...sent]}}; poolState.bench = {json.dumps(NO_BENCH)}; lines.length = 0;
            for (const a of [{{type: 'bench_running', message: '{busy}'}}, {{type: 'layout_stale', message: 'stale'}}]) {{
              answer = {{error: a}}; await saveLayout(); lines.push($('pool-lay-note').innerHTML); }}
            answer = {{error: {{type: 'bench_running', message: '{busy}'}}}}; const note = {{textContent: ''}};
            await startPoolCheck({{}}, {{nextElementSibling: note}}); lines.push(note.textContent);
            els.after = {{innerHTML: lines, sent}};""")
        self.assertEqual(els["during"]["innerHTML"], [busy] * 3)
        self.assertEqual(els["during"]["sent"], [])
        self.assertEqual(els["after"]["innerHTML"], [busy, "The pool changed since this page read it. Reload the page and try again.", busy])

    def share(self, after: str, rows: list, answer: list, p: dict | None = None) -> dict:
        """Tests and results on `p` with `rows` in the history and GET pool/share answering [status, body]; open(i) opens
        a row's figures and press(i) its "Show the file to share", urls holds every request after the page opened, and
        the browser's download is stood in for (saved holds what was saved)."""
        return self.results(f"""const urls = [], saved = [];
            globalThis.fetch = async (url) => {{ urls.push(url); return {{ok: {answer[0]} === 200, status: {answer[0]}, json: async () => ({json.dumps(answer[1])})}}; }};
            globalThis.URL = {{createObjectURL: (b) => {{ saved.push(b); return 'blob:file'; }}, revokeObjectURL: () => {{}}}};
            document.createElement = (tag) => ({{tag, click() {{ saved.push(this.download, this.href); }}}});
            $('pool-share-text').focus = () => {{ els.focused = {{innerHTML: 'file'}}; }};
            const open = (fig) => $('pool-hist').onclick({{target: {{closest: () => ({{dataset: {{fig: String(fig)}}}})}}}});
            const press = (share) => $('pool-hist').onclick({{target: {{closest: () => ({{dataset: {{share: String(share)}}}})}}}});
            {after}""", p, rows)

    def test_the_result_file_is_shown_as_text_and_saved(self):
        """The file the server built, shown whole as text, never as HTML; what was left out in words above it, that it
        holds nothing personal and is sent nowhere, and whose hardware it shows (and that an old row's may have changed);
        Save the file saves it as strata-net-result.json through the browser with no request."""
        answer = {"strata_net_result": 1, "bench": 1, "date": "2026-11-28", "engine": None,
                  "model": {"name": None, "layers": 48, "bytes": 94489280512},
                  "layout": [{"pc": 1, "role": "head", "layers": [0, 29], "gpus": [{"name": "<b>RTX</b> 3080", "vram_mib": 10240}]}],
                  "links": [], "estimated": {}, "measured": {}, "difference_pct": {},
                  "left_out": ["engine", "model.name", "layout.1.gpus.0.name", "links.0.<kind>"]}
        rows = [bench_row(), bench_row(at=1764100000, old=True)]
        els = self.share("""open(0); press(0); await settle(); els.first = {innerHTML: [$('pool-share-hw').textContent, urls.at(-1)]};
            $('pool-share-save').onclick(); await settle(); els.saved = {innerHTML: [saved[1], saved[2], await saved[0].text(), saved[0].type, urls.length]};
            open(1); press(1); await settle();""", rows, [200, answer])
        text = json.dumps(answer, indent=2)
        self.assertEqual(els["pool-share-text"]["textContent"], text)
        self.assertEqual(els["pool-share-text"]["innerHTML"], "")
        self.assertEqual(els["first"]["innerHTML"], ["The hardware in it is what the PCs report now, not what they had when this benchmark ran.",
                                                     "pool/share?at=1764201600"])
        self.assertEqual(els["pool-share-left"]["innerHTML"], "Left out, because it could not be proved to hold nothing personal: the engine's "
                         "release, the model's name, the name of GPU 1 of PC 2 and links.0.&lt;kind&gt;.")
        self.assertEqual(els["saved"]["innerHTML"], ["strata-net-result.json", "blob:file", text, "application/json", 1])
        self.assertEqual(els["pool-share-hw"]["textContent"], "The hardware in it is what the PCs report now, not what they had when this "
                                                              "benchmark ran. This benchmark is old, so the hardware may have changed since.")
        self.assertEqual((els["pool-share-out"]["hidden"], els["pool-share-hint"]["hidden"], els["focused"]["innerHTML"]), (False, True, "file"))
        html = " ".join((WEB / "index.html").read_text(encoding="utf-8").split())
        self.assertIn("It holds no address, host name, user name, prompt or answer, and nothing is sent anywhere: save it and post it where you choose.", html)

    def test_a_file_the_server_does_not_build_says_why(self):
        """No row of that time, or no answer: the server's line or a plain one, and no file; nothing left out reads so."""
        els = self.share("open(0); press(0); await settle();", [bench_row()],
                         [404, {"error": {"message": "no benchmark row has <that> time"}}])
        self.assertEqual(els["pool-share-note"]["innerHTML"], "no benchmark row has &lt;that&gt; time")
        self.assertTrue(els["pool-share-out"]["hidden"])
        clean = {"strata_net_result": 1, "left_out": []}
        self.assertEqual(self.share("open(0); press(0); await settle();", [bench_row()], [200, clean])["pool-share-left"]["innerHTML"],
                         "Nothing was left out.")

    def test_nothing_from_the_server_reaches_the_page_unescaped(self):
        """Markup in a PC's name, a saved pool's name, a benchmark's pool, model and line, served requests' model, a link
        test's error, the benchmark's progress and a refusal shows as text everywhere on the page."""
        p = apply_state()
        running = {**NO_BENCH, "running": True, "kind": "compare", "pool": "<u>Pool A</u>", "step": "apply", "layout": 1, "layouts": 2, "seconds": 5}
        p["pcs"][1]["name"] = "<i>Server 2</i>"
        p["pools"][0]["name"] = "<b>Pool B</b>"
        model = {"name": "<s>Model</s>", "layers": 48, "bytes": 1}
        rows = [bench_row(pool="<u>Pool A</u>", model=model, result="failed", line="<em>line</em> of Server 2"),
                {**SERVED, "model": "<s>Model</s>"}, {**link_row(), "error": "<q>err</q>"}]
        els = self.compare(f"""els.cmp = {{innerHTML: $('pool-cmp').innerHTML}}; pick(1); act('run');
            $('pool-hist').onclick({{target: {{closest: () => ({{dataset: {{fig: '0'}}}})}}}});
            $('pool-hist').onclick({{target: {{closest: () => ({{dataset: {{fig: '2'}}}})}}}});
            poolState.bench = {json.dumps(running)}; showPoolBench(poolState.bench);""", p, rows)
        html = json.dumps({k: v.get("innerHTML") for k, v in els.items()})
        for raw in ("<i>Server 2", "<b>Pool B", "<u>Pool A", "<s>Model", "<em>line", "<q>err"):
            self.assertNotIn(raw, html)
        for shown in ("&lt;i&gt;Server 2&lt;/i&gt;", "&lt;b&gt;Pool B&lt;/b&gt;", "&lt;u&gt;Pool A&lt;/u&gt;", "&lt;s&gt;Model&lt;/s&gt;",
                      "&lt;em&gt;line&lt;/em&gt;", "&lt;q&gt;err&lt;/q&gt;"):
            self.assertIn(shown, html)


if __name__ == "__main__":
    unittest.main()
