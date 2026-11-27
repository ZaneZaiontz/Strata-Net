"""The Pool tab (read-only): the pool's PCs in layer order from GET /metrics?workers=1's "stages", the layer map sized
from the real layer total, the average decode window's split, and a one-PC pool when there is no remote stage.
Runs pool.js (and the app.js helpers it shares) under node with stand-ins for the page.

    python -m pytest serve/test_web_pool.py
"""
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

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


@unittest.skipUnless(NODE, "node is needed to run the page's own code")
class PoolTab(unittest.TestCase):
    def run_page(self, calls: str) -> dict:
        app = (WEB / "app.js").read_text(encoding="utf-8")
        code = ("const els = {}; const $ = (id) => (els[id] ||= {id, textContent: '', innerHTML: '', hidden: false});\n"
                "const fmt = (n, d = 0) => (n == null ? '–' : Number(n).toFixed(d));\n"
                + block(app, "const esc = ", "\n") + "\n"
                + block(app, "const gb = ", "\n") + "\n"
                + block(app, "const WK_STATE", "// #596")
                + (WEB / "pool.js").read_text(encoding="utf-8") + "\n"
                + calls + "\nconsole.log(JSON.stringify(els));\n")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pool.js"
            path.write_text(code, encoding="utf-8")
            out = subprocess.run([NODE, str(path)], capture_output=True, text=True, encoding="utf-8", timeout=60, check=True)
        return json.loads(out.stdout)

    def render(self, m: dict) -> dict:
        return self.run_page(f"renderPool({json.dumps(m)});")

    def test_two_pcs(self):
        els = self.render(metrics(two_pc()))
        cells = els["pool-map"]["innerHTML"]
        self.assertFalse(els["pool-map"]["hidden"])
        self.assertEqual((cells.count("<span"), cells.count('data-node="0"'), cells.count('data-node="1"')), (48, 26, 22))
        self.assertIn("This PC · layers 0–25 · 54.2%", els["pool-legend"]["innerHTML"])
        self.assertIn("worker-a · layers 26–47 · 45.8%", els["pool-legend"]["innerHTML"])
        self.assertEqual(els["pool-sum"]["textContent"], "2 PCs · 48 layers")
        body = els["pool-body"]["innerHTML"]
        for text in ("overseer + head", "stage", "192.0.2.10:7841 · v0.2.20", "18.0 / 24 GB", "9.0 / 10 GB",
                     "23.0 ms round trip", "Connected", ">54.2%<", ">45.8%<"):
            self.assertIn(text, body)
        self.assertFalse(els["pool-split-card"]["hidden"])
        self.assertEqual(els["pool-split-sum"]["textContent"], "34.1 ms a window")
        self.assertIn("decode 60.0 tok/s · prompt 800 tok/s", els["pool-speed"]["textContent"])

    def test_cells_follow_the_layer_total(self):
        s = two_pc(layers=[20, 39], host="worker-b")
        s["local_layers"] = [0, 19]
        s["workers"].append(worker(address="192.0.2.11:7841", host="worker-c", layers=[40, 63]))
        els = self.render(metrics(s))
        self.assertIn("worker-c · layers 40–63 · 37.5%", els["pool-legend"]["innerHTML"])
        self.assertIn("This PC · layers 0–19 · 31.3%", els["pool-legend"]["innerHTML"])
        self.assertEqual(els["pool-map"]["innerHTML"].count("<span"), 64)
        self.assertIn("The other PCs", els["pool-split-legend"]["innerHTML"])

    def test_a_link_that_is_down_shows_no_times(self):
        els = self.render(metrics(two_pc(state="down", error={"text": "connection refused", "at": 1})))
        self.assertNotIn("round trip", els["pool-body"]["innerHTML"])
        self.assertIn("connection refused", els["pool-body"]["innerHTML"])
        self.assertTrue(els["pool-split-card"]["hidden"])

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
        for escaped in ("&lt;b&gt;host&lt;/b&gt;", "&lt;i&gt;gpu&lt;/i&gt;", "v&lt;s&gt;1&lt;/s&gt;", "&lt;img src=x&gt;",
                        "&lt;u&gt;r&lt;/u&gt;"):
            self.assertIn(escaped, html)

    def test_one_pc(self):
        els = self.render(metrics())
        self.assertEqual(els["pool-sum"]["textContent"], "This PC runs every layer")
        self.assertTrue(els["pool-map"]["hidden"])
        self.assertTrue(els["pool-split-card"]["hidden"])
        self.assertIn("overseer + every layer", els["pool-body"]["innerHTML"])
        self.assertIn("100%", els["pool-body"]["innerHTML"])
        self.assertEqual(els["pool-body"]["innerHTML"].count("<tr>"), 1)


if __name__ == "__main__":
    unittest.main()
