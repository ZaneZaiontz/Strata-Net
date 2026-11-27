"""Tests for the planner's facts and the estimate built on them (tools/pool_estimate.py).

    python -m unittest tools.test_pool_estimate
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import pool_estimate as pp  # noqa: E402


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

    def test_ring_and_split_uplink(self):
        text = pp.facts_text({"layers": 48}, self.PCS, {}, {}, path="ring", split_uplink=1)
        self.assertTrue(text.startswith("layers=48\nring=1\nsplit_uplink=1\nnode=main "))
        self.assertNotIn("ring", pp.facts_text({"layers": 48}, self.PCS, {}, {}))


if __name__ == "__main__":
    unittest.main()
