"""Tests for a member's model download (serve/members.py) with a model without a pack: the agent and Hugging Face are
stand-ins, no network.

    python -m unittest serve.test_members
"""
from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import setup  # noqa: E402
import stage_fetch  # noqa: E402
import stage_node  # noqa: E402
from serve import members  # noqa: E402
from tools.test_stage_node import write_gguf  # noqa: E402


class PacklessDownloadTest(unittest.TestCase):
    MODEL = {"dir": "owner--NC-GGUF", "native": "NemoChonk-x-00001-of-00002.gguf"}

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder = Path(tmp.name, "models", self.MODEL["dir"])
        folder.mkdir(parents=True)
        self.names = [f"NemoChonk-x-0000{i}-of-00002.gguf" for i in (1, 2)]
        for i, name in enumerate(self.names):
            write_gguf(folder / name, (f"blk.{i}.a",), {"nemochonk.block_count": 2})
        file = Path(tmp.name, "cluster.json")
        self.spec = {"agent": "https://192.0.2.12:7840", "fingerprint": "ab" * 32}
        file.write_text(json.dumps({"nodes": [self.spec]}))
        self.p = types.SimpleNamespace(file=file, fetches={}, jobs={}, say=self.fail, written={
            "exe": "/e/strata-nemochonk", "args": ["--native", str(folder / self.names[0])]})
        self.size, self.posts, self.named = None, [], []
        files = [f"MXFP4/{n}" for n in self.names]
        for p in (mock.patch.object(members, "node", return_value=types.SimpleNamespace(call=self.call)),
                  mock.patch.object(members, "call", side_effect=lambda keys, spec, path: self.call(path)),
                  mock.patch.object(stage_fetch, "resolve", return_value=("owner/NC-GGUF", "c" * 40, files)),
                  mock.patch.object(members.pool_members, "set_model",
                                    side_effect=lambda file, keys, agent, model: self.named.append(model) or (True, "")),
                  mock.patch.dict(setup.HF_REVISIONS, {"owner/NC-GGUF": "c" * 40})):
            p.start()
            self.addCleanup(p.stop)

    def call(self, path: str, body: dict | None = None, timeout: float = 0) -> dict:
        """The agent: /ranges says every file has self.size, a POST to /fetch is kept, a GET gives its finished job."""
        if path.startswith("/ranges"):
            return {"ok": True, "size": self.size, "recorded": False, "ranges": []}
        if body is not None:
            self.posts.append(body)
        return {"ok": True, "fetch": {**self.posts[-1], "state": "done", "files": dict.fromkeys(self.names, {})}}

    def test_a_new_pc_downloads_the_shards_alone(self):
        """The body is one the agent takes, and the finished download names the member's model without a pack."""
        members.get_model(self.p, Path("keys"), "ab" * 8, "PC 2")
        self.assertEqual((self.p.fetches, self.named), ({}, []))
        body, = self.posts
        self.assertEqual((body["pack"], body["pack_args"], body["profile"]), (None, [], None))
        stage_node.check_pack(stage_node.check_request(body["repo"], body["revision"], body["files"]), body["pack"],
                              body["pack_args"], body["profile"])
        members.read_fetch(self.p, {"keys": "keys"}, "ab" * 8, self.spec)
        self.assertEqual(self.named, [self.MODEL])

    def test_a_pc_that_holds_the_shards_gets_no_download(self):
        self.size = Path(self.p.written["args"][1]).stat().st_size
        members.get_model(self.p, Path("keys"), "ab" * 8, "PC 2")
        self.assertEqual((self.posts, self.p.fetches, self.named), ([], {}, [self.MODEL]))


if __name__ == "__main__":
    unittest.main()
