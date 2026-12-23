"""Tests for tools/stage_fetch.py against a local server that plays Hugging Face: the tree API with each file's size
and SHA-256, and resolve/ answering with a redirect to the bytes, as Hugging Face's CDN does.  The agent's /fetch
(stage_node.Fetcher) runs a stub instead of `get`.  No internet.

    python -m unittest tools.test_stage_fetch
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import setup  # noqa: E402
import stage_fetch as sf  # noqa: E402
import stage_node as sn  # noqa: E402
from test_stage_node import setUpModule  # noqa: E402,F401

REPO, REV = "owner/Model-GGUF", "c0ffee" + "0" * 34
DATA = {"Q4/Model-Q4-00001-of-00002.gguf": random.Random(1).randbytes(70000),
        "Q4/Model-Q4-00002-of-00002.gguf": random.Random(2).randbytes(50000)}
FILES = list(DATA)


class Hub(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_HEAD(self):
        self.answer(False)

    def do_GET(self):
        self.answer(True)

    def answer(self, body: bool) -> None:
        hub = self.server
        hub.requests.append(self.path)
        if self.path.startswith(f"/api/models/{REPO}/tree/{REV}?"):
            data = b'{"not": "a list"}' if hub.junk else json.dumps([{"type": "file", "path": p, "size": len(b),
                                "lfs": {"oid": hashlib.sha256(b).hexdigest(), "size": len(b)}}
                               for p, b in DATA.items()] + [{"type": "file", "path": "README.md", "size": 5}]).encode()
        elif self.path == f"/api/models/{REPO}":
            data = json.dumps({"sha": REV}).encode()
        elif self.path.startswith(f"/{REPO}/resolve/{REV}/"):
            self.send_response(302)
            self.send_header("Location", "/cdn/" + self.path.split(f"/resolve/{REV}/", 1)[1])
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        elif self.path[5:] in DATA:
            data = bytearray(DATA[self.path[5:]])
            if self.path[5:] in hub.corrupt:
                data[100] ^= 0xFF
        else:
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if body:
            self.wfile.write(bytes(data))


class FetchTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="fetch"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.hub = ThreadingHTTPServer(("127.0.0.1", 0), Hub)
        self.hub.requests, self.hub.corrupt, self.hub.junk = [], set(), False
        threading.Thread(target=self.hub.serve_forever, daemon=True).start()
        self.addCleanup(self.hub.server_close)
        self.addCleanup(self.hub.shutdown)
        base = f"http://127.0.0.1:{self.hub.server_address[1]}"
        real = urllib.request.urlopen

        def to_hub(req, *a, **k):
            url = req.full_url if isinstance(req, urllib.request.Request) else req
            if url.startswith("https://huggingface.co/"):
                req = urllib.request.Request(base + url[len("https://huggingface.co"):])
            return real(req, *a, **k)

        env = {"HF_ENDPOINT": base, "STRATA_DL_CONNECTIONS": "1", "STRATA_SOURCE": "huggingface"}
        for p in (mock.patch.object(urllib.request, "urlopen", to_hub),
                  mock.patch.object(setup.time, "sleep", lambda s: None), mock.patch.dict(os.environ, env)):
            p.start()
            self.addCleanup(p.stop)
        self.pins = {k: dict(v) for k, v in setup.REV_PINS.items()}
        self.dest = self.tmp / "models" / "owner--Model-GGUF"

    def fetch(self, files=FILES, **pack):
        with contextlib.redirect_stdout(io.StringIO()):
            return sf.fetch(REPO, REV, files, self.tmp, **pack)

    def downloads(self) -> list[str]:
        return [r for r in self.hub.requests if "/resolve/" in r]

    def test_downloads_and_checks_each_file(self):
        paths = self.fetch()
        self.assertEqual([p.name for p in paths], [f.split("/")[-1] for f in FILES])
        for f, p in zip(FILES, paths):
            self.assertEqual(p, self.dest / p.name)
            self.assertEqual(p.read_bytes(), DATA[f])
            self.assertIn(f"sha256 {hashlib.sha256(DATA[f]).hexdigest()}", setup.mark_text(p))
        self.assertTrue(any(r.startswith("/cdn/") for r in self.hub.requests))
        self.assertEqual(setup.REV_PINS, self.pins)

    def test_files_already_checked_are_not_downloaded_again(self):
        self.fetch()
        self.hub.requests.clear()
        self.fetch()
        self.assertEqual(self.downloads(), [])

    def test_a_copy_without_a_mark_is_hashed_not_trusted(self):
        self.dest.mkdir(parents=True)
        good, bad = (self.dest / f.split("/")[-1] for f in FILES)
        good.write_bytes(DATA[FILES[0]])
        bad.write_bytes(b"\0" * len(DATA[FILES[1]]))
        with self.assertRaises(SystemExit):
            self.fetch()
        self.assertEqual([r for r in self.downloads() if r.endswith(good.name)], [])
        self.assertTrue(setup.done(good))
        self.assertFalse(bad.exists())
        self.assertTrue(bad.with_name(bad.name + ".bad").is_file())

    def test_a_whole_file_loses_the_record_of_its_shipped_parts(self):
        """Both files were checked once and have a record of parts.  The first is whole: hashed, not downloaded.  The
        second has holes: its old mark is not trusted and its record stays until it is whole."""
        paths = self.fetch()
        profile = self.tmp / "data" / "prof.bin"
        profile.parent.mkdir()
        sides = [sn.Store.side(p) for p in (*paths, profile)]
        for side in sides:
            side.write_text(json.dumps({"fp": None, "ranges": [[0, 100]]}))
        paths[1].write_bytes(bytes(len(DATA[FILES[1]])))
        self.hub.requests.clear()
        with self.assertRaises(SystemExit):
            self.fetch()
        self.assertEqual([r for r in self.downloads() if r.endswith(paths[0].name)], [])
        self.assertEqual([side.exists() for side in sides], [False, True, True])
        with self.packing():
            self.fetch(profile="prof.bin")
        self.assertEqual(paths[1].read_bytes(), DATA[FILES[1]])
        self.assertEqual([side.exists() for side in sides], [False, False, False])

    def test_a_file_checked_for_another_commit_is_replaced_at_once(self):
        self.fetch()
        p = self.dest / FILES[1].split("/")[-1]
        p.write_bytes(b"older" * 30000)
        p.with_name(p.name + ".done").write_text("sha256 " + "e" * 64)
        self.fetch()
        self.assertEqual(p.read_bytes(), DATA[FILES[1]])

    def test_wrong_bytes_stop_and_are_kept_as_bad(self):
        self.hub.corrupt.add(FILES[1])
        with self.assertRaises(SystemExit):
            self.fetch()
        second = self.dest / FILES[1].split("/")[-1]
        self.assertTrue((self.dest / FILES[0].split("/")[-1]).is_file())
        self.assertFalse(second.exists())
        self.assertTrue(second.with_name(second.name + ".bad").is_file())
        self.assertEqual(setup.REV_PINS, self.pins)
        self.hub.corrupt.clear()
        self.fetch()
        self.assertEqual(second.read_bytes(), DATA[FILES[1]])

    def test_a_file_the_commit_lacks_is_refused_before_downloading(self):
        for f in ("Q4/Other.gguf", "README.gguf"):
            with self.assertRaisesRegex(ValueError, "has no stored file"):
                self.fetch([FILES[0], f])
        self.assertEqual(self.downloads(), [])
        self.assertFalse(any(self.dest.glob("*.gguf")))

    def test_too_little_disk_is_refused_before_downloading(self):
        with mock.patch.object(sf.shutil, "disk_usage", lambda p: shutil._ntuple_diskusage(1 << 40, 0, sf.FREE_MARGIN)):
            with self.assertRaisesRegex(ValueError, "not enough disk space"):
                self.fetch()
        self.assertEqual(self.downloads(), [])
        self.assertEqual(setup.REV_PINS, self.pins)
        self.assertFalse((self.tmp / "models").exists())

    def test_a_file_checked_for_another_commit_counts_as_missing(self):
        self.dest.mkdir(parents=True)
        for f in FILES:
            p = self.dest / f.split("/")[-1]
            p.write_bytes(b"x" * 300000)
            p.with_name(p.name + ".done").write_text("sha256 " + "e" * 64)
        free = sf.FREE_MARGIN + sum(map(len, DATA.values())) - 1
        with mock.patch.object(sf.shutil, "disk_usage", lambda p: shutil._ntuple_diskusage(1 << 40, 0, free)):
            with self.assertRaisesRegex(ValueError, "not enough disk space"):
                self.fetch()

    def test_a_second_download_into_the_folder_stops_at_once(self):
        self.dest.mkdir(parents=True)
        lock = sf.hold_lock(self.dest)
        self.addCleanup(lock.close)
        with self.assertRaisesRegex(ValueError, "still running"):
            self.fetch()
        self.assertEqual(self.downloads(), [])
        self.assertEqual(setup.REV_PINS, self.pins)

    def test_start_resolves_patterns_and_the_commit(self):
        self.assertEqual(sf.resolve(f"{REPO}@{REV}", ["Q4/*-00002-*.gguf", "Q4/*.gguf"]),
                         (REPO, REV, FILES[::-1]))
        self.assertEqual(sf.resolve(REPO, ["Q4/*"])[1], REV)
        with mock.patch.dict(setup.HF_REVISIONS, {REPO: "d" * 40}), self.assertRaises(OSError):
            sf.resolve(REPO, ["Q4/*"])
        with self.assertRaisesRegex(ValueError, "matches Q5"):
            sf.resolve(f"{REPO}@{REV}", ["Q4/*", "Q5/*"])
        self.hub.requests.clear()
        for source in (f"{REPO}@main", "owner", f"{REPO}@{REV[:8]}"):
            with self.assertRaises(ValueError):
                sf.resolve(source, ["Q4/*"])
        self.assertEqual(self.hub.requests, [])

    def test_what_an_agent_sends_is_escaped_and_never_a_traceback(self):
        job = {"state": "running\x1b[2J", "repo": REPO, "revision": REV, "error": "bad\x07\r",
               "files": {"a.gguf": {"size": 10, "done_bytes": 4, "state": "downloading"}}}
        line = sf.summary({"ok": True, "fetch": job})
        self.assertTrue(line.isprintable(), line)
        self.assertIn("\\x1b[2J", line)
        self.assertTrue(sf.summary({"ok": False, "error": "\x1b]0;x\x07"}).isprintable())
        for bad in ({"ok": True, "fetch": {"files": 1}}, [], "x", None, {"ok": True, "fetch": "y"}):
            self.assertEqual(sf.summary(bad), "a malformed answer", bad)
            self.assertFalse(sf.running(bad))

    def packing(self, numpy=True):
        """Patches for the pack step: a stub iq_pack.py, a data/ folder with one profile, numpy found or not."""
        (self.tmp / "stub").mkdir(exist_ok=True)
        (self.tmp / "stub" / "iq_pack.py").write_text(PACK_STUB)
        (self.tmp / "install-data").mkdir(exist_ok=True)
        (self.tmp / "install-data" / "prof.bin").write_bytes(b"profile")
        real = importlib.util.find_spec
        stack = contextlib.ExitStack()
        stack.enter_context(mock.patch.object(sf, "PACK_TOOL", self.tmp / "stub" / "iq_pack.py"))
        stack.enter_context(mock.patch.object(sn, "DATA", self.tmp / "install-data"))
        stack.enter_context(mock.patch.object(importlib.util, "find_spec", lambda name, *a: (
            (object() if numpy else None) if name == "numpy" else real(name, *a))))
        return stack

    def pack_argv(self):
        p = self.tmp / "stub" / "pack-argv.json"
        return json.loads(p.read_text()) if p.exists() else None

    def test_the_pack_is_built_once_every_file_is_checked(self):
        with self.packing():
            self.fetch(FILES[::-1], pack="p1", pack_args=["--compat-bf16"], profile="prof.bin")
        self.assertEqual(self.pack_argv(), ["--gguf", str(self.dest / FILES[0].split("/")[-1]),
                                            "--out", str(self.tmp / "packs" / ".p1.building"), "--compat-bf16"])
        self.assertEqual((self.tmp / "data" / "prof.bin").read_bytes(), b"profile")
        self.assertEqual(sorted(p.name for p in (self.tmp / "packs").iterdir()), ["p1"])

    def test_a_reused_pack_name_gets_a_whole_new_pack_or_keeps_the_old(self):
        old = self.tmp / "packs" / "p1"
        (old / "tokenizer").mkdir(parents=True)
        (old / "tokenizer" / "vocab.json").write_text("model A")
        with self.packing():
            (self.tmp / "stub" / "pack-fail").write_text("")
            with self.assertRaisesRegex(ValueError, "fetch.log"):
                self.fetch(pack="p1")
            self.assertEqual((old / "tokenizer" / "vocab.json").read_text(), "model A")
            (self.tmp / "stub" / "pack-fail").unlink()
            self.fetch(pack="p1")
        self.assertEqual(sorted(p.name for p in old.iterdir()), ["native_experts.txt"])
        self.assertEqual(sorted(p.name for p in old.parent.iterdir()), ["p1"])

    def test_no_pack_when_a_check_fails(self):
        self.hub.corrupt.add(FILES[1])
        with self.packing(), self.assertRaises(SystemExit):
            self.fetch(pack="p1")
        self.assertIsNone(self.pack_argv())

    def test_a_pack_that_cannot_be_built_fails_in_one_line_and_keeps_the_files(self):
        for numpy, tool, fail, words in ((False, True, False, "numpy"), (True, False, False, "no tools/iq_pack.py"),
                                         (True, True, True, "failed (exit 3)")):
            with self.subTest(words=words), self.packing(numpy):
                if not tool:
                    (self.tmp / "stub" / "iq_pack.py").unlink()
                if fail:
                    (self.tmp / "stub" / "pack-fail").write_text("")
                with self.assertRaisesRegex(ValueError, "the files are checked") as e:
                    self.fetch(pack="p1")
                self.assertIn(words, str(e.exception))
                self.assertNotIn("\n", str(e.exception))
                self.assertTrue(all(setup.done(self.dest / f.split("/")[-1]) for f in FILES))
        self.assertEqual(self.pack_argv(), ["--gguf", str(self.dest / FILES[0].split("/")[-1]),
                                            "--out", str(self.tmp / "packs" / ".p1.building")])

    def test_pack_options_are_refused_before_the_network(self):
        cases = [{"pack": "../p"}, {"pack": "CON"}, {"profile": "../prof.bin"}, {"profile": "missing.bin"},
                 {"pack": "p1", "pack_args": ["--base", "x"]}, {"pack": "p1", "pack_args": "--compat-bf16"},
                 {"pack_args": ["--compat-bf16"]}, {"pack": "p1", "files": ["a.gguf", "b.gguf"]},
                 {"pack": "p1", "files": FILES[:1]}, {"pack": "p1", "pack_args": [["--compat-bf16"]]}]
        with self.packing():
            for case in cases:
                files = case.pop("files", FILES)
                with self.subTest(case=case), self.assertRaises(ValueError):
                    sf.fetch(REPO, REV, files, self.tmp, **case)
        self.assertEqual(self.hub.requests, [])

    def test_a_malformed_file_list_is_refused(self):
        self.hub.junk = True
        with self.assertRaisesRegex(ValueError, "cannot read the files"):
            self.fetch()

    def test_bad_names_are_refused_before_the_network(self):
        cases = [("owner", REV, FILES), ("../x", REV, FILES), ("a/..", REV, FILES), ("a/b/c", REV, FILES),
                 (REPO, "main", FILES), (REPO, REV.upper(), FILES), (REPO, REV[:12], FILES), (REPO, REV, []),
                 (REPO, REV, "x.gguf"), (REPO, REV, [3]), (REPO, REV, ["x.bin"]), (REPO, REV, ["../x.gguf"]),
                 (REPO, REV, ["a/../x.gguf"]), (REPO, REV, ["a\\x.gguf"]), (REPO, REV, ["/x.gguf"]),
                 (REPO, REV, ["CON.gguf"]), (REPO, REV, ["a//x.gguf"]), (REPO, REV, ["a/x.gguf", "b/x.gguf"]),
                 (REPO, REV, [f"{i}.gguf" for i in range(sn.MAX_FILES + 1)])]
        for repo, rev, files in cases:
            with self.subTest(repo=repo, rev=rev, files=str(files)[:40]), self.assertRaises(ValueError):
                sf.fetch(repo, rev, files, self.tmp)
        self.assertEqual(self.hub.requests, [])
        self.assertFalse((self.tmp / "models").exists())


STUB = """
import json, os, subprocess, sys, time
from pathlib import Path
here = Path(__file__).parent
with open(here / "runs.txt", "a") as f:
    f.write(json.dumps([sys.argv[1:], sorted(os.environ)]) + "\\n")
names = [f.split("/")[-1] for f in sys.argv[sys.argv.index("--") + 2:]]
for n in names:
    print(json.dumps({"event": "file", "name": n, "state": "downloading", "size": 10}))
    print(json.dumps({"event": "progress", "label": n, "done_bytes": 4, "total_bytes": 10}), flush=True)
if (here / "child.py").exists():
    subprocess.Popen([sys.executable, str(here / "child.py")])
while not (here / "go").exists():
    time.sleep(0.05)
if (here / "fail").exists():
    print(json.dumps({"event": "error", "message": "boom"}))
    sys.exit(1)
for n in names:
    print(json.dumps({"event": "file", "name": n, "state": "ok", "size": 10}))
if any(a.startswith("--pack=") for a in sys.argv):
    print(json.dumps({"event": "pack", "name": "p1", "state": "ok"}))
"""

PACK_STUB = """
import json, sys
from pathlib import Path
args = sys.argv[1:]
(Path(__file__).parent / "pack-argv.json").write_text(json.dumps(args))
out = Path(args[args.index("--out") + 1])
out.mkdir(parents=True, exist_ok=True)
(out / "native_experts.txt").write_text("v3")
sys.exit(3 if (Path(__file__).parent / "pack-fail").exists() else 0)
"""


class FetcherTest(unittest.TestCase):
    """The agent's /fetch with a stub child: what starts it, one at a time, its progress, its end and a cancel."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="fetcher"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        (self.tmp / "stub.py").write_text(STUB)
        self.f = sn.Fetcher({"data_dir": str(self.tmp / "data")})
        self.f.tool = self.tmp / "stub.py"
        self.addCleanup(self.f.cancel)
        self.req = {"repo": REPO, "revision": REV, "files": FILES}

    def until(self, test) -> None:
        deadline = time.time() + 20
        while not test(self.f.status()["fetch"]):
            self.assertLess(time.time(), deadline, self.f.status())
            time.sleep(0.05)

    def runs(self) -> list:
        p = self.tmp / "runs.txt"
        return [json.loads(line) for line in p.read_text().splitlines()] if p.exists() else []

    def test_a_finished_download_writes_its_model_to_the_cluster_file(self):
        """Against the job this Fetcher really keeps: only an agent whose job is this download and is done gets the
        model; the others get a line."""
        body = {**self.req, "pack": "p1", "pack_args": [], "profile": None}
        self.assertEqual(self.f.request(body)[0], 200)
        (self.tmp / "go").touch()
        self.until(lambda j: j["state"] == "done")
        done = self.f.status()
        cluster = self.tmp / "cluster.json"
        cluster.write_text(json.dumps({"tls_dir": str(self.tmp / "keys"), "nodes": []}))
        answers = {"https://a:7840": done,
                   "https://b:7840": {"ok": True, "fetch": {**done["fetch"], "state": "failed"}},
                   "https://c:7840": {"ok": True, "fetch": {**done["fetch"], "pack": "p2"}},
                   "https://d:7840": {"ok": False, "error": "refused"}}
        import pool_members
        with mock.patch.object(pool_members, "set_model", return_value=(True, "written")) as written,                 contextlib.redirect_stdout(io.StringIO()) as out:
            sf.record_models(cluster, answers, body)
        written.assert_called_once_with(cluster, (self.tmp / "keys").resolve(), "https://a:7840", {
            "dir": "owner--Model-GGUF", "native": "Model-Q4-00001-of-00002.gguf", "pack": "p1"})
        self.assertEqual(out.getvalue().count("did not finish there"), 3)

    def test_a_missing_shard_names_no_model(self):
        """Without a pack, a member's model is named only when every shard is among the files."""
        one, two = (f"MXFP4/NemoChonk-x-0000{i}-of-00002.gguf" for i in (1, 2))
        for files, native in (([one, two], "NemoChonk-x-00001-of-00002.gguf"), ([one], None), ([two], None),
                              (["NemoChonk-x.gguf"], "NemoChonk-x.gguf")):
            self.assertEqual(sf.model_entry(REPO, files, None, None)["native"], native, files)

    def test_a_model_without_a_pack_is_named_by_its_shards(self):
        """--cluster without --pack: a NemoChonk GGUF's member gets its folder and first shard, any other files are
        refused before an agent is asked."""
        shards = [f"MXFP4/NemoChonk-x-0000{i}-of-00002.gguf" for i in (1, 2)]
        argv = ["stage_fetch.py", "start", "--agent", "https://a:7840", "--cluster", "c.json", REPO, "*"]
        for files, named in ((shards, True), (FILES, False), ([*shards, "Q3/NemoChonk-y-00001-of-00001.gguf"], False)):
            with mock.patch.object(sys, "argv", argv), mock.patch.object(sf, "resolve", return_value=(REPO, REV, files)), \
                    mock.patch.object(sf, "call", return_value={"ok": True}) as asked, \
                    mock.patch.object(sn, "client_context"), mock.patch.object(sn, "tls_dir"), \
                    mock.patch.object(sf, "watch", return_value={}), mock.patch.object(sf, "record_models") as record, \
                    contextlib.redirect_stdout(io.StringIO()):
                if not named:
                    with self.assertRaisesRegex(SystemExit, "--cluster needs --pack"):
                        sf.main()
                    asked.assert_not_called()
                    continue
                sf.main()
            self.assertEqual(sf.member_model(record.call_args.args[2]),
                             {"dir": "owner--Model-GGUF", "native": "NemoChonk-x-00001-of-00002.gguf"})

    def test_ctrl_c_writes_no_model_and_says_what_a_rerun_does(self):
        argv = ["stage_fetch.py", "start", "--agent", "https://a:7840", "--cluster", "c.json", REPO, "Q4/*",
                "--pack", "p1"]
        with mock.patch.object(sys, "argv", argv), mock.patch.object(sf, "resolve", return_value=(REPO, REV, FILES)), \
                mock.patch.object(sf, "call", return_value={"ok": True}), mock.patch.object(sn, "client_context"), \
                mock.patch.object(sn, "tls_dir"), mock.patch.object(sf, "watch", side_effect=KeyboardInterrupt), \
                mock.patch.object(sf, "record_models") as record, contextlib.redirect_stdout(io.StringIO()) as out:
            sf.main()
        record.assert_not_called()
        self.assertIn("the models are not written", out.getvalue())
        self.assertIn("checks every file again and rebuilds the pack", out.getvalue())

    def test_refusals_start_nothing(self):
        for req in ({**self.req, "files": ["../x.gguf"]}, {**self.req, "revision": "main"}, {"repo": REPO}, {}):
            self.assertEqual(self.f.request(req)[0], 400)
        self.assertEqual(sn.Fetcher({}).request(self.req)[0], 400)
        self.assertEqual(sn.Fetcher({"data_dir": "d", "allow_fetch": False}).request(self.req)[0], 403)
        with mock.patch.dict(os.environ, {"STRATA_NO_ACQUIRE": "1"}):
            code, body = self.f.request(self.req)
        self.assertEqual((code, "STRATA_NO_ACQUIRE" in body["error"]), (403, True))
        self.assertIsNone(self.f.proc)
        self.assertEqual(self.runs(), [])

    def test_one_at_a_time_with_progress(self):
        passed, real = [], sn.popen_tree

        def spy(cmd, *a, **kw):
            passed.append(kw["env"])
            return real(cmd, *a, **kw)
        with mock.patch.dict(os.environ, {"SECRET_TOKEN": "x", "HF_ENDPOINT": "https://mirror.example"}), \
                mock.patch.object(sn, "popen_tree", spy):
            code, body = self.f.request(self.req)
        self.assertEqual((code, body["fetch"]["state"]), (200, "running"))
        self.until(lambda j: all(f["done_bytes"] == 4 for f in j["files"].values()))
        self.assertEqual(self.f.request(dict(self.req))[1]["fetch"]["started_at"], body["fetch"]["started_at"])
        self.assertEqual(self.f.request({**self.req, "files": FILES[:1]})[0], 409)
        (self.tmp / "go").touch()
        self.until(lambda j: j["state"] == "done")
        job = self.f.status()["fetch"]
        self.assertEqual((job["exit_code"], {f["state"] for f in job["files"].values()}), (0, {"ok"}))
        [(argv, env)] = self.runs()
        self.assertEqual(argv, ["get", "--data-dir", str(self.tmp / "data"), "--jsonl", "--", f"{REPO}@{REV}", *FILES])
        self.assertIn("HF_ENDPOINT", env)
        self.assertNotIn("SECRET_TOKEN", env)
        self.assertTrue((self.tmp / "data" / "fetch.log").is_file())
        self.assertLessEqual(set(passed[0]), sn.FETCH_ENV | {"PYTHONIOENCODING"})

    def test_an_agent_run_with_python_i_checks_requests(self):
        load = (f"import importlib.util as u; s = u.spec_from_file_location('sn', {sn.__file__!r}); "
                "m = u.module_from_spec(s); s.loader.exec_module(m); "
                "print(m.Fetcher({'data_dir': 'd'}).request({'repo': 'x'})[0])")
        env = {k: v for k, v in os.environ.items() if k != "STRATA_NO_ACQUIRE"}
        run = subprocess.run([sys.executable, "-I", "-c", load], capture_output=True, text=True, timeout=60, env=env)
        self.assertEqual(run.stdout.strip(), "400", run.stderr)

    def test_pack_options_reach_the_child(self):
        (self.tmp / "go").touch()
        req = {**self.req, "pack": "-p1", "pack_args": ["--compat-bf16"], "profile": "expert-profile.bin"}
        for bad in (["--base", "x"], [["--compat-bf16"]]):
            self.assertEqual(self.f.request({**req, "pack_args": bad})[0], 400)
        self.f.request(req)
        self.until(lambda j: j["state"] == "done")
        self.assertEqual(self.f.status()["fetch"]["pack_state"], "ok")
        [(argv, env)] = self.runs()
        self.assertEqual(argv[3:8], ["--jsonl", "--pack=-p1", "--compat-bf16", "--profile=expert-profile.bin", "--"])

    def test_a_failure_is_reported(self):
        (self.tmp / "fail").touch()
        (self.tmp / "go").touch()
        self.f.request(self.req)
        self.until(lambda j: j["state"] == "failed")
        self.assertEqual((self.f.status()["fetch"]["error"], self.f.status()["fetch"]["exit_code"]), ("boom", 1))

    def test_a_cancel_after_the_child_ended_keeps_its_end(self):
        (self.tmp / "go").touch()
        with mock.patch.object(self.f, "_follow", lambda *a: None):
            self.f.request(self.req)
        self.f.proc.wait(20)
        self.f.cancel()
        self.assertEqual(self.f.status()["fetch"]["state"], "running")

    @unittest.skipUnless(os.name == "nt", "a job object is Windows only")
    def test_closing_the_fetch_job_ends_the_child(self):
        p, job = sn.popen_tree([sys.executable, "-c", "import time; time.sleep(30)"], True)
        job.close()
        self.assertIsNotNone(p.wait(10))

    def test_cancel_ends_the_child_and_what_it_started(self):
        mark = self.tmp / "late"
        (self.tmp / "child.py").write_text(f"import time; time.sleep(3); open({str(mark)!r}, 'w').close()")
        self.assertEqual(self.f.request({"cancel": True}), (200, {"ok": True, "fetch": None}))
        self.f.request(self.req)
        self.until(lambda j: all(f["done_bytes"] == 4 for f in j["files"].values()))
        time.sleep(0.5)
        self.assertEqual(self.f.request({"cancel": True})[1]["fetch"]["state"], "cancelled")
        time.sleep(4)
        self.assertFalse(mark.exists(), "the download's child outlived the cancel")
        self.assertEqual(self.f.status()["fetch"]["state"], "cancelled")
        (self.tmp / "child.py").unlink()
        (self.tmp / "go").touch()
        self.assertEqual(self.f.request(self.req)[1]["fetch"]["state"], "running")
        self.until(lambda j: j["state"] == "done")


if __name__ == "__main__":
    unittest.main()
