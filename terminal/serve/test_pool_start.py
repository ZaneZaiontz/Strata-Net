"""serve/pool_start.py: POST /pool/start on a server without a pool, and the Members actions on the pool it starts."""
from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, engine_args, pool_of, serve
from serve import members, pool, pool_start

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import stage_join as sj  # noqa: E402
from test_stage_node import OPENSSL, make_keys  # noqa: E402


@unittest.skipIf(OPENSSL is None, "no openssl command to make the keys")
class StartTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.keys, self.cluster = self.tmp / "keys", self.tmp / "terminal" / "pool" / "cluster.json"
        node_json = self.tmp / "strata-node" / "node.json"
        node_json.parent.mkdir()
        node_json.write_text(json.dumps({"tls_dir": str(self.keys), "exe": str(self.tmp / "no-engine")}))
        env = {k: v for k, v in os.environ.items() if k != "STRATA_STAGE_TLS"}
        for p in (mock.patch.object(pool_start, "CLUSTER", self.cluster),
                  mock.patch.object(pool_start, "NODE_JSON", node_json), mock.patch.dict(os.environ, env, clear=True)):
            p.start()
            self.addCleanup(p.stop)
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        engine = MockEngine(ByteTokenizer(), "x")
        engine.spawn = ("strata", [], None, None, {}, False, None)
        self.svc = Service(engine, ByteTokenizer(), ChatTemplate(Path(__file__).parent / "chat_template.jinja"),
                           model_name="m")
        httpd = serve(self.svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        self.base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def call(self, path: str, body: dict | None = None, kind: str = "application/json", **extra) -> tuple[int, dict]:
        data = None if body is None else json.dumps(body).encode()
        heads = {"Content-Type": kind, **{k.replace("_", "-"): v for k, v in extra.items()}}
        req = urllib.request.Request(self.base + path, data, heads, method="GET" if body is None else "POST")
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def test_only_this_pc_may_start_a_pool(self):
        make_keys(self.keys, "main")
        self.svc.allowed_hosts = ["*"]
        for extra in ({"X_Forwarded_For": "192.0.2.5"}, {"Host": "evil.example"}, {"Origin": "http://evil.example"}):
            self.assertEqual(self.call("/pool/start", {}, **extra)[0], 403, extra)
        self.assertEqual(self.call("/pool/start", {}, "text/plain")[0], 415)
        self.assertFalse(self.cluster.parent.exists())
        self.assertIsNone(self.svc.pool)

    def test_start_makes_the_cluster_file_and_the_members_page_works(self):
        make_keys(self.keys, "main")
        key = [(self.keys / f).read_bytes() for f in ("cert.pem", "key.pem")]
        self.assertEqual(self.call("/pool")[0], 404)
        self.assertEqual(self.call("/pool/start", {}),
                         (200, {"ok": True, "saved": False, "line": pool_start.IN_MEMORY}))
        self.assertEqual(json.loads(self.cluster.read_text()), {"tls_dir": str(self.keys.resolve()), "nodes": []})
        self.assertEqual([(self.keys / f).read_bytes() for f in ("cert.pem", "key.pem")], key)
        self.assertFalse((self.keys / "overseers").exists())
        status, view = self.call("/pool")
        self.assertEqual(status, 200)
        self.assertEqual([pc["name"] for pc in view["pcs"]], ["Main PC"])
        self.assertEqual(view["serving"]["pcs"], [view["self"]])
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        status, answer = self.call("/pool/members", {"invite": {"address": f"127.0.0.1:{port}"}})
        self.assertEqual(status, 200, answer)
        self.assertTrue(answer["invite"].startswith("strata-net:"))
        self.assertTrue((self.keys / "overseers").is_dir())
        self.assertEqual(self.call("/pool/members", {"cancel": True})[0], 200)
        self.assertEqual(self.call("/pool/start", {}), (409, members.refused(pool_start.HAVE)))

    def test_an_existing_cluster_file_is_never_written_over(self):
        make_keys(self.keys, "main")
        self.cluster.parent.mkdir(parents=True)
        self.cluster.write_text(json.dumps({"tls_dir": str(self.tmp / "other"), "nodes": []}))
        before = self.cluster.read_bytes()
        status, answer = self.call("/pool/start", {})
        self.assertEqual(status, 409)
        self.assertIn("different key folder", answer["error"]["message"])
        self.assertEqual(self.cluster.read_bytes(), before)
        self.assertIsNone(self.svc.pool)
        self.cluster.write_text(json.dumps({"tls_dir": 5, "nodes": []}))
        before = self.cluster.read_bytes()
        status, answer = self.call("/pool/start", {})
        self.assertEqual(status, 409)
        self.assertIn("different key folder", answer["error"]["message"])
        self.assertEqual(self.cluster.read_bytes(), before)
        self.assertFalse((self.keys / "overseers").exists())
        mine = json.dumps({"tls_dir": str(self.keys), "nodes": [{"name": "PC 2"}]}).encode()
        self.cluster.write_bytes(mine)
        self.assertEqual(self.call("/pool/start", {})[0], 200)
        self.assertEqual(self.cluster.read_bytes(), mine)

    def run_config(self, **extra) -> tuple[Path, bytes]:
        """A run config of a server that serves alone, set as this server's, and its bytes."""
        path = self.tmp / "strata-m.json"
        path.write_text(json.dumps({"exe": "strata", "args": ["--native", "m.strata", "--max-context", "8192"],
                                    "sampling": {"temperature": 0.6}, **extra}, indent=2))
        self.svc.config_path = str(path)
        return path, path.read_bytes()

    def test_start_saves_the_pool_and_a_restart_serves_the_same(self):
        make_keys(self.keys, "main")
        path, before = self.run_config()
        self.svc.engine.spawn = ("strata", engine_args(json.loads(before), announce=False), None, None, {}, False, None)
        self.assertEqual(self.call("/pool/start", {}),
                         (200, {"ok": True, "saved": True, "line": pool_start.SAVED.format(config=path)}))
        written = json.loads(path.read_text())
        self.assertEqual(written, {**json.loads(before), "pool": str(self.cluster)})
        self.assertEqual(path.with_name(path.name + ".bak").read_bytes(), before)
        member = make_keys(self.tmp / "member", "member")
        fp = sj.fingerprint((member / "cert.pem").read_text())
        (self.keys / "peers" / "member.pem").write_bytes((member / "cert.pem").read_bytes())
        self.cluster.write_text(json.dumps({"tls_dir": str(self.keys), "nodes": [
            {"name": "Server 2", "fingerprint": fp, "agent": "https://127.0.0.1:1"}]}))
        live = self.call("/pool")[1]
        args = engine_args(written, announce=False)
        self.assertEqual(args, self.svc.engine.spawn[1])
        engine = MockEngine(ByteTokenizer(), "x")
        engine.spawn = ("strata", args, None, None, {}, False, None)
        again = Service(engine, ByteTokenizer(), ChatTemplate(Path(__file__).parent / "chat_template.jinja"),
                        model_name="m")
        again.pool = pool_of(again, written, written, str(path))
        view = again.pool.view()
        self.assertEqual(again.pool.file, self.cluster)
        for p in (self.svc.pool, again.pool):
            self.assertEqual((p.file, p.run_config, p.config, p.written, p.facts, p.cuts),
                             (self.cluster, path, written, written, {}, None))
        for v in (live, view):
            self.assertEqual((v["serving"]["pcs"], v["serving"]["cuts"], v["standby"]), ([live["self"]], [], [fp[:16]]))
        self.assertEqual(self.call("/pool/start", {}), (409, members.refused(pool_start.HAVE)))

    def test_a_run_config_that_names_a_pool_is_refused(self):
        make_keys(self.keys, "main")
        path, before = self.run_config(pool="other/cluster.json")
        status, answer = self.call("/pool/start", {})
        self.assertEqual((status, answer), (409, members.refused(pool_start.NAMED.format(config=path))))
        self.assertEqual(path.read_bytes(), before)
        self.assertFalse(self.cluster.exists())
        self.assertIsNone(self.svc.pool)

    def test_a_pool_the_server_ignores_is_no_pool(self):
        make_keys(self.keys, "main")
        for ignored in (None, "", 5):
            with self.subTest(pool=ignored):
                path, _ = self.run_config(pool=ignored)
                self.svc.pool = None
                self.assertEqual(self.call("/pool/start", {})[0], 200)
                self.assertEqual(json.loads(path.read_text())["pool"], str(self.cluster))

    def test_members_of_a_pool_with_no_remote_stage_are_on_standby(self):
        """A run config that names a cluster file but no "pool_members", with an engine that has no --remote-stage
        (the hand-made config of a pool from nothing): this PC serves alone and the members wait on standby."""
        make_keys(self.keys, "main")
        member = make_keys(self.tmp / "member", "member")
        fp = sj.fingerprint((member / "cert.pem").read_text())
        (self.keys / "peers" / "member.pem").write_bytes((member / "cert.pem").read_bytes())
        self.cluster.parent.mkdir(parents=True)
        self.cluster.write_text(json.dumps({"tls_dir": str(self.keys), "nodes": [
            {"name": "Server 2", "fingerprint": fp, "agent": "https://127.0.0.1:1"}]}))
        self.svc.pool = pool.Pool(self.svc, self.cluster)
        view = self.call("/pool")[1]
        self.assertEqual((view["serving"]["pcs"], view["serving"]["cuts"]), ([view["self"]], []))
        self.assertEqual(view["standby"], [fp[:16]])
        self.svc.engine.spawn = ("strata", ["--layer-split", "30", "--remote-stage", "127.0.0.1:7841"], None, None, {},
                                 False, None)
        self.assertEqual(self.call("/pool")[1]["serving"]["pcs"], [view["self"], fp[:16]])

    def test_the_key_is_made_by_the_engine_this_server_runs(self):
        """node.json's "exe" is never run while the server runs an engine, and a key once made is kept."""
        made = make_keys(self.tmp / "made", "main")
        own = self.tmp / "bin" / "strata"
        own.parent.mkdir()
        own.write_bytes(b"")
        env = {"LD_LIBRARY_PATH": str(own.parent), "PATH": str(own.parent)}
        self.svc.engine.spawn = (str(own), ["--native", "m.strata"], None, None, env, False, None)
        calls = []

        def keygen(argv, **kw):
            calls.append((argv, kw["env"]))
            shutil.copytree(made, argv[2])
            return subprocess.CompletedProcess(argv, 0, "", "")

        with mock.patch.object(sj.subprocess, "run", keygen):
            self.assertEqual(self.call("/pool/start", {})[0], 200)
            key = (self.keys / "key.pem").read_bytes()
            self.svc.pool = None
            self.assertEqual(self.call("/pool/start", {})[0], 200)
        self.assertEqual(calls, [([str(own), "--stage-keygen", str(self.keys.resolve())], env)])
        self.assertEqual((self.keys / "key.pem").read_bytes(), key)

    def test_a_keygen_that_hangs_starts_nothing(self):
        own = self.tmp / "bin" / "strata"
        own.parent.mkdir()
        own.write_bytes(b"")
        self.svc.engine.spawn = (str(own), [], None, None, {}, False, None)
        path, before = self.run_config()
        waited = []

        def hangs(argv, **kw):
            waited.append(kw["timeout"])
            raise subprocess.TimeoutExpired(argv, kw["timeout"])

        with mock.patch.object(sj.subprocess, "run", hangs):
            status, answer = self.call("/pool/start", {})
        self.assertEqual((status, answer["error"]["message"], waited), (500, pool_start.NO_KEY, [sj.KEYGEN_S]))
        self.assertEqual(path.read_bytes(), before)
        self.assertFalse(self.cluster.exists())
        self.assertIsNone(self.svc.pool)

    def test_no_key_and_no_engine_starts_nothing(self):
        status, answer = self.call("/pool/start", {})
        self.assertEqual((status, answer["error"]["message"]), (500, pool_start.NO_KEY))
        self.assertFalse(self.cluster.exists())
        self.assertIsNone(self.svc.pool)


if __name__ == "__main__":
    unittest.main()
