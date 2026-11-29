"""Tests for tools/stage_join.py: the invite string and the join listener, on 127.0.0.1 only.  The keys are made with
the openssl command, as tools/test_stage_node.py makes them (the tests that need them are skipped without it).

    python -m unittest tools.test_stage_join
"""
from __future__ import annotations

import base64
import contextlib
import http.client
import io
import json
import os
import re
import shutil
import socket
import ssl
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage_join as sj  # noqa: E402
import stage_node as sn  # noqa: E402
from test_stage_node import OPENSSL, make_keys  # noqa: E402

FP, TOKEN = "ab" * 32, "t" * 43


class InviteStringTest(unittest.TestCase):
    def test_round_trip(self):
        s = sj.make_invite("admin.lan:7839", FP, TOKEN)
        self.assertNotIn(" ", s)
        self.assertEqual(sj.parse_invite(f" {s}\n"), {"addr": "admin.lan:7839", "fp": FP, "token": TOKEN})

    def test_not_invites(self):
        v2 = base64.urlsafe_b64encode(json.dumps({"v": 2, "addr": "a:1", "fp": FP, "token": TOKEN}).encode()).decode()
        for bad in ("", sj.INVITE_PREFIX, "other:" + sj.make_invite("a:1", FP, TOKEN)[len(sj.INVITE_PREFIX):],
                    sj.INVITE_PREFIX + "!!!", sj.INVITE_PREFIX + v2, sj.make_invite("a b:1", FP, TOKEN),
                    sj.make_invite("a:1", FP.upper(), TOKEN), sj.make_invite("a:1", FP, "short")):
            with self.assertRaises(ValueError, msg=bad):
                sj.parse_invite(bad)

    def test_an_ipv6_invite_is_refused(self):
        with tempfile.TemporaryDirectory() as t:
            with self.assertRaisesRegex(ValueError, "IPv4 only"):
                sj.invite_command("[::1]:7839", Path(t) / "node" / "node.json")
            self.assertFalse((Path(t) / "node").exists())

    def test_a_badly_shaped_cluster_file_is_refused(self):
        with tempfile.TemporaryDirectory() as t:
            for text in ("[]", '{"nodes": {}}', '{"nodes": [1]}', "not json"):
                Path(t, "c.json").write_text(text)
                with self.assertRaisesRegex(ValueError, "c.json"):
                    sj.invite_command("127.0.0.1:7839", Path(t) / "node" / "node.json", cluster=Path(t, "c.json"))
            self.assertFalse((Path(t) / "node").exists())

    def test_addresses(self):
        self.assertEqual(sj.split_address("pc.lan"), ("pc.lan", sj.JOIN_PORT))
        self.assertEqual(sj.split_address("[::1]:8"), ("::1", 8))
        for bad in ("a:0", "a:99999", "a b", "a:1:2", "a/b:1", ""):
            with self.assertRaises(ValueError, msg=bad):
                sj.split_address(bad)


class ListenerCase(unittest.TestCase):
    """An admin's key folder of its own, an invite and its listener on 127.0.0.1."""

    @classmethod
    def setUpClass(cls):
        cls.keydir = tempfile.TemporaryDirectory()
        k = Path(cls.keydir.name)
        cls.admin_keys, cls.member = make_keys(k / "admin", "admin"), make_keys(k / "member", "member")
        cls.member_pem = (cls.member / "cert.pem").read_text()

    @classmethod
    def tearDownClass(cls):
        cls.keydir.cleanup()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.admin = Path(shutil.copytree(self.admin_keys, Path(self.tmp.name) / "admin"))
        self.fp = sj.fingerprint((self.admin / "cert.pem").read_text())
        self.inv = sj.Invite()
        self.err = io.StringIO()
        quiet = mock.patch.object(sys, "stderr", self.err)
        quiet.start()
        self.addCleanup(quiet.stop)
        srv = sj.JoinServer(("127.0.0.1", 0), sj.make_join_handler(self.admin, self.inv), sj.server_context(self.admin))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        self.port = srv.server_address[1]

    def post(self, token: str, body=None, fp: str | None = None, source: str = "127.0.0.1") -> tuple[int, dict]:
        body = body if body is not None else {"cert": self.member_pem, "name": "member", "agent": "127.0.0.1:7840"}
        c = http.client.HTTPSConnection("127.0.0.1", self.port, timeout=10, source_address=(source, 0),
                                        context=sj.client_context(fp or self.fp))
        try:
            c.request("POST", "/join", body if isinstance(body, bytes) else json.dumps(body),
                      {"Authorization": f"Bearer {token}"})
            r = c.getresponse()
            return r.status, json.loads(r.read())
        finally:
            c.close()

    def peers(self, folder: Path | None = None) -> list[str]:
        return sorted(p.name for p in (folder or self.admin / "peers").iterdir())


@unittest.skipIf(OPENSSL is None, "no openssl command to make the keys")
class ListenerTest(ListenerCase):
    """The join listener: one join per invite, refusals all alike, and nothing from the request in a path."""

    def test_joins_once(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(self.post(self.inv.token), (200, {"ok": True}))
        name = f"member-{sj.fingerprint(self.member_pem)[:16]}.pem"
        self.assertEqual(self.peers(), [name])
        self.assertEqual((self.admin / "peers" / name).read_text(), self.member_pem)
        self.assertIn("member-", out.getvalue())
        self.assertTrue(self.inv.done.is_set())
        self.assertEqual(self.post(self.inv.token), (403, {"ok": False, "error": "refused"}))

    def listen_with(self, cluster: Path) -> None:
        """A second listener for the same invite, recording its join in `cluster`."""
        srv = sj.JoinServer(("127.0.0.1", 0), sj.make_join_handler(self.admin, self.inv, cluster),
                            sj.server_context(self.admin))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        self.port = srv.server_address[1]

    def test_a_join_is_recorded_in_the_cluster_file(self):
        fp, admin_pem = sj.fingerprint(self.member_pem), (self.admin / "cert.pem").read_text()
        cluster = Path(self.tmp.name) / "cluster.json"
        cluster.write_text(json.dumps({"main": {}, "nodes": [{"name": "member", "fingerprint": fp,
                                                              "host": "192.0.2.11", "cache": 8}]}))
        self.listen_with(cluster)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(self.post(self.inv.token)[0], 200)
        self.assertEqual(json.loads(cluster.read_text())["nodes"], [
            {"name": "member", "fingerprint": fp, "host": "127.0.0.1", "cache": 8, "agent": "https://127.0.0.1:7840"}])
        self.assertIn("stage_fetch.py start --agent https://127.0.0.1:7840", out.getvalue())
        new = Path(self.tmp.name) / "new" / "cluster.json"
        self.assertEqual(sj.record_node(new, self.admin, "member", self.member_pem, "192.0.2.12:7840"),
                         ("member", None))
        self.assertEqual(sj.record_node(new, self.admin, "member", admin_pem, "192.0.2.13:7840")[0],
                         f"member-{sj.fingerprint(admin_pem)[:8]}")
        cl = json.loads(new.read_text())
        self.assertEqual((cl["tls_dir"], [n["host"] for n in cl["nodes"]]),
                         (str(self.admin), ["192.0.2.12", "192.0.2.13"]))
        self.assertEqual(cl["nodes"][0], {"name": "member", "fingerprint": fp, "agent": "https://192.0.2.12:7840",
                                          "host": "192.0.2.12", "port": 7841})

    def test_a_join_that_cannot_be_saved_keeps_nothing(self):
        cluster = Path(self.tmp.name) / "cluster.json"
        cluster.write_text('{"nodes": []}')
        self.listen_with(cluster)
        for target in ("write_json", "write_cert"):
            with mock.patch.object(sj, target, side_effect=OSError("disk full")):
                self.assertEqual(self.post(self.inv.token)[0], 500)
            self.assertEqual(cluster.read_text(), '{"nodes": []}')
            self.assertFalse((self.admin / "peers").exists() and self.peers())
        self.assertFalse(self.inv.done.is_set())

    def test_wrong_or_expired_refused_alike(self):
        answers = [self.post("x" * 43), self.post("x" * 43, b"x" * (sj.MAX_BODY + 1))]
        self.inv.deadline = time.time() - 1
        answers.append(self.post(self.inv.token))
        self.assertEqual(answers, [(403, {"ok": False, "error": "refused"})] * 3)
        self.assertEqual(self.err.getvalue().count(" refused: "), 1)
        self.assertEqual(self.peers(), [])

    def test_refusals_shown_are_capped(self):
        with mock.patch.object(sj, "MAX_REFUSED_SHOWN", 1):
            for source in ("127.0.0.1", "127.0.0.2"):
                self.assertEqual(self.post("x" * 43, source=source)[0], 403)
        self.assertEqual(self.err.getvalue().count(" refused: "), 1)
        self.assertIn("other addresses' refusals are not shown either", self.err.getvalue())

    def test_a_bad_body_does_not_use_the_invite(self):
        for body in (b"x" * (sj.MAX_BODY + 1), b"not json", {"cert": "no certificate", "name": "m", "agent": "a:1"},
                     {"cert": self.member_pem * 2, "name": "m", "agent": "a:1"},
                     {"cert": self.member_pem, "name": "m", "agent": "a b"}):
            self.assertEqual(self.post(self.inv.token, body), (403, {"ok": False, "error": "refused"}))
        self.assertEqual(self.peers(), [])
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(self.post(self.inv.token)[0], 200)

    def test_a_name_never_shapes_a_path(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.post(self.inv.token, {"cert": "junk\n" + self.member_pem + "more", "name": "../..\\CON.x/" + "n" * 99,
                                       "agent": "127.0.0.1:7840"})
        [name] = self.peers()
        self.assertRegex(name, r"^CONxn{28}-[0-9a-f]{16}\.pem$")
        self.assertEqual((self.admin / "peers" / name).read_text(), self.member_pem)

    def assert_closed(self, source: str = "127.0.0.1") -> None:
        """A new connection from `source` is closed as it comes."""
        with socket.create_connection(("127.0.0.1", self.port), timeout=5, source_address=(source, 0)) as s:
            with contextlib.suppress(ConnectionResetError):
                self.assertEqual(s.recv(1), b"")

    def test_connections_beyond_the_cap_are_closed(self):
        with mock.patch.object(sj, "MAX_CONNECTIONS", 2), mock.patch.object(sj, "MAX_PER_ADDRESS", 16):
            idle = [socket.create_connection(("127.0.0.1", self.port)) for _ in range(2)]
            time.sleep(0.5)
            self.assert_closed()
            for s in idle:
                s.close()
            time.sleep(0.5)
            self.assertEqual(self.post("x" * 43)[0], 403)

    def test_one_address_holds_at_most_two_connections(self):
        idle = [socket.create_connection(("127.0.0.1", self.port)) for _ in range(sj.MAX_PER_ADDRESS)]
        self.addCleanup(lambda: [s.close() for s in idle])
        time.sleep(0.5)
        self.assert_closed()
        self.assertEqual(self.post("x" * 43, source="127.0.0.2")[0], 403)

    def test_a_slow_request_is_cut_at_its_deadline(self):
        """One header line every 0.3 s keeps each read under its timeout; the deadline from the accept still ends it."""
        with mock.patch.object(sj, "JOIN_DEADLINE_S", 1):
            raw = socket.create_connection(("127.0.0.1", self.port), timeout=10)
            with sj.client_context(self.fp).wrap_socket(raw) as s:
                s.settimeout(0.3)
                start = time.monotonic()
                s.sendall(b"POST /join HTTP/1.0\r\n")
                while time.monotonic() - start < 8:
                    try:
                        s.sendall(b"X-Slow: 1\r\n")
                        if s.recv(1) == b"":
                            break
                    except TimeoutError:
                        continue
                    except OSError:
                        break
                self.assertLess(time.monotonic() - start, 4)

    def test_a_wrong_fingerprint_is_refused(self):
        with self.assertRaisesRegex(ssl.SSLError, "is not this PC's"):
            self.post(self.inv.token, fp="0" * 64)
        self.assertFalse(self.inv.done.is_set())


@unittest.skipIf(OPENSSL is None, "no openssl command to make the keys")
class JoinCommandTest(ListenerCase):
    """`join` against the listener: what each side has after, and nothing written when it fails."""

    def setUp(self):
        super().setUp()
        self.node_json = Path(self.tmp.name) / "node" / "node.json"
        self.keys = Path(shutil.copytree(self.member, self.node_json.parent / "stage-tls"))
        env = mock.patch.dict("os.environ", {"STRATA_STAGE_TLS": ""})
        env.start()
        self.addCleanup(env.stop)

    def join(self, fp: str | None = None, exe: Path | None = None, address: str | None = None) -> str:
        with contextlib.redirect_stdout(io.StringIO()) as out:
            sj.join_command(sj.make_invite(f"127.0.0.1:{self.port}", fp or self.fp, self.inv.token), self.node_json,
                            exe, address)
        return out.getvalue()

    def test_joins_and_the_agent_takes_the_admin_without_a_restart(self):
        cfg = {"_tls": self.keys, "bind": "127.0.0.1", "_stamp": sn.trust_stamp(self.keys),
               "_server_ctx": sn.tls_context(self.keys, True), "_client_ctx": sn.tls_context(self.keys, False)}
        agent = sn.TlsServer(("127.0.0.1", 0), sn.make_handler(cfg, sn.Workers(cfg), sn.Store(cfg)),
                             cfg["_server_ctx"], cfg)
        threading.Thread(target=agent.serve_forever, daemon=True).start()
        self.addCleanup(agent.server_close)
        self.addCleanup(agent.shutdown)
        url = f"https://127.0.0.1:{agent.server_address[1]}/info"
        with self.assertRaises(OSError):
            sn.https_opener(sn.tls_context(self.admin, False)).open(url, timeout=10)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.tmp.name)
        self.node_json = Path("node", "node.json")
        self.assertIn("made overseers/", self.join())
        admin_pem = (self.admin / "cert.pem").read_text()
        for folder in ("peers", "overseers"):
            [name] = self.peers(self.keys / folder)
            self.assertEqual((self.keys / folder / name).read_text(), admin_pem)
        [name] = self.peers()
        self.assertEqual((self.admin / "peers" / name).read_text(), self.member_pem)
        node = json.loads(self.node_json.read_text())
        self.assertEqual((node["tls_dir"], node["bind"], node["agent_port"]), (str(self.keys), "127.0.0.1", 7840))
        self.assertTrue(all(Path(node[k]).is_absolute() for k in ("exe", "log_dir", "tls_dir", "data_dir")))
        with sn.https_opener(sn.tls_context(self.admin, False)).open(url, timeout=10) as r:
            self.assertEqual(r.status, 200)

    def test_exe_makes_the_key_and_goes_in_a_new_node_json(self):
        exe = Path(self.tmp.name, "bin", "strata")
        exe.parent.mkdir()
        exe.touch()
        for f in ("cert.pem", "key.pem"):
            (self.keys / f).unlink()

        def keygen(argv, **kw):
            for f in ("cert.pem", "key.pem"):
                shutil.copyfile(self.member / f, Path(argv[2]) / f)
            return mock.Mock(returncode=0)

        with mock.patch.object(sj.subprocess, "run", side_effect=keygen) as run:
            self.join(exe=exe)
        self.assertEqual(run.call_args.args[0][:2], [str(exe.resolve()), "--stage-keygen"])
        self.assertEqual(json.loads(self.node_json.read_text())["exe"], str(exe.resolve()))
        self.assertEqual(sj.default_exe().parent, Path(sj.__file__).resolve().parent.parent / "engine")

    def test_a_wrong_fingerprint_changes_nothing(self):
        with self.assertRaisesRegex(SystemExit, "not the PC this invite is from"):
            self.join(fp="0" * 64)
        self.assertEqual(self.peers(self.keys / "peers"), [])
        self.assertFalse((self.keys / "overseers").exists() or self.node_json.exists())
        self.assertFalse(self.inv.done.is_set())

    def test_a_pc_with_an_overseer_does_not_join_another_pool(self):
        (self.keys / "overseers").mkdir()
        shutil.copyfile(self.admin_keys / "cert.pem", self.keys / "overseers" / "other.pem")
        with self.assertRaisesRegex(SystemExit, "already takes orders from 1 PC"):
            self.join()
        self.assertEqual(self.peers(self.keys / "peers"), [])
        self.assertFalse(self.inv.done.is_set())

    def test_peers_that_lose_the_agent_are_named(self):
        shutil.copyfile(self.member / "cert.pem", self.keys / "peers" / "old-main.pem")
        shutil.copyfile(self.admin_keys / "cert.pem", self.keys / "peers" / "admin.pem")
        line = next(x for x in self.join().splitlines() if "will not" in x)
        self.assertIn("old-main.pem", line)
        self.assertNotIn("admin.pem", line)

    def test_a_lost_answer_says_so(self):
        with mock.patch.object(http.client.HTTPSConnection, "getresponse", side_effect=ConnectionResetError("reset")), \
                self.assertRaisesRegex(SystemExit, "answer was lost"):
            self.join()
        self.assertTrue(self.inv.done.wait(5))

    def test_a_used_invite_changes_nothing(self):
        self.inv.done.set()
        with self.assertRaisesRegex(SystemExit, "refused"):
            self.join()
        self.assertEqual(self.peers(self.keys / "peers"), [])
        self.assertFalse(self.node_json.exists())

    def test_an_existing_key_and_node_json_are_kept_over_loopback(self):
        cert = (self.keys / "cert.pem").read_bytes()
        self.node_json.write_text(json.dumps({"exe": "none", "tls_dir": str(self.keys), "bind": "192.0.2.11"}))
        before = self.node_json.read_text()
        self.assertNotIn("restart", self.join())
        self.assertEqual(((self.keys / "cert.pem").read_bytes(), self.node_json.read_text()), (cert, before))

    def test_a_join_over_loopback_with_an_address_never_binds_loopback(self):
        """--address names a PC behind a tunnel, so node.json listens there or everywhere, never on 127.0.0.1."""
        self.join(address="192.0.2.50")
        self.assertEqual(json.loads(self.node_json.read_text())["bind"], "0.0.0.0")
        self.node_json.write_text(json.dumps({"exe": "none", "tls_dir": str(self.keys), "bind": "192.0.2.11"}))
        self.inv.done.clear()
        shutil.rmtree(self.keys / "overseers")
        with mock.patch.object(sj.socket.socket, "bind"):
            self.assertIn("bind: 192.0.2.11 -> 192.0.2.50", self.join(address="192.0.2.50"))
        self.assertEqual(json.loads(self.node_json.read_text())["bind"], "192.0.2.50")
        self.assertEqual([sj.bind_address("127.0.0.1", None), sj.bind_address("192.0.2.9", "192.0.2.50"),
                          sj.bind_address("127.0.0.1", "nat.example")], ["127.0.0.1", "192.0.2.9", "0.0.0.0"])

    def test_rebind_moves_only_a_specific_address(self):
        cfg = {"bind": "192.0.2.11", "agent_bind": "0.0.0.0", "agent_port": 17840}
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertTrue(sj.rebind(cfg, "192.0.2.20"))
            self.assertFalse(sj.rebind({"bind": "0.0.0.0", "agent_bind": ""}, "192.0.2.20"))
        self.assertEqual(cfg, {"bind": "192.0.2.20", "agent_bind": "0.0.0.0", "agent_port": 17840})
        self.assertIn("bind: 192.0.2.11 -> 192.0.2.20", out.getvalue())


@unittest.skipIf(OPENSSL is None, "no openssl command to make the keys")
class InviteCommandTest(unittest.TestCase):
    def test_prints_an_invite_and_makes_overseers_once(self):
        with tempfile.TemporaryDirectory() as t:
            keys = make_keys(Path(t) / "stage-tls", "admin")
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
            outs, real = [], sj.Invite
            for _ in range(2):
                with mock.patch.object(sj, "Invite", lambda: real(hours=0)), \
                        mock.patch.dict("os.environ", {"STRATA_STAGE_TLS": ""}), \
                        contextlib.redirect_stdout(io.StringIO()) as out:
                    sj.invite_command(f"127.0.0.1:{port}", Path(t) / "node.json")
                outs.append(out.getvalue())
            self.assertIn("made overseers/", outs[0])
            self.assertNotIn("made overseers/", outs[1])
            self.assertTrue((keys / "overseers").is_dir())
            line = next(x for x in outs[0].splitlines() if x.startswith(sj.INVITE_PREFIX))
            got = sj.parse_invite(line)
            self.assertEqual((got["addr"], got["fp"]), (f"127.0.0.1:{port}",
                                                        sj.fingerprint((keys / "cert.pem").read_text())))
            self.assertIn("expired", outs[0])
            self.assertTrue(re.search(r"waiting on port \d+", outs[0]))


if __name__ == "__main__":
    unittest.main()
