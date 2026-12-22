"""Tests for tools/stage_join.py: the invite string and the join listener, on 127.0.0.1 only.  The keys are made with
the openssl command, as tools/test_stage_node.py makes them (the tests that need them are skipped without it).

    python -m unittest tools.test_stage_join
"""
from __future__ import annotations

import base64
import contextlib
import fnmatch
import http.client
import io
import json
import os
import re
import shutil
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pool_members as pm  # noqa: E402
import stage_join as sj  # noqa: E402
import setup  # noqa: E402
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
                sj.invite_command("[::1]:7839", Path(t) / "node" / "node.json", Path(t) / "c.json")
            self.assertFalse((Path(t) / "node").exists())

    def test_a_badly_shaped_cluster_file_is_refused(self):
        with tempfile.TemporaryDirectory() as t:
            for text in ("[]", '{"nodes": {}}', '{"nodes": [1]}', "not json"):
                Path(t, "c.json").write_text(text)
                with self.assertRaisesRegex(ValueError, "c.json"):
                    sj.invite_command("127.0.0.1:7839", Path(t) / "node" / "node.json", Path(t, "c.json"))
            self.assertFalse((Path(t) / "node").exists())

    def test_addresses(self):
        self.assertEqual(sj.split_address("pc.lan"), ("pc.lan", sj.JOIN_PORT))
        self.assertEqual(sj.split_address("[::1]:8"), ("::1", 8))
        for bad in ("a:0", "a:99999", "a b", "a:1:2", "a/b:1", ""):
            with self.assertRaises(ValueError, msg=bad):
                sj.split_address(bad)


class ShortCodeTest(unittest.TestCase):
    VALUE, PC, MAIN = "01" * 16, "cd" * 32, "ef" * 32

    def test_each_input_changes_the_code_and_the_shape_is_word_word_nn(self):
        code = sj.short_code(self.VALUE, self.PC, self.MAIN)
        self.assertEqual(code, sj.short_code(self.VALUE, self.PC, self.MAIN))
        self.assertRegex(code, r"^[a-z]{3,6}-[a-z]{3,6}-\d\d$")
        others = {sj.short_code("02" * 16, self.PC, self.MAIN), sj.short_code(self.VALUE, "ce" * 32, self.MAIN),
                  sj.short_code(self.VALUE, self.PC, "ee" * 32)}
        self.assertEqual(len(others - {code}), 3)
        for bad in (("01" * 15, self.PC, self.MAIN), (self.VALUE, self.PC[:-2], self.MAIN),
                    (self.VALUE, self.PC, self.MAIN.upper())):
            with self.assertRaises(ValueError):
                sj.short_code(*bad)

    def test_sent_value(self):
        self.assertEqual([sj.sent_value(b) for b in (b'{"ok": true, "value": "' + b"ab" * 16 + b'"}', b'{"ok": true}',
                                                      b'{"value": "AB"}', b"[]", b"not json")],
                         ["ab" * 16, None, None, None, None])

    def test_the_word_list(self):
        """1,024 words of 3 to 6 lower-case letters, each once, no two one letter changed, added or taken apart."""
        words = sj.join_words()
        self.assertEqual((len(words), len(set(words))), (1024, 1024))
        self.assertEqual([w for w in words if not re.fullmatch(r"[a-z]{3,6}", w)], [])
        near, have = {}, set(words)
        for w in words:
            for i in range(len(w)):
                near.setdefault(w[:i] + "?" + w[i + 1:], []).append(w)
        self.assertEqual([ws for ws in near.values() if len(ws) > 1], [])
        self.assertEqual([w for w in words for i in range(len(w)) if w[:i] + w[i + 1:] in have], [])


class FetchCommandTest(unittest.TestCase):
    def test_whole_from_the_run_config_else_what_to_fill_in(self):
        """setup's <owner>--<name> folder, its pin and the pack's conversions.json give the whole command, quoted for
        this PC's shell (the key folder has a space); without them the line says what to fill in."""
        start = [sys.executable, Path(sj.__file__).with_name("stage_fetch.py"), "start", "--agent",
                 "https://192.0.2.12:7840", "--tls-dir", Path("my keys"), "--cluster", Path("c.json")]
        with tempfile.TemporaryDirectory() as t:
            run = {"cwd": t, "args": ["--native", "models/owner--Model-GGUF/Model-Q4-00001-of-00003.gguf",
                                      "--pack", "packs/p1", "--expert-profile", "data/expert-profile.bin"]}
            Path(t, "packs", "p1").mkdir(parents=True)
            Path(t, "packs", "p1", "conversions.json").write_text('{"compat_bf16": true}')

            def line() -> str:
                return sj.fetch_command("192.0.2.12:7840", Path("my keys"), Path("c.json"), run)

            shards, rest = "*Model-Q4-?????-of-00003.gguf", ["--pack", "p1", "--compat-bf16", "--profile",
                                                             "expert-profile.bin"]
            with mock.patch.dict(setup.HF_REVISIONS, {"owner/Model-GGUF": "c" * 40}):
                self.assertEqual(line(), sj.command_line(start + [f"owner/Model-GGUF@{'c' * 40}", shards, *rest]))
            self.assertTrue(line().startswith(sj.command_line(start + ["owner/Model-GGUF", shards, *rest])
                                              + ", with @COMMIT after the repository"), line())
            look_alikes = ["Q4/Model-Q4-00002-of-00003.gguf", "Q4/Model-Q4-v31-00001-of-00003.gguf",
                           "Model-Q4-00001-of-00004.gguf"]
            self.assertEqual([n for n in look_alikes if fnmatch.fnmatchcase(n, shards)], look_alikes[:1])
            run["args"][1] = "models/Model-Q4-00001-of-00003.gguf"
            Path(t, "packs", "p1", "conversions.json").unlink()
            self.assertIn(sj.command_line(["REPO", shards, "--pack", "p1", "--profile", "expert-profile.bin"])
                          + ", with REPO", line())
            self.assertTrue(line().endswith("and --compat-bf16 if setup built the pack with it"), line())
        self.assertIn(sj.command_line(["REPO", "FILES", "--pack", "PACK", "--profile", "PROFILE"])
                      + ", with REPO the Hugging Face owner/name",
                      sj.fetch_command("192.0.2.12:7840", Path("keys"), Path("c.json"), {}))

    def test_a_model_without_a_pack_names_its_shards_alone(self):
        """A NemoChonk run config names no pack and no profile: neither does the command."""
        run = {"arch": "nemochonk", "args": ["--native", "models/owner--NC-GGUF/NC-Q4-00001-of-00002.gguf"]}
        start = [sys.executable, Path(sj.__file__).with_name("stage_fetch.py"), "start", "--agent",
                 "https://192.0.2.12:7840", "--tls-dir", Path("keys"), "--cluster", Path("c.json")]
        with mock.patch.dict(setup.HF_REVISIONS, {"owner/NC-GGUF": "c" * 40}):
            self.assertEqual(sj.fetch_command("192.0.2.12:7840", Path("keys"), Path("c.json"), run),
                             sj.command_line([*start, f"owner/NC-GGUF@{'c' * 40}", "*NC-Q4-?????-of-00002.gguf"]))
        self.assertIsNone(sj.fetch_source({**run, "arch": "qwen"}))

    def test_command_line_quotes_for_each_shell(self):
        args = [r"C:\Program Files\Python\python.exe", "a b", "*x?"]
        self.assertEqual(sj.command_line(args, windows=True), r'"C:\Program Files\Python\python.exe" "a b" *x?')
        self.assertEqual(sj.command_line(args, windows=False), r"'C:\Program Files\Python\python.exe' 'a b' '*x?'")


class ListenerCase(unittest.TestCase):
    """An admin's key folder of its own, an invite and its listener on 127.0.0.1."""

    @classmethod
    def setUpClass(cls):
        cls.keydir = tempfile.TemporaryDirectory()
        k = Path(cls.keydir.name)
        cls.admin_keys, cls.member = make_keys(k / "admin", "admin"), make_keys(k / "member", "member")
        cls.member_pem = (cls.member / "cert.pem").read_text()
        cls.member_id = sj.fingerprint(cls.member_pem)[:16]

    @classmethod
    def tearDownClass(cls):
        cls.keydir.cleanup()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.admin = Path(shutil.copytree(self.admin_keys, Path(self.tmp.name) / "admin"))
        self.fp = sj.fingerprint((self.admin / "cert.pem").read_text())
        self.inv = sj.Invite()
        self.cluster = Path(self.tmp.name) / "my pool" / "cluster.json"
        self.err = io.StringIO()
        quiet = mock.patch.object(sys, "stderr", self.err)
        quiet.start()
        self.addCleanup(quiet.stop)
        srv = sj.JoinServer(("127.0.0.1", 0), sj.make_join_handler(self.admin, self.inv, self.cluster),
                            sj.server_context(self.admin))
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

    def waiting(self) -> list[dict]:
        return pm.load(self.cluster)["waiting"]

    def pool_files(self) -> list[tuple[str, bytes]]:
        """The cluster file's folder and peers/, except the lock file."""
        return sorted((p.name, p.read_bytes()) for f in (self.cluster.parent, self.admin / "peers") for p in f.iterdir()
                      if p.name != pm.LOCK)


@unittest.skipIf(OPENSSL is None, "no openssl command to make the keys")
class ListenerTest(ListenerCase):
    """The join listener: one join per invite, refusals all alike, and nothing from the request in a path."""

    def test_a_join_waits_and_changes_nothing_else(self):
        """The waiting entry is written, named "PC n" and without the name the PC sent; peers/ and the cluster file
        are untouched, and the invite is used."""
        self.cluster.parent.mkdir()
        self.cluster.write_text('{"nodes": [{"name": "PC 2", "fingerprint": "' + "ab" * 32 + '"}]}')
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(self.post(self.inv.token, {"cert": self.member_pem, "name": "../my-host",
                                                        "agent": "127.0.0.1:7840"}), (200, {"ok": True}))
        [w] = self.waiting()
        self.assertEqual({k: w[k] for k in ("fingerprint", "name", "agent", "pem")},
                         {"fingerprint": sj.fingerprint(self.member_pem), "name": "PC 3", "agent": "127.0.0.1:7840",
                          "pem": self.member_pem})
        self.assertNotIn("my-host", json.dumps(w))
        self.assertNotIn("value", w)
        self.assertEqual(self.peers(), [])
        self.assertEqual(json.loads(self.cluster.read_text())["nodes"], [{"name": "PC 2", "fingerprint": "ab" * 32}])
        self.assertIn(f"PC 3 joined and waits for approval (id {self.member_id}, agent", out.getvalue())
        self.assertIn(sj.command_line(["approve", self.member_id, self.cluster]), out.getvalue())
        self.assertTrue(self.inv.done.is_set())
        self.assertEqual(self.post(self.inv.token), (403, {"ok": False, "error": "refused"}))

    def test_an_invite_for_many_pcs_takes_joins_until_its_deadline(self):
        """Each join waits and the invite stays open; the same certificate again and any join after the deadline get
        the usual refusal.  An invite made as the command line makes it is for one PC, for an hour."""
        other = (make_keys(Path(self.tmp.name) / "other", "other") / "cert.pem").read_text()
        self.inv.many = True
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(self.post(self.inv.token), (200, {"ok": True}))
            self.assertEqual(self.post(self.inv.token), (403, {"ok": False, "error": "refused"}))
            self.assertEqual(self.post(self.inv.token, {"cert": other, "agent": "127.0.0.1:7841"}), (200, {"ok": True}))
        self.assertEqual((len(self.waiting()), self.inv.joins, self.inv.done.is_set()), (2, 2, False))
        self.inv.deadline = time.time() - 1
        self.cluster.with_name(pm.MEMBERS).unlink()
        self.assertEqual(self.post(self.inv.token), (403, {"ok": False, "error": "refused"}))
        self.assertEqual(self.waiting(), [])
        cli = sj.Invite()
        self.assertEqual((cli.many, round(cli.deadline - time.time())), (False, 3600))

    def test_a_join_with_code_gets_a_fresh_value_each_time(self):
        """The value is 16 bytes from secrets, kept in the waiting entry and sent back; the same certificate again
        gets a new one in its place, still one waiting PC.  Past MAX_JOINS the invite refuses."""
        self.inv.many = True
        body = {"cert": self.member_pem, "agent": "127.0.0.1:7840", "code": 1}
        with contextlib.redirect_stdout(io.StringIO()) as out, \
                mock.patch.object(sj.secrets, "token_bytes", wraps=sj.secrets.token_bytes) as rand:
            first, again = self.post(self.inv.token, body), self.post(self.inv.token, body)
        self.assertEqual([c.args for c in rand.call_args_list], [(16,), (16,)])
        self.assertEqual((first[0], again[0], len(first[1]["value"])), (200, 200, 32))
        self.assertNotEqual(first[1]["value"], again[1]["value"])
        [w] = self.waiting()
        self.assertEqual((w["name"], w["value"]), ("PC 2", again[1]["value"]))
        code = sj.short_code(again[1]["value"], sj.fingerprint(self.member_pem), self.fp)
        self.assertIn(f"PC 2 joined and waits for approval (id {self.member_id}, code {code}, agent", out.getvalue())
        self.inv.joins = sj.MAX_JOINS
        self.assertEqual(self.post(self.inv.token, body), (403, {"ok": False, "error": "refused"}))

    def test_every_join_again_counts_toward_the_invites_joins(self):
        """MAX_JOINS joins of one certificate with a code, each one a join again after the first: the next is refused,
        so one invite never allows more tries at an entry's code."""
        self.inv.many = True
        body = {"cert": self.member_pem, "agent": "127.0.0.1:7840", "code": 1}
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual({self.post(self.inv.token, body)[0] for _ in range(sj.MAX_JOINS)}, {200})
        self.assertEqual((self.inv.joins, len(self.waiting())), (sj.MAX_JOINS, 1))
        self.assertEqual(self.post(self.inv.token, body), (403, {"ok": False, "error": "refused"}))

    def test_a_known_certificate_is_refused(self):
        """This PC's own, one in peers/, one waiting, one removed or in the cluster file: the usual refusal, nothing
        written and the invite still good."""
        admin_pem = (self.admin / "cert.pem").read_text()
        fp = sj.fingerprint(self.member_pem)
        cases = [("own", lambda: None, admin_pem),
                 ("in peers/", lambda: shutil.copyfile(self.member / "cert.pem", self.admin / "peers" / "m.pem"), None),
                 ("waiting", lambda: pm.save(self.cluster, {"v": 1, "waiting": [
                     {"fingerprint": fp, "name": "PC 2", "agent": "192.0.2.12:7840", "at": 1}], "removed": []}), None),
                 ("removed", lambda: pm.save(self.cluster, {"v": 1, "waiting": [], "removed": [fp]}), None),
                 ("cluster", lambda: self.cluster.write_text(json.dumps({"nodes": [{"fingerprint": fp}]})), None)]
        self.cluster.parent.mkdir()
        for what, setup, pem in cases:
            setup()
            before = self.pool_files()
            self.assertEqual(self.post(self.inv.token, {"cert": pem or self.member_pem, "agent": "127.0.0.1:7840"}),
                             (403, {"ok": False, "error": "refused"}), what)
            self.assertEqual(self.pool_files(), before, what)
            for f in [self.admin / "peers" / "m.pem", self.cluster, self.cluster.with_name(pm.MEMBERS)]:
                f.unlink(missing_ok=True)
        self.assertFalse(self.inv.done.is_set())

    def test_a_full_pool_is_told_only_to_the_token_holder(self):
        """With MAX_WAITING PCs waiting, a join with the token gets 503 "full" and is not kept; without it, the usual
        refusal."""
        with mock.patch.object(pm, "MAX_WAITING", 0):
            self.assertEqual(self.post(self.inv.token), (503, {"ok": False, "error": "full"}))
            self.assertEqual(self.post("x" * 43), (403, {"ok": False, "error": "refused"}))
        self.assertEqual((self.waiting(), self.peers(), self.inv.done.is_set()), ([], [], False))

    def test_odd_line_ends_cannot_break_peers_at_approve(self):
        """A certificate sent with \\r\\r\\n or \\r\\n line ends is kept and written with plain ones, and after the
        approve this PC's key folder still loads."""
        for ends in ("\r\r\n", "\r\n"):
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(self.post(self.inv.token, {"cert": self.member_pem.replace("\n", ends),
                                                            "agent": "127.0.0.1:7840"})[0], 200, repr(ends))
            self.assertEqual(self.waiting()[0]["pem"], ssl.DER_cert_to_PEM_cert(ssl.PEM_cert_to_DER_cert(
                self.member_pem)))
            self.assertTrue(pm.approve(self.cluster, self.admin, self.member_id)[0])
            [name] = self.peers()
            self.assertNotIn(b"\r", (self.admin / "peers" / name).read_bytes())
            sn.tls_context(self.admin, False)
            sn.tls_context(self.admin, True)
            for f in (self.admin / "peers" / name, self.cluster, self.cluster.with_name(pm.MEMBERS)):
                f.unlink()
            self.inv.done.clear()

    def test_a_certificate_with_bytes_after_it_is_refused(self):
        """OpenSSL would load it as the PC's own certificate, under another fingerprint: refused like any bad join."""
        padded = ssl.DER_cert_to_PEM_cert(ssl.PEM_cert_to_DER_cert(self.member_pem) + b"\x00junk")
        ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT).load_verify_locations(cadata=padded)
        self.assertEqual(self.post(self.inv.token, {"cert": padded, "agent": "127.0.0.1:7840"}),
                         (403, {"ok": False, "error": "refused"}))
        self.assertEqual((self.waiting(), self.peers()), ([], []))
        self.assertIn("a certificate with bytes after it", self.err.getvalue())
        self.assertFalse(self.inv.done.is_set())

    def test_a_join_that_cannot_be_saved_keeps_nothing(self):
        with mock.patch.object(sj, "write_json", side_effect=OSError("disk full")):
            self.assertEqual(self.post(self.inv.token)[0], 500)
        self.assertEqual((self.waiting(), self.peers()), ([], []))
        self.assertFalse(self.inv.done.is_set())
        self.assertIn("nothing of it was kept: disk full", self.err.getvalue())

    def test_the_members_command_line(self):
        """list, approve, rename and remove on the cluster file's key folder; remove refuses a PC the run config
        serves, and approve prints how the PC gets its model."""
        with contextlib.redirect_stdout(io.StringIO()):
            self.post(self.inv.token)
        gone = Path(self.tmp.name) / "gone.json"
        self.cluster.write_text(json.dumps({"tls_dir": str(self.admin), "nodes": [], "main": {"config": str(gone)}}))
        run = Path(self.tmp.name) / "run.json"
        run.write_text(json.dumps({"pool_members": [self.member_id.upper()]}))

        def cli(*args: str) -> str:
            with mock.patch.object(sys, "argv", ["stage_join.py", *args]), \
                    mock.patch.dict("os.environ", {"STRATA_STAGE_TLS": ""}), \
                    contextlib.redirect_stdout(io.StringIO()) as out:
                sj.main()
            return out.getvalue()

        own = sj.fingerprint((self.admin / "cert.pem").read_text())[:16]
        listed = cli("list", str(self.cluster))
        self.assertTrue(listed.startswith(f"Main PC  {own}  this PC\nPC 2  {self.member_id}  waiting for approval "
                                          "since "), listed)
        with self.assertRaises(SystemExit):
            cli("approve", self.member_id, str(self.cluster), "--config", str(gone))
        self.assertEqual(len(self.waiting()), 1)
        self.assertIn("REPO FILES --pack PACK", cli("approve", self.member_id, str(self.cluster)))
        self.assertEqual(cli("list", str(self.cluster)).splitlines()[1], f"PC 2  {self.member_id}  member")
        cli("rename", self.member_id, "Server 2", str(self.cluster))
        with self.assertRaisesRegex(SystemExit, "Server 2 serves now"):
            cli("remove", self.member_id, str(self.cluster), "--config", str(run))
        for text, said in (("{}", f"^stage_join: {re.escape(str(run))} does not say which members serve \\(it has no "
                                  "\"pool_members\"\\): give the run config that serves now, or --not-serving when no "
                                  "running layout uses this PC$"),
                           ('{"pool_members": "x"}', "\"pool_members\" is not a list of ids$")):
            run.write_text(text)
            with self.assertRaisesRegex(SystemExit, said):
                cli("remove", self.member_id, str(self.cluster), "--config", str(run))
        with self.assertRaises(SystemExit):
            cli("remove", self.member_id, str(self.cluster))
        self.assertIn("Server 2 removed", cli("remove", self.member_id, str(self.cluster), "--not-serving"))
        self.assertEqual(cli("list", str(self.cluster)).splitlines()[1:], [])
        with self.assertRaisesRegex(SystemExit, "^stage_join: No PC with this id is waiting.$"):
            cli("refuse", self.member_id, str(self.cluster))

    def test_record_node(self):
        """An entry over the one with that fingerprint keeps its other keys; a new one with a taken name gets a piece
        of its fingerprint; a new file names the key folder."""
        fp, admin_pem = sj.fingerprint(self.member_pem), (self.admin / "cert.pem").read_text()
        new = Path(self.tmp.name) / "new" / "cluster.json"
        self.assertEqual(sj.record_node(new, self.admin, "member", self.member_pem, "192.0.2.12:7840"),
                         ("member", None))
        self.assertEqual(sj.record_node(new, self.admin, "member", admin_pem, "192.0.2.13:7840")[0],
                         f"member-{sj.fingerprint(admin_pem)[:8]}")
        cl = json.loads(new.read_text())
        cl["nodes"][0]["cache"] = 8
        new.write_text(json.dumps(cl))
        sj.record_node(new, self.admin, "other", self.member_pem, "192.0.2.14:7840")
        cl = json.loads(new.read_text())
        self.assertEqual((cl["tls_dir"], [n["host"] for n in cl["nodes"]]),
                         (str(self.admin), ["192.0.2.14", "192.0.2.13"]))
        self.assertEqual(cl["nodes"][0], {"name": "member", "fingerprint": fp, "agent": "https://192.0.2.14:7840",
                                          "host": "192.0.2.14", "port": 7841, "cache": 8})

    def test_wrong_or_expired_refused_alike(self):
        answers = [self.post("x" * 43), self.post("x" * 43, b"x" * (sj.MAX_BODY + 1))]
        self.inv.deadline = time.time() - 1
        answers.append(self.post(self.inv.token))
        self.assertEqual(answers, [(403, {"ok": False, "error": "refused"})] * 3)
        self.assertEqual(self.err.getvalue().count(" refused: "), 1)
        self.assertEqual((self.peers(), self.waiting()), ([], []))

    @unittest.skipIf(sys.platform == "darwin", "connects from 127.0.0.2, and macOS loopback has only 127.0.0.1")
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
        self.assertEqual(self.waiting(), [])
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(self.post(self.inv.token, {"cert": "junk\n" + self.member_pem + "more",
                                                        "agent": "127.0.0.1:7840"})[0], 200)
        self.assertEqual(self.waiting()[0]["pem"], self.member_pem)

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

    @unittest.skipIf(sys.platform == "darwin", "connects from 127.0.0.2, and macOS loopback has only 127.0.0.1")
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

    def test_a_stalled_body_holds_up_no_other_join(self):
        """A token holder sends its headers and no body: another join is answered at once.  When the invite closes
        before the stalled body comes, that join is refused."""
        other = (make_keys(Path(self.tmp.name) / "other", "other") / "cert.pem").read_text()
        body = json.dumps({"cert": other, "agent": "127.0.0.1:7841"}).encode()
        self.inv.many = True
        s = sj.client_context(self.fp).wrap_socket(socket.create_connection(("127.0.0.1", self.port), timeout=10))
        self.addCleanup(s.close)
        s.sendall(f"POST /join HTTP/1.0\r\nAuthorization: Bearer {self.inv.token}\r\nContent-Length: {len(body)}\r\n"
                  "\r\n".encode())
        time.sleep(0.5)
        start = time.monotonic()
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(self.post(self.inv.token), (200, {"ok": True}))
        self.assertLess(time.monotonic() - start, 3)
        self.inv.deadline = 0
        s.sendall(body)
        self.assertIn(b" 403 ", s.recv(4096))
        self.assertEqual([w["fingerprint"] for w in self.waiting()], [sj.fingerprint(self.member_pem)])

    def test_a_wrong_fingerprint_is_refused(self):
        with self.assertRaisesRegex(ssl.SSLError, "is not this PC's"):
            self.post(self.inv.token, fp="0" * 64)
        self.assertFalse(self.inv.done.is_set())


@unittest.skipIf(OPENSSL is None, "no openssl command to make the keys")
class JoinCommandTest(ListenerCase):
    """`join` against the listener: what each side has after, and nothing written when it fails."""

    def setUp(self):
        super().setUp()
        self.node_json = Path(self.tmp.name) / "strata node" / "node.json"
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
        self.node_json = Path("strata node", "node.json")
        out = self.join()
        self.assertIn("made overseers/", out)
        code = sj.short_code(self.waiting()[0]["value"], sj.fingerprint(self.member_pem), self.fp)
        self.assertIn(f"\n\n    {code}\n\nTell the pool's owner this code.\n", out)
        self.assertIn(f"this PC's long id, if the owner asks for it: {self.member_id}", out)
        self.assertIn("start this PC's agent with: " + sj.command_line(
            [sys.executable, Path(sj.__file__).with_name("stage_node.py"), self.node_json.resolve()]), out)
        admin_pem = (self.admin / "cert.pem").read_text()
        for folder in ("peers", "overseers"):
            [name] = self.peers(self.keys / folder)
            self.assertEqual((self.keys / folder / name).read_text(), admin_pem)
        self.assertEqual((self.peers(), self.waiting()[0]["pem"]), ([], self.member_pem))
        node = json.loads(self.node_json.read_text())
        self.assertEqual((node["tls_dir"], node["bind"], node["agent_port"]), (str(self.keys), "127.0.0.1", 7840))
        self.assertTrue(all(Path(node[k]).is_absolute() for k in ("exe", "log_dir", "tls_dir", "data_dir")))
        with self.assertRaises(OSError):
            sn.https_opener(sn.tls_context(self.admin, False)).open(url, timeout=10)
        self.assertTrue(pm.approve(self.cluster, self.admin, self.member_id)[0])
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

    def test_a_new_node_json_names_the_folder_of_the_cuda_wheels(self):
        """setup installs cuBLAS and the CUDA runtime into the Python's site-packages, not beside the engine: the keygen
        and node.json's "lib_dirs" need that folder too, or the agent's engine cannot start."""
        exe = Path(self.tmp.name, "engine", "strata")
        exe.parent.mkdir()
        exe.touch()
        site = Path(self.tmp.name, "venv", "site-packages")
        wheels = site / "nvidia" / "cu13" / ("bin/x86_64" if os.name == "nt" else "lib")
        wheels.mkdir(parents=True)
        (wheels / ("cublas64_13.dll" if os.name == "nt" else "libcublas.so.13")).touch()
        for f in ("cert.pem", "key.pem"):
            (self.keys / f).unlink()
        envs = []

        def keygen(argv, env, **kw):
            envs.append(env)
            for f in ("cert.pem", "key.pem"):
                shutil.copyfile(self.member / f, Path(argv[2]) / f)
            return mock.Mock(returncode=0)

        with mock.patch.object(sys, "path", [str(site), *sys.path]), \
                mock.patch.object(sj.subprocess, "run", side_effect=keygen):
            self.join(exe=exe)
        libs = json.loads(self.node_json.read_text())["lib_dirs"]
        self.assertEqual(libs[0], str(exe.parent.resolve()))
        self.assertIn(str(wheels), libs)
        self.assertIn(str(wheels), envs[0]["PATH" if os.name == "nt" else "LD_LIBRARY_PATH"].split(os.pathsep))

    def test_an_engine_without_its_libraries_says_so(self):
        exe = Path(self.tmp.name, "engine", "strata")
        exe.parent.mkdir()
        exe.touch()
        for f in ("cert.pem", "key.pem"):
            (self.keys / f).unlink()
        missing = (r"could not start \(exit {}\): the libraries it was built with \(CUDA's or AMD's\) are "
                   r"missing from .+engine")
        for code, said, why in ((0xC0000135, "", missing.format(3221225781)), (1, "", missing.format(1)),
                                (127, "libcublas.so.13: cannot open", missing.format(127) + r".+libcublas\.so\.13"),
                                (1, "bad folder", r"--stage-keygen .+: bad folder$")):
            with self.subTest(code=code, said=said):
                answer = mock.Mock(returncode=code, stderr=said, stdout="")
                with mock.patch.object(sj.subprocess, "run", return_value=answer), \
                        self.assertRaisesRegex(SystemExit, why):
                    self.join(exe=exe)
                self.assertFalse(self.node_json.exists())

    def test_the_key_line_comes_before_a_failure_through_a_pipe(self):
        """stdout to a pipe is buffered and the failure goes to stderr at exit, so the key line must be flushed."""
        for f in ("cert.pem", "key.pem"):
            (self.keys / f).unlink()
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        child = ("import shutil, sys; from pathlib import Path; from unittest import mock\n"
                 "sys.path.insert(0, sys.argv[1]); import stage_join as sj\n"
                 "def keygen(argv, **kw):\n"
                 "    [shutil.copyfile(Path(sys.argv[2], f), Path(argv[2], f)) for f in ('cert.pem', 'key.pem')]\n"
                 "    return mock.Mock(returncode=0)\n"
                 "with mock.patch.object(sj.subprocess, 'run', side_effect=keygen):\n"
                 "    sj.join_command(sys.argv[3], Path(sys.argv[4]), Path(sys.argv[2], 'cert.pem'))\n")
        r = subprocess.run([sys.executable, "-c", child, str(Path(sj.__file__).parent), str(self.member),
                            sj.make_invite(f"127.0.0.1:{port}", self.fp, self.inv.token), str(self.node_json)],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60)
        self.assertLess(r.stdout.index("made this PC's key"), r.stdout.index("cannot reach"), r.stdout)

    def test_a_wrong_fingerprint_changes_nothing(self):
        with self.assertRaisesRegex(SystemExit, r"127\.0\.0\.1:\d+ is not the PC this invite is from, no certificate "
                                                r"was added here \("):
            self.join(fp="0" * 64)
        self.assertEqual(self.peers(self.keys / "peers"), [])
        self.assertFalse((self.keys / "overseers").exists() or self.node_json.exists())
        self.assertFalse(self.inv.done.is_set())

    def test_a_port_that_ends_before_any_certificate_changes_nothing(self):
        """A used invite behind a tunnel: the connection ends before a certificate is seen, so nobody is blamed."""
        srv = socket.create_server(("127.0.0.1", 0))
        self.addCleanup(srv.close)

        def read_then_close():
            c = srv.accept()[0]
            c.recv(4096)
            c.close()

        threading.Thread(target=read_then_close, daemon=True).start()
        text = sj.make_invite(f"127.0.0.1:{srv.getsockname()[1]}", self.fp, self.inv.token)
        with self.assertRaisesRegex(SystemExit, r"127\.0\.0\.1:\d+ did not answer as an invite does \(the invite may "
                                                r"be used, cancelled or run out, or something else listens there\), "
                                                r"no certificate was added here"):
            sj.join_command(text, self.node_json)
        self.assertEqual(self.peers(self.keys / "peers"), [])
        self.assertFalse((self.keys / "overseers").exists() or self.node_json.exists())

    def test_nothing_listening_names_both_causes(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        with self.assertRaisesRegex(SystemExit, rf"cannot reach 127\.0\.0\.1:{port} \(.*\)\. Either no invite "
                                                rf"waits there now .*ask for a new one\), or a firewall drops TCP "
                                                rf"port {port} on the way"):
            sj.join_command(sj.make_invite(f"127.0.0.1:{port}", self.fp, self.inv.token), self.node_json)
        self.assertFalse((self.keys / "overseers").exists() or self.node_json.exists())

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
        with contextlib.redirect_stdout(io.StringIO()):
            with mock.patch.object(http.client.HTTPSConnection, "getresponse",
                                   side_effect=ConnectionResetError("reset")), \
                    self.assertRaisesRegex(SystemExit, "answer was lost"):
                self.join()
            self.assertTrue(self.inv.done.wait(5))

    def test_an_older_inviting_pc_gets_the_long_id(self):
        """A main PC that sends no value: the joining PC shows its long id as before, and no code."""
        with mock.patch.object(http.client.HTTPResponse, "read", return_value=b'{"ok": true}'):
            out = self.join()
        self.assertIn(f"this PC's id, for the owner to check: {self.member_id}", out)
        self.assertNotIn("Tell the pool's owner", out)

    def test_a_used_invite_changes_nothing(self):
        self.inv.done.set()
        with self.assertRaisesRegex(SystemExit, "refused"):
            self.join()
        self.assertEqual(self.peers(self.keys / "peers"), [])
        self.assertFalse(self.node_json.exists())

    def test_a_full_pool_says_so_and_changes_nothing(self):
        with mock.patch.object(pm, "MAX_WAITING", 0), \
                self.assertRaisesRegex(SystemExit, "the pool has too many PCs waiting for approval: ask its owner"):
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
        self.cluster.with_name(pm.MEMBERS).unlink()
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
                    sj.invite_command(f"127.0.0.1:{port}", Path(t) / "node.json", Path(t) / "cluster.json")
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
            cluster = Path(t) / "cluster.json"
            self.assertEqual(json.loads(cluster.read_text()), {"tls_dir": str(keys.resolve()), "nodes": []})
            pem = (make_keys(Path(t) / "pc2", "pc2") / "cert.pem").read_text()
            pm.add_waiting(cluster, keys, pem, "192.0.2.12:7840")
            with mock.patch.object(sys, "argv", ["stage_join.py", "approve", sj.fingerprint(pem)[:16], str(cluster)]), \
                    mock.patch.dict("os.environ", {"STRATA_STAGE_TLS": ""}), \
                    contextlib.redirect_stdout(io.StringIO()) as out:
                sj.main()
            self.assertIn("PC 2 approved", out.getvalue())

    def test_the_new_cluster_file_is_written_under_the_lock(self):
        """So an approve in another process cannot write the file between the check and the write."""
        with tempfile.TemporaryDirectory() as t:
            make_keys(Path(t) / "stage-tls", "admin")
            cluster, held, writes = Path(t) / "cluster.json", [], []
            real_lock, real_write, real_invite = pm.locked, sj.write_json, sj.Invite
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]

            @contextlib.contextmanager
            def watched(c):
                with real_lock(c):
                    held.append(c)
                    yield
                    held.pop()

            def write(path, obj):
                writes.append((path, bool(held)))
                real_write(path, obj)

            with mock.patch.object(pm, "locked", watched), mock.patch.object(sj, "write_json", write), \
                    mock.patch.object(sj, "Invite", lambda: real_invite(hours=0)), \
                    mock.patch.dict("os.environ", {"STRATA_STAGE_TLS": ""}), contextlib.redirect_stdout(io.StringIO()):
                sj.invite_command(f"127.0.0.1:{port}", Path(t) / "node.json", cluster)
            self.assertEqual(writes, [(cluster.resolve(), True)])

    def test_a_cluster_file_with_another_key_folder_is_refused(self):
        """The join checks one key folder and approve writes to the cluster file's: they must be the same one."""
        with tempfile.TemporaryDirectory() as t:
            keys = make_keys(Path(t) / "stage-tls", "admin").resolve()
            cluster = Path(t) / "cluster.json"
            for given in ({"tls_dir": str(Path(t) / "other")}, {}):
                cluster.write_text(json.dumps({**given, "nodes": []}))
                with mock.patch.dict("os.environ", {"STRATA_STAGE_TLS": ""}), \
                        self.assertRaises(ValueError) as e:
                    sj.invite_command("127.0.0.1:7839", Path(t) / "node.json", cluster)
                self.assertEqual(str(e.exception), f"{cluster.resolve()} names the key folder "
                                                   f"{given.get('tls_dir', '(none)')} (its \"tls_dir\"; "
                                                   f"STRATA_STAGE_TLS wins), but this PC's is {keys}: make both the "
                                                   "same folder, so approve trusts the PC in the folder the join "
                                                   "checked")
            self.assertFalse((keys / "overseers").exists())


if __name__ == "__main__":
    unittest.main()
