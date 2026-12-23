"""Tests for the remote-stage node agent (tools/stage_node.py: the file store, the model names, the clocks, its
HTTPS and who it takes), the shipper's node paths (tools/stage_ship.py) and the tuner's /start body and notes
(tools/stage_tune.py): no GPU, no engine, no network but 127.0.0.1.  The keys are made with the openssl command, as
`strata --stage-keygen` makes them (the tests that need them are skipped without it).

    python -m unittest tools.test_stage_node
"""
from __future__ import annotations

import contextlib
import errno
import hashlib
import http.client
import io
import ipaddress
import json
import os
import shutil
import socket
import ssl
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import pool_estimate as pp  # noqa: E402
import stage_fetch  # noqa: E402
import stage_join  # noqa: E402
import stage_node as sn  # noqa: E402
import stage_ship as ss  # noqa: E402
import stage_tune as st  # noqa: E402


def on_disk(p: Path) -> int:
    """The bytes a file occupies on the drive (a sparse file's holes take none)."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        f = ctypes.windll.kernel32.GetCompressedFileSizeW
        f.restype = wintypes.DWORD
        hi = wintypes.DWORD()
        lo = f(str(p), ctypes.byref(hi))
        return (hi.value << 32) | lo
    return os.stat(p).st_blocks * 512


OPENSSL = shutil.which("openssl")


def setUpModule():
    """Every test sees a drive with room to spare, so the agent's and the fetcher's FREE_MARGIN do not depend on how
    full the test PC's drive is; the tests of those floors set their own figure over it."""
    roomy = mock.patch.object(shutil, "disk_usage", return_value=shutil._ntuple_diskusage(1 << 50, 0, 1 << 49))
    roomy.start()
    unittest.addModuleCleanup(roomy.stop)


def make_keys(d: Path, name: str, ca: bool = False) -> Path:
    """A key folder as `strata --stage-keygen d name` makes it: an Ed25519 key, a self-signed certificate that signs
    nothing else, an empty peers/.  `ca`: a certificate authority's instead (one that may sign others)."""
    (d / "peers").mkdir(parents=True, exist_ok=True)
    # Its own config: the system openssl.cnf adds v3_ca's extensions as well, and a certificate that carries one
    # twice is one OpenSSL will not take as an issuer.
    ext = ("basicConstraints=critical,CA:TRUE\nkeyUsage=critical,keyCertSign,digitalSignature\n"
           "subjectKeyIdentifier=hash\n" if ca else
           "basicConstraints=critical,CA:FALSE\nkeyUsage=critical,digitalSignature\n"
           "extendedKeyUsage=serverAuth,clientAuth\n")
    (d / "req.cnf").write_text(f"[req]\ndistinguished_name=dn\nx509_extensions=v3\n[dn]\n[v3]\n{ext}")
    subprocess.run([OPENSSL, "req", "-x509", "-config", str(d / "req.cnf"), "-newkey", "ed25519", "-nodes",
                    "-days", "36500", "-keyout", str(d / "key.pem"), "-out", str(d / "cert.pem"),
                    "-subj", f"/O=Strata remote stage/CN={name}"],
                   check=True, capture_output=True, env=dict(os.environ, MSYS_NO_PATHCONV="1"))
    return d


def make_signed(d: Path, name: str, ca: Path) -> Path:
    """A key folder whose certificate the CA folder `ca` signed (not self-signed)."""
    (d / "peers").mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, MSYS_NO_PATHCONV="1")
    (d / "ext.cnf").write_text("[req]\ndistinguished_name=dn\n[dn]\n"
                               "[v3]\nbasicConstraints=critical,CA:FALSE\nkeyUsage=critical,digitalSignature\n"
                               "extendedKeyUsage=serverAuth,clientAuth\nauthorityKeyIdentifier=keyid\n")
    subprocess.run([OPENSSL, "req", "-new", "-config", str(d / "ext.cnf"), "-newkey", "ed25519", "-nodes",
                    "-keyout", str(d / "key.pem"), "-out", str(d / "req.pem"), "-subj", f"/CN={name}"],
                   check=True, capture_output=True, env=env)
    subprocess.run([OPENSSL, "x509", "-req", "-in", str(d / "req.pem"), "-CA", str(ca / "cert.pem"),
                    "-CAkey", str(ca / "key.pem"), "-set_serial", "2", "-days", "365", "-extfile", str(d / "ext.cnf"),
                    "-extensions", "v3", "-out", str(d / "cert.pem")], check=True, capture_output=True, env=env)
    return d


def trust(d: Path, other: Path) -> None:
    """d accepts other's certificate."""
    shutil.copyfile(other / "cert.pem", d / "peers" / f"{other.name}.pem")


class StoreTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.st = sn.Store({"data_dir": str(self.d), "drop_cache": False})

    def tearDown(self):
        self.tmp.cleanup()

    def put(self, rel, off, total, data, fp, mode=None, st=None):
        return (st or self.st).put(rel, off, total, io.BytesIO(data), len(data), mode, fp)

    def test_ranges_merge_and_fingerprint(self):
        self.assertTrue(self.put("models/m/a.gguf", 0, 100, b"x" * 10, "fp1")["ok"])
        self.put("models/m/a.gguf", 50, 100, b"y" * 10, "fp1")
        rg = self.st.ranges("models/m/a.gguf")
        self.assertEqual(rg["ranges"], [[0, 10], [50, 10]])
        self.assertEqual((rg["fp"], rg["recorded"]), ("fp1", True))
        (self.d / "models/m/whole.bin").write_bytes(b"w" * 8)
        rg = self.st.ranges("models/m/whole.bin")
        self.assertEqual((rg["size"], rg["ranges"], rg["recorded"]), (8, [], False))
        self.put("models/m/a.gguf", 10, 100, b"z" * 5, "fp1")
        self.assertEqual(self.st.ranges("models/m/a.gguf")["ranges"], [[0, 15], [50, 10]])

    def test_another_source_voids_what_was_written(self):
        self.put("models/m/a.gguf", 0, 100, b"x" * 10, "fp1")
        self.put("models/m/a.gguf", 20, 100, b"z" * 5, "fp2")   # same size, another fingerprint
        rg = self.st.ranges("models/m/a.gguf")
        self.assertEqual((rg["ranges"], rg["fp"]), ([[20, 5]], "fp2"))
        data = (self.d / "models/m/a.gguf").read_bytes()
        self.assertEqual(data[:10], b"\0" * 10)
        self.assertEqual(data[20:25], b"z" * 5)
        self.put("models/m/a.gguf", 0, 200, b"w" * 4, "fp2")    # another size
        self.assertEqual(self.st.ranges("models/m/a.gguf")["ranges"], [[0, 4]])
        self.assertEqual((self.d / "models/m/a.gguf").stat().st_size, 200)

    def test_legacy_sidecar_is_kept(self):
        (self.d / "models/m").mkdir(parents=True)
        (self.d / "models/m/b.gguf").write_bytes(b"\0" * 64)
        (self.d / "models/m/b.gguf.ranges.json").write_text(json.dumps([[0, 32]]))
        self.put("models/m/b.gguf", 32, 64, b"q" * 8, "fpb")
        rg = self.st.ranges("models/m/b.gguf")
        self.assertEqual((rg["ranges"], rg["fp"]), ([[0, 40]], "fpb"))

    def test_executables_need_allow_put_bin(self):
        self.assertFalse(self.put("bin/strata", 0, 4, b"abcd", None, mode="755")["ok"])
        self.assertFalse(self.put("bin/strata", 0, 4, b"abcd", None)["ok"])
        st2 = sn.Store({"data_dir": str(self.d), "drop_cache": False, "allow_put_bin": True})
        self.assertTrue(self.put("bin/strata", 0, 4, b"abcd", None, mode="755", st=st2)["ok"])

    def test_a_piece_that_leaves_too_little_free_is_refused(self):
        total, p = 2 << 30, self.d / "models/m/f.gguf"

        def put(offset: int, free: int) -> dict:
            with mock.patch.object(sn.shutil, "disk_usage", return_value=shutil._ntuple_diskusage(0, 0, free)):
                return self.put("models/m/f.gguf", offset, total, b"x" * 4, "fp")

        r = put(1000, sn.FREE_MARGIN + 3)
        self.assertEqual(r["error"], f"not enough space on this PC's drive for f.gguf: "
                                     f"{(sn.FREE_MARGIN + 3) / 1e9:.1f} GB free, and 10 GiB must stay free")
        self.assertFalse(p.exists())
        self.assertTrue(put(1000, sn.FREE_MARGIN + 4)["ok"])
        self.assertEqual(p.stat().st_size, total)
        self.assertFalse(put(5000, sn.FREE_MARGIN + 3)["ok"])
        self.assertEqual(self.st.ranges("models/m/f.gguf")["ranges"], [[1000, 4]])

    def test_bin_is_found_by_the_resolved_path(self):
        names = ["./bin/x", "models/../bin/x"] + (["BIN/x", "bin\\x"] if os.name == "nt" else [])
        for rel in names:
            self.assertFalse(self.put(rel, 0, 4, b"abcd", None)["ok"], rel)
        self.assertFalse((self.d / "bin/x").exists())

    def test_path_outside_data_dir(self):
        with self.assertRaises(ValueError):
            self.put("../evil", 0, 1, b"e", None)

    def test_concurrent_puts_to_one_file(self):
        # the shipper's pieces in flight: one file, other offsets, at once
        n, k = 256 << 10, 8
        total = n * k + 1000
        datas = [os.urandom(n) for _ in range(k)]
        go = threading.Barrier(k)
        out = [None] * k

        def put(i):
            go.wait()
            out[i] = self.put("models/m/c.gguf", i * n, total, datas[i], "fpc")

        ts = [threading.Thread(target=put, args=(i,)) for i in reversed(range(k))]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        for i in range(k):
            self.assertEqual(out[i]["sha256"], hashlib.sha256(datas[i]).hexdigest())
        self.assertEqual((self.d / "models/m/c.gguf").read_bytes(), b"".join(datas) + b"\0" * 1000)
        rg = self.st.ranges("models/m/c.gguf")
        self.assertEqual((rg["ranges"], rg["fp"], rg["size"]), ([[0, n * k]], "fpc", total))

    def test_put_streams_the_body(self):
        # read in pieces of at most 4 MiB (not the whole body at once), hashed on the way; a short body is not
        # recorded (what arrived of it is written, the next ship sends it again)
        class Trickle(io.BytesIO):
            def __init__(self, data):
                super().__init__(data)
                self.most = 0

            def read(self, size=-1):
                self.most = max(self.most, size)
                return super().read(min(size, 100_000))

        data = os.urandom((9 << 20) + 123)
        body = Trickle(data)
        r = self.st.put("models/m/s.gguf", 5, len(data) + 5, body, len(data), None, "fps")
        self.assertEqual(r["sha256"], hashlib.sha256(data).hexdigest())
        self.assertLessEqual(body.most, 4 << 20)
        self.assertEqual((self.d / "models/m/s.gguf").read_bytes()[5:], data)
        r = self.st.put("models/m/s.gguf", 5, len(data) + 5, io.BytesIO(data[:10]), 20, None, "fps")
        self.assertIn("10 bytes short", r["error"])
        # the 10 bytes it wrote are no longer counted as shipped (what was there is gone); the rest stays recorded
        self.assertEqual(self.st.ranges("models/m/s.gguf")["ranges"], [[15, len(data) - 10]])

    def test_damaged_retry_drops_the_recorded_range(self):
        # a piece recorded, its answer lost, the retry damaged on the way: the damaged bytes are on disk now, so the
        # range is no longer recorded and a resume sends it again
        good = os.urandom(1000)
        self.assertTrue(self.st.put("models/m/r.gguf", 100, 3000, io.BytesIO(good), 1000, None, "fpr",
                                    hashlib.sha256(good).hexdigest())["ok"])
        self.put("models/m/r.gguf", 2000, 3000, b"k" * 500, "fpr")
        bad = bytes([good[0] ^ 1]) + good[1:]
        r = self.st.put("models/m/r.gguf", 100, 3000, io.BytesIO(bad), 1000, None, "fpr",
                        hashlib.sha256(good).hexdigest())
        self.assertIn("damaged", r["error"])
        self.assertEqual(self.st.ranges("models/m/r.gguf")["ranges"], [[2000, 500]])

    def test_started_anew_meanwhile_is_not_recorded(self):
        # a put of one source still writing when a ship of another source starts the file anew: its bytes are not
        # recorded in the new source's sidecar
        st = self.st

        class Late(io.BytesIO):
            def __init__(self, data):
                super().__init__(data)
                self.once = True

            def read(self, size=-1):
                if self.once:
                    self.once = False
                    assert st.put("models/m/n.gguf", 0, 4000, io.BytesIO(b"n" * 10), 10, None, "fp-new")["ok"]
                return super().read(size)

        self.put("models/m/n.gguf", 0, 4000, b"o" * 10, "fp-old")
        r = st.put("models/m/n.gguf", 1000, 4000, Late(b"o" * 100), 100, None, "fp-old")
        self.assertIn("started anew", r["error"])
        rg = st.ranges("models/m/n.gguf")
        self.assertEqual((rg["ranges"], rg["fp"]), ([[0, 10]], "fp-new"))

    def test_cut_range(self):
        rs = [[0, 10], [20, 10], [40, 10]]
        self.assertEqual(sn.cut_range(rs, 5, 20), [[0, 5], [25, 5], [40, 10]])
        self.assertEqual(sn.cut_range(rs, 20, 10), [[0, 10], [40, 10]])
        self.assertEqual(sn.cut_range(rs, 42, 2), [[0, 10], [20, 10], [40, 2], [44, 6]])
        self.assertEqual(sn.cut_range(rs, 100, 5), rs)

    def test_new_file_is_sparse(self):
        total, n = 2 << 30, 1 << 20
        self.assertTrue(self.put("models/m/big.gguf", total - n, total, b"x" * n, "fp")["ok"])
        p = self.d / "models/m/big.gguf"
        self.assertEqual(p.stat().st_size, total)
        self.assertLess(on_disk(p), 64 << 20, "the gap before the written range was allocated")
        with open(p, "rb") as f:
            f.seek(total - n - 4)
            self.assertEqual(f.read(8), b"\0\0\0\0xxxx")


class StartCheckTest(unittest.TestCase):
    def test_refused_before_a_process_starts(self):
        w = sn.Workers({"exe": "false", "pack": "p", "native": "n", "ple_gguf": "q", "expert_profile": "e", "bind": "x"})
        self.assertIn("not allowed", w.start({"begin": 40, "extra": ["--expert-profile-save", "x"]})["error"])
        self.assertIn("both end and next", w.start({"begin": 24, "end": 40})["error"])

    def test_the_flags_info_lists_are_the_ones_a_start_checks(self):
        """/info's "extra_allow" is EXTRA_ALLOWED and node.json's own; a flag outside it is what /start refuses."""
        allowed = sn.allowed_flags({"extra_allow": ["--own-flag"]})
        self.assertEqual(set(allowed), sn.EXTRA_ALLOWED | {"--own-flag"})
        self.assertEqual(sn.refused_flags(["--own-flag", "1", "--kv", "int8", "--expert-profile-save", "x"], allowed),
                         ["--expert-profile-save"])


class SessionDirTest(unittest.TestCase):
    """node.json "stage_session_dir" / "stage_session_keep" and a /start's "session_dir": true - the worker's
    --stage-session-dir from node.json only (the caller names no path); without the field the argv is as before."""

    SESSIONS = os.path.abspath(os.sep + "srv-stage-sessions")

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.argv = []
        for name, value in (("gpu_info", []), ("ram_info", {"total_mib": 65536, "available_mib": 49152})):
            fact = mock.patch.object(sn, name, return_value=value)
            fact.start()
            self.addCleanup(fact.stop)

    def tearDown(self):
        self.tmp.cleanup()

    def workers(self, **extra):
        return sn.Workers({"exe": "strata", "bind": "127.0.0.1", "pack": "p", "native": "n", "expert_profile": "e",
                           "ple_gguf": "", "args": ["--kv", "int8"], "_tls": Path(self.tmp.name),
                           "log_dir": self.tmp.name, "drop_cache": False, **extra})

    def argv_of(self, w, req):
        """The worker's argv a /start runs (Popen faked: it records the argv and fails, so nothing starts)."""
        def popen(args, **kw):
            self.argv = list(args)
            raise OSError("not started (test)")
        with mock.patch.object(sn.subprocess, "Popen", side_effect=popen):
            r = w.start(req)
        self.assertIn("cannot start the worker", r.get("error", ""), r)
        return self.argv

    BASE = ["strata", "--serve", "--stage-worker", "7841", "--stage-begin", "40", "--pack", "p", "--native", "n",
            "--expert-profile", "e", "--expert-cache", "auto", "--prefill", "2048", "--stage-bind", "127.0.0.1",
            "--kv", "int8"]

    def test_off_without_the_field(self):
        w = self.workers(stage_session_dir=self.SESSIONS, stage_session_keep=6)
        self.assertEqual(self.argv_of(w, {"begin": 40}), self.BASE)
        self.assertEqual(self.argv_of(w, {"begin": 40, "session_dir": False}), self.BASE)
        self.assertEqual(self.argv_of(self.workers(), {"begin": 40}), self.BASE)   # (no folder in node.json)
        self.assertEqual(self.argv_of(w, {"begin": 40, "extra": ["--spec", "4"]}), self.BASE + ["--spec", "4"])

    def test_on_appends_node_json_folder(self):
        w = self.workers(stage_session_dir=self.SESSIONS)
        self.assertEqual(self.argv_of(w, {"begin": 40, "session_dir": True}),
                         self.BASE + ["--stage-session-dir", self.SESSIONS])

    def test_keep_passed_when_set(self):
        w = self.workers(stage_session_dir=self.SESSIONS, stage_session_keep=6)
        self.assertEqual(self.argv_of(w, {"begin": 40, "session_dir": True, "extra": ["--spec", "4"]}),
                         self.BASE + ["--stage-session-dir", self.SESSIONS, "--stage-session-keep", "6", "--spec", "4"])

    def test_refused_without_the_folder_or_a_bool(self):
        w = self.workers()
        with mock.patch.object(sn.subprocess, "Popen", side_effect=AssertionError("started")):
            self.assertIn("names no stage_session_dir", w.start({"begin": 40, "session_dir": True})["error"])
            w = self.workers(stage_session_dir=self.SESSIONS)
            for bad in ("yes", 1, "/tmp/x", None):
                self.assertIn("true or false", w.start({"begin": 40, "session_dir": bad})["error"], bad)

    def test_the_flag_is_not_an_extra(self):
        self.assertNotIn("--stage-session-dir", sn.EXTRA_ALLOWED)
        w = self.workers(stage_session_dir=self.SESSIONS)
        self.assertIn("not allowed", w.start({"begin": 40, "extra": ["--stage-session-dir", "/tmp/x"]})["error"])

    def test_config_checked(self):
        self.assertIsNone(sn.session_args({}))
        self.assertEqual(sn.session_args({"stage_session_dir": self.SESSIONS, "stage_session_keep": 1}),
                         ["--stage-session-dir", self.SESSIONS, "--stage-session-keep", "1"])
        for bad in ({"stage_session_dir": ""}, {"stage_session_dir": "   "}, {"stage_session_dir": "relative/dir"},
                    {"stage_session_dir": 5}, {"stage_session_dir": self.SESSIONS + "\n"},
                    {"stage_session_keep": 3},
                    {"stage_session_dir": self.SESSIONS, "stage_session_keep": 0},
                    {"stage_session_dir": self.SESSIONS, "stage_session_keep": True},
                    {"stage_session_dir": self.SESSIONS, "stage_session_keep": "4"}):
            with self.assertRaises(ValueError, msg=bad):
                sn.session_args(bad)
        node = Path(self.tmp.name) / "node.json"
        node.write_text(json.dumps({"stage_session_dir": "relative", "tls_dir": self.tmp.name}))
        with self.assertRaises(SystemExit) as got:
            sn.load_config(str(node))
        self.assertIn("stage_session_dir", str(got.exception))


class LentTest(unittest.TestCase):
    """node.json's "max_vram_gb" and "max_ram_gb": read again at each start, a worker's expert cache stops at the
    VRAM one, and a start whose layers' experts need more RAM is refused before anything runs."""

    setUp, tearDown, workers, argv_of = (SessionDirTest.setUp, SessionDirTest.tearDown, SessionDirTest.workers,
                                         SessionDirTest.argv_of)
    BASE = SessionDirTest.BASE

    def node(self, **fields) -> dict:
        """A worker config whose node.json file holds `fields`, over a model of four layers of experts (96 bytes each)."""
        node = Path(self.tmp.name, "node.json")
        node.write_text(json.dumps(fields))
        names = tuple(f"blk.{b}.ffn_{p}_exps.weight" for b in range(4) for p in ("gate", "up", "down"))
        write_gguf(Path(self.tmp.name, "m.gguf"), names)
        return {"_path": str(node), "native": str(Path(self.tmp.name, "m.gguf"))}

    def test_the_lent_figures_and_info(self):
        self.assertEqual(sn.lent(self.node(max_vram_gb=8, max_ram_gb=0.5, cards=[1])),
                         {"vram_mib": 8192, "ram_mib": 512, "cards": [1]})
        self.assertEqual(sn.lent(self.node(max_vram_gb=0, max_ram_gb="9", cards="1")),
                         {"vram_mib": None, "ram_mib": None, "cards": None})
        self.assertEqual(sn.lent({}), {"vram_mib": None, "ram_mib": None, "cards": None})

    def test_a_start_on_a_list_of_cards(self):
        """The cards go to the engine as --gpu, a VRAM limit of 11 GB is shared over them by size (the first card's
        reserve, then the later cards' own flag), and node.json's "cards" keeps the other cards out."""
        cards = [{"vram_mib": 8192}, {"vram_mib": 10240, "cuda": 0}, {"vram_mib": 12288, "cuda": 1}]
        with mock.patch.object(sn, "gpu_info", return_value=cards):
            argv = self.argv_of(self.workers(**self.node(max_vram_gb=11)), {"begin": 40, "gpu": [1, 2], "split": [44]})
            self.assertEqual(argv[4:8], ["--stage-begin", "40", "--gpu", "1,2"])
            self.assertEqual(argv[-4:], ["--vram-reserve-mib", "5120", "--vram-reserve-later-mib", "6144"])
            backwards = {"begin": 40, "gpu": [2, 0], "split": [44]}
            self.assertEqual(self.argv_of(self.workers(**self.node()), backwards)[6:8], ["--gpu", "0,2"])
            self.assertEqual(self.argv_of(self.workers(**self.node(cards=[2])), {"begin": 40})[6:8], ["--gpu", "2"])
            w = self.workers(**self.node(cards=[1]))
            self.assertEqual(self.argv_of(w, {"begin": 40})[6:8], ["--gpu", "1"])
            with mock.patch.object(sn.subprocess, "Popen", side_effect=AssertionError("started")):
                self.assertIn("lends only the cards [1]", w.start({"begin": 40, "gpu": [1, 2]})["error"])
                for bad in ([3], [1, 1], [], "1", [True], [[0]], [{}]):
                    self.assertIn("gpu must list this PC's cards by number, each once (3 found)",
                                  w.start({"begin": 40, "gpu": bad})["error"], bad)
                w = self.workers(**self.node(cards=[]))
                self.assertIn("this PC lends no graphics card (node.json cards)", w.start({"begin": 40})["error"])
        reads = iter([cards, cards, cards[:1]])
        with mock.patch.object(sn, "gpu_info", side_effect=lambda: next(reads)), \
                mock.patch.object(sn.subprocess, "Popen", side_effect=AssertionError("started")):
            self.assertIn("(1 found)", self.workers(**self.node()).start({"begin": 40, "gpu": [2]})["error"])

    def test_a_start_on_two_cards_gets_their_cut(self):
        """Layers 30-47 on cards 0 and 1, the RTX 3070 from 30 and the larger card from 37: --gpu, then the cut and the
        later card.  One card, with no split or an empty one, starts as before; a missing, wrong or out of range split
        is refused before anything runs."""
        cards = [{"vram_mib": 8192, "cuda": 1}, {"vram_mib": 10240, "cuda": 0}]
        with mock.patch.object(sn, "gpu_info", return_value=cards):
            w = self.workers(**self.node())
            argv = self.argv_of(w, {"begin": 30, "gpu": [0, 1], "split": [37]})
            self.assertEqual(argv[4:12], ["--stage-begin", "30", "--gpu", "0,1", "--layer-split", "37",
                                          "--split-device", "1"])
            relay = self.argv_of(w, {"begin": 30, "end": 40, "next": "x:1", "gpu": [0, 1], "split": [37]})
            self.assertEqual(relay[12:16], ["--layer-split", "37", "--split-device", "1"])
            one = self.argv_of(w, {"begin": 30, "gpu": [1]})
            self.assertEqual((one[4:9], self.argv_of(w, {"begin": 30, "gpu": [1], "split": []})),
                             (["--stage-begin", "30", "--gpu", "1", "--pack"], one))
            with mock.patch.object(sn.subprocess, "Popen", side_effect=AssertionError("started")):
                for req in ({"gpu": [0, 1]}, {"gpu": [0, 1], "split": [30]}, {"gpu": [0, 1], "split": [48, 50]},
                            {"gpu": [0, 1], "split": ["37"]}, {"gpu": [0, 1], "split": 37}, {"gpu": [1], "split": [37]},
                            {"split": [37]}, {"gpu": [0, 1], "split": [40], "end": 40, "next": "x:1"}):
                    self.assertEqual(w.start({"begin": 30, **req})["error"],
                                     "split must give one cut fewer than the cards in gpu, inside this worker's layers")

    def test_the_transfer_speeds_a_log_gives_are_kept_per_card(self):
        """The worker ran on cards 2 and 0 in that order: CUDA 0 is card 2, CUDA 1 card 0, and CUDA 2 is none of
        them.  A later start that measures nothing keeps what was kept, and a card swapped since shows none."""
        log = ("strata generate: PCIe probe: 25.7 GB/s host->device (best of 25.7 25.6) -> pcie_frac 0.55\n"
               "strata generate: layer split: CUDA1 PCIe probe 6.2 GB/s (best of 6.2) -> pcie_frac 0.17\n"
               "strata generate: layer split: CUDA2 PCIe probe 9.9 GB/s (best of 9.9) -> pcie_frac 0.17\n")
        self.assertEqual(sn.probe_links(log, [2, 0]), {2: 25.7, 0: 6.2})
        path = Path(self.tmp.name, sn.LINKS_FILE)
        gpus = [{"name": "RTX 3080"}, {"name": "RTX 3080"}, {"name": "RTX 3070"}]
        with mock.patch.object(sn.time, "time", return_value=1000.5):
            sn.card_links(path, {2: 25.7}, gpus)
        sn.card_links(path, {})
        self.assertEqual([(g["link_gbps"], g["link_at"]) for g in sn.with_links(gpus, sn.card_links(path))],
                         [(None, None), (None, None), (25.7, 1000)])
        self.assertIsNone(sn.with_links([*gpus[:2], {"name": "RTX 5070"}], sn.card_links(path))[2]["link_gbps"])

    def test_a_start_over_the_ram_limit_is_refused(self):
        cfg = self.node(max_ram_gb=1)
        self.assertEqual(sn.experts_mib(cfg["native"], 1, 3) * 2**20, 192)
        self.assertEqual(sn.experts_mib(cfg["native"], 2, None) * 2**20, 192)
        w = self.workers(**cfg)
        need = mock.patch.object(sn, "experts_mib", side_effect=lambda native, begin, end: 2000 if end else 500)
        with need, mock.patch.object(sn.subprocess, "Popen", side_effect=AssertionError("started")):
            self.assertIn("need 2.0 GB of RAM, and this PC lends at most 1 GB",
                          w.start({"begin": 0, "end": 3, "next": "x:1"})["error"])
        with need:
            self.assertEqual(self.argv_of(w, {"begin": 2})[:6], self.BASE[:4] + ["--stage-begin", "2"])

    def test_a_start_over_the_free_ram_is_refused(self):
        """No limit set, 8 GB available: layers of 4000 MiB do not fit beside a worker's own 4.5 GB, 3000 MiB do."""
        w = self.workers(**self.node())
        free = mock.patch.object(sn, "ram_info", return_value={"total_mib": 65536, "available_mib": 8192})
        with free, mock.patch.object(sn, "experts_mib", return_value=4000), \
                mock.patch.object(sn.subprocess, "Popen", side_effect=AssertionError("started")):
            self.assertEqual(w.start({"begin": 2})["error"], "these layers need 3.9 GB of RAM, and this PC has 8.0 GB "
                                                             "free, of which it keeps 4.5 GB for the worker itself")
        with free, mock.patch.object(sn, "experts_mib", return_value=3000):
            self.assertEqual(self.argv_of(w, {"begin": 2})[:6], self.BASE[:4] + ["--stage-begin", "2"])

    def test_the_vram_limit_is_a_reserve(self):
        cfg = self.node(max_vram_gb=6)
        with mock.patch.object(sn, "gpu_info", return_value=[{"vram_mib": 4096}, {"vram_mib": 10240, "cuda": 0}]):
            argv = self.argv_of(self.workers(**cfg), {"begin": 40})
            self.assertEqual(argv[len(self.BASE):], ["--vram-reserve-mib", "4096"])
            argv = self.argv_of(self.workers(**cfg), {"begin": 40, "extra": ["--vram-reserve-mib", "5000"]})
            self.assertEqual(argv[-2:], ["--vram-reserve-mib", "5000"])
        self.assertEqual(sn.vram_reserve([], 6144, []), [])

    def test_the_vram_limit_counts_from_the_free_vram_at_the_start(self):
        """Other programs hold 11 GB of a 16 GB card: a 4 GB limit leaves 1 GB of the 5 free, and with less free than
        the limit there is no reserve; the server's own figure still counts from the card's size."""
        card = {"vram_mib": 16384, "free_mib": 5120, "cuda": 0}
        self.assertEqual(sn.vram_reserve([], 4096, [card], free=True, windows=False), ["--vram-reserve-mib", "1024"])
        self.assertEqual(sn.vram_reserve([], 4096, [{**card, "free_mib": 3000}], free=True, windows=False), [])
        self.assertEqual(sn.vram_reserve([], None, [card], free=True, windows=False), [])
        self.assertEqual(sn.vram_reserve([], 4096, [card], windows=False), ["--vram-reserve-mib", "12288"])

    def test_on_windows_what_others_hold_is_reserved(self):
        """The engine on Windows misses what other programs hold: a game on the card is reserved with no limit, a
        limit below the free VRAM sets it, and an idle card or one whose figure is not above the engine's own default
        or the asked reserve gets no flag.  An idle later card gets the engine's default, not the first card's,
        unless a later reserve is asked."""
        game = [{"vram_mib": 16303, "free_mib": 5836, "cuda": 0}]
        self.assertEqual(sn.vram_reserve([], None, game, free=True, windows=True), ["--vram-reserve-mib", "10467"])
        self.assertEqual(sn.vram_reserve([], 3000, game, free=True, windows=True), ["--vram-reserve-mib", "13303"])
        idle = [{"vram_mib": 16303, "free_mib": 15200, "cuda": 0}]
        self.assertEqual(sn.vram_reserve([], None, idle, free=True, windows=True), [])
        self.assertEqual(sn.vram_reserve(["--vram-reserve-mib", "11000"], None, game, free=True, windows=True), [])
        self.assertEqual(sn.vram_reserve([], None, [{**game[0], "shared": True}], free=True, windows=True), [])
        idle = [*game, {"vram_mib": 24576, "free_mib": 24000}]
        self.assertEqual(sn.vram_reserve([], None, idle, free=True, windows=True, cards=[0, 1]),
                         ["--vram-reserve-mib", "10467", "--vram-reserve-later-mib", "1280"])
        self.assertEqual(sn.vram_reserve(["--vram-reserve-later-mib", "2000"], None, idle, free=True, windows=True,
                                         cards=[0, 1]), ["--vram-reserve-mib", "10467"])

    def test_the_vram_limit_holds_against_the_caller(self):
        self.assertEqual(sn.vram_reserve([], 12288, [{"vram_mib": 10240}]), [])
        w = self.workers(**self.node(max_vram_gb=6))
        with mock.patch.object(sn.subprocess, "Popen", side_effect=AssertionError("started")):
            self.assertIn("lends at most 6 GB of VRAM (node.json max_vram_gb), so its expert cache must be auto, not 8",
                          w.start({"begin": 0, "cache": 8})["error"])


class NemoChonkTest(unittest.TestCase):
    """A model without a pack (a NemoChonk GGUF): node.json's "nemochonk" program runs it, with its own arguments, under
    the same checks as a model with one."""

    setUp, tearDown, workers, argv_of = (SessionDirTest.setUp, SessionDirTest.tearDown, SessionDirTest.workers,
                                         SessionDirTest.argv_of)
    MODEL = {"dir": "nc", "native": "nc-00001-of-00002.gguf"}
    PROGRAM = {"exe": "strata-nemochonk", "args": ["--cpu-threads", "8"], "lib_dirs": ["/nc/lib"]}

    def nc_workers(self, **extra) -> sn.Workers:
        """An agent whose data_dir holds a 40-block model in two shards, blocks 8 and 23 without experts."""
        d = Path(self.tmp.name, "models", "nc")
        d.mkdir(parents=True, exist_ok=True)
        names = [f"blk.{b}.ffn_{p}_exps.weight" for b in range(40) if b not in (8, 23) for p in ("up", "down")]
        write_gguf(d / self.MODEL["native"], names[:30],
                   {"general.architecture": "nemochonk", "nemochonk.block_count": 40})
        write_gguf(d / "nc-00002-of-00002.gguf", names[30:])
        return self.workers(data_dir=self.tmp.name, **{"nemochonk": self.PROGRAM, **extra})

    def test_the_command_line_for_three_cuts(self):
        """From block 8, 36 and 23, the last on two cards: the program and arguments of the "nemochonk" block alone, and
        nothing of the pack, the profile or node.json's own "args"."""
        native = str(Path(self.tmp.name, "models", "nc", self.MODEL["native"]))
        cards = [{"vram_mib": 8192, "cuda": 1}, {"vram_mib": 10240, "cuda": 0}]
        for begin, asked, flags in ((8, {}, []), (36, {"gpu": [1]}, ["--gpu", "1"]),
                                    (23, {"gpu": [0, 1], "split": [30]},
                                     ["--gpu", "0,1", "--layer-split", "30", "--split-device", "1"])):
            with mock.patch.object(sn, "gpu_info", return_value=cards):
                argv = self.argv_of(self.nc_workers(), {
                    "begin": begin, "prefill": 1024, "model": self.MODEL, "extra": ["--max-context", "65536"], **asked})
            self.assertEqual(argv, ["strata-nemochonk", "--serve", "--stage-worker", "7841", "--stage-begin", str(begin),
                                    *flags, "--native", native, "--prefill", "1024", "--stage-bind", "127.0.0.1",
                                    "--cpu-threads", "8", "--max-context", "65536"])

    def test_its_library_folders_and_the_vram_limit(self):
        """Its own "lib_dirs" else node.json's go on the library path, and the PC's VRAM limit becomes the reserve."""
        envs = []

        def popen(args, env, **kw):
            envs.append((env["PATH" if os.name == "nt" else "LD_LIBRARY_PATH"].split(os.pathsep)[0], args[-2:]))
            raise OSError("not started (test)")
        with mock.patch.object(sn, "gpu_info", return_value=[{"vram_mib": 10240, "cuda": 0}]), \
                mock.patch.object(sn.subprocess, "Popen", side_effect=popen):
            for program in (self.PROGRAM, {"exe": "strata-nemochonk"}):
                self.nc_workers(lib_dirs=["/own/lib"], max_vram_gb=6, nemochonk=program).start(
                    {"begin": 23, "model": self.MODEL})
        self.assertEqual(envs, [("/nc/lib", ["--vram-reserve-mib", "4096"]),
                                ("/own/lib", ["--vram-reserve-mib", "4096"])])

    def test_refused_before_a_process_starts(self):
        w = self.nc_workers(extra_allow=["--own-flag"], stage_session_dir=SessionDirTest.SESSIONS)
        ask = {"begin": 23, "model": self.MODEL}
        with mock.patch.object(sn.subprocess, "Popen", side_effect=AssertionError("started")):
            self.assertIn('needs a "nemochonk" program', self.nc_workers(nemochonk=None).start(ask)["error"])
            for bad in ("..", "../nc", "nc/x", "C:x", ""):
                for k in ("dir", "native"):
                    self.assertIn("plain file or directory name",
                                  w.start({**ask, "model": {**self.MODEL, k: bad}})["error"], bad)
            self.assertIn("native is not shipped here",
                          w.start({**ask, "model": {**self.MODEL, "native": "other.gguf"}})["error"])
            for flag in ("--expert-profile", "--mmproj", "--model", "--dump-taps", "--own-flag", "--spec"):
                self.assertIn("not allowed here", w.start({**ask, "extra": [flag, "x"]})["error"], flag)
            for more in ({"cache": 900}, {"session_dir": True}):
                self.assertIn("a model without a pack takes no", w.start({**ask, **more})["error"])
            free = mock.patch.object(sn, "ram_info", return_value={"available_mib": sn.FREE_KEEP_MIB})
            with free:
                self.assertIn("for the worker itself", w.start(ask)["error"])

    def test_files_that_cannot_run_leave_the_old_worker_running(self):
        """No RAM limit is set.  A missing or unreadable shard, a folder and another model's file are refused while the
        worker on the port runs; the same model with its architecture named reaches the stop."""
        first, second = (Path(self.tmp.name, "models", "nc", f"nc-0000{i}-of-00002.gguf") for i in (1, 2))
        ask = {"begin": 36, "model": self.MODEL}
        other = {"general.architecture": "qwen4exp", "qwen4exp.block_count": 48}

        def folder():
            first.unlink()
            first.mkdir()

        def start(spoil) -> tuple[dict, mock.Mock]:
            w = self.nc_workers()
            spoil()
            old = w.procs[7841] = mock.Mock(**{"poll.return_value": None})
            w.reqs[7841] = {"begin": 30}
            with mock.patch.object(sn.subprocess, "Popen", side_effect=OSError("not started (test)")):
                answer = w.start(ask)
            self.assertEqual(w.reqs.get(7841), None if old.terminate.called else {"begin": 30})
            return answer, old

        named = {"general.architecture": "nemochonk", "nemochonk.block_count": 40}
        answer, old = start(lambda: write_gguf(first, ("blk.36.a",), named))
        self.assertIn("cannot start the worker", answer["error"])
        old.terminate.assert_called_once()
        for name, spoil, why in (
                ("second shard missing", second.unlink, second.name),
                ("second shard is text", lambda: second.write_text("not a model " * 9), "not a GGUF file"),
                ("second shard of another model", lambda: write_gguf(second, ("blk.36.a",), other), "qwen4exp"),
                ("first shard is text", lambda: first.write_text("not a model " * 9), "not a GGUF file"),
                ("another model", lambda: write_gguf(first, ("blk.36.a",), other), "qwen4exp"),
                ("no model facts", lambda: write_gguf(first, ("blk.36.a",)), "nemochonk.block_count"),
                ("no architecture", lambda: write_gguf(first, ("blk.36.a",), {"nemochonk.block_count": 40}),
                 "general.architecture"),
                ("a folder", folder, first.name)):
            with self.subTest(name):
                answer, old = start(spoil)
                old.terminate.assert_not_called()
                self.assertIn("this model cannot run here: ", answer["error"])
                self.assertIn(why, answer["error"])

    def test_the_block_is_checked(self):
        sn.check_nemochonk(None)
        sn.check_nemochonk(self.PROGRAM)
        for bad in ("strata-nemochonk", {}, {"exe": ""}, {"exe": 1}, {"exe": "x", "args": "--a"},
                    {"exe": "x", "args": [1]}, {"exe": "x", "lib_dirs": [None]}, {"exe": "x", "data_dir": "/"}):
            with self.assertRaises(ValueError, msg=bad):
                sn.check_nemochonk(bad)

    def test_info_gives_its_version(self):
        """The version is what the program prints, read again when the file changes, and None when it does not run; a
        PC without the block reports nothing."""
        exe = Path(self.tmp.name, "strata-nemochonk.exe")
        exe.write_bytes(b"")
        exe.chmod(0o755)
        says = ["strata-nemochonk 0.1.81\n"]

        def info(cfg: dict) -> dict:
            w = self.workers(**cfg)
            handler = sn.make_handler(w.cfg, w, sn.Store(w.cfg), sn.Services(w.cfg), sn.Fetcher(w.cfg))
            h = handler.__new__(handler)
            h.path, h.authorized, got = "/info", lambda path: True, []
            h.reply = lambda code, obj: got.append(obj)
            with mock.patch.object(sn, "pc_info", return_value={"gpus": [], "ram": {}, "drive": None}), \
                    mock.patch.object(sn, "trust_ids", return_value=None), \
                    mock.patch.object(sn, "VERSION_WAIT_S", 30), \
                    mock.patch.object(sn.subprocess, "run", side_effect=lambda args, **kw:
                                      subprocess.CompletedProcess(args, 0, says[0])):
                h.do_GET()
            return got[0]
        program = {"nemochonk": {"exe": str(exe)}}
        self.assertEqual(info(program)["nemochonk"], {"version": "0.1.81"})
        says[0] = "strata-nemochonk 0.1.82\n"
        self.assertEqual(info(program)["nemochonk"], {"version": "0.1.81"})
        os.utime(exe, (1, 1))
        self.assertEqual(info(program)["nemochonk"], {"version": "0.1.82"})
        self.assertEqual(info({"nemochonk": {"exe": str(exe) + ".gone"}})["nemochonk"], {"version": None})
        self.assertNotIn("nemochonk", info({}))
        self.assertRegex(sn.program_version(sys.executable), r"^3\.\d+")

    def test_info_does_not_wait_for_a_slow_program(self):
        """/info answers without the version while the program still runs; what it then prints is kept, and a run that
        ended without an answer is made again.  Nothing depends on timing: the first /info waits 0 s for a program that
        started and cannot end, the later ones up to 30 s."""
        submit = sn.VERSION_RUNS.submit
        exe = Path(self.tmp.name, "strata-nemochonk.exe")
        exe.write_bytes(b"")
        exe.chmod(0o755)
        w = self.workers(nemochonk={"exe": str(exe)})
        handler = sn.make_handler(w.cfg, w, sn.Store(w.cfg), sn.Services(w.cfg), sn.Fetcher(w.cfg))

        def version() -> str | None:
            h = handler.__new__(handler)
            h.path, h.authorized, got = "/info", lambda path: True, []
            h.reply = lambda code, obj: got.append(obj)
            h.do_GET()
            return got[0]["nemochonk"]["version"]

        def printed(args):
            return subprocess.CompletedProcess(args, 0, "strata-nemochonk 0.1.89\n")

        def timeout(args):
            raise subprocess.TimeoutExpired(args, 10)

        for stamp, (end, count) in enumerate(((printed, 1), (timeout, 2),
                                              (lambda args: subprocess.CompletedProcess(args, 127, ""), 2)), 1):
            os.utime(exe, (stamp, stamp))
            began, go, runs = threading.Event(), threading.Event(), []

            def run(args, **kw):
                if args[1:] != ["--version"]:
                    raise OSError("not run (test)")
                runs.append(args)
                if len(runs) > 1:
                    return printed(args)
                began.set()
                go.wait(30)
                return end(args)

            def started(*args):
                future = submit(*args)
                began.wait(30)
                return future
            with self.subTest(count=count), mock.patch.object(sn.subprocess, "run", side_effect=run), \
                    mock.patch.object(sn, "pc_info", return_value={"gpus": [], "ram": {}, "drive": None}), \
                    mock.patch.object(sn, "trust_ids", return_value=None), \
                    mock.patch.object(sn.VERSION_RUNS, "submit", started):
                with mock.patch.object(sn, "VERSION_WAIT_S", 0):
                    self.assertIsNone(version())
                go.set()
                with mock.patch.object(sn, "VERSION_WAIT_S", 30):
                    self.assertEqual((version(), version(), len(runs)), ("0.1.89", "0.1.89", count))


class CardCutsTest(unittest.TestCase):
    """The order a PC's cards run in and the cuts the pool gives between them."""

    RTX_3070 = {"name": "RTX 3070", "vram_mib": 8192, "sms": 46, "max_clock_mhz": 2100, "cuda": 1}
    RTX_3080 = {"name": "RTX 3080", "vram_mib": 10240, "sms": 68, "max_clock_mhz": 2100, "cuda": 0}

    def test_the_largest_card_runs_last(self):
        """By VRAM, then SMs x clock, then number; one card, the default card and the lender's list as before."""
        gpus = [self.RTX_3080, self.RTX_3070]
        self.assertEqual(sn.served_gpus(gpus, [0, 1]), [1, 0])
        self.assertEqual(sn.served_gpus([{"vram_mib": 8192, "sms": 46}, {"vram_mib": 8192, "sms": 68}], [1, 0]), [0, 1])
        self.assertEqual(sn.served_gpus([{}, {}], [1, 0]), [0, 1])
        self.assertEqual([sn.served_gpus(gpus, c) for c in ([1], None, [])], [[1], [0], []])
        self.assertEqual(sn.served_gpus(gpus, None, [1]), [1])

    def test_a_pcs_layers_are_shared_by_speed_within_memory(self):
        """The main PC's 30 layers: 12 on the RTX 3070 by SMs (13 by VRAM), the rest on the RTX 3080; a worker's 18
        from layer 30; a fast card with little VRAM stops at its VRAM share; one card has no cut."""
        self.assertEqual(sn.card_cuts(0, 30, [self.RTX_3070, self.RTX_3080]), [12])
        self.assertEqual(sn.card_cuts(30, 48, [self.RTX_3070, self.RTX_3080]), [37])
        small = {**self.RTX_3080, "vram_mib": 2048, "sms": 136}
        self.assertEqual(sn.card_cuts(0, 30, [small, self.RTX_3070]), [6])
        self.assertEqual(sn.card_cuts(0, 30, [self.RTX_3080]), [])
        self.assertEqual(sn.card_cuts(0, 4, [self.RTX_3070, self.RTX_3070, self.RTX_3070]), [2, 3])
        self.assertEqual([sn.card_cuts(0, k, [self.RTX_3070, self.RTX_3080]) for k in (3, 4)], [[2], [2]])

    def test_cards_that_cannot_share_are_refused(self):
        for cards, end in (([{"name": "RX 7900", "vram_mib": 24576}, self.RTX_3080], 30),
                           ([{**self.RTX_3070, "sms": None}, self.RTX_3080], 30), ([self.RTX_3070, self.RTX_3080], 2),
                           ([self.RTX_3070] * 3, 3)):
            with self.subTest(end=end), self.assertRaises(ValueError):
                sn.card_cuts(0, end, cards)


@unittest.skipIf(OPENSSL is None, "no openssl command to make the keys")
class EnvTest(unittest.TestCase):
    def test_node_json_env_goes_into_the_agents_environment(self):
        """node.json's "env" is set in the agent's environment, which its workers inherit; a malformed one stops it."""
        with tempfile.TemporaryDirectory() as tmp:
            node = Path(tmp, "node.json")
            for bad in ({"A B": "1"}, {"A": 1}, ["A=1"]):
                node.write_text(json.dumps({"env": bad, "tls_dir": tmp}))
                with self.subTest(env=bad), self.assertRaisesRegex(SystemExit, "env must be"):
                    sn.load_config(str(node))
            keys = make_keys(Path(tmp, "k"), "pc")
            node.write_text(json.dumps({"env": {"HSA_ENABLE_SDMA": "0"}, "tls_dir": str(keys)}))
            with mock.patch.dict(os.environ, {"STRATA_STAGE_TLS": ""}):
                sn.load_config(str(node))
                self.assertEqual(os.environ["HSA_ENABLE_SDMA"], "0")


class ModelTest(unittest.TestCase):
    """/start's "model": a model shipped under data_dir, by plain names."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        m = self.d / "models" / "q4"
        m.mkdir(parents=True)
        for i in (1, 2, 3):
            (m / f"M-0000{i}-of-00003.gguf").write_bytes(b"")
        (self.d / "packs" / "pk").mkdir(parents=True)
        (self.d / "data").mkdir()
        (self.d / "data" / "prof.bin").write_bytes(b"")
        self.w = sn.Workers({"exe": "x", "bind": "x", "data_dir": str(self.d)})

    def tearDown(self):
        self.tmp.cleanup()

    def test_shipped_model(self):
        d = self.d
        m = self.w.model({"model": {"dir": "q4", "native": "M-00001-of-00003.gguf", "pack": "pk",
                                    "profile": "prof.bin"}})
        self.assertEqual(Path(m["native"]), d / "models" / "q4" / "M-00001-of-00003.gguf")
        self.assertEqual(m["ple_gguf"], "")   # not named: no --ple-gguf (a worker never runs the PLE layer)
        self.assertEqual(Path(m["pack"]), d / "packs" / "pk")
        self.assertEqual(Path(m["expert_profile"]), d / "data" / "prof.bin")
        m = self.w.model({"model": {"dir": "q4", "native": "M-00001-of-00003.gguf", "pack": "pk",
                                    "profile": "prof.bin", "ple": "M-00002-of-00003.gguf"}})
        self.assertEqual(Path(m["ple_gguf"]), d / "models" / "q4" / "M-00002-of-00003.gguf")

    def test_names_only(self):
        # "C:.." and "C:x": a drive on Windows would replace data_dir as the root; "..." is "." to Windows; NUL and
        # COM1 are devices in any directory.  The message: refused by name, not because the file is missing.
        for bad in ("../q4", "q4/x", "..", ".", "...", "", "a\\b", "C:..", "C:x", "q4 ", "~", "%TEMP%", "NUL",
                    "com1.txt", "a:b"):
            with self.assertRaisesRegex(ValueError, "plain file or directory name", msg=bad):
                self.w.model({"model": {"dir": bad, "native": "M-00001-of-00003.gguf", "pack": "pk"}})
            with self.assertRaisesRegex(ValueError, "plain file or directory name", msg=bad):
                self.w.model({"model": {"dir": "q4", "native": "M-00001-of-00003.gguf", "pack": "pk",
                                        "profile": bad}})
        for good in ("q4.1", "UD-Q4_K_XL", "nul2", "console"):   # names that only look like the above
            with self.assertRaisesRegex(ValueError, "not shipped here", msg=good):
                self.w.model({"model": {"dir": good, "native": "M-00001-of-00003.gguf", "pack": "pk"}})

    def test_not_shipped(self):
        with self.assertRaisesRegex(ValueError, "not shipped here"):
            self.w.model({"model": {"dir": "q4", "native": "M-00001-of-00003.gguf", "pack": "other",
                                    "profile": "prof.bin"}})

    def test_no_model_anywhere(self):
        with self.assertRaisesRegex(ValueError, "must name a model"):
            self.w.model({})
        self.assertIn("must name a model", self.w.start({"begin": 40})["error"])

    def test_node_json_model(self):
        w = sn.Workers({"exe": "x", "bind": "x", "pack": "p", "native": "n", "expert_profile": "e"})
        self.assertEqual(w.model({}), {"pack": "p", "native": "n", "ple_gguf": "", "expert_profile": "e"})

    def test_no_clocks_asked(self):
        self.assertEqual(self.w.lock_clocks(), "")


class FakeProc:
    def __init__(self):
        self.code = None

    def poll(self):
        return self.code


class ClocksTest(unittest.TestCase):
    """gpu_clocks: locked while a worker runs, reset when none does (nvidia-smi faked)."""

    def setUp(self):
        self.calls = []
        self.rc = 0
        run = lambda args, **kw: (self.calls.append(args[1:]),   # noqa: E731
                                  subprocess.CompletedProcess(args, self.rc, "", "Insufficient Permissions"))[1]
        self.patches = [mock.patch.object(sn.shutil, "which", return_value="nvidia-smi"),
                        mock.patch.object(sn.subprocess, "run", side_effect=run),
                        mock.patch.object(sn, "gpu_info", return_value=[])]
        for p in self.patches:
            p.start()
        self.w = sn.Workers({"exe": "x", "bind": "x",
                             "gpu_clocks": {"graphics": [1500, 1905], "memory": [7001, 7001], "gpu": 0}})

    def tearDown(self):
        for p in self.patches:
            p.stop()

    def test_lock_then_reset_when_none_runs(self):
        a, b = FakeProc(), FakeProc()
        self.w.procs.update({7841: a, 7842: b})
        note = self.w.lock_clocks()
        self.assertEqual(note, "graphics 1500-1905 MHz: locked; memory 7001-7001 MHz: locked")
        self.assertEqual(self.calls, [["-i", "0", "-lgc", "1500,1905"], ["-i", "0", "-lmc", "7001,7001"]])
        self.calls.clear()
        self.w.reap()                      # both run: nothing reset
        self.assertEqual(self.calls, [])
        a.code = 0
        self.w.reap()                      # one exited on its own, the other runs: still nothing
        self.assertEqual(self.calls, [])
        b.code = 0
        self.w.reap()                      # none runs: reset once
        self.assertEqual(self.calls, [["-i", "0", "-rgc"], ["-i", "0", "-rmc"]])
        self.w.reap()
        self.assertEqual(len(self.calls), 2)

    def test_the_lock_covers_the_workers_cards(self):
        self.w.procs[7841] = FakeProc()
        self.w.lock_clocks([2])
        self.assertEqual(self.calls[0], ["-i", "0,2", "-lgc", "1500,1905"])
        self.calls.clear()
        self.w.procs[7841].code = 0
        self.w.reap()
        self.assertEqual(self.calls, [["-i", "0,2", "-rgc"], ["-i", "0,2", "-rmc"]])

    def test_a_card_written_as_text_is_locked_too(self):
        self.w.cfg["gpu_clocks"]["gpu"] = "0"
        self.w.procs[7841] = FakeProc()
        self.w.lock_clocks([1])
        self.assertEqual(self.calls[0], ["-i", "0,1", "-lgc", "1500,1905"])

    def test_not_locked_says_so(self):
        self.rc = 1
        self.w.procs[7841] = FakeProc()
        self.assertIn("NOT locked (Insufficient Permissions; the agent needs administrator / root)",
                      self.w.lock_clocks())

    def test_worker_gone_before_the_lock(self):
        p = FakeProc()
        p.code = 1                         # exited while the agent was about to lock: no lock left behind
        self.w.procs[7841] = p
        self.assertEqual(self.w.lock_clocks(), "")
        self.assertEqual(self.calls, [])
        self.assertFalse(self.w.clocks_locked)

    def test_close_stops_a_start_under_way(self):
        self.w.close()
        killed = []
        fake = mock.Mock(**{"kill.side_effect": lambda: killed.append(1), "wait.return_value": 0})
        with tempfile.TemporaryDirectory() as logs, mock.patch.object(sn.subprocess, "Popen", return_value=fake), \
                mock.patch.object(sn.Workers, "model", return_value={"pack": "p", "native": "n", "ple_gguf": "",
                                                                      "expert_profile": "e"}):
            self.w.cfg.update({"_tls": Path(logs), "log_dir": logs})
            r = self.w.start({"begin": 40, "port": 7899})
        self.assertEqual(r["error"], "the agent is stopping")
        self.assertEqual(killed, [1])
        self.assertEqual(self.w.procs, {})
        self.assertEqual(self.calls, [])   # no clock lock for it


FAKE_WORKER = """\
import os, sys, time
mode = os.environ.get("FAKE_WORKER", "sleep")
print("fake worker", os.getpid(), flush=True)
print("keys", os.environ.get("STRATA_STAGE_TLS"), "token", os.environ.get("STRATA_STAGE_TOKEN"), flush=True)
if mode == "fail":       # ends before it listens
    sys.exit(2)
if os.environ.get("FAKE_PROBE"):
    print(f"strata generate: PCIe probe: {os.environ['FAKE_PROBE']} GB/s host->device (best of 1)", flush=True)
if os.environ.get("FAKE_CACHE_GIB"):
    print(f"strata generate: expert cache 900 slots, {os.environ['FAKE_CACHE_GIB']} GiB of VRAM; policy is", flush=True)
print("strata stage worker: listening on 127.0.0.1:7899 (TLS 1.3)", flush=True)
if mode == "exit":       # ends by itself (a stall report, a crash)
    time.sleep(float(os.environ.get("FAKE_LIFE", "0.1")))
    sys.exit(3)
time.sleep(120)
"""


class SupervisionTest(unittest.TestCase):
    """A worker that ends by itself starts again (node.json "restart"), against a fake worker: a Python script that
    says "listening on" and then exits or sleeps (FAKE_WORKER=exit|sleep|fail)."""

    PORT = 7899

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        fake = self.d / "fake_worker.py"
        fake.write_text(FAKE_WORKER)
        real = subprocess.Popen
        popen = lambda args, **kw: real([sys.executable, "-I", str(fake)] + list(args[1:]), **kw)  # noqa: E731
        self.patches = [mock.patch.object(sn.subprocess, "Popen", side_effect=popen),
                        mock.patch.object(sn, "LISTEN_POLL_S", 0.05),
                        mock.patch.object(sn, "RESTART_FIRST_S", 0.2),
                        mock.patch.object(sn, "RESTART_MAX_S", 0.8),
                        mock.patch.object(sn, "gpu_info", return_value=[]),
                        mock.patch.dict(os.environ, {"FAKE_WORKER": "exit", "FAKE_LIFE": "0.1"})]
        for p in self.patches:
            p.start()
        self.said = []
        self.w = self.workers()

    def workers(self, **extra):
        w = sn.Workers({"exe": "strata", "bind": "127.0.0.1", "pack": "p", "native": "n", "expert_profile": "e",
                        "_tls": self.d / "keys", "log_dir": str(self.d), "drop_cache": False, **extra})
        w.say = self.said.append
        return w

    def tearDown(self):
        self.w.close()
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def port(self) -> dict:
        return self.w.ports().get(str(self.PORT), {})

    def until(self, what, timeout=15.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if what():
                return True
            time.sleep(0.02)
        self.fail(f"not reached in {timeout} s: {self.port()} {self.said}")

    def delays(self) -> list[float]:
        return [float(m.split("starting it again in ")[1].split(" s")[0]) for m in self.said
                if "starting it again in" in m]

    def test_restart_after_an_unexpected_exit(self):
        r = self.w.start({"begin": 40, "port": self.PORT})
        self.assertTrue(r["ok"], r)
        self.assertEqual((self.port()["begin"], self.port()["end"]), (40, None))
        first = (self.d / f"stage-worker-{self.PORT}.log").read_text()
        os.environ["FAKE_WORKER"] = "sleep"   # the restarted one stays up
        self.until(lambda: self.port().get("restarts") == 1 and self.port().get("running"))
        st = self.port()
        self.assertEqual((st["last_exit"], st["next_restart_at"], st["supervised"]), (3, None, True))
        self.assertEqual(self.delays(), [0.2])
        self.until(lambda: "listening on" in (self.d / f"stage-worker-{self.PORT}.log").read_text())
        # the run before kept as .prev.log (one generation), not truncated
        self.assertEqual((self.d / f"stage-worker-{self.PORT}.prev.log").read_text(), first)
        self.assertNotEqual((self.d / f"stage-worker-{self.PORT}.log").read_text().split("\n")[0],
                            first.split("\n")[0])   # another process

    def test_ports_give_the_running_workers_expert_cache(self):
        """Read from the log once it listens, again after a restart of its own, kept through the late exit of a worker
        the port replaced, gone after a stop."""
        os.environ.update(FAKE_CACHE_GIB="7.00", FAKE_LIFE="1.0")
        self.assertTrue(self.w.start({"begin": 40, "port": self.PORT})["ok"])
        self.assertEqual(self.port()["expert_cache_mib"], 7168)
        os.environ.update(FAKE_WORKER="sleep", FAKE_CACHE_GIB="6.50")
        self.until(lambda: self.port().get("restarts") == 1 and self.port().get("expert_cache_mib") == 6656)
        self.w.exited(self.PORT, self.w.gens[self.PORT] - 1, 0, 1.0)
        self.assertEqual(self.port()["expert_cache_mib"], 6656)
        self.w.stop(self.PORT)
        self.assertIsNone(self.port()["expert_cache_mib"])

    def test_ports_give_the_cards_and_their_speed_is_kept(self):
        """A worker on card 1 of two: /info's port names it, with no split, and the speed its log gives stays after a
        stop.  On both cards the port gives the cut between them too."""
        os.environ.update(FAKE_WORKER="sleep", FAKE_PROBE="6.2")
        with mock.patch.object(sn, "gpu_info", return_value=[{"vram_mib": 8192}, {"vram_mib": 10240}]):
            self.assertTrue(self.w.start({"begin": 40, "port": self.PORT, "gpu": [1]})["ok"])
            self.assertEqual((self.port()["gpu"], self.port()["split"]), ([1], None))
            self.w.stop(self.PORT)
            self.assertEqual(sn.card_links(self.w.links_path())["1"][0], 6.2)
            self.assertTrue(self.w.start({"begin": 40, "port": self.PORT, "gpu": [0, 1], "split": [44]})["ok"])
        self.assertEqual((self.port()["gpu"], self.port()["split"]), ([0, 1], [44]))

    def test_worker_gets_the_key_folder(self):
        # the agent's own folder, so the worker accepts the main processes the agent does; an old token is not passed
        os.environ["FAKE_WORKER"] = "sleep"
        with mock.patch.dict(os.environ, {"STRATA_STAGE_TOKEN": "old"}):
            self.assertTrue(self.w.start({"begin": 40, "port": self.PORT})["ok"])
        log = (self.d / f"stage-worker-{self.PORT}.log").read_text()
        self.assertIn(f"keys {self.d / 'keys'} token None", log)

    def test_backoff_grows_to_its_cap(self):
        self.assertTrue(self.w.start({"begin": 40, "port": self.PORT})["ok"])
        self.until(lambda: len(self.delays()) >= 4)
        self.w.stop(self.PORT)
        self.assertEqual(self.delays()[:4], [0.2, 0.4, 0.8, 0.8])

    def test_long_run_starts_the_backoff_again(self):
        os.environ["FAKE_LIFE"] = "0.5"
        with mock.patch.object(sn, "RESTART_STABLE_S", 0.3):
            self.assertTrue(self.w.start({"begin": 40, "port": self.PORT})["ok"])
            self.until(lambda: len(self.delays()) >= 3)
            self.w.stop(self.PORT)
        self.assertEqual(self.delays()[:3], [0.2, 0.2, 0.2])

    def test_failed_restart_counts_as_an_end(self):
        self.assertTrue(self.w.start({"begin": 40, "port": self.PORT})["ok"])
        os.environ["FAKE_WORKER"] = "fail"
        self.until(lambda: len(self.delays()) >= 3)
        os.environ["FAKE_WORKER"] = "sleep"
        self.until(lambda: self.port().get("running"))
        self.assertEqual(self.delays()[:3], [0.2, 0.4, 0.8])
        self.assertTrue(any("the restart failed: exit 2" in m for m in self.said), self.said)

    def test_no_restart_after_stop(self):
        os.environ["FAKE_WORKER"] = "sleep"
        self.assertTrue(self.w.start({"begin": 40, "port": self.PORT})["ok"])
        self.assertEqual(self.w.stop(self.PORT), [self.PORT])
        time.sleep(0.6)
        st = self.port()
        self.assertEqual((st["running"], st["restarts"], st["next_restart_at"], st["supervised"]), (False, 0, None, False))
        self.assertEqual(self.delays(), [])

    def test_stop_and_close_cancel_a_pending_restart(self):
        for end in ("stop", "close"):
            self.said.clear()
            with mock.patch.object(sn, "RESTART_FIRST_S", 0.8):
                w = self.w = self.workers()
                os.environ["FAKE_WORKER"] = "exit"
                self.assertTrue(w.start({"begin": 40, "port": self.PORT})["ok"])
                self.until(lambda: self.port().get("next_restart_at") is not None)
                os.environ["FAKE_WORKER"] = "sleep"
                gen = w.gens[self.PORT]
                w.stop(self.PORT) if end == "stop" else w.close()
                w._restart(self.PORT, gen)   # a timer that fired anyway (just before its cancel)
                time.sleep(1.2)
            self.assertEqual((w.procs, w.timers, self.port()["restarts"]), ({}, {}, 0), end)
            self.assertFalse(any("starting it again (restart" in m for m in self.said), end)

    def test_a_late_restart_leaves_a_new_start_alone(self):
        # a restart that passed its check, then waited for start_lock while a /start on the port took it first: it
        # neither stops the new worker nor starts the old request
        os.environ["FAKE_WORKER"] = "sleep"
        old = self.w.gens.get(self.PORT, 0) + 1
        self.assertTrue(self.w.start({"begin": 40, "port": self.PORT})["ok"])
        self.assertTrue(self.w.start({"begin": 24, "port": self.PORT})["ok"])
        proc = self.w.procs[self.PORT]
        r = self.w._start({"begin": 40, "port": self.PORT}, old)
        self.assertEqual(r["error"], "stopped meanwhile")
        self.assertIs(self.w.procs.get(self.PORT), proc)
        self.assertIsNone(proc.poll())
        self.assertEqual(self.w.reqs[self.PORT]["begin"], 24)

    def test_a_refused_start_leaves_the_port_alone(self):
        # a /start refused for its flags, a relay without both ends or its model: the restart pending, the port's
        # generation and what a restart runs stay; so does a running worker
        with mock.patch.object(sn, "RESTART_FIRST_S", 2.0):
            self.assertTrue(self.w.start({"begin": 40, "port": self.PORT})["ok"])
            self.until(lambda: self.port().get("next_restart_at") is not None)
            os.environ["FAKE_WORKER"] = "sleep"
            gen = self.w.gens[self.PORT]
            refused = ({"extra": ["--not-allowed-here"]}, {"end": 44}, {"begin": "x"}, {"prefill": None},
                       {"end": "44", "next": "192.0.2.2:7841", "port": "p"},
                       {"model": {"dir": "d", "native": "n", "pack": "p"}})   # (this node has no data_dir)
            for bad in refused:
                r = self.w.start({"begin": 24, "port": self.PORT, **bad})
                self.assertFalse(r["ok"], bad)
            self.assertEqual((self.w.gens[self.PORT], self.w.reqs[self.PORT]["begin"]), (gen, 40))
            self.assertIn(self.PORT, self.w.timers)
            self.assertTrue(self.port()["supervised"])
            self.assertIsNotNone(self.port()["next_restart_at"])
            self.until(lambda: self.port().get("restarts") == 1 and self.port().get("running"))
        proc = self.w.procs[self.PORT]
        for bad in refused:
            self.assertFalse(self.w.start({"begin": 24, "port": self.PORT, **bad})["ok"], bad)
        self.assertIs(self.w.procs.get(self.PORT), proc)
        self.assertIsNone(proc.poll())
        self.assertEqual((self.w.gens[self.PORT], self.w.reqs[self.PORT]["begin"]), (gen, 40))

    def test_an_exception_in_a_restart_is_a_failed_restart(self):
        # an exception on the timer's thread (a stop of the old worker that timed out, say) does not end supervision
        real, calls = self.w._start, []

        def start(req, gen):
            calls.append(gen)
            if len(calls) == 2:   # the first restart
                raise subprocess.TimeoutExpired("strata", 30)
            return real(req, gen)

        self.w._start = start
        self.assertTrue(self.w.start({"begin": 40, "port": self.PORT})["ok"])
        os.environ["FAKE_WORKER"] = "sleep"
        self.until(lambda: self.port().get("restarts") == 2 and self.port().get("running"))
        self.assertEqual(self.delays(), [0.2, 0.4])
        self.assertTrue(any("the restart failed: TimeoutExpired" in m for m in self.said), self.said)
        self.assertEqual(self.port()["last_exit"], None)   # (the failed restart's: no process ended)

    def test_a_restart_that_fails_after_its_worker_started_stops_it(self):
        # an exception once the restart's worker runs (its clocks, its log) leaves no worker that no thread waits on
        real, started = self.w.lock_clocks, []

        def lock(cards):
            started.append(self.w.procs.get(self.PORT))
            if len(started) == 2:   # the first restart
                raise OSError("no log")
            return real()

        self.w.lock_clocks = lock
        self.assertTrue(self.w.start({"begin": 40, "port": self.PORT})["ok"])
        os.environ["FAKE_WORKER"] = "sleep"
        self.until(lambda: any("the restart failed: OSError" in m for m in self.said))
        self.assertIsNotNone(started[1].poll(), "the failed restart's worker was stopped at once")
        self.until(lambda: self.port().get("restarts") == 2 and self.port().get("running"))

    def test_prev_log_is_the_last_run_that_listened(self):
        log, prev = self.d / f"stage-worker-{self.PORT}.log", self.d / f"stage-worker-{self.PORT}.prev.log"
        self.assertTrue(self.w.start({"begin": 40, "port": self.PORT})["ok"])
        first = log.read_text()   # a run that listened, then ended by itself
        os.environ["FAKE_WORKER"] = "fail"   # its restarts end before they listen
        self.until(lambda: len(self.delays()) >= 3)   # its end and two failed restarts
        self.w.stop(self.PORT)
        self.assertEqual(prev.read_text(), first)
        self.assertIn("listening on", first)
        self.assertNotIn("listening on", log.read_text())   # the last failed restart's

    def test_restart_off(self):
        self.w = self.workers(restart=False)
        self.assertTrue(self.w.start({"begin": 40, "port": self.PORT})["ok"])
        self.until(lambda: self.port().get("last_exit") == 3)
        time.sleep(0.5)
        st = self.port()
        self.assertEqual((st["running"], st["restarts"], st["next_restart_at"], st["supervised"]), (False, 0, None, False))
        self.assertTrue(any('not started again (node.json "restart": false)' in m for m in self.said), self.said)

    def test_clocks_across_a_restart(self):
        calls = []
        run = lambda args, **kw: (calls.append(args[1]), subprocess.CompletedProcess(args, 0, "", ""))[1]  # noqa: E731
        self.w = self.workers(gpu_clocks={"graphics": [1500, 1905]})
        with mock.patch.object(sn.shutil, "which", return_value="nvidia-smi"), \
                mock.patch.object(sn.subprocess, "run", side_effect=run):
            self.assertTrue(self.w.start({"begin": 40, "port": self.PORT})["ok"])
            os.environ["FAKE_WORKER"] = "sleep"
            self.until(lambda: self.port().get("restarts") == 1 and self.port().get("running"))
            self.until(lambda: len(calls) >= 4)     # (the restart's lock follows its process start)
            self.assertEqual(calls, ["-lgc", "-rgc", "-rmc", "-lgc"])   # locked, reset while none ran, locked again
            self.w.stop(self.PORT)
            self.assertEqual(calls[4:], ["-rgc", "-rmc"])


class TunerPiecesTest(unittest.TestCase):
    """stage_tune's /start body and its notes, on a Tuner built without a cluster."""

    def tuner(self, nodes):
        t = st.Tuner.__new__(st.Tuner)
        t.nodes = [st.Node(n, None) for n in nodes]
        t.max_context = 131072
        t.ship_cfg = {"model_dir": "/data/models/q4", "pack_dir": "/data/packs/pk", "profile": "/opt/prof.bin"}
        t.main = mock.Mock(base={"args": ["--native", "/data/models/q4/M-00001-of-00003.gguf"]})
        t.clock_notes = {}
        return t

    def test_start_req(self):
        t = self.tuner([{"name": "b", "agent": "http://192.0.2.11:7840", "host": "198.51.100.11", "port": 7841,
                         "ship": True, "extra": ["--stage-bind", "198.51.100.11"]},
                        {"name": "c", "agent": "http://192.0.2.12:7840", "host": "192.0.2.12", "cache": 1000}])
        r = t.start_req(0, 24, 40, 5888)
        self.assertEqual(r["model"], {"dir": "q4", "pack": "pk", "native": "M-00001-of-00003.gguf",
                                      "profile": "prof.bin"})
        self.assertEqual((r["end"], r["next"]), (40, "192.0.2.12:7841"))
        self.assertEqual(r["extra"], ["--stage-bind", "198.51.100.11", "--max-context", "131072"])
        r = t.start_req(1, 40, 48, 5888)
        self.assertNotIn("model", r)       # not shipped: the node's node.json names the model
        self.assertNotIn("next", r)
        self.assertEqual(r["cache"], 1000)
        self.assertEqual(t.nodes[0].stage_agent, "https://198.51.100.11:7840")   # (an http:// agent: https://)

    def test_the_window_is_stated_where_the_agent_allows_it(self):
        """A worker gets the main's --lookup-max-t, or the widest window when the main sets none, so builds with other
        defaults agree; an agent that does not allow the flag gets none."""
        allowed = sn.allowed_flags({})
        self.assertEqual(st.agreed_flags(["--kv", "int8", "--lookup-max-t", "12"], allowed),
                         ["--kv", "int8", "--lookup-max-t", "12"])
        self.assertEqual(st.agreed_flags(["--vision"], allowed), ["--vision", "--lookup-max-t", "16"])
        self.assertEqual(st.agreed_flags(["--lookup-max-t", "12"], ["--kv"]), [])

    def test_notes(self):
        t = self.tuner([{"name": "w", "agent": "http://192.0.2.12:7840", "host": "192.0.2.12"},
                        {"name": "l", "agent": "http://192.0.2.11:7840", "host": "192.0.2.11"}])
        t.nodes[0].info = {"system": "Windows-11"}
        t.nodes[1].info = {"system": "Linux-6.14"}
        self.assertEqual(len(t.node_notes()), 1)
        t.nodes[0].info["gpu_clocks"] = {"graphics": [1500, 1905]}
        self.assertEqual(t.node_notes(), [])
        t.clock_notes["w"] = "graphics 1500-1905 MHz: NOT locked (...)"
        self.assertIn("not applied", t.node_notes()[0])


@unittest.skipIf(OPENSSL is None, "no openssl command to make the keys")
class ShipTest(unittest.TestCase):
    """stage_ship's pipeline against an agent in this process on 127.0.0.1 (small pieces, so many are in flight),
    over HTTPS with one key at both ends (a PC's own certificate is accepted)."""

    @classmethod
    def setUpClass(cls):
        cls.keydir = tempfile.TemporaryDirectory()
        cls.keys = make_keys(Path(cls.keydir.name, "pc"), "pc")

    @classmethod
    def tearDownClass(cls):
        cls.keydir.cleanup()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.src = Path(self.tmp.name, "src")
        self.dst = Path(self.tmp.name, "dst")
        self.src.mkdir()
        self.piece = mock.patch.object(ss, "PIECE", 64 << 10)
        self.piece.start()
        self.servers = []

    def tearDown(self):
        for srv in self.servers:
            srv.shutdown()
            srv.server_close()
        self.piece.stop()
        self.tmp.cleanup()

    def agent(self, http10=False, idle=600) -> tuple[ss.Agent, set]:
        cfg = {"_tls": self.keys, "bind": "127.0.0.1", "data_dir": str(self.dst), "drop_cache": False}
        base = sn.make_handler(cfg, sn.Workers(cfg), sn.Store(cfg))
        conns = set()   # the client ends the /puts came from

        class H(base):
            protocol_version = "HTTP/1.0" if http10 else base.protocol_version   # an agent from before keep-alive
            timeout = idle

            def log_message(self, fmt, *args):
                pass

            def do_POST(self):
                conns.add(self.client_address)
                super().do_POST()

        srv = sn.TlsServer(("127.0.0.1", 0), H, sn.tls_context(self.keys, True))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.servers.append(srv)
        return ss.Agent(f"https://127.0.0.1:{srv.server_address[1]}", sn.tls_context(self.keys, False)), conns

    def items(self) -> list[ss.Item]:
        a = self.src / "a.gguf"
        a.write_bytes(os.urandom((64 << 10) * 20 + 777))
        b = self.src / "b.bin"
        b.write_bytes(os.urandom(300_000))
        sparse = ss.Item(a, "models/m/a.gguf", [[0, 1000], [200_000, 500_000], [(64 << 10) * 20, 777]])
        sparse.fp = "fpa"
        return [sparse, ss.Item(b, "packs/p/b.bin")]

    def check(self, items):
        for it in items:
            got = (self.dst / it.rel).read_bytes()
            want = it.local.read_bytes()
            self.assertEqual(len(got), len(want))
            for off, n in it.ranges:
                self.assertEqual(got[off:off + n], want[off:off + n], it.rel)
            self.assertEqual(sn.Store({"data_dir": str(self.dst)}).ranges(it.rel)["ranges"], it.ranges)

    def test_pipeline_and_resume(self):
        agent, conns = self.agent()
        items = self.items()
        lines = []
        sent = ss.ship(agent, items, say=lines.append, parallel=3)
        self.assertEqual(sent, sum(it.nbytes for it in items))
        self.check(items)
        self.assertLessEqual(len(conns), 3, "the /puts did not keep their connections")
        self.assertEqual(len([s for s in lines if s.startswith("  ")]), 4)   # one line a range, as before
        self.assertEqual(ss.ship(agent, items, say=lines.append), 0)        # all there: nothing again

    def test_bytes_this_pc_lacks_are_not_sent(self):
        """The sending PC was a member: its own record says it holds a part of a.gguf.  Nothing is written for a range
        outside it; a range inside it, or a file recorded whole, is sent."""
        agent, _ = self.agent()
        sparse, whole = self.items()
        side = Path(str(sparse.local) + ".ranges.json")
        side.write_text(json.dumps({"fp": "fpa", "ranges": [[0, 200_000]]}))
        with self.assertRaisesRegex(ss.NotHeld, "The main PC holds only a part of a.gguf: 1 MiB "):
            ss.ship(agent, [whole, sparse], say=lambda m: None)
        self.assertFalse(self.dst.exists())
        sparse.ranges = [[0, 1000]]
        self.assertEqual(ss.ship(agent, [sparse], say=lambda m: None), 1000)
        side.write_text(json.dumps({"fp": "fpa", "ranges": [[0, sparse.total]]}))
        sparse.ranges = [[0, 300_000]]
        self.assertEqual(ss.ship(agent, [sparse, whole], say=lambda m: None), 599_000)

    def test_empty_file(self):
        agent, _ = self.agent()
        e = self.src / "empty.txt"
        e.write_bytes(b"")
        it = ss.Item(e, "packs/p/empty.txt")
        self.assertEqual(ss.ship(agent, [it], say=lambda m: None), 0)
        self.assertEqual((self.dst / "packs/p/empty.txt").stat().st_size, 0)   # created (it never was before)
        puts = []
        put = ss.Agent.put
        with mock.patch.object(ss.Agent, "put", lambda s, *a: (puts.append(1), put(s, *a))[1]):
            ss.ship(agent, [it], say=lambda m: None)
        self.assertEqual(puts, [])   # there now: not sent again

    def test_a_stopped_ship_goes_on_where_it_stopped(self):
        agent, _ = self.agent()
        items, seen = self.items(), []
        with self.assertRaises(SystemExit) as stopped:
            ss.ship(agent, items, say=lambda m: None, parallel=1, stop_when=lambda sent: seen.append(sent) or sent > 0)
        self.assertEqual(str(stopped.exception), ss.STOPPED)
        store = sn.Store({"data_dir": str(self.dst)})
        held = sum(n for it in items for _, n in store.ranges(it.rel)["ranges"])
        self.assertTrue(0 < held < sum(it.nbytes for it in items))
        self.assertEqual(ss.ship(agent, items, say=lambda m: None), sum(it.nbytes for it in items) - held)
        self.check(items)

    def test_no_proxy(self):
        # an HTTP proxy in the environment (unreachable here) is not used for the agent: urllib takes the proxies
        # when an opener is built, so a default opener built now would use it - the agent's opener has none
        agent, _ = self.agent()
        items = self.items()
        def proxies(op):
            return [h.proxies for h in op.handlers if isinstance(h, urllib.request.ProxyHandler)]
        with mock.patch.dict(os.environ, {"https_proxy": "http://127.0.0.1:9", "HTTPS_PROXY": "http://127.0.0.1:9",
                                          "no_proxy": "", "NO_PROXY": ""}):
            self.assertIn("https", proxies(urllib.request.build_opener())[0])
            self.assertFalse(any(proxies(agent.direct)))   # (an empty ProxyHandler is not even installed)
            self.assertEqual(ss.ship(agent, items, say=lambda m: None), sum(it.nbytes for it in items))
        self.check(items)

    def test_old_agent(self):
        agent, conns = self.agent(http10=True)
        items = self.items()
        self.assertEqual(ss.ship(agent, items, say=lambda m: None, parallel=4), sum(it.nbytes for it in items))
        self.check(items)
        self.assertGreater(len(conns), 4)   # a connection a request

    def test_old_shipper(self):
        # urllib, one request a connection, as the shipper before keep-alive put
        agent, _ = self.agent()
        req = urllib.request.Request(agent.url + "/put?path=data/x.bin&offset=2&total=6", data=b"abcd", method="POST")
        with urllib.request.urlopen(req, timeout=30, context=agent.ctx) as r:
            self.assertEqual(json.load(r)["sha256"], hashlib.sha256(b"abcd").hexdigest())
        self.assertEqual((self.dst / "data/x.bin").read_bytes(), b"\0\0abcd")

    def test_kept_connection_closed_meanwhile(self):
        # the agent closed an idle kept-alive connection: the next piece goes once more on a new one
        agent, conns = self.agent(idle=0.3)
        it = self.items()[1]
        conn = agent.connect()
        data = it.local.read_bytes()
        self.assertTrue(agent.put(conn, it, 0, data[:1000])["ok"])
        time.sleep(1)
        r = agent.put(conn, it, 1000, data[1000:2000])
        conn.close()
        self.assertEqual(r.get("sha256"), hashlib.sha256(data[1000:2000]).hexdigest())
        self.assertEqual(len(conns), 2)

    def test_failing_piece_stops_the_run(self):
        agent, _ = self.agent()
        items = self.items()
        before = threading.active_count()
        real = sn.Store.put
        bad = 200_000 + 3 * (64 << 10)

        def put(store, rel, offset, *a):
            r = real(store, rel, offset, *a)
            return dict(r, sha256="0" * 64) if offset == bad else r

        with mock.patch.object(sn.Store, "put", put):
            with self.assertRaisesRegex(SystemExit, f"models/m/a.gguf at {bad}: sha256 differs"):
                ss.ship(agent, items, say=lambda m: None, parallel=3)
        time.sleep(0.2)   # (the agent's handler threads see their connections closed)
        self.assertLessEqual(threading.active_count(), before, "the shipper's threads did not end")
        with mock.patch.object(sn.Store, "put", lambda *a: {"ok": False, "error": "disk full"}):
            with self.assertRaisesRegex(SystemExit, "HTTP 400: .*disk full"):
                ss.ship(agent, items, say=lambda m: None, parallel=2)
        sent = ss.ship(agent, items, say=lambda m: None)   # resumed: the rest only
        self.assertLess(sent, sum(it.nbytes for it in items))
        self.check(items)

    def test_damaged_piece_is_not_recorded(self):
        # a piece whose bytes change on the way: the agent (given its sha256) writes but does not record it, the run
        # stops, and the next ship sends that piece again - a damaged piece is never taken for one that arrived
        agent, _ = self.agent()
        items = self.items()
        real = sn.Store.put
        bad = 200_000 + 3 * (64 << 10)

        class Flip:
            def __init__(self, body):
                self.body, self.done = body, False

            def read(self, n):
                b = self.body.read(n)
                if b and not self.done:
                    self.done = True
                    return bytes([b[0] ^ 1]) + b[1:]
                return b

        def put(store, rel, offset, total, body, *a):
            return real(store, rel, offset, total, Flip(body) if offset == bad else body, *a)

        with mock.patch.object(sn.Store, "put", put):
            with self.assertRaisesRegex(SystemExit, f"models/m/a.gguf at {bad}: .*damaged"):
                ss.ship(agent, items, say=lambda m: None, parallel=3)
        recorded = sn.Store({"data_dir": str(self.dst)}).ranges("models/m/a.gguf")["ranges"]
        self.assertFalse(any(o <= bad < o + n for o, n in recorded), "the damaged piece was recorded")
        ss.ship(agent, items, say=lambda m: None)   # resumed: the damaged piece again
        self.check(items)

    def test_pieces_in_flight_at_once(self):
        agent, _ = self.agent()
        items = self.items()
        real = sn.Store.put
        lock = threading.Lock()
        live = [0, 0]   # in flight now, most at once

        def put(*a):
            with lock:
                live[0] += 1
                live[1] = max(live[1], live[0])
            time.sleep(0.05)
            try:
                return real(*a)
            finally:
                with lock:
                    live[0] -= 1

        with mock.patch.object(sn.Store, "put", put):
            ss.ship(agent, items, say=lambda m: None, parallel=4)
        self.check(items)
        self.assertGreaterEqual(live[1], 3, "the pieces did not overlap")


class ServicesTest(unittest.TestCase):
    """node.json's "services" (opt-in): only the configured argument lists run, by name and action, one at a time,
    bounded; a command that leaves a daemon holding its output still answers."""

    PY = sys.executable

    def setUp(self):
        self.err = io.StringIO()
        self.quiet = mock.patch.object(sys, "stderr", self.err)
        self.quiet.start()
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.quiet.stop()
        self.tmp.cleanup()

    def services(self, value) -> sn.Services:
        return sn.Services({"_services": sn.check_services(value)})

    def test_check(self):
        self.assertEqual(sn.check_services(None), {})
        ok = sn.check_services({"rx": {"start": ["a", "b"], "stop": ["c"], "timeout_s": 60}})
        self.assertEqual(ok, {"rx": {"start": ["a", "b"], "stop": ["c"], "timeout_s": 60.0}})
        self.assertEqual(sn.check_services({"rx": {"status": ["s"]}})["rx"]["timeout_s"], sn.SERVICE_TIMEOUT_S)
        for bad in ([], {"r x": {"start": ["a"]}}, {"rx": ["a"]}, {"rx": {}}, {"rx": {"start": "a"}},
                    {"rx": {"start": []}}, {"rx": {"start": ["a", 1]}}, {"rx": {"start": ["a"], "timeout_s": 0}}, {"rx": {"start": ["a"], "timeout_s": 0.5}},
                    {"rx": {"start": ["a"], "timeout_s": 99999}}, {"rx": {"start": ["a"], "timeout_s": True}},
                    {"../x": {"start": ["a"]}}):
            with self.assertRaises(ValueError, msg=repr(bad)):
                sn.check_services(bad)

    def test_run_and_refusals(self):
        s = self.services({"rx": {"start": [self.PY, "-c", "print('up'); print('second line')"],
                                  "stop": [self.PY, "-c", "import sys; print('no'); sys.exit(4)"]}})
        code, body = s.run("rx", "start")
        self.assertEqual((code, body["ok"], body["rc"], body["output"]), (200, True, 0, ["up", "second line"]))
        code, body = s.run("rx", "stop")
        self.assertEqual((code, body["ok"], body["rc"], body["output"]), (200, False, 4, ["no"]))
        self.assertEqual(s.run("rx", "status")[0], 400)          # not configured
        self.assertEqual(s.run("rx", "kill")[0], 400)
        self.assertEqual(s.run("other", "start")[0], 404)
        self.assertEqual(s.run(None, "start")[0], 404)
        self.assertEqual(self.services(None).run("rx", "start")[0], 404)

    def test_timeout_and_a_missing_program(self):
        s = self.services({"slow": {"start": [self.PY, "-c", "import time; time.sleep(30)"], "timeout_s": 1},
                           "gone": {"start": [str(Path(self.tmp.name) / "missing")]}})
        t0 = time.time()
        code, body = s.run("slow", "start")
        self.assertLess(time.time() - t0, 20)
        self.assertEqual((code, body["ok"], body["rc"]), (200, False, None))
        self.assertIn("did not finish", body["error"])
        code, body = s.run("gone", "start")
        self.assertEqual((body["ok"], body["rc"]), (False, None))
        self.assertIn("could not run", body["error"])

    def test_one_at_a_time_and_a_second_is_refused_at_once(self):
        s = self.services({"slow": {"start": [self.PY, "-c", "import time; time.sleep(3)"], "timeout_s": 30}})
        t = threading.Thread(target=s.run, args=("slow", "start"))
        t.start()
        try:
            deadline = time.time() + 10
            while not s.lock.locked() and time.time() < deadline:
                time.sleep(0.02)
            self.assertTrue(s.lock.locked())
            t0 = time.time()
            code, body = s.run("slow", "start")
            self.assertLess(time.time() - t0, 1, "a second /service waited instead of being refused")
            self.assertEqual((code, body["ok"]), (409, False))
        finally:
            t.join()

    def test_a_timeout_ends_what_the_command_waits_for_too(self):
        mark = Path(self.tmp.name) / "late"
        child = f"import time; time.sleep(3); open({str(mark)!r}, 'w').close()"
        code = f"import subprocess, sys; subprocess.run([sys.executable, '-c', {child!r}])"
        s = self.services({"w": {"start": [self.PY, "-c", code], "timeout_s": 1}})
        self.assertIn("did not finish", s.run("w", "start")[1]["error"])
        time.sleep(5)
        self.assertFalse(mark.exists(), "the command's child outlived its timeout")

    def test_the_output_is_its_tail(self):
        # more than the 4 MiB read back: the last lines are what is shown
        code = "import sys; sys.stdout.write(''.join('%015d\\n' % i for i in range(400000)))"
        s = self.services({"loud": {"start": [self.PY, "-c", code]}})
        self.assertEqual(s.run("loud", "start")[1]["output"][-1], "%015d" % 399999)

    def test_a_daemon_left_behind_does_not_hold_the_answer(self):
        # the command starts a child that inherits its output and lives on (as `setsid nohup ... &` does), then ends
        child = "import time; time.sleep(20)"
        code = (f"import subprocess, sys; subprocess.Popen([sys.executable, '-c', {child!r}]); print('started')")
        s = self.services({"d": {"start": [self.PY, "-c", code], "timeout_s": 15}})
        t0 = time.time()
        status, body = s.run("d", "start")
        self.assertLess(time.time() - t0, 10)
        self.assertEqual((status, body["ok"], body["output"]), (200, True, ["started"]))


@unittest.skipIf(OPENSSL is None, "no openssl command to make the keys")
class AgentTlsTest(unittest.TestCase):
    """Who the agent takes: a PC whose certificate is its own or in its peers/, over TLS 1.3 - and who a client
    takes: an agent whose certificate it holds.  Everything else is refused before a request is read, and the agent
    serves on."""

    @classmethod
    def setUpClass(cls):
        cls.keydir = tempfile.TemporaryDirectory()
        k = Path(cls.keydir.name)
        cls.node, cls.main, cls.stranger = make_keys(k / "node", "node"), make_keys(k / "main", "main"), \
            make_keys(k / "stranger", "stranger")
        trust(cls.node, cls.main)
        trust(cls.main, cls.node)
        trust(cls.stranger, cls.node)   # it accepts the node; the node does not accept it

    @classmethod
    def tearDownClass(cls):
        cls.keydir.cleanup()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        cfg = {"_tls": self.node, "bind": "127.0.0.1", "data_dir": self.tmp.name, "drop_cache": False}
        self.handler = sn.make_handler(cfg, sn.Workers(cfg), sn.Store(cfg))
        self.err = io.StringIO()
        self.quiet = mock.patch.object(sys, "stderr", self.err)
        self.quiet.start()
        self.srv = sn.TlsServer(("127.0.0.1", 0), self.handler, sn.tls_context(self.node, True))
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"https://127.0.0.1:{self.srv.server_address[1]}"

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()
        self.quiet.stop()
        self.tmp.cleanup()

    def ping(self, ctx: ssl.SSLContext) -> dict:
        with sn.https_opener(ctx).open(self.url + "/ping", timeout=10) as r:
            return json.load(r)

    def test_a_host_policy_does_not_reach_it(self):
        # a PC whose openssl.cnf asks for security level 4 (Ed25519's 128 bits too few): the agent sets the engine's
        # level itself and still loads its key (Python reads the file as it starts: a process of its own)
        cnf = Path(self.tmp.name) / "policy.cnf"
        cnf.write_text("openssl_conf = openssl_init\n[openssl_init]\nssl_conf = ssl_sect\n[ssl_sect]\n"
                       "system_default = system_default_sect\n[system_default_sect]\nCipherString = DEFAULT@SECLEVEL=4\n")
        # (first a plain context under the same policy: it must refuse the key, or this Python's new contexts set
        # their own level - python.org's builds do since 3.10 - and the test would pass without the agent's line)
        code = "\n".join([
            "import ssl, sys",
            "from pathlib import Path",
            "sys.path.insert(0, sys.argv[1])",
            "import stage_node as sn",
            "d = Path(sys.argv[2])",
            "try:",
            "    ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER).load_cert_chain(d / 'cert.pem', d / 'key.pem')",
            "    print('control: loaded')",
            "except ssl.SSLError:",
            "    print('control: refused')",
            "sn.tls_context(d, True)",
            "sn.tls_context(d, False)",
            "print('loaded')"])
        r = subprocess.run([sys.executable, "-c", code, str(ROOT / "tools"), str(self.node)], capture_output=True,
                           text=True, timeout=60, env={**os.environ, "OPENSSL_CONF": str(cnf)})
        if "control: loaded" in r.stdout:
            self.skipTest("this Python's new contexts set their own security level: the host policy reaches none")
        self.assertEqual((r.returncode, r.stdout.split()), (0, ["control:", "refused", "loaded"]), r.stderr[-400:])

    def test_service_over_https(self):
        # /service through the agent's own handler: a peer runs a configured command; without services, 404
        cfg = {"_tls": self.node, "bind": "127.0.0.1", "data_dir": self.tmp.name, "drop_cache": False,
               "_services": sn.check_services({"rx": {"status": [sys.executable, "-c", "print('rx: not running')"]}})}
        srv = sn.TlsServer(("127.0.0.1", 0), sn.make_handler(cfg, sn.Workers(cfg), sn.Store(cfg)),
                           sn.tls_context(self.node, True))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            def post(url, body):
                r = urllib.request.Request(url + "/service", data=json.dumps(body).encode(), method="POST",
                                           headers={"Content-Type": "application/json"})
                try:
                    with sn.https_opener(sn.tls_context(self.main, False)).open(r, timeout=30) as resp:
                        return resp.status, json.load(resp)
                except urllib.error.HTTPError as e:
                    with e:
                        return e.code, json.load(e)
            url = f"https://127.0.0.1:{srv.server_address[1]}"
            code, body = post(url, {"name": "rx", "action": "status"})
            self.assertEqual((code, body["ok"], body["output"]), (200, True, ["rx: not running"]))
            self.assertEqual(post(url, {"name": "rx", "action": "start"})[0], 400)
            self.assertEqual(post(self.url, {"name": "rx", "action": "status"})[0], 404)   # this agent has none
        finally:
            srv.shutdown()
            srv.server_close()

    def test_a_peer_is_served_and_named(self):
        self.assertEqual(self.ping(sn.tls_context(self.main, False)), {"ok": True})
        self.assertRegex(self.err.getvalue(), r"127\.0\.0\.1 main \(SHA256:[0-9a-f]{16}\) \"GET /ping")

    def test_an_unknown_main_is_refused(self):
        with self.assertRaises((ssl.SSLError, urllib.error.URLError, ConnectionError)):
            self.ping(sn.tls_context(self.stranger, False))
        self.assertIn("refused: TLS", self.err.getvalue())
        self.assertEqual(self.ping(sn.tls_context(self.main, False)), {"ok": True})   # and it serves on

    def test_no_certificate_is_refused(self):
        bare = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        bare.check_hostname = False
        bare.verify_mode = ssl.CERT_NONE
        with self.assertRaises((ssl.SSLError, urllib.error.URLError, ConnectionError)):
            self.ping(bare)
        self.assertEqual(self.ping(sn.tls_context(self.main, False)), {"ok": True})

    def test_plain_http_gets_nothing(self):
        with self.assertRaises((urllib.error.URLError, ConnectionError, OSError)):
            urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
                "http://" + self.url[len("https://"):] + "/ping", timeout=10)
        self.assertEqual(self.ping(sn.tls_context(self.main, False)), {"ok": True})

    def test_a_client_sends_nothing_in_the_clear(self):
        # an http:// address in any case is the agent's https:// one, and the opener has no handler for http at all
        url = "HTTP://" + self.url[len("https://"):]
        self.assertEqual(sn.agent_url(url), self.url)
        with self.assertRaisesRegex(urllib.error.URLError, "unknown url type: http"):
            sn.https_opener(sn.tls_context(self.main, False)).open(url + "/ping", timeout=10)

    def test_a_context_without_pins_takes_no_agent(self):
        ctx = sn.tls_context(self.main, False)
        del ctx.pinned   # a PinnedContext not made by tls_context: no peer, rather than any its anchors pass
        with self.assertRaisesRegex((ssl.SSLError, urllib.error.URLError), "no pinned certificates"):
            self.ping(ctx)

    def test_a_client_refuses_an_unknown_agent(self):
        # a PC whose folder does not hold the node's certificate refuses the node (the handshake ends there)
        lone = make_keys(Path(self.tmp.name, "lone"), "lone")
        with self.assertRaises((ssl.SSLCertVerificationError, urllib.error.URLError)) as e:
            self.ping(sn.tls_context(lone, False))
        self.assertIn("certificate verify failed", str(e.exception))

    def test_pinned_not_what_an_accepted_certificate_signed(self):
        # a CA's certificate in peers/ accepts that PC, not a certificate it signed: on the agent's side, and on a
        # client's
        t = Path(self.tmp.name)
        ca = make_keys(t / "ca", "ca", ca=True)
        leaf = make_signed(t / "leaf", "signed-by-ca", ca)
        node2, main2 = t / "node2", t / "main2"
        shutil.copytree(self.node, node2)
        shutil.copytree(self.main, main2)
        trust(node2, ca)    # the agent holds the CA's certificate
        trust(main2, ca)    # so does a client
        for d in (ca, leaf):
            trust(d, self.node)
        trust(leaf, self.main)

        def serve(folder: Path):
            cfg = {"_tls": folder, "bind": "127.0.0.1"}
            srv = sn.TlsServer(("127.0.0.1", 0), sn.make_handler(cfg, sn.Workers(cfg), sn.Store(cfg)),
                               sn.tls_context(folder, True))
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            return srv, f"https://127.0.0.1:{srv.server_address[1]}/ping"

        srv, url = serve(node2)
        try:
            with sn.https_opener(sn.tls_context(ca, False)).open(url, timeout=10) as r:
                self.assertEqual(json.load(r), {"ok": True})   # the CA's own certificate: in peers/
            with self.assertRaises((ssl.SSLError, urllib.error.URLError, ConnectionError)):
                sn.https_opener(sn.tls_context(leaf, False)).open(url, timeout=10).read()
            self.assertRegex(self.err.getvalue(), r"refused: TLS: signed-by-ca \(SHA256:[0-9a-f]{16}\) is not this PC's")
        finally:
            srv.shutdown()
            srv.server_close()
        srv, url = serve(leaf)   # an agent whose certificate the CA signed, a client that holds the CA's
        try:
            with self.assertRaises((ssl.SSLError, urllib.error.URLError)) as e:
                sn.https_opener(sn.tls_context(main2, False)).open(url, timeout=10)
            self.assertIn("not one of them", str(e.exception))
        finally:
            srv.shutdown()
            srv.server_close()

    def test_peer_names_make_no_log_lines(self):
        class Fake:
            def __init__(self, cn):
                self.cn = cn

            def getpeercert(self, binary_form=False):
                if binary_form:
                    return b"der"
                return {"subject": ((("commonName", self.cn),),) if self.cn is not None else ()}

        self.assertEqual(sn.peer_name(Fake("pc-a")), f"pc-a (SHA256:{hashlib.sha256(b'der').hexdigest()[:16]})")
        self.assertTrue(sn.peer_name(Fake("x\nstrata stage worker: listening on 1.2.3.4:1\r")).startswith(
            "x?strata stage worker: listening on 1.2.3.4:1? (SHA256:"))
        self.assertEqual(len(sn.peer_name(Fake("y" * 300)).split(" ")[0]), 64)
        self.assertTrue(sn.peer_name(Fake("pc-é")).startswith("pc-?? (SHA256:"))   # (per UTF-8 byte, as the engine)
        self.assertTrue(sn.peer_name(Fake(None)).startswith("(no name) (SHA256:"))   # (no name: the engine's words)

        class NoCert:
            def getpeercert(self, binary_form=False):
                return None if binary_form else {}

        self.assertEqual(sn.peer_name(NoCert()), "")   # (authorized() then answers 403)
        self.assertTrue(sn.tls_context(self.main, False).verify_flags & sn.NO_CHECK_TIME)

    def test_a_silent_peer_does_not_hold_the_agent(self):
        with mock.patch.object(sn, "HANDSHAKE_TIMEOUT_S", 0.5):
            s = socket.create_connection(self.srv.server_address, timeout=5)
            try:
                t0 = time.time()
                self.assertEqual(self.ping(sn.tls_context(self.main, False)), {"ok": True})   # served meanwhile
                self.assertEqual(s.recv(1), b"")   # closed at its handshake's time
                self.assertLess(time.time() - t0, 4)
            finally:
                s.close()

    def test_a_request_line_is_logged_without_control_characters(self):
        raw = socket.create_connection(self.srv.server_address, timeout=5)
        with sn.tls_context(self.main, False).wrap_socket(raw) as s:
            s.sendall(b"GET /x\x1b[2J\rfake HTTP/1.1\r\nConnection: close\r\n\r\n")
            while s.recv(4096):
                pass
        self.assertIn("/x\\x1b[2J\\rfake", self.err.getvalue())
        self.assertNotIn("\x1b", self.err.getvalue())

    def test_one_address_holds_at_most_agent_per_address(self):
        """A handshake sent a byte at a time ends at HANDSHAKE_TIMEOUT_S, and a connection over AGENT_PER_ADDRESS
        from one address is closed as it comes, long before that."""
        with mock.patch.object(sn, "HANDSHAKE_TIMEOUT_S", 1), mock.patch.object(sn, "AGENT_PER_ADDRESS", 2):
            slow = socket.create_connection(self.srv.server_address, timeout=0.3)
            self.addCleanup(slow.close)
            idle = socket.create_connection(self.srv.server_address, timeout=5)
            self.addCleanup(idle.close)
            t0 = time.monotonic()
            with socket.create_connection(self.srv.server_address, timeout=5) as third:
                with contextlib.suppress(ConnectionResetError):
                    self.assertEqual(third.recv(1), b"")
            self.assertLess(time.monotonic() - t0, 0.5)
            slow.sendall(b"\x16\x03\x01\x40\x00")
            closed = False
            while not closed and time.monotonic() - t0 < 6:
                try:
                    slow.sendall(b"\0")
                    closed = slow.recv(1) == b""
                except TimeoutError:
                    pass
                except OSError:
                    closed = True
            self.assertTrue(closed)
            self.assertLess(time.monotonic() - t0, 4)

    def test_key_folder(self):
        with mock.patch.dict(os.environ, {"STRATA_STAGE_TLS": ""}):
            with self.assertRaisesRegex(SystemExit, "stage-keygen"):
                sn.tls_dir(None, "t")
            self.assertEqual(sn.tls_dir(str(self.node), "t"), self.node.resolve())
        with mock.patch.dict(os.environ, {"STRATA_STAGE_TLS": str(self.main)}):
            self.assertEqual(sn.tls_dir(str(self.node), "t"), self.main.resolve())   # the environment wins
        notes = self.node / "peers" / "README.txt"
        notes.write_text("not a certificate")
        try:
            self.assertEqual(sn.accepted_certs(self.node).count("BEGIN CERTIFICATE"), 2)   # own + main; not read
        finally:
            notes.unlink()
        self.assertEqual(sn.agent_url("http://192.0.2.1:7840/"), "https://192.0.2.1:7840")
        self.assertEqual(sn.agent_url("https://192.0.2.1:7840"), "https://192.0.2.1:7840")
        self.assertEqual(sn.agent_url("Http://192.0.2.1:7840"), "https://192.0.2.1:7840")
        bad = make_keys(Path(self.tmp.name, "bad"), "bad")
        (bad / "peers" / "x.pem").write_text("not a certificate")
        with self.assertRaisesRegex(ValueError, r"no certificate in .*x\.pem"):
            sn.tls_context(bad, True)


@unittest.skipIf(OPENSSL is None, "no openssl command to make the keys")
class TrustListsTest(unittest.TestCase):
    """peers/ and overseers/: who may drive the agent and who only runs link tests, read again when they change."""

    @classmethod
    def setUpClass(cls):
        cls.keydir = tempfile.TemporaryDirectory()
        k = Path(cls.keydir.name)
        cls.boss, cls.neighbour, cls.stranger = (make_keys(k / n, n) for n in ("boss", "neighbour", "stranger"))
        cls.made = make_keys(k / "node", "node")
        for other in (cls.boss, cls.neighbour, cls.stranger):
            trust(other, cls.made)

    @classmethod
    def tearDownClass(cls):
        cls.keydir.cleanup()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.node = Path(shutil.copytree(self.made, Path(self.tmp.name) / "node"))
        trust(self.node, self.boss)
        trust(self.node, self.neighbour)
        self.err = io.StringIO()
        self.quiet = mock.patch.object(sys, "stderr", self.err)
        self.quiet.start()
        self.addCleanup(self.quiet.stop)
        self.addCleanup(self.tmp.cleanup)

    def serve(self, node: Path | None = None) -> str:
        """An agent on `node`'s key folder (self.node's by default); its address, also in self.url."""
        node = node or self.node
        cfg = {"_tls": node, "bind": "127.0.0.1", "data_dir": self.tmp.name, "drop_cache": False,
               "_stamp": sn.trust_stamp(node)}
        cfg["_server_ctx"], cfg["_client_ctx"] = sn.agent_contexts(node)
        srv = sn.TlsServer(("127.0.0.1", 0), sn.make_handler(cfg, sn.Workers(cfg), sn.Store(cfg)),
                           cfg["_server_ctx"], cfg)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        self.url = f"https://127.0.0.1:{srv.server_address[1]}"
        return self.url

    def call(self, who: Path, path: str, body: bytes | None = None) -> int:
        """The HTTP status `who` gets for a GET (or a POST with `body`)."""
        try:
            with sn.https_opener(sn.tls_context(who, False)).open(self.url + path, data=body, timeout=10) as r:
                r.read()
                return r.status
        except urllib.error.HTTPError as e:
            with e:
                return e.code

    def oversee(self, who: Path) -> None:
        (self.node / "overseers").mkdir(exist_ok=True)
        shutil.copyfile(who / "cert.pem", self.node / "overseers" / f"{who.name}.pem")

    def post(self, who: Path, path: str, body) -> tuple[int, dict]:
        """The status and JSON answer `who` gets for a POST of `body` (bytes as they are, anything else as JSON)."""
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        try:
            with sn.https_opener(sn.tls_context(who, False)).open(self.url + path, data=data, timeout=30) as r:
                return r.status, json.load(r)
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.load(e)

    def link(self, who: Path) -> None:
        (self.node / sn.LINK_DIR).mkdir(exist_ok=True)
        shutil.copyfile(who / "cert.pem", self.node / sn.LINK_DIR / f"{who.name}.pem")

    def test_without_overseers_every_peer_drives(self):
        self.serve()
        self.assertEqual(self.call(self.neighbour, "/info"), 200)
        self.assertEqual(self.call(self.neighbour, "/stop", b"{}"), 200)

    def test_a_peer_only_runs_link_tests(self):
        self.oversee(self.boss)
        (self.node / "peers" / "boss.pem").unlink()
        self.serve()
        for path, body in (("/ping", None), ("/source?mib=1", None), ("/sink", b"x" * 1000)):
            self.assertEqual(self.call(self.neighbour, path, body), 200, path)
        self.assertEqual(self.call(self.neighbour, "/info"), 403)
        self.assertEqual(self.call(self.neighbour, "/stop", b"{}"), 403)
        self.assertEqual(self.call(self.boss, "/info"), 200)
        self.assertEqual(self.call(self.boss, "/stop", b"{}"), 200)
        self.assertEqual(self.call(self.node, "/info"), 200)
        self.assertNotIn(hashlib.sha256(ssl.PEM_cert_to_DER_cert((self.boss / "cert.pem").read_text())).hexdigest(),
                         sn.tls_context(self.node, False).pinned)

    def test_fetch_is_for_drivers_only(self):
        self.oversee(self.boss)
        self.serve()
        self.assertEqual(self.call(self.neighbour, "/fetch"), 403)
        self.assertEqual(self.call(self.neighbour, "/fetch", b'{"cancel": true}'), 403)
        ctx = sn.tls_context(self.boss, False)
        self.assertEqual(stage_fetch.call(self.url, ctx), {"ok": True, "fetch": None})
        bad = {"repo": "a/b", "revision": "main", "files": ["x.gguf"]}
        self.assertIn("commit", stage_fetch.call(self.url, ctx, bad)["error"])

    def test_changes_apply_without_a_restart(self):
        self.serve()
        with self.assertRaises((ssl.SSLError, urllib.error.URLError, ConnectionError)):
            self.call(self.stranger, "/ping")
        trust(self.node, self.stranger)
        self.assertEqual(self.call(self.stranger, "/ping"), 200)
        self.oversee(self.boss)
        self.assertEqual(self.call(self.stranger, "/info"), 403)
        self.assertEqual(self.call(self.boss, "/info"), 200)
        (self.node / "peers" / "stranger.pem").unlink()
        with self.assertRaises((ssl.SSLError, urllib.error.URLError, ConnectionError)):
            self.call(self.stranger, "/ping")

    def test_a_bad_file_leaves_only_this_pc(self):
        self.serve()
        (self.node / "peers" / "junk.pem").write_text("not a certificate\n")
        with self.assertRaises((ssl.SSLError, urllib.error.URLError, ConnectionError)):
            self.call(self.boss, "/info")
        self.assertEqual(self.call(self.made, "/info"), 200)
        self.assertIn("does not load", self.err.getvalue())
        (self.node / "peers" / "junk.pem").unlink()
        self.assertEqual(self.call(self.boss, "/info"), 200)

    def test_an_open_connection_loses_access(self):
        self.serve()
        c = http.client.HTTPSConnection(self.url[len("https://"):], context=sn.tls_context(self.neighbour, False))
        self.addCleanup(c.close)

        def put(name):
            c.request("POST", f"/put?path={name}&offset=0&total=4", body=b"abcd")
            r = c.getresponse()
            r.read()
            return r.status
        self.assertEqual(put("a.bin"), 200)
        (self.node / "peers" / "neighbour.pem").unlink()
        self.assertEqual(put("b.bin"), 403)
        self.assertFalse((Path(self.tmp.name) / "b.bin").exists())

    def test_a_link_test_certificate_runs_link_tests_alone(self):
        self.serve()
        with self.assertRaises((ssl.SSLError, urllib.error.URLError, ConnectionError)):
            self.call(self.stranger, "/ping")
        self.link(self.stranger)
        self.link(self.neighbour)
        for overseers in (False, True):
            if overseers:
                self.oversee(self.boss)
                self.link(self.boss)
            for path, body in (("/ping", None), ("/source?mib=1", None), ("/sink", b"x" * 1000)):
                self.assertEqual(self.call(self.stranger, path, body), 200, (path, overseers))
            for path in ("/info", "/live", "/log", "/ranges?path=a", "/sha256?path=a", "/fetch"):
                self.assertEqual(self.call(self.stranger, path), 403, (path, overseers))
            for path in ("/send", "/start", "/stop", "/put?path=a&offset=0&total=1", "/trust", "/service", "/fetch",
                         "/drive"):
                self.assertEqual(self.call(self.stranger, path, b"{}"), 403, (path, overseers))
            self.assertEqual(self.call(self.neighbour, "/info"), 403 if overseers else 200)
            self.assertEqual(self.call(self.boss, "/info"), 200)
        stranger = min(sn.fingerprints((self.stranger / "cert.pem").read_text()))
        for ctx in (sn.tls_context(self.node, True), sn.tls_context(self.node, False)):
            self.assertNotIn(stranger, ctx.pinned)
        self.assertNotIn(stranger, sn.fingerprints(sn.accepted_certs(self.node, ("peers", "overseers"))))

    def test_two_pcs_test_their_link_with_link_test_alone(self):
        t = Path(self.tmp.name)
        main = Path(shutil.copytree(self.boss, t / "main"))
        pcs = [make_keys(t / n, n) for n in ("b", "c")]
        for me, other in (pcs, pcs[::-1]):
            trust(main, me)
            for folder, who in (("overseers", self.boss), (sn.LINK_DIR, other)):
                (me / folder).mkdir()
                shutil.copyfile(who / "cert.pem", me / folder / f"{who.name}.pem")
        nodes = [st.Node({"name": d.name, "fingerprint": d.name * 64, "agent": self.serve(d), "host": "127.0.0.1"},
                         sn.tls_context(main, False)) for d in pcs]
        e = st.pool_check.test_pair(*nodes, pings=3, sizes=(1,))
        self.assertNotIn("error", e)
        self.assertTrue(all(e["mbit"]["1"]), e)

    def test_info_lists_who_is_trusted(self):
        ids = {who.name: min(sn.fingerprints((who / "cert.pem").read_text()))[:16]
               for who in (self.boss, self.neighbour, self.stranger, self.made)}
        self.link(self.stranger)
        self.assertEqual(sn.trust_ids(self.node), {"peers": sorted([ids["boss"], ids["neighbour"]]),
                                                   "link_test": [ids["stranger"]], "drivers": None})
        self.oversee(self.boss)
        self.serve()
        with sn.https_opener(sn.tls_context(self.boss, False)).open(self.url + "/info", timeout=30) as r:
            self.assertEqual(json.load(r)["trust"], {"peers": sorted([ids["boss"], ids["neighbour"]]),
                                                     "link_test": [ids["stranger"]],
                                                     "drivers": sorted([ids["boss"], ids["node"]])})
        (self.node / "peers" / "junk.pem").write_text("not a certificate\n")
        self.assertIsNone(sn.trust_ids(self.node))

    def test_an_overseer_hands_out_link_test_certificates(self):
        self.oversee(self.boss)
        self.serve()
        pem = (self.stranger / "cert.pem").read_text()
        fp = min(sn.fingerprints(pem))
        self.assertEqual(self.post(self.neighbour, "/trust", {"add": [pem]})[0], 403)
        self.assertEqual(self.post(self.boss, "/trust", {"add": [pem]}), (200, {"ok": True, "added": 1, "dropped": 0}))
        self.assertEqual(os.listdir(self.node / sn.LINK_DIR), [f"{fp}.pem"])
        self.assertEqual(self.call(self.stranger, "/ping"), 200)
        self.assertEqual(self.call(self.stranger, "/info"), 403)
        trust(self.node, self.stranger)
        self.assertEqual(self.post(self.boss, "/trust", {"drop": [fp]}), (200, {"ok": True, "added": 0, "dropped": 1}))
        self.assertEqual(os.listdir(self.node / sn.LINK_DIR), [])
        self.assertTrue((self.node / "peers" / "stranger.pem").exists())

    def test_an_overseer_hands_out_peer_certificates(self):
        self.oversee(self.boss)
        self.serve()
        pem = (self.stranger / "cert.pem").read_text()
        fp = min(sn.fingerprints(pem))
        self.assertEqual(self.post(self.neighbour, "/trust", {"add": [pem], "peers": True})[0], 403)
        self.assertEqual(self.post(self.boss, "/trust", {"add": [pem], "peers": "yes"})[0], 400)
        self.assertFalse((self.node / "peers" / f"{fp}.pem").exists())
        for _ in range(2):
            self.assertEqual(self.post(self.boss, "/trust", {"add": [pem.replace("\n", "\r\n")], "peers": True}),
                             (200, {"ok": True, "added": 1, "dropped": 0}))
        self.assertEqual((self.node / "peers" / f"{fp}.pem").read_text(), stage_join.canonical_pem(pem))
        self.assertFalse((self.node / sn.LINK_DIR).exists())
        self.assertIn(fp, sn.tls_context(self.node, False).pinned)
        self.assertEqual(self.call(self.stranger, "/ping"), 200)
        self.assertEqual(self.call(self.stranger, "/info"), 403)
        self.assertEqual(self.post(self.boss, "/trust", {"drop": [fp]})[1]["dropped"], 0)
        by_hand = self.node / "peers" / "stranger.pem"
        by_hand.write_text(pem)
        self.assertEqual(self.post(self.boss, "/trust", {"drop": [fp], "peers": True})[1]["dropped"], 1)
        self.assertFalse((self.node / "peers" / f"{fp}.pem").exists())
        self.assertTrue(by_hand.exists())
        other = (self.neighbour / "cert.pem").read_text()
        for text in (other, pem + other):
            (self.node / "peers" / f"{fp}.pem").write_text(text)
            self.assertEqual(self.post(self.boss, "/trust", {"drop": [fp], "peers": True})[1]["dropped"], 0)
            self.assertTrue((self.node / "peers" / f"{fp}.pem").exists())

    def test_a_certificate_file_that_is_being_read_is_changed(self):
        """Windows refuses to replace or delete a certificate file while it is open."""
        pem = (self.stranger / "cert.pem").read_text()
        fp = min(sn.fingerprints(pem))
        for peers in (True, False):
            folder = self.node / ("peers" if peers else sn.LINK_DIR)
            for body, left in (({"add": [pem]}, True), ({"add": [pem]}, True), ({"drop": [fp]}, False)):
                with self.subTest(folder=folder.name, body=list(body)):
                    file = folder / f"{fp}.pem"
                    if file.exists():
                        reader = open(file)
                        self.addCleanup(reader.close)
                        threading.Timer(0.2, reader.close).start()
                    self.assertEqual(sn.trust_request(self.node, {**body, "peers": peers})[0], 200)
                    self.assertEqual((file.exists(), list(folder.glob("*.tmp"))), (left, []))

    def test_a_pem_with_carriage_returns_keeps_the_overseer(self):
        self.oversee(self.boss)
        self.serve()
        pem = (self.stranger / "cert.pem").read_text()
        fp = min(sn.fingerprints(pem))
        for end in ("\r\n", "\r\r\n"):
            self.assertEqual(self.post(self.boss, "/trust", {"add": [pem.replace("\n", end)]})[0], 200, repr(end))
            self.assertEqual((self.node / sn.LINK_DIR / f"{fp}.pem").read_bytes(), pem.encode())
            self.assertEqual(self.call(self.boss, "/info"), 200, repr(end))
            self.assertEqual(self.call(self.stranger, "/ping"), 200, repr(end))
            self.assertEqual(self.post(self.boss, "/trust", {"drop": [fp]})[0], 200, repr(end))

    def test_a_bad_link_test_file_keeps_the_overseer(self):
        self.oversee(self.boss)
        self.link(self.stranger)
        self.serve()
        self.assertEqual(self.call(self.stranger, "/ping"), 200)
        (self.node / sn.LINK_DIR / "junk.pem").write_text("not a certificate\n")
        self.assertEqual(self.call(self.boss, "/info"), 200)
        self.assertEqual(self.call(self.neighbour, "/ping"), 200)
        with self.assertRaises((ssl.SSLError, urllib.error.URLError, ConnectionError)):
            self.call(self.stranger, "/ping")
        self.assertIn("link-test/ does not load, left out", self.err.getvalue())
        (self.node / sn.LINK_DIR / "junk.pem").unlink()
        self.assertEqual(self.call(self.stranger, "/ping"), 200)

    def test_a_json_body_without_a_sane_length_is_refused(self):
        self.link(self.stranger)
        self.serve()
        for path, length in (("/ping", "-1"), ("/source", "abc")):
            c = http.client.HTTPSConnection(self.url[len("https://"):], timeout=10,
                                            context=sn.tls_context(self.stranger, False))
            self.addCleanup(c.close)
            c.putrequest("POST", path)
            c.putheader("Content-Length", length)
            c.endheaders()
            r = c.getresponse()
            self.assertEqual((r.status, r.getheader("Connection")), (400, "close"), length)
            r.read()
        self.assertEqual(self.call(self.stranger, "/ping", b"x" * (sn.MAX_JSON_BYTES + 1)), 400)
        self.assertEqual(self.call(self.stranger, "/ping"), 200)

    def test_trust_needs_an_overseers_folder(self):
        self.serve()
        pem = (self.stranger / "cert.pem").read_text()
        for who in (self.boss, self.made):
            code, body = self.post(who, "/trust", {"add": [pem]})
            self.assertEqual((code, body["error"]), (403, "this PC has no overseers/ folder: give it certificates by "
                                                            "hand"))
        self.assertFalse((self.node / sn.LINK_DIR).exists())

    def test_a_refused_trust_call_writes_nothing(self):
        self.oversee(self.boss)
        self.link(self.neighbour)
        self.serve()
        folder = self.node / sn.LINK_DIR
        pem = {d.name: (d / "cert.pem").read_text() for d in (self.stranger, self.neighbour, self.boss, self.made)}
        fp = {name: min(sn.fingerprints(text)) for name, text in pem.items()}
        garbled = "-----BEGIN CERTIFICATE-----\nAAAA" + pem["stranger"].split("\n", 2)[2]
        for body in ({"add": ["not a certificate"]}, {"add": [garbled]}, {"add": [pem["stranger"] + pem["neighbour"]]},
                     {"add": [pem["stranger"], "junk"]}, {"add": [pem["node"]]}, {"add": [pem["boss"]]},
                     {"drop": [fp["boss"]]}, {"drop": [fp["node"]]}, {"drop": [fp["neighbour"][:16]]},
                     {"add": pem["stranger"]}, {"add": [pem["stranger"]] * 65},
                     {"add": [pem["stranger"]], "pad": "x" * sn.MAX_JSON_BYTES}):
            before = sorted(os.listdir(folder))
            self.assertEqual(self.post(self.boss, "/trust", body)[0], 400, str(body)[:80])
            self.assertEqual(sorted(os.listdir(folder)), before)
            self.assertEqual(self.call(self.boss, "/info"), 200)
        for i in range(sn.MAX_LINK_CERTS - 1):
            (folder / f"note-{i}.txt").write_text("not read")
        before = sorted(os.listdir(folder))
        code, body = self.post(self.boss, "/trust", {"add": [pem["stranger"]]})
        self.assertEqual((code, body["error"]), (400, f"{sn.LINK_DIR}/ holds at most {sn.MAX_LINK_CERTS} files"))
        self.assertEqual(sorted(os.listdir(folder)), before)
        self.assertEqual(self.post(self.boss, "/trust", {"add": [pem["stranger"]], "drop": [fp["neighbour"]]})[0], 200)
        self.assertEqual(self.call(self.boss, "/info"), 200)
        for i in range(2):
            (folder / f"by-hand-{i}.txt").write_text("over the cap")
        self.assertEqual(self.post(self.boss, "/trust", {"drop": [fp["stranger"]]})[0], 200)
        self.assertEqual(len(os.listdir(folder)), sn.MAX_LINK_CERTS + 1)


class GgufItemsTest(unittest.TestCase):
    def test_a_header_only_shard_that_is_not_padded(self):
        """A shard without tensors can end before its aligned data start (Unsloth UD-IQ4_XS-v31, shard 1 of 4): the
        header's range stops at the file's end, or the shipper reads past it and stops."""
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "m-00001-of-00002.gguf").write_bytes(b"GGUF" + (3).to_bytes(4, "little") + bytes(16))
            item, = ss.gguf_items(Path(tmp), 0, 48)
        self.assertEqual(item.ranges, [[0, 24]])


def write_gguf(path: Path, names: tuple, meta: dict | None = None) -> None:
    """A GGUF v3 of F32[8] tensors (32 bytes each, back to back) after a 32-byte-aligned data start, with `meta`'s
    keys as UINT32 values, or STRING for a text."""
    meta = meta or {}
    b = bytearray(struct.pack("<IIQQ", 0x46554747, 3, len(names), len(meta)))
    for k, v in meta.items():
        b += struct.pack("<Q", len(k)) + k.encode()
        b += struct.pack("<IQ", 8, len(v)) + v.encode() if isinstance(v, str) else struct.pack("<II", 4, v)
    for i, n in enumerate(names):
        b += struct.pack("<Q", len(n)) + n.encode() + struct.pack("<IQIQ", 1, 8, 0, 32 * i)
    path.write_bytes(bytes(b) + bytes(-len(b) % 32) + os.urandom(32 * len(names)))


SHIPPED = {"dir": "m", "native": "m-00001-of-00001.gguf", "pack": "pk", "profile": "prof.bin"}


def shipped_model(root: Path, lo: int, hi: int) -> sn.Store:
    """This PC's model under root/here (four layers in one shard, a pack of two files, a profile) and the Store of a
    node's data_dir, root/node, holding what stage_ship sends it for layers [lo, hi), named as SHIPPED."""
    here = root / "here"
    (here / "m").mkdir(parents=True)
    (here / "pk").mkdir()
    write_gguf(here / "m" / SHIPPED["native"], ("token_embd.weight", "blk.0.a", "blk.1.a", "blk.2.a", "blk.3.a"))
    (here / "pk" / "index.txt").write_text("x" * 50)
    (here / "pk" / "dense.bin").write_bytes(os.urandom(300))
    (here / "prof.bin").write_bytes(os.urandom(70))
    store = sn.Store({"data_dir": str(root / "node"), "drop_cache": False})
    for it in ss.plan(here / "m", here / "pk", here / "prof.bin", None, lo, hi):
        data = it.local.read_bytes()
        for off, n in it.ranges:
            store.put(it.rel, off, it.total, io.BytesIO(data[off:off + n]), n, None, it.fp)
    return store


class CoversTest(unittest.TestCase):
    """stage_ship.covers against a real Store as the node's agent (shipped_model): the node runs layers 2-3."""

    MODEL = SHIPPED

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.here, self.node = Path(self.tmp.name, "here"), Path(self.tmp.name, "node")
        self.store = shipped_model(Path(self.tmp.name), 2, 4)
        self.native = self.here / "m" / self.MODEL["native"]

    def tearDown(self):
        self.tmp.cleanup()

    def covers(self, model=None, ask=None, lo=2, hi=4):
        return ss.covers(ask or self.store.ranges, self.native, self.here / "pk", self.here / "prof.bin",
                         model or self.MODEL, lo, hi)

    def test_a_covering_part_passes(self):
        self.assertEqual(self.covers(), [])

    def test_a_whole_file_passes(self):
        shard = self.node / "models/m" / self.MODEL["native"]
        shard.write_bytes(self.native.read_bytes())
        Path(str(shard) + ".ranges.json").unlink()
        self.assertEqual(self.covers(lo=0), [])

    def test_layers_it_was_not_shipped_are_refused(self):
        self.assertEqual(self.covers(lo=1), ["models/m/m-00001-of-00001.gguf lacks bytes these layers need"])

    def test_one_needed_tensor_missing_is_refused(self):
        g = ss.GGUFFile(self.native)
        t = next(t for t in g.tensors if t.name == "blk.3.a")
        side = Path(self.node, "models/m", self.MODEL["native"] + ".ranges.json")
        d = json.loads(side.read_text())
        side.write_text(json.dumps({**d, "ranges": ss.subtract(d["ranges"], [[g.data_start + t.offset, 32]])}))
        self.assertEqual(self.covers(), ["models/m/m-00001-of-00001.gguf lacks bytes these layers need"])

    def test_a_recorded_pack_file_with_no_range_is_refused(self):
        Path(self.node, "packs/pk/dense.bin.ranges.json").write_text(json.dumps({"fp": None, "ranges": []}))
        self.assertEqual(self.covers(), ["packs/pk/dense.bin lacks bytes these layers need"])

    def test_another_size_source_or_name_is_refused(self):
        Path(self.node, "data/prof.bin").write_bytes(b"short")
        side = Path(self.node, "models/m", self.MODEL["native"] + ".ranges.json")
        side.write_text(json.dumps({**json.loads(side.read_text()), "fp": "another"}))
        Path(self.node, "packs/pk/index.txt").unlink()
        self.assertEqual(self.covers(), ["models/m/m-00001-of-00001.gguf is part of another copy",
                                         "packs/pk/index.txt is not there", "data/prof.bin has another size"])
        self.assertEqual(self.covers({**self.MODEL, "dir": "other"})[0],
                         "models/other/m-00001-of-00001.gguf is not there")
        self.assertIn("is not this PC's", self.covers({**self.MODEL, "native": "m-00002-of-00002.gguf"})[0])
        self.assertIn("is not this PC's", self.covers({"native": self.MODEL["native"]})[0])

    def test_what_a_copy_sends_is_only_what_is_missing(self):
        want = lambda lo: ss.wanted(self.native, self.here / "pk", self.here / "prof.bin", self.MODEL, lo, 4)  # noqa: E731
        self.assertEqual(ss.to_send(self.store.ranges, want(2)), [])
        g = ss.GGUFFile(self.native)
        t = next(t for t in g.tensors if t.name == "blk.1.a")
        Path(self.node, "data/prof.bin").unlink()
        got = ss.to_send(self.store.ranges, want(1))
        self.assertEqual([(it.rel, it.ranges) for it in got],
                         [("models/m/m-00001-of-00001.gguf", [[g.data_start + t.offset, 32]]), ("data/prof.bin", [[0, 70]])])
        with self.assertRaises(ValueError):
            ss.to_send(lambda rel: {"ok": True, "size": None}, want(1))

    def test_a_former_members_records_are_not_shipped(self):
        """The member's data_dir as the sending PC's files: its pack and engine folders go without P.ranges.json."""
        native, pack, profile = self.node / "models/m" / self.native.name, self.node / "packs/pk", self.node / "data/prof.bin"
        files = ["packs/pk/dense.bin", "packs/pk/index.txt"]
        self.assertTrue((pack / "dense.bin.ranges.json").exists())
        self.assertEqual([it.rel for it in ss.wanted(native, pack, profile, self.MODEL, 2, 4)],
                         ["models/m/m-00001-of-00001.gguf", *files, "data/prof.bin"])
        self.assertEqual([it.rel for it in ss.plan(native.parent, pack, profile, pack, 2, 4)][-2:],
                         ["bin/dense.bin", "bin/index.txt"])

    def test_an_older_agent_or_no_answer_is_one_line(self):
        old = lambda rel: {k: v for k, v in self.store.ranges(rel).items() if k != "recorded"}  # noqa: E731
        self.assertEqual(self.covers(ask=old), ["its agent is too old to say which parts of its files it holds: "
                                                "update it to this PC's release"])
        self.assertIn("did not answer", self.covers(ask=lambda rel: {"ok": False, "error": "timed out"})[0])

    def test_an_answer_that_cannot_be_read_is_one_line(self):
        def not_json(rel):
            return json.loads("<html>")

        for ask in (not_json, lambda rel: ["ok"],
                    lambda rel: {**self.store.ranges(rel), "recorded": True, "ranges": [["a", 1]]},
                    lambda rel: {**self.store.ranges(rel), "recorded": True, "ranges": [5]}):
            lines = self.covers(ask=ask)
            self.assertEqual(len(lines), 1)
            self.assertTrue(lines[0].startswith("its agent's answer for models/m/m-00001-of-00001.gguf cannot be "
                                                "read: "), lines)

    def test_the_layer_count_is_the_native_files_own(self):
        """An mmproj beside the shards, sorting after them, has a block count of its own: the native file's wins."""
        write_gguf(self.native, ("blk.0.a", "blk.1.a", "blk.2.a", "blk.3.a"), {"qwen.block_count": 4})
        write_gguf(self.here / "m" / "mmproj-m.gguf", ("v.blk.0.a",), {"clip.vision.block_count": 2})
        self.assertEqual(st.model_layers(str(self.native))[0], 4)

    def test_own_files_that_cannot_be_read_are_one_line(self):
        self.native.write_bytes(b"not a gguf")
        self.assertIn("cannot read its own model files", self.covers()[0])


class PacklessCopyTest(unittest.TestCase):
    """A model without a pack, two shards of blocks 0-3 and 4-7 beside another quant and an mmproj: what a member lacks
    for its blocks and what a copy sends it, against a real Store as its agent."""

    MODEL = {"dir": "nc", "native": "nc-00001-of-00002.gguf"}

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.here = Path(tmp.name, "here")
        self.here.mkdir()
        self.native, self.second = self.here / self.MODEL["native"], self.here / "nc-00002-of-00002.gguf"
        write_gguf(self.native, ("token_embd.weight", *(f"blk.{b}.a" for b in range(4))), {"nemochonk.block_count": 8})
        write_gguf(self.second, tuple(f"blk.{b}.a" for b in range(4, 8)))
        write_gguf(self.here / "nc-Q3-00001-of-00001.gguf", ("blk.0.a",))
        (self.here / "mmproj.gguf").write_bytes(b"not read")
        self.store = sn.Store({"data_dir": str(Path(tmp.name, "node")), "drop_cache": False})

    def lacks(self, lo: int, hi: int, model: dict | None = None) -> list[str]:
        return ss.covers(self.store.ranges, self.native, None, None, model or self.MODEL, lo, hi)

    def copy(self, lo: int, hi: int) -> list[tuple[str, list]]:
        """What to_send picks for blocks [lo, hi), put into the member's store."""
        items = ss.to_send(self.store.ranges, ss.wanted(self.native, None, None, self.MODEL, lo, hi))
        for it in items:
            data = it.local.read_bytes()
            for off, n in it.ranges:
                self.store.put(it.rel, off, it.total, io.BytesIO(data[off:off + n]), n, None, it.fp)
        return [(it.rel, it.ranges) for it in items]

    def test_a_copy_sends_the_missing_blocks_of_its_own_shards(self):
        """Blocks 6-7: both headers, the tensor outside the blocks and the two blocks.  Then 3-7 adds what is new."""
        one, two = (f"models/nc/{p.name}" for p in (self.native, self.second))
        start = {p: ss.GGUFFile(p).data_start for p in (self.native, self.second)}
        self.assertEqual(self.lacks(6, 8), [f"{one} is not there", f"{two} is not there"])
        self.assertEqual(self.copy(6, 8), [(one, [[0, start[self.native] + 32]]),
                                           (two, [[0, start[self.second]], [start[self.second] + 64, 64]])])
        self.assertEqual(self.lacks(6, 8), [])
        self.assertEqual(self.lacks(3, 8), [one + ss.LACKS, two + ss.LACKS])
        self.assertEqual(self.copy(3, 8), [(one, [[start[self.native] + 128, 32]]), (two, [[start[self.second], 64]])])
        self.assertEqual(self.lacks(3, 8), [])

    def test_a_former_member_serves_and_sends_only_what_it_holds(self):
        """A PC that was shipped blocks 0-3 of a model with a draft block after block 7 has its run config name those
        files: it needs the draft block and its own blocks, and what it lacks is not sent on."""
        write_gguf(self.second, tuple(f"blk.{b}.a" for b in range(4, 9)))
        write_gguf(self.native, ("token_embd.weight", *(f"blk.{b}.a" for b in range(4))),
                   {"nemochonk.block_count": 9, "nemochonk.nextn_predict_layers": 1})
        self.copy(0, 4)
        native = self.store.path(f"models/nc/{self.native.name}")
        cfg = {"exe": "/e/strata-nemochonk", "args": ["--native", str(native)]}
        partial = "The main PC holds only a part of nc-00002-of-00002.gguf"
        with self.assertRaisesRegex(ss.NotHeld, partial):
            st.check_main(cfg, 4)
        self.copy(8, 9)
        st.check_main(cfg, 4)
        for end in (5, None):
            with self.assertRaisesRegex(ss.NotHeld, partial):
                st.check_main(cfg, end)
        with self.assertRaisesRegex(ss.NotHeld, partial):
            ss.to_send(lambda rel: {"ok": True, "recorded": False, "size": None},
                       ss.wanted(native, None, None, self.MODEL, 4, 8))
        self.copy(0, 9)
        st.check_main(cfg, None)
        st.check_main({**cfg, "args": ["--native", str(self.native)]}, None)

    def test_a_model_named_with_a_pack_is_another_one(self):
        self.assertIn('with a "dir" and no "pack"', self.lacks(6, 8, {**self.MODEL, "pack": "pk"})[0])
        self.assertIn('with a "dir" and a "pack"', ss.covers(self.store.ranges, self.native, self.here, self.native,
                                                             self.MODEL, 6, 8)[0])

    def test_a_missing_shard_here_is_one_line(self):
        self.second.unlink()
        self.assertIn("this PC cannot read its own model files", self.lacks(6, 8)[0])


class NodePathsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.m = Path(self.tmp.name, "rvn")
        self.m.mkdir()
        for i in (1, 2):
            (self.m / f"M-0000{i}-of-00002.gguf").write_bytes(b"")

    def tearDown(self):
        self.tmp.cleanup()

    def test_posix_node(self):
        p = ss.node_paths("/srv/stage/", self.m, Path("packs/pk"), Path("data/prof.bin"))
        self.assertEqual(p["exe"], "/srv/stage/bin/strata")
        self.assertEqual(p["native"], "/srv/stage/models/rvn/M-00001-of-00002.gguf")
        self.assertEqual(p["ple_gguf"], "/srv/stage/models/rvn/M-00002-of-00002.gguf")

    def test_windows_node(self):
        p = ss.node_paths("D:\\stage", self.m, Path("packs/pk"), Path("data/prof.bin"))
        self.assertEqual(p["exe"], "D:\\stage\\bin\\strata.exe")
        self.assertEqual(p["pack"], "D:\\stage\\packs\\pk")
        self.assertEqual(p["expert_profile"], "D:\\stage\\data\\prof.bin")

    def test_release_reads_the_packaged_version_first(self):
        tools = Path(self.tmp.name, "terminal", "tools")
        tools.mkdir(parents=True)
        with mock.patch.object(sn, "__file__", str(tools / "stage_node.py")):
            self.assertIsNone(sn.release())
            Path(self.tmp.name, "LINK_VERSION").write_text("0.1.66-net.1\n")
            self.assertEqual(sn.release(), "0.1.66-net.1")
            Path(self.tmp.name, "terminal", "VERSION").write_text("0.1.66\n")
            self.assertEqual(sn.release(), "0.1.66")


class GpuInfoTest(unittest.TestCase):
    """/info's GPU speed (matched to nvidia-smi's GPUs by PCI address) and its idle memory."""

    def test_speed_by_bus_address(self):
        smi = ("RTX A, 12227, 11735, 492, 5, 16, 16, 00000000:02:00.0, [N/A]\n"
               "RTX B, 10240, 9800, 440, 4, 16, 16, 00000000:01:00.0, 2100\n")
        with mock.patch.object(sn.shutil, "which", return_value="nvidia-smi"), \
                mock.patch.object(sn.subprocess, "run", return_value=mock.Mock(stdout=smi)), \
                mock.patch.object(sn, "cuda_gpus", return_value={"01:00.0": {"cuda": 0, "sms": 68}}):
            a, b = sn.gpu_info()
        self.assertEqual(("cuda" in a, a["max_clock_mhz"]), (False, None))
        self.assertEqual((b["name"], b["cuda"], b["sms"], b["max_clock_mhz"], b["free_mib"]),
                         ("RTX B", 0, 68, 2100, 9800))

    @unittest.skipIf(sys.platform == "darwin", "ram_info reads /proc/meminfo, which a Mac does not have")
    def test_live_reads_the_monitor_readers(self):
        """/live uses the readers meters() made once: it runs no nvidia-smi and does not list the cards again."""
        card = mock.Mock(read=lambda: {"util": 55, "temp": 61.0, "power": 120.0, "mem_used": 1 << 30, "mem_total": 12 << 30})
        cpu = mock.Mock(cpu=lambda: 12.5)
        with mock.patch.object(sn, "meters", return_value=(cpu, [card], [False])), \
                mock.patch.object(sn.subprocess, "run", side_effect=AssertionError("ran a program")), \
                mock.patch.object(sn, "amd_gpu_info", side_effect=AssertionError("listed again")):
            live = sn.live_info()
        self.assertEqual((live["gpus"], live["cpu_load"]), ([{"util": 55, "temp": 61.0, "power": 120.0, "used_mib": 1024,
                                                               "vram_mib": 12288, "shared": False}], 12.5))
        self.assertGreater(live["ram"]["total_mib"], 0)

    def test_live_answers_write_no_log_line(self):
        handler = sn.make_handler({"bind": "x"}, sn.Workers({"bind": "x"}), sn.Store({}))
        h = handler.__new__(handler)
        h.requestline, h.log_message = "GET /live HTTP/1.1", mock.Mock()
        h.log_request(400)
        for path, code in (("/live", 200), ("/live", 403), ("/info", 200)):
            h.path = path
            h.log_request(code)
        self.assertEqual([c.args[2] for c in h.log_message.call_args_list], ["400", "403", "200"])

    def test_amd_cards_without_nvidia_smi(self):
        """An AMD PC lists its cards; a chip that shares the RAM gets the engine's room for its cache: the RAM less the
        desktop's reserve (8 GiB, or STRATA_UMA_RESERVE_GIB), within its GTT pool."""
        import setup
        cards = [{"name": "AMD Radeon (gfx1103)", "arch": "gfx1103", "vram_gb": 0.5, "pci_id": 1},
                 {"name": "AMD Radeon RX 7900 series (gfx1100)", "arch": "gfx1100", "vram_gb": 24.0, "pci_id": 2}]
        with mock.patch.object(sn.shutil, "which", return_value=None), \
                mock.patch.object(setup, "amd_gpus", return_value=cards), \
                mock.patch.object(setup, "amd_pci_devices", return_value=[{"pci_id": 1, "gtt_gb": 7.0}]), \
                mock.patch.object(sn, "ram_info", return_value={"total_mib": 14336, "available_mib": 11264}):
            with mock.patch.dict(os.environ, {"STRATA_UMA_RESERVE_GIB": ""}):
                shared, own = sn.gpu_info()
            with mock.patch.dict(os.environ, {"STRATA_UMA_RESERVE_GIB": "4"}):
                four = sn.gpu_info()[0]
        self.assertEqual((shared["shared"], shared["vram_mib"], shared["free_mib"], shared["used_mib"]),
                         (True, 6144, 3072, 3072))
        self.assertEqual((four["vram_mib"], four["free_mib"]), (7168, 7168))
        self.assertEqual((own["shared"], own["vram_mib"], own["free_mib"]), (False, 24576, None))

    def test_idle_kept_while_a_worker_runs(self):
        w = sn.Workers({"bind": "x"})
        self.assertEqual(w.note_idle([{"free_mib": 9000}], {"available_mib": 30000})["free_mib"], [9000])
        with mock.patch.object(w, "running", return_value=[7841]):
            idle = w.note_idle([{"free_mib": 500}], {"available_mib": 2000})
        self.assertEqual((idle["free_mib"], idle["available_mib"]), ([9000], 30000))


class PcFactsTest(unittest.TestCase):
    """/info's CPU (its model and physical cores) and the drive under data_dir (its kind and room)."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name
        for cached in (sn.cpu_info, sn.can_write, sn.disk_kind):
            cached.cache_clear()
            self.addCleanup(cached.cache_clear)

    @unittest.skipIf(os.name == "nt", "Windows reads the registry, not /proc/cpuinfo")
    def test_cpu_info_reads_the_model_and_the_physical_cores(self):
        cpu = "processor\t: {}\nmodel name\t: Test CPU 3000\nphysical id\t: 0\ncore id\t\t: {}\n"
        text = "\n".join(cpu.format(i, i % 2) for i in range(4))
        with mock.patch.object(sn.Path, "read_text", return_value=text):
            self.assertEqual(sn.cpu_info(), {"model": "Test CPU 3000", "cores": 2})

    @unittest.skipIf(os.name == "nt", "Windows reads the registry, not /proc/cpuinfo")
    def test_cpu_info_is_empty_when_the_system_gives_nothing(self):
        with mock.patch.object(sn.Path, "read_text", side_effect=OSError):
            self.assertEqual(sn.cpu_info(), {"model": None, "cores": None})

    def test_drive_info_reports_room_and_whether_the_folder_can_be_written(self):
        d = sn.drive_info(self.tmp)
        self.assertTrue(d["writable"])
        self.assertGreater(d["total_mib"], 0)
        self.assertLessEqual(d["free_mib"], d["total_mib"])

    def test_drive_info_says_not_writable_when_no_file_can_be_made(self):
        with mock.patch.object(sn.tempfile, "TemporaryFile", side_effect=PermissionError):
            self.assertFalse(sn.drive_info(self.tmp)["writable"])

    def test_drive_info_is_none_for_a_missing_folder(self):
        self.assertIsNone(sn.drive_info(os.path.join(self.tmp, "gone")))

    @unittest.skipIf(os.name == "nt" or os.geteuid() == 0, "needs a folder this user cannot write")
    def test_drive_info_says_a_folder_it_cannot_write_is_not_writable(self):
        folder = os.path.join(self.tmp, "locked")
        os.mkdir(folder, 0o500)
        self.addCleanup(os.chmod, folder, 0o700)
        self.assertFalse(sn.drive_info(folder)["writable"])

    @unittest.skipUnless(sys.platform.startswith("linux"), "sysfs is Linux's")
    def test_disk_kind_from_sysfs(self):
        """An NVMe partition on a PCIe 4 link, LVM on a USB disk that calls itself rotational, a SATA hard disk."""
        root = Path(self.tmp)

        def put(rel: str, text: str) -> Path:
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)
            return p.parent

        nvme = "devices/pci0000:00/0000:01:00.0"
        put(f"{nvme}/current_link_speed", "16.0 GT/s PCIe\n")
        put(f"{nvme}/nvme/nvme0/nvme0n1/queue/rotational", "0\n")
        p5 = put(f"{nvme}/nvme/nvme0/nvme0n1/nvme0n1p5/partition", "5\n")
        usb = "devices/pci0000:00/0000:0d:00.3/usb4/4-1/host10/target10:0:0/10:0:0:0/block/sda"
        put(f"{usb}/queue/rotational", "1\n")
        sda3 = put(f"{usb}/sda3/partition", "3\n")
        hdd = put("devices/pci0000:00/0000:00:17.0/ata1/host0/target0:0:0/0:0:0:0/block/sdb/queue/rotational",
                  "1\n").parent
        dm = root / "devices/virtual/block/dm-1"
        (dm / "slaves").mkdir(parents=True)
        os.symlink(sda3, dm / "slaves" / "sda3")
        (root / "dev/block").mkdir(parents=True)
        for dev, target in (("259:5", p5), ("252:1", dm), ("8:16", hdd)):
            os.symlink(target, root / "dev/block" / dev)
        self.assertEqual(sn.disk_kind(os.makedev(259, 5), str(root)), ("nvme", 4))
        self.assertEqual(sn.disk_kind(os.makedev(252, 1), str(root)), ("usb", None))
        self.assertEqual(sn.disk_kind(os.makedev(8, 16), str(root)), ("hdd", None))

    def agent(self) -> tuple[str, ssl.SSLContext]:
        """An agent in this process with data_dir set (its stderr quiet), and a client context that may drive it."""
        keys = make_keys(Path(self.tmp, "keys"), "pc")
        cfg = {"_tls": keys, "bind": "127.0.0.1", "data_dir": self.tmp, "drop_cache": False}
        srv = sn.TlsServer(("127.0.0.1", 0), sn.make_handler(cfg, sn.Workers(cfg), sn.Store(cfg)),
                           sn.tls_context(keys, True))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        quiet = mock.patch.object(sys, "stderr", io.StringIO())
        quiet.start()
        self.addCleanup(quiet.stop)
        return f"https://127.0.0.1:{srv.server_address[1]}", sn.tls_context(keys, False)

    def get_info(self, url: str, ctx: ssl.SSLContext) -> dict:
        with sn.https_opener(ctx).open(url + "/info", timeout=30) as r:
            return json.load(r)

    def model_file(self, name: str = "m.gguf", mib: int = 96) -> None:
        """A file of random bytes: zeros could be stored as holes where the file system compresses."""
        block = os.urandom(1 << 20)
        with open(os.path.join(self.tmp, name), "wb") as f:
            for _ in range(mib):
                f.write(block)

    @unittest.skipIf(OPENSSL is None, "no openssl command to make the keys")
    def test_info_carries_the_cpu_and_the_drive(self):
        info = self.get_info(*self.agent())
        self.assertIn("model", info["cpu"])
        self.assertIn("writable", info["drive"])
        self.assertEqual(info["engine"], sn.release())

    def test_the_drive_probe_reads_a_file_in_both_patterns(self):
        self.model_file()
        r = sn.drive_probe(self.tmp, seconds=0.05)
        self.assertTrue(r["ok"])
        self.assertEqual(r["file_mib"], 96)
        self.assertGreater(r["decode_mb_s"], 0)
        self.assertGreater(r["prompt_mb_s"], 0)

    def test_the_drive_probe_says_when_there_is_no_model_file(self):
        self.assertEqual(sn.drive_probe(self.tmp)["ok"], False)

    def test_the_drive_probe_reads_only_the_stored_ranges_of_a_shipped_file(self):
        p = os.path.join(self.tmp, "m.gguf")
        ranges = [[16 << 20, 40 << 20], [(128 << 20) + 123, 30 << 20]]
        with open(p, "wb") as f:
            f.truncate(256 << 20)
            for off, n in ranges:
                f.seek(off)
                f.write(os.urandom(1 << 20) * (n >> 20))
        Path(p + ".ranges.json").write_text(json.dumps({"fp": None, "ranges": ranges}))
        reads, real = [], sn.timed_reads

        def note(path, threads, size, seconds, offset, together):
            reads.extend((offset(i, n), size) for i in range(threads) for n in range(50))
            return real(path, threads, size, seconds, offset, together)

        with mock.patch.object(sn, "timed_reads", side_effect=note):
            r = sn.drive_probe(self.tmp, seconds=0.05)
        self.assertTrue(r["ok"])
        self.assertEqual(r["file_mib"], 70)
        for off, size in reads:
            self.assertEqual(off % 4096, 0)
            self.assertTrue(any(a <= off and off + size <= a + n for a, n in ranges), (off, size))

    @unittest.skipIf(os.name == "nt", "Windows gives no allocated size")
    def test_the_drive_probe_refuses_a_mostly_empty_file(self):
        with open(os.path.join(self.tmp, "m.gguf"), "wb") as f:
            f.truncate(96 << 20)
        self.assertEqual(sn.drive_probe(self.tmp), {"ok": False, "error": "the model file is mostly empty"})

    def test_the_drive_probe_skips_unfinished_downloads_and_bad_records(self):
        self.model_file(mib=70)
        for name in ("big.gguf.part", "odd.gguf"):
            with open(os.path.join(self.tmp, name), "wb") as f:
                f.truncate(256 << 20)
        Path(self.tmp, "odd.gguf.ranges.json").write_text('{"fp": null}')
        self.assertEqual(sn.drive_probe(self.tmp, seconds=0.05)["file_mib"], 70)

    @unittest.skipIf(os.name == "nt", "Windows opens the file with CreateFileW, not os.open")
    def test_buffered_reads_are_marked(self):
        """Marked buffered where the file system refuses O_DIRECT, and on a system without it (macOS)."""
        self.model_file()
        real = os.open

        def refuse_direct(path, flags, *args, **kwargs):
            if flags & getattr(os, "O_DIRECT", 0):
                raise OSError(errno.EINVAL, "Invalid argument")
            return real(path, flags, *args, **kwargs)

        with mock.patch.object(sn.os, "open", side_effect=refuse_direct):
            self.assertIs(sn.drive_probe(self.tmp, seconds=0.05)["direct"], False)

    @unittest.skipIf(OPENSSL is None, "no openssl command to make the keys")
    def test_a_second_probe_at_the_same_time_is_refused(self):
        self.model_file()
        url, ctx = self.agent()
        answers = []

        def probe():
            req = urllib.request.Request(url + "/drive", data=b'{"seconds": 0.5}', method="POST")
            try:
                with sn.https_opener(ctx).open(req, timeout=60) as r:
                    answers.append((r.status, json.load(r)["ok"]))
            except urllib.error.HTTPError as e:
                with e:
                    answers.append((e.code, json.load(e)["error"]))

        both = [threading.Thread(target=probe) for _ in range(2)]
        for t in both:
            t.start()
        for t in both:
            t.join()
        self.assertEqual(sorted(answers), [(200, True), (409, "busy")])
        self.assertGreater(self.get_info(url, ctx)["drive"]["read"]["decode_mb_s"], 0)


@unittest.skipIf(OPENSSL is None, "no openssl command to make the keys")
class LinkTestTest(unittest.TestCase):
    """stage_tune's link test both ways through an agent in this process (main -> a -> b, both the same agent)."""

    @classmethod
    def setUpClass(cls):
        cls.keydir = tempfile.TemporaryDirectory()
        cls.keys = make_keys(Path(cls.keydir.name, "pc"), "pc")

    @classmethod
    def tearDownClass(cls):
        cls.keydir.cleanup()

    def nodes(self, old=False, drop=0) -> list:
        """Two nodes on one agent in this process, which counts the connections it accepts in `self.accepted` and
        leaves its `drop`th /ping unanswered; an `old` one has no /source and closes after each /ping."""
        cfg = {"_tls": self.keys, "bind": "127.0.0.1", "_client_ctx": sn.tls_context(self.keys, False)}
        base = sn.make_handler(cfg, sn.Workers(cfg), sn.Store(cfg))
        accepted, pings = [], []
        self.accepted = accepted

        class H(base):
            def log_message(self, fmt, *args):
                pass

            def handle(self):
                accepted.append(self.client_address)
                super().handle()

            def do_GET(self):
                if self.path == "/ping":
                    pings.append(self.path)
                if old and self.path.startswith("/source"):
                    self.reply(404, {"ok": False, "error": "unknown path"})
                elif self.path == "/ping" and len(pings) == drop:
                    self.close_connection = True
                elif old and self.path == "/ping":
                    self.reply(200, {"ok": True})
                else:
                    super().do_GET()

        srv = sn.TlsServer(("127.0.0.1", 0), H, sn.tls_context(self.keys, True))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        url = f"https://127.0.0.1:{srv.server_address[1]}"
        ctx = sn.tls_context(self.keys, False)
        return [st.Node({"name": n, "agent": url, "host": "127.0.0.1"}, ctx) for n in ("a", "b")]

    def test_both_ways_and_round_trips(self):
        with mock.patch.object(st, "say"):
            hops = st.measure_links(self.nodes(), mib=1, pings=3)
        self.assertEqual([(h["from"], h["to"]) for h in hops], [("main", "a"), ("a", "b")])
        for h in hops:
            self.assertGreater(h["up_mb_s"], 0)
            self.assertGreater(h["down_mb_s"], 0)
            self.assertEqual(len(h["rtt_ms"]), 3)

    def test_sink_refuses_a_body_over_the_link_test_maximum(self):
        n = self.nodes()[0]
        u = urllib.parse.urlparse(n.agent)
        c = http.client.HTTPSConnection(u.hostname, u.port, context=n.ctx, timeout=5)
        self.addCleanup(c.close)
        c.putrequest("POST", "/sink")
        c.putheader("Content-Length", str((sn.MAX_LINK_MIB << 20) + 1))
        c.endheaders()
        self.assertEqual(c.getresponse().status, 400)

    def test_sized_to_the_link_after_a_probe(self):
        asked = []
        self.assertEqual(st.sized(lambda m: asked.append(m) or 2.5, None), 2.5)
        self.assertEqual(asked, [1, 11])
        self.assertEqual((st.link_mib(0), st.link_mib(117.6)), (1, 64))
        with mock.patch.object(st, "say"):
            hops = st.measure_links(self.nodes(), pings=1)
        self.assertTrue(all(h["up_mb_s"] and h["down_mb_s"] for h in hops))

    def test_older_agent_has_no_way_back(self):
        with mock.patch.object(st, "say"):
            hops = st.measure_links(self.nodes(old=True), mib=1, pings=1)
        self.assertIsNone(hops[0]["down_mb_s"])
        self.assertGreater(hops[1]["down_mb_s"], 0)

    def test_pings_share_one_connection(self):
        node = self.nodes()[0]
        self.assertEqual(len(sn.ping_ms(node.agent, node.ctx, 5)), 5)
        self.assertEqual(len(self.accepted), 1)

    def test_a_lost_ping_is_left_out(self):
        node = self.nodes(drop=3)[0]
        self.assertEqual(len(sn.ping_ms(node.agent, node.ctx, 5)), 4)

    def test_an_agent_that_closes_after_each_ping(self):
        node = self.nodes(old=True)[0]
        self.assertEqual(len(sn.ping_ms(node.agent, node.ctx, 3)), 3)
        self.assertEqual(len(self.accepted), 3)

    def test_warm_pings_wait_for_no_ack(self):
        node = self.nodes()[0]
        self.assertLess(statistics.median(sn.ping_ms(node.agent, node.ctx, 20)), 20)

    def test_bursts_share_one_connection_each_way(self):
        node = self.nodes()[0]
        for up in (True, False):
            ms = sn.burst_ms(node.agent, node.ctx, [1000, 50000], up)
            self.assertEqual(len(ms), 2)
            self.assertTrue(all(x > 0 for x in ms))
        self.assertEqual(len(self.accepted), 2)

    def test_a_burst_size_out_of_range_is_refused(self):
        node = self.nodes()[0]
        for n in (0, -1, sn.MAX_BURST_BYTES + 1, "x"):
            self.assertRegex(node.call(f"/source?mib=0&bytes={n}")["error"], "^HTTP 400", n)
            self.assertRegex(node.call("/send", {"url": node.agent, "mib": 0, "bursts": [n]})["error"], "^HTTP 400", n)
        self.assertEqual(len(node.call("/send", {"url": node.agent, "mib": 0, "bursts": [1000]})["bursts_ms"]), 1)

    def test_a_link_test_out_of_bounds_is_refused(self):
        node = self.nodes()[0]
        for mib in (-1, sn.MAX_LINK_MIB + 1):
            self.assertRegex(node.call(f"/source?mib={mib}")["error"], "^HTTP 400", mib)
        for body in ({"mib": sn.MAX_LINK_MIB + 1}, {"mib": -1}, {"mib": 0, "pings": sn.MAX_PINGS + 1},
                     {"mib": 0, "bursts": [1000] * (sn.MAX_BURSTS + 1)}, {"mib": 0, "bursts": [True]},
                     {"mib": 0, "bursts": 1000}):
            self.assertRegex(node.call("/send", {"url": node.agent, **body})["error"], "^HTTP 400", body)

    def test_an_agent_without_byte_sizes_is_asked_for_nothing(self):
        node = self.nodes()[0]
        asked = []

        def without_bytes(query: str) -> dict:
            q = urllib.parse.parse_qs(query)
            asked.append(q.pop("bytes", None) and q.get("mib"))
            return q

        with mock.patch.object(sn, "parse_qs", without_bytes), self.assertRaises(http.client.HTTPException):
            sn.burst_ms(node.agent, node.ctx, [1000], False)
        self.assertEqual(asked, [["0"]])

    def test_check_writes_the_results_file(self):
        url = self.nodes()[0].agent
        cluster = {"nodes": [{"fingerprint": n * 64, "agent": url, "host": "127.0.0.1"} for n in "ab"]}
        here = min(sn.fingerprints((self.keys / "cert.pem").read_text()))[:16]
        with tempfile.TemporaryDirectory() as out, mock.patch.dict(os.environ, {"STRATA_STAGE_TLS": str(self.keys)}), \
                mock.patch.object(st, "say"), mock.patch.object(sn, "gpu_info", return_value=[]):
            st.check(cluster, Path(out))
            text = Path(out, "check.json").read_text()
        got = json.loads(text)
        self.assertEqual(sorted(got["pcs"]), sorted([here, "a" * 16, "b" * 16]))
        self.assertEqual(sorted(p["name"] for p in got["pcs"].values()), ["Main PC", "PC 1", "PC 2"])
        self.assertEqual(here, sn.own_id(self.keys))
        with mock.patch.object(sn, "gpu_info", return_value=[]):
            now = st.pool_check.pc_entry(sn.pc_info(), got["pcs"][here]["at"])["info"]
        self.assertIsNone(st.pool_check.stale(got["pcs"][here], got["pcs"][here]["at"], now))
        self.assertNotIn("127.0.0.1", text)
        self.assertEqual(len(got["links"]), 3)
        self.assertTrue(all("mbit" in e and e["kind"] == "lan" for e in got["links"]))

    def test_check_with_pcs_that_answer_nonsense(self):
        spec = {"agent": "https://127.0.0.1:1", "host": "127.0.0.1"}
        cluster = {"nodes": [{**spec, "fingerprint": n * 64} for n in "ab"]}
        with tempfile.TemporaryDirectory() as out, mock.patch.dict(os.environ, {"STRATA_STAGE_TLS": str(self.keys)}), \
                mock.patch.object(st, "say"), mock.patch.object(sn, "gpu_info", return_value=[{"vram_mib": 8192}]), \
                mock.patch.object(st.Node, "call", side_effect=http.client.BadStatusLine("x")):
            with self.assertRaises(SystemExit) as stop:
                st.check(cluster, Path(out))
            got = json.loads(Path(out, "check.json").read_text())
        self.assertNotIn(stop.exception.code, (0, None))
        self.assertEqual([p.get("error") for p in got["pcs"].values()], [None, "bad answer", "bad answer"])
        self.assertEqual([e["error"] for e in got["links"]], ["bad answer"] * 3)


class LinkKindTest(unittest.TestCase):
    def test_link_kind_tells_lan_direct_and_relayed(self):
        status = json.dumps({"Peer": {
            "a": {"TailscaleIPs": ["100.100.0.2", "fd7a:115c:a1e0::2"], "CurAddr": "", "Relay": "fra"},
            "b": {"TailscaleIPs": ["100.100.0.3"], "CurAddr": "198.51.100.7:41641", "Relay": "fra"},
            "c": {"TailscaleIPs": ["100.100.0.4"]}}})
        hosts = ("100.100.0.2", "fd7a:115c:a1e0::2", "100.100.0.3", "100.100.0.4", "100.100.0.9", "192.168.1.5",
                 "8.8.8.8", "worker-a", "worker-b", "pc-3", "pc-4")
        names = {"worker-b": "192.168.1.6", "pc-3": "100.100.0.2", "pc-4": "2001:4860:4860::8888 192.168.1.7"}

        def resolve(host, port):
            if host not in names:
                raise socket.gaierror("unknown")
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (a, 0)) for a in names[host].split()]

        with mock.patch.object(sn, "read_tailnet", return_value=status) as ask, \
                mock.patch.dict(sn.TAILNET_SEEN, at=float("-inf")), \
                mock.patch.object(sn.socket, "getaddrinfo", side_effect=resolve):
            kinds = [sn.link_kind(h) for h in hosts]
        self.assertEqual(kinds, [{"kind": "relayed", "region": "fra"}, {"kind": "relayed", "region": "fra"},
                                 {"kind": "direct"}, {"kind": "relayed", "region": None}, None, {"kind": "lan"},
                                 {"kind": "direct"}, None, {"kind": "lan"}, {"kind": "relayed", "region": "fra"},
                                 {"kind": "lan"}])
        ask.assert_called_once()


class StartTest(unittest.TestCase):
    """stage_tune start: a split given by hand, with the agents faked."""

    def shipped(self, t: str, **base) -> tuple[Path, sn.Store]:
        """A run config of shipped_model's files (and `base`) and the Store that answers the agents' /ranges."""
        store = shipped_model(Path(t), 2, 4)
        here = Path(t, "here")
        run = Path(t, "run.json")
        run.write_text(json.dumps({"exe": "/e/strata", **base, "args": [
            "--native", str(here / "m" / SHIPPED["native"]), "--pack", str(here / "pk"),
            "--expert-profile", str(here / "prof.bin"), *base.get("args", [])]}))
        return run, store

    @staticmethod
    def ranges(store: sn.Store, path: str) -> dict:
        """A faked agent's /ranges answer from `store`."""
        return store.ranges(urllib.parse.unquote(path.split("path=", 1)[1]))

    def test_starts_the_worker_and_writes_the_main_config(self):
        """Its lines are the ones it printed before the coverage check, and a leftover apply.json is removed."""
        with tempfile.TemporaryDirectory() as t:
            base, store = self.shipped(t, args=["--max-context", "65536", "--kv", "int8", "--spec", "4",
                                                    "--vision"])
            model = SHIPPED
            cluster = {"tls_dir": t, "nodes": [{"name": "w", "agent": "https://192.0.2.12:7840", "host": "192.0.2.12",
                                                "port": 7841, "model": model}]}
            calls, answer = [], {"ok": True, "seconds": 1}

            def call(node, path, body=None, timeout=900, **kw):
                calls.append((path, body))
                if path.startswith("/ranges"):
                    return self.ranges(store, path)
                return {"ok": True, "host": "w", "gpus": [{"name": "GPU"}]} if path == "/info" else answer

            out = Path(t, "out dir")
            out.mkdir()
            Path(out, "apply.json").write_text("{}")
            with mock.patch.object(st.Node, "call", call), mock.patch.object(st.stage_node, "client_context"), \
                    mock.patch.object(st.stage_node, "tls_dir", return_value=Path(t)), \
                    mock.patch.object(st, "say") as say:
                st.start(cluster, out, "2", str(base))
                self.assertEqual([c.args[0] for c in say.call_args_list], [
                    "w: w, GPU", "w: layers 2-last up in 1 s",
                    f"the workers run; serve {out / 'main.json'} (serve/server.py --engine strata --config ...)",
                    "start the server: " + st.stage_join.command_line([sys.executable, ROOT / "serve" / "server.py",
                                                                        "--engine", "strata", "--config",
                                                                        (out / "main.json").resolve()])
                    + " (once it is up it prints the Pools page's address)"])
                self.assertFalse(Path(out, "apply.json").exists())
                Path(out, "main.json").rename(Path(out, "run.json"))
                st.apply(cluster, Path(out, "run.json"))
                self.assertEqual(say.call_args.args[0],
                                 f"the workers run; serve {out / 'run.json'} (serve/server.py --engine strata --config ...)")
                Path(out, "run.json").rename(Path(out, "main.json"))
                answer = {"ok": False, "error": "node.json names no pack, native, expert_profile"}
                with self.assertRaisesRegex(SystemExit, "by hand"):
                    st.start(cluster, out, "2", str(base))
            started = [b for p, b in calls if p == "/start"]
            self.assertEqual(started[0], {"begin": 2, "port": 7841, "prefill": 2048, "cache": "auto", "model": model,
                                          "extra": ["--max-context", "65536", "--kv", "int8", "--spec", "4",
                                                    "--vision"]})
            cfg = json.loads(Path(out, "main.json").read_text())
            self.assertEqual(cfg["stage_agents"], {"192.0.2.12:7841": "https://192.0.2.12:7840"})
            self.assertNotIn("STRATA_REMOTE_ROWS", cfg["env"])
            self.assertEqual(cfg["env"]["STRATA_REMOTE_TIMING"], "1")
            self.assertEqual((st.arg_value(cfg["args"], "--layer-split"), st.arg_value(cfg["args"], "--remote-stage"),
                              cfg["env"]["STRATA_STAGE_TLS"], cfg["exe"]), ("2", "192.0.2.12:7841", t, "/e/strata"))
            self.assertNotIn("pool", cfg)

    def test_a_member_that_lacks_its_layers_is_not_started(self):
        """Layers 1-3 on a member shipped 2-3: refused before any /start, with the member and layers named; a
        member whose model is its node.json's is said to be unchecked and started."""
        with tempfile.TemporaryDirectory() as t:
            base, store = self.shipped(t)
            cluster = {"tls_dir": t, "nodes": [{"name": "w", "agent": "https://192.0.2.12:7840", "host": "192.0.2.12",
                                                "model": SHIPPED}]}
            calls = []

            def call(node, path, body=None, timeout=900, **kw):
                calls.append(path)
                return self.ranges(store, path) if path.startswith("/ranges") else {"ok": True, "gpus": []}

            with mock.patch.object(st.Node, "call", call), mock.patch.object(st.stage_node, "client_context"), \
                    mock.patch.object(st.stage_node, "tls_dir", return_value=Path(t)), \
                    mock.patch.object(st, "say") as say:
                st.start(cluster, Path(t, "out"), "2", str(base))
                before = {f: Path(t, "out", f).read_text() for f in ("main.json", "nodes.json")}
                calls.clear()
                with self.assertRaises(SystemExit) as e:
                    st.start(cluster, Path(t, "out"), "1", str(base))
                self.assertEqual(str(e.exception), "stage_tune: w not started on layers 1-3: "
                                                   "models/m/m-00001-of-00001.gguf lacks bytes these layers need")
                self.assertNotIn("/start", calls)
                self.assertEqual({f: Path(t, "out", f).read_text() for f in before}, before)
                Path(t, "out", "nodes.json").write_text(before["nodes.json"].replace('"begin": 2', '"begin": 1'))
                with self.assertRaisesRegex(SystemExit, "w not started on layers 1-3"):
                    st.apply(cluster, Path(t, "out"))
                self.assertNotIn("/start", calls)
                del cluster["nodes"][0]["model"]
                st.start(cluster, Path(t, "out"), "1", str(base))
            self.assertIn("w: its model is set in its own node.json, so this PC cannot check that its drive holds "
                          "its layers", [c.args[0] for c in say.call_args_list])
            self.assertEqual(calls[-1], "/start")

    def test_a_model_without_a_pack_starts_on_the_members_cards(self):
        """The main's NemoChonk run config names --native alone: the member gets that model's names, its two cards with
        their cut, and of the main's flags only --kv, in place of its entry's; the entry's settings for Flash Next are
        left out and named; one that lacks its blocks is not started."""
        with tempfile.TemporaryDirectory() as t:
            native = Path(t, "owner--nc", "nc-00001-of-00001.gguf")
            native.parent.mkdir()
            write_gguf(native, tuple(f"blk.{b}.a" for b in range(40)), {"nemochonk.block_count": 40})
            base = Path(t, "run.json")
            base.write_text(json.dumps({"exe": "/e/strata-nemochonk", "args": [
                "--native", str(native), "--kv", "bf16", "--prefill", "1024", "--max-context", "65536"]}))
            cluster = {"tls_dir": t, "nodes": [{"name": "w", "agent": "https://192.0.2.12:7840", "host": "192.0.2.12",
                                                "cards": [0, 1], "cache": 6000,
                                                "extra": ["--kv", "int8", "--spec", "4"]}]}
            info = {"ok": True, "host": "w", "gpus": [self.RTX_3070, self.RTX_3080], "start_split": True,
                    "extra_allow": sn.allowed_flags({}), "seconds": 1}
            calls, held = [], {"ok": True, "size": native.stat().st_size, "recorded": False, "ranges": []}

            def call(node, path, body=None, timeout=900, **kw):
                calls.append((path, body))
                return held if path.startswith("/ranges") else info

            with mock.patch.object(st.Node, "call", call), mock.patch.object(st.stage_node, "client_context"), \
                    mock.patch.object(st.stage_node, "tls_dir", return_value=Path(t)), \
                    mock.patch.object(st, "say") as say:
                st.start(cluster, Path(t, "out"), "23", str(base))
                self.assertEqual(calls[-1], ("/start", {
                    "begin": 23, "port": 7841, "prefill": 1024, "cache": "auto",
                    "extra": ["--max-context", "65536", "--kv", "bf16"],
                    "model": {"dir": "owner--nc", "native": native.name}, "gpu": [0, 1], "split": [29]}))
                self.assertIn("w: saved settings not used for this model: --kv, --spec, \"cache\". They stay saved.",
                              [c.args[0] for c in say.call_args_list])
                self.assertEqual(sn.refused_flags(calls[-1][1]["extra"], sn.NEMOCHONK_ALLOWED), [])
                calls.clear()
                held["size"] = None
                with self.assertRaisesRegex(SystemExit, "w not started on layers 23-39: .* is not there"):
                    st.start(cluster, Path(t, "out"), "23", str(base))
            self.assertNotIn("/start", [path for path, _ in calls])

    def test_a_member_named_with_the_other_models_files_gets_the_mains(self):
        """A member's cluster entry names the model it ran last: a pack's under a NemoChonk main and the other way
        round, or a file of the same name with a pack on one side only, gives the main's own names.  An entry that names
        the main's model keeps its folder and profile, and one that names none gets names only without a pack."""
        packless = {"dir": "owner--nc", "native": "nc-00001-of-00001.gguf"}
        with tempfile.TemporaryDirectory() as t:
            packed, store = self.shipped(t)
            native = Path(t, packless["dir"], packless["native"])
            native.parent.mkdir()
            write_gguf(native, ("blk.0.a", "blk.1.a", "blk.2.a", "blk.3.a"), {"nemochonk.block_count": 4})
            plain = Path(t, "plain.json")
            plain.write_text(json.dumps({"exe": "/e/strata-nemochonk", "args": ["--native", str(native)]}))

            def call(node, path, body=None, timeout=900, **kw):
                return self.ranges(store, path) if path.startswith("/ranges") else {"ok": True, "gpus": []}

            def named(base: Path, model: dict | None) -> tuple[dict, list]:
                node = {"name": "w", "agent": "https://192.0.2.12:7840", "host": "192.0.2.12"}
                return st.prepare({"tls_dir": t, "nodes": [{**node, **({"model": model} if model else {})}]},
                                  Path(t, "out"), "2", str(base))

            with mock.patch.object(st.Node, "call", call), mock.patch.object(st.stage_node, "client_context"), \
                    mock.patch.object(st.stage_node, "tls_dir", return_value=Path(t)), mock.patch.object(st, "say"):
                own = {**SHIPPED, "dir": "here"}
                for base, entry, sent in (
                        (plain, SHIPPED, packless), (packed, packless, SHIPPED),
                        (plain, {**packless, "pack": "pk"}, packless),
                        (packed, {"dir": "m", "native": SHIPPED["native"]}, SHIPPED),
                        (plain, {**packless, "dir": "x"}, {**packless, "dir": "x"}), (packed, own, own),
                        (plain, None, packless), (packed, None, None)):
                    with self.subTest(base=base.name, entry=entry):
                        cfg, reqs = named(base, entry)
                        self.assertEqual(reqs[0].get("model"), sent)
                st.check_held(None, *named(packed, packless))

    def test_names_the_cluster_file_and_the_model_facts_for_the_pool_page(self):
        with tempfile.TemporaryDirectory() as t:
            base = Path(t, "run.json")
            base.write_text(json.dumps({"exe": "/e/strata", "args": ["--native", "m.gguf", "--pack", "p"]}))
            cluster = {"tls_dir": t, "nodes": [{"name": "w", "agent": "https://192.0.2.12:7840", "host": "192.0.2.12"}]}
            sizes = {"session_base_bytes": "1", "session_layer_bytes": "2,2", "kv_host_layer": "3",
                     "vram_keep_main_mib": "4", "vram_keep_node_mib": "5"}
            with mock.patch.object(st.Node, "call", return_value={"ok": True, "gpus": []}), \
                    mock.patch.object(st.stage_node, "client_context"), mock.patch.object(st, "say") as say, \
                    mock.patch.object(st.stage_node, "tls_dir", return_value=Path(t)):
                with mock.patch.object(st, "engine_facts", return_value=sizes) as sized, \
                        mock.patch.object(st, "model_facts", return_value={"layers": 2, "experts": 8}) as read:
                    st.start(cluster, Path(t, "out"), "1", str(base), Path(t, "cluster.json"))
                    cfg = json.loads(Path(t, "out", "main.json").read_text())
                self.assertEqual((sized.call_args.args[1]["args"], read.call_args.args[0]), (cfg["args"], cfg["args"]))
                self.assertEqual(st.arg_value(cfg["args"], "--max-context"), "131072")
                self.assertEqual((cfg["pool"], cfg["pool_cuts"]), (str(Path(t, "cluster.json").resolve()), [1]))
                self.assertEqual(cfg["pool_args"], cfg["args"])
                self.assertEqual(cfg["pool_facts"], {"layers": 2, "experts": 8, "session_base_bytes": "1",
                                                     "session_layer_bytes": "2,2", **st.row_facts(dict(os.environ))})
                self.assertEqual(cfg["pool_node_facts"], {"kv_host_layer": "3"})
                with mock.patch.object(st, "engine_facts") as sized:
                    st.start(cluster, Path(t, "out"), "1", str(Path(t, "out", "main.json")), Path(t, "cluster.json"))
                sized.assert_not_called()
                cfg = json.loads(Path(t, "out", "main.json").read_text())
            self.assertEqual((cfg["pool_facts"], cfg["pool_node_facts"]), ({}, {}))
            self.assertTrue(any("no model facts" in c.args[0] for c in say.call_args_list))

    def two_members(self, t: str, refuse: str | None = None, answer: dict | None = None) -> tuple[list, str | None]:
        """start, then stop, with two faked members (w1 relays to w2), /start of `refuse` answered with `answer`: the
        calls (None between start's and stop's) and start's error."""
        base = Path(t, "run.json")
        base.write_text(json.dumps({"exe": "/e/strata", "args": ["--native", "m.gguf"]}))
        cluster = {"tls_dir": t, "nodes": [{"name": w, "agent": f"https://{w}.example:7840", "host": "192.0.2.12",
                                            "port": 7841} for w in ("w1", "w2")]}
        calls, err = [], None

        def call(node, path, body=None, timeout=900, **kw):
            calls.append((node.name, path, body))
            return answer if path == "/start" and node.name == refuse else \
                {"ok": True, "gpus": []}

        with mock.patch.object(st.Node, "call", call), mock.patch.object(st.stage_node, "client_context"), \
                mock.patch.object(st.stage_node, "tls_dir", return_value=Path(t)), mock.patch.object(st, "say"):
            try:
                st.start(cluster, Path(t, "out"), "20,40", str(base))
            except SystemExit as e:
                err = str(e)
            calls.append(None)
            st.stop(cluster, Path(t, "out"))
        return calls, err

    def test_a_failed_start_stops_the_ports_it_may_have_changed(self):
        """The workers started before it are stopped, and its own port when the answer names it (the agent took the
        port) or no answer came (it may still come up); a refusal without the port leaves that port's old worker."""
        lost = {"ok": False, "error": "https://w1.example:7840: <urlopen error timed out>", "unanswered": True}
        for answer, stopped in (({"ok": False, "error": "no model"}, ["w2"]),
                                ({"ok": False, "port": 7841, "error": "not listening after 600 s"}, ["w2", "w1"]),
                                (lost, ["w2", "w1"])):
            with tempfile.TemporaryDirectory() as t:
                calls, err = self.two_members(t, refuse="w1", answer=answer)
            self.assertTrue(err.startswith(f"w1: {answer['error']!r}\n"), err)
            self.assertTrue(err.endswith("".join(f"\n{w}: the worker on port 7841 stopped" for w in stopped)), err)
            self.assertEqual([c for c in calls[:calls.index(None)] if c[1] == "/stop"],
                             [(w, "/stop", {"port": 7841}) for w in stopped])

    def test_a_refused_first_member_stops_nothing(self):
        """The chain's last member is started first: refused, the pool that served before keeps serving."""
        with tempfile.TemporaryDirectory() as t:
            calls, err = self.two_members(t, refuse="w2", answer={"ok": False, "error": "a relay needs end and next"})
        self.assertTrue(err.startswith("w2: 'a relay needs end and next'"), err)
        self.assertEqual([c for c in calls[:calls.index(None)] if c[1] == "/stop"], [])

    def test_prepare_keeps_a_pool_run_config_whole(self):
        """A pool's main.json as the run config: parking and the saved facts kept, one of each layout flag with the
        new values, "-stages" once, and no pool_facts run."""
        with tempfile.TemporaryDirectory() as t:
            base = Path(t, "main.json")
            base.write_text(json.dumps({"exe": "/e/strata", "model_name": "q-stages", "pool_facts": {"layers": 48},
                                        "args": ["--native", "m.gguf", "--conversation-cache-mib", "2048",
                                                 "--layer-split", "20", "--split-device", "0",
                                                 "--remote-stage", "192.0.2.9:7841", "--layer-split", "24"]}))
            cluster = {"tls_dir": t, "nodes": [{"name": "w", "agent": "https://192.0.2.12:7840", "host": "192.0.2.12",
                                                "fingerprint": "ab" * 32}]}
            with mock.patch.object(st.Node, "call", return_value={"ok": True, "gpus": []}), \
                    mock.patch.object(st.stage_node, "client_context"), mock.patch.object(st, "say"), \
                    mock.patch.object(st.stage_node, "tls_dir", return_value=Path(t)), \
                    mock.patch.object(st.pool_members, "trusted", return_value={"ab" * 32}), \
                    mock.patch.object(st, "pool_facts") as facts:
                cfg, reqs = st.prepare(cluster, Path(t, "out"), "30", str(base), Path(t, "cluster.json"))
            facts.assert_not_called()
            self.assertFalse(Path(t, "out").exists())
        args = cfg["args"]
        self.assertEqual(st.arg_value(args, "--conversation-cache-mib"), "2048")
        self.assertEqual([args.count(f) for f in ("--layer-split", "--split-device", "--remote-stage")], [1, 1, 1])
        self.assertEqual((st.arg_value(args, "--layer-split"), st.arg_value(args, "--remote-stage")),
                         ("30", "192.0.2.12:7841"))
        self.assertEqual((cfg["model_name"], cfg["pool_facts"], cfg["pool_cuts"], cfg["pool_members"]),
                         ("q-stages", {"layers": 48}, [30], ["ab" * 8]))
        self.assertEqual([r["begin"] for r in reqs], [30])

    def test_the_owners_vram_limit_is_the_workers_reserve(self):
        """A node entry's max_vram_mib (the pool owner's limit) starts its worker with --vram-reserve-mib: its card's
        size less the limit; without one the worker gets no reserve."""
        with tempfile.TemporaryDirectory() as t:
            base = Path(t, "main.json")
            base.write_text(json.dumps({"exe": "/e/strata", "args": ["--native", "m.gguf"]}))
            node = {"name": "w", "agent": "https://192.0.2.12:7840", "host": "192.0.2.12", "fingerprint": "ab" * 32}
            for limit, want in ((6144, ["--vram-reserve-mib", "4096"]), (None, [])):
                cluster = {"tls_dir": t, "nodes": [{**node, **({"max_vram_mib": limit} if limit else {})}]}
                with mock.patch.object(st.Node, "call", return_value={"ok": True, "gpus": [{"vram_mib": 10240}]}), \
                        mock.patch.object(st.stage_node, "client_context"), mock.patch.object(st, "say"), \
                        mock.patch.object(st.stage_node, "tls_dir", return_value=Path(t)), \
                        mock.patch.object(st.pool_members, "trusted", return_value={"ab" * 32}):
                    extra = st.prepare(cluster, Path(t, "out"), "30", str(base), Path(t, "cluster.json"))[1][0]["extra"]
                self.assertEqual(extra[-2:] if want else [x for x in extra if x == "--vram-reserve-mib"], want)

    RTX_3070 = {"name": "RTX 3070", "vram_mib": 8192, "sms": 46, "max_clock_mhz": 2100, "cuda": 1}
    RTX_3080 = {"name": "RTX 3080", "vram_mib": 10240, "sms": 68, "max_clock_mhz": 2100, "cuda": 0}

    def prepared(self, t: str, cluster: dict, run: dict, info: dict | None = None) -> tuple[dict, list[dict]]:
        """prepare at cut 30 of a 48-layer model, with run config `run`, the agents answering `info` and this PC's
        cards the main PC's: an RTX 3070 as card 0 and an RTX 3080 as card 1."""
        base, native = Path(t, "main.json"), Path(t, "m.gguf")
        native.write_bytes(b"")
        args = ["--native", str(native), *run.get("args", [])]
        base.write_text(json.dumps({"exe": "/e/strata", **run, "args": args}))
        node = {"name": "w", "agent": "https://192.0.2.12:7840", "host": "192.0.2.12", "fingerprint": "ab" * 32}
        cluster = {"tls_dir": t, **cluster, "nodes": [{**node, **n} for n in cluster.get("nodes", [{}])]}
        with mock.patch.object(st.Node, "call", return_value=info or {"ok": True, "gpus": []}), \
                mock.patch.object(st.stage_node, "client_context"), mock.patch.object(st, "say"), \
                mock.patch.object(st.stage_node, "tls_dir", return_value=Path(t)), \
                mock.patch.object(st.pool_members, "trusted", return_value={"ab" * 32}), \
                mock.patch.object(st, "model_layers", return_value=(48, [1] * 48)), \
                mock.patch.object(st.stage_node, "gpu_info", return_value=[self.RTX_3070, self.RTX_3080]):
            return st.prepare(cluster, Path(t, "out"), "30", str(base), Path(t, "cluster.json"))

    def test_a_member_starts_on_the_cards_the_pool_may_use(self):
        """The owner's "cards" on the node entry, the first CARDS_PER_PC of them, within what its lender lends, go to
        its agent as "gpu", two of them with the cut between them as "split"; without either the request names none;
        with none left, or cards that cannot share layers, it is refused before any start."""
        gpus = [self.RTX_3070, self.RTX_3080]
        with tempfile.TemporaryDirectory() as t:
            with self.assertRaisesRegex(SystemExit, "w cannot run on several cards: its agent is older"):
                self.prepared(t, {"nodes": [{"cards": [0, 1]}]}, {}, {"ok": True, "gpus": gpus})
            for entry, lent, want, split in (({}, None, None, None), ({"cards": [1, 0]}, None, [0, 1], [37]),
                                             ({}, [0], [0], None), ({"cards": [1]}, [1], [1], None),
                                             ({"cards": [0, 1]}, [1], [1], None),
                                             ({"cards": [0]}, [1], "no card", None)):
                info = {"ok": True, "gpus": gpus, "start_split": True, **({"limit": {"cards": lent}} if lent else {})}
                if want == "no card":
                    with self.assertRaisesRegex(SystemExit, "w has no card the pool may use"):
                        self.prepared(t, {"nodes": [entry]}, {}, info)
                    continue
                req = self.prepared(t, {"nodes": [entry]}, {}, info)[1][0]
                self.assertEqual((req.get("gpu"), req.get("split")), (want, split), entry)
            amd = {"ok": True, "gpus": [{"vram_mib": 16384}, {"vram_mib": 16384}], "start_split": True}
            with self.assertRaisesRegex(SystemExit, "w: several graphics cards can share"):
                self.prepared(t, {"nodes": [{"cards": [0, 1]}]}, {}, amd)

    def test_the_main_pc_runs_its_layers_on_both_its_cards(self):
        """The main PC, an RTX 3070 as card 0 and an RTX 3080 as card 1, layers 0-29, the worker from 30: picked both,
        it runs "gpu" [0, 1] with --layer-split 12,30 --split-device 1; picked back to card 1, "gpu" [1] with
        --layer-split 30 --split-device 0.  With no pick the config is as before, one card or two in its "gpu", and
        this PC's cards are not read."""
        def flags(cfg: dict) -> tuple:
            args = cfg["args"]
            return cfg.get("gpu"), st.arg_value(args, "--layer-split"), st.arg_value(args, "--split-device")
        with tempfile.TemporaryDirectory() as t:
            two = self.prepared(t, {"main": {"cards": [1, 0]}}, {"gpu": 1})[0]
            self.assertEqual(flags(two), ([0, 1], "12,30", "1"))
            self.assertEqual(flags(self.prepared(t, {"main": {"cards": [1]}}, {"gpu": [0, 1]})[0]), ([1], "30", "0"))
            with mock.patch.object(st.stage_node, "gpu_info", side_effect=AssertionError("read")):
                one = self.prepared(t, {}, {"gpu": 1})[0]
                both = self.prepared(t, {}, {"gpu": [0, 1]})[0]
            self.assertEqual((flags(one), flags(both)), ((1, "30", "0"), ([0, 1], "30", "0")))

    def test_bf16_rows_it_wrote_go_when_every_member_is_on_the_lan(self):
        """An off-LAN member gets bf16 rows marked as written here; fed back with a LAN member they are dropped,
        while a STRATA_REMOTE_ROWS the person wrote, or changed after, stays."""
        with tempfile.TemporaryDirectory() as t:
            base = Path(t, "main.json")
            cluster = {"tls_dir": t, "nodes": [{"name": "w", "agent": "https://192.0.2.12:7840", "host": "192.0.2.12",
                                                "fingerprint": "ab" * 32}]}
            public = mock.Mock(is_loopback=False, is_private=False, is_link_local=False)
            real = ipaddress.ip_address

            def prepared(config: dict, off_lan: bool) -> dict:
                base.write_text(json.dumps({"exe": "/e/strata", "args": ["--native", "m.gguf"], **config}))
                with mock.patch.object(st.Node, "call", return_value={"ok": True, "gpus": []}), \
                        mock.patch.object(st.stage_node, "client_context"), mock.patch.object(st, "say"), \
                        mock.patch.object(st.stage_node, "tls_dir", return_value=Path(t)), \
                        mock.patch.object(st.pool_members, "trusted", return_value={"ab" * 32}), \
                        mock.patch.object(st.ipaddress, "ip_address",
                                          side_effect=lambda h: public if off_lan else real(h)):
                    return st.prepare(cluster, Path(t, "out"), "30", str(base), Path(t, "cluster.json"))[0]

            far = prepared({}, True)
            self.assertEqual((far["env"]["STRATA_REMOTE_ROWS"], far["pool_rows"]), ("bf16", "bf16"))
            near = prepared(far, False)
            self.assertNotIn("STRATA_REMOTE_ROWS", near["env"])
            self.assertNotIn("pool_rows", near)
            self.assertEqual(prepared({"env": {"STRATA_REMOTE_ROWS": "bf16"}}, False)["env"]["STRATA_REMOTE_ROWS"],
                             "bf16")
            changed = prepared({**far, "env": {**far["env"], "STRATA_REMOTE_ROWS": "fp32"}}, True)
            self.assertEqual(changed["env"]["STRATA_REMOTE_ROWS"], "fp32")
            self.assertNotIn("pool_rows", changed)

    @unittest.skipIf(OPENSSL is None, "no openssl command to make the keys")
    def test_a_member_that_is_not_trusted_is_not_started(self):
        """A serving member whose certificate is not in peers/ (it waits for approval) stops start with one line before
        any agent is asked or anything is written; a member left on standby, or one without a fingerprint, does not."""
        with tempfile.TemporaryDirectory() as t:
            base = Path(t, "run.json")
            base.write_text(json.dumps({"exe": "/e/strata", "args": ["--native", "m.gguf"]}))
            keys = make_keys(Path(t, "keys"), "main")
            pems = [(make_keys(Path(t, n), n) / "cert.pem").read_text() for n in ("pc2", "pc3")]
            (keys / "peers" / "pc2.pem").write_text(pems[0])
            cluster = {"tls_dir": str(keys), "nodes": [
                {"name": n, "fingerprint": sn.fingerprints(pem).pop(), "agent": f"https://{n[:2]}.example:7840",
                 "host": "192.0.2.12"} for n, pem in zip(("Server 2", "PC 3"), pems)]}
            calls = []
            with mock.patch.object(st.Node, "call", lambda node, path, *a, **kw: calls.append(path) or {"ok": True}), \
                    mock.patch.dict("os.environ", {"STRATA_STAGE_TLS": ""}), mock.patch.object(st, "say"):
                with self.assertRaises(SystemExit) as e:
                    st.start(cluster, Path(t, "out"), "20,40", str(base))
                self.assertEqual(str(e.exception), "stage_tune: PC 3 is not trusted by this PC: its certificate is "
                                                   f"not in {keys.resolve() / 'peers'} (a PC that joined waits for "
                                                   "stage_join.py approve)")
                self.assertEqual((calls, Path(t, "out").exists()), ([], False))
                st.start(cluster, Path(t, "out"), "30", str(base), None, "Server 2")
                del cluster["nodes"][1]["fingerprint"]
                st.start(cluster, Path(t, "out"), "20,40", str(base))
            self.assertEqual(calls.count("/start"), 3)

    def test_stop_stops_only_the_ports_start_used(self):
        with tempfile.TemporaryDirectory() as t:
            calls, err = self.two_members(t)
        self.assertIsNone(err)
        self.assertEqual(next(c for c in calls if c[1:2] == ("/start",) and c[0] == "w1")[2]["next"],
                         "192.0.2.12:7841")
        self.assertEqual(calls[calls.index(None) + 1:], [("w1", "/stop", {"port": 7841}),
                                                         ("w2", "/stop", {"port": 7841})])

    def test_the_start_command_line(self):
        """--config and --members in either order; an option given twice, an odd one or a lone flag shows the usage."""
        with tempfile.TemporaryDirectory() as t:
            Path(t, "cluster.json").write_text(json.dumps({"nodes": []}))
            head = ["stage_tune.py", "start", str(Path(t, "cluster.json")), "out", "--layer-split", "30"]
            with mock.patch.object(st, "start") as start:
                for tail in (["--members", "Server 2", "--config", "run.json"],
                             ["--config", "run.json", "--members", "Server 2"]):
                    with mock.patch.object(sys, "argv", head + tail):
                        st.main()
                    self.assertEqual(start.call_args.args[2:], ("30", "run.json", Path(t, "cluster.json"), "Server 2"))
                with mock.patch.object(sys, "argv", head):
                    st.main()
                self.assertEqual(start.call_args.args[3:], (None, Path(t, "cluster.json"), None))
                for tail in (["--members", "a", "--members", "b"], ["--names", "a"], ["--members"]):
                    with mock.patch.object(sys, "argv", head + tail), self.assertRaises(SystemExit) as e:
                        st.main()
                    self.assertEqual(str(e.exception), st.__doc__)
                self.assertEqual(start.call_count, 3)

    def test_a_bad_split_is_refused(self):
        self.assertEqual(st.check_splits("20,40", 2, 48), [20, 40])
        for text, n in (("2x", None), ("40,20", None), ("0", None), ("48", 48), ("20", None)):
            with self.assertRaises(SystemExit, msg=text):
                st.check_splits(text, 2 if text == "20" else len(text.split(",")), n)
        with self.assertRaisesRegex(SystemExit, "1 split\\(s\\) for 2 member\\(s\\), one each; to leave members out, "
                                                "name the ones that serve with --members"):
            st.check_splits("30", 2, 48, False)
        for text, picked in (("30", True), ("20,30,40", False)):
            with self.assertRaises(SystemExit) as e:
                st.check_splits(text, 2, 48, picked)
            self.assertNotIn("--members", str(e.exception))

    def test_members_pick_and_order_the_nodes_that_serve(self):
        """Only the named members are asked, counted, written and started, in the order named, and main.json lists
        their ids; a name no member has, or one given twice, is refused before any agent is asked."""
        with tempfile.TemporaryDirectory() as t:
            base = Path(t, "run.json")
            base.write_text(json.dumps({"exe": "/e/strata", "args": ["--native", "m.gguf"]}))
            cluster = {"tls_dir": t, "nodes": [{"name": w, "fingerprint": fp * 32, "host": f"192.0.2.{i}",
                                                "agent": f"https://{fp}.example:7840", "port": 7841}
                                               for i, (w, fp) in enumerate((("Server 2", "AB"), ("PC 3", "cd")), 12)]}
            calls = []

            def call(node, path, body=None, timeout=900, **kw):
                calls.append((node.name, path))
                return {"ok": True, "gpus": []}

            with mock.patch.object(st.Node, "call", call), mock.patch.object(st.stage_node, "client_context"), \
                    mock.patch.object(st.stage_node, "tls_dir", return_value=Path(t)), mock.patch.object(st, "say"), \
                    mock.patch.object(st.pool_members, "trusted", return_value={"ab" * 32, "cd" * 32}), \
                    mock.patch.object(st, "pool_facts", return_value=({}, {})):
                st.start(cluster, Path(t, "out"), "20,40", str(base), Path(t, "cluster.json"), "PC 3,Server 2")
                self.assertEqual(json.loads(Path(t, "out", "main.json").read_text())["pool_members"],
                                 ["cdcdcdcdcdcdcdcd", "abababababababab"])
                started = json.loads(Path(t, "out", "nodes.json").read_text())
                self.assertEqual([(s["name"], s.get("next")) for s in started],
                                 [("PC 3", "192.0.2.12:7841"), ("Server 2", None)])
                calls.clear()
                st.start(cluster, Path(t, "out"), "30", str(base), Path(t, "cluster.json"), "Server 2")
                cfg = json.loads(Path(t, "out", "main.json").read_text())
                self.assertEqual((cfg["pool_members"], cfg["pool_cuts"]), (["abababababababab"], [30]))
                self.assertEqual(calls, [("Server 2", "/info"), ("Server 2", "/start")])
                del cluster["nodes"][1]["fingerprint"]
                st.start(cluster, Path(t, "out"), "20,40", str(base), Path(t, "cluster.json"), "PC 3,Server 2")
                self.assertEqual(json.loads(Path(t, "out", "main.json").read_text())["pool_members"],
                                 ["abababababababab"])
                calls.clear()
                for names, said in (("Server 2,PC 4", "has no member called PC 4"),
                                    ("PC 3,PC 3", "each member is named once")):
                    with self.assertRaisesRegex(SystemExit, said):
                        st.start(cluster, Path(t, "out"), "20,40", str(base), Path(t, "cluster.json"), names)
                with self.assertRaisesRegex(SystemExit, "--members NAME"):
                    st.start(cluster, Path(t, "out"), "30", str(base), Path(t, "cluster.json"))
            self.assertEqual(calls, [])

    def test_bf16_rows_off_the_lan_unless_set(self):
        names = {"lan.example": "192.0.2.12", "far.example": "192.0.2.13"}

        def getaddrinfo(host, port, *args, **kwargs):
            if host not in names:
                raise socket.gaierror(socket.EAI_NONAME, host)
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (names[host], 0))]

        public = mock.Mock(is_loopback=False, is_private=False, is_link_local=False)
        real = ipaddress.ip_address

        def far_is_public(host):
            return public if host == "192.0.2.13" else real(host)

        with mock.patch.object(st.socket, "getaddrinfo", getaddrinfo):
            self.assertFalse(st.off_lan_rows({}, ["127.0.0.1", "192.0.2.12", "lan.example", "nowhere.example"]))
            with mock.patch.object(st.ipaddress, "ip_address", far_is_public):
                self.assertTrue(st.off_lan_rows({}, ["lan.example", "far.example"]))
                self.assertFalse(st.off_lan_rows({"STRATA_REMOTE_ROWS": ""}, ["far.example"]))
                self.assertFalse(st.off_lan_rows({"STRATA_REMOTE_ROWS_WINDOW": "fp32"}, ["far.example"]))


class PlanFactsTest(unittest.TestCase):
    """stage_tune plan's facts: the model's from the pack, a PC's from its /info, the links' from the hops."""

    def test_model_from_the_pack(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "native_experts.txt").write_text(
                "# strata native experts v4: layer ... (n_expert 4, total 12000; ...)\n"
                "0 18 6 0 1000 1 2 3 s.gguf\n1 18 6 4000 1024 1 2 3 s.gguf\n2 18 6 8096 2000 1 2 3 s.gguf\n")
            args = ["--pack", d, "--native", "m.gguf", "--expert-profile", "/p.bin", "--kv-resident", "32768",
                    "--prefill", "368"]
            with mock.patch.object(pp, "qsa_interval", return_value=2):
                f = pp.model_facts(args)
            self.assertNotIn("layer_kv", pp.model_facts(args[:6]))
        self.assertEqual(f, {"layers": 3, "experts": 4, "profile": "/p.bin", "slot_bytes": "1024,1024,2048",
                             "layer_arena_bytes": "4000,4096,8000", "layer_kv": "0,1,0", "prompt_chunk": 368})

    def test_rows_from_the_env(self):
        bf16 = {"row_bytes": 25608, "prompt_row_bytes": 20480, "drafter_row_bytes": 20480}
        self.assertEqual(pp.row_facts({}), {"drafter_row_bytes": 20480})
        self.assertEqual(pp.row_facts({"STRATA_REMOTE_ROWS": "bf16"}), bf16)
        self.assertEqual(pp.row_facts({"STRATA_REMOTE_ROWS": "bf16", "STRATA_REMOTE_ROWS_WINDOW": ""}), bf16)
        self.assertEqual(pp.row_facts({"STRATA_REMOTE_ROWS_DRAFT": "fp32"}), {})
        self.assertEqual(pp.row_facts({"STRATA_REMOTE_ROWS": "bf16", "STRATA_REMOTE_ROWS_PROMPT": "fp32"}),
                         {"row_bytes": 25608, "drafter_row_bytes": 20480})
        self.assertEqual(pp.row_facts({}, {"prompt_row_bytes": 61440}), {"drafter_row_bytes": 30720})

    def test_pc_from_its_info(self):
        info = {"gpus": [{"cuda": 1, "sms": 46, "max_clock_mhz": 2100, "free_mib": 7900},
                         {"cuda": 0, "sms": 68, "max_clock_mhz": 2100, "free_mib": 9800}],
                "idle": {"free_mib": [7900, 9800], "available_mib": 60000}}
        f = pp.pc_facts("main", info, {"vram_keep_mib": 800, "ram_keep_mib": 6144})
        self.assertEqual(f, {"vram_room": 9000 << 20, "ram_room": (60000 - 6144) << 20, "layer_ms": 0.508})
        self.assertEqual(pp.pc_facts("main", info, {"vram_keep_mib": 800, "ram_keep_mib": 6144, "cards": [0]}),
                         {**f, "vram_room": 7100 << 20, "layer_ms": pp.layer_ms(info["gpus"][0])})
        with mock.patch.object(pp, "say") as say:
            self.assertEqual(pp.pc_facts("main", info, {"ram_keep_mib": 6144}, "800"), f)
        self.assertRegex(say.call_args.args[0], "main: no vram_keep_mib given.*800 MiB.*pessimistic")
        self.assertNotIn("layer_ms", pp.pc_facts("main", info, {"vram_keep_mib": 0, "ram_keep_mib": 0,
                                                                "facts": {"layer_ms": 0.3}}))
        with self.assertRaisesRegex(SystemExit, "no idle memory .* update it"):
            pp.pc_facts("w", {"gpus": info["gpus"]}, {"vram_keep_mib": 0, "ram_keep_mib": 0})
        with self.assertRaisesRegex(SystemExit, "w has no graphics card the pool may use"):
            pp.pc_facts("w", {**info, "limit": {"cards": [5]}}, {"vram_keep_mib": 0, "ram_keep_mib": 0})
        with self.assertRaisesRegex(SystemExit, "w has no graphics card the pool may use"):
            pp.pc_facts("w", info, {"vram_keep_mib": 0, "ram_keep_mib": 0, "cards": []})
        with self.assertRaisesRegex(SystemExit, "no CUDA GPU speed"):
            pp.pc_facts("w", {"gpus": [{"free_mib": 1}], "idle": info["idle"]}, {"vram_keep_mib": 0, "ram_keep_mib": 0})
        with self.assertRaisesRegex(SystemExit, "no ram_keep_mib"):
            pp.pc_facts("w", info, {"vram_keep_mib": 0})

    def test_links_from_the_hops(self):
        hops = [{"from": "main", "to": "a", "up_mb_s": 117.6, "down_mb_s": 112.5, "rtt_ms": [0.5] * 9 + [3.0]},
                {"from": "a", "to": "b", "up_mb_s": 2.5, "down_mb_s": 2.4, "rtt_ms": [30.0, 31.0, 40.0]}]
        f = pp.link_facts(hops)
        self.assertEqual(f["main"], {"up_mbit": 941, "down_mbit": 900, "delay": "a:0.25"})
        self.assertEqual(f["a"], {"down_mbit": 941, "up_mbit": 900, "delay": "b:15.50"})
        self.assertEqual(f["b"], {"down_mbit": 20, "up_mbit": 19})
        with self.assertRaisesRegex(SystemExit, "main -> a: no down_mb_s measured"):
            pp.link_facts([dict(hops[0], down_mb_s=None)])

    def test_the_plan_delay_is_half_the_median_round_trip(self):
        hops = [{"from": "main", "to": "a", "up_mb_s": 1.0, "down_mb_s": 1.0, "rtt_ms": [10.0] * 4 + [50.0]}]
        self.assertEqual(pp.link_facts(hops)["main"]["delay"], "a:5.00")

    def test_sizes_from_the_engine(self):
        cfg = {"args": ["--pack", "/p"], "env": {"STRATA_HC_Q8": "1"}, "cwd": "/srv"}
        out = ("strata: a note\nsession_base_bytes=5\nsession_layer_bytes=1,2\nkv_host_layer=7\n"
               "vram_keep_main_mib=4000\nvram_keep_node_mib=3000\n")
        with mock.patch.object(pp.subprocess, "run", return_value=mock.Mock(returncode=0, stdout=out, stderr="")) as run:
            f = pp.engine_facts("/strata", cfg, {"session_base_bytes"})
            self.assertEqual(f, {"session_base_bytes": "5", "session_layer_bytes": "1,2", "kv_host_layer": "7",
                                 "vram_keep_main_mib": "4000", "vram_keep_node_mib": "3000"})
            self.assertEqual(run.call_args.args[0], ["/strata", "--serve", "--pack", "/p", "--plan-sizes"])
            self.assertEqual(run.call_args.kwargs["env"]["STRATA_HC_Q8"], "1")
            self.assertEqual(run.call_args.kwargs["cwd"], "/srv")
            run.reset_mock()
            known = {"session_base_bytes", "session_layer_bytes", "kv_host_layer", "vram_keep_main_mib",
                     "vram_keep_node_mib"}
            self.assertEqual(pp.engine_facts("/strata", cfg, known), {})
            run.assert_not_called()
        with mock.patch.object(pp.subprocess, "run", return_value=mock.Mock(returncode=2, stdout="", stderr="bad flag")):
            with self.assertRaisesRegex(SystemExit, "--plan-sizes failed (?s:.*)bad flag"):
                pp.engine_facts("/strata", cfg, set())
        with self.assertRaisesRegex(SystemExit, "no-strata --plan-sizes: "):
            pp.engine_facts(str(Path(__file__).with_name("no-strata")), {"args": []}, set())


if __name__ == "__main__":
    unittest.main()
