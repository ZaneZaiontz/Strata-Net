"""Tests for tools/pool_members.py: waiting, approve, refuse, remove, rename, the lock and the recovery after a crash,
with temporary key folders made by the openssl command (skipped without it).

    python -m unittest tools.test_pool_members
"""
from __future__ import annotations

import json
import os
import shutil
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
from test_stage_node import OPENSSL, make_keys  # noqa: E402


class NextNameTest(unittest.TestCase):
    def test_counts_every_pc_and_skips_taken_names(self):
        self.assertEqual(pm.next_name([], []), "PC 2")
        self.assertEqual(pm.next_name([{"name": "Server 2"}, {}], [{"name": "PC 4"}]), "PC 5")
        self.assertEqual(pm.next_name([{"name": "PC 3"}], []), "PC 4")
        self.assertEqual(pm.next_name([{"name": "a"}], [{"name": "PC 4"}]), "PC 5")


class HeldFileTest(unittest.TestCase):
    """The pool's files written or deleted while the server reads them."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.cluster = Path(folder.name) / "cluster.json"
        self.cluster.write_text('{"nodes": []}')

    def test_a_write_waits_for_a_reader(self):
        """Windows refuses the replace while the file is open."""
        reader = open(self.cluster)
        threading.Timer(0.2, reader.close).start()
        self.assertTrue(pm.set_cards(self.cluster, None, [0, 1], "fastest"))
        self.assertEqual(json.loads(self.cluster.read_text())["main"], {"cards": [0, 1], "cards_by": "fastest"})

    def test_a_certificate_is_deleted_once_its_reader_is_done(self):
        """Windows refuses to delete a certificate file while it is open."""
        peers = self.cluster.parent / "peers"
        peers.mkdir()
        file = peers / "b.pem"
        file.write_text("-----BEGIN CERTIFICATE-----\nAAAA\n-----END CERTIFICATE-----\n")
        reader = open(file)
        threading.Timer(0.2, reader.close).start()
        with mock.patch.object(sj, "fingerprint", return_value="b" * 64):
            self.assertEqual(pm.forget(self.cluster, self.cluster.parent, "b" * 64), (True, False))
        self.assertEqual(list(peers.iterdir()), [])


COUNTER = """
import sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import pool_members
cluster = Path(sys.argv[2])
for _ in range(int(sys.argv[3])):
    with pool_members.locked(cluster):
        n = int(cluster.with_name("count").read_text())
        time.sleep(0.02)
        cluster.with_name("count").write_text(str(n + 1))
    time.sleep(0.01)
"""

HOLDER = """
import sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import pool_members
with pool_members.locked(Path(sys.argv[2])):
    print("held", flush=True)
    time.sleep(120)
"""


class LockProcessTest(unittest.TestCase):
    """members.lock between real processes, as the join's listener and the command line are."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cluster = Path(self.tmp.name) / "cluster.json"

    def child(self, code: str, *args: str) -> subprocess.Popen:
        """A Python child running `code`, killed at the end of the test if it still runs."""
        p = subprocess.Popen([sys.executable, "-c", code, str(Path(pm.__file__).parent), str(self.cluster), *args],
                             stdout=subprocess.PIPE, text=True)
        self.addCleanup(p.stdout.close)
        self.addCleanup(p.wait)
        self.addCleanup(p.kill)
        return p

    def test_two_processes_never_hold_it_at_once(self):
        """Each process reads a count, waits and writes it one higher, under the lock: no step is lost."""
        self.cluster.with_name("count").write_text("0")
        kids = [self.child(COUNTER, "15") for _ in range(2)]
        for k in kids:
            self.assertEqual(k.wait(120), 0)
        self.assertEqual(self.cluster.with_name("count").read_text(), "30")

    def test_a_holder_that_dies_lets_the_next_one_in(self):
        holder = self.child(HOLDER)
        self.assertEqual(holder.stdout.readline().strip(), "held")
        done = []
        waiter = threading.Thread(target=lambda: done.append(pm.refuse(self.cluster, "0" * 16)), daemon=True)
        waiter.start()
        time.sleep(0.5)
        self.assertTrue(waiter.is_alive())
        holder.kill()
        holder.wait(30)
        start = time.monotonic()
        waiter.join(30)
        self.assertEqual(done, [(False, pm.NOT_WAITING)])
        self.assertLess(time.monotonic() - start, 10)


@unittest.skipIf(OPENSSL is None, "no openssl command to make the keys")
class MembersTest(unittest.TestCase):
    """A main PC's key folder, two PCs' certificates and a cluster file of its own."""

    @classmethod
    def setUpClass(cls):
        cls.keydir = tempfile.TemporaryDirectory()
        k = Path(cls.keydir.name)
        cls.main_keys = make_keys(k / "main", "main")
        cls.pems = [(make_keys(k / n, n) / "cert.pem").read_text() for n in ("pc2", "pc3")]
        cls.fps = [sj.fingerprint(p) for p in cls.pems]
        cls.ids = [f[:16] for f in cls.fps]

    @classmethod
    def tearDownClass(cls):
        cls.keydir.cleanup()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = Path(shutil.copytree(self.main_keys, Path(self.tmp.name) / "keys"))
        self.cluster = Path(self.tmp.name) / "pool" / "cluster.json"

    def wait(self, i: int = 0) -> tuple[bool, str]:
        return pm.add_waiting(self.cluster, self.d, self.pems[i], f"192.0.2.{12 + i}:7840")

    def state(self) -> tuple[list, list, list, list]:
        """The waiting names, the removed fingerprints, the cluster file's fingerprints and peers/'s."""
        m = pm.load(self.cluster)
        return ([w["name"] for w in m["waiting"]], m["removed"], [pm.node_fp(n) for n in pm.read_nodes(self.cluster)],
                sorted(pm.trusted(self.d)))

    def test_a_known_certificate_does_not_wait(self):
        self.assertEqual(self.wait(), (True, "PC 2"))
        self.assertEqual(self.wait(), (False, "it waits for approval already"))
        self.assertEqual(pm.add_waiting(self.cluster, self.d, (self.d / "cert.pem").read_text(), "192.0.2.9:7840"),
                         (False, "it is this PC's own certificate"))
        shutil.copyfile(self.keydir.name + "/pc3/cert.pem", self.d / "peers" / "hand.pem")
        self.assertEqual(self.wait(1), (False, "its certificate is in peers/ already"))
        (self.d / "peers" / "hand.pem").unlink()
        pm.save(self.cluster, {"v": 1, "waiting": [], "removed": [self.fps[1]]})
        self.assertEqual(self.wait(1), (False, "it was removed from the pool"))
        pm.save(self.cluster, {"v": 1, "waiting": [], "removed": []})
        self.cluster.write_text(json.dumps({"nodes": [{"fingerprint": self.fps[1].upper()}]}))
        self.assertEqual(self.wait(1), (False, "its certificate is in cluster.json already"))

    def test_a_join_again_with_a_value_replaces_the_whole_entry(self):
        """A copy of the PC's certificate joined first from another address and was renamed: the PC's own join again
        leaves nothing of it, also when MAX_WAITING PCs wait, and approve trusts the address of the join whose code the
        owner sees.  A value that is not 32 hex leaves the entry out as any bad one."""
        self.assertEqual(pm.add_waiting(self.cluster, self.d, self.pems[0], "192.0.2.66:7840", "aa" * 16),
                         (True, "PC 2"))
        pm.rename(self.cluster, self.ids[0], "Mine")
        m = pm.load(self.cluster)
        m["waiting"] += [{"fingerprint": f"{i:064x}", "name": f"PC {i + 3}", "agent": "192.0.2.9:7840", "at": 1}
                         for i in range(pm.MAX_WAITING - 1)]
        pm.save(self.cluster, m)
        self.assertEqual(pm.add_waiting(self.cluster, self.d, self.pems[0], "192.0.2.12:7840", "bb" * 16),
                         (True, "PC 34"))
        [w] = [w for w in pm.load(self.cluster)["waiting"] if w["fingerprint"] == self.fps[0]]
        self.assertEqual((w["value"], w["agent"], w["name"], len(pm.load(self.cluster)["waiting"])),
                         ("bb" * 16, "192.0.2.12:7840", "PC 34", pm.MAX_WAITING))
        self.assertFalse(pm.well_formed({**w, "value": "BB" * 16}))
        self.assertTrue(pm.approve(self.cluster, self.d, self.ids[0])[0])
        self.assertEqual(pm.read_nodes(self.cluster)[0]["agent"], "https://192.0.2.12:7840")

    def test_approve_with_a_code_refuses_a_join_again_since(self):
        """The code the owner compared: a join again since then is refused and nothing is written; the code of now
        approves, and "" approves a PC that showed no code."""
        main = sj.fingerprint((self.d / "cert.pem").read_text())
        pm.add_waiting(self.cluster, self.d, self.pems[0], "192.0.2.12:7840", "aa" * 16)
        pm.add_waiting(self.cluster, self.d, self.pems[0], "192.0.2.66:7840", "bb" * 16)
        for seen in (sj.short_code("aa" * 16, self.fps[0], main), ""):
            self.assertEqual(pm.approve(self.cluster, self.d, self.ids[0], seen), (False, pm.CHANGED))
        self.assertEqual(self.state()[2:], ([], []))
        self.assertTrue(pm.approve(self.cluster, self.d, self.ids[0], sj.short_code("bb" * 16, self.fps[0], main))[0])
        self.wait(1)
        self.assertTrue(pm.approve(self.cluster, self.d, self.ids[1], "")[0])

    def test_the_33rd_waiting_pc_is_refused_and_nothing_is_stored(self):
        full = [{"fingerprint": f"{i:064x}", "name": f"PC {i + 2}", "agent": "192.0.2.9:7840", "at": 1}
                for i in range(pm.MAX_WAITING)]
        self.cluster.parent.mkdir()
        pm.save(self.cluster, {"v": 1, "waiting": full, "removed": []})
        before = self.cluster.with_name(pm.MEMBERS).read_bytes()
        self.assertEqual(self.wait(), (False, "32 PCs wait for approval already"))
        self.assertEqual(self.cluster.with_name(pm.MEMBERS).read_bytes(), before)
        pm.save(self.cluster, {"v": 1, "waiting": full[1:], "removed": []})
        self.assertEqual(self.wait()[0], True)

    def test_approve_and_refuse(self):
        """Approve: the cluster entry as a joined PC's, no host name, the certificate in peers/, the waiting entry
        gone.  Refuse: the waiting entry gone, nothing else."""
        self.wait()
        self.wait(1)
        self.assertEqual(pm.approve(self.cluster, self.d, self.ids[0].upper()),
                         (True, "PC 2 approved."))
        cl = json.loads(self.cluster.read_text())
        self.assertEqual(cl, {"tls_dir": str(self.d), "nodes": [
            {"name": "PC 2", "fingerprint": self.fps[0], "agent": "https://192.0.2.12:7840", "host": "192.0.2.12",
             "port": 7841}]})
        self.assertEqual(self.state(), (["PC 3"], [], [self.fps[0]], [self.fps[0]]))
        self.assertEqual(pm.refuse(self.cluster, self.ids[1]), (True, "PC 3 refused: nothing of it is kept here."))
        self.assertEqual(self.state(), ([], [], [self.fps[0]], [self.fps[0]]))
        for done in (pm.approve(self.cluster, self.d, self.ids[1]), pm.refuse(self.cluster, self.ids[0])):
            self.assertEqual(done, (False, pm.NOT_WAITING))

    def test_a_model_is_written_for_an_approved_member_only(self):
        model = {"dir": "owner--Model", "native": "m-00001-of-00002.gguf", "pack": "p1"}
        self.wait()
        self.wait(1)
        pm.approve(self.cluster, self.d, self.ids[0])
        self.assertEqual(pm.set_model(self.cluster, self.d, "http://192.0.2.12:7840/", model),
                         (True, f"PC 2's model is in cluster.json now: {json.dumps(model)}"))
        self.assertEqual(pm.read_nodes(self.cluster)[0]["model"], model)
        self.assertEqual(pm.read_nodes(self.cluster)[0]["host"], "192.0.2.12")
        refused = (False, "no approved member of cluster.json has its agent at https://192.0.2.13:7840")
        self.assertEqual(pm.set_model(self.cluster, self.d, "https://192.0.2.13:7840", model), refused)
        next((self.d / "peers").iterdir()).unlink()
        self.assertFalse(pm.set_model(self.cluster, self.d, "https://192.0.2.12:7840", {})[0])
        self.assertEqual(pm.read_nodes(self.cluster)[0]["model"], model)

    def test_approve_checks_the_stored_certificate_and_the_agent(self):
        self.wait()
        m = pm.load(self.cluster)
        good = m["waiting"][0]["pem"]
        for pem in (self.pems[1], good * 2, good.replace("A", "B", 3), good.replace("\n", "\r\n")):
            m["waiting"][0]["pem"] = pem
            pm.save(self.cluster, m)
            self.assertEqual(pm.approve(self.cluster, self.d, self.ids[0]),
                             (False, "PC 2's stored certificate does not load: refuse it."))
        m["waiting"][0]["pem"] = good
        pm.save(self.cluster, m)
        self.cluster.write_text(json.dumps({"nodes": [{"name": "Server 2", "agent": "http://192.0.2.12:7840/"}]}))
        self.assertEqual(pm.approve(self.cluster, self.d, self.ids[0]),
                         (False, "A member's agent is at 192.0.2.12:7840 already: PC 2 cannot be approved."))
        self.assertEqual(self.state(), (["PC 2"], [], [""], []))

    def test_a_failed_peers_write_leaves_no_cluster_entry(self):
        self.wait()
        with mock.patch.object(sj, "write_cert", side_effect=OSError("disk full")), self.assertRaises(OSError):
            pm.approve(self.cluster, self.d, self.ids[0])
        self.assertFalse(self.cluster.exists())
        self.cluster.write_text('{"nodes": []}')
        with mock.patch.object(sj, "write_cert", side_effect=OSError("disk full")), self.assertRaises(OSError):
            pm.approve(self.cluster, self.d, self.ids[0])
        self.assertEqual(self.cluster.read_text(), '{"nodes": []}')
        self.assertEqual(self.state(), (["PC 2"], [], [], []))

    def test_a_crash_in_approve_is_finished_by_recover(self):
        """Cut off after the cluster entry, or after peers/ too: recover writes what is missing and drops the waiting
        entry, and has nothing to do the second time."""
        for crash in ((sj, "write_cert"), (pm, "save")):
            self.wait()
            with mock.patch.object(*crash, side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
                pm.approve(self.cluster, self.d, self.ids[0])
            self.assertEqual(self.state()[:3], (["PC 2"], [], [self.fps[0]]))
            self.assertEqual(pm.recover(self.cluster, self.d), ["PC 2: its approval was cut off and is finished now"])
            self.assertEqual(self.state(), ([], [], [self.fps[0]], [self.fps[0]]))
            self.assertEqual(pm.recover(self.cluster, self.d), [])
            self.cluster.unlink()
            shutil.rmtree(self.d / "peers")

    def test_remove(self):
        """Refused for this PC, a PC that serves, a bad id and an unknown one; then "removed", the certificate out of
        every file of peers/ (another one in a shared file kept) and the cluster entry gone, and its join refused."""
        self.wait()
        pm.approve(self.cluster, self.d, self.ids[0])
        shared = self.d / "peers" / "shared.pem"
        shared.write_text(self.pems[0] + self.pems[1])
        own = sj.fingerprint((self.d / "cert.pem").read_text())[:16]
        for pc_id, serving, why in ((own, set(), "The main PC cannot be removed."),
                                    (self.ids[0], {self.ids[0]}, "PC 2 serves now. Apply a layout without it first, "
                                                                 "then remove it."),
                                    ("", set(), pm.BAD_ID), (self.ids[1], set(), "No member has this id.")):
            self.assertEqual(pm.remove(self.cluster, self.d, pc_id, serving), (False, why))
        self.assertEqual(self.state(), ([], [], [self.fps[0]], sorted(self.fps)))
        check = self.cluster.parent / "check.json"
        kept = {"a": own, "b": self.ids[1], "at": 1}
        check.write_text(json.dumps({"v": 1, "pcs": {i: {"at": 1, "info": {}} for i in (own, *self.ids)},
                                     "links": [{"a": own, "b": self.ids[0], "at": 1}, kept,
                                               {"a": self.ids[1], "b": self.ids[0], "at": 1}]}))
        ok, said = pm.remove(self.cluster, self.d, self.ids[0], {self.ids[1]})
        self.assertEqual((ok, said.split(":")[0]), (True, "PC 2 removed"))
        self.assertEqual(self.state(), ([], [self.fps[0]], [], [self.fps[1]]))
        self.assertEqual(json.loads(check.read_text()), {"v": 1, "pcs": {i: {"at": 1, "info": {}} for i in
                                                                         (own, self.ids[1])}, "links": [kept]})
        self.assertEqual(sorted(p.name for p in (self.d / "peers").iterdir()), ["shared.pem"])
        self.assertEqual(self.wait(), (False, "it was removed from the pool"))

    def test_a_crash_in_remove_is_finished_by_recover(self):
        """Cut off after "removed", or after peers/ too: recover deletes what is left."""
        real = sj.write_json

        def cluster_write_crashes(path, obj):
            if path == self.cluster:
                raise KeyboardInterrupt
            real(path, obj)

        for crash in (mock.patch.object(pm, "forget", side_effect=KeyboardInterrupt),
                      mock.patch.object(sj, "write_json", cluster_write_crashes)):
            self.wait()
            pm.approve(self.cluster, self.d, self.ids[0])
            with crash, self.assertRaises(KeyboardInterrupt):
                pm.remove(self.cluster, self.d, self.ids[0], set())
            self.assertEqual(self.state()[:3], ([], [self.fps[0]], [self.fps[0]]))
            self.assertEqual(pm.recover(self.cluster, self.d),
                             [f"{self.ids[0]}: its removal was cut off and is finished now"])
            self.assertEqual(self.state(), ([], [self.fps[0]], [], []))
            self.assertEqual(pm.recover(self.cluster, self.d), [])
            pm.save(self.cluster, {"v": 1, "waiting": [], "removed": []})

    def test_rename(self):
        self.wait()
        self.wait(1)
        pm.approve(self.cluster, self.d, self.ids[0])
        for name in ("", " PC", "PC ", "a,b", "x" * 33, "PC\n3"):
            self.assertEqual(pm.rename(self.cluster, self.ids[1], name), (False, pm.NAME_RULE), name)
        self.assertEqual(pm.rename(self.cluster, self.ids[1], "abcdef0123456789"),
                         (False, "A name of 16 hex characters reads as an id: pick another."))
        for name in ("Main PC", "PC 2"):
            self.assertEqual(pm.rename(self.cluster, self.ids[1], name), (False, "That name is taken."))
        self.assertEqual(pm.rename(self.cluster, self.ids[0], "PC 3"), (False, "That name is taken."))
        self.assertEqual(pm.rename(self.cluster, "0" * 16, "x"), (False, "No PC has this id."))
        self.assertEqual(pm.rename(self.cluster, self.ids[0], "Server 2"),
                         (True, "PC 2 is now Server 2. A --members list with the old name stops working."))
        self.assertEqual(pm.rename(self.cluster, self.ids[1], "PC_3.b-x"),
                         (True, "PC 3 is now PC_3.b-x. A --members list with the old name stops working."))
        self.assertEqual([n["name"] for n in pm.read_nodes(self.cluster)], ["Server 2"])
        self.assertEqual(self.state()[0], ["PC_3.b-x"])

    def test_two_writers_wait_for_each_other(self):
        """Two joins at once, each reading the file slowly: both are kept, whichever takes the lock first (so either
        may be "PC 2").  A refuse waits while the lock is held."""
        real = pm.load

        def slow(cluster):
            m = real(cluster)
            time.sleep(0.3)
            return m

        with mock.patch.object(pm, "load", slow):
            joins = [threading.Thread(target=self.wait, args=(i,)) for i in (0, 1)]
            for t in joins:
                t.start()
            for t in joins:
                t.join(30)
        self.assertEqual(sorted(self.state()[0]), ["PC 2", "PC 3"])
        refuse = threading.Thread(target=pm.refuse, args=(self.cluster, self.ids[0]))
        with pm.locked(self.cluster):
            refuse.start()
            time.sleep(0.3)
            self.assertTrue(refuse.is_alive())
        refuse.join(30)
        self.assertEqual([w["fingerprint"] for w in pm.load(self.cluster)["waiting"]], [self.fps[1]])

    def test_a_bad_members_file_is_refused(self):
        self.cluster.parent.mkdir()
        for text in ("[]", '{"v": 2, "waiting": [], "removed": []}', '{"v": 1, "waiting": {}, "removed": []}',
                     '{"v": 1, "waiting": [], "removed": [1]}', "not json"):
            self.cluster.with_name(pm.MEMBERS).write_text(text)
            with self.assertRaises(ValueError, msg=text):
                pm.refuse(self.cluster, self.ids[0])

    def test_a_bad_waiting_entry_is_left_out(self):
        """An entry without a usable fingerprint, name, agent or join time is not listed, approved or refused."""
        self.wait()
        good = pm.load(self.cluster)["waiting"][0]
        bad = [{}, "x", {**good, "at": "noon"}, {**good, "agent": "a b"}, {**good, "agent": 5},
               {**good, "fingerprint": "AB" * 32}, {**good, "name": None}, {**good, "at": True}]
        pm.save(self.cluster, {"v": 1, "waiting": bad + [good], "removed": []})
        self.assertEqual(pm.load(self.cluster)["waiting"], [good])
        del bad[2]["at"]
        pm.save(self.cluster, {"v": 1, "waiting": [bad[2]], "removed": []})
        self.assertEqual(pm.approve(self.cluster, self.d, self.ids[0]), (False, pm.NOT_WAITING))

    @unittest.skipIf(os.name != "nt", "the Windows lock gives up after its wait; flock waits")
    def test_a_lock_that_stays_held_is_one_plain_line(self):
        with mock.patch.object(pm.msvcrt, "locking", side_effect=OSError(36, "Resource deadlock avoided")), \
                self.assertRaisesRegex(TimeoutError, r"members\.lock is held by another stage_join or the server: "
                                                     "try again when it is done$"):
            pm.refuse(self.cluster, self.ids[0])

    def test_a_removed_pc_is_not_approved(self):
        self.wait()
        m = pm.load(self.cluster)
        m["removed"].append(self.fps[0])
        pm.save(self.cluster, m)
        self.assertEqual(pm.approve(self.cluster, self.d, self.ids[0]),
                         (False, "PC 2 was removed from the pool: refuse it."))
        self.assertEqual(self.state(), (["PC 2"], [self.fps[0]], [], []))

    def test_recover_names_a_removed_certificate_found_in_peers(self):
        self.cluster.parent.mkdir()
        pm.save(self.cluster, {"v": 1, "waiting": [], "removed": [self.fps[1]]})
        shutil.copyfile(self.keydir.name + "/pc3/cert.pem", self.d / "peers" / "hand.pem")
        self.assertEqual(pm.recover(self.cluster, self.d),
                         [f"{self.ids[1]}: a removed PC's certificate was found in peers/ and deleted"])
        self.assertEqual(self.state()[3], [])


if __name__ == "__main__":
    unittest.main()
