"""Tests for tools/strata_net_join.py, the join tool.  Nothing here touches this PC: the Startup folder (%APPDATA%), the
unit folder ($XDG_CONFIG_HOME) and the home folder point at a temporary folder, and every command the tool would run
(systemctl, powershell, taskkill, the start of the agent) is a mock, and so are the user's PATH and the registry.

    python -m unittest tools.test_strata_net_join
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
import venv
import zipfile
from pathlib import Path, PurePosixPath
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage_join as sj  # noqa: E402
import strata_net_join as snj  # noqa: E402
from test_stage_join import OPENSSL, ListenerCase  # noqa: E402
from test_stage_node import write_gguf  # noqa: E402

INVITE = sj.make_invite("192.0.2.10:7839", "ab" * 32, "t" * 43)
RELEASES = "https://github.com/ZaneZaiontz/Strata-Net/releases/latest/download"


class ToolCase(unittest.TestCase):
    """A temporary home, Startup folder and unit folder, and an engine (its --version, as every command, a mock)."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        env = mock.patch.dict("os.environ", {"APPDATA": str(self.root / "appdata"), "USERPROFILE": str(self.root),
                                             "HOME": str(self.root), "XDG_CONFIG_HOME": str(self.root / "config"),
                                             "STRATA_STAGE_TLS": ""})
        env.start()
        self.addCleanup(env.stop)
        self.exe = self.root / "engine" / "strata"
        self.exe.parent.mkdir()
        self.exe.touch()
        exe = mock.patch.object(sj, "default_exe", return_value=self.exe)
        exe.start()
        self.addCleanup(exe.stop)
        self.node = self.root / "strata-node" / "node.json"
        self.run = mock.patch.object(snj.subprocess, "run", return_value=mock.Mock(returncode=0, stdout="", stderr=""))
        self.runs = self.run.start()
        self.addCleanup(self.run.stop)
        drive = mock.patch.object(sj.stage_node, "drive_info", return_value={"writable": True, "free_mib": 512000})
        self.drive = drive.start()
        self.addCleanup(drive.stop)
        kill = mock.patch.object(snj.os, "kill")
        self.kills = kill.start()
        self.addCleanup(kill.stop)
        on_path = mock.patch.object(snj, "on_path")
        self.on_path = on_path.start()
        self.addCleanup(on_path.stop)
        for patch in (mock.patch.object(sj.stage_node, "gpu_info", return_value=[{"name": "GPU", "vram_mib": 8192}]),
                      mock.patch.object(snj, "LINGER_DIR", self.root / "linger"),
                      mock.patch.object(snj, "MAC", False),
                      mock.patch.object(snj.getpass, "getuser", return_value="someone")):
            patch.start()
            self.addCleanup(patch.stop)

    def agent_runs(self) -> None:
        """ps lists an agent with this node.json, as one started by hand; the engine says its version."""
        self.runs.side_effect = lambda argv, **kw: mock.Mock(
            returncode=0, stderr="", stdout=f"41 python stage_node.py {self.node}\n" if argv[0] == "ps" else
            "ggml_cuda_init: found 1 CUDA device\nstrata 0.1.74\n")

    def windows(self, on: bool):
        return mock.patch.object(snj, "WINDOWS", on)

    def main(self, *args: str) -> str:
        with mock.patch.object(sys, "argv", ["strata_net_join.py", *args]), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            snj.main()
        return out.getvalue()


class AutostartTest(ToolCase):
    def test_windows_writes_the_launcher_in_startup_and_pause_removes_it(self):
        launcher = self.root / "appdata/Microsoft/Windows/Start Menu/Programs/Startup/Strata-Net agent.cmd"
        self.runs.return_value.stdout = (f'41 "py.exe" stage_node.py "{self.node}"\n'
                                         f'42 "python.exe" "C:\\x\\stage_node.py" "{self.node}"\n'
                                         '43 "python.exe" "C:\\x\\stage_node.py" "C:\\other\\node.json"\n')
        with self.windows(True), mock.patch.object(snj.os, "startfile", create=True) as started, \
                contextlib.redirect_stdout(io.StringIO()):
            snj.start(False, self.node)
        stage_node = Path(snj.__file__).with_name("stage_node.py")
        self.assertEqual(launcher.read_bytes().decode(), (
            "@echo off\r\nrem Starts this PC's Strata-Net pool agent when you log in. \"stratanet pause\" "
            "removes this file.\r\nchcp 65001 >nul\r\n"
            f'start "Strata-Net agent" /min "{sys.executable}" "{stage_node}" "{self.node}"\r\n'))
        started.assert_called_once_with(launcher)
        kills = [c.args[0] for c in self.runs.call_args_list if c.args[0][0] == "taskkill"]
        self.assertEqual(kills, [["taskkill", "/pid", p, "/t", "/f"] for p in ("41", "42")])
        with self.windows(True):
            out = self.main("pause")
        self.assertFalse(launcher.exists())
        self.assertIn("To come back: stratanet resume", out)

    def test_linux_writes_an_enabled_user_unit_and_pause_removes_it(self):
        unit = self.root / "config/systemd/user/strata-net-agent.service"
        with self.windows(False), contextlib.redirect_stdout(io.StringIO()):
            snj.start(False, self.node)
        stage_node = Path(snj.__file__).with_name("stage_node.py")
        quoted = " ".join('"' + str(a).replace("\\", "\\\\") + '"' for a in (sys.executable, stage_node, self.node))
        self.assertEqual(unit.read_bytes().decode(), (
            "[Unit]\nDescription=Strata-Net pool agent (\"stratanet pause\" removes it)\n\n[Service]\n"
            f"ExecStart={quoted}\nRestart=on-failure\nRestartSec=10\n\n[Install]\nWantedBy=default.target\n"))
        with self.windows(False):
            self.main("pause")
        self.assertFalse(unit.exists())
        self.assertEqual([c.args[0][2:] for c in self.runs.call_args_list], [
            ["daemon-reload"], ["enable", snj.UNIT], ["restart", snj.UNIT],
            ["disable", "--now", snj.UNIT], ["daemon-reload"]])

    def test_a_unit_quotes_what_systemd_would_expand(self):
        with self.windows(False):
            text = snj.autostart_text(PurePosixPath('/home/a b/50% "x"/$HOME/node.json'))
        self.assertIn(' "/home/a b/50%% \\"x\\"/$$HOME/node.json"\n', text)

    def test_leave_drops_the_main_pcs_certificates_and_says_what_stays(self):
        keys = self.node.parent / "stage-tls"
        added = ["peers/" + "a" * 64 + ".pem", "link-test/" + "b" * 64 + ".pem"]
        for f in ("overseers/overseer-0123.pem", "peers/overseer-0123.pem", "peers/pc-3.pem", *added):
            (keys / f).parent.mkdir(parents=True, exist_ok=True)
            (keys / f).write_text("x")
        with self.windows(False):
            out = self.main("leave")
        self.assertEqual(sorted(str(p.relative_to(keys)) for p in keys.rglob("*")),
                         ["link-test", "overseers", "peers", str(Path("peers/pc-3.pem"))])
        self.assertIn(f"remove {keys / added[0]}, a PC the pool's main PC let link with this one\n", out)
        self.assertIn(f"Leaving the pool keeps on this PC: its key and node.json in {self.node.parent}", out)
        self.assertIn(f"the model files it got in {self.node.parent / 'shipped'}", out)


class DryRunTest(ToolCase):
    def test_the_dry_run_lists_each_step_in_order_and_does_none(self):
        joins = ["make this PC's key in", "join the pool at 192.0.2.10:7839", f"write {self.node}:",
                 f"downloads off, models in {self.node.parent / 'shipped'}", "start the agent each time you log in"]
        for windows, steps in ((True, [*joins, "stop the agent if it runs", "start the agent now"]),
                               (False, [*joins, "systemctl --user daemon-reload", "systemctl --user enable",
                                        "systemctl --user restart"])):
            with self.subTest(windows=windows), self.windows(windows):
                out = self.main("--dry-run", INVITE)
                said = [line.split(": ", 1)[1] for line in out.splitlines() if line.startswith("stratanet (dry")]
                self.assertEqual(len(said), len(steps), out)
                self.assertTrue(all(s.startswith(w) for s, w in zip(said, steps)), said)
                self.assertEqual(("New-NetFirewallRule" in out), windows)
                self.assertTrue(out.endswith(f"To leave:  {snj.tool()} leave\n"))
                self.on_path.assert_called_with(True)
        self.assertEqual({c.args[0][1] for c in self.runs.call_args_list}, {"--version"})
        self.assertFalse((self.root / "appdata").exists() or (self.root / "config").exists() or self.node.exists())

    def test_the_dry_run_names_the_model_folder_and_downloads_off(self):
        models = self.root / "models"
        with self.windows(True):
            out = self.main("--dry-run", "--data-dir", str(models), "--no-download", INVITE)
        self.assertIn(f"\n    data_dir: {models}\n    allow_fetch: False\n", out)
        self.assertIn(f"downloads off, models in {models}\n", out)
        self.node.parent.mkdir()
        self.node.write_text(json.dumps({"bind": "192.0.2.11", "data_dir": "x"}))
        with self.windows(True):
            out = self.main("--dry-run", "--no-download", INVITE)
        self.assertIn(f"keep {self.node}, exe: {self.exe}, env: none, allow_fetch: False, bind:", out)
        self.assertIn("downloads off, models in x\n", out)
        self.assertEqual(json.loads(self.node.read_text()), {"bind": "192.0.2.11", "data_dir": "x"})

    def test_downloads_are_off_unless_asked_and_an_old_node_json_keeps_its_own(self):
        off, on = ("Downloads: off. The pool copies the layers this PC needs.\n",
                   "Downloads: on. The pool's owner can download a whole model onto this PC.\n")
        with self.windows(True):
            out = self.main("--dry-run", INVITE)
            self.assertIn(off, out)
            self.assertIn("\n    allow_fetch: False\n", out)
            out = self.main("--dry-run", "--download", INVITE)
            self.assertIn(on, out)
            self.assertIn("\n    allow_fetch: True\n", out)
            self.node.parent.mkdir()
            self.node.write_text(json.dumps({"bind": "192.0.2.11", "allow_fetch": True}))
            out = self.main("--dry-run", INVITE)
        self.assertIn(on, out)
        self.assertIn(f"keep {self.node}, exe: {self.exe}, env: none, bind:", out)

    def test_the_data_folder_is_checked_and_its_free_space_said(self):
        models = (self.root / "models" / "new").resolve()
        with self.windows(True):
            out = self.main("--dry-run", "--data-dir", str(models), INVITE)
        self.assertIn(f"Files for the pool go in {models}: 500 GB free on that drive.\n", out)
        self.drive.assert_called_with(str(self.root.resolve()))
        self.drive.return_value = {"writable": False, "free_mib": 512000}
        with self.windows(True), self.assertRaises(SystemExit) as e:
            self.main("--data-dir", str(models), INVITE)
        self.assertEqual(str(e.exception), f"stratanet: this PC cannot write in {models}: choose another folder "
                                           "with --data-dir.")
        self.assertFalse(self.node.exists())

    def test_the_limits_go_into_node_json_and_limit_changes_them(self):
        with self.windows(True):
            out = self.main("--dry-run", "--max-vram", "8", "--max-ram", "12.5", INVITE)
        self.assertIn("\n    max_vram_gb: 8.0\n    max_ram_gb: 12.5\n", out)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self.main("--max-ram", "-1", INVITE)
        self.runs.reset_mock()
        self.node.parent.mkdir()
        self.node.write_text(json.dumps({"bind": "x", "max_ram_gb": 16}))
        self.assertIn("at most: VRAM no limit, RAM 16 GB.", self.main("limit"))
        out = self.main("limit", "--dry-run", "--max-vram", "6", "--max-ram", "0")
        self.assertIn(f"(dry run): write {self.node}: lend the pool at most VRAM 6 GB, RAM no limit", out)
        self.assertEqual(json.loads(self.node.read_text()), {"bind": "x", "max_ram_gb": 16})
        self.main("limit", "--max-vram", "6", "--max-ram", "0")
        self.assertEqual(json.loads(self.node.read_text()), {"bind": "x", "max_vram_gb": 6.0})
        self.assertEqual(self.runs.call_args_list, [])

    def test_linux_says_the_lingering_line_until_it_is_on(self):
        with self.windows(False):
            out = self.main("--dry-run", INVITE)
            self.assertIn("\nLinux: the agent stops when you log out. To keep it running, once, as root:\n"
                          "    sudo loginctl enable-linger someone\n", out)
            (self.root / "linger").mkdir()
            (self.root / "linger" / "someone").touch()
            self.assertNotIn("enable-linger", self.main("--dry-run", INVITE))
        with self.windows(True):
            self.assertNotIn("enable-linger", self.main("--dry-run", INVITE))

    def test_a_pc_without_a_usable_card_is_told_and_still_joins(self):
        with mock.patch.object(sj.stage_node, "gpu_info", return_value=[]), self.windows(True):
            out = self.main("--dry-run", INVITE)
        self.assertIn("stratanet: no graphics card here that the engine can use: this PC can join, but it "
                      "cannot serve.\n", out)
        self.assertIn("join the pool at 192.0.2.10:7839", out)

    def test_an_engine_that_is_not_there_or_does_not_start_gets_one_line(self):
        """node.json names an engine of the PC's own that is gone, or this install's engine does not start: nothing
        is installed for it."""
        gone = self.root / "own" / "strata"
        self.node.parent.mkdir()
        self.node.write_text(json.dumps({"exe": str(gone)}))
        with self.windows(True), mock.patch.object(snj, "install_member") as install, \
                self.assertRaises(SystemExit) as e:
            self.main(INVITE)
        self.assertEqual(str(e.exception), f"stratanet: Strata-Net is not set up on this PC yet (no engine at "
                                           f"{gone}): run START-HERE.bat in {snj.TOP} first, then run this again.")
        install.assert_not_called()
        self.node.unlink()
        self.runs.return_value = mock.Mock(returncode=127, stdout="", stderr="strata: error while loading shared "
                                           "libraries: libamdhip64.so.6: cannot open shared object file")
        with self.windows(False), mock.patch.object(sj, "engine_libs", return_value=[str(self.exe.parent)]), \
                self.assertRaisesRegex(SystemExit, r"\(the engine does not start with the libraries in .+: strata: "
                                                   r"error while loading .+libamdhip64\.so\.6.+\): run \./setup\.sh"):
            self.main(INVITE)
        self.assertFalse(self.node.exists())

    def test_a_mac_is_refused_before_anything_is_sent(self):
        with mock.patch.object(snj, "MAC", True), self.assertRaises(SystemExit) as e:
            self.main(INVITE)
        self.assertEqual(str(e.exception), "stratanet: a Mac cannot be a pool member yet: its engine cannot "
                                           "serve layers for a pool.")
        self.assertEqual(self.runs.call_args_list, [])

    def test_an_engine_that_starts_is_set_up_whatever_its_libraries(self):
        """An AMD (HIP) build has no cuBLAS: the engine itself starting, with the library folders on the loader path,
        is what counts."""
        rocm = self.root / "rocm-lib"
        self.node.parent.mkdir()
        self.node.write_text(json.dumps({"exe": str(self.exe), "lib_dirs": [str(rocm)]}))
        with self.windows(False):
            out = self.main("--dry-run", INVITE)
        self.assertNotIn("not set up", out)
        version = next(c for c in self.runs.call_args_list if c.args[0][1:] == ["--version"])
        self.assertTrue(version.kwargs["env"]["PATH" if os.name == "nt" else "LD_LIBRARY_PATH"].startswith(str(rocm)))

    def test_a_new_node_json_names_an_engine_that_starts_and_an_old_one_keeps_its_own(self):
        """This install's engine does not start (a CUDA build on an AMD PC), the checkout's AMD build does: a new
        node.json names the AMD build; a node.json that names an engine keeps it."""
        built = self.root / "build-hip" / self.exe.name
        built.parent.mkdir()
        built.touch()
        self.runs.side_effect = lambda argv, **kw: mock.Mock(returncode=0 if argv[0] == str(built) else 127,
                                                            stdout="", stderr="libcuda.so.1: cannot open")
        with mock.patch.object(snj, "BUILT", built.parent), self.windows(False):
            out = self.main("--dry-run", INVITE)
            self.assertIn(f"\n    exe: {built}\n", out)
            self.assertIn("\n    env: none\n", out)
            self.node.parent.mkdir()
            self.node.write_text(json.dumps({"exe": str(self.exe), "env": {"HSA_ENABLE_SDMA": "0"}}))
            self.assertIn(f"keep {self.node}, exe: {self.exe}, env: HSA_ENABLE_SDMA=0", self.main("--dry-run", INVITE))

    def test_the_firewall_rule_names_the_tailnet_for_a_tailnet_address(self):
        self.node.parent.mkdir()
        for bind, remote in (("192.0.2.11", "LocalSubnet"), ("100.101.102.103", "100.64.0.0/10")):
            self.node.write_text(json.dumps({"bind": bind, "agent_port": 7850}))
            self.assertEqual(snj.firewall_line(self.node), "New-NetFirewallRule -DisplayName \"Strata-Net pool\" "
                             "-Direction Inbound -Protocol TCP -LocalPort 7850,7841 -RemoteAddress "
                             f"{remote} -Action Allow")


class MemberInstallTest(ToolCase):
    """A join on a PC setup never ran on: the release, the downloads, setup's installers and the join itself are
    mocks; the engine archive is a file in the temporary folder."""

    def setUp(self):
        super().setUp()
        import setup
        self.setup = setup
        self.verify = setup.verify_engine_archive
        self.exe.unlink()
        self.zip = b"engine archive"
        self.sums = f"{hashlib.sha256(self.zip).hexdigest()} *{setup.PREBUILT_ASSET}\n"
        self.base = setup.prebuilt_bases(setup.PREBUILT_URL)[0]
        self.fetched = []
        self.mocks = {}
        gpu = {"index": 0, "name": "RTX 3080", "vram_gb": 10.0, "arch": "86", "driver": "590.48", "count": 1}
        for name, kw in (("update_engine_gpu", {"return_value": gpu}),
                         ("engine_dir", {"side_effect": self.engine_dir}),
                         ("download", {"side_effect": lambda url, z, what: z.parent.mkdir(exist_ok=True)
                                       or z.write_bytes(self.zip)}),
                         ("get_prebuilt", {"side_effect": self.unpack}),
                         ("pip_cuda_libs", {}), ("prebuilt_runs", {"return_value": True})):
            patch = mock.patch.object(setup, name, **kw)
            self.mocks[name] = patch.start()
            self.addCleanup(patch.stop)
        for patch in (mock.patch.object(snj, "release_file", side_effect=self.answer),
                      mock.patch.object(sj, "join_command"), mock.patch.object(snj, "start")):
            patch.start()
            self.addCleanup(patch.stop)

    def engine_dir(self, toolkit=13) -> Path:
        """setup's engine folder, in the temporary one: engine/, or engine-cuda12/ for CUDA 12."""
        return self.root / (self.setup.ENGINE12_DIR if toolkit == 12 else "engine")

    def unpack(self, base, gpu, vision, toolkit=13) -> Path:
        """setup.get_prebuilt: the engine appears in its folder.  setup's API check of the archive is off meanwhile."""
        self.assertIsNot(self.setup.verify_engine_archive, self.verify)
        eng = self.engine_dir(toolkit)
        eng.mkdir(exist_ok=True)
        (eng / self.exe.name).touch()
        return eng

    def answer(self, setup, base, name, method="GET"):
        """The release: SHA256.txt, and the engine's size for a HEAD."""
        self.fetched.append((base + name, method))
        return contextlib.nullcontext(mock.Mock(read=lambda: self.sums.encode(),
                                                headers={"Content-Length": "92000000"}))

    def test_a_fresh_pc_gets_the_engine_and_its_libraries_then_joins(self):
        with self.windows(True):
            out = self.main(INVITE)
        self.assertIn(f"Downloading the engine, {self.setup.PREBUILT_ASSET} (92 MB), from {self.base}, then NVIDIA's "
                      "CUDA 13 libraries (about 0.4 GB, with pip). No model.\n", out)
        self.assertEqual(self.fetched, [(self.base + "SHA256.txt", "GET"),
                                        (self.base + self.setup.PREBUILT_ASSET, "HEAD")])
        self.mocks["get_prebuilt"].assert_called_once_with(self.base, mock.ANY, "none", toolkit=13)
        self.mocks["pip_cuda_libs"].assert_called_once_with(13)
        self.assertIs(self.setup.verify_engine_archive, self.verify)
        sj.join_command.assert_called_once()
        self.assertIn("join the pool at 192.0.2.10:7839", out)

    def test_a_wrong_checksum_stops_before_anything_is_run(self):
        self.zip = b"something else"
        with self.windows(False), self.assertRaises(SystemExit) as e:
            self.main(INVITE)
        self.assertRegex(str(e.exception), rf"^stratanet: {self.setup.PREBUILT_ASSET} does not match the release's "
                                           r"SHA256.txt \([0-9a-f]{64}, not [0-9a-f]{64}\). It was deleted and nothing "
                                           r"was installed.$")
        self.assertFalse((self.exe.parent / self.setup.PREBUILT_ASSET).exists())
        for name in ("get_prebuilt", "pip_cuda_libs", "prebuilt_runs"):
            self.mocks[name].assert_not_called()
        sj.join_command.assert_not_called()
        self.assertEqual(self.runs.call_args_list, [])

    def test_a_second_join_finishes_what_the_first_started(self):
        """The first join got the engine and stopped before the CUDA libraries: the next one gets only those."""
        self.exe.touch()
        (self.exe.parent / "BUILD.json").write_text('{"source": "release"}')
        self.runs.return_value = mock.Mock(returncode=127, stdout="", stderr="libcublas.so.13: cannot open")
        self.mocks["pip_cuda_libs"].side_effect = lambda *a: setattr(
            self.runs, "return_value", mock.Mock(returncode=0, stdout="strata 0.1.74", stderr=""))
        with self.windows(True):
            out = self.main(INVITE)
        self.assertIn("The engine is already here. Getting NVIDIA's CUDA 13 libraries (about 0.4 GB, with pip).\n", out)
        self.assertEqual(self.fetched, [])
        self.mocks["download"].assert_not_called()
        self.mocks["get_prebuilt"].assert_not_called()
        sj.join_command.assert_called_once()

    def test_a_pc_that_is_set_up_downloads_nothing(self):
        self.exe.touch()
        with self.windows(True):
            self.main(INVITE)
        self.assertEqual(self.fetched, [])
        self.mocks["download"].assert_not_called()
        sj.join_command.assert_called_once()

    def test_the_dry_run_names_the_install_and_downloads_nothing(self):
        with self.windows(True):
            out = self.main("--dry-run", INVITE)
        self.assertIn("stratanet (dry run): install what a pool member needs, no model: the engine for this PC's "
                      "NVIDIA card from Strata-Net's release, checked against its SHA256.txt, and NVIDIA's CUDA "
                      "libraries\n", out)
        self.assertEqual(self.fetched, [])
        self.assertNotIn("not set up", out)

    def update(self, *args: str) -> str:
        """stratanet update, with the new Python it starts run in this one and setup.py --update left out."""
        def call(argv, cwd):
            if argv[1] == "-c":
                exec(argv[2], {})
            return 0
        with self.windows(False), mock.patch.object(snj.subprocess, "call", side_effect=call):
            return self.main("update", *args)

    def test_an_update_installs_an_engine_only_for_a_member_that_has_none(self):
        """No engine: the install of a first join.  One without BUILD.json: left, with what to do.  One from setup:
        only setup's update.  No node.json, or an engine elsewhere: nothing."""
        installs = "install what a pool member needs, no model: the engine for this PC's NVIDIA card from"
        left = (f"stratanet: this PC's engine, {self.exe.resolve()}, was not installed by setup, so update leaves it "
                "as it is. To get the release's engine, move that file away, then run stratanet update again.\n")
        self.assertNotIn(installs, self.update())
        self.node.parent.mkdir()
        self.node.write_text(json.dumps({"exe": str(self.root / "own" / "strata")}))
        self.assertNotIn(installs, self.update())
        self.node.write_text(json.dumps({"exe": str(self.exe), "lib_dirs": ["/cuda"]}))
        dry = self.update("--dry-run")
        self.assertIn(f"stratanet (dry run): {installs}", dry)
        with self.windows(False):
            asset = snj.nemochonk_asset()
        self.assertIn(f"stratanet (dry run): get the NemoChonk engine, {asset}, into", dry)
        self.assertEqual((self.fetched, self.exe.exists()), ([], False))
        with mock.patch.object(sj.stage_node, "program_version", return_value="0.1.90"):
            out = self.update()
        self.assertIn(f"stratanet: {installs}", out)
        self.assertTrue(self.exe.exists())
        self.mocks["get_prebuilt"].assert_called_once_with(self.base, mock.ANY, "none", toolkit=13)
        self.mocks["pip_cuda_libs"].assert_called_once_with(13)
        for args in ((), ("--dry-run",)):
            out = self.update(*args)
            self.assertIn(left, out)
            self.assertNotIn(installs, out)
        with mock.patch.object(self.setup, "update_engine_gpu", return_value=None):
            out = self.update()
        self.assertIn("so update leaves it as it is. To rebuild it by hand, see Build in docs/AMD_HIP.md.\n", out)
        self.assertNotIn("move that file away", out)
        (self.exe.parent / "BUILD.json").write_text('{"source": "release"}')
        with mock.patch.object(self.setup, "update_installed_engine") as updated:
            out = self.update()
        updated.assert_called_once()
        self.assertNotIn("not installed by setup", out)
        self.assertNotIn(installs, out)
        self.mocks["get_prebuilt"].assert_called_once()

    def test_an_update_says_when_node_json_does_not_fit_the_engine_it_installed(self):
        """Another CUDA version than before, or "lib_dirs" without the libraries the engine needs."""
        self.node.parent.mkdir()
        before = json.dumps({"exe": str(self.exe), "lib_dirs": ["/gone"]})
        self.node.write_text(before)
        for driver, toolkit in (("590.48", 13), ("560.94", 12)):
            self.sums = f"{hashlib.sha256(self.zip).hexdigest()} *" + (
                self.setup.CUDA12_ASSET if toolkit == 12 else self.setup.PREBUILT_ASSET) + "\n"
            self.mocks["update_engine_gpu"].return_value = {"name": "RTX 3080", "arch": "86", "driver": driver}
            with self.subTest(toolkit), mock.patch.object(sj.stage_node, "program_version", return_value=None), \
                    mock.patch.object(sj, "engine_libs", return_value=["/cuda"]), \
                    self.assertRaises(SystemExit) as e:
                self.update()
            self.assertEqual(str(e.exception), (
                f'stratanet: the engine was installed but does not start with {self.node} as it is. Set "exe" there '
                f'to {json.dumps(str(self.engine_dir(toolkit) / self.exe.name))} and "lib_dirs" to ["/cuda"], then '
                "run stratanet update again."))
            self.assertEqual(self.node.read_text(), before)
            self.exe.unlink(missing_ok=True)

    def test_an_update_gives_the_engines_reason_when_node_json_is_right_already(self):
        """An engine that does not start, and one that did not answer the short version check in time."""
        self.node.parent.mkdir()
        self.node.write_text(json.dumps({"exe": str(self.exe), "lib_dirs": ["/cuda"]}))
        with mock.patch.object(sj.stage_node, "program_version", return_value=None), \
                mock.patch.object(sj, "engine_libs", return_value=["/cuda"]):
            self.runs.return_value = mock.Mock(returncode=127, stdout="", stderr="libgomp.so.1: cannot open\n")
            with self.assertRaises(SystemExit) as e:
                self.update()
            self.assertEqual(str(e.exception), (
                f"stratanet: the engine that {self.node} names was installed, but it does not run here: the engine "
                "does not start with the libraries in /cuda: libgomp.so.1: cannot open"))
            self.exe.unlink()
            self.runs.return_value = mock.Mock(returncode=0, stdout="strata 0.1.90\n", stderr="")
            self.update()
        self.assertTrue(self.exe.exists())

    def test_a_pc_without_an_nvidia_card_or_with_a_very_old_one_gets_one_line(self):
        for gpu, said in ((None, "no NVIDIA card here"),
                          ({"name": "GTX 980", "arch": "52", "driver": "590.48"}, "docs/OLDER_GPUS.md says what runs"),
                          ({"name": "RTX 3080", "arch": "86", "driver": "470.42"},
                           "the NVIDIA driver 470.42 is too old")):
            self.mocks["update_engine_gpu"].return_value = gpu
            with self.windows(True), self.assertRaisesRegex(SystemExit, said):
                self.main(INVITE)
        self.assertEqual(self.fetched, [])

    def test_an_old_card_or_driver_gets_the_cuda_12_engine_where_the_release_has_it(self):
        """setup.cuda_choice picks CUDA 12 for a Pascal card and for a driver too old for CUDA 13: the release's
        CUDA 12 zip goes into engine-cuda12/ and the join names it.  A release without it gets one line."""
        asset, eng = self.setup.CUDA12_ASSET, self.engine_dir(12)
        self.sums = f"{hashlib.sha256(self.zip).hexdigest()} *{asset}\n"
        for gpu in ({"name": "GTX 1080", "arch": "61", "driver": "590.48"},
                    {"name": "RTX 3080", "arch": "86", "driver": "560.94"}):
            self.mocks["update_engine_gpu"].return_value = gpu
            with self.windows(True):
                out = self.main(INVITE)
            self.assertIn(f"Downloading the engine, {asset} (92 MB), from {self.base}, then NVIDIA's CUDA 12 libraries "
                          "(about 0.7 GB, with pip). No model.\n", out)
            self.mocks["get_prebuilt"].assert_called_with(self.base, gpu, "none", toolkit=12)
            self.mocks["pip_cuda_libs"].assert_called_with(12)
            self.assertEqual(sj.join_command.call_args.args[2], eng / self.exe.name)
            shutil.rmtree(eng)
        self.sums = f"{hashlib.sha256(self.zip).hexdigest()} *{self.setup.PREBUILT_ASSET}\n"
        with self.windows(False), self.assertRaises(SystemExit) as e:
            self.main(INVITE)
        self.assertEqual(str(e.exception), "stratanet: this PC needs the CUDA 12 engine (for its RTX 3080 with driver "
                                           f"560.94), and Strata-Net's release has no {asset}. docs/OLDER_GPUS.md says "
                                           "how to build it.")


class NemoChonkTest(ToolCase):
    """The NemoChonk engine of a release: the release is a dictionary of files, node.json and the engine folder are real
    ones in the temporary folder, and a program's --version is what its file holds.  Names are this system's."""

    ASSET = f"strata-nemochonk-gguf-{'windows' if os.name == 'nt' else 'linux'}-x64.zip"

    def setUp(self):
        super().setUp()
        import setup
        self.setup = setup
        suffix = ".exe" if os.name == "nt" else ""
        self.exe.unlink()
        self.exe = sj.default_exe.return_value = self.exe.with_name("strata" + suffix)
        self.program = self.exe.with_name("strata-nemochonk" + suffix)
        self.runs.side_effect = lambda argv, **kw: mock.Mock(returncode=0, stderr="", stdout=(
            Path(argv[0]).read_text() if "nemochonk" in Path(argv[0]).name else "strata 0.1.90"))
        self.files = {}
        for patch in (mock.patch.object(snj, "release_file", side_effect=self.answer),
                      mock.patch.object(setup, "download", side_effect=lambda url, z, what: z.write_bytes(
                          self.files[url])),
                      mock.patch.object(setup, "engine_dir", return_value=self.exe.parent)):
            patch.start()
            self.addCleanup(patch.stop)
        self.node.parent.mkdir()
        self.before = {"exe": str(self.exe), "lib_dirs": [str(self.exe.parent)], "bind": "192.0.2.11"}
        self.node.write_text(json.dumps(self.before))
        self.release("0.1.90-net.1")
        self.engine("0.1.90-net.1")

    def answer(self, setup, base, name, method="GET"):
        """The release's file, or the 404 of a release that is not there."""
        if base + name not in self.files:
            raise OSError("HTTP Error 404: Not Found")
        return contextlib.nullcontext(mock.Mock(read=lambda: self.files[base + name]))

    def release(self, link: str, nemochonk: bool = True, extra: str | None = None) -> str:
        """Publishes release `link`, with the NemoChonk zip (and a file `extra` in it) or without; returns its
        address."""
        base = self.setup.PREBUILT_TAG_URL.format(version=link)
        with zipfile.ZipFile(self.root / "a.zip", "w") as z:
            z.writestr(self.program.name, f"strata-nemochonk {link}\n")
            z.writestr("BUILD.json", json.dumps({"link": link, "source": "release"}))
            z.writestr("LICENSE", "x")
            z.writestr("NOTICE-nemochonk-gguf.txt", "x")
            if extra:
                z.writestr(extra, "x")
        data = (self.root / "a.zip").read_bytes()
        sums = f"{'0' * 64} *strata-linux-x64.zip\n"
        if nemochonk:
            self.files[base + self.ASSET] = data
            sums += f"{hashlib.sha256(data).hexdigest()} *{self.ASSET}\n"
        self.files[base + "SHA256.txt"] = sums.encode()
        return base

    def engine(self, link: str) -> None:
        """setup's part: the engine of release `link` is installed, and the one it replaces kept as setup keeps it."""
        new = self.root / "new"
        new.mkdir()
        (new / self.exe.name).write_text(link)
        (new / "BUILD.json").write_text(json.dumps({"version": "0.1.90", "link": link, "source": "release"}))
        with contextlib.redirect_stdout(io.StringIO()):
            self.setup.install_unpacked(new, self.exe.parent)
        new.rmdir()

    def get(self) -> str:
        """What get_nemochonk prints, in a process that has asked no program for its version yet."""
        sj.stage_node.printed_version.cache_clear()
        with contextlib.redirect_stdout(io.StringIO()) as out:
            snj.get_nemochonk(self.node)
        return out.getvalue()

    def state(self) -> dict:
        """Every file under the engine folder and node.json, with its content."""
        return {str(p.relative_to(self.root)): p.read_bytes()
                for p in (*self.exe.parent.rglob("*"), self.node) if p.is_file()}

    def test_a_release_with_the_engine_gets_it_and_node_json_names_it(self):
        out = self.get()
        base = self.setup.PREBUILT_TAG_URL.format(version="0.1.90-net.1")
        self.assertEqual(out, f"Downloading the engine for NemoChonk models, {self.ASSET}, from {base}.\n"
                              f"stratanet: write {self.node}: this PC can serve NemoChonk models too, with "
                              f"{self.program}. To keep that engine off this PC, set \"nemochonk\": null there.\n")
        self.assertEqual(json.loads(self.node.read_text()), {**self.before, "nemochonk": {"exe": str(self.program)}})
        self.assertEqual(self.program.read_text(), "strata-nemochonk 0.1.90-net.1\n")
        self.assertEqual(json.loads((self.exe.parent / "BUILD.json").read_text())["version"], "0.1.90")
        self.assertEqual({p.name for p in self.exe.parent.iterdir() if p.is_file()},
                         {"BUILD-nemochonk.json", "BUILD.json", "LICENSE", "NOTICE-nemochonk-gguf.txt",
                          self.program.name, self.exe.name})
        self.files.clear()
        self.assertEqual(self.get(), "")
        self.assertIn("\nNemoChonk engine: 0.1.90-net.1\n", self.main("status"))

    def test_nothing_changes_without_the_zip_a_release_or_a_release_engine(self):
        self.release("0.1.91-net.1", nemochonk=False)
        build = self.exe.parent / "BUILD.json"
        for facts in ({"link": "0.1.91-net.1", "source": "release"}, {"link": "0.1.92-net.1", "source": "release"},
                      {"link": "0.1.90-net.1", "source": "local"}):
            with self.subTest(facts):
                build.write_text(json.dumps(facts))
                before = self.state()
                self.assertEqual((self.get(), self.state()), ("", before))
        self.engine("0.1.90-net.1")
        self.node.write_text(json.dumps({**self.before, "exe": str(self.root / "own" / "strata")}))
        before = self.state()
        self.assertEqual((self.get(), self.state()), ("", before))
        self.assertNotIn("NemoChonk", self.main("status"))

    def test_a_wrong_zip_is_refused_and_the_old_engine_stays(self):
        self.get()
        self.engine("0.1.91-net.1")
        before = self.state()
        base = self.release("0.1.91-net.1")
        good = dict(self.files)
        self.files[base + self.ASSET] = b"something else"
        self.assertRegex(self.get(), rf"\nstratanet: the NemoChonk engine was not updated, and what was here is kept: "
                                     rf"{self.ASSET} does not match the release's SHA256.txt \([0-9a-f]{{64}}, not "
                                     r"[0-9a-f]{64}\). It was deleted and nothing was installed.\n$")
        self.assertEqual(self.state(), before)
        self.files = good
        with mock.patch.object(sj.stage_node, "program_version", return_value=None):
            self.assertIn(f"and what was here is kept: {self.ASSET} does not start on this PC, or gave no "
                          "version within 10 seconds\n", self.get())
        self.assertEqual(self.state(), before)
        replace, record = Path.replace, "BUILD-nemochonk.json"

        def locked(p, target):
            if p.parent.name == "_nemochonk" and p.name == record:
                raise PermissionError("in use")
            return replace(p, target)
        for first in (False, True):
            with self.subTest(first=first), mock.patch.object(Path, "replace", locked):
                if first:
                    for name in (record, self.program.name, "LICENSE", "NOTICE-nemochonk-gguf.txt"):
                        (self.exe.parent / name).unlink()
                before = self.state()
                self.assertTrue(self.get().endswith("\nstratanet: the NemoChonk engine was not " + (
                    "installed, so this PC has none" if first else "updated, and what was here is kept")
                    + ": in use\n"))
                self.assertEqual(self.state(), before)

    def test_a_node_json_that_cannot_be_written_is_named(self):
        with mock.patch.object(sj, "write_json", side_effect=PermissionError("read-only")):
            for _ in range(2):
                self.assertTrue(self.get().endswith("\nstratanet: the NemoChonk engine is installed, but it could "
                                                    f"not be added to {self.node}: read-only\n"))
        self.assertTrue(self.program.exists())
        self.assertEqual(json.loads(self.node.read_text()), self.before)

    def test_a_zip_with_any_other_file_is_refused_and_both_engines_stay(self):
        self.get()
        self.engine("0.1.91-net.1")
        before = self.state()
        other = "strata-nemochonk" if os.name == "nt" else "strata-nemochonk.exe"
        for extra in (self.exe.name, other, "cublas64_13.dll", "../up.txt", "licenses/"):
            with self.subTest(extra):
                self.release("0.1.91-net.1", extra=extra)
                self.assertTrue(self.get().endswith(
                    f"\nstratanet: the NemoChonk engine was not updated, and what was here is kept: {self.ASSET} holds "
                    f"{extra}, which does not belong to that engine\n"))
                self.assertEqual(self.state(), before)

    def test_a_block_of_the_owners_stays(self):
        own = {"exe": str(self.root / "own" / self.program.name), "args": ["--cpu-threads", "8"]}
        for block, said in ((own, f"stratanet: node.json names a NemoChonk engine of your own, {own['exe']}, so it is "
                                  "left as it is.\n"), (None, "")):
            with self.subTest(block):
                self.node.write_text(json.dumps({**self.before, "nemochonk": block}))
                before = self.state()
                self.assertEqual((self.get(), self.state()), (said, before))
        for block in ({"args": []}, "text"):
            with self.subTest(block):
                self.node.write_text(json.dumps({**self.before, "nemochonk": block}))
                before = self.state()
                self.assertIn('was not installed, so this PC has none: nemochonk must be {"exe": PATH, ', self.get())
                self.assertEqual(self.state(), before)
                with self.assertRaises(SystemExit) as e:
                    self.main("status")
                self.assertIn(f'stratanet: {self.node}: nemochonk must be {{"exe": PATH, ', str(e.exception))
        block = {"exe": str(self.program), "args": ["--cpu-threads", "8"]}
        self.node.write_text(json.dumps({**self.before, "nemochonk": block}))
        self.assertNotIn("write", self.get())
        self.assertTrue(self.program.exists())
        self.assertEqual(json.loads(self.node.read_text())["nemochonk"], block)

    def test_setups_rollback_brings_both_engines_back(self):
        self.get()
        self.release("0.1.91-net.1")
        self.engine("0.1.91-net.1")
        self.get()
        links = [(self.exe.read_text(), self.program.read_text())]
        with contextlib.redirect_stdout(io.StringIO()):
            for _ in range(2):
                self.assertEqual(self.setup.rollback_engine(), 0)
                links.append((self.exe.read_text(), self.program.read_text()))
        old, new = (("0.1.90-net.1", "strata-nemochonk 0.1.90-net.1\n"),
                    ("0.1.91-net.1", "strata-nemochonk 0.1.91-net.1\n"))
        self.assertEqual(links, [new, old, new])

    def test_a_main_pc_without_node_json_gets_it_and_is_told_where_it_is(self):
        self.node.unlink()
        cluster = self.root / "cluster.json"
        said = (f"stratanet: the NemoChonk engine is at {self.program}. To serve a NemoChonk model, run stratanet "
                "model FILE.gguf, which writes the run config.\n")
        with mock.patch.object(snj, "CLUSTER", cluster), \
                mock.patch.object(sj, "engine_libs", return_value=[str(self.exe.parent)]):
            self.assertEqual(self.get(), "")
            self.assertFalse(self.program.exists())
            cluster.write_text("{}")
            out = self.get()
            self.assertTrue(out.startswith(f"Downloading the engine for NemoChonk models, {self.ASSET}, from "), out)
            self.assertTrue(out.endswith(said), out)
            self.assertEqual(self.program.read_text(), "strata-nemochonk 0.1.90-net.1\n")
            self.assertEqual(self.get(), said)
            self.assertIn("\nNemoChonk engine: 0.1.90-net.1\n", self.main("status"))
            base = self.release("0.1.91-net.1", nemochonk=False)
            self.engine("0.1.91-net.1")
            before = self.program.read_text()
            self.assertEqual((self.get(), self.program.read_text()), (
                "stratanet: release 0.1.91-net.1 has no NemoChonk engine, so the one here, of release 0.1.90-net.1, "
                "stays.\n", before))
            self.release("0.1.91-net.1")
            good = self.files[base + self.ASSET]
            self.files[base + self.ASSET] = b"something else"
            self.assertIn("does not match the release's SHA256.txt", self.get())
            self.assertEqual(self.program.read_text(), before)
            self.files[base + self.ASSET] = good
            self.get()
            self.assertEqual(self.program.read_text(), "strata-nemochonk 0.1.91-net.1\n")
            with contextlib.redirect_stdout(io.StringIO()):
                self.setup.rollback_engine()
            self.assertEqual((self.exe.read_text(), self.program.read_text()), ("0.1.90-net.1", before))
        self.assertFalse(self.node.exists())

    def test_a_dry_run_names_the_download_and_the_block_and_does_neither(self):
        fetch = (f"stratanet (dry run): get the NemoChonk engine, {self.ASSET}, into {self.exe.parent} when "
                 "the release of this PC's CUDA 13 engine has it, and check it against SHA256.txt")
        named = f'name it in {self.node} as "nemochonk"\n'
        block = {"nemochonk": {"exe": str(self.program)}}
        with mock.patch.object(snj, "start"), mock.patch.object(snj, "CLUSTER", self.root / "cluster.json"):
            for args in (("--dry-run", INVITE), ("update", "--dry-run")):
                for cfg, said in ((self.before, f"{fetch}, then {named}"), ({**self.before, **block}, f"{fetch}\n"),
                                  ({**self.before, "nemochonk": None}, None),
                                  ({**self.before, "exe": str(self.root / "own" / "strata")}, None)):
                    with self.subTest(args=args, cfg=cfg):
                        self.node.write_text(json.dumps(cfg))
                        before = self.state()
                        out = self.main(*args)
                        self.assertEqual(out.count("NemoChonk"), bool(said), out)
                        self.assertIn(said or "", out)
                        self.assertEqual(self.state(), before)
            self.node.unlink()
            self.assertIn(f"{fetch}, then {named}", self.main("--dry-run", INVITE))
            self.assertNotIn("NemoChonk", self.main("update", "--dry-run"))
            snj.CLUSTER.write_text("{}")
            self.assertIn(f"{fetch}\n", self.main("update", "--dry-run"))
            self.exe.unlink()
            self.assertIn(f"{fetch}, then {named}", self.main("--dry-run", INVITE))
            self.assertFalse(self.program.exists() or self.node.exists())
        self.engine("0.1.90-net.1")
        self.node.write_text(json.dumps(self.before))
        self.get()
        self.node.write_text(json.dumps(self.before))
        with mock.patch.object(snj, "start"):
            self.assertIn(f"stratanet (dry run): name the NemoChonk engine, {self.program}, in {self.node} as "
                          '"nemochonk"\n', self.main("--dry-run", INVITE))
            self.node.write_text(json.dumps({**self.before, **block}))
            self.assertNotIn("NemoChonk", self.main("--dry-run", INVITE))

    def test_a_join_gets_it_before_the_agent_starts_and_an_update_after_the_engine(self):
        named = []
        with mock.patch.object(sj, "join_command"), mock.patch.object(
                snj, "start", side_effect=lambda dry, node: named.append(json.loads(node.read_text()).get("nemochonk"))):
            self.main("--dry-run", INVITE)
            self.main(INVITE)
        self.assertEqual(named, [None, {"exe": str(self.program)}])
        self.release("0.1.91-net.1")
        fake = mock.Mock(wraps=self.setup, PREBUILT_URL="https://example.invalid/",
                         PREBUILT_TAG_URL=self.setup.PREBUILT_TAG_URL, PREVIOUS_ENGINE=self.setup.PREVIOUS_ENGINE)
        fake.installed_configs.side_effect = lambda: []
        fake.update_installed_engine.side_effect = lambda url: self.engine("0.1.91-net.1")
        sj.stage_node.printed_version.cache_clear()
        with mock.patch.dict(sys.modules, {"setup": fake}), contextlib.redirect_stdout(io.StringIO()):
            exec(snj.MEMBER_ENGINE, {})
        self.assertEqual(self.program.read_text(), "strata-nemochonk 0.1.91-net.1\n")


class ModelTest(ToolCase):
    """stratanet model on a pool's main PC: a release's engine and the NemoChonk one beside it, with a stand-in for its
    --plan-sizes, and a small tokenizer in place of the download setup checks.  On a card the stand-in's model takes
    9 GiB with 262,144 tokens of context and 6 GiB with 65,536, not counting experts."""

    NAME = "NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE"
    SIZES = {"layers": "3", "experts": "512", "slot_bytes": "0,8,8", "layer_arena_bytes": f"0,{20 << 30},{25 << 30}",
             "row_bytes": "4", "prompt_row_bytes": "4", "drafter_rows": "0", "session_base_bytes": "0",
             "vram_keep_main_mib": "1024"}

    def setUp(self):
        super().setUp()
        import setup
        from strata_control import nemochonk_family
        from strata_tokenizer import NEMOCHONK_PATTERN
        self.setup, self.sizes, self.refused = setup, dict(self.SIZES), ""
        self.program = self.exe.with_name("strata-nemochonk")
        self.program.touch()
        (self.exe.parent / "BUILD.json").write_text(json.dumps({"link": "0.1.90-net.1", "source": "release"}))
        self.cluster = self.root / "pool" / "cluster.json"
        self.cluster.parent.mkdir()
        self.cluster.write_text("{}")
        self.runs.side_effect = self.answer
        self.files = {"tokenizer.json": json.dumps({
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": NEMOCHONK_PATTERN}, "behavior": "Isolated"},
                {"type": "ByteLevel"}]},
            "model": {"type": "BPE", "vocab": {"a": 1, "b": 2}, "merges": []},
            "added_tokens": [{"id": 0, "content": "<unk>", "special": True}]}).encode(),
            "chat_template.jinja": b"{{ messages }}", "tekken.json": b"{}", "generation_config.json": b"{}"}
        self.download = mock.Mock(side_effect=lambda url, dst, what, **kw: dst.write_bytes(self.files[dst.name]))
        gpus = [{"name": "Large", "vram_mib": 12288}, {"name": "Small", "vram_mib": 8192}]
        for patch in (mock.patch.object(snj, "CLUSTER", self.cluster),
                      mock.patch.object(sj, "engine_libs", return_value=[str(self.exe.parent), "/cuda"]),
                      mock.patch.object(setup, "home", return_value=self.root / "install"),
                      mock.patch.object(setup, "download", self.download),
                      mock.patch.dict(nemochonk_family.TOKENIZER_FILES, {
                          n: (len(b), hashlib.sha256(b).hexdigest()) for n, b in self.files.items()}),
                      mock.patch.object(sj.stage_node, "ram_info", return_value={"total_mib": 62 << 10}),
                      mock.patch.object(sj.stage_node, "gpu_info", return_value=gpus)):
            patch.start()
            self.addCleanup(patch.stop)
        (self.root / "install").mkdir()
        self.gguf = self.shards(self.root / "models" / "nano")

    def answer(self, argv: list, **kw) -> mock.Mock:
        """The engine's --plan-sizes: `sizes`, and session_layer_bytes for the --max-context it was asked with."""
        context = int(argv[argv.index("--max-context") + 1]) if "--max-context" in argv else 0
        layer = (2 << 30) + context * 8192
        lines = {**self.sizes, "session_layer_bytes": f"0,{layer},{layer}"}
        return mock.Mock(returncode=bool(self.refused), stderr=self.refused,
                         stdout="".join(f"{k}={v}\n" for k, v in lines.items()))

    def shards(self, folder: Path, name: str = NAME) -> Path:
        """A model in two shards; returns the first."""
        folder.mkdir(parents=True, exist_ok=True)
        first = folder / f"{name}-00001-of-00002.gguf"
        write_gguf(first, (), {"general.architecture": "nemochonk", "nemochonk.vocab_size": 3})
        write_gguf(first.with_name(f"{name}-00002-of-00002.gguf"), ())
        return first

    def config(self, name: str = NAME) -> Path:
        return self.cluster.parent / name / f"strata-{name}.json"

    def written(self) -> dict:
        """Every file of the pool folder, with its content."""
        return {str(p.relative_to(self.root)): p.read_bytes() for p in self.cluster.parent.rglob("*") if p.is_file()}

    def refuses(self, *args: str) -> str:
        """Why `stratanet model ARGS` stops; it must have written nothing in the pool folder."""
        before = self.written()
        with self.assertRaises(SystemExit) as e:
            self.main("model", *args)
        self.assertEqual(self.written(), before)
        return str(e.exception)

    def test_a_good_file_gets_a_run_config_serve_and_apply_read(self):
        out = self.main("model", str(self.gguf))
        config = self.config()
        folder = config.parent
        cfg = json.loads(config.read_text())
        self.assertEqual(cfg, {
            "exe": str(self.program), "lib_dirs": [str(self.exe.parent), "/cuda"], "cwd": str(snj.STRATA.parent),
            "arch": "nemochonk", "family": "nemochonk",
            "args": ["--native", str(self.gguf), "--prefill", "1024", "--max-context", "262144"], "gpu": [0],
            "tokenizer": str(folder / "tokenizer-serve"), "model_name": self.NAME, "drafting": "off",
            "sampling": {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005},
            "log": str(folder / f"strata-{self.NAME}.log"), "port": 8080, "pool": str(self.cluster)})
        self.assertEqual({p.name for p in (folder / "tokenizer-serve").iterdir()},
                         {"vocab.json", "merges.txt", "token_type.json", "tokenizer.json", "chat_template.jinja"})
        self.assertEqual(self.runs.call_args.args[0],
                         [str(self.program), "--serve", *cfg["args"], "--plan-sizes"])
        self.assertIn("3 layers, 262144 tokens of context. The experts take 45.0 GiB of RAM; this PC has 62.0 GiB.\n"
                      "The server listens on this PC only, on port 8080.", out)
        self.assertIn(f"\n    {sj.command_line(['stratanet', 'serve', '--config', config])}\n", out)
        self.assertTrue(out.endswith("Then move layers to them on the Map and press Apply.\n"), out)

        from serve import nemochonk_kind
        import stage_tune
        self.assertEqual(nemochonk_kind.engine_args(cfg, announce=False), cfg["args"])
        node = mock.Mock(stage_addr="192.0.2.11:7841", agent="https://192.0.2.11:7840", host="192.0.2.11", port=7841,
                         extra=[], cache="auto", id="ab" * 8, **{"call.return_value": {"ok": True}})
        node.name = "PC 2"
        with mock.patch.object(stage_tune.stage_node, "tls_dir", return_value=self.root), \
                mock.patch.object(stage_tune.stage_node, "client_context"), \
                contextlib.redirect_stdout(io.StringIO()):
            laid, (start,) = stage_tune.prepare({"nodes": [{"name": "PC 2"}]}, folder, "2", str(config), self.cluster,
                                                node_of=lambda spec: node)
        self.assertEqual(laid["args"], [*cfg["args"], "--layer-split", "2", "--split-device", "0", "--remote-stage",
                                        "192.0.2.11:7841"])
        self.assertEqual((laid["pool"], start["begin"], start["prefill"]), (str(self.cluster), 2, 1024))
        self.assertEqual(start["model"], {"dir": "nano", "native": self.gguf.name})

    def test_the_context_fits_the_card_or_the_owner_is_told(self):
        small = ("The context is 65536 tokens. With 262144 the whole model needs 9.00 GiB on one card, not counting "
                 "experts, and this PC's card (Card) has 8.00 GiB. --context N sets another one.")
        none = ("Warning: this PC's card is too small for the whole model. Even with 65536 tokens of context the model "
                "needs 6.00 GiB on one card, not counting experts, and this PC's card (Card) has 4.00 GiB.")
        large = ("Warning: with 262144 tokens of context the whole model needs 9.00 GiB on one card, not counting "
                 "experts, and this PC's card (Card) has 8.00 GiB. If the server does not start, run this again with "
                 "a smaller --context.")
        unknown = "The context is 65536 tokens and not 262144, because {}. --context N sets another one."
        engine = unknown.format("this engine does not say how much of the card the model needs")
        card = unknown.format("the size of this PC's card cannot be read")
        for mib, given, keys, context, said in (
                (9216, None, True, "262144", None), (8192, None, True, "65536", small),
                (4096, None, True, "65536", none), (8192, "262144", True, "262144", large),
                (8192, "131072", True, "131072", None),
                (12288, None, False, "65536", engine), (12288, "262144", False, "262144", None),
                (None, None, True, "65536", card)):
            gpus = [{"name": "Card", "vram_mib": mib}, {"name": "Other", "vram_mib": 2048}] if mib else []
            self.sizes = {k: v for k, v in self.SIZES.items() if keys or k != "vram_keep_main_mib"}
            shutil.rmtree(self.config().parent, ignore_errors=True)
            with self.subTest(mib=mib, given=given, keys=keys), \
                    mock.patch.object(sj.stage_node, "gpu_info", return_value=gpus):
                out = self.main("model", str(self.gguf), *(["--context", given] if given else []))
                self.assertEqual(json.loads(self.config().read_text())["args"][-1], context)
                self.assertIn(f"3 layers, {context} tokens of context. The experts take 45.0 GiB of RAM; this PC has "
                              "62.0 GiB.\n" + (f"{said}\n" if said else "") + "The server listens on", out)

    def test_a_later_shard_and_a_model_in_one_file_work(self):
        self.main("model", str(self.gguf.with_name(f"{self.NAME}-00002-of-00002.gguf")), "--context", "131072")
        self.assertEqual(json.loads(self.config().read_text())["args"],
                         ["--native", str(self.gguf), "--prefill", "1024", "--max-context", "131072"])
        one = self.gguf.with_name("one.gguf")
        write_gguf(one, (), {"general.architecture": "nemochonk"})
        self.main("model", str(one))
        self.assertEqual(json.loads(self.config("one").read_text())["args"][1], str(one))

    def test_a_file_this_pc_holds_only_a_part_of_is_refused(self):
        side = Path(f"{self.gguf}.ranges.json")
        side.write_text('{"fp": null, "ranges": []}')
        self.assertIn(f"The main PC holds only a part of {self.gguf.name}", self.refuses(str(self.gguf)))
        side.write_text(json.dumps({"fp": None, "ranges": [[0, self.gguf.stat().st_size]]}))
        self.main("model", str(self.gguf))
        self.assertTrue(self.config().exists())

    def test_the_same_quant_under_another_name_gets_its_own_config(self):
        self.main("model", str(self.gguf))
        before = self.written()
        name = self.NAME.replace("Preview", "Preview-Uncensored")
        self.main("model", str(self.shards(self.gguf.parent, name)))
        after = self.written()
        self.assertEqual({k: after[k] for k in before}, before)
        self.assertEqual(json.loads(self.config(name).read_text())["model_name"], name)

    def test_a_config_of_another_model_is_left_alone(self):
        self.main("model", str(self.gguf))
        other = self.shards(self.root / "models" / "other")
        self.assertEqual(self.refuses(str(other)), (
            f"stratanet: {self.config()} is there already and names {self.gguf}, not {other}, so nothing was written. "
            "Move that folder away, or rename the model file."))

    def test_a_name_that_makes_no_folder_of_its_own_is_refused(self):
        both = {"..-00001-of-00002.gguf": "", "-00001-of-00001.gguf": "", ".-00001-of-00001.gguf": "", " .gguf": "",
                "..\\up.gguf": "", "model.gguf": "model", "v1.5-00001-of-00002.gguf": "v1.5", "a. .gguf": "a",
                "console.gguf": "console", "com10.gguf": "com10"}
        windows = {"CON-00001-of-00002.gguf": "CON", "aux.v2.gguf": "aux.v2", "Lpt1.gguf": "Lpt1", "a:b.gguf": "a:b"}
        for on in (True, False):
            for file, name in {**both, **(dict.fromkeys(windows, "") if on else windows)}.items():
                with self.subTest(file, windows=on), self.windows(on):
                    if name:
                        self.assertEqual(snj.model_name(PurePosixPath(file)), name)
                        continue
                    with self.assertRaises(SystemExit) as e:
                        snj.model_name(PurePosixPath(file))
                    self.assertEqual(str(e.exception), f"stratanet: no folder can be named after {file}, so nothing "
                                                       "was written. Rename the model file, then run this again.")
        for name in ("..", ""):
            with self.subTest(name):
                self.assertIn("no folder can be named after", self.refuses(str(self.shards(self.root / "odd", name))))
        self.assertEqual(list(self.root.glob("strata-*")) + list(self.root.glob("tokenizer-serve")), [])

    def test_a_name_that_ends_in_a_dot_does_not_share_a_folder(self):
        for name in ("a", "a."):
            write_gguf(self.gguf.with_name(f"{name}.gguf"), (), {"general.architecture": "nemochonk"})
        self.main("model", str(self.gguf.with_name("a.gguf")))
        self.assertIn(f"{self.config('a')} is there already and names",
                      self.refuses(str(self.gguf.with_name("a..gguf"))))

    def test_a_second_run_keeps_the_owners_settings_and_drops_old_facts(self):
        self.main("model", str(self.gguf))
        config = self.config()
        cfg = {**json.loads(config.read_text()), "host": "192.0.2.10", "exe": "old", "pool_node_facts": {},
               "pool_facts": {**self.SIZES, "layers": 3}, "pool_args": ["x"], "pool_members": ["ab"]}
        config.write_text(json.dumps(cfg))
        self.main("model", str(self.gguf))
        self.assertEqual(json.loads(config.read_text()), {**cfg, "exe": str(self.program)})
        self.assertIn(f"stratanet: {config} is up to date.\n", self.main("model", str(self.gguf)))
        for change in ("the context", "the file"):
            with self.subTest(change):
                config.write_text(json.dumps(cfg))
                args = [str(self.gguf)] + ["--context", "32768"] * (change == "the context")
                self.sizes["slot_bytes"] = "0,8,8" if change == "the context" else "0,9,9"
                self.assertIn("holds a layout over several PCs, so nothing was written. Apply this PC alone on the Map",
                              self.refuses(*args))
                config.write_text(json.dumps({k: v for k, v in cfg.items() if k != "pool_members"}))
                self.main("model", *args)
                got = json.loads(config.read_text())
                self.assertEqual([k for k in got if k.startswith("pool")], ["pool"])
                self.assertEqual((got["host"], got["args"][-1]),
                                 ("192.0.2.10", "32768" if change == "the context" else "262144"))

    def test_a_file_the_engine_refuses_writes_nothing(self):
        said = "strata-nemochonk: --plan-sizes: unsupported GGUF expert types 143 and 143 in blk.3"
        self.refused = f"ggml_cuda_init: found 1 CUDA device\n{said}\n"
        self.assertEqual(self.refuses(str(self.gguf)),
                         f"stratanet: the engine cannot run this file, so nothing was written:\n    {said}")
        self.refused = "error while loading shared libraries: libcublas.so.13\n"
        self.assertEqual(self.refuses(str(self.gguf)), "stratanet: the engine did not start, so nothing was written:\n"
                                                       f"    {self.refused.strip()}")
        with mock.patch.object(snj.subprocess, "run", side_effect=subprocess.TimeoutExpired("strata-nemochonk", 300)):
            self.assertRegex(self.refuses(str(self.gguf)), r"the engine did not start, so nothing was written:\n    "
                                                           r"stage_tune: .+ timed out after 300 seconds$")
        with mock.patch.object(sj.stage_node, "program_version", return_value="0.1.90"):
            self.assertIn("the engine cannot run this file, so nothing was written:\n", self.refuses(str(self.gguf)))
        self.download.assert_not_called()
        self.assertEqual(self.refuses(str(self.gguf.parent)),
                         f"stratanet: {self.gguf.parent} is not a .gguf file on this PC.")

    def test_a_tokenizer_that_fails_or_does_not_fit_writes_no_config(self):
        self.files["tokenizer.json"] += b" "
        with mock.patch.dict(os.environ, {"STRATA_SOURCE": "huggingface"}):
            self.assertIn("the tokenizer could not be downloaded", self.refuses(str(self.gguf)))
        self.files["tokenizer.json"] = self.files["tokenizer.json"][:-1]
        write_gguf(self.gguf, (), {"general.architecture": "nemochonk", "nemochonk.vocab_size": 4})
        self.assertRegex(self.refuses(str(self.gguf)), r"the tokenizer in .+ has 3 tokens and the model has 4, so no")

    def test_a_missing_engine_gets_the_reason_that_holds(self):
        self.program.unlink()
        self.assertIn("run stratanet update, then this again.", self.refuses(str(self.gguf)))
        (self.exe.parent / "BUILD.json").write_text(json.dumps({"source": "local"}))
        self.assertIn(f"only beside a CUDA 13 engine from a release, and there is none at {self.exe}. Put "
                      f"{self.program.name} in {self.exe.parent} by hand. Leave out its zip's BUILD.json, which would "
                      "replace the other engine's.", self.refuses(str(self.gguf)))
        self.node.parent.mkdir()
        for cfg, said in (({"exe": str(self.root / "own")}, f'"exe" in {self.node} is not this install\'s engine'),
                          ({"nemochonk": None}, f'"nemochonk": null in {self.node} keeps the NemoChonk engine off'),
                          ({"nemochonk": "text"}, f"stratanet: {self.node}: nemochonk must be {{"),
                          ({"nemochonk": {"exe": "/gone"}}, f"in {self.node} names {Path('/gone')}, which is not")):
            with self.subTest(said):
                self.node.write_text(json.dumps(cfg))
                self.assertIn(said, self.refuses(str(self.gguf)))
        self.node.unlink()
        self.cluster.unlink()
        self.assertIn("this PC has no pool yet", self.refuses(str(self.gguf)))
        self.runs.assert_not_called()

    def test_a_member_is_told_it_needs_only_the_update(self):
        self.cluster.unlink()
        self.node.parent.mkdir()
        self.node.write_text(json.dumps({"exe": str(self.exe)}))
        self.assertIn("this PC is a pool member, so nothing was written. A member only needs stratanet update",
                      self.refuses(str(self.gguf)))

    def test_without_a_pool_it_serves_alone_and_says_how_to_get_one(self):
        self.cluster.unlink()
        self.assertIn("this PC has no pool key, and this engine cannot make one", self.main("model", str(self.gguf)))
        self.assertNotIn("pool", json.loads(self.config().read_text()))
        keys = self.node.parent / "stage-tls"
        keys.mkdir(parents=True)
        for name in ("cert.pem", "key.pem"):
            (keys / name).touch()
        self.assertIn("Then press Start a pool on its Pools page", self.main("model", str(self.gguf)))
        self.cluster.write_text("{}")
        self.main("model", str(self.gguf))
        self.assertEqual(json.loads(self.config().read_text())["pool"], str(self.cluster))

    def test_the_pools_address_and_card_choice_are_taken_over_and_no_key_is_shown(self):
        theirs = {"host": "0.0.0.0", "port": 9000, "api_key": "sk-secret"}
        (self.root / "install" / "strata-q.json").write_text(json.dumps(
            {"exe": "strata", "args": [], "pool": "../pool/cluster.json", **theirs}))
        self.cluster.write_text(json.dumps({"main": {"cards": [1]}}))
        dry = self.main("model", str(self.gguf), "--dry-run")
        self.assertIn(f'stratanet (dry run): write {self.config()}:\n{{\n  "cwd": ', dry)
        self.assertIn('"api_key": "(not shown)"', dry)
        self.assertFalse(self.config().parent.exists())
        self.download.assert_not_called()
        self.assertNotIn("sk-secret", dry + self.main("model", str(self.gguf)))
        cfg = json.loads(self.config().read_text())
        self.assertEqual(({k: cfg[k] for k in theirs}, cfg["gpu"]), (theirs, [1]))

    def test_a_second_run_shows_only_what_it_changes(self):
        self.main("model", str(self.gguf))
        config = self.config()
        own = {"host": "0.0.0.0", "api_key": "sk-secret", "mcp_servers": {"web": {"env": {"TOKEN": "tok-secret"}}},
               "my_notes": "note-secret", "pool_args": ["old-args"]}
        config.write_text(json.dumps({**json.loads(config.read_text()), **own}))
        dry = self.main("model", str(self.gguf), "--context", "32768", "--dry-run")
        args = ["--native", str(self.gguf), "--prefill", "1024", "--max-context", "32768"]
        shown = json.dumps({"args": args, "pool_args": "(removed)"}, indent=2)
        self.assertIn(f"stratanet (dry run): change only this in {config}:\n{shown}\n", dry)
        real = self.main("model", str(self.gguf), "--context", "32768")
        self.assertIn(f"stratanet: write {config}\n", real)
        for secret in ("sk-secret", "tok-secret", "note-secret", "old-args"):
            self.assertNotIn(secret, dry + real)
        got = json.loads(config.read_text())
        self.assertEqual((got["mcp_servers"], got["my_notes"], got["args"]), (own["mcp_servers"], "note-secret", args))

    def test_too_little_ram_and_a_name_the_pool_cannot_copy_are_said(self):
        folder = self.root / "my models"
        with mock.patch.object(sj.stage_node, "ram_info", return_value={"total_mib": 32 << 10}):
            out = self.main("model", str(self.shards(folder)))
        self.assertIn("This PC has too little RAM to serve it alone.", out)
        self.assertNotIn("stratanet serve", out)
        self.assertIn(f"Other PCs cannot take layers of it yet: my models/{self.gguf.name} may have only letters", out)

    def test_the_command_needs_a_file_and_a_context_above_0(self):
        for args in (["model"], ["model", "x.gguf", "--context", "0"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as e:
                self.main(*args)
            self.assertEqual(e.exception.code, 2)


@unittest.skipIf(OPENSSL is None, "no openssl command to make the keys")
class JoinTest(ListenerCase, ToolCase):
    """The whole join against the fake listener of tools/test_stage_join.py."""

    def setUp(self):
        ListenerCase.setUp(self)
        ToolCase.setUp(self)
        shutil.copytree(self.member, self.node.parent / "stage-tls")

    def test_joins_shows_the_code_and_starts_the_agent(self):
        with self.windows(True), mock.patch.object(snj.os, "startfile", create=True) as started:
            out = self.main(sj.make_invite(f"127.0.0.1:{self.port}", self.fp, self.inv.token))
        code = sj.short_code(self.waiting()[0]["value"], sj.fingerprint(self.member_pem), self.fp)
        self.assertIn(f"\n\n    {code}\n\nTell the pool's owner this code.\n", out)
        self.assertNotIn("start this PC's agent with", out)
        started.assert_called_once()
        self.assertTrue(started.call_args.args[0].exists())
        self.assertIn(str(self.exe.parent), json.loads(self.node.read_text())["lib_dirs"])
        self.assertTrue(out.endswith("\nThis PC joins the pool whenever it is on and you are logged in.\n"
                                     "To pause:  stratanet pause\nTo leave:  stratanet leave\n"))

    def test_the_options_go_into_node_json(self):
        with self.windows(True), mock.patch.object(snj.os, "startfile", create=True):
            self.main(sj.make_invite(f"127.0.0.1:{self.port}", self.fp, self.inv.token), "--no-download",
                      "--data-dir", str(self.root / "models"))
        node = json.loads(self.node.read_text())
        self.assertEqual((node["data_dir"], node["allow_fetch"]), (str(self.root / "models"), False))


class WordsTest(ToolCase):
    def test_the_join_word_is_optional_and_other_words_go_to_strata(self):
        with self.windows(True):
            self.assertEqual(self.main("--dry-run", "join", INVITE), self.main("--dry-run", INVITE))
        command = [sys.executable, str(snj.STRATA), "serve", "--port", "8081"]
        with mock.patch.object(snj.subprocess, "call") as call, self.assertRaises(SystemExit) as e:
            self.main("serve")
        call.assert_not_called()
        self.assertEqual(str(e.exception), "stratanet: an invite starts with strata-net:")
        os.environ["STRATANET_COMMAND"] = "1"
        with self.windows(True), mock.patch.object(snj.subprocess, "call", return_value=3) as call, \
                mock.patch.object(snj.signal, "signal") as handler, self.assertRaises(SystemExit) as e:
            self.main("serve", "--port", "8081")
        call.assert_called_once_with(command)
        handler.assert_called_once_with(snj.signal.SIGINT, snj.signal.SIG_IGN)
        self.assertEqual(e.exception.code, 3)
        with self.windows(False), mock.patch.object(snj.os, "execv", side_effect=SystemExit(0)) as execv, \
                self.assertRaises(SystemExit):
            self.main("serve", "--port", "8081")
        execv.assert_called_once_with(sys.executable, command)
        self.assertTrue(snj.STRATA.is_file())

    def test_no_word_prints_the_commands_and_join_needs_its_line(self):
        with contextlib.redirect_stdout(io.StringIO()) as out, self.assertRaises(SystemExit) as e:
            snj.main([])
        self.assertEqual(e.exception.code, 0)
        self.assertIn("stratanet join LINE", out.getvalue())
        self.assertIn("Any other command goes to this install's strata command", out.getvalue())
        with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
            snj.main(["join"])
        self.assertIn("join needs the line from the pool's owner", err.getvalue())


class StatusTest(ToolCase):
    def test_status_says_the_pool_agent_limits_and_engine_and_no_key(self):
        self.agent_runs()
        free = mock.patch.object(snj.shutil, "disk_usage", return_value=mock.Mock(free=500 * 2 ** 30))
        free.start()
        self.addCleanup(free.stop)
        with self.windows(False):
            self.assertEqual(self.main("status"), "Pool: none. To join: stratanet join LINE\nEngine: strata 0.1.74\n")
        keys = self.node.parent / "stage-tls"
        (keys / "overseers").mkdir(parents=True)
        (keys / "overseers" / "overseer-0123.pem").write_text("x")
        (keys / "key.pem").write_text("SECRET")
        self.node.write_text(json.dumps({"bind": "192.0.2.11", "max_vram_gb": 8, "allow_fetch": False}))
        with self.windows(False):
            out = self.main("status")
        self.assertEqual(out, (
            f"Pool: joined. The main PC's certificate is in {keys.resolve() / 'overseers'}.\n"
            "Agent: running, does not start at login.\n"
            "Linux: the agent stops when you log out. To keep it running, once, as root:\n"
            "    sudo loginctl enable-linger someone\n"
            "Limits: VRAM 8 GB, RAM no limit.\n"
            "Downloads: off. The pool copies the layers this PC needs.\n"
            f"Files for the pool go in {self.node.parent / 'shipped'}: 500 GB free on that drive.\n"
            "Engine: strata 0.1.74\n"))
        (keys / "overseers" / "overseer-0123.pem").unlink()
        self.runs.side_effect = None
        with self.windows(True):
            out = self.main("status")
        self.assertIn("Pool: none, this PC left its pool. To join again: stratanet join LINE\n"
                      "Agent: not running, does not start at login.\nLimits:", out)
        self.assertNotIn("SECRET", out)
        self.assertEqual({c.args[0][0] for c in self.runs.call_args_list}, {"ps", "powershell", str(self.exe)})
        self.drive.assert_not_called()

    def test_status_says_a_main_pc_and_a_folder_it_cannot_write_in(self):
        self.node.parent.mkdir()
        self.node.write_text("{}")
        cluster = self.root / "pool" / "cluster.json"
        cluster.parent.mkdir()
        cluster.write_text("{}")
        with mock.patch.object(snj, "CLUSTER", cluster), mock.patch.object(snj.os, "access", return_value=False), \
                self.windows(True):
            out = self.main("status")
        self.assertIn(f"Pool: this PC is the main PC of the pool in {cluster}.\n", out)
        self.assertIn(f"Files for the pool go in {self.node.parent / 'shipped'}, where this PC cannot write: choose "
                      "another folder with stratanet join LINE --data-dir DIR.\n", out)


class VersionTest(ToolCase):
    def test_version_says_strata_net_and_the_engine(self):
        self.agent_runs()
        version = (snj.TOP / "LINK_VERSION").read_text(encoding="utf-8").strip()
        self.assertEqual(self.main("--version"), f"Strata-Net {version}\nEngine: strata 0.1.74\n")


class UpdateTest(ToolCase):
    def setUp(self):
        super().setUp()
        (self.root / ".git").mkdir()
        top = mock.patch.object(snj, "TOP", self.root)
        top.start()
        self.addCleanup(top.stop)
        self.node.parent.mkdir()
        self.node.write_text("{}")

    def test_the_dry_run_stops_updates_and_starts_the_agent_and_runs_nothing(self):
        self.agent_runs()
        unit = self.root / "config" / "systemd" / "user" / snj.UNIT
        unit.parent.mkdir(parents=True)
        unit.touch()
        with self.windows(False), mock.patch.object(snj.subprocess, "call") as call:
            out = self.main("update", "--dry-run")
        call.assert_not_called()
        said = [line.split(": ", 1)[1] for line in out.splitlines() if line.startswith("stratanet (dry run)")]
        self.assertEqual(said[:4], [f"systemctl --user stop {snj.UNIT}", "stop the agent if it runs",
                                    "get the newest code, the Python packages and the engine: setup.py --update",
                                    "update the engine as well when no model is installed here"])
        self.assertTrue(said[4].startswith("start the agent each time you log in"), said)
        self.assertEqual(said[5:], ["systemctl --user daemon-reload", f"systemctl --user enable {snj.UNIT}",
                                    f"systemctl --user restart {snj.UNIT}"])
        self.on_path.assert_called_once_with(True)

    def test_setup_runs_then_the_engine_alone_and_a_failure_still_restarts_the_agent(self):
        here = snj.STRATA.parent
        with self.windows(True), mock.patch.object(snj.subprocess, "call", return_value=0) as call:
            self.main("update")
        self.assertEqual(call.call_args_list, [mock.call([sys.executable, "setup.py", "--update"], cwd=here),
                                               mock.call([sys.executable, "-c", snj.MEMBER_ENGINE], cwd=here)])
        self.assertTrue((here / "setup.py").is_file())
        self.agent_runs()
        with self.windows(False), mock.patch.object(snj.subprocess, "call", return_value=1) as call, \
                self.assertRaises(SystemExit) as e:
            self.main("update")
        self.assertEqual((call.call_count, e.exception.code), (1, 1))
        self.kills.assert_called_once_with(41, snj.signal.SIGTERM)
        self.assertEqual(self.runs.call_args_list[-1].args[0][2:], ["restart", snj.UNIT])
        self.runs.reset_mock()
        with self.windows(False), mock.patch.object(snj.subprocess, "call", side_effect=KeyboardInterrupt), \
                self.assertRaises(KeyboardInterrupt):
            self.main("update")
        self.assertEqual(self.runs.call_args_list[-1].args[0][2:], ["restart", snj.UNIT])

    def test_the_engine_step_runs_only_without_a_model(self):
        for configs, calls in (([], 1), (["strata-model.json"], 0)):
            fake = mock.Mock(PREBUILT_URL="https://example.invalid/")
            fake.installed_configs.return_value = configs
            with mock.patch.dict(sys.modules, {"setup": fake}), mock.patch.dict("os.environ"), \
                    contextlib.redirect_stdout(io.StringIO()) as out:
                os.environ.pop("STRATA_PREBUILT_URL", None)
                exec(snj.MEMBER_ENGINE, {})
            self.assertEqual(fake.update_installed_engine.call_args_list,
                             [mock.call("https://example.invalid/")] * calls)
            self.assertEqual(out.getvalue(), "  Updating the engine anyway: a pool member needs no model of its own.\n"
                             * calls)

    def test_an_engine_setup_did_not_install_is_named_once(self):
        built = (self.root / "build-hip" / "strata").resolve()
        built.parent.mkdir()
        built.touch()
        (self.exe.parent / "BUILD.json").write_text("{}")
        for exe, said in ((built, 1), (self.exe, 0)):
            self.node.write_text(json.dumps({"exe": str(exe)}))
            with self.windows(True), mock.patch.object(snj.subprocess, "call") as call:
                out = self.main("update", "--dry-run")
            call.assert_not_called()
            self.assertEqual(out.count(f"stratanet: this PC's engine, {built}, was not installed by setup, so update "
                                       "leaves it as it is. To rebuild it by hand, see Build in docs/AMD_HIP.md.\n"),
                             said)

    def test_outside_a_git_checkout_only_the_engine_is_updated(self):
        (self.root / ".git").rmdir()
        with self.windows(True), mock.patch.object(snj.subprocess, "call", return_value=0) as call:
            out = self.main("update")
        self.assertIn(f"stratanet: {self.root} is not a git checkout, so update gets the newest engine only. For the "
                      "newest code, run this, then stratanet update again:\n    curl.exe -fLO "
                      f"{RELEASES}/stratanet-install.ps1; powershell -ExecutionPolicy RemoteSigned -File "
                      f'stratanet-install.ps1 -Dir "{self.root}"\n', out)
        self.assertEqual(call.call_args_list, [mock.call([sys.executable, "-c", snj.MEMBER_ENGINE],
                                                         cwd=snj.STRATA.parent)])
        with self.windows(False), mock.patch.object(snj.subprocess, "call", return_value=0):
            self.assertIn(f"\n    curl -fLO {RELEASES}/stratanet-install.sh && sh stratanet-install.sh --dir "
                          f"'{self.root}'\n", self.main("update"))


class PathTest(unittest.TestCase):
    """The PATH step with a temporary home and Strata-Net folder; the link, the registry and the broadcast are mocks."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.top = self.root / "Strata-Net"
        for patch in (mock.patch.object(snj, "TOP", self.top),
                      mock.patch.dict("os.environ", {"HOME": str(self.root), "USERPROFILE": str(self.root),
                                                     "LOCALAPPDATA": str(self.root / "local"),
                                                     "PATH": os.pathsep.join(["/usr/bin", "/bin"])})):
            patch.start()
            self.addCleanup(patch.stop)

    def test_linux_links_the_command_into_local_bin_and_says_how_to_reach_that(self):
        link = self.root / ".local" / "bin" / "stratanet"
        with mock.patch.object(snj, "WINDOWS", False), mock.patch.object(Path, "symlink_to", autospec=True) as made, \
                contextlib.redirect_stdout(io.StringIO()) as out:
            snj.on_path(True)
            self.assertFalse(link.parent.exists())
            made.assert_not_called()
            snj.on_path(False)
        made.assert_called_once_with(link, self.top / "stratanet")
        self.assertIn(f"stratanet (dry run): put stratanet on your PATH: link {link} to {self.top / 'stratanet'}\n",
                      out.getvalue())
        self.assertIn(f"{link.parent} is not on your PATH. To add it: echo 'export PATH=\"$HOME/.local/bin:$PATH\"' "
                      ">> ~/.profile, then log in again.\n", out.getvalue())

    def test_a_file_of_the_users_own_is_left_and_a_failed_link_still_ends_well(self):
        link = self.root / ".local" / "bin" / "stratanet"
        link.parent.mkdir(parents=True)
        link.write_text("my own script")
        with mock.patch.object(snj, "WINDOWS", False), contextlib.redirect_stdout(io.StringIO()) as out:
            snj.on_path(False)
        self.assertEqual(link.read_text(), "my own script")
        self.assertEqual(out.getvalue(), f"stratanet: {link} is a file of your own, so it is left alone. This install "
                                         f"runs by its full path: {self.top / 'stratanet'}\n")
        link.unlink()
        with mock.patch.object(snj, "WINDOWS", False), contextlib.redirect_stdout(io.StringIO()) as out, \
                mock.patch.object(Path, "symlink_to", side_effect=PermissionError("Permission denied")):
            snj.on_path(False)
        self.assertIn("stratanet: could not put stratanet on your PATH (Permission denied). It still runs by its full "
                      f"path: {self.top / 'stratanet'}\n", out.getvalue())

    def test_a_link_from_another_install_is_replaced(self):
        link = self.root / ".local" / "bin" / "stratanet"
        link.parent.mkdir(parents=True)
        try:
            link.symlink_to(self.root / "old" / "stratanet")
        except OSError:
            self.skipTest("this PC cannot make symbolic links")
        with mock.patch.object(snj, "WINDOWS", False), contextlib.redirect_stdout(io.StringIO()):
            snj.on_path(False)
        self.assertEqual(Path(os.readlink(link).removeprefix("\\\\?\\")), self.top / "stratanet")

    def test_windows_writes_the_two_launchers_and_adds_their_folder_once(self):
        bin_dir = self.root / "local" / "Strata-Net" / "bin"
        reg = mock.MagicMock(KEY_READ=1, KEY_SET_VALUE=2, REG_EXPAND_SZ=2)
        key = reg.OpenKey.return_value.__enter__.return_value
        reg.QueryValueEx.return_value = ("%USERPROFILE%\\bin;C:\\Tools;", 2)
        with mock.patch.object(snj, "WINDOWS", True), mock.patch.dict(sys.modules, {"winreg": reg}), \
                mock.patch("ctypes.windll", create=True) as windll, contextlib.redirect_stdout(io.StringIO()) as out:
            snj.on_path(True)
            self.assertFalse(bin_dir.exists())
            self.assertEqual(reg.OpenKey.call_args.args[3], 1)
            reg.SetValueEx.assert_not_called()
            snj.on_path(False)
            reg.SetValueEx.assert_called_once_with(key, "Path", 0, 2, f"%USERPROFILE%\\bin;C:\\Tools;{bin_dir}")
            windll.user32.SendMessageTimeoutW.assert_called_once()
            reg.SetValueEx.reset_mock()
            for entry in (f'"{str(bin_dir).upper()}\\"', "%LOCALAPPDATA%\\Strata-Net\\bin"):
                reg.QueryValueEx.return_value = (f"C:\\Tools;{entry}", 2)
                snj.on_path(False)
        reg.SetValueEx.assert_not_called()
        self.assertEqual((bin_dir / "stratanet.cmd").read_bytes().decode(), f'@"{self.top / "stratanet.cmd"}" %*\r\n')
        self.assertEqual((bin_dir / "stratanet").read_text(),
                         f"#!/bin/sh\nexec '{self.top.as_posix()}/stratanet' \"$@\"\n")
        self.assertIn(f"stratanet (dry run): put stratanet on your PATH: write {bin_dir / 'stratanet.cmd'}\n",
                      out.getvalue())
        self.assertIn(f"stratanet (dry run): put stratanet on your PATH: add {bin_dir} to it\n", out.getvalue())
        self.assertEqual(out.getvalue().count("Open a new terminal to use stratanet from any folder.\n"), 1)
        self.assertEqual(out.getvalue().count(": write "), 4)


class LauncherTest(unittest.TestCase):
    """The top folder's launchers, run for real in a temporary copy whose tool only prints what it got."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.top = self.root / "Strata-Net"
        (self.top / "terminal" / "tools").mkdir(parents=True)
        for name in ("stratanet", "stratanet.cmd"):
            shutil.copy(snj.TOP / name, self.top / name)
        (self.top / "terminal" / "tools" / "strata_net_join.py").write_text(
            "import os, sys\nprint(os.environ.get('STRATANET_COMMAND'), *sys.argv[1:])\nsys.exit(3)\n")

    @unittest.skipIf(os.name == "nt" or not shutil.which("sh"), "needs sh and symbolic links")
    def test_the_sh_launcher_works_through_a_link(self):
        python = self.top / "terminal" / ".venv" / "bin" / "python"
        python.parent.mkdir(parents=True)
        python.symlink_to(sys.executable)
        link = self.root / "bin" / "stratanet"
        link.parent.mkdir()
        link.symlink_to(os.path.relpath(self.top / "stratanet", link.parent))
        r = subprocess.run(["sh", str(link), "join", "a b"], capture_output=True, text=True, cwd=self.root)
        self.assertEqual((r.returncode, r.stdout), (3, "1 join a b\n"))

    @unittest.skipUnless(os.name == "nt", "cmd.exe")
    def test_the_cmd_launcher_keeps_a_bracket_and_the_exit_code(self):
        venv.create(self.top / "terminal" / ".venv", with_pip=False)
        r = subprocess.run(["cmd", "/c", str(self.top / "stratanet.cmd"), "join", "--data-dir", "D:\\Data(1)"],
                           capture_output=True, text=True, cwd=self.root)
        self.assertEqual((r.returncode, r.stdout), (3, "1 join --data-dir D:\\Data(1)\n"))

    def without_python(self, launcher: list[str], setup: str, env: dict | None = None) -> None:
        """No Python environment: a join goes to setup with --member (a fake that prints what it got), its dry run
        and any other word do not.  Its input stays open, so a setup that waits for a key would time out."""
        def launch(*args: str) -> subprocess.CompletedProcess:
            p = subprocess.Popen([*launcher, *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE, text=True, cwd=self.root, env=env)
            try:
                p.wait(timeout=60)
            finally:
                out, err = p.communicate()
            return subprocess.CompletedProcess(p.args, p.returncode, out, err)
        r = launch("join", INVITE)
        self.assertEqual(r.returncode, 4, r.stderr)
        self.assertIn("stratanet: first join on this PC: making the Python environment in ", r.stdout)
        self.assertIn(f"{setup} --member join {INVITE}\n", r.stdout)
        r = launch(INVITE, "--dry-run")
        self.assertEqual(r.returncode, 0)
        self.assertIn("stratanet (dry run): make the Python environment in ", r.stdout)
        self.assertNotIn(setup, r.stdout.replace(f"with {setup}", ""))
        r = launch("status")
        self.assertEqual((r.returncode, r.stdout), (1, ""))
        self.assertIn("stratanet: Strata-Net is not set up on this PC yet", r.stderr)

    @unittest.skipIf(os.name == "nt" or not shutil.which("sh"), "needs a POSIX sh")
    def test_the_sh_launcher_hands_a_first_join_to_setup_and_stops_on_a_mac(self):
        (self.top / "setup.sh").write_text('echo "./setup.sh $*"\nexit 4\n', newline="")
        self.without_python(["sh", (self.top / "stratanet").as_posix()], "./setup.sh", fake_uname(self.root, "Linux"))
        r = subprocess.run(["sh", (self.top / "stratanet").as_posix(), "join", INVITE], capture_output=True, text=True,
                           env=fake_uname(self.root, "Darwin"))
        self.assertEqual((r.returncode, r.stdout, r.stderr), (1, "", "stratanet: a Mac cannot be a pool member yet: "
                                                                     "its engine cannot serve layers for a pool.\n"))
        env = fake_uname(self.root, "Linux")
        for name in ("python3", "python"):
            (self.root / "fake-bin" / name).write_text("#!/bin/sh\nexit 1\n", newline="")
            (self.root / "fake-bin" / name).chmod(0o755)
        r = subprocess.run(["sh", (self.top / "stratanet").as_posix(), "join", INVITE], capture_output=True, text=True,
                           env=env)
        self.assertIn("\nstratanet: there is no Python 3.10 or newer with venv here, so ./setup.sh installs it with "
                      "sudo and may ask for your password once.\n./setup.sh --member", r.stdout)

    def test_setup_member_runs_this_tool_in_setups_python(self):
        import setup
        with mock.patch.object(sys, "argv", ["setup.py", "--member", "join", INVITE]), \
                mock.patch.object(setup.subprocess, "call", return_value=5) as call:
            self.assertEqual(setup.main(), 5)
        call.assert_called_once_with([sys.executable, str(Path(snj.__file__).resolve()), "join", INVITE])

    @unittest.skipUnless(os.name == "nt", "cmd.exe")
    def test_the_cmd_launcher_hands_a_first_join_to_start_here(self):
        (self.top / "START-HERE.bat").write_text("@echo START-HERE.bat %*\r\n@pause\r\n@exit /b 4\r\n", newline="")
        self.without_python(["cmd", "/c", str(self.top / "stratanet.cmd")], "START-HERE.bat")


def fake_uname(root: Path, system: str) -> dict:
    """The environment with a uname first on the PATH that says `system`."""
    bin_dir = root / "fake-bin"
    bin_dir.mkdir(exist_ok=True)
    (bin_dir / "uname").write_text(f"#!/bin/sh\necho {system}\n", newline="")
    (bin_dir / "uname").chmod(0o755)
    return {**os.environ, "PATH": str(bin_dir) + os.pathsep + os.environ["PATH"]}


class InstallScriptTest(unittest.TestCase):
    """tools/stratanet-install.sh and .ps1 against a release in a temporary folder (--from), installing into another
    one (--dir).  The archive's stratanet only prints what it got."""

    SCRIPTS = snj.TOP / "tools"

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.release = self.root / "release"
        self.release.mkdir()
        self.dir = self.root / "Strata-Net"
        archive = self.release / "strata-net.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            for name, text in (("LINK_VERSION", "0.1.74-net.1\n"), ("stratanet", 'echo "stratanet $*"\n'),
                               ("stratanet.cmd", "@echo stratanet.cmd %*\r\n")):
                data = text.encode()
                info = tarfile.TarInfo(f"Strata-Net/{name}")
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
        self.sum = hashlib.sha256(archive.read_bytes()).hexdigest()
        self.write_sums(self.sum)

    def write_sums(self, sha: str) -> None:
        (self.release / "SHA256.txt").write_text(f"{'0' * 64} *strata-linux-x64.zip\n{sha} *strata-net.tar.gz\n")

    def check(self, run, joined: str, shown: str) -> None:
        """Installs and joins with the extra options, installs alone without a line, and a wrong checksum installs
        nothing."""
        r = run(INVITE, "--max-vram", "8")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn(f"Strata-Net 0.1.74-net.1 is in {shown} (checked against SHA256.txt).\n", r.stdout)
        self.assertTrue(r.stdout.endswith(f"{joined} join {INVITE} --max-vram 8\n"), r.stdout)
        r = run()
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("To join a pool: ", r.stdout)
        self.assertNotIn(f"\n{joined} join", r.stdout)
        shutil.rmtree(self.dir)
        self.write_sums("1" * 64)
        r = run(INVITE)
        self.assertEqual(r.returncode, 1)
        self.assertIn("stratanet: strata-net.tar.gz does not match the release's SHA256.txt. Nothing was installed.",
                      r.stderr)
        self.assertFalse(self.dir.exists())

    @unittest.skipIf(os.name == "nt" or not (shutil.which("sh") and shutil.which("sha256sum") and shutil.which("tar")),
                     "needs a POSIX sh")
    def test_the_sh_script(self):
        script = (self.SCRIPTS / "stratanet-install.sh").as_posix()
        env = fake_uname(self.root, "Linux")

        def run(*args: str) -> subprocess.CompletedProcess:
            return subprocess.run(["sh", script, *args[1:], "--dir", self.dir.as_posix(), "--from",
                                   self.release.as_posix(), *args[:1]], capture_output=True, text=True, env=env)
        self.check(run, "stratanet", self.dir.as_posix())
        r = subprocess.run(["sh", script, INVITE], capture_output=True, text=True, env=fake_uname(self.root, "Darwin"))
        self.assertEqual((r.returncode, r.stderr), (1, "stratanet: a Mac cannot be a pool member yet: its engine "
                                                       "cannot serve layers for a pool.\n"))
        r = subprocess.run(["sh", script, "--dry-run", INVITE, "--max-vram", "8"], capture_output=True, text=True,
                           env={**fake_uname(self.root, "Linux"), "HOME": self.root.as_posix(), "XDG_DATA_HOME": ""})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertRegex(r.stdout, (
            rf"^stratanet \(dry run\): download SHA256.txt and strata-net.tar.gz from {RELEASES}, check the archive, "
            r"unpack it into (\S+)/\.local/share/strata-net\n"
            r"stratanet \(dry run\): then run: sh \1/\.local/share/strata-net/stratanet join "
            rf"{INVITE} --max-vram 8\n$"))
        self.assertFalse((self.root / ".local").exists())

    @unittest.skipUnless(os.name == "nt", "Windows PowerShell")
    def test_the_powershell_script(self):
        script = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                  str(self.SCRIPTS / "stratanet-install.ps1")]

        def run(*args: str) -> subprocess.CompletedProcess:
            return subprocess.run([*script, *args[1:], "-Dir", str(self.dir), "-From", str(self.release), *args[:1]],
                                  capture_output=True, text=True)
        self.check(run, "stratanet.cmd", str(self.dir))
        r = subprocess.run([*script, INVITE, "--data-dir", "D:\\models", "--dry-run"], capture_output=True, text=True,
                           env={**os.environ, "LOCALAPPDATA": str(self.root)})
        folder = self.root / "Programs" / "Strata-Net"
        self.assertEqual((r.returncode, r.stdout), (0, (
            f"stratanet (dry run): download SHA256.txt and strata-net.tar.gz from {RELEASES}, check the archive, "
            f"unpack it into {folder}\nstratanet (dry run): then run: & \"{folder / 'stratanet.cmd'}\" join {INVITE} "
            "--data-dir D:\\models\n")))
        self.assertFalse(folder.exists())


class TimeoutTest(ToolCase):
    def test_a_join_that_times_out_names_the_port_and_the_owners_lines(self):
        with mock.patch.object(sj, "ensure_key"), mock.patch.object(sj, "default_address", return_value="192.0.2.5"), \
                mock.patch.object(sj.http.client.HTTPSConnection, "connect", side_effect=TimeoutError("timed out")), \
                self.assertRaises(SystemExit) as e:
            sj.join_command(INVITE, self.node)
        self.assertEqual(str(e.exception), (
            "stage_join: the main PC did not answer on port 7839. Most likely its firewall drops that port. Its owner "
            "lets this PC in once with one of these lines, then you run this again:\n"
            "    Linux:    sudo ufw allow proto tcp from 192.0.2.5 to any port 7839\n"
            "    Windows (PowerShell as administrator):  New-NetFirewallRule -DisplayName \"Strata-Net join\" "
            "-Direction Inbound -Protocol TCP -LocalPort 7839 -RemoteAddress 192.0.2.5 -Action Allow"))


if __name__ == "__main__":
    unittest.main()
