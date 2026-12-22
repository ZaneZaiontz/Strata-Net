"""The stratanet command: lends this PC to someone's pool in one command (docs/POOLS.md, steps 2 and 3), from any
folder.  Run through stratanet (Linux) or stratanet.cmd (Windows) in the Strata-Net folder, where START-HERE.bat is,
or by name from any folder: a join, resume or update puts it on the PATH.  strata-net-join.sh and strata-net-join.cmd
run it too.

    stratanet join LINE [--address HOST]      join the pool, start the agent now and each time you log in
        [--data-dir DIR] [--download]         where this PC keeps models, and downloads onto it (node.json)
        [--max-vram GB] [--max-ram GB]        the most VRAM and RAM this PC lends the pool (node.json)
    stratanet limit [--max-vram GB] [--max-ram GB]
                                              change those later (0 takes a limit away), or show them
    stratanet pause                           stop the agent, and its start at login
    stratanet resume                          start it again, now and at login
    stratanet leave                           pause, and stop taking orders from the pool's main PC
    stratanet status                          show this PC's pool, agent, limits, data folder and engine
    stratanet update                          get the newest engine, and the newest code in a git checkout
    stratanet --version                       show this install's Strata-Net and engine versions
    --dry-run                                 print each step, and what it writes, instead of doing it

Any other command goes to this install's strata command: stratanet serve runs strata serve.

It checks that setup ran here (the engine and its libraries), and on a PC where setup never ran it first installs
what a member needs (install_member).  Where the engine is a release's, a join and an update also get that release's
engine for NemoChonk models, when it has one (get_nemochonk).  Then it joins as tools/stage_join.py join does, and
starts the agent (tools/stage_node.py ~/strata-node/node.json) without an administrator: from a .cmd file in the
user's Startup folder (%APPDATA%/Microsoft/Windows/Start Menu/Programs/Startup) on Windows, from a systemd user unit
($XDG_CONFIG_HOME/systemd/user, else ~/.config/systemd/user) on Linux.  The Windows firewall rule and Linux's
lingering (without it the user unit stops at logout) need an administrator, so they are only printed, for the user
to run.
"""
from __future__ import annotations

import sys
if sys.platform == "win32":
    sys.modules["_wmi"] = None

import argparse
import getpass
import ipaddress
import json
import ntpath
import os
import re
import shutil
import signal
import subprocess
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage_join  # noqa: E402

WINDOWS = os.name == "nt"
MAC = sys.platform == "darwin"
UNIT = "strata-net-agent.service"
LAUNCHER = "Strata-Net agent.cmd"
WORKER_PORT = 7841
TAILNET = ipaddress.ip_network("100.64.0.0/10")
LINGER_DIR = Path("/var/lib/systemd/linger")
CUDA12_OLDEST_ARCH = 60
TOP = Path(__file__).resolve().parents[2]
BUILT = TOP / "build-hip"
STRATA = TOP / "terminal" / "strata.py"
CLUSTER = STRATA.parent / "pool" / "cluster.json"
MEMBER_ENGINE = ("import os, setup\n"
                 "if not setup.installed_configs():\n"
                 "    print('  Updating the engine anyway: a pool member needs no model of its own.')\n"
                 "    setup.update_installed_engine(os.environ.get('STRATA_PREBUILT_URL', setup.PREBUILT_URL))\n"
                 "import sys\n"
                 "sys.path.insert(0, 'tools')\n"
                 "import strata_net_join\n"
                 "strata_net_join.get_nemochonk(strata_net_join.node_json())\n")
NEMOCHONK = "strata-nemochonk"
NEMOCHONK_BUILD = "BUILD-nemochonk.json"
WORDS = ("join", "limit", "pause", "resume", "leave", "status", "update")


def tool() -> str:
    """How the user runs this tool."""
    return "stratanet"


def node_json() -> Path:
    """The node.json stage_join.py join writes by default."""
    return Path.home() / "strata-node" / "node.json"


def autostart_file() -> Path:
    """The file that starts the agent at login: the launcher in the Startup folder, or the systemd user unit."""
    if WINDOWS:
        return Path(os.environ["APPDATA"], "Microsoft", "Windows", "Start Menu", "Programs", "Startup", LAUNCHER)
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config", "systemd", "user", UNIT)


def autostart_text(node: Path) -> str:
    """The launcher (a minimized window titled "Strata-Net agent") or the unit that runs this PC's agent."""
    argv = [sys.executable, str(Path(__file__).with_name("stage_node.py")), str(node)]
    if WINDOWS:
        quoted = " ".join(f'"{a}"'.replace("%", "%%") for a in argv)
        return (f"@echo off\r\nrem Starts this PC's Strata-Net pool agent when you log in. \"{tool()} pause\" removes "
                f"this file.\r\nchcp 65001 >nul\r\nstart \"Strata-Net agent\" /min {quoted}\r\n")
    quoted = " ".join('"' + a.replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%").replace("$", "$$") + '"'
                      for a in argv)
    return (f"[Unit]\nDescription=Strata-Net pool agent (\"{tool()} pause\" removes it)\n\n[Service]\n"
            f"ExecStart={quoted}\nRestart=on-failure\nRestartSec=10\n\n[Install]\nWantedBy=default.target\n")


def step(dry: bool, what: str, do=None) -> None:
    """Says what this tool does next and does it (`do`), unless this is a dry run."""
    print(f"stratanet{' (dry run)' if dry else ''}: {what}", flush=True)
    if not dry and do is not None:
        do()


def run(argv: list[str]) -> None:
    """Runs a command; one plain line and the end of this tool when it fails."""
    r = subprocess.run(argv, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"stratanet: {' '.join(argv)} failed: {(r.stderr or r.stdout).strip()}")


def systemctl(dry: bool, *args: str) -> None:
    step(dry, f"systemctl --user {' '.join(args)}", lambda: run(["systemctl", "--user", *args]))


def agent_pids(node: Path) -> list[int]:
    """The processes running the agent with node.json `node`, read from the command lines (CIM on Windows, ps on
    Linux), so an agent started by hand counts as well as the one the login start runs."""
    argv = (["powershell", "-NoProfile", "-Command",
             "Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | "
             "ForEach-Object { \"$($_.ProcessId) $($_.CommandLine)\" }"] if WINDOWS else ["ps", "-eo", "pid=,args="])
    try:
        out = subprocess.run(argv, capture_output=True, text=True).stdout
    except OSError:
        return []
    return [int(line.split(None, 1)[0]) for line in out.splitlines() if "stage_node.py" in line and str(node) in line]


def agent_running(node: Path) -> bool:
    """Whether this PC's agent runs (agent_pids)."""
    return bool(agent_pids(node))


def stop(dry: bool, node: Path) -> None:
    """Stops the agent now, the login start's and one started by hand; its start at login stays."""
    if not WINDOWS and autostart_file().exists():
        systemctl(dry, "stop", UNIT)
    step(dry, "stop the agent if it runs", lambda: end_agent(node))


def end_agent(node: Path) -> None:
    """Ends the agent and its workers: taskkill on Windows, SIGTERM on Linux (the agent stops its workers then).  A
    venv's python.exe runs the agent as its child, so a later pid can be gone already: that is not an error."""
    for pid in agent_pids(node):
        if WINDOWS:
            subprocess.run(["taskkill", "/pid", str(pid), "/t", "/f"], capture_output=True)
        else:
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass


def missing(node: Path, exe: Path | None = None) -> str | None:
    """What setup has not put on this PC yet, None when nothing is missing (engine_says)."""
    started, said = engine_says(node, exe)
    return None if started else said


def engine_says(node: Path, exe: Path | None = None) -> tuple[bool, str]:
    """Whether the engine (`exe`, else node.json's) starts here, and what it said: asked of the engine itself
    (`--version` with the library folders on the loader path), so a CUDA build and an AMD (HIP) build are judged
    alike.  When it does not start, what is missing: the engine, or the end of what it or the loader said."""
    cfg, _, exe = stage_join.node_paths(node, exe)
    if not exe.exists():
        return False, f"no engine at {exe}"
    dirs = list(dict.fromkeys([*(cfg or {}).get("lib_dirs", []), *stage_join.engine_libs(exe)]))
    env = stage_join.stage_node.with_libs(dict(os.environ), dirs)
    try:
        r = subprocess.run([str(exe), "--version"], capture_output=True, text=True, env=env, timeout=stage_join.KEYGEN_S)
    except (OSError, subprocess.TimeoutExpired) as e:
        return False, f"{exe} --version did not run: {e}"
    said = (r.stderr or r.stdout or "").strip()
    if r.returncode == 0:
        return True, said
    return False, (f"the engine does not start with the libraries in {', '.join(dirs)}"
                   + (f": {said[-300:]}" if said else f", exit {r.returncode}"))


def own_engines() -> list[Path]:
    """This install's engines, as setup lays them out: engine/ (CUDA 13), then engine-cuda12/ (setup.ENGINE12_DIR)."""
    import setup

    own = stage_join.default_exe()
    return [own, own.parent.parent / setup.ENGINE12_DIR / own.name]


def engine_for(node: Path) -> Path | None:
    """The engine a join names in a new node.json: None when node.json names one already (the lender's is kept), else
    the first of this install's engines (own_engines) and the checkout's own AMD build (BUILT: docs/AMD_HIP.md builds
    it there) that starts here (missing), else this install's."""
    cfg = stage_join.node_paths(node)[0]
    if (cfg or {}).get("exe"):
        return None
    own = own_engines()
    return next((e for e in (*own, BUILT / own[0].name) if missing(node, e) is None), own[0])


def build_facts(record: Path) -> dict:
    """What an engine's BUILD.json says; {} when it is not there or cannot be read."""
    try:
        return json.loads(record.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def from_release(exe: Path) -> bool:
    """Whether setup installed `exe` from a release (source "release" in the BUILD.json beside it), so a member install
    may finish what a first join started."""
    return build_facts(exe.parent / "BUILD.json").get("source") == "release"


def release_file(setup, base: str, name: str, method: str = "GET"):
    """The answer for `name` in Strata-Net's release at `base`, through setup's network rule."""
    req = urllib.request.Request(base + name, method=method, headers={"User-Agent": "strata-setup"})
    return setup._urlopen(req, timeout=60)


def release_sums(setup) -> tuple[str, dict]:
    """The release the engine comes from (setup.prebuilt_bases: this checkout's own, else the latest) and its
    SHA256.txt as {file: sha256}.  SystemExit when no release answers."""
    for base in setup.prebuilt_bases(setup.PREBUILT_URL):
        try:
            return base, sums_at(setup, base)
        except OSError:
            continue
    sys.exit("stratanet: Strata-Net's release cannot be reached (no internet, or GitHub refused): run this again "
             "later.")


def sums_at(setup, base: str) -> dict:
    """The SHA256.txt of the release at `base` as {file: sha256}."""
    with release_file(setup, base, "SHA256.txt") as r:
        text = r.read().decode("utf-8")
    return {m[2]: m[1].lower() for m in re.finditer(r"(?m)^([0-9a-fA-F]{64}) [ *](\S+?)\s*$", text)}


def download_checked(setup, url: str, z: Path, sha: str, what: str) -> None:
    """Downloads `url` to `z`.  SystemExit, with the file deleted, when its SHA-256 is not `sha`."""
    setup.download(url, z, what)
    got = setup._hash_file(z, z.stat().st_size)
    if got != sha:
        setup.drop_download(z)
        sys.exit(f"stratanet: {z.name} does not match the release's SHA256.txt ({got}, not {sha}). It was "
                 "deleted and nothing was installed.")


def install_member() -> None:
    """Installs what a pool member needs on a PC where setup never ran, and no model: the ready-made engine for its
    NVIDIA card, CUDA 13 or 12 as setup.cuda_choice picks (get_engine), and NVIDIA's CUDA libraries, with setup's own
    functions.  An engine that is already there, from a first join that stopped part way, is not downloaded again.
    The launchers have made the Python environment by then (setup.sh or START-HERE.bat --member)."""
    import setup

    gpu = setup.update_engine_gpu()
    if gpu is None:
        sys.exit("stratanet: no NVIDIA card here, and Strata-Net's ready-made engines are for NVIDIA cards. For an AMD "
                 "card, build the engine as docs/AMD_HIP.md says, then run this again.")
    driver = setup.driver_major(gpu)
    if driver < setup.CUDA12_COMPAT_DRIVER:
        sys.exit(f"stratanet: the NVIDIA driver {gpu.get('driver')} is too old for the ready-made engines, which "
                 f"need {setup.CUDA12_COMPAT_DRIVER} or newer: update it from https://www.nvidia.com/drivers, then run "
                 "this again.")
    if int(gpu["arch"]) < CUDA12_OLDEST_ARCH:
        sys.exit(f"stratanet: this PC's card ({gpu['name']}) is too old for the ready-made engines. "
                 "docs/OLDER_GPUS.md says what runs on it.")
    toolkit = setup.cuda_choice([gpu["arch"]], driver=driver)[0]
    libs = f"NVIDIA's CUDA {toolkit} libraries (about {0.7 if toolkit == 12 else 0.4} GB, with pip)"
    if (setup.engine_dir(toolkit) / stage_join.default_exe().name).exists():
        print(f"The engine is already here. Getting {libs}.", flush=True)
    else:
        get_engine(setup, gpu, toolkit, libs)
    setup.pip_cuda_libs(toolkit)
    if not setup.prebuilt_runs(setup.engine_dir(toolkit), toolkit):
        sys.exit("stratanet: the engine does not start on this PC (the lines above say why).")


def get_engine(setup, gpu: dict, toolkit: int, libs: str) -> None:
    """Downloads the ready-made CUDA `toolkit` engine for `gpu` from Strata-Net's release (release_sums) and checks it
    against that release's SHA256.txt before setup unpacks it (setup.get_prebuilt).  setup's own check of the same
    file against GitHub's API is skipped: it would only repeat this one, or warn when the API is rate limited.  Exits
    with one line when the release has no such engine or the download does not match."""
    base, sums = release_sums(setup)
    asset = setup.CUDA12_ASSET if toolkit == 12 else setup.PREBUILT_ASSET
    if asset not in sums and toolkit == 12:
        sys.exit(f"stratanet: this PC needs the CUDA 12 engine (for its {gpu['name']} with driver "
                 f"{gpu.get('driver')}), and Strata-Net's release has no {asset}. docs/OLDER_GPUS.md says how to "
                 "build it.")
    if asset not in sums:
        sys.exit(f"stratanet: {base}SHA256.txt has no line for {asset}, so it cannot be checked. Nothing was "
                 "installed.")
    try:
        with release_file(setup, base, asset, "HEAD") as r:
            size = int(r.headers.get("Content-Length") or 0)
    except OSError as e:
        sys.exit(f"stratanet: {base}{asset} cannot be reached ({e}).")
    print(f"Downloading the engine, {asset}{f' ({size / 1e6:.0f} MB)' if size else ''}, from {base}, then {libs}. "
          "No model.", flush=True)
    z = setup.engine_dir(toolkit) / asset
    download_checked(setup, base + asset, z, sums[asset], "Strata engine")
    checked, setup.verify_engine_archive = setup.verify_engine_archive, lambda *args: None
    try:
        got = setup.get_prebuilt(base, gpu, "none", toolkit=toolkit)
    finally:
        setup.verify_engine_archive = checked
    if got is None:
        sys.exit("stratanet: setup did not install the engine (the lines above say why).")


def nemochonk_program() -> Path:
    """Where this install's NemoChonk engine goes: beside its first engine."""
    own = stage_join.default_exe()
    return own.with_name(NEMOCHONK + own.suffix)


def get_nemochonk(node: Path) -> None:
    """Gets the second engine, for NemoChonk GGUF models, from the release this install's engine is from
    (install_nemochonk) and names it in a node.json without a "nemochonk" block.  Only for a PC whose node.json runs
    that engine, a CUDA 13 one from a release, and for a pool's main PC without a node.json (CLUSTER): there a line
    says where the program is, since a run config is the owner's to write.  A block of the owner's stays: with another
    program nothing is downloaded, and null keeps this engine off the PC.  A failure is one line, and what was here
    stays."""
    try:
        cfg, _, exe = stage_join.node_paths(node)
        own = stage_join.default_exe()
        link = build_facts(own.parent / "BUILD.json").get("link")
        if exe.resolve() != own.resolve() or not from_release(own) or not link:
            return
        program = nemochonk_program()
        if cfg is None:
            if CLUSTER.exists() and install_nemochonk(program, link, stage_join.engine_libs(own)):
                print(f"stratanet: the NemoChonk engine is at {program}. Put that path as \"exe\" in the run config "
                      "of a NemoChonk model.")
            return
        block = cfg.get("nemochonk", {"exe": str(program)})
        if block is None:
            return
        if Path(block["exe"]).resolve() != program.resolve():
            print(f"stratanet: node.json names a NemoChonk engine of your own, {block['exe']}, so it is left as it is.")
            return
        if not install_nemochonk(program, link, cfg.get("lib_dirs", [])):
            return
        if "nemochonk" not in cfg:
            step(False, f"write {node}: this PC can serve NemoChonk models too, with {program}",
                 lambda: stage_join.write_json(node, {**cfg, "nemochonk": block}))
    except (Exception, SystemExit) as e:
        why = "the lines above say why" if str(e) == "1" else str(e).removeprefix("stratanet: ")
        print(f"stratanet: the NemoChonk engine was not updated, and what was here is kept: {why}")


def install_nemochonk(program: Path, link: str, lib_dirs: list[str]) -> bool:
    """Puts release `link`'s NemoChonk engine at `program`, beside this install's engine, when it is not there yet:
    checked against the release's SHA256.txt, and started once with `lib_dirs`, as the agent starts it.  Its BUILD.json
    becomes NEMOCHONK_BUILD.  False when that release has none, or cannot be reached and none was ever here."""
    import setup

    eng, there = program.parent, program.exists()
    if there and build_facts(eng / NEMOCHONK_BUILD).get("link") == link:
        return True
    base = setup.PREBUILT_TAG_URL.format(version=link)
    asset = f"{NEMOCHONK}-gguf-{'windows' if WINDOWS else 'linux'}-x64.zip"
    try:
        sums = sums_at(setup, base)
    except OSError:
        if there:
            raise
        return False
    if asset not in sums:
        return False
    print(f"Downloading the engine for NemoChonk models, {asset}, from {base}.", flush=True)
    z, new = eng / asset, eng / "_nemochonk"
    download_checked(setup, base + asset, z, sums[asset], "NemoChonk engine")
    shutil.rmtree(new, ignore_errors=True)
    try:
        with zipfile.ZipFile(z) as f:
            f.extractall(new)
        (new / "BUILD.json").rename(new / NEMOCHONK_BUILD)
        (new / program.name).chmod(0o755)
        said = stage_join.stage_node.program_version(str(new / program.name), lib_dirs)
        if said != link:
            sys.exit(f"{asset} does not start on this PC" if said is None else f"{asset} is release {said}, not {link}")
        put_beside(new, eng, eng / setup.PREVIOUS_ENGINE)
    finally:
        shutil.rmtree(new, ignore_errors=True)
        setup.drop_download(z)
    return True


def put_beside(new: Path, eng: Path, prev: Path) -> None:
    """Moves the files in `new` into the engine folder, NEMOCHONK_BUILD last.  Those they replace go to `prev`, beside
    the engine setup keeps there, so setup.py --rollback-engine brings both back; on an error they return at once."""
    prev.mkdir(exist_ok=True)
    moved = []
    try:
        for p in sorted(new.iterdir(), key=lambda p: p.name == NEMOCHONK_BUILD):
            if (eng / p.name).exists():
                (eng / p.name).replace(prev / p.name)
                moved.append(p.name)
            p.replace(eng / p.name)
    except OSError:
        for name in moved:
            (prev / name).replace(eng / name)
        raise


def firewall_line(node: Path) -> str:
    """The rule an administrator adds once on Windows so the pool reaches this PC's agent and worker."""
    cfg = stage_join.node_paths(node)[0] or {}
    try:
        tailnet = ipaddress.ip_address(cfg.get("bind") or "0.0.0.0") in TAILNET
    except ValueError:
        tailnet = False
    return (f"New-NetFirewallRule -DisplayName \"Strata-Net pool\" -Direction Inbound -Protocol TCP -LocalPort "
            f"{cfg.get('agent_port', stage_join.AGENT_PORT)},{WORKER_PORT} -RemoteAddress "
            f"{TAILNET if tailnet else 'LocalSubnet'} -Action Allow")


def start(dry: bool, node: Path) -> None:
    """Makes the agent start at login, then starts it now (a running one is stopped first, so it reads node.json).  On
    Linux without lingering the user unit stops at logout, so the line that turns it on is printed (it needs root)."""
    f = autostart_file()
    step(dry, f"start the agent each time you log in: write {f}",
         lambda: (f.parent.mkdir(parents=True, exist_ok=True),
                  f.write_text(autostart_text(node), encoding="utf-8", newline="")))
    if WINDOWS:
        stop(dry, node)
        step(dry, "start the agent now, in a minimized window", lambda: os.startfile(f))
        return
    for args in (("daemon-reload",), ("enable", UNIT), ("restart", UNIT)):
        systemctl(dry, *args)
    if linger_line():
        print(f"\n{linger_line()}\n")


def linger_line() -> str:
    """Linux: the line that keeps the agent running after logout (lingering, it needs root); "" when it is on."""
    user = getpass.getuser()
    return "" if (LINGER_DIR / user).exists() else ("Linux: the agent stops when you log out. To keep it running, "
                                                    f"once, as root:\n    sudo loginctl enable-linger {user}")


def field_text(key: str, value) -> str:
    """A node.json field as the dry run says it: a list joined, "env" as NAME=value pairs ("none" when empty)."""
    if key == "env":
        return ", ".join(f"{k}={v}" for k, v in value.items()) or "none"
    return ", ".join(value) if isinstance(value, list) else str(value)


def node_plan(node: Path, settings: dict, exe: Path | None = None) -> list[str]:
    """What a join writes on this PC, for the dry run, in its order: the key, then node.json with each field (the
    fields it changes and the engine it names when there is one), then whether downloads are on and where models go.
    `exe`: the engine a new node.json names (engine_for)."""
    cfg, d, exe = stage_join.node_paths(node, exe)
    key = f"{'keep' if (d / 'cert.pem').exists() else 'make'} this PC's key in {d}"
    if cfg is None:
        fields = stage_join.new_node(node, d, exe, "the address the join goes out on", settings)
        said = f"write {node}:" + "".join(f"\n    {k}: {field_text(k, v)}" for k, v in fields.items())
    else:
        fields = {**cfg, **settings}
        said = (f"keep {node}, exe: {exe}, env: {field_text('env', cfg.get('env') or {})}"
                + "".join(f", {k}: {v}" for k, v in settings.items())
                + ", bind: the address the join goes out on, when it names another")
    downloads = "off" if fields.get("allow_fetch", True) is False else "on"
    return [key, said, f"downloads {downloads}, models in {fields.get('data_dir') or node.parent / 'shipped'}"]


def data_folder(node: Path, settings: dict) -> tuple[Path, Path | None]:
    """Where a join keeps the pool's files (--data-dir, else node.json's, else beside it), and the nearest folder of
    that path that exists (None when none does), which is what gets checked, so nothing is made yet."""
    folder = Path(settings.get("data_dir") or (stage_join.node_paths(node)[0] or {}).get("data_dir")
                  or node.parent / "shipped")
    return folder, next((p for p in (folder, *folder.parents) if p.exists()), None)


def data_line(node: Path, settings: dict) -> str:
    """The data folder (data_folder) and its drive's free GB; SystemExit when this PC cannot write there."""
    folder, base = data_folder(node, settings)
    drive = base and stage_join.stage_node.drive_info(str(base))
    if not drive or not drive["writable"]:
        sys.exit(f"stratanet: this PC cannot write in {folder}: choose another folder with --data-dir.")
    return f"Files for the pool go in {folder}: {drive['free_mib'] / 1024:.0f} GB free on that drive."


def downloads_line(node: Path, settings: dict) -> str:
    """Whether the join leaves downloads onto this PC on (--download, else node.json's; off in a new one)."""
    cfg = stage_join.node_paths(node)[0]
    on = settings.get("allow_fetch", cfg.get("allow_fetch", True) if cfg else False)
    return ("Downloads: on. The pool's owner can download a whole model onto this PC." if on else
            "Downloads: off. The pool copies the layers this PC needs.")


def pause(dry: bool, node: Path) -> None:
    """Stops the agent and takes its start at login away."""
    f = autostart_file()
    if WINDOWS:
        stop(dry, node)
    elif f.exists():
        systemctl(dry, "disable", "--now", UNIT)
    step(dry, f"remove {f}", lambda: f.unlink(missing_ok=True))
    if not WINDOWS:
        systemctl(dry, "daemon-reload")


def limit(dry: bool, node: Path, max_vram: float | None, max_ram: float | None) -> None:
    """Sets the most VRAM and RAM this PC lends in node.json, "max_vram_gb" and "max_ram_gb" (0 takes one away), or
    says them when neither is given.  The agent reads them again at each worker start (stage_node.lent), so it needs
    no restart; a worker running now keeps its size until it starts again."""
    cfg = stage_join.node_paths(node)[0]
    if cfg is None:
        sys.exit(f"stratanet: this PC is in no pool yet: run {tool()} join with the pool owner's line")
    new = dict(cfg)
    for key, gb in (("max_vram_gb", max_vram), ("max_ram_gb", max_ram)):
        if gb == 0:
            new.pop(key, None)
        elif gb:
            new[key] = gb
    said = limits_text(new)
    if new == cfg:
        print(f"This PC lends the pool at most: {said}.")
        return
    step(dry, f"write {node}: lend the pool at most {said}", lambda: stage_join.write_json(node, new))


def on_path(dry: bool) -> None:
    """Puts stratanet on this user's PATH, without an administrator, when it is not there yet (link_command on Linux,
    add_user_path on Windows).  Best effort: when it cannot, one line says why, and the command it ran for still
    ends as a success."""
    try:
        if WINDOWS:
            add_user_path(dry)
        else:
            link_command(dry)
    except (OSError, ValueError) as e:
        print(f"stratanet: could not put stratanet on your PATH ({e}). It still runs by its full path: "
              f"{TOP / ('stratanet.cmd' if WINDOWS else 'stratanet')}")


def link_command(dry: bool) -> None:
    """Linux: a link to this install's stratanet in ~/.local/bin, and the line that adds that folder when the PATH
    lacks it.  A link there is replaced, so the newest install wins; a file of the user's own is left alone."""
    link, target = Path.home() / ".local" / "bin" / "stratanet", TOP / "stratanet"
    if link.resolve() == target.resolve():
        return
    if link.exists() and not link.is_symlink():
        print(f"stratanet: {link} is a file of your own, so it is left alone. This install runs by its full path: "
              f"{target}")
        return

    def make() -> None:
        link.parent.mkdir(parents=True, exist_ok=True)
        if link.is_symlink():
            link.unlink()
        link.symlink_to(target)
    step(dry, f"put stratanet on your PATH: link {link} to {target}", make)
    if str(link.parent) not in os.environ.get("PATH", "").split(os.pathsep):
        print(f"{link.parent} is not on your PATH. To add it: echo 'export PATH=\"$HOME/.local/bin:$PATH\"' >> "
              "~/.profile, then log in again.")


def add_user_path(dry: bool) -> None:
    """Windows: writes two small launchers into %LOCALAPPDATA%/Strata-Net/bin, stratanet.cmd and a stratanet sh file
    for Git Bash, each running this install's, so the newest install wins; then adds that folder to the user's PATH
    (HKCU\\Environment) once and tells the open programs.  An entry already there in another spelling (%VAR%, quotes,
    case) counts; the value keeps its type, so %VAR% entries still expand."""
    import ctypes
    import winreg

    bin_dir = Path(os.environ["LOCALAPPDATA"], "Strata-Net", "bin")
    sh = TOP.as_posix().replace("'", "'\\''")
    files = {bin_dir / "stratanet.cmd": ('@"' + str(TOP / "stratanet.cmd").replace("%", "%%") + '" %*\r\n')
             .encode("oem" if sys.platform == "win32" else "utf-8"),
             bin_dir / "stratanet": f"#!/bin/sh\nexec '{sh}/stratanet' \"$@\"\n".encode()}
    for f, data in files.items():
        if not f.exists() or f.read_bytes() != data:
            step(dry, f"put stratanet on your PATH: write {f}",
                 lambda f=f, data=data: (f.parent.mkdir(parents=True, exist_ok=True), f.write_bytes(data)))
    access = winreg.KEY_READ if dry else winreg.KEY_READ | winreg.KEY_SET_VALUE
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment", 0, access) as key:
        try:
            value, kind = winreg.QueryValueEx(key, "Path")
        except FileNotFoundError:
            value, kind = "", winreg.REG_EXPAND_SZ
        if spelled(str(bin_dir)) in (spelled(p) for p in value.split(";") if p.strip()):
            return
        step(dry, f"put stratanet on your PATH: add {bin_dir} to it",
             lambda: winreg.SetValueEx(key, "Path", 0, kind, ";".join(filter(None, [*value.split(";"), str(bin_dir)]))))
    if not dry:
        ctypes.windll.user32.SendMessageTimeoutW(0xFFFF, 0x1A, 0, "Environment", 2, 5000, None)
        print("Open a new terminal to use stratanet from any folder.")


def spelled(entry: str) -> str:
    """A PATH entry as Windows reads it: no quotes, %VAR% expanded, one case, one kind of slash."""
    return ntpath.normcase(ntpath.normpath(ntpath.expandvars(entry.strip().strip('"'))))


def limits_text(cfg: dict) -> str:
    """The most VRAM and RAM node.json `cfg` lends: "VRAM 8 GB, RAM no limit"."""
    return ", ".join(f"{word} {cfg[key]:g} GB" if key in cfg else f"{word} no limit"
                     for word, key in (("VRAM", "max_vram_gb"), ("RAM", "max_ram_gb")))


def status(node: Path) -> None:
    """Says this PC's part in a pool, read from this PC alone and without writing anything: whether it is a pool's
    main PC (CLUSTER), node.json and the main PC's certificate, the agent and its start at login (and lingering on
    Linux), the limits, downloads, the data folder, the engine and the NemoChonk engine: the one node.json
    names, or a main PC's own.  No key."""
    cfg, d, _ = stage_join.node_paths(node)
    if CLUSTER.exists():
        print(f"Pool: this PC is the main PC of the pool in {CLUSTER}.")
    elif cfg is None:
        print(f"Pool: none. To join: {tool()} join LINE")
    elif not [p for p in (d / "overseers").glob("*.*") if p.suffix in (".pem", ".crt")]:
        print(f"Pool: none, this PC left its pool. To join again: {tool()} join LINE")
    else:
        print(f"Pool: joined. The main PC's certificate is in {d / 'overseers'}.")
    if cfg is not None:
        print(f"Agent: {'running' if agent_running(node) else 'not running'}, "
              f"{'starts' if autostart_file().exists() else 'does not start'} at login.")
        if not WINDOWS:
            print(linger_line() or "Linux: lingering is on, so the agent keeps running after you log out.")
        print(f"Limits: {limits_text(cfg)}.")
        print(downloads_line(node, {}))
        folder, base = data_folder(node, {})
        if base and os.access(base, os.W_OK):
            print(f"Files for the pool go in {folder}: {shutil.disk_usage(base).free / 2 ** 30:.0f} GB free on that "
                  "drive.")
        else:
            print(f"Files for the pool go in {folder}, where this PC cannot write: choose another folder with "
                  f"{tool()} join LINE --data-dir DIR.")
    print(engine_line(node))
    runs = {**cfg, **cfg["nemochonk"]} if (cfg or {}).get("nemochonk") else None
    if cfg is None and CLUSTER.exists() and nemochonk_program().exists():
        runs = {"exe": str(nemochonk_program()), "lib_dirs": stage_join.engine_libs(stage_join.default_exe())}
    if runs:
        version = stage_join.stage_node.program_version(runs["exe"], runs.get("lib_dirs", []))
        print(f"NemoChonk engine: {version or runs['exe'] + ' does not start'}")


def engine_line(node: Path) -> str:
    """"Engine: " and the line of the engine's --version output that has its version (a loader can print first), or
    what is missing."""
    started, said = engine_says(node)
    if started:
        lines = said.splitlines() or ["starts"]
        said = next((line for line in lines if re.search(r"\d+\.\d+", line)), lines[0])
    return f"Engine: {said}"


def gb(text: str) -> float:
    """A --max-vram or --max-ram value: GB, 0 or more."""
    value = float(text)
    if not 0 <= value < 1e6:
        raise argparse.ArgumentTypeError("GB from 0 up")
    return value


def join(line: str, address: str | None, dry: bool, node: Path, settings: dict) -> None:
    """Checks setup and the card, joins with `settings` (stage_join.node_settings) in node.json, prints the firewall
    rule on Windows, starts the agent and says how to pause or leave.  A PC without a card the engine can use (the
    agent's /info would list none) still joins: it is said once, plainly.  A Mac stops first, before anything is
    sent: its engine runs no remote stage."""
    if MAC:
        sys.exit("stratanet: a Mac cannot be a pool member yet: its engine cannot serve layers for a pool.")
    addr, exe = stage_join.parse_invite(line)["addr"], engine_for(node)
    why = missing(node, exe)
    target = stage_join.node_paths(node, exe)[2].resolve()
    if why and target in [e.resolve() for e in own_engines()] and (not target.exists() or from_release(target)):
        step(dry, "install what a pool member needs, no model: the engine for this PC's NVIDIA card from "
                  "Strata-Net's release, checked against its SHA256.txt, and NVIDIA's CUDA libraries",
             install_member)
        if dry:
            why = None
        else:
            exe = None if exe is None else engine_for(node)
            why = missing(node, exe)
    if why:
        said = (f"Strata-Net is not set up on this PC yet ({why}): run {'START-HERE.bat' if WINDOWS else './setup.sh'} "
                f"in {TOP} first, then run this again.")
        if not dry:
            sys.exit(f"stratanet: {said}")
        step(dry, f"stop here: {said}")
    if not stage_join.stage_node.gpu_info():
        print("stratanet: no graphics card here that the engine can use: this PC can join, but it cannot serve.")
    print(data_line(node, settings))
    print(downloads_line(node, settings))
    plan = node_plan(node, settings, exe) if dry else []
    for said in plan[:1]:
        step(dry, said)
    step(dry, f"join the pool at {addr}",
         lambda: stage_join.join_command(line, node, exe, address, hint=False, settings=settings))
    for said in plan[1:]:
        step(dry, said)
    if not dry:
        get_nemochonk(node)
    if WINDOWS:
        print(f"\nWindows firewall: once, in PowerShell as administrator, let the pool reach this PC:\n"
              f"    {firewall_line(node)}\n")
    start(dry, node)
    print(f"\nThis PC joins the pool whenever it is on and you are logged in.\nTo pause:  {tool()} pause\n"
          f"To leave:  {tool()} leave")
    on_path(dry)


def leave(dry: bool, node: Path) -> None:
    """Pauses, and drops the certificates the join wrote, so the pool's main PC drives this PC no more, and those the
    main PC added since (stage_node.trust_request's FINGERPRINT.pem in peers/ and link-test/), so the PCs it let in
    link with this one no more."""
    pause(dry, node)
    cfg, d, _ = stage_join.node_paths(node)
    for p in sorted((d / "overseers").glob("*.*")) if (d / "overseers").is_dir() else []:
        if p.suffix in (".pem", ".crt"):
            for q in (p, d / "peers" / p.name):
                step(dry, f"remove {q}", lambda q=q: q.unlink(missing_ok=True))
    for q in sorted(p for f in ("peers", stage_join.stage_node.LINK_DIR) for p in (d / f).glob("*.pem")
                    if stage_join.FINGERPRINT.fullmatch(p.stem)):
        step(dry, f"remove {q}, a PC the pool's main PC let link with this one",
             lambda q=q: q.unlink(missing_ok=True))
    print(f"\nLeaving the pool keeps on this PC: its key and node.json in {node.parent}, the agent's logs there, and "
          f"the model files it got in {(cfg or {}).get('data_dir') or node.parent / 'shipped'}. Delete those folders "
          "to remove them. The pool's owner removes this PC on their side.")


def update(dry: bool, node: Path) -> None:
    """Updates this install: stops the agent when it runs (Windows keeps a running engine locked), runs setup.py
    --update in a git checkout (the newest code, the Python packages and the engine), then MEMBER_ENGINE in a new
    Python, so it runs the new code: setup.py --update skips the engine when no model is installed, and a pool member
    has none.  MEMBER_ENGINE then gets the NemoChonk engine (get_nemochonk).  An install from the releases page is not
    a git checkout: its code is not updated (one line says how) and only MEMBER_ENGINE runs.  An engine with no
    BUILD.json beside it was not installed by setup and is left as it is, with one line saying so.  Starts the agent
    again when it ran, and exits with setup's code when it fails."""
    running = agent_running(node)
    if running:
        stop(dry, node)
    codes = []
    try:
        if (TOP / ".git").exists():
            step(dry, "get the newest code, the Python packages and the engine: setup.py --update",
                 lambda: codes.append(subprocess.call([sys.executable, "setup.py", "--update"], cwd=STRATA.parent)))
        else:
            print(f"stratanet: {TOP} is not a git checkout, so update gets the newest engine only. For the newest "
                  f"code, run this, then {tool()} update again:\n    {reinstall_line()}")
        if not any(codes):
            step(dry, "update the engine as well when no model is installed here",
                 lambda: codes.append(subprocess.call([sys.executable, "-c", MEMBER_ENGINE], cwd=STRATA.parent)))
        exe = stage_join.node_paths(node)[2].resolve()
        if exe.exists() and not (exe.parent / "BUILD.json").exists():
            print(f"stratanet: this PC's engine, {exe}, was not installed by setup, so update leaves it as it is. "
                  "To rebuild it by hand, see Build in docs/AMD_HIP.md.")
    finally:
        if running:
            start(dry, node)
    on_path(dry)
    if any(codes):
        sys.exit(max(codes))


def reinstall_line() -> str:
    """The line that installs the newest release's code over this folder with that release's install script.  It is
    printed, not run: the script replaces stratanet.cmd, and Windows reads a running .cmd file as it goes."""
    import setup

    if WINDOWS:
        return (f"curl.exe -fLO {setup.PREBUILT_URL}stratanet-install.ps1; powershell -ExecutionPolicy Bypass -File "
                f'stratanet-install.ps1 -Dir "{TOP}"')
    return f"curl -fLO {setup.PREBUILT_URL}stratanet-install.sh && sh stratanet-install.sh --dir '{TOP}'"


def pass_on(argv: list[str]) -> None:
    """Runs this install's strata command with `argv` and ends with its exit code.  Ctrl+C reaches strata alone, so
    it can stop its engines itself: on Linux strata takes this process's place, on Windows this process ignores it."""
    command = [sys.executable, str(STRATA), *argv]
    if not WINDOWS:
        os.execv(sys.executable, command)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    sys.exit(subprocess.call(command))


def main(argv: list[str] | None = None) -> None:
    """Runs one stratanet command.  When run through the stratanet launchers (STRATANET_COMMAND=1), a first word that
    is not one of its own goes on to this install's strata command; strata-net-join keeps its own words only."""
    argv = sys.argv[1:] if argv is None else argv
    first = argv[0] if argv else "--help"
    if os.environ.get("STRATANET_COMMAND") == "1" and not (
            first.startswith("-") or first in WORDS or first.strip().startswith(stage_join.INVITE_PREFIX)):
        pass_on(argv)
    if first == "--version":
        print(f"Strata-Net {(TOP / 'LINK_VERSION').read_text(encoding='utf-8').strip()}\n{engine_line(node_json())}")
        return
    parts = __doc__.split("\n\n")
    ap = argparse.ArgumentParser(prog=tool(), usage=f"{tool()} COMMAND [options]", description=parts[1],
                                 epilog=parts[2], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", help=argparse.SUPPRESS)
    ap.add_argument("line", nargs="?", help=argparse.SUPPRESS)
    ap.add_argument("--address", help="HOST the other PCs reach this one at (stage_join.py join --address)")
    ap.add_argument("--data-dir", type=Path, help="DIR this PC keeps its models in (node.json data_dir)")
    fetch = ap.add_mutually_exclusive_group()
    fetch.add_argument("--download", action="store_true",
                       help="let the pool download a whole model onto this PC (node.json allow_fetch true)")
    fetch.add_argument("--no-download", action="store_true",
                       help="never download a model onto this PC (node.json allow_fetch false, the default)")
    ap.add_argument("--max-vram", type=gb, metavar="GB", help="the most VRAM this PC lends (node.json max_vram_gb)")
    ap.add_argument("--max-ram", type=gb, metavar="GB", help="the most RAM this PC lends (node.json max_ram_gb)")
    ap.add_argument("--dry-run", action="store_true", help="print each step instead of doing it")
    a = ap.parse_args(argv or ["--help"])
    if a.what == "join" and not a.line:
        ap.error("join needs the line from the pool's owner (strata-net:...)")
    if a.line and a.what != "join":
        ap.error(f"unrecognized arguments: {a.line}")
    node = node_json()
    try:
        if a.what == "limit":
            limit(a.dry_run, node, a.max_vram, a.max_ram)
        elif a.what == "pause":
            pause(a.dry_run, node)
            print(f"\nPaused: the agent is stopped and does not start at login. To come back: {tool()} resume")
        elif a.what == "resume":
            if not node.exists():
                sys.exit(f"stratanet: this PC is in no pool yet: run {tool()} join with the pool owner's line")
            start(a.dry_run, node)
            on_path(a.dry_run)
        elif a.what == "leave":
            leave(a.dry_run, node)
        elif a.what == "status":
            status(node)
        elif a.what == "update":
            update(a.dry_run, node)
        else:
            join(a.line or a.what, a.address, a.dry_run, node,
                 stage_join.node_settings(a.data_dir, True if a.download else False if a.no_download else None,
                                          a.max_vram, a.max_ram))
    except (OSError, ValueError) as e:
        sys.exit(f"stratanet: {e}")


if __name__ == "__main__":
    main()
