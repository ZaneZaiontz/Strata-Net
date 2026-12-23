"""Join a PC to a pool with one invite, without copying keys by hand (docs/REMOTE_STAGE.md, "Join with an invite").

    python tools/stage_join.py invite --cluster FILE [--address HOST[:PORT]] [--exe ENGINE] [NODE_JSON]
                                                    the admin's PC: prints an invite, waits
    python tools/stage_join.py join INVITE [--address HOST] [--exe ENGINE] [NODE_JSON]
                                                    a new PC: joins with it, then waits for the admin
    python tools/stage_join.py list CLUSTER         the members and the PCs waiting for approval, by name and id
    python tools/stage_join.py approve ID CLUSTER [--config RUN_CONFIG]
                                                    a waiting PC becomes a member; prints its model's download
    python tools/stage_join.py refuse ID CLUSTER    a waiting PC is dropped
    python tools/stage_join.py remove ID CLUSTER (--config RUN_CONFIG | --not-serving)
                                                    a member is taken out, on this PC
    python tools/stage_join.py rename ID NAME CLUSTER

NODE_JSON (default ~/strata-node/node.json) names the key folder ("tls_dir"; STRATA_STAGE_TLS wins) and the engine
("exe") that makes the key when there is none; without the file, the folder is stage-tls/ next to it and the engine
this install's terminal/engine/.  --exe names the engine instead of both.  The other commands take the key folder of
CLUSTER (tools/stage_tune.py's cluster.json: its "tls_dir"; STRATA_STAGE_TLS wins).

`invite` makes this PC's key if it has none, and overseers/ if it has none (from then on only this PC drives its
agent), then prints an invite and serves one join on PORT (default 7839, every IPv4 interface, at most
MAX_CONNECTIONS at once and MAX_PER_ADDRESS from one address, each cut off JOIN_DEADLINE_S after it came) until a PC
joins, the invite expires (INVITE_HOURS) or Ctrl+C.  HOST:PORT (default: this PC's address on the default route) is
what goes in the invite: the address the joining PC reaches, a forwarded port or a tailnet address too.  The PC that
joins only waits: tools/pool_members.py writes it into members.json beside FILE, named "PC n", and nothing else, so
this PC does not trust it until `approve` puts its certificate in peers/ and its entry in FILE's "nodes".  A
certificate that is this PC's own, in peers/, waiting, removed or in FILE already is refused.

`join` makes this PC's key if it has none and joins, giving its agent as the address the join went out on, or
--address HOST (what the other PCs reach it at, behind NAT), and prints the short code for the admin to check (the
long id when the inviting PC is too old to send its random value).  Only
once the inviting PC said yes, its certificate goes into peers/ (its engine may link with this PC's) and overseers/
(it drives this PC's agent), and NODE_JSON is written if there is none (new_node): the engine and its library folders
(engine_libs), the address the join went out on as "bind", port AGENT_PORT, a data_dir and downloads off.  An existing
NODE_JSON gets that address as its "bind" and "agent_bind" where they named another one (not an empty one or
0.0.0.0), the rest kept.  The join tool's --data-dir, --download and --no-download go into it either way.  A join over loopback
(a tunnel) changes
nothing there without --address; with it, "bind" is that address when this PC can bind it, else 0.0.0.0.

`remove` refuses a member that serves: one in RUN_CONFIG's "pool_members" (a run config without that list says
nothing and is refused), or none with --not-serving, the caller's word that it serves in no running layout.

The join is HTTPS, TLS 1.3, with this PC's key.  The joining PC checks this PC's certificate against the invite's
fingerprint and trusts nothing else; this PC asks for no client certificate.  A request shows the invite's token as
"Authorization: Bearer TOKEN" and sends {"cert": PEM, "agent": "host:port", "code": 1}.  The token is checked first
(in constant time), the body only after; every refusal gets the same answer.  With "code": 1 the answer carries
"value", 16 random bytes picked once the certificate is read, kept in the PC's waiting entry and in no other place;
both PCs show short_code of it.  The same certificate joining again with "code": 1 gets a new value, and an invite
takes at most MAX_JOINS joins, so a code cannot be tried for more than that many times on one invite.
"""
from __future__ import annotations

import sys
if sys.platform == "win32":
    sys.modules["_wmi"] = None

import argparse
import base64
import functools
import hashlib
import hmac
import http.client
import ipaddress
import json
import os
import re
import secrets
import shlex
import socket
import ssl
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
import pool_check  # noqa: E402
import pool_estimate  # noqa: E402
import pool_members  # noqa: E402
import stage_node  # noqa: E402
from strata_control import atomic  # noqa: E402

INVITE_PREFIX = "strata-net:"
INVITE_HOURS = 1
JOIN_PORT = 7839
AGENT_PORT = 7840
MAX_BODY = 16 << 10
MAX_CONNECTIONS = 16
MAX_PER_ADDRESS = 2
JOIN_DEADLINE_S = 15
KEYGEN_S = 60
NO_LIBRARY = (127, 0xC0000135)
MAX_REFUSED_SHOWN = 16
MAX_JOINS = 64
DEFAULT_ROUTE_PROBE = ("192.0.2.1", 9)
ADDRESS = re.compile(r"(\[[0-9A-Fa-f:.]{2,45}\]|[A-Za-z0-9.\-]{1,253})(?::(\d{1,5}))?")
FINGERPRINT = re.compile(r"[0-9a-f]{64}")
VALUE = re.compile(r"[0-9a-f]{32}")
CODE_LABEL = b"strata-net join code 1\n"


def split_address(addr: str, port: int = JOIN_PORT) -> tuple[str, int]:
    """HOST[:PORT] or [V6][:PORT] -> (host, port); ValueError for anything else."""
    m = ADDRESS.fullmatch(addr)
    if not m or not 0 < int(m[2] or port) < 65536:
        raise ValueError(f"not a HOST:PORT address: {addr!r}")
    return m[1].strip("[]"), int(m[2] or port)


def make_invite(addr: str, fp: str, token: str) -> str:
    """The invite as one string."""
    raw = json.dumps({"v": 1, "addr": addr, "fp": fp, "token": token}, separators=(",", ":")).encode()
    return INVITE_PREFIX + base64.urlsafe_b64encode(raw).decode().rstrip("=")


def parse_invite(text: str) -> dict:
    """An invite string -> {"addr", "fp", "token"}; ValueError when it is not one."""
    text = text.strip()
    if not text.startswith(INVITE_PREFIX):
        raise ValueError(f"an invite starts with {INVITE_PREFIX}")
    try:
        b = text[len(INVITE_PREFIX):]
        d = json.loads(base64.urlsafe_b64decode(b + "=" * (-len(b) % 4)))
        split_address(d["addr"])
        if d["v"] != 1 or not FINGERPRINT.fullmatch(d["fp"]) or not isinstance(d["token"], str) \
                or not 20 <= len(d["token"]) <= 100:
            raise ValueError("a field is wrong")
    except (ValueError, KeyError, TypeError) as e:
        raise ValueError(f"not a valid invite ({e})") from None
    return {k: d[k] for k in ("addr", "fp", "token")}


def default_exe() -> Path:
    """This install's engine (terminal/engine/, as setup.py lays it out)."""
    return Path(__file__).resolve().parents[1] / "engine" / ("strata.exe" if os.name == "nt" else "strata")


def engine_libs(exe: Path) -> list[str]:
    """The folders the engine loads its libraries from, as setup finds them for a run config: its own folder, then
    its BUILD.json's, else the CUDA wheels (cuBLAS, the runtime) setup installed into this Python."""
    import setup

    toolkit = setup.config_toolkit({"exe": str(exe)})
    try:
        found = setup.engine_lib_dirs(exe.parent, toolkit)
    except (OSError, ValueError):
        found = setup.cuda_lib_dirs(toolkit)
    return list(dict.fromkeys([str(exe.parent), *found]))


def node_paths(node_json: Path, exe: Path | None = None) -> tuple[dict | None, Path, Path]:
    """NODE_JSON's contents (None without the file), its key folder and its engine (`exe` when given)."""
    cfg = json.loads(node_json.read_text(encoding="utf-8")) if node_json.exists() else None
    d = os.environ.get("STRATA_STAGE_TLS") or (cfg or {}).get("tls_dir") or node_json.parent / "stage-tls"
    return cfg, Path(d).resolve(), Path(exe).resolve() if exe else Path((cfg or {}).get("exe") or default_exe())


def ensure_key(d: Path, exe: Path, cfg: dict | None, env: dict | None = None) -> None:
    """This PC's key in d, made with the engine's `--stage-keygen` when it has none (Python cannot make one), in
    `env`, else with node.json's "lib_dirs" as the agent starts the engine (without node.json, engine_libs).  An
    engine that could not load its libraries (NO_LIBRARY, or no word at all) is told apart, with the folders it had.
    A keygen takes about a second; KEYGEN_S leaves room for a cold start under a virus scanner and still ends an
    engine that hangs, which on POST /pool/start would hold the run config's lock (Settings saves wait)."""
    if (d / "cert.pem").exists() and (d / "key.pem").exists():
        return
    if not exe.exists():
        sys.exit(f"stage_join: no key in {d}, and no engine at {exe} to make one")
    d.parent.mkdir(parents=True, exist_ok=True)
    dirs = None
    if env is None:
        dirs = cfg.get("lib_dirs", []) if cfg is not None else engine_libs(exe)
        env = stage_node.with_libs(dict(os.environ), dirs)
    try:
        r = subprocess.run([str(exe), "--stage-keygen", str(d)], capture_output=True, text=True, env=env,
                           timeout=KEYGEN_S)
    except subprocess.TimeoutExpired:
        sys.exit(f"stage_join: {exe} --stage-keygen {d} did not end within {KEYGEN_S} s")
    said = (r.stderr or r.stdout or "").strip()
    if r.returncode in NO_LIBRARY or (r.returncode != 0 and not said):
        sys.exit(f"stage_join: {exe} could not start (exit {r.returncode}): the libraries it was built "
                 f"with (CUDA's or AMD's) are missing from {os.pathsep.join(dirs) if dirs else 'its library path'}. Run setup on "
                 f"this PC, or add their folder to node.json's \"lib_dirs\"" + (f" ({said})" if said else ""))
    if r.returncode != 0:
        sys.exit(f"stage_join: {exe} --stage-keygen {d}: {said}")
    print(f"stage_join: made this PC's key in {d}", flush=True)


def fingerprint(pem: str) -> str:
    return hashlib.sha256(ssl.PEM_cert_to_DER_cert(pem)).hexdigest()


@functools.cache
def join_words() -> list[str]:
    """join_words.txt beside this file: 1,024 words, one per line."""
    return Path(__file__).with_name("join_words.txt").read_text(encoding="ascii").split()


def short_code(value: str, pc_fp: str, main_fp: str) -> str:
    """The code both PCs show for one join, as word-word-NN: the SHA-256 of CODE_LABEL, then the 16 bytes of the main
    PC's random value, the 32 bytes of the joining PC's fingerprint and the 32 of the main PC's, each given in hex.
    The hash's first 20 bits pick the two words (10 bits each) and its bytes 3 to 6, as a number, give the digits
    (mod 100).  ValueError for an input of another length."""
    if not (VALUE.fullmatch(value) and FINGERPRINT.fullmatch(pc_fp) and FINGERPRINT.fullmatch(main_fp)):
        raise ValueError("a short code needs a 32-hex value and two 64-hex fingerprints")
    h = hashlib.sha256(CODE_LABEL + bytes.fromhex(value + pc_fp + main_fp)).digest()
    n, words = int.from_bytes(h[:3], "big") >> 4, join_words()
    return f"{words[n >> 10]}-{words[n & 1023]}-{int.from_bytes(h[3:7], 'big') % 100:02d}"


def sent_value(raw: bytes) -> str | None:
    """The random value in a join's answer, None when the inviting PC is too old to send one."""
    try:
        v = json.loads(raw).get("value")
    except (ValueError, AttributeError):
        return None
    return v if isinstance(v, str) and VALUE.fullmatch(v) else None


canonical_pem = stage_node.canonical_pem


def command_line(args: list, windows: bool = os.name == "nt") -> str:
    """A command to paste into this PC's shell, each argument quoted as that shell needs (cmd.exe's rules on
    Windows, POSIX sh's elsewhere)."""
    return subprocess.list2cmdline(map(str, args)) if windows else shlex.join(map(str, args))


def write_json(path: Path, obj) -> None:
    """`obj` as path's JSON, through a temporary file that replaces it whole. On Windows this waits up to 5 s for a
    reader to close the file."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    atomic.replace(tmp, path)


def tls_base(server: bool) -> ssl.SSLContext:
    """TLS 1.3 only, at the engine's security level, as stage_node.tls_context, with no peer certificate checked."""
    ctx = (ssl.SSLContext if server else stage_node.PinnedContext)(
        ssl.PROTOCOL_TLS_SERVER if server else ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    ctx.set_ciphers("DEFAULT:@SECLEVEL=2")
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


def server_context(d: Path) -> ssl.SSLContext:
    """The join listener's: this PC's key, no client certificate asked for, no resumption."""
    ctx = tls_base(True)
    ctx.load_cert_chain(d / "cert.pem", d / "key.pem")
    ctx.num_tickets = 0
    return ctx


def client_context(fp: str) -> ssl.SSLContext:
    """A joining PC's: the listener's certificate must have the invite's fingerprint, and nothing else is trusted."""
    ctx = tls_base(False)
    ctx.pinned = {fp}
    return ctx


class Invite:
    """One invite: its token (kept as a SHA-256), its deadline, how many PCs joined with it, and whether it is used.
    One join uses it, unless it is open to `many` PCs: then up to MAX_JOINS may join (a PC joining again counts too)
    until its deadline, each waiting entry marked with the invite's random id."""

    def __init__(self, hours: float = INVITE_HOURS, many: bool = False):
        self.id = secrets.token_hex(8)
        self.token = secrets.token_urlsafe(32)
        self.digest = hashlib.sha256(self.token.encode()).digest()
        self.deadline = time.time() + hours * 3600
        self.lock = threading.Lock()
        self.done = threading.Event()
        self.many, self.joins = many, 0

    def admits(self, header: str) -> bool:
        """An Authorization header with this invite's token, before it is used, full or expired."""
        given = hashlib.sha256(header.removeprefix("Bearer ").encode()).digest()
        return hmac.compare_digest(given, self.digest) and not self.done.is_set() and self.joins < MAX_JOINS \
            and time.time() < self.deadline


def plain_name(name: str) -> str:
    """NAME's plain characters, at most 32 ("pc" when none is left)."""
    return re.sub(r"[^A-Za-z0-9_-]", "", name)[:32] or "pc"


def write_cert(folder: Path, pem: str, name: str) -> Path:
    """A certificate in `folder`, named as plain_name(NAME) and its fingerprint."""
    p = folder / f"{plain_name(name)}-{fingerprint(pem)[:16]}.pem"
    p.parent.mkdir(exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_bytes(pem.encode("ascii"))
    os.replace(tmp, p)
    return p


class JoinServer(stage_node.TlsServer):
    """The join listener: at most MAX_CONNECTIONS at once and MAX_PER_ADDRESS from one address, one more is closed as
    it comes, so a flood blocks the invite but does not slow the PC, and one address cannot hold every slot."""

    def limits(self) -> tuple[int | None, int]:
        return MAX_CONNECTIONS, MAX_PER_ADDRESS


def cluster_nodes(cl) -> list:
    """cluster.json's "nodes"; ValueError when the file is not shaped as tools/stage_tune.py reads it."""
    nodes = cl.setdefault("nodes", []) if isinstance(cl, dict) else None
    if not isinstance(nodes, list) or not all(isinstance(n, dict) for n in nodes):
        raise ValueError('a cluster file is a JSON object whose "nodes" is a list of objects')
    return nodes


def record_node(cluster: Path, d: Path, name: str, pem: str, agent: str) -> tuple[str, bytes | None]:
    """Puts a joined PC in cluster.json's "nodes" (tools/stage_tune.py's) as its certificate's fingerprint, its agent
    and that address's host: over the entry with that fingerprint (its other keys kept), else as a new entry named
    `name`, with a piece of the fingerprint added when another PC has that name.  A new file also names d as
    "tls_dir".  Returns the entry's name and the file's bytes before (None when it was new), to put back."""
    old = cluster.read_bytes() if cluster.exists() else None
    cl = json.loads(old) if old is not None else {"tls_dir": str(d)}
    nodes, fp = cluster_nodes(cl), fingerprint(pem)
    entry = next((n for n in nodes if n.get("fingerprint") == fp), None)
    if entry is None:
        taken = any(n.get("name") == name for n in nodes)
        entry = {"name": f"{name}-{fp[:8]}" if taken else name, "fingerprint": fp, "agent": "", "host": "",
                 "port": 7841}
        nodes.append(entry)
    entry.update(agent=f"https://{agent}", host=split_address(agent)[0])
    cluster.parent.mkdir(parents=True, exist_ok=True)
    write_json(cluster, cl)
    return entry["name"], old


def make_join_handler(d: Path, invite: Invite, cluster: Path, joined=None):
    """The join listener's handler.  `joined(pc_id)`, when given, is told of a PC that joined instead of the line that
    names the approve command."""
    refused: set[str] = set()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"
        timeout = stage_node.HANDSHAKE_TIMEOUT_S

        def handle(self):
            """The request, cut off JOIN_DEADLINE_S after its accept however slowly it sends."""
            deadline = threading.Timer(JOIN_DEADLINE_S, stage_node.cut, (self.connection,))
            deadline.start()
            try:
                self.connection.settimeout(self.timeout)
                self.connection.do_handshake()
                super().handle()
            except (ssl.SSLError, OSError):
                return
            finally:
                deadline.cancel()

        def log_message(self, fmt, *args):
            pass

        def answer(self, code: int, obj: dict) -> None:
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            why = self.admit()
            if why:
                if self.client_address[0] not in refused and len(refused) < MAX_REFUSED_SHOWN:
                    refused.add(self.client_address[0])
                    more = "; other addresses' refusals are not shown either" if len(refused) == MAX_REFUSED_SHOWN \
                        else ""
                    sys.stderr.write(f"stage_join: {self.client_address[0]} refused: {why} (its next refusals are "
                                     f"not shown{more})\n")
                self.drain()
                full = why == pool_members.FULL
                self.answer(503 if full else 403, {"ok": False, "error": "full" if full else "refused"})

        do_GET = do_POST
        unread = True

        def drain(self) -> None:
            """Reads up to 4 * MAX_BODY of a refused request's body when it was not read: closed with bytes unread,
            the socket would be reset under the sender (on Windows) and the answer lost."""
            n = self.headers.get("Content-Length", "")
            if self.unread and n.isdigit():
                try:
                    self.rfile.read(min(int(n), 4 * MAX_BODY))
                except OSError:
                    pass

        def admit(self) -> str | None:
            """Writes the request's PC as waiting for approval (pool_members.add_waiting) and answers; else why it
            was refused.  The body is read before the invite's lock, so a sender that stalls holds up no other join;
            the invite is asked again under the lock, so a join read while it closed is refused."""
            header = self.headers.get("Authorization", "")
            if self.path != "/join" or not invite.admits(header):
                return "no valid invite (wrong, used or expired)"
            n = self.headers.get("Content-Length", "")
            if not n.isdigit() or not 0 < int(n) <= MAX_BODY:
                return "no body, or one too large"
            try:
                self.unread = False
                req = json.loads(self.rfile.read(int(n)))
                pem, agent = canonical_pem(req["cert"]), str(req["agent"])
                ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT).load_verify_locations(cadata=pem)
                split_address(agent)
            except (ValueError, KeyError, TypeError, OSError) as e:
                return f"a bad request ({e})"
            value = secrets.token_bytes(16).hex() if req.get("code") == 1 else None
            with invite.lock:
                if not invite.admits(header):
                    return "no valid invite (wrong, used or expired)"
                try:
                    ok, said = pool_members.add_waiting(cluster, d, pem, agent, value,
                                                        invite.id if invite.many else None)
                except (OSError, ValueError) as e:
                    sys.stderr.write(f"stage_join: a PC was not let in and nothing of it was kept: {e}\n")
                    self.answer(500, {"ok": False, "error": "the inviting PC could not save the join"})
                    return None
                if not ok:
                    return said
                pc_id = fingerprint(pem)[:16]
                if joined is not None:
                    joined(pc_id)
                else:
                    code = value and short_code(value, fingerprint(pem),
                                                fingerprint((d / "cert.pem").read_text(encoding="ascii")))
                    shown = f"{pc_id}, code {code}" if code else pc_id
                    print(f"stage_join: {said} joined and waits for approval (id {shown}, agent https://{agent}). "
                          f"Check the {'code' if code else 'id'} with its owner, then: "
                          + command_line([sys.executable, Path(__file__).resolve(), "approve", pc_id, cluster]),
                          flush=True)
                invite.joins += 1
                if not invite.many:
                    invite.done.set()
            self.answer(200, {"ok": True, **({"value": value} if value else {})})
            return None

    return Handler


def default_address() -> str:
    """This PC's address on the default route (no packet is sent)."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(DEFAULT_ROUTE_PROBE)
            return s.getsockname()[0]
        except OSError:
            return "127.0.0.1"


def make_overseers(d: Path, who: str) -> None:
    """d/overseers/, and a line saying so when it is new: from then on only `who` drives this PC's agent."""
    if not (d / "overseers").is_dir():
        (d / "overseers").mkdir()
        print(f"stage_join: made overseers/: this PC's agent now takes orders from {who} only")


def warn_drivers(d: Path, admin: str) -> None:
    """Says which certificates in d/peers/ drive this PC's agent now (there is no overseers/ yet) and will not once the
    join makes the inviting PC its only overseer; they still link with its workers."""
    if (d / "overseers").is_dir() or not (d / "peers").is_dir():
        return
    lose = []
    for p in sorted((d / "peers").iterdir()):
        if p.suffix in (".pem", ".crt") and p.is_file():
            fps = stage_node.fingerprints(p.read_text(encoding="ascii", errors="replace"))
            others = sorted(fps - {fingerprint(admin)})
            lose += [p.name] if len(fps) == 1 and others else [f"{p.name} (SHA256:{f[:16]})" for f in others]
    if lose:
        print(f"stage_join: after this join only the inviting PC drives this PC's agent; these PCs in peers/ drive it "
              f"now and will not: {', '.join(lose)} (they still link with its workers)", flush=True)


def rebind(cfg: dict, addr: str) -> bool:
    """Points node.json's "bind" and "agent_bind", each where it names another address, at `addr` (the address the
    join went out on, the one the inviting PC reaches) and says each change; False when nothing changed.  An empty
    one or 0.0.0.0 listens there already, and a join over loopback (a tunnel, a test) says nothing about the right
    address, so neither is changed."""
    if ipaddress.ip_address(addr).is_loopback:
        return False
    changed = [k for k in ("bind", "agent_bind") if cfg.get(k) not in (None, "", "0.0.0.0", "::", addr)]
    for k in changed:
        print(f"stage_join: node.json {k}: {cfg.get(k)} -> {addr}")
        cfg[k] = addr
    return bool(changed)


def bind_address(local: str, reach: str | None) -> str:
    """The address node.json listens on: `local`, the address the join went out on, unless that is loopback (a tunnel)
    and join --address gave `reach`; then `reach` when it is an IP address this PC can bind, else 0.0.0.0 (a name, or an
    address only a NAT or tunnel in front of this PC has)."""
    if reach is None or not ipaddress.ip_address(local).is_loopback:
        return local
    try:
        with socket.socket(socket.AF_INET6 if ipaddress.ip_address(reach).version == 6 else socket.AF_INET) as s:
            s.bind((reach, 0))
        return reach
    except (ValueError, OSError):
        return "0.0.0.0"


def invite_command(address: str | None, node_json: Path, cluster: Path, exe: Path | None = None) -> None:
    host, port = split_address(address or default_address())
    if ":" in host:
        raise ValueError(f"{address}: the join listener is IPv4 only, give an IPv4 address or a host name")
    cluster = cluster.resolve()
    try:
        pool_members.read_nodes(cluster)
    except ValueError as e:
        raise ValueError(f"{cluster}: {e}") from None
    cfg, d, exe = node_paths(node_json, exe)
    if cluster.exists():
        named = os.environ.get("STRATA_STAGE_TLS") or json.loads(cluster.read_text(encoding="utf-8")).get("tls_dir")
        if not named or Path(named).resolve() != d:
            raise ValueError(f"{cluster} names the key folder {named or '(none)'} (its \"tls_dir\"; STRATA_STAGE_TLS "
                             f"wins), but this PC's is {d}: make both the same folder, so approve trusts the PC in the "
                             "folder the join checked")
    ensure_key(d, exe, cfg)
    make_overseers(d, "this PC")
    with pool_members.locked(cluster):
        if not cluster.exists():
            write_json(cluster, {"tls_dir": str(d), "nodes": []})
    for line in pool_members.recover(cluster, d):
        print(f"stage_join: {line}")
    addr = f"{host}:{port}"
    inv = Invite()
    srv = JoinServer(("", port), make_join_handler(d, inv, cluster), server_context(d))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(make_invite(addr, fingerprint((d / "cert.pem").read_text(encoding="ascii")), inv.token))
    print(f"stage_join: waiting on port {port} for one PC to join, until "
          f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(inv.deadline))} (Ctrl+C cancels the invite)", flush=True)
    try:
        while not inv.done.wait(1) and time.time() < inv.deadline:
            pass
        if not inv.done.is_set():
            print("stage_join: the invite expired")
    except KeyboardInterrupt:
        print("stage_join: the invite is cancelled")
    finally:
        srv.shutdown()
        srv.server_close()


def node_settings(data_dir: Path | None, download: bool | None, max_vram: float | None = None,
                  max_ram: float | None = None) -> dict:
    """The node.json fields a join sets from the join tool's options: "data_dir" when given, "allow_fetch" when
    `download` is True or False (None keeps node.json's, off in a new one), and the most VRAM and RAM this PC lends in
    GB, "max_vram_gb" and "max_ram_gb", when given."""
    return {**({"data_dir": str(Path(data_dir).resolve())} if data_dir else {}),
            **({} if download is None else {"allow_fetch": download}),
            **({"max_vram_gb": max_vram} if max_vram else {}), **({"max_ram_gb": max_ram} if max_ram else {})}


def new_node(node_json: Path, d: Path, exe: Path, bind: str, settings: dict) -> dict:
    """The node.json a join writes when there is none: the engine and its library folders (engine_libs), an empty "env"
    for what the engine needs in its environment on this PC, `bind`, port AGENT_PORT, the logs beside it, the key
    folder `d`, a data_dir and downloads off (the pool copies the layers this PC needs), then `settings`
    (node_settings)."""
    return {"exe": str(exe), "lib_dirs": engine_libs(exe), "env": {}, "bind": bind, "agent_port": AGENT_PORT,
            "log_dir": str(node_json.parent), "tls_dir": str(d), "data_dir": str(node_json.parent / "shipped"),
            "allow_fetch": False, **settings}


def timed_out(port: int, me: str) -> str:
    """Why a join most likely got no answer at all: the main PC's firewall drops `port`.  With the line its owner runs
    once to let this PC (at `me`) in, on Linux (ufw) and on Windows."""
    return (f"stage_join: the main PC did not answer on port {port}. Most likely its firewall drops that port. Its "
            f"owner lets this PC in once with one of these lines, then you run this again:\n"
            f"    Linux:    sudo ufw allow proto tcp from {me} to any port {port}\n"
            f"    Windows (PowerShell as administrator):  New-NetFirewallRule -DisplayName \"Strata-Net join\" "
            f"-Direction Inbound -Protocol TCP -LocalPort {port} -RemoteAddress {me} -Action Allow")


def join_command(text: str, node_json: Path, exe: Path | None = None, address: str | None = None,
                 hint: bool = True, settings: dict | None = None) -> None:
    """Joins the pool of the invite `text`; `hint` False leaves out the last line, how to start the agent by hand (the
    join tool, tools/strata_net_join.py, starts it).  `settings` (node_settings) go into node.json, new or not."""
    inv, node_json = parse_invite(text), node_json.resolve()
    reach = split_address(address)[0] if address else None
    cfg, d, exe = node_paths(node_json, exe)
    held = [p for p in (d / "overseers").glob("*.*") if p.suffix in (".pem", ".crt")]
    if held:
        sys.exit(f"stage_join: this PC already takes orders from {len(held)} PC(s), the certificates in "
                 f"{d / 'overseers'}: remove them to join another pool")
    ensure_key(d, exe, cfg)
    c = http.client.HTTPSConnection(*split_address(inv["addr"]), timeout=30, context=client_context(inv["fp"]))
    sent = False
    try:
        c.connect()
        local, admin = c.sock.getsockname()[0], ssl.DER_cert_to_PEM_cert(c.sock.getpeercert(binary_form=True))
        warn_drivers(d, admin)
        body = {"cert": (d / "cert.pem").read_text(encoding="ascii"),
                "agent": f"{reach or local}:{(cfg or {}).get('agent_port', AGENT_PORT)}", "code": 1}
        c.request("POST", "/join", json.dumps(body), {"Authorization": f"Bearer {inv['token']}"})
        sent = True
        r = c.getresponse()
        status, value = r.status, sent_value(r.read(MAX_BODY))
    except OSError as e:
        if sent:
            sys.exit(f"stage_join: the request went out but its answer was lost ({e}): the invite may be used, ask "
                     "for a new one")
        if isinstance(e, stage_node.NotPinned):
            sys.exit(f"stage_join: {inv['addr']} is not the PC this invite is from, no certificate was added here "
                     f"({e})")
        if isinstance(e, (ssl.SSLError, ConnectionResetError)):
            sys.exit(f"stage_join: {inv['addr']} did not answer as an invite does (the invite may be used, cancelled "
                     f"or run out, or something else listens there), no certificate was added here ({e})")
        if isinstance(e, TimeoutError):
            sys.exit(timed_out(split_address(inv["addr"])[1], default_address()))
        sys.exit(f"stage_join: cannot reach {inv['addr']} ({e}). Either no invite waits there now (it was used, ran "
                 f"out or was cancelled: ask for a new one), or a firewall drops TCP port "
                 f"{split_address(inv['addr'])[1]} on the way (open it on the inviting PC, or tunnel it with ssh: "
                 "docs/POOLS.md, \"When something does not work\")")
    finally:
        c.close()
    if status == 500:
        sys.exit("stage_join: the inviting PC could not save the join, so this PC was not let in: ask its owner to "
                 "look at what it printed, then join again")
    if status == 503:
        sys.exit("stage_join: the pool has too many PCs waiting for approval: ask its owner to approve or refuse some, "
                 "then join again")
    if status != 200:
        sys.exit(f"stage_join: the invite was refused (used, expired or cancelled): ask for a new one. A PC removed "
                 f"from this pool joins again only with a new key: delete {d}, then join again")
    make_overseers(d, "the PC that sent the invite")
    for folder in ("peers", "overseers"):
        write_cert(d / folder, admin, "overseer")
    bind, settings = bind_address(local, reach), settings or {}
    if cfg is None:
        node_json.parent.mkdir(parents=True, exist_ok=True)
        write_json(node_json, new_node(node_json, d, exe, bind, settings))
    elif rebind(cfg, bind) | any(cfg.get(k) != v for k, v in settings.items()):
        write_json(node_json, {**cfg, **settings})
        print("stage_join: restart this PC's agent: it reads node.json only when it starts")
    if value is None:
        print(f"stage_join: joined. The pool's owner must approve this PC before it is trusted there; this "
              f"PC's id, for the owner to check: {stage_node.own_id(d)}")
    else:
        print(f"stage_join: joined. The pool's owner must approve this PC before it is trusted there.\n\n"
              f"    {short_code(value, fingerprint(canonical_pem(body['cert'])), inv['fp'])}\n\n"
              f"Tell the pool's owner this code.\n"
              f"stage_join: this PC's long id, if the owner asks for it: {stage_node.own_id(d)}")
    if hint:
        print("stage_join: start this PC's agent with: "
              + command_line([sys.executable, Path(__file__).with_name("stage_node.py"), node_json]))


def list_members(cluster: Path, d: Path) -> None:
    """This PC, each member and each waiting PC: its name, its id and what it is."""
    m, mine = pool_members.load(cluster), pool_members.trusted(d)
    print(f"{pool_check.MAIN}  {stage_node.own_id(d)}  this PC")
    for i, n in enumerate(pool_members.read_nodes(cluster), 1):
        fp = pool_members.node_fp(n)
        print(f"{pool_check.pc_name(n, i)}  {fp[:16] or '-'}  member" + ("" if not fp or fp in mine else
                                                                       ", not trusted here (not in peers/)"))
    for w in m["waiting"]:
        print(f"{w['name']}  {w['fingerprint'][:16]}  waiting for approval since "
              f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(w['at']))}")


def serving_ids(config: Path) -> set[str]:
    """The ids a run config serves (its "pool_members", tools/stage_tune.py start writes them), in lower case; one plain
    line (SystemExit) when it does not say or the list is not one of ids."""
    run = json.loads(config.read_text(encoding="utf-8"))
    ids = run.get("pool_members") if isinstance(run, dict) else None
    if ids is None:
        sys.exit(f"stage_join: {config} does not say which members serve (it has no \"pool_members\"): give the run "
                 "config that serves now, or --not-serving when no running layout uses this PC")
    if not isinstance(ids, list) or not all(isinstance(x, str) for x in ids):
        sys.exit(f"stage_join: {config}: \"pool_members\" is not a list of ids")
    return {x.lower() for x in ids}


def model_files(run: dict) -> tuple[Path, Path | None, Path | None] | None:
    """The files the run config `run` names as --native, --pack and --expert-profile, from its working folder; the last
    two are None for the NemoChonk engine, which runs a GGUF without a pack.  None when it does not name them."""
    from serve.nemochonk_kind import is_nemochonk

    flags = ("--native",) if is_nemochonk(run) else ("--native", "--pack", "--expert-profile")
    files = [pool_estimate.arg_value(run.get("args", []), f) for f in flags]
    if None in files:
        return None
    native, *rest = (Path(run.get("cwd") or ".") / f for f in files)
    pack, profile = rest or (None, None)
    return native, pack, profile


def fetch_command(agent: str, d: Path, cluster: Path, run: dict) -> str:
    """The tools/stage_fetch.py command that downloads the model of the run config `run` (this PC serving it alone)
    onto the member at `agent` and names it in `cluster`: the repository from --native's folder (setup keeps a
    repository's files in <owner>--<name>), the files as a pattern of --native's name, the pack, --compat-bf16 as its
    conversions.json says, and the profile (neither for a model without a pack).  The repository goes with setup's
    pinned commit when it has one (what setup installed here), else a note says to add the commit this PC's files came
    from.  Without a run config that names the files, with placeholders and what to put in them."""
    argv = [sys.executable, Path(__file__).with_name("stage_fetch.py"), "start", "--agent", f"https://{agent}",
            "--tls-dir", d, "--cluster", cluster]
    src = fetch_source(run)
    if src is None:
        return (command_line(argv + ["REPO", "FILES", "--pack", "PACK", "--profile", "PROFILE"])
                + ", with REPO the Hugging Face owner/name of the model this PC serves (with @COMMIT, the commit its "
                "files came from, when setup does not pin it) and FILES its .gguf path there (FOLDER/*.gguf, quoted), "
                "PACK and PROFILE the names of its run config's --pack and --expert-profile, and --compat-bf16 if "
                "setup built the pack with it (approve --config RUN_CONFIG fills them in)")
    pack = ["--pack", src["pack"].name, *src["pack_args"], "--profile", src["profile"].name] if src["pack"] else []
    cmd = command_line(argv + [src["source"] or "REPO", src["shards"], *pack])
    if not src["source"]:
        cmd += f", with REPO the Hugging Face owner/name {src['native'].name} comes from"
    if not src["pin"]:
        cmd += ", with @COMMIT after the repository for the commit this PC's files came from (else that PC gets the " \
               "repository's current files)"
    return cmd + (", and --compat-bf16 if setup built the pack with it" if src["compat"] is None else "")


def fetch_source(run: dict) -> dict | None:
    """What fetch_command downloads for the run config `run`, the same for the server's own start: its "native",
    "pack" and "profile" files (model_files), "source", the repository from --native's folder (setup keeps a
    repository's files in <owner>--<name>) with setup's pinned commit as @COMMIT when it has one ("pin"), None when the
    folder is no repository's, "shards", --native's name as a pattern of every shard, and "pack_args" with
    --compat-bf16 when the pack's conversions.json says so ("compat", None when it cannot be read).  None when the run
    config does not name the files."""
    import setup

    files = model_files(run)
    if files is None:
        return None
    native, pack, profile = files
    repo = native.parent.name.replace("--", "/", 1)
    known = stage_node.REPO.fullmatch(repo)
    try:
        compat = pack is not None and \
            json.loads((pack / "conversions.json").read_text(encoding="utf-8")).get("compat_bf16") is True
    except (OSError, ValueError, AttributeError):
        compat = None
    pin = setup.HF_REVISIONS.get(repo) if known else None
    return {"native": native, "pack": pack, "profile": profile, "pin": pin,
            "source": (repo + ("@" + pin if pin else "")) if known else None,
            "shards": "*" + re.sub(r"-00001-of-(\d{5})\.gguf$", r"-?????-of-\1.gguf", native.name),
            "pack_args": ["--compat-bf16"] if compat else [], "compat": compat}


def default_run(cl: dict) -> dict:
    """The run config the cluster file's "main" block names, {} when it names none or it cannot be read (approve then
    prints placeholders instead of failing)."""
    main = cl.get("main")
    try:
        run = json.loads(Path(main["config"]).read_text(encoding="utf-8"))
    except (OSError, ValueError, KeyError, TypeError):
        return {}
    return run if isinstance(run, dict) else {}


def members_command(a: argparse.Namespace) -> None:
    """list, approve, refuse, remove or rename on the cluster file's pool, with its key folder (STRATA_STAGE_TLS, else
    its "tls_dir"), after recover() finished what a crash cut off."""
    cluster = a.cluster.resolve()
    cl = json.loads(cluster.read_text(encoding="utf-8")) if cluster.exists() else {}
    d = stage_node.tls_dir(cl.get("tls_dir"), "stage_join")
    for line in pool_members.recover(cluster, d):
        print(f"stage_join: {line}")
    if a.cmd == "list":
        list_members(cluster, d)
        return
    if a.cmd == "approve":
        run = json.loads(a.config.read_text(encoding="utf-8")) if a.config else default_run(cl)
        if not isinstance(run, dict):
            raise ValueError(f"{a.config}: not a run config")
        w = pool_members.waiting_entry(pool_members.load(cluster), a.id)
        ok, said = pool_members.approve(cluster, d, a.id)
    elif a.cmd == "refuse":
        ok, said = pool_members.refuse(cluster, a.id)
    elif a.cmd == "rename":
        ok, said = pool_members.rename(cluster, a.id, a.name)
    else:
        ok, said = pool_members.remove(cluster, d, a.id, set() if a.not_serving else serving_ids(a.config))
    if not ok:
        sys.exit(f"stage_join: {said}")
    print(f"stage_join: {said}" + (" Other members keep their copy of it." if a.cmd == "remove" else ""))
    if a.cmd == "approve":
        print(f"stage_join: its model, downloaded on that PC: {fetch_command(w['agent'], d, cluster, run)}; for "
              "tools/stage_tune.py plan the file needs a \"main\" block and each PC's \"ram_keep_mib\" "
              "(docs/REMOTE_STAGE.md, \"Gathering the facts\")")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    inv = sub.add_parser("invite", help="print an invite and wait for one PC to join")
    inv.add_argument("--address", help="HOST[:PORT] the joining PC reaches (default: this PC's LAN address)")
    inv.add_argument("--cluster", type=Path, required=True,
                     help="cluster.json of the pool (made when missing); the joined PC waits in members.json beside it")
    join = sub.add_parser("join", help="join the pool an invite is from")
    join.add_argument("invite")
    join.add_argument("--address", help="HOST the other PCs reach this one at (default: the address the join goes "
                                        "out on; a PC behind NAT gives its public name)")
    for p in (inv, join):
        p.add_argument("--exe", type=Path, help="the engine that makes this PC's key (default: node.json's, else "
                                                "this install's terminal/engine/)")
        p.add_argument("node_json", nargs="?", type=Path, default=Path.home() / "strata-node" / "node.json")
    for cmd, what in (("approve", "make a waiting PC a member"), ("refuse", "drop a waiting PC"),
                      ("remove", "take a member out of the pool, on this PC"), ("rename", "give a PC a new name"),
                      ("list", "show the members and the waiting PCs")):
        p = sub.add_parser(cmd, help=what)
        if cmd != "list":
            p.add_argument("id", help="the PC's id: the first 16 hex characters of its certificate's fingerprint")
        if cmd == "rename":
            p.add_argument("name")
        p.add_argument("cluster", type=Path)
        if cmd == "approve":
            p.add_argument("--config", type=Path, help="the run config this PC serves the model with, to print the "
                                                        "whole download command (default: the cluster file's "
                                                        "\"main\" block's)")
        if cmd == "remove":
            serves = p.add_mutually_exclusive_group(required=True)
            serves.add_argument("--config", type=Path, help="the run config that serves now: a member in its "
                                                            "\"pool_members\" is not removed")
            serves.add_argument("--not-serving", action="store_true", help="the PC serves in no running layout")
    a = ap.parse_args()
    try:
        if a.cmd == "invite":
            invite_command(a.address, a.node_json, a.cluster, a.exe)
        elif a.cmd == "join":
            join_command(a.invite, a.node_json, a.exe, a.address)
        else:
            members_command(a)
    except (OSError, ValueError) as e:
        sys.exit(f"stage_join: {e}")


if __name__ == "__main__":
    main()
