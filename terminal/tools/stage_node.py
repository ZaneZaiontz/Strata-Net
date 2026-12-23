"""A remote-stage node agent: starts and stops this PC's Strata stage workers for the layer-split tuner
(tools/stage_tune.py), and reports the PC's GPU, RAM and CPU and the link speed toward other nodes.  Python's
standard library only, so it runs wherever the engine runs (Linux, Windows, WSL).

    python tools/stage_node.py node.json

node.json (paths are this PC's):
    {
      "exe": "/srv/stage/bin/strata",              the engine (strata.exe on Windows)
      "lib_dirs": ["/srv/stage/bin"],              added to LD_LIBRARY_PATH (PATH on Windows)
      "env": {"HSA_ENABLE_SDMA": "0"},             optional: set in the agent's environment, which the workers it
                                                   starts inherit (what this PC's engine needs)
      "bind": "192.0.2.11",                        the address the workers (and the agent) listen on
      "agent_bind": "0.0.0.0",                     optional: the agent's own (default: bind) - "0.0.0.0" also on a
                                                   second NIC, so the tuner's link test runs over the stage link
      "agent_port": 7840,
      "log_dir": "/srv/stage",
      "args": ["--spec", "4", "--max-context", "131072", "--kv", "int8", "--kv-resident", "32768"],
      "tls_dir": "/srv/stage/stage-tls",           this PC's key folder (`strata --stage-keygen DIR`;
                                                   STRATA_STAGE_TLS in the environment, when set, instead)
      "data_dir": "/srv/stage/shipped",            where tools/stage_ship.py writes (optional)
      "pack": ".../packs/<pack>", "native": "...-00001-of-0000N.gguf", "ple_gguf": "...-00002-of-0000N.gguf",
      "expert_profile": ".../expert-profile.bin",  the model a /start that names none runs (optional with data_dir)
      "nemochonk": {"exe": "/srv/stage/bin/strata-nemochonk", "args": [], "lib_dirs": [...]?},
                                                   optional: the engine for a model without a pack (a NemoChonk GGUF)
                                                   and its own arguments: "args" above never reach it; "lib_dirs"
                                                   above count unless it names its own.  Keep both outside data_dir,
                                                   where a /put could replace them
      "drop_cache": true,                          default: drop the model files from the page cache
      "allow_put_bin": false,                      let /put write executables (bin/, mode): the engine shipped
      "allow_fetch": true,                         default: /fetch downloads models into data_dir
      "python": "/srv/stage/venv/bin/python",      optional: the Python /fetch runs (numpy, for the pack)
      "extra_allow": [],                           engine flags a /start may add beyond the default list
      "gpu_clocks": {"graphics": [1500, 1905], "memory": [7001, 7001]}
                                                   optional: lock the GPU's clocks (MHz) while a worker runs - for a
                                                   Windows worker (see Workers.lock_clocks); needs administrator/root
      "restart": true                              default: start a worker that ended by itself again (Workers.exited)
      "max_vram_gb": 8, "max_ram_gb": 16           optional: the most this PC lends a pool (lent): a worker's expert
                                                   cache stops at the VRAM one (--vram-reserve-mib), and a /start
                                                   whose layers' experts need more RAM is refused
      "cards": [0, 1]                              optional: the only cards (nvidia-smi numbers) a worker may run on
      "stage_session_dir": "/srv/stage/sessions",  optional: the folder a worker keeps its half of its main process's
      "stage_session_keep": 4                      session files in, and how many (docs/remote-stage/SESSIONS.md); a
                                                   /start with "session_dir": true passes them (the caller names no path)
      "services": {"NAME": {"start": [...], "stop": [...], "status": [...], "timeout_s": 300}}
                                                   optional: commands this PC runs for /service by name - e.g. another
                                                   engine's server that a main process elsewhere switches to.  Only
                                                   these argument lists run (no shell, nothing from the request)
    }

Who may drive it: the agent speaks HTTPS, TLS 1.3 only, and takes a connection only from a PC whose certificate is
this PC's own or one in tls_dir/peers/ or tls_dir/overseers/ (docs/REMOTE_STAGE.md, "Security").  Without an
overseers/ folder every such PC drives it, as before; with one, only this PC and those in overseers/ do, and a PC
only in peers/ (a stage link neighbour) gets the link tests (LINK_TEST_PATHS) and 403 elsewhere.  A PC only in
tls_dir/link-test/ gets the link tests alone, also without an overseers/ folder; no engine reads that folder.  The
folders are read again when they change, without a restart.  The tuner and the shipper show their PC's certificate,
and check the agent's in turn.  A PC that drives it can start and stop this PC's workers with the engine and model files
node.json names, and the flags in EXTRA_ALLOWED (or "extra_allow"); with "data_dir", write files under it; with
"allow_put_bin", also the engine there (that is running code of their choice - for a node you ship the engine to).

The page cache: a worker reads its layers' experts through the file cache and copies them into pinned memory, and
a shipped file passes through the cache too - left there, a 10-layer worker would take its experts' RAM twice (and
under WSL the VM keeps the cache from Windows).  So the agent drops the files it wrote and the files a worker read
from the cache once the worker listens (posix_fadvise DONTNEED: no root; mapped pages stay).  "drop_cache": false
keeps them (a faster restart with the same layers).

The workers get the folder as STRATA_STAGE_TLS, so they accept the same main processes.  Endpoints (JSON in and
out, https://):
    GET  /ping                 {"ok": true}: a round trip with no work behind it
    GET  /info                 the GPU (nvidia-smi; with the driver also its CUDA index and SMs; else the AMD cards,
                               amd_gpu_info; each with "link_gbps" and "link_at", the transfer speed from RAM a
                               worker's engine last measured on it and when, card_links), RAM, CPU ("cpu":
                               its model and physical cores), "drive": the drive under data_dir (its kind, PCIe
                               generation, whether it can be written, total and free MiB) and the workers running
                               here; "idle": the free VRAM and RAM last read while no worker of this agent ran;
                               "ports": each port's worker - running, restarts so far, its last exit (code, time),
                               the next start's time, its layers ("begin", "end") and cards ("gpu"); "trust": the
                               ids in peers/ and link-test/ and of the drivers (trust_ids); "extra_allow": the engine
                               flags a /start may add (allowed_flags); "limit": the most VRAM and RAM this PC lends
                               and the cards it lends (lent); "nemochonk": {"version"} of node.json's second
                               program (nemochonk_version), only when it names one
    GET  /live                 each GPU's load, temperature, power and VRAM, CPU load and RAM (live_info): cheap, the
                               server asks for it every few seconds
    POST /drive                {"seconds": 2}? (at most 10) - drive_probe on data_dir's model file, one at a time
                               (another meanwhile: 409); /info's "drive" then carries its rates as "read"
    POST /start                {"begin": K, "end": K2?, "next": "host:port"?, "port": 7841, "prefill": 5888,
                                "cache": "auto"|slots, "extra": [...], "model"?: {"dir": D, "native": F, "pack"?: P,
                                "profile"?: R, "ple"?: G}, "session_dir"?: true, "gpu"?: [CARD, ...]}
                               - stops the worker on that port, starts this one and answers when it listens (or with
                               its log's tail when it exits).  "model" runs a model shipped under data_dir
                               (data_dir/models/D/F, data_dir/packs/P), so one agent serves every model shipped to it;
                               one without "pack" runs on node.json's "nemochonk" program;
                               "gpu" runs it on those cards (nvidia-smi numbers, the engine's --gpu) when node.json's
                               "cards" lends them
    POST /stop                 {"port": 7841} (no port: every worker) - and no start again
    GET  /log?port=P&lines=N   a worker's log tail (&prev=1: the last run that listened before this one,
                               stage-worker-P.prev.log)
    POST /sink                 reads the body; answers its bytes and the seconds it took (a link test toward here),
                               and keeps the connection open when it read the body whole
    GET  /source?mib=N         answers N MiB, 0 to 64 (a link test from here); with &bytes=B (1 to 1 MiB) it answers
                               B bytes instead and keeps the connection open
    POST /send                 {"url": "https://other:7840", "mib": 64, "pings": N?, "bursts": [B, ...]?} - sends
                               0 to 64 MiB to another node's /sink; with "pings", also N (up to 100) round trips to
                               its /ping ("ping_ms"); with "bursts" (up to 16), for each size the median ms of five
                               requests of B bytes to its /sink on a warm connection ("bursts_ms")
    POST /put?path=P&offset=N&total=T[&mode=755][&sha256=H]
                               writes the body at byte N of data_dir/P (a file of T bytes, sparse where nothing
                               was written) and answers the body's sha256; P.ranges.json records what is written
                               (with sha256=H only when the body hashes to H: a damaged piece is sent again, and
                               a range recorded before under it is dropped).  Several at once to one file (other
                               offsets) are fine, and a /put answered ok (its body read whole) keeps an HTTP/1.1
                               connection open for the next (every other answer closes it)
    GET  /ranges?path=P        the byte ranges of data_dir/P written so far ([[offset, length], ...]) and its size;
                               "recorded": false when no P.ranges.json is there (the file is whole)
    GET  /sha256?path=P        the sha256 of data_dir/P (a whole file shipped again only when it changed)
    POST /fetch                {"repo": "owner/name", "revision": COMMIT, "files": [PATH, ...], "pack"?: P,
                                "pack_args"?: ["--compat-bf16"], "profile"?: R} - tools/stage_fetch.py
                               get into data_dir, in the background, one at a time (the same request answers the
                               running one, another 409); {"cancel": true} ends it.  It and GET /fetch answer the
                               job: its state (running, done, failed, cancelled), each file's state and bytes
    POST /service              {"name": NAME, "action": "start"|"stop"|"status"} - runs node.json's services[NAME]
                               [action] (one /service at a time) and answers its exit code, seconds and output's tail;
                               404 without that service, 400 without that action
    POST /trust                {"add": [PEM, ...], "drop": [FINGERPRINT, ...], "peers": true?} - an overseer or this
                               PC (403 without an overseers/ folder): writes or deletes certificates in
                               tls_dir/link-test/, or with "peers" in tls_dir/peers/ (trust_request)
The shipped model files keep every offset of the originals, so a node that holds only its layers' bytes (and
every shard's header) loads them as from the whole file - tools/stage_ship.py sends only those.
"""
from __future__ import annotations

import sys
if sys.platform == "win32":
    sys.modules["_wmi"] = None

import copy
import ctypes
import errno
import functools
import hashlib
import http.client
import io
import ipaddress
import json
import math
import mmap
import os
import platform
import random
import re
import shutil
import signal
import socket
import ssl
import statistics
import subprocess
import tempfile
import threading
import time
import urllib.request
from concurrent import futures
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
from strata_control import atomic  # noqa: E402

# engine flags a /start may add (the tuner's): no flag that names a file to write or read
EXTRA_ALLOWED = {"--max-context", "--stage-bind", "--vram-reserve-mib", "--vram-reserve-later-mib", "--spec",
                 "--kv", "--kv-resident", "--pcie-frac", "--pool-workers", "--adapt-every", "--adapt-swaps",
                 "--adapt-decay", "--spec-min-p", "--lookup-max-t",
                 "--vision"}   # a main process that reads images needs its workers' position tables (no file named)
NEMOCHONK_ALLOWED = {"--max-context", "--stage-bind", "--vram-reserve-mib", "--vram-reserve-later-mib", "--kv"}
PLAIN_NAME = re.compile(r"[A-Za-z0-9._-]+")   # a /start's model names: no separator, no drive, no space
SHARD = re.compile(r"(.*)-(\d{5})-of-(\d{5})\.gguf")
EXPERTS = re.compile(r"blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight")
EXPERT_CACHE = re.compile(r"strata generate: expert cache (\d+) slots, ([\d.]+) GiB of VRAM")
PCIE_PROBE = re.compile(r"strata generate: (?:PCIe probe: |layer split: CUDA(\d+) PCIe probe )([\d.]+) GB/s")
LINKS_FILE = "card-links.json"
CARDS_PER_PC = 2
ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
DEVICE_NAME = re.compile(r"(CON|PRN|AUX|NUL|COM\d|LPT\d)(\..*)?", re.I)   # a Windows device in any directory
LISTEN_TIMEOUT_S = 600     # loading a worker's experts: up to ~30 GB from disk on a cold cache
LISTEN_POLL_S = 1.0        # how often a /start reads the worker's log for "listening on"
STOP_TIMEOUT_S = 180       # a worker with ~30 GB of pinned experts takes a while to unpin
RESTART_FIRST_S = 5.0      # a worker that ended by itself starts again after this, doubling up to RESTART_MAX_S
RESTART_MAX_S = 300.0
RESTART_STABLE_S = 600.0   # ... back to RESTART_FIRST_S after a run at least this long
FREE_MARGIN = 10 << 30
FREE_KEEP_MIB = 4608


VERSION_TIMEOUT_S = 10
VERSION_WAIT_S = 1
VERSION_RUNS = futures.ThreadPoolExecutor(1)
HANDSHAKE_TIMEOUT_S = 10  # a peer's TLS handshake, as a worker allows its main process
AGENT_PER_ADDRESS = 32
LINK_TEST_PATHS = {"/ping", "/sink", "/source"}
LINK_DIR = "link-test"
MAX_LINK_CERTS = 64
MAX_JSON_BYTES = 256 << 10
FINGERPRINT = re.compile(r"[0-9a-f]{64}")
MAX_LINK_MIB = 64
MAX_PINGS = 100
MAX_BURSTS = 16
MAX_BURST_BYTES = 1 << 20
BURST_RUNS = 5
FETCH_ENV = {"PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "TMPDIR", "HOME", "USERPROFILE", "LANG", "LC_ALL",
             "HF_ENDPOINT", "HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "NO_PROXY", "SSL_CERT_FILE", "SSL_CERT_DIR"}
NO_ACQUIRE = "STRATA_NO_ACQUIRE"
REPO = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*")
COMMIT = re.compile(r"[0-9a-f]{40}")
MAX_FILES = 64
PACK_FLAGS = ("--compat-bf16",)
DATA = Path(__file__).resolve().parents[1] / "data"


# ---------------------------------------------------------------- TLS (the stage link's keys, stage_tls.hpp)
# Each PC's folder from `strata --stage-keygen DIR`: key.pem, cert.pem and peers/ (the other PCs' cert.pem, as *.pem
# or *.crt), and for the agent overseers/ too.  A peer is accepted when its certificate is this PC's own or one there,
# that certificate itself: each is a trust anchor of its own (PARTIAL_CHAIN), and PinnedSocket then wants the peer's
# own among them (the chain's check alone also passes one an accepted certificate signed, a CA's in peers/ too).  Host
# names and the clock (NO_CHECK_TIME) are not looked at, as in the engine.
PARTIAL_CHAIN = getattr(ssl, "VERIFY_X509_PARTIAL_CHAIN", 0x80000)   # (the flag itself before Python 3.10)
NO_CHECK_TIME = 0x200000   # X509_V_FLAG_NO_CHECK_TIME (OpenSSL 1.1.0 and later; Python has no name for it)
PEM_CERT = re.compile(r"-----BEGIN CERTIFICATE-----[^-]+-----END CERTIFICATE-----")


class NotPinned(ssl.SSLError):
    """The handshake error for a peer certificate that is not one of the pinned ones."""


class PinnedSocket(ssl.SSLSocket):
    """An SSLSocket whose handshake fails unless the peer's certificate is one of its context's `pinned`."""

    def do_handshake(self, block=False):
        super().do_handshake(block)
        pinned = getattr(self.context, "pinned", None)
        if pinned is None:   # a context not made by tls_context: no peer is accepted, rather than any one it trusts
            raise ssl.SSLError(ssl.SSL_ERROR_SSL, "this TLS context has no pinned certificates (tls_context makes them)")
        der = self.getpeercert(binary_form=True)
        if not der or hashlib.sha256(der).hexdigest() not in pinned:
            # Two arguments: with one, str() of an SSLError is its args tuple.
            raise NotPinned(ssl.SSL_ERROR_SSL,
                            f"{peer_name(self) or 'a peer without a certificate'} is not this PC's nor in its "
                            "peers/, overseers/ or link-test/ folder (an accepted certificate signed it, but it is "
                            "not one of them)")


class PinnedContext(ssl.SSLContext):
    """A context of PinnedSockets.  `link_only`: the accepted fingerprints that may run the link tests and nothing
    more (agent_contexts sets them)."""
    sslsocket_class = PinnedSocket
    link_only = frozenset()


def accepted_certs(d: Path, folders=("peers",)) -> str:
    """This PC's certificate and every one in d's `folders`, as one PEM text; a file there without one is an error,
    as it is to the engine (which reads peers/ only)."""
    files = [d / "cert.pem"] + [p for f in folders if (d / f).is_dir() for p in sorted((d / f).iterdir())
                                if p.suffix in (".pem", ".crt") and p.is_file()]
    texts = []
    for p in files:
        t = p.read_text(encoding="ascii", errors="replace")
        if "-----BEGIN CERTIFICATE-----" not in t:
            raise ValueError(f"no certificate in {p}")
        texts.append(t if t.endswith("\n") else t + "\n")
    return "".join(texts)


def fingerprints(pem: str) -> set[str]:
    """The SHA-256 of each certificate in a PEM text, as hex."""
    return {hashlib.sha256(ssl.PEM_cert_to_DER_cert(m.group(0))).hexdigest() for m in PEM_CERT.finditer(pem)}


def canonical_pem(text) -> str:
    """The one certificate in `text`, written again from its DER with plain line ends, so the text that loads here
    also loads from a file on any PC; ValueError when `text` holds not exactly one, or when its DER does not end where
    the certificate's own length says (OpenSSL ignores bytes after it, but they would change its fingerprint)."""
    certs = PEM_CERT.findall(text)
    if len(certs) != 1:
        raise ValueError("not one certificate")
    der = ssl.PEM_cert_to_DER_cert(certs[0])
    if len(der) < 2 or der[0] != 0x30:
        raise ValueError("not a certificate")
    n = der[1] & 0x7F if der[1] & 0x80 else 0
    if 2 + n + (int.from_bytes(der[2:2 + n], "big") if n else der[1]) != len(der):
        raise ValueError("a certificate with bytes after it")
    return ssl.DER_cert_to_PEM_cert(der)


def own_id(d: Path) -> str:
    """This PC's id in a pool: the first 16 hex characters of the SHA-256 of the first certificate in d/cert.pem."""
    first = PEM_CERT.search((d / "cert.pem").read_text(encoding="ascii")).group(0)
    return hashlib.sha256(ssl.PEM_cert_to_DER_cert(first)).hexdigest()[:16]


def trust_stamp(d: Path):
    """The name, size and change time of every file accepted_certs reads, and whether overseers/ is there, to see
    that the key folder changed; None when it cannot be read whole."""
    try:
        files = [d / "cert.pem"] + [p for f in ("peers", "overseers", LINK_DIR) if (d / f).is_dir()
                                    for p in (d / f).iterdir()]
        return sorted((str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in files) + [(d / "overseers").is_dir()]
    except OSError:
        return None


def trust_note(ctx: ssl.SSLContext) -> str:
    """How many certificates a context accepts, and how many of them drive the agent."""
    who = len(ctx.pinned) - len(ctx.link_only) if ctx.drivers is None else len(ctx.drivers)
    return f"{len(ctx.pinned)} certificate(s) accepted, {who} may drive this agent"


TLS_LOCK = threading.Lock()


def reload_tls(cfg: dict) -> ssl.SSLContext:
    """cfg's server and client contexts, made again when its key folder changed since the last look.  While the
    changed folder does not load, they accept only this PC (nobody when its own key does not load either), and the
    error is logged once."""
    with TLS_LOCK:
        d, stamp = cfg["_tls"], trust_stamp(cfg["_tls"])
        if stamp != cfg.get("_stamp"):
            cfg["_stamp"] = stamp
            try:
                cfg["_server_ctx"], cfg["_client_ctx"] = agent_contexts(d)
                sys.stderr.write(f"stage_node: the key folder changed: {trust_note(cfg['_server_ctx'])}\n")
            except (OSError, ssl.SSLError, ValueError) as e:
                who = "only this PC is"
                try:
                    cfg["_server_ctx"], cfg["_client_ctx"] = tls_context(d, True, ()), tls_context(d, False, ())
                except (OSError, ssl.SSLError, ValueError):
                    who = "nobody is"
                    cfg["_server_ctx"] = PinnedContext(ssl.PROTOCOL_TLS_SERVER)
                    cfg["_client_ctx"] = PinnedContext(ssl.PROTOCOL_TLS_CLIENT)
                    cfg["_server_ctx"].pinned = cfg["_server_ctx"].drivers = set()
                sys.stderr.write(f"stage_node: the key folder changed but does not load, {who} accepted until it "
                                 f"does: {e}\n")
        return cfg["_server_ctx"]


def tls_context(d: Path, server: bool, folders=None) -> ssl.SSLContext:
    """TLS 1.3 only, this PC's key, and a peer's certificate required and pinned to accepted_certs of `folders`
    (default: peers/ and overseers/ for the agent's server side, peers/ alone for a client).  `drivers`, on the
    server side: the fingerprints that may drive the agent (this PC's and overseers/), or None without an
    overseers/ folder."""
    folders = (("peers", "overseers") if server else ("peers",)) if folders is None else folders
    ctx = PinnedContext(ssl.PROTOCOL_TLS_SERVER if server else ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    # the security level the engine's link sets (2), whatever the PC's openssl.cnf says (a policy at level 4 refuses
    # the Ed25519 certificate in a Python that keeps OpenSSL's default cipher string, as Ubuntu 24.04's does;
    # python.org's builds set their own, at level 2, since 3.10); TLS 1.2 is off, so of this string only the level
    # counts.  Before the key is loaded: the level is checked there
    ctx.set_ciphers("DEFAULT:@SECLEVEL=2")
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_REQUIRED
    ctx.load_cert_chain(d / "cert.pem", d / "key.pem")
    accepted = accepted_certs(d, folders)
    ctx.load_verify_locations(cadata=accepted)
    ctx.pinned = fingerprints(accepted)
    ctx.drivers = fingerprints(accepted_certs(d, ("overseers",))) \
        if server and "overseers" in folders and (d / "overseers").is_dir() else None
    ctx.verify_flags |= PARTIAL_CHAIN | NO_CHECK_TIME
    if server:
        ctx.num_tickets = 0   # no resumption: every connection shows its certificate
    return ctx


def agent_contexts(d: Path) -> tuple[ssl.SSLContext, ssl.SSLContext]:
    """The agent's server and client contexts: tls_context's, and also the certificates in LINK_DIR/.  On the server
    side those that are only there are `link_only` (the link tests and nothing more, also without overseers/); the
    client side (/send) takes them as agents, so two PCs test their link with no certificate of the other in peers/.
    No engine and no other tool reads LINK_DIR/.  While LINK_DIR/ does not load it is left out (and said so on
    stderr), so a bad file there never costs this PC its peers or its overseer."""
    try:
        server = tls_context(d, True, ("peers", "overseers", LINK_DIR))
        client = tls_context(d, False, ("peers", LINK_DIR))
    except (OSError, ssl.SSLError, ValueError) as e:
        server, client = tls_context(d, True), tls_context(d, False)
        sys.stderr.write(f"stage_node: {LINK_DIR}/ does not load, left out until it does: {e}\n")
    server.link_only = server.pinned - fingerprints(accepted_certs(d, ("peers", "overseers")))
    return server, client


def trust_ids(d: Path) -> dict | None:
    """/info's "trust": the ids (16 hex characters of a fingerprint) in d's peers/ and LINK_DIR/, each apart, and of
    the PCs that drive the agent (this PC and overseers/; None without an overseers/ folder).  None while the folder
    does not load."""
    try:
        own = fingerprints(accepted_certs(d, ()))
        ids = {f: sorted(fp[:16] for fp in fingerprints(accepted_certs(d, (f,))) - own)
               for f in ("peers", "overseers", LINK_DIR)}
    except (OSError, ValueError):
        return None
    return {"peers": ids["peers"], "link_test": ids[LINK_DIR],
            "drivers": sorted(ids["overseers"] + [fp[:16] for fp in own]) if (d / "overseers").is_dir() else None}


def trust_request(d: Path, req: dict) -> tuple[int, dict]:
    """POST /trust, {"add": [PEM, ...], "drop": [FINGERPRINT, ...], "peers": true?}, on d's LINK_DIR/, or with "peers"
    on its peers/, the folder this PC's workers link with (authorized() lets only an overseer or this PC here).  Each
    PEM must hold exactly one certificate that loads; it is written as FINGERPRINT.pem in canonical_pem's
    form, through a temporary file synced to disk.  A drop deletes LINK_DIR/'s files that hold that certificate; in
    peers/ only FINGERPRINT.pem holding that certificate alone, the file an add writes, so a file placed by hand stays.
    This PC's own and an overseer's certificate are refused, as is an add that would leave more than MAX_LINK_CERTS
    files in the folder: a refused call writes nothing.  Windows refuses to replace, move or delete a certificate file
    while it is read, so this waits for the reader (atomic.replace); a file is moved to a name no reader opens, then
    deleted."""
    add, drop, peers = req.get("add", []), req.get("drop", []), req.get("peers", False)
    if not (isinstance(add, list) and isinstance(drop, list) and all(isinstance(x, str) for x in add + drop)) \
            or len(add) > MAX_LINK_CERTS or len(drop) > MAX_LINK_CERTS or type(peers) is not bool:
        return 400, {"ok": False, "error": f"add and drop: lists of at most {MAX_LINK_CERTS} strings each, peers: "
                                           "true or false"}
    if not all(FINGERPRINT.fullmatch(fp) for fp in drop):
        return 400, {"ok": False, "error": "drop: whole SHA-256 fingerprints, 64 lower case hex characters"}
    certs = {}
    for pem in add:
        try:
            if pem.count("-----BEGIN") != 1:
                raise ValueError("not exactly one certificate")
            cert = canonical_pem(pem)
            ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT).load_verify_locations(cadata=cert)
            certs[hashlib.sha256(ssl.PEM_cert_to_DER_cert(cert)).hexdigest()] = cert.encode("ascii")
        except (ssl.SSLError, ValueError) as e:
            return 400, {"ok": False, "error": f"add: a PEM that does not load: {e}"}
    folder = d / ("peers" if peers else LINK_DIR)
    with TLS_LOCK:
        try:
            if (certs.keys() | set(drop)) & fingerprints(accepted_certs(d, ("overseers",))):
                return 400, {"ok": False, "error": "this PC's own certificate and an overseer's are not taken here"}
            files = sorted(folder.iterdir()) if folder.is_dir() else []
            held = {p: fingerprints(p.read_text(encoding="ascii", errors="replace")) for p in files
                    if p.suffix in (".pem", ".crt") and p.is_file()}
            if peers:
                gone = [p for p, fps in held.items() if p.suffix == ".pem" and p.stem in drop and fps == {p.stem}]
            else:
                gone = [p for p, fps in held.items() if fps & set(drop)]
            if certs and len({p.name for p in files} - {p.name for p in gone} | {f"{fp}.pem" for fp in certs}) \
                    > MAX_LINK_CERTS:
                return 400, {"ok": False, "error": f"{folder.name}/ holds at most {MAX_LINK_CERTS} files"}
            folder.mkdir(mode=0o700, exist_ok=True)
            for p in gone:
                tmp = p.with_suffix(".tmp")
                atomic.replace(p, tmp)
                tmp.unlink()
            for fp, cert in certs.items():
                tmp = folder / f".{fp}.tmp"
                with open(tmp, "wb") as f:
                    f.write(cert)
                    f.flush()
                    os.fsync(f.fileno())
                atomic.replace(tmp, folder / f"{fp}.pem")
        except (OSError, ValueError) as e:
            return 500, {"ok": False, "error": str(e)}
    return 200, {"ok": True, "added": len(certs), "dropped": len(gone)}


def tls_dir(given: str | None, who: str) -> Path:
    """The key folder: STRATA_STAGE_TLS, else `given` (a config's tls_dir); exits without one."""
    d = os.environ.get("STRATA_STAGE_TLS") or given or ""
    if not d:
        sys.exit(f"{who}: no key folder (STRATA_STAGE_TLS or the config's tls_dir): make one on each PC with "
                 "`strata --stage-keygen DIR` and copy each PC's DIR/cert.pem into the others' DIR/peers/ "
                 "(docs/REMOTE_STAGE.md)")
    if os.environ.get("STRATA_STAGE_TOKEN"):
        sys.stderr.write(f"{who}: STRATA_STAGE_TOKEN is not used any more (TLS certificates instead)\n")
    return Path(d).resolve()


def client_context(d: Path, who: str) -> ssl.SSLContext:
    try:
        return tls_context(d, server=False)
    except (OSError, ssl.SSLError, ValueError) as e:
        sys.exit(f"{who}: the key folder {d}: {e}")


def agent_url(url: str) -> str:
    """An agent's address as https:// (an http:// one from an older cluster.json is the same agent)."""
    url = url.rstrip("/")
    scheme, sep, rest = url.partition("://")
    return "https://" + rest if sep and scheme.lower() in ("http", "https") else url


def https_opener(ctx: ssl.SSLContext, follow: bool = True) -> urllib.request.OpenerDirector:
    """urllib with this PC's TLS context, https only (any other address fails as an unknown url type: nothing goes
    in the clear), and no proxy from the environment (an agent is a LAN or tunnel address a proxy cannot reach).  A
    redirect is followed unless `follow` is false: then it is an HTTPError."""
    o = urllib.request.OpenerDirector()
    for h in (urllib.request.ProxyHandler({}), urllib.request.UnknownHandler(), urllib.request.HTTPSHandler(context=ctx),
              urllib.request.HTTPDefaultErrorHandler(), *([urllib.request.HTTPRedirectHandler()] if follow else []),
              urllib.request.HTTPErrorProcessor()):
        o.add_handler(h)
    return o


def peer_name(sock: ssl.SSLSocket) -> str:
    """A handshaken peer's certificate: its name and fingerprint, as the engine logs those its keygen makes (a UTF-8
    name; "" without a certificate, "(no name)" without a name).  The peer chose the name: each byte of its UTF-8 but
    printable ASCII becomes "?" (no line of its own, no terminal control or bidi character) and it is cut at 64
    bytes."""
    der = sock.getpeercert(binary_form=True)
    if not der:
        return ""
    try:
        subject = (sock.getpeercert() or {}).get("subject", ())
    except ValueError:
        subject = ()
    cn = next((v for rdn in subject for k, v in rdn if k == "commonName"), "(no name)")
    cn = "".join(chr(b) if 0x20 <= b < 0x7F else "?" for b in cn.encode("utf-8", "replace")[:64])
    return f"{cn} (SHA256:{hashlib.sha256(der).hexdigest()[:16]})"


SERVICE_ACTIONS = ("start", "stop", "status")
SERVICE_TIMEOUT_S = 300.0      # a service command's default limit ("timeout_s", at most SERVICE_TIMEOUT_MAX_S)
SERVICE_TIMEOUT_MAX_S = 3600.0


def check_env(value) -> dict:
    """node.json's "env": {NAME: value} (both text, NAME a variable's name) -> the same, checked (ValueError)."""
    if value is None:
        return {}
    if not isinstance(value, dict) or not all(isinstance(k, str) and ENV_NAME.fullmatch(k) and isinstance(v, str)
                                              for k, v in value.items()):
        raise ValueError("env must be an object of NAME: \"value\" texts")
    return value


def check_nemochonk(value) -> None:
    """ValueError unless node.json's "nemochonk" is None or {"exe": PATH, "args"?: [TEXT, ...], "lib_dirs"?: [PATH,
    ...]} and nothing else."""
    if value is None:
        return
    if not isinstance(value, dict) or not isinstance(value.get("exe"), str) or not value["exe"] \
            or set(value) - {"exe", "args", "lib_dirs"} \
            or not all(isinstance(value.get(k, []), list) and all(isinstance(x, str) for x in value.get(k, []))
                       for k in ("args", "lib_dirs")):
        raise ValueError('nemochonk must be {"exe": PATH, "args": [TEXT, ...], "lib_dirs": [PATH, ...]}, the lists '
                         "optional")


def check_services(value) -> dict:
    """node.json's "services": {NAME: {action: [arg, ...], "timeout_s": S}} -> the same, checked (ValueError)."""
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("services must be an object")
    out = {}
    for name, s in value.items():
        if not PLAIN_NAME.fullmatch(name) or not isinstance(s, dict):
            raise ValueError(f"services: {name!r} must be a plain name with an object")
        one = {}
        for action in SERVICE_ACTIONS:
            cmd = s.get(action)
            if cmd is None:
                continue
            if not (isinstance(cmd, list) and cmd and all(isinstance(x, str) for x in cmd)):
                raise ValueError(f"services.{name}.{action} must be a list of strings")
            one[action] = list(cmd)
        if not one:
            raise ValueError(f"services.{name} has none of {', '.join(SERVICE_ACTIONS)}")
        t = s.get("timeout_s", SERVICE_TIMEOUT_S)
        if isinstance(t, bool) or not isinstance(t, (int, float)) or not 1 <= t <= SERVICE_TIMEOUT_MAX_S:
            raise ValueError(f"services.{name}.timeout_s must be 1..{SERVICE_TIMEOUT_MAX_S:g} s")
        one["timeout_s"] = float(t)
        out[name] = one
    return out


class WindowsJob:
    """A job object holding a command started with CREATE_SUSPENDED and every process it starts, from the first one on,
    so that kill() ends them all.  taskkill /T walks a snapshot of the tree: a child started while it runs outlives it.
    Not kill-on-close unless asked, so what a command leaves running when it ends in time lives on; a daemon can leave
    the job with CREATE_BREAKAWAY_FROM_JOB, as one leaves the process group with setsid on POSIX.  `kill_on_close`:
    everything in the job ends when the last handle to it closes, also when the agent dies.  Jobs nest since Windows 8,
    so the agent may run in a job of its own.  OSError (and the command ended) when the job cannot be made."""

    CREATE_SUSPENDED = 0x4

    def __init__(self, p: subprocess.Popen, kill_on_close: bool = False):
        import ctypes
        from ctypes import wintypes

        class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [("time_limits", ctypes.c_int64 * 2), ("flags", wintypes.DWORD),
                        ("working_set", ctypes.c_size_t * 2), ("processes", wintypes.DWORD),
                        ("affinity", ctypes.c_size_t), ("classes", wintypes.DWORD * 2),
                        ("io_counters", ctypes.c_uint64 * 6), ("memory", ctypes.c_size_t * 4)]

        EXTENDED_LIMIT_INFORMATION, LIMIT_BREAKAWAY_OK = 9, 0x800
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        k32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        self.k32, self.job = k32, k32.CreateJobObjectW(None, None)
        limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION(flags=LIMIT_BREAKAWAY_OK | (0x2000 if kill_on_close else 0))
        if not (self.job and k32.SetInformationJobObject(self.job, EXTENDED_LIMIT_INFORMATION, ctypes.byref(limits),
                                                         ctypes.sizeof(limits))
                and k32.AssignProcessToJobObject(self.job, int(p._handle))):
            e = ctypes.WinError(ctypes.get_last_error())
            p.kill()
            self.close()
            raise e
        ctypes.WinDLL("ntdll").NtResumeProcess(wintypes.HANDLE(int(p._handle)))

    def kill(self):
        """End every process in the job."""
        import ctypes

        if not self.k32.TerminateJobObject(self.job, 1):
            raise ctypes.WinError(ctypes.get_last_error())

    def close(self):
        """Let go of the job; the processes still in it run on."""
        if self.job:
            self.k32.CloseHandle(self.job)


def popen_tree(cmd: list[str], kill_on_close: bool = False, **kw) -> tuple[subprocess.Popen, WindowsJob | None]:
    """Start `cmd` in a process group of its own (a job object on Windows, see WindowsJob for `kill_on_close`), so
    kill_tree() ends it with what it started and still waits for (not a daemon it detached with setsid, which has a
    session of its own)."""
    flags = {"start_new_session": True} if os.name != "nt" else \
        {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | WindowsJob.CREATE_SUSPENDED}
    p = subprocess.Popen(cmd, **flags, **kw)
    return p, WindowsJob(p, kill_on_close) if os.name == "nt" else None


def kill_tree(p: subprocess.Popen, job: WindowsJob | None) -> None:
    """Kill a popen_tree() command and every process in its group or job.  Only while `p` is not reaped and `job` is
    open: after that its process group or handle number can belong to someone else."""
    try:
        if job is None:
            os.killpg(p.pid, signal.SIGKILL)
        else:
            job.kill()
    except OSError:
        p.kill()


def end_tree(p: subprocess.Popen, job: WindowsJob | None) -> None:
    """kill_tree(), then wait for it."""
    kill_tree(p, job)
    p.wait()


def plain_name(v) -> bool:
    """A name this agent takes for a file or folder under data_dir: plain characters, not dots alone, no device."""
    return isinstance(v, str) and bool(PLAIN_NAME.fullmatch(v)) and bool(v.strip(".")) and \
        not DEVICE_NAME.fullmatch(v)


def check_request(repo, revision, files) -> list[str]:
    """The base names of `files` when the repository, the commit and every file are names /fetch takes: .gguf
    paths whose every part is a plain name (/start's rule), no two with the same base name.
    ValueError otherwise."""
    if not isinstance(repo, str) or not REPO.fullmatch(repo):
        raise ValueError(f"repository: owner/name expected, not {repo!r}")
    if not isinstance(revision, str) or not COMMIT.fullmatch(revision):
        raise ValueError(f"commit: a full 40-character commit hash expected, not {revision!r}")
    if not isinstance(files, list) or not 0 < len(files) <= MAX_FILES:
        raise ValueError(f"files: 1 to {MAX_FILES} paths expected")
    names = []
    for f in files:
        parts = f.split("/") if isinstance(f, str) and f.endswith(".gguf") else [""]
        if not all(map(plain_name, parts)):
            raise ValueError(f"file: a .gguf path of plain names expected, not {f!r}")
        names.append(parts[-1])
    if len(set(names)) != len(names):
        raise ValueError("files: two of them have the same name")
    return names


def first_shard(names: list[str]) -> str:
    """The file a pack is built from: shard 1 of a split model, else the only file."""
    hit = [n for n in names if re.search(r"-00001-of-\d{5}\.gguf$", n)]
    if len(hit) == 1 or len(names) == 1:
        return (hit or names)[0]
    raise ValueError("pack: the files must be one model, one file or one with -00001-of- in its name")


def check_pack(names: list[str], pack=None, pack_args=(), profile=None) -> None:
    """ValueError unless the pack and profile options are ones /fetch takes: plain names, flags from PACK_FLAGS only,
    one model's files for a pack (every shard of a split one: iq_pack.py reads them all), a profile this install has."""
    if pack is not None and not plain_name(pack) or profile is not None and not plain_name(profile):
        raise ValueError(f"pack and profile: plain names expected, not {pack!r} and {profile!r}")
    if not isinstance(pack_args, (list, tuple)) or not all(isinstance(a, str) and a in PACK_FLAGS for a in pack_args) \
            or pack_args and not pack:
        raise ValueError(f"pack_args: only {', '.join(PACK_FLAGS)}, and only with a pack")
    if pack is not None:
        first = first_shard(names)
        m = re.search(r"-00001-of-(\d{5})\.gguf$", first)
        shards = {first[:m.start()] + f"-{i:05d}-of-{m.group(1)}.gguf" for i in range(1, int(m.group(1)) + 1)} if m \
            else set()
        if not shards <= set(names):
            raise ValueError(f"pack: every shard of {first} must be among the files")
    if profile is not None and not (DATA / profile).is_file():
        raise ValueError(f"profile: this install has no data/{profile}")


class Services:
    """node.json's named commands, one run at a time.  The output goes to a temporary file, not a pipe: a command
    that leaves a daemon behind (setsid nohup) would otherwise keep the pipe open and the answer would never come."""

    def __init__(self, cfg: dict):
        self.services = cfg.get("_services", {})
        self.lock = threading.Lock()

    def run(self, name, action) -> tuple[int, dict]:
        s = self.services.get(name) if isinstance(name, str) else None
        if s is None:
            return 404, {"ok": False, "error": f"no service {name!r} in node.json"}
        if action not in SERVICE_ACTIONS or action not in s:
            return 400, {"ok": False, "error": f"service {name} has no action {action!r}"}
        # not queued: a caller that gave up must not have its start or stop run later, after it went on
        if not self.lock.acquire(blocking=False):
            return 409, {"ok": False, "error": "another /service is still running"}
        try:
            t0 = time.perf_counter()
            with tempfile.TemporaryFile() as out:
                try:
                    p, job = popen_tree(s[action], stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT)
                    try:
                        rc, err = p.wait(timeout=s["timeout_s"]), None
                    except subprocess.TimeoutExpired:
                        rc, err = None, f"did not finish in {s['timeout_s']:g} s"
                        end_tree(p, job)
                    if job is not None:
                        job.close()
                except OSError as e:
                    rc, err = None, f"could not run: {e}"
                size = out.seek(0, os.SEEK_END)                  # the tail: the last 4 MiB, not the first
                out.seek(max(0, size - (4 << 20)))
                text = out.read().decode("utf-8", errors="replace")
            body = {"ok": rc == 0, "name": name, "action": action, "rc": rc,
                    "seconds": round(time.perf_counter() - t0, 2), "output": tail(text, 40)}
            if err:
                body["error"] = err
            sys.stderr.write(f"stage_node: service {name} {action}: rc {rc}{f' ({err})' if err else ''}\n")
            return 200, body
        finally:
            self.lock.release()


class Fetcher:
    """POST /fetch: downloads into data_dir from Hugging Face by tools/stage_fetch.py get, a child process (and its
    whole tree) of its own, one at a time.  The job, each file's state and bytes come from the child's JSON events.
    The request is checked first, with check_request and check_pack (`get` runs them too); the child gets only the
    checked names on its command line and only FETCH_ENV of this process's environment (a proxy, a mirror).  The job
    lives in this process only: a stopped agent ends the child, and a restarted one knows no job until the next
    /fetch."""

    tool = Path(__file__).resolve().parent / "stage_fetch.py"

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.lock = threading.Lock()
        self.job: dict | None = None
        self.proc: subprocess.Popen | None = None
        self.tree: WindowsJob | None = None

    def status(self) -> dict:
        with self.lock:
            return {"ok": True, "fetch": copy.deepcopy(self.job)}

    def request(self, req: dict) -> tuple[int, dict]:
        """{"cancel": true}, or {"repo", "revision", "files", "pack", "pack_args", "profile"}: start that download, or
        answer the running one."""
        if not self.cfg.get("data_dir"):
            return 400, {"ok": False, "error": "this node has no data_dir"}
        if not self.cfg.get("allow_fetch", True):
            return 403, {"ok": False, "error": "downloads are turned off here (node.json allow_fetch)"}
        if os.environ.get(NO_ACQUIRE, "").strip().lower() in ("1", "true", "yes", "on"):
            return 403, {"ok": False, "error": f"downloads are forbidden in this agent's environment ({NO_ACQUIRE})"}
        if req.get("cancel") is True:
            self.cancel()
            return 200, self.status()
        try:
            names = check_request(req.get("repo"), req.get("revision"), req.get("files"))
            check_pack(names, req.get("pack"), req.get("pack_args", []), req.get("profile"))
        except ValueError as e:
            return 400, {"ok": False, "error": str(e)}
        want = {k: req.get(k, d) for k, d in (("repo", None), ("revision", None), ("files", None), ("pack", None),
                                              ("pack_args", []), ("profile", None))}
        with self.lock:
            if self.job is not None and self.job["state"] == "running":
                if all(self.job[k] == v for k, v in want.items()):
                    return 200, {"ok": True, "fetch": copy.deepcopy(self.job)}
                return 409, {"ok": False, "error": f"another download is running: {self.job['repo']} at "
                                                   f"{self.job['revision']}", "fetch": copy.deepcopy(self.job)}
            options = [*([f"--pack={want['pack']}"] if want["pack"] else []), *want["pack_args"],
                       *([f"--profile={want['profile']}"] if want["profile"] else [])]
            cmd = [self.cfg.get("python") or sys.executable, str(self.tool), "get", "--data-dir",
                   str(self.cfg["data_dir"]), "--jsonl", *options, "--", f"{want['repo']}@{want['revision']}",
                   *want["files"]]
            env = {k: v for k, v in os.environ.items() if k.upper() in FETCH_ENV}
            logs = Path(self.cfg.get("log_dir") or self.cfg["data_dir"])
            try:
                logs.mkdir(parents=True, exist_ok=True)
                with open(logs / "fetch.log", "w") as log:
                    self.proc, self.tree = popen_tree(cmd, True, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                                      stderr=log, env={**env, "PYTHONIOENCODING": "utf-8"},
                                                      encoding="utf-8", errors="replace")
            except OSError as e:
                return 500, {"ok": False, "error": f"could not start the download: {e}"}
            self.job = {**want, "state": "running", "started_at": time.time(), "error": None, "exit_code": None,
                        "pack_state": None, "model": None,
                        "files": {n: {"size": None, "done_bytes": 0, "state": "waiting"} for n in names}}
            threading.Thread(target=self._follow, args=(self.proc, self.tree, self.job), daemon=True).start()
            return 200, {"ok": True, "fetch": copy.deepcopy(self.job)}

    def _follow(self, proc: subprocess.Popen, tree: WindowsJob | None, job: dict) -> None:
        """The child's events into `job` until it ends, then its end."""
        for line in proc.stdout:
            try:
                e = json.loads(line)
                f = job["files"].get(e.get("name") or e.get("label"))
            except (ValueError, AttributeError, TypeError):
                continue
            with self.lock:
                if e.get("event") == "error":
                    job["error"] = e.get("message")
                elif e.get("event") == "pack":
                    job["pack_state"] = e.get("state")
                elif e.get("event") == "done":
                    job["model"] = e.get("model")
                elif f is not None and e.get("event") == "file":
                    f.update(size=e.get("size"), state=e.get("state"))
                    if f["state"] == "ok":
                        f["done_bytes"] = f["size"]
                elif f is not None and e.get("event") == "progress":
                    f["done_bytes"] = e.get("done_bytes")
        rc = proc.wait()
        with self.lock:
            job["exit_code"] = rc
            if job["state"] == "running":
                job["state"] = "done" if rc == 0 else "failed"
            if tree is not None and self.tree is tree:
                tree.close()
                self.tree = None

    def cancel(self) -> None:
        """End the running download and everything it started (also when the agent stops); a child that has ended
        already keeps its own end."""
        with self.lock:
            proc = self.proc
            if self.job is None or self.job["state"] != "running" or proc.poll() is not None:
                return
            self.job["state"] = "cancelled"
            kill_tree(proc, self.tree)
        proc.wait()


def session_args(cfg: dict) -> list[str] | None:
    """node.json "stage_session_dir" (an absolute path on this PC) and "stage_session_keep" (optional, 1..1000000): the
    worker's --stage-session-dir / --stage-session-keep for a /start with "session_dir": true, or None when node.json
    names no folder.  ValueError for a value that is not one.  The folder is this file's alone: a /start names none
    (no /start flag names a file to write or read)."""
    d, keep = cfg.get("stage_session_dir"), cfg.get("stage_session_keep")
    if d is None:
        if keep is not None:
            raise ValueError("stage_session_keep needs stage_session_dir")
        return None
    if not isinstance(d, str) or not d.strip() or any(ord(ch) < 32 for ch in d) or not os.path.isabs(d):
        raise ValueError(f"stage_session_dir must be an absolute path on this PC, not {d!r}")
    out = ["--stage-session-dir", d]
    if keep is not None:
        if isinstance(keep, bool) or not isinstance(keep, int) or not 1 <= keep <= 1000000:
            raise ValueError(f"stage_session_keep must be a whole number from 1 to 1000000, not {keep!r}")
        out += ["--stage-session-keep", str(keep)]
    return out


def load_config(path: str) -> dict:
    """node.json read and checked; its "env" goes into this agent's environment, so every worker it starts and every
    figure it reads (amd_gpu_info's reserve) has it."""
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    if cfg.get("token_file"):
        sys.stderr.write("stage_node: node.json's token_file is not used any more (tls_dir instead)\n")
    try:
        cfg["_services"] = check_services(cfg.get("services"))
        os.environ.update(check_env(cfg.get("env")))
        session_args(cfg)
        check_nemochonk(cfg.get("nemochonk"))
    except ValueError as e:
        sys.exit(f"stage_node: node.json: {e}")
    cfg["_path"] = path
    d = tls_dir(cfg.get("tls_dir"), "stage_node")
    try:
        cfg["_stamp"] = trust_stamp(d)
        cfg["_tls"] = d
        cfg["_server_ctx"], cfg["_client_ctx"] = agent_contexts(d)
    except (OSError, ssl.SSLError, ValueError) as e:
        sys.exit(f"stage_node: the key folder {d}: {e}")
    return cfg


def lent(cfg: dict) -> dict:
    """The most VRAM and RAM this PC lends a pool, node.json's "max_vram_gb" and "max_ram_gb" (GB of 1024 MiB), and
    the cards it lends, its "cards" (nvidia-smi numbers), read from its file again at each call, so the join tool's
    "limit" counts without a restart: {"vram_mib", "ram_mib", "cards"}, None for each not set, not a number above 0
    or, for "cards", not a list of whole numbers.  /info gives them as "limit"."""
    try:
        cfg = {**cfg, **json.loads(Path(cfg["_path"]).read_text(encoding="utf-8"))}
    except (KeyError, OSError, ValueError, TypeError):
        pass
    cards = cfg.get("cards")
    return {**{k: int(gb * 1024) if type(gb) in (int, float) and 0 < gb < 1e6 else None
               for k, gb in (("vram_mib", cfg.get("max_vram_gb")), ("ram_mib", cfg.get("max_ram_gb")))},
            "cards": cards if isinstance(cards, list) and all(type(c) is int for c in cards) else None}


def model_shards(native: Path) -> list[Path]:
    """Every shard of the model whose first shard is `native`, beside it, in order; [native] for a model in one file."""
    split = SHARD.fullmatch(native.name)
    return [native.with_name(f"{split[1]}-{i:05d}-of-{split[3]}.gguf") for i in range(1, int(split[3]) + 1)] \
        if split else [native]


def check_family(heads: list, family: str) -> None:
    """ValueError unless the shards whose headers are `heads` are a model of `family`: no shard names another
    general.architecture (a later shard often names none), and the first one names it and has the family's block count,
    as the engine asks."""
    for head in heads:
        arch = head.metadata.get("general.architecture", family)
        if arch != family:
            raise ValueError(f"{head.path.name} is a {arch} model, not a {family} one")
    if f"{family}.block_count" not in heads[0].metadata:
        raise ValueError(f"{heads[0].path.name} has no {family}.block_count")
    if "general.architecture" not in heads[0].metadata:
        raise ValueError(f"{heads[0].path.name} has no general.architecture")


def experts_mib(native: str, begin: int, end: int | None, family: str | None = None) -> float:
    """The MiB the experts of layers `begin` to `end` (not included; to the trunk's last when None) take in RAM, from
    the headers of every shard of the model file `native` (gguf_reader.GGUFFile).  OSError or ValueError when a shard
    is missing, a header does not read or the model is not of `family`, when given (check_family)."""
    from gguf_reader import GGUFFile
    heads = [GGUFFile(s) for s in model_shards(Path(native))]
    if family is not None:
        check_family(heads, family)
    meta = heads[0].metadata
    arch = meta.get("general.architecture")
    blocks = meta.get(f"{arch}.block_count")
    top = end if end is not None else blocks - int(meta.get(f"{arch}.nextn_predict_layers") or 0) \
        if type(blocks) is int else math.inf
    hits = [(EXPERTS.fullmatch(t.name), t) for h in heads for t in h.tensors]
    return sum(t.expected_bytes() or 0 for m, t in hits if m and begin <= int(m[1]) < top) / 2**20


def served_gpus(gpus: list, cards: list | None = None, allowed: list | None = None) -> list[int]:
    """The cards of `gpus` (a PC's, as /info lists them) the pool uses there, by their place in that list, which is
    nvidia-smi's number for the card: those of `cards` (the owner's choice) it has, an empty list none; with no
    choice (None) the one CUDA numbers 0 (where an engine started without --gpu runs), else the first, or when the
    PC's lender keeps that one out the first card it lends.  The engine's --gpu and a run config's "gpu" number cards
    as nvidia-smi does (by PCI bus); CUDA's own order may differ and is read only from a card's "cuda".  A card not in
    `allowed` (the cards the PC's lender lends, lent_cards; None lends every card) is never in use, and no other card
    takes the place of one the owner chose.  They come in the order an engine runs them: by VRAM, then SMs x top
    clock, then number, so the largest card is last (on a main PC it holds the head)."""
    def ok(i) -> bool:
        return type(i) is int and 0 <= i < len(gpus) and (allowed is None or i in allowed)

    def size(i: int) -> tuple:
        g = gpus[i] if isinstance(gpus[i], dict) else {}
        return g.get("vram_mib") or 0, (g.get("sms") or 0) * (g.get("max_clock_mhz") or 0), i
    if cards is None:
        first = next((i for i, g in enumerate(gpus) if isinstance(g, dict) and g.get("cuda") == 0), 0)
        cards = [first] if ok(first) else [i for i in range(len(gpus)) if ok(i)][:1]
    return sorted((i for i in dict.fromkeys(cards) if ok(i)), key=size)


def card_cuts(begin: int, end: int, cards: list[dict]) -> list[int]:
    """The cuts between a PC's cards over its layers `begin` to `end` (not included), `cards` being its cards as /info
    lists them, in the order they run (served_gpus): each card but the last gets its share of the layers by SMs x top
    clock, rounded down, at most its share by VRAM and at least one, and no cut comes before layer 2 (the engine
    refuses a --layer-split cut below 2); the last card takes the rest.  [] for one card.
    ValueError when a card gives no SMs, top clock or VRAM (a split was only run on NVIDIA cards), or the layers are
    too few for the cards."""
    if len(cards) < 2:
        return []
    keys = ("sms", "max_clock_mhz", "vram_mib")
    if not all(type(c.get(k)) in (int, float) and c[k] > 0 for c in cards for k in keys):
        raise ValueError("several graphics cards can share a PC's layers only when each gives its SMs, top clock and "
                         "VRAM (NVIDIA cards)")
    speed = sum(c["sms"] * c["max_clock_mhz"] for c in cards)
    room = sum(c["vram_mib"] for c in cards)
    cuts, at = [], begin
    for c in cards[:-1]:
        at = max(2, at + max(1, int((end - begin) * min(c["sms"] * c["max_clock_mhz"] / speed, c["vram_mib"] / room))))
        cuts.append(at)
    if at >= end:
        raise ValueError(f"layers {begin} to {end - 1} are too few for {len(cards)} graphics cards")
    return cuts


def member_cards(spec: dict) -> dict:
    """A PC's cluster entry (a member's, or the "main" block) with its "cards" (the owner's choice) cut to the first
    CARDS_PER_PC, the most a PC may use in a pool, however the entry got them."""
    cards = spec.get("cards")
    return {**spec, "cards": cards[:CARDS_PER_PC]} if isinstance(cards, list) else spec


def lent_cards(info: dict) -> list | None:
    """The cards a PC's facts `info` say its lender lends (its "limit"'s "cards", lent); None for every card."""
    limit = info.get("limit") if isinstance(info.get("limit"), dict) else {}
    return limit.get("cards") if isinstance(limit.get("cards"), list) else None


def vram_reserve(args: list, limit_mib: int | None, gpus: list, free: bool = False,
                 windows: bool = os.name == "nt", cards: list | None = None) -> list[str]:
    """card_reserve of each card a worker runs on (served_gpus of `cards`), the first as --vram-reserve-mib and the
    largest of the later ones as --vram-reserve-later-mib (the engine takes one value for every later card), a PC's
    VRAM limit shared over its cards by their size; [] where none is needed.  On `windows`, when the first card gets a
    reserve and the later ones need none and `args` ask none for them, they get the engine's own default
    (engine_reserve_mib): the engine would otherwise give them the first card's."""
    use = served_gpus(gpus, cards)
    total = sum(gpus[i].get("vram_mib") or 0 for i in use)

    def share(card: dict) -> int | None:
        return limit_mib if limit_mib is None or not total else limit_mib * (card.get("vram_mib") or 0) // total
    out = []
    for flag, group in (("--vram-reserve-mib", use[:1]), ("--vram-reserve-later-mib", use[1:])):
        picks = [card_reserve(args, flag, share(gpus[i]), gpus[i], free, windows) for i in group]
        picks = [r for r in picks if r is not None]
        if not picks and out and windows and group and flag not in args:
            picks = [engine_reserve_mib(gpus[i].get("vram_mib") or 0) for i in group]
        out += [flag, str(max(picks))] if picks else []
    return out


def card_reserve(args: list, flag: str, limit_mib: int | None, card: dict, free: bool, windows: bool) -> int | None:
    """The VRAM reserve (`flag`'s) a worker's card gets under a VRAM limit: the card's size less the limit, or the
    reserve `args` ask already when that is more, so the expert cache stops at the limit; None without a limit, a
    card size or a card no larger than the limit.  With `free` (the agent at a worker's start) the card's free VRAM
    counts instead of its size when gpu_info read it: the engine sizes its cache from the VRAM free after its weights,
    so the worker then takes at most the limit whatever else holds the card.  On `windows` it is instead the card's
    size less the lower of the limit and its free VRAM, with or without a limit, and only when that is above what
    `args` ask and the engine's own default (engine_reserve_mib).
    Why Windows differs: there the engine's own free reading misses most of what other programs hold, so what they
    hold has to be in the reserve.  A card that shares the system's memory keeps the rule by its size."""
    asked = [int(v) for f, v in zip(args, args[1:]) if f == flag and str(v).isdigit()]
    seen = free and isinstance(card.get("free_mib"), int) and not card.get("shared")
    if seen and windows and card.get("vram_mib"):
        reserve = card["vram_mib"] - min(card["free_mib"], limit_mib or card["free_mib"])
        top = max([engine_reserve_mib(card["vram_mib"]), *asked[-1:]])
        return reserve if reserve > top else None
    size = card["free_mib"] if seen else card.get("vram_mib")
    if limit_mib is None or not size or size <= limit_mib:
        return None
    return max([size - limit_mib, *asked[-1:]])


def engine_reserve_mib(card_mib: int) -> int:
    """The VRAM reserve the CUDA engine takes by itself on a Windows card of `card_mib` (engine low_vram_rules.hpp
    wddm_effective_reserve_mib): its 700 MiB default, raised to the WDDM floor of 1280 MiB from 15 GiB and 960 MiB
    from 9.5 GiB."""
    return 1280 if card_mib >= 15360 else 960 if card_mib >= 9728 else 700


def bus_key(bus_id: str) -> str:
    """A PCI address without its domain, lower case: nvidia-smi writes the domain with 8 digits, CUDA with 4."""
    return bus_id.split(":", 1)[-1].lower()


@functools.lru_cache(maxsize=1)
def cuda_gpus() -> dict[str, dict]:
    """Each GPU's place in CUDA's order and its SM count, from the driver as the engine reads them (no context is
    made, so no VRAM is taken), by PCI address; {} without a driver."""
    try:
        cu = ctypes.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
    except OSError:
        return {}
    n = ctypes.c_int()
    if cu.cuInit(0) != 0 or cu.cuDeviceGetCount(ctypes.byref(n)) != 0:
        return {}
    gpus = {}
    for i in range(n.value):
        dev, sms, bus = ctypes.c_int(), ctypes.c_int(), ctypes.create_string_buffer(32)
        if (cu.cuDeviceGet(ctypes.byref(dev), i) or cu.cuDeviceGetAttribute(ctypes.byref(sms), 16, dev)
                or cu.cuDeviceGetPCIBusId(bus, 32, dev)):
            continue
        gpus[bus_key(bus.value.decode())] = {"cuda": i, "sms": sms.value}
    return gpus


def uma_reserve_mib(total_mib: int) -> int:
    """The RAM the engine keeps for the desktop beside a GPU that shares it (engine uma_cache.hpp,
    uma_desktop_reserve_bytes): STRATA_UMA_RESERVE_GIB when set, else the larger of 8 GiB and 8% of the RAM."""
    try:
        gib = float(os.environ.get("STRATA_UMA_RESERVE_GIB", ""))
    except ValueError:
        gib = -1.0
    return int(gib * 1024) if gib >= 0 else max(8192, total_mib * 8 // 100)


def amd_gpu_info() -> list[dict]:
    """The AMD cards as setup finds them (setup.amd_gpus: the kernel driver's topology on Linux, the HIP engine's own
    list or the display adapters on Windows), each with its arch and whether it shares the system memory (setup's
    "uma", or an arch of engine_component.HIP_IGPU_ARCHS).  A shared one's memory is what the engine sizes its cache
    from (uma_cache.hpp): the RAM less the desktop's reserve (uma_reserve_mib), free the available RAM less it, both
    within the pool the chip reaches (the kernel's GTT pool, mem_info_gtt_total, else half the RAM).  A card of its
    own gives its size, its free memory unread.  [] without any."""
    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.append(root)
    try:
        import setup
        from strata_control import engine_component
        cards, gtt = setup.amd_gpus(), {d["pci_id"]: d["gtt_gb"] for d in setup.amd_pci_devices()}
    except Exception:
        return []
    ram, out = ram_info(), []
    for g in cards:
        shared = bool(g.get("uma")) or g.get("arch") in engine_component.HIP_IGPU_ARCHS
        total, free = int(float(g.get("vram_gb") or 0) * 1024), None
        if shared and ram.get("total_mib"):
            keep, reach = uma_reserve_mib(ram["total_mib"]), int(gtt.get(g.get("pci_id"), 0) * 1024)
            reach = reach or ram["total_mib"] // 2
            total = min(reach, max(0, ram["total_mib"] - keep))
            free = min(reach, max(0, (ram.get("available_mib") or 0) - keep))
        out.append({"name": g.get("name"), "arch": g.get("arch"), "shared": shared, "vram_mib": total,
                    "free_mib": free, "used_mib": None if free is None else total - free})
    return out


def gpu_info() -> list[dict]:
    """nvidia-smi's GPUs (with the highest SM clock it allows, MHz), each with its CUDA index and SMs (cuda_gpus)
    when the driver gives them; without any, the AMD cards (amd_gpu_info)."""
    smi = shutil.which("nvidia-smi")
    if smi is None:
        return amd_gpu_info()
    q = ("name,memory.total,memory.free,memory.used,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max,"
         "pci.bus_id,clocks.max.sm")
    try:
        out = subprocess.run([smi, f"--query-gpu={q}", "--format=csv,noheader,nounits"], capture_output=True,
                             text=True, timeout=20).stdout
    except (OSError, subprocess.TimeoutExpired):
        return amd_gpu_info()
    gpus = []
    for line in out.strip().splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) < 9:
            continue
        gpus.append({"name": f[0], "vram_mib": int(f[1]), "free_mib": int(f[2]), "used_mib": int(f[3]),
                     "pcie_gen": f[4], "pcie_width": f[5], "pcie_width_max": f[6],
                     "max_clock_mhz": int(f[8]) if f[8].isdigit() else None, **cuda_gpus().get(bus_key(f[7]), {})})
    return gpus or amd_gpu_info()


@functools.lru_cache(maxsize=1)
def meters() -> tuple:
    """The server Monitor's own readers (serve/telemetry.py): a CPU load meter, one monitor_reader per card (AMD
    cards only when no other card is found) and whether each card shares the system's memory (a Mac's, or an AMD chip
    amd_gpu_info calls shared).  Made once when the agent starts, so the first CPU load covers more than an instant.
    (None, [], []) when this install has no serve/ or the readers fail: /live then sends no figures, and the agent
    starts all the same."""
    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.append(root)
    try:
        from serve import telemetry

        def cards(amd: bool) -> list:
            out = []
            while len(out) < 16 and (r := telemetry.monitor_reader(len(out), amd)).ok():
                out.append(r)
            return out
        found = cards(False)
        if found:
            return telemetry._CpuRamFallback(), found, [isinstance(r, telemetry._Metal) for r in found]
        amd = cards(True)
        shared = [bool(g.get("shared")) for g in amd_gpu_info()] if amd else []
        return telemetry._CpuRamFallback(), amd, [i < len(shared) and shared[i] for i in range(len(amd))]
    except Exception:
        return None, [], []


def live_info() -> dict:
    """/live: each card's load %, temperature (C), power (W), VRAM used and in all (MiB) and whether it shares the
    system's memory, from meters(), the CPU load % since the last call and the RAM.  None for a figure that cannot be
    read."""
    cpu, cards, shared = meters()
    gpus = []
    for r, s in zip(cards, shared):
        g = r.read()
        used, total = g.get("mem_used"), g.get("mem_total")
        gpus.append({**{k: g.get(k) for k in ("util", "temp", "power")}, "used_mib": None if used is None else int(used) >> 20,
                     "vram_mib": int(total) >> 20 if total else None, "shared": s})
    return {"gpus": gpus, "cpu_load": cpu.cpu() if cpu else None, "ram": ram_info()}


def idle_reading(gpus: list[dict], ram: dict) -> dict:
    """Free VRAM per GPU (in gpu_info's order) and available RAM, as /info's "idle" gives them."""
    return {"free_mib": [g["free_mib"] for g in gpus], "available_mib": ram.get("available_mib"), "at": time.time()}


def ram_info() -> dict:
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD),
                        ("ullTotalPhys", ctypes.c_uint64), ("ullAvailPhys", ctypes.c_uint64),
                        ("ullTotalPageFile", ctypes.c_uint64), ("ullAvailPageFile", ctypes.c_uint64),
                        ("ullTotalVirtual", ctypes.c_uint64), ("ullAvailVirtual", ctypes.c_uint64),
                        ("ullAvailExtendedVirtual", ctypes.c_uint64)]
        m = MEMORYSTATUSEX(dwLength=ctypes.sizeof(MEMORYSTATUSEX))
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            return {}
        return {"total_mib": m.ullTotalPhys >> 20, "available_mib": m.ullAvailPhys >> 20}
    try:
        mem = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, v = line.split(":", 1)
            mem[k] = int(v.split()[0]) // 1024
        return {"total_mib": mem.get("MemTotal"), "available_mib": mem.get("MemAvailable")}
    except OSError:
        return {}


@functools.lru_cache(maxsize=1)
def cpu_info() -> dict:
    """The CPU's model and physical cores, read once: /proc/cpuinfo on Linux, the registry and
    GetLogicalProcessorInformationEx on Windows.  None for what the system does not give."""
    if os.name == "nt":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                model = winreg.QueryValueEx(k, "ProcessorNameString")[0].strip() or None
        except OSError:
            model = None
        k32, n = ctypes.windll.kernel32, ctypes.c_ulong()
        k32.GetLogicalProcessorInformationEx(0, None, ctypes.byref(n))
        buf = ctypes.create_string_buffer(n.value)
        if not n.value or not k32.GetLogicalProcessorInformationEx(0, buf, ctypes.byref(n)):
            return {"model": model, "cores": None}
        cores = at = 0
        while at < n.value and (size := int.from_bytes(buf.raw[at + 4:at + 8], "little")):
            cores, at = cores + 1, at + size
        return {"model": model, "cores": cores or None}
    try:
        text = Path("/proc/cpuinfo").read_text()
    except OSError:
        text = ""
    cpus = [dict(map(str.strip, line.split(":", 1)) for line in block.splitlines() if ":" in line)
            for block in text.split("\n\n")]
    cores = {(c.get("physical id"), c["core id"]) for c in cpus if "core id" in c}
    return {"model": next((c["model name"] for c in cpus if c.get("model name")), None), "cores": len(cores) or None}


PCIE_GENS = {2.5: 1, 5.0: 2, 8.0: 3, 16.0: 4, 32.0: 5, 64.0: 6}
WINDOWS_BUSES = {7: "usb", 11: "sata", 17: "nvme"}
GENERIC_READ, FILE_SHARE_READ, FILE_SHARE_WRITE, FILE_SHARE_DELETE, OPEN_EXISTING = 0x80000000, 1, 2, 4, 3
FILE_FLAG_NO_BUFFERING, IOCTL_STORAGE_QUERY_PROPERTY = 0x20000000, 0x2D1400
STORAGE_DEVICE_PROPERTY, STORAGE_SEEK_PENALTY_PROPERTY = 0, 7


@functools.lru_cache(maxsize=None)
def disk_kind(dev, root: str = "/sys") -> tuple:
    """(kind, PCIe generation) of the disk under a folder, read once per disk.  Linux: `dev` is the folder's st_dev,
    and sysfs gives the disk (through partitions and device mapper layers of one slave), its transport from its path,
    whether it is rotational and an NVMe drive's link speed.  Windows: `dev` is the drive ("C:"), and the volume's
    storage descriptor gives its bus and seek penalty (no PCIe generation).  The transport comes first: a USB bridge
    often calls an SSD rotational.  None for what the system does not say."""
    gen = None
    if os.name == "nt":
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32")
        k32.CreateFileW.restype = wintypes.HANDLE
        h = k32.CreateFileW(f"\\\\.\\{dev}", 0, FILE_SHARE_READ | FILE_SHARE_WRITE, None, OPEN_EXISTING, 0, None)
        if h in (None, ctypes.c_void_p(-1).value):
            return None, None
        try:
            def query(prop: int) -> bytes | None:
                out, n = ctypes.create_string_buffer(1024), wintypes.DWORD()
                ok = k32.DeviceIoControl(wintypes.HANDLE(h), IOCTL_STORAGE_QUERY_PROPERTY,
                                         prop.to_bytes(4, "little") + bytes(8), 12, out, 1024, ctypes.byref(n), None)
                return out.raw[:n.value] if ok else None
            desc, seek = query(STORAGE_DEVICE_PROPERTY), query(STORAGE_SEEK_PENALTY_PROPERTY)
        finally:
            k32.CloseHandle(wintypes.HANDLE(h))
        transport = WINDOWS_BUSES.get(int.from_bytes(desc[28:32], "little")) if desc and len(desc) >= 32 else None
        rotational = None if not seek or len(seek) < 9 else "1" if seek[8] else "0"
    else:
        def read(p: Path) -> str | None:
            try:
                return p.read_text().strip()
            except OSError:
                return None
        p = Path(root, "dev", "block", f"{os.major(dev)}:{os.minor(dev)}").resolve()
        while len(slaves := list(p.glob("slaves/*"))) == 1:
            p = slaves[0].resolve()
        if (p / "partition").exists():
            p = p.parent
        s = p.as_posix()
        transport = next((t for t, key in (("nvme", "/nvme/"), ("usb", "/usb"), ("sata", "/ata")) if key in s), None)
        rotational = read(p / "queue" / "rotational")
        if transport == "nvme":
            speed = read(Path(s.split("/nvme/")[0], "current_link_speed")) or ""
            try:
                gen = PCIE_GENS.get(float(speed.split(" ")[0]))
            except ValueError:
                pass
    if transport == "sata":
        transport = {"1": "hdd", "0": "sata"}.get(rotational)
    return transport, gen


@functools.lru_cache(maxsize=None)
def can_write(folder: str) -> bool:
    """Whether this agent can make a file in a folder, by making one that is gone again on close (os.access only
    reads the read-only flag on Windows).  The answer is from the first look: a drive that turns read-only later
    shows as writable until the agent restarts, so /info does not write to the folder every time it is asked."""
    try:
        with tempfile.TemporaryFile(dir=folder):
            return True
    except OSError:
        return False


def drive_info(folder: str) -> dict | None:
    """The drive a folder is on: its kind (disk_kind), whether this agent can write the folder (can_write) and its
    total and free MiB; None when the folder is missing or its room cannot be read."""
    if not os.path.isdir(folder):
        return None
    try:
        kind, gen = disk_kind(os.path.splitdrive(os.path.abspath(folder))[0] if os.name == "nt" else
                              os.stat(folder).st_dev)
        use = shutil.disk_usage(folder)
    except OSError:
        return None
    return {"kind": kind, "pcie_gen": gen, "writable": can_write(folder), "total_mib": use.total >> 20,
            "free_mib": use.free >> 20}


def release() -> str | None:
    """The release this agent's files come from: a packaged Terminal's VERSION file, else the source tree's
    LINK_VERSION; None when neither can be read."""
    here = Path(__file__).resolve().parents
    for p in (here[1] / "VERSION", here[2] / "LINK_VERSION"):
        try:
            text = p.read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if text:
            return text
    return None


def nemochonk_version(cfg: dict) -> str | None:
    """The version of node.json's "nemochonk" program (program_version), run on a thread of its own.  The
    caller waits VERSION_WAIT_S at most, then gets None; the run goes on, and a later call gets its answer."""
    own = {**cfg, **cfg["nemochonk"]}
    run = VERSION_RUNS.submit(program_version, own["exe"], own.get("lib_dirs", []))
    try:
        return run.result(VERSION_WAIT_S)
    except futures.TimeoutError:
        run.cancel()
        return None


def program_version(exe: str, lib_dirs: list = (), env: dict | None = None) -> str | None:
    """The version the engine program `exe` prints for --version ("strata-nemochonk 0.1.89" is "0.1.89"), run in
    `env` (this process's when None) with `lib_dirs`.  A printed version is kept for that build of the file and that
    environment.  None when it cannot be run, takes over VERSION_TIMEOUT_S or prints none."""
    path = shutil.which(exe)
    try:
        env = with_libs(dict(os.environ if env is None else env), lib_dirs)
        return printed_version(path, tuple(sorted(env.items())), os.stat(path).st_mtime_ns) if path else None
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


@functools.lru_cache(maxsize=8)
def printed_version(path: str, env: tuple, stamp: int) -> str:
    """program_version's run of `path` in `env` (its items), kept until its modification time `stamp` changes.  A run
    without a version raises (OSError, subprocess.TimeoutExpired, ValueError), so it is not kept."""
    r = subprocess.run([path, "--version"], stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8",
                       errors="replace", timeout=VERSION_TIMEOUT_S, env=dict(env))
    found = re.search(r"\b\d+(?:\.\d+)+\S*", r.stdout)
    if not found or r.returncode != 0:
        raise ValueError(f"{path} --version printed no version")
    return found[0]


def pc_info(folder: str | None = None) -> dict:
    """This PC's facts as /info gives them: its system, release, CPU, GPUs, RAM and the drive `folder` is on (None
    without a folder).  The agent, the tuner's check and the server's pool page all read them here."""
    return {"system": platform.platform(), "engine": release(), "cpu": cpu_info(), "gpus": gpu_info(),
            "ram": ram_info(), "drive": drive_info(folder) if folder else None}


DRIVE_SLICE = 768 << 10
DRIVE_PROBE = threading.Lock()


def stored_ranges(p: str) -> list[list[int]]:
    """The byte ranges of a file that hold its data, [[offset, length], ...]: a shipped file's store record (the
    sidecar GET /ranges reads), else the whole file."""
    if Store.side(Path(p)).exists():
        return Store({}).read_side(Path(p))["ranges"]
    return [[0, os.path.getsize(p)]]


def model_file(folder: str) -> tuple[tuple[str, list[list[int]]] | None, bool]:
    """The regular file at most three folders below `folder` with the most stored bytes (64 MiB or more) and its
    stored ranges, or None; and whether a file that would have won was passed over as mostly empty.  Passed over:
    unfinished downloads (*.part, sized whole while pieces arrive), files whose store record cannot be read, and on
    Linux files whose allocated size is under half their stored bytes (sparse with no record; Windows gives no
    allocated size this cheaply)."""
    best, most, empty = None, (64 << 20) - 1, False
    for root, dirs, files in os.walk(folder):
        if len(Path(root).relative_to(folder).parts) >= 3:
            dirs.clear()
        for name in files:
            p = os.path.join(root, name)
            if name.endswith(".part") or not os.path.isfile(p):
                continue
            try:
                ranges = [[int(off), int(n)] for off, n in stored_ranges(p)]
                stored = sum(n for _, n in ranges)
                blocks = getattr(os.stat(p), "st_blocks", None)
            except (OSError, ValueError, TypeError, KeyError):
                continue
            if stored <= most:
                continue
            if blocks is not None and blocks * 512 < stored / 2:
                empty = True
                continue
            best, most = (p, ranges), stored
    return best, empty


def read_starts(ranges: list[list[int]], size: int) -> list[tuple[int, int]]:
    """The first and the last 4 KiB-aligned offset of a read of `size` bytes that lies wholly inside each range that
    can hold one."""
    starts = []
    for off, n in ranges:
        a0, a1 = -(-off // 4096) * 4096, (off + n) // 4096 * 4096
        if a1 - a0 >= size:
            starts.append((a0, a1 - size))
    return starts


def open_unbuffered(path: str) -> tuple[io.FileIO, bool]:
    """The file opened past the page cache (O_DIRECT; FILE_FLAG_NO_BUFFERING on Windows) and True, or opened plainly
    and False where the system has no O_DIRECT (macOS) or the file system refuses it."""
    if os.name == "nt":
        import msvcrt
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32")
        k32.CreateFileW.restype = wintypes.HANDLE
        h = k32.CreateFileW(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, None,
                            OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, None)
        if h not in (None, ctypes.c_void_p(-1).value):
            return io.FileIO(msvcrt.open_osfhandle(h, os.O_RDONLY | os.O_BINARY), "rb"), True
    elif hasattr(os, "O_DIRECT"):
        try:
            return io.FileIO(os.open(path, os.O_RDONLY | os.O_DIRECT), "rb"), True
        except OSError as e:
            if e.errno != errno.EINVAL:
                raise
    return io.FileIO(path, "rb"), False


def timed_reads(path: str, threads: int, size: int, seconds: float, offset, together: bool) -> tuple[float, bool]:
    """MB/s of `threads` threads, each with its own handle and page-aligned buffer, reading `size` bytes at
    offset(thread, n) until `seconds` have passed, and whether every handle was unbuffered.  together: the threads'
    reads are one batch, and the next batch starts when all of them have landed."""
    end = time.monotonic() + seconds
    stop = threading.Event()
    batch = threading.Barrier(threads, action=lambda: time.monotonic() >= end and stop.set())
    done, direct, errors = [0] * threads, [], []

    def run(i: int) -> None:
        f = buf = None
        try:
            f, unbuffered = open_unbuffered(path)
            direct.append(unbuffered)
            buf = mmap.mmap(-1, size)
            n = 0
            while not stop.is_set():
                f.seek(offset(i, n))
                done[i] += f.readinto(buf)
                n += 1
                if together:
                    batch.wait()
                elif time.monotonic() >= end:
                    break
        except threading.BrokenBarrierError:
            pass
        except (OSError, ValueError) as e:
            errors.append(e)
            batch.abort()
        finally:
            for x in (buf, f):
                if x is not None:
                    x.close()

    t0 = time.monotonic()
    pool = [threading.Thread(target=run, args=(i,)) for i in range(threads)]
    for t in pool:
        t.start()
    for t in pool:
        t.join()
    if errors:
        raise errors[0]
    return sum(done) / (time.monotonic() - t0) / 1e6, all(direct)


def drive_probe(folder: str, seconds: float = 2.0) -> dict:
    """How fast the drive serves the engine's two read patterns on the file under `folder` with the most stored bytes
    (model_file), each for `seconds`, past the page cache and writing nothing.  Every read lies inside one stored
    range: a shipped file's holes would read as zeros at no cost.  Decode mirrors FileExpertSource::fill_many with one
    missed expert per batch: its three 768 KiB role slices at random places in flight together.  Prompt mirrors the
    prefill stagers and FileExpertSource::copy_blobs: 32 threads, each reading 6 MiB windows (down to 1 MiB when no
    range holds one) one after another from its own place.  One read a thread, not a stager's three: at 6 MiB the
    drive is the limit either way.  "direct": false when the file system refused unbuffered reads.  "file_mib": the
    stored MiB."""
    found, empty = model_file(folder) if os.path.isdir(folder) else (None, False)
    if found is None:
        return {"ok": False, "error": "the model file is mostly empty" if empty else
                "no model file (64 MiB or more) under the folder"}
    path, ranges = found
    stored = sum(n for _, n in ranges)
    largest = max((hi - lo + (1 << 20) for lo, hi in read_starts(ranges, 1 << 20)), default=0)
    if largest == 0:
        return {"ok": False, "error": "no stored range of the model file holds a 1 MiB read"}
    window = min(8 * DRIVE_SLICE, largest)
    slices = read_starts(ranges, DRIVE_SLICE)
    weights = [hi - lo + 4096 for lo, hi in slices]
    windows = [s for lo, hi in read_starts(ranges, window) for s in range(lo, hi + 1, window)]

    def slice_at(i: int, n: int) -> int:
        lo, hi = random.choices(slices, weights)[0]
        return lo + random.randrange((hi - lo) // 4096 + 1) * 4096

    try:
        decode, d1 = timed_reads(path, 3, DRIVE_SLICE, seconds, slice_at, True)
        prompt, d2 = timed_reads(path, 32, window, seconds,
                                 lambda i, n: windows[(len(windows) * i // 32 + n) % len(windows)], False)
    except (OSError, ValueError) as e:
        return {"ok": False, "error": str(e)}
    return {"ok": True, "decode_mb_s": round(decode, 1), "prompt_mb_s": round(prompt, 1), "direct": d1 and d2,
            "file_mib": stored >> 20, "at": int(time.time())}


def drive_request(cfg: dict, req: dict) -> tuple[int, dict]:
    """POST /drive {"seconds": S}: a drive_probe of data_dir, one at a time for the whole agent (another meanwhile
    gets 409); the last one's rates stay in cfg["_drive_read"] for /info's drive until the agent ends."""
    s = req.get("seconds", 2.0)
    if isinstance(s, bool) or not isinstance(s, (int, float)) or not 0 < s <= 10:
        return 400, {"ok": False, "error": "seconds must be a number above 0 and at most 10"}
    if not cfg.get("data_dir"):
        return 400, {"ok": False, "error": "this node has no data_dir"}
    if not DRIVE_PROBE.acquire(blocking=False):
        return 409, {"ok": False, "error": "busy"}
    try:
        r = drive_probe(cfg["data_dir"], float(s))
    finally:
        DRIVE_PROBE.release()
    if r["ok"]:
        cfg["_drive_read"] = {k: r[k] for k in ("decode_mb_s", "prompt_mb_s", "direct", "at")}
    return (200 if r["ok"] else 400), r


def expert_cache_mib(text: str) -> int | None:
    """The expert cache a worker's log says it set aside on its card (EXPERT_CACHE's last line), in MiB; None
    without one."""
    found = EXPERT_CACHE.findall(text)
    return round(float(found[-1][1]) * 1024) if found else None


def worker_cards(req: dict, gpus: list, allowed: list | None) -> list[int]:
    """The cards a /start runs its worker on, as nvidia-smi numbers them: its "gpu" list, else the one served_gpus
    picks (CUDA 0's, or the first card `allowed` lends), in served_gpus' order.  ValueError for a "gpu" that is not a
    list of this PC's card numbers, each once, or when a card is not one of `allowed` (node.json "cards", the cards
    this PC lends; None lends every card) or it lends none."""
    asked = req.get("gpu")
    if asked is not None and (not isinstance(asked, list) or not asked
                              or not all(type(c) is int and 0 <= c < len(gpus) for c in asked)
                              or len(set(asked)) != len(asked)):
        raise ValueError(f"gpu must list this PC's cards by number, each once ({len(gpus)} found)")
    cards = served_gpus(gpus, asked, allowed if asked is None else None)
    if allowed == []:
        raise ValueError("this PC lends no graphics card (node.json cards)")
    if allowed is not None and (not cards or not set(cards) <= set(allowed)):
        raise ValueError(f"this PC lends only the cards {allowed} (node.json cards): name them in gpu")
    return cards


def worker_split(req: dict, cards: list[int]) -> list[int]:
    """The cuts a /start's "split" gives between the worker's `cards` (worker_cards'), as layer numbers: one fewer than
    the cards, whole numbers, rising, above its "begin" and below its "end" when it has one; [] for one card (or none
    seen) without one.  ValueError for any other "split" (the engine checks the last layer against the model)."""
    split = [] if req.get("split") is None else req["split"]
    ok = isinstance(split, list) and len(split) == max(0, len(cards) - 1) and all(type(k) is int for k in split)
    edges = [int(req["begin"]), *split, math.inf if req.get("end") is None else int(req["end"])] if ok else []
    if not ok or not all(a < b for a, b in zip(edges, edges[1:])):
        raise ValueError("split must give one cut fewer than the cards in gpu, inside this worker's layers")
    return split


def probe_links(text: str, cards: list[int]) -> dict[int, float]:
    """The transfer speed from RAM (GB/s) a worker's or engine's log `text` says the engine measured on each card at
    its start ("PCIe probe" lines: the first card's, then "layer split: CUDA<n>" for later ones), by nvidia-smi
    number: CUDA n is the nth of `cards`, the cards it was started on in --gpu's order (the engine numbers the cards
    --gpu names in that order).  The last line of a card wins."""
    found = {}
    for m in PCIE_PROBE.finditer(text):
        n = int(m[1] or 0)
        if n < len(cards):
            found[cards[n]] = float(m[2])
    return found


def card_links(path: Path, found: dict[int, float] | None = None, gpus: list = ()) -> dict[str, list]:
    """The last transfer speed from RAM measured on each card, by nvidia-smi number as text: [GB/s, epoch seconds,
    the card's name in `gpus` (gpu_info's)], kept in the JSON file `path` so it outlives the worker and the agent,
    after writing `found` (probe_links, measured now) into it; {} when the file cannot be read."""
    try:
        links = json.loads(path.read_text(encoding="utf-8"))
        links = links if isinstance(links, dict) else {}
    except (OSError, ValueError):
        links = {}
    if found:
        links.update({str(i): [gbps, int(time.time()), gpus[i].get("name") if i < len(gpus) else None]
                      for i, gbps in found.items()})
        try:
            path.write_text(json.dumps(links), encoding="utf-8")
        except OSError:
            pass
    return links


def with_links(gpus: list, links: dict) -> list:
    """`gpus` (/info's) with each card's "link_gbps" and "link_at" from card_links' `links`, None when never read or
    read on a card of another name (one swapped or numbered anew since)."""
    def link(i: int) -> list:
        v = links.get(str(i))
        return v[:2] if isinstance(v, list) and len(v) == 3 and v[2] == gpus[i].get("name") else [None, None]
    return [{**g, **dict(zip(("link_gbps", "link_at"), link(i)))} for i, g in enumerate(gpus)]


def packless(req: dict) -> bool:
    """Whether a /start names a model without a pack: a NemoChonk GGUF, which node.json's "nemochonk" program runs."""
    return isinstance(req.get("model"), dict) and req["model"].get("pack") is None


class Workers:
    """The workers this agent started, by port.

    Supervision ("restart", on unless node.json says false): a worker that ends without a /stop (a stall report, a
    crash, a lost GPU) is started again with its port's last /start that listened, after RESTART_FIRST_S, doubling
    up to RESTART_MAX_S; a run of RESTART_STABLE_S or more starts the wait from RESTART_FIRST_S again.  A start that
    fails counts as an end.  /stop, a new /start on the port and the agent's end cancel it: each port has a
    generation, and a start or a timer of an older one does nothing: it checks before it stops the port's worker,
    where it registers its own (killing it) and while it waits for it to listen."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.procs: dict[int, subprocess.Popen] = {}
        self.lock = threading.Lock()
        self.start_lock = threading.Lock()   # one /start at a time (two on a port would orphan the first)
        self.clock_lock = threading.Lock()   # a clock lock or reset with its nvidia-smi calls, one at a time
        self.clocks_locked = False
        self.closing = False                 # the agent is stopping: a /start under way stops its own worker
        self.gens: dict[int, int] = {}       # a port's generation: /stop and /start move it on
        self.reqs: dict[int, dict] = {}      # a port's last /start that listened: what a restart runs
        self.timers: dict[int, threading.Timer] = {}   # a pending restart
        self.status: dict[int, dict] = {}    # restarts so far, the last exit, the next start (see ports())
        # whether a port's log is of a run that listened (only those become .prev.log; a log from before this agent
        # counts as one); under start_lock, as every _start
        self.listened: dict[int, bool] = {}
        self.cache_mib: dict[int, int | None] = {}   # the running worker's expert cache, from its log
        self.cards: dict[int, list[int]] = {}
        self.clock_ids: set[str] = set()
        self.idle: dict = {}

    def log_path(self, port: int, prev: bool = False) -> Path:
        return Path(self.cfg.get("log_dir", ".")) / f"stage-worker-{port}{'.prev' if prev else ''}.log"

    def links_path(self) -> Path:
        """Where card_links keeps this PC's transfer speeds: beside the workers' logs."""
        return Path(self.cfg.get("log_dir", ".")) / LINKS_FILE

    @staticmethod
    def say(msg: str) -> None:
        """A supervision decision, on the agent's stdout."""
        print(f"stage_node: {msg}", flush=True)

    def _forget(self, ports) -> None:
        """Under self.lock: no start again on these ports (their next generation)."""
        for p in ports:
            self.gens[p] = self.gens.get(p, 0) + 1
            self.reqs.pop(p, None)
            self.cache_mib.pop(p, None)
            self.cards.pop(p, None)
            t = self.timers.pop(p, None)
            if t is not None:
                t.cancel()
            if p in self.status:
                self.status[p]["next_restart_at"] = None

    def stop(self, port: int | None) -> list[int]:
        with self.lock:
            ports = [port] if port is not None else list(set(self.procs) | set(self.reqs) | set(self.timers))
            self._forget(ports)
        return self._stop_procs(ports)

    def _stop_procs(self, ports: list[int]) -> list[int]:
        with self.lock:
            procs = [(p, self.procs.pop(p, None)) for p in ports]
        stopped = []
        for p, proc in procs:   # waited for outside the lock: /info answers meanwhile
            if proc is None or proc.poll() is not None:
                continue
            proc.terminate()
            try:
                proc.wait(STOP_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(30)
            stopped.append(p)
        self.reset_clocks()
        return stopped

    def close(self) -> None:
        """The agent is stopping: every worker, and the one a /start under way is starting; no restart after."""
        with self.lock:
            self.closing = True
        self.stop(None)

    def start(self, req: dict) -> dict:
        """A /start: it replaces what the port ran (and a restart pending there); remembered when it listens.  One
        that is refused (see _refusal) leaves the port as it was: its worker, its supervision, a restart pending."""
        refused = self._refusal(req)
        if refused is not None:
            return refused
        port = int(req.get("port", 7841))
        with self.lock:
            self._forget([port])
            gen = self.gens[port]
            if port in self.status:
                self.status[port].update(restarts=0, backoff=0.0)
        with self.start_lock:
            return self._start(req, gen)

    def exited(self, port: int, gen: int, code, ran_s: float) -> None:
        """A worker of generation `gen` ended by itself (or its restart failed): start it again after the backoff,
        unless the port moved on (/stop, /start), the agent is stopping or node.json says "restart": false."""
        now = time.time()
        with self.lock:
            st = self.status.setdefault(port, {"restarts": 0, "backoff": 0.0})
            st.update(last_exit=code, last_exit_at=now)
            if self.gens.get(port) == gen:
                self.cache_mib.pop(port, None)
            req = self.reqs.get(port) if not self.closing and self.gens.get(port) == gen else None
            if req is not None and not self.cfg.get("restart", True):
                self.say(f"worker {port} ended (exit {code}) after {ran_s:.0f} s: not started again "
                         f"(node.json \"restart\": false)")
            elif req is not None:
                if ran_s >= RESTART_STABLE_S:
                    st["backoff"] = 0.0
                delay = RESTART_FIRST_S if st["backoff"] <= 0 else min(st["backoff"] * 2, RESTART_MAX_S)
                st["backoff"] = delay
                st["next_restart_at"] = now + delay
                t = threading.Timer(delay, self._restart, (port, gen))
                t.daemon = True
                self.timers[port] = t
                t.start()
                self.say(f"worker {port} ended (exit {code}) after {ran_s:.0f} s: starting it again in {delay:g} s "
                         f"(restart {st['restarts'] + 1})")
        self.reset_clocks()   # none runs here now, or none until the restart

    def _restart(self, port: int, gen: int) -> None:
        with self.lock:
            if self.closing or self.gens.get(port) != gen or port not in self.reqs:
                return
            self.timers.pop(port, None)
            st = self.status[port]
            st["next_restart_at"] = None
            st["restarts"] += 1
            req = self.reqs[port]
        self.say(f"worker {port}: starting it again (restart {st['restarts']})")
        t0 = time.time()
        try:
            with self.start_lock:
                r = self._start(req, gen)
        except Exception as e:  # noqa: BLE001 - on the timer's thread: a failed restart, not the end of supervision
            r = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        if r.get("ok"):
            self.say(f"worker {port}: listening again after {r['seconds']} s")
        else:
            self.say(f"worker {port}: the restart failed: {r.get('error') or 'exit ' + str(r.get('exit'))}")
            self.exited(port, gen, r.get("exit"), time.time() - t0)

    def _wait(self, port: int, gen: int, proc: subprocess.Popen, t0: float) -> None:
        """A worker that listened: its end, whoever caused it (a /stop moved the generation on: no restart)."""
        code = proc.wait()
        with self.lock:
            if self.procs.get(port) is proc:
                self.procs.pop(port)
        self.exited(port, gen, code, time.time() - t0)

    def ports(self) -> dict[str, dict]:
        """/info's "ports": each port's worker - running, restarts so far, the last exit's code and time (epoch s),
        the next start's time (epoch s) while one is pending, the layers its last /start that listened gave
        ("begin", "end"; None when none is remembered, "end" None for the last worker), the cards it runs on ("gpu",
        worker_cards; None when none is remembered), the cuts between them ("split", worker_split; None for one card)
        and the running worker's expert cache in MiB from its log
        ("expert_cache_mib", expert_cache_mib; None when it did not say or runs no more)."""
        with self.lock:
            out = {}
            for p in sorted(set(self.procs) | set(self.status) | set(self.reqs)):
                st = self.status.get(p, {})
                proc = self.procs.get(p)
                req = self.reqs.get(p, {})
                out[str(p)] = {"running": proc is not None and proc.poll() is None,
                               "supervised": p in self.reqs and bool(self.cfg.get("restart", True)),
                               "restarts": st.get("restarts", 0), "last_exit": st.get("last_exit"),
                               "last_exit_at": st.get("last_exit_at"), "next_restart_at": st.get("next_restart_at"),
                               "begin": req.get("begin"), "end": req.get("end"), "gpu": self.cards.get(p),
                               "split": req.get("split") or None,
                               "expert_cache_mib": self.cache_mib.get(p)}
            return out

    def program(self, req: dict) -> dict:
        """The node.json settings of the program a /start runs: for a model without a pack the "nemochonk" block's
        "exe", "args" and, when it has them, "lib_dirs" replace node.json's own."""
        return {**self.cfg, "args": [], **self.cfg["nemochonk"]} if packless(req) else self.cfg

    def model(self, req: dict) -> dict:
        """The model files a worker runs: node.json's, or a model shipped under data_dir that /start names -
        {"model": {"dir": D, "native": F, "pack"?: P, "profile"?: R, "ple"?: G}} is data_dir/models/D/F,
        data_dir/packs/P, data_dir/data/R (default: node.json's expert_profile, else data/expert-profile.bin) and,
        only when named, data_dir/models/D/G for --ple-gguf (a worker never runs the PLE layer; the engine finds the
        shard by tensor name), tools/stage_ship.py's layout.  Without a pack ("" then, and no profile) it
        runs only where node.json has a "nemochonk" program.  Names of letters, digits, '.', '_' and '-' only, not
        dots alone and not a Windows device, so every path stays inside data_dir (a Windows "C:.." would replace the
        root); a symlink the PC's owner put under data_dir is followed (/put makes none)."""
        c = self.cfg
        m = req.get("model")
        if m is None:
            missing = [k for k in ("pack", "native", "expert_profile") if not c.get(k)]
            if missing:
                raise ValueError(f"node.json names no {', '.join(missing)}: /start must name a model shipped here")
            return {k: str(c.get(k) or "") for k in ("pack", "native", "ple_gguf", "expert_profile")}
        if not c.get("data_dir"):
            raise ValueError("this node has no data_dir: it runs node.json's model only")
        plain = packless(req)
        if not isinstance(m, dict) or not all(isinstance(m.get(k), str) for k in ("dir", "native")):
            raise ValueError('model: {"dir": ..., "native": ..., "pack": ...} expected')
        for k in ("dir", "native", "pack", "profile", "ple"):
            v = m.get(k)
            if v is not None and (not isinstance(v, str) or not PLAIN_NAME.fullmatch(v) or not v.strip(".")
                                  or DEVICE_NAME.fullmatch(v)):
                raise ValueError(f"model {k}: a plain file or directory name expected, not {v!r}")
        if plain and not c.get("nemochonk"):
            raise ValueError('a model without a pack needs a "nemochonk" program, and this PC\'s node.json has none')
        root = Path(c["data_dir"])
        mdir = root / "models" / m["dir"]
        out = {"pack": None if plain else root / "packs" / m["pack"], "native": mdir / m["native"],
               "ple_gguf": mdir / m["ple"] if m.get("ple") and not plain else None,
               "expert_profile": None if plain else root / "data" / m["profile"] if m.get("profile") else
               Path(c.get("expert_profile") or root / "data" / "expert-profile.bin")}
        for k in ("native",) if plain else ("pack", "native", "expert_profile"):
            if not out[k].exists():
                raise ValueError(f"model {k} is not shipped here: tools/stage_ship.py first")
        return {k: str(p or "") for k, p in out.items()}

    def _refusal(self, req: dict) -> dict | None:
        """A start's answer when it cannot run here (a number that is not one, flags not allowed, cards it cannot or may
        not run on (worker_cards), a relay without both end and next, a model not shipped here, a session folder or an
        expert cache other than auto for a model without a pack, an expert cache other than auto while this PC lends a
        set VRAM or layers whose experts take more RAM than this PC lends, lent, or than its available RAM less
        FREE_KEEP_MIB, what it keeps for the worker itself, as the pool's server counts it); None when it can.  The
        available RAM is read now, or while a worker of this agent runs (its RAM comes back when it stops) it is the
        reading from before it started (note_idle).  A model without a pack is refused when a shard is missing or cannot
        be read, or is another family's; with a pack, layers whose size cannot be read are refused only under a RAM
        limit."""
        try:
            int(req.get("port", 7841)), int(req["begin"]), int(req.get("prefill", 2048))
            if req.get("end") is not None:
                int(req["end"])
        except (KeyError, TypeError, ValueError):
            return {"ok": False, "error": "begin, end, port and prefill must be whole numbers"}
        plain = packless(req)
        bad = refused_flags(req.get("extra", []), NEMOCHONK_ALLOWED if plain else allowed_flags(self.cfg))
        if bad:
            return {"ok": False, "error": f"flags not allowed here: {bad} "
                                          f"({'a model without a pack' if plain else 'node.json extra_allow'})"}
        if (req.get("end") is None) != (req.get("next") is None):
            return {"ok": False, "error": "a relay needs both end and next"}
        sd = req.get("session_dir", False)
        if not isinstance(sd, bool):
            return {"ok": False, "error": "session_dir must be true or false"}
        if plain and (sd or str(req.get("cache", "auto")) != "auto"):
            return {"ok": False, "error": "a model without a pack takes no session_dir, and its cache must be auto"}
        try:
            allowed = lent(self.cfg)["cards"]
            if req.get("gpu") is not None or allowed is not None or req.get("split") is not None:
                worker_split(req, worker_cards(req, gpu_info(), allowed))
            if sd and session_args(self.cfg) is None:
                return {"ok": False, "error": "session_dir: this PC's node.json names no stage_session_dir (the "
                                              "folder its workers keep session files in)"}
            native = self.model(req)["native"]
        except ValueError as e:
            return {"ok": False, "error": str(e)}
        limits = lent(self.cfg)
        vram, ram = limits["vram_mib"], limits["ram_mib"]
        if vram is not None and str(req.get("cache", "auto")) != "auto":
            return {"ok": False, "error": f"this PC lends at most {vram / 1024:g} GB of VRAM (node.json max_vram_gb), "
                                          f"so its expert cache must be auto, not {req['cache']}"}
        free = (self.idle if self.running() else ram_info()).get("available_mib")
        end = None if req.get("end") is None else int(req["end"])
        size = functools.partial(experts_mib, family="nemochonk") if plain else experts_mib
        try:
            need = size(native, int(req["begin"]), end)
        except (OSError, ValueError) as e:
            if plain:
                return {"ok": False, "error": f"this model cannot run here: {e}"}
            if ram is None:
                return None
            return {"ok": False, "error": f"this PC lends at most {ram / 1024:g} GB of RAM (node.json max_ram_gb), and "
                                          f"the size of these layers cannot be read: {e}"}
        if ram is not None and need > ram:
            return {"ok": False, "error": f"these layers need {need / 1024:.1f} GB of RAM, and this PC lends at most "
                                          f"{ram / 1024:g} GB (node.json max_ram_gb)"}
        if isinstance(free, int) and need > free - FREE_KEEP_MIB:
            return {"ok": False, "error": f"these layers need {need / 1024:.1f} GB of RAM, and this PC has "
                                          f"{free / 1024:.1f} GB free, of which it keeps {FREE_KEEP_MIB / 1024:g} GB "
                                          f"for the worker itself"}
        return None

    def _start(self, req: dict, gen: int) -> dict:
        """_launch, under start_lock: an exception in it (reading the log, say) stops the worker it started, so none
        runs that no thread waits on (a restart's then counts as a failed one)."""
        try:
            return self._launch(req, gen)
        except Exception:
            self._stop_procs([int(req.get("port", 7841))])
            raise

    def _launch(self, req: dict, gen: int) -> dict:
        port = int(req.get("port", 7841))
        refused = self._refusal(req)   # (again for a restart: a shipped model may be gone since)
        if refused is not None:
            return refused
        extra = [str(a) for a in req.get("extra", [])]
        try:
            m = self.model(req)
        except ValueError as e:   # (removed since the check)
            return {"ok": False, "error": str(e)}
        with self.lock:   # a restart that waited for start_lock while a /stop or a /start moved the port on
            if self.gens.get(port, 0) != gen:
                return {"ok": False, "port": port, "error": "stopped meanwhile"}
        self._stop_procs([port])
        c = self.program(req)
        gpus = gpu_info()
        try:
            cards = worker_cards(req, gpus, lent(c)["cards"])
            split = worker_split(req, cards)
        except ValueError as e:
            return {"ok": False, "port": port, "error": str(e)}
        args = [c["exe"], "--serve", "--stage-worker", str(port), "--stage-begin", str(int(req["begin"]))]
        if req.get("end") is not None:
            args += ["--stage-end", str(int(req["end"])), "--stage-next", str(req["next"])]
        if req.get("gpu") is not None or lent(c)["cards"] is not None:
            args += ["--gpu", ",".join(map(str, cards))]
        if split:
            args += ["--layer-split", ",".join(map(str, split)),
                     "--split-device", ",".join(str(i) for i in range(1, len(cards)))]
        args += ["--pack", m["pack"]] if m["pack"] else []
        args += ["--native", m["native"]] + (["--ple-gguf", m["ple_gguf"]] if m["ple_gguf"] else [])
        if m["pack"]:
            args += ["--expert-profile", m["expert_profile"], "--expert-cache", str(req.get("cache", "auto"))]
        args += ["--prefill", str(int(req.get("prefill", 2048))), "--stage-bind", c["bind"]]
        args += [str(a) for a in c.get("args", [])]
        if req.get("session_dir") is True:   # (node.json's folder, checked by _refusal: the caller names no path;
            args += session_args(c) or []   # before extra: an extra ending in a flag cannot take its value)
        args += extra
        limit = lent(c)["vram_mib"]
        if limit is not None or os.name == "nt":
            args += vram_reserve(args, limit, gpus, free=True, cards=cards)
        env = dict(os.environ)
        env.pop("STRATA_STAGE_TOKEN", None)
        env["STRATA_STAGE_TLS"] = str(c["_tls"])
        env["STRATA_REMOTE_TIMING"] = "1"
        with_libs(env, c.get("lib_dirs", []))
        log = self.log_path(port)
        try:   # the last run that listened stays readable (its stall report, say); one that never did is overwritten
            if self.listened.get(port, True) and log.exists():
                os.replace(log, self.log_path(port, prev=True))
        except OSError:
            pass   # (then it is overwritten, as before)
        self.listened[port] = False
        kw = {"start_new_session": True} if os.name != "nt" else {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
        try:
            with open(log, "wb") as fh:
                proc = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT, env=env,
                                        **kw)
        except OSError as e:   # a wrong exe or log_dir: an answer, not a dropped connection
            return {"ok": False, "port": port, "error": f"cannot start the worker: {e}"}
        t0 = time.time()
        with self.lock:
            # close() has run or is running, or a /stop or /start moved the port on: neither would see this worker
            gone = "the agent is stopping" if self.closing else \
                "stopped meanwhile" if self.gens.get(port, 0) != gen else None
            if gone is None:
                self.procs[port] = proc
        if gone is not None:
            proc.kill()
            proc.wait(30)
            return {"ok": False, "port": port, "error": gone}
        clock_note = self.lock_clocks(cards)   # (the worker reads its experts for seconds before its first window)
        while time.time() - t0 < LISTEN_TIMEOUT_S:
            time.sleep(LISTEN_POLL_S)
            if self.gens.get(port, 0) != gen:   # a /stop or a /start (waiting for this one) moved the port on
                self._stop_procs([port])
                return {"ok": False, "port": port, "error": "stopped meanwhile"}
            text = log.read_text(encoding="utf-8", errors="replace")
            if "listening on" in text:
                self.listened[port] = True
                if c.get("drop_cache", True):   # its experts are pinned now: the cached file pages are a second copy
                    for f in model_files(m):
                        drop_cache(f)
                with self.lock:
                    if self.gens.get(port, 0) == gen:
                        self.reqs[port] = req   # what a restart runs
                        self.cache_mib[port] = expert_cache_mib(text)
                        self.cards[port] = cards
                card_links(self.links_path(), probe_links(text, cards), gpus)
                threading.Thread(target=self._wait, args=(port, gen, proc, t0), daemon=True).start()
                r = {"ok": True, "port": port, "seconds": round(time.time() - t0, 1), "log": tail(text, 25)}
                if clock_note:
                    r["clocks"] = clock_note
                return r
            if proc.poll() is not None:
                with self.lock:
                    if self.procs.get(port) is proc:
                        self.procs.pop(port)
                self.reset_clocks()
                return {"ok": False, "port": port, "exit": proc.returncode, "log": tail(text, 40)}
        self._stop_procs([port])
        return {"ok": False, "port": port, "error": f"not listening after {LISTEN_TIMEOUT_S} s",
                "log": tail(log.read_text(encoding="utf-8", errors="replace"), 40)}

    def lock_clocks(self, cards: list[int] = ()) -> str:
        """node.json "gpu_clocks": {"graphics": [MIN, MAX], "memory": [MIN, MAX], "gpu"?: INDEX} (MHz) - held with
        nvidia-smi -lgc/-lmc (on GPU INDEX and the worker's `cards`, else every GPU) while a worker runs here, and
        reset when none does (a /stop, a worker that exits, the agent stopped by Ctrl+C, SIGTERM or Ctrl+Break; not a
        killed agent or a closed console window: then `nvidia-smi -rgc` and `-rmc` reset them, as does a reboot).
        Why: a stage worker's GPU idles between decode windows (the other stages run meanwhile), and the Windows driver
        lowers its clocks then - an RTX 3070 spent 94% of a decode run below P2 (P5: 810 MHz memory) and its windows
        took 12-22 ms instead of 3.7-4.1 ms locked.  The Linux driver held P2 throughout.  Locking needs an
        administrator (Windows) or root; otherwise the reply says "NOT locked" and the worker runs unlocked.  Returns a
        note for the /start reply ("" when nothing was asked)."""
        gc = self.cfg.get("gpu_clocks")
        if not gc:
            return ""
        smi = shutil.which("nvidia-smi")
        if smi is None:
            return "gpu_clocks: NOT locked (no nvidia-smi)"
        ids = sorted({str(gc["gpu"]), *map(str, cards)}) if gc.get("gpu") is not None else []
        dev = ["-i", ",".join(ids)] if ids else []
        notes = []
        with self.clock_lock:   # a reset under way finishes first; one that follows sees the flag and the worker
            if not self.running():
                return ""        # the worker exited already: nothing to hold the clocks for
            with self.lock:
                self.clocks_locked = True
                self.clock_ids.update(ids)
            for key, flag in (("graphics", "-lgc"), ("memory", "-lmc")):
                if key not in gc:
                    continue
                lo, hi = (gc[key], gc[key]) if isinstance(gc[key], int) else gc[key]
                try:
                    p = subprocess.run([smi, *dev, flag, f"{int(lo)},{int(hi)}"], capture_output=True, text=True,
                                       timeout=30)
                    out = (p.stdout + p.stderr).strip().splitlines()
                    notes.append(f"{key} {lo}-{hi} MHz: " + ("locked" if p.returncode == 0 else
                                                              "NOT locked (" + (out[0] if out else
                                                                                f"exit {p.returncode}") +
                                                              "; the agent needs administrator / root)"))
                except (OSError, subprocess.TimeoutExpired) as e:
                    notes.append(f"{key}: NOT locked ({e})")
        return "; ".join(notes)

    def reset_clocks(self) -> None:
        """Undo lock_clocks once no worker runs here."""
        with self.clock_lock:
            with self.lock:
                if not self.clocks_locked or any(p.poll() is None for p in self.procs.values()):
                    return
                self.clocks_locked = False
                ids, self.clock_ids = sorted(self.clock_ids), set()
            smi = shutil.which("nvidia-smi")
            dev = ["-i", ",".join(ids)] if ids else []
            for flag in ("-rgc", "-rmc"):
                try:
                    subprocess.run([smi, *dev, flag], capture_output=True, timeout=30)
                except (OSError, subprocess.TimeoutExpired, TypeError):
                    pass

    def reap(self) -> None:
        """Forget the workers that exited on their own, and reset the clocks if none runs."""
        with self.lock:
            for p in [p for p, proc in self.procs.items() if proc.poll() is not None]:
                self.procs.pop(p)
        self.reset_clocks()

    def running(self) -> list[int]:
        with self.lock:
            return [p for p, proc in self.procs.items() if proc.poll() is None]

    def note_idle(self, gpus: list[dict], ram: dict) -> dict:
        """/info's "idle": the free VRAM and RAM last read while no worker of this agent ran (a running worker hides
        what a planner needs); {} until then."""
        if not self.running():
            self.idle = idle_reading(gpus, ram)
        return self.idle


def allowed_flags(cfg: dict) -> list[str]:
    """The engine flags a /start may add here: EXTRA_ALLOWED and node.json's "extra_allow" (/info's "extra_allow")."""
    return sorted(EXTRA_ALLOWED | set(cfg.get("extra_allow", [])))


def refused_flags(extra: list, allowed: list) -> list[str]:
    """The flags of a /start's "extra" that are not in `allowed` (allowed_flags): a /start with any is refused."""
    return [str(a) for a in extra if str(a).startswith("-") and str(a) not in allowed]


def with_libs(env: dict, lib_dirs: list) -> dict:
    """env with node.json's "lib_dirs" (where the engine's libraries are) first on LD_LIBRARY_PATH (PATH on
    Windows)."""
    libs = os.pathsep.join(lib_dirs)
    if libs:
        var = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
        env[var] = libs + (os.pathsep + env[var] if env.get(var) else "")
    return env


def tail(text: str, n: int) -> list[str]:
    return text.splitlines()[-n:]


def drop_cache(path: Path, offset: int = 0, length: int = 0) -> None:
    """Drop a file's clean pages from the page cache (Linux; elsewhere nothing)."""
    if not hasattr(os, "posix_fadvise"):
        return
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
    except OSError:
        pass
    finally:
        os.close(fd)


def new_sparse(p: Path, total: int) -> None:
    """p emptied and grown to total bytes, all of them a hole: the bytes nobody writes take no disk."""
    with open(p, "wb", buffering=0) as f:
        if os.name != "nt":
            f.truncate(total)
            return
        # Windows: a file is not sparse unless marked (NTFS and ReFS write a gap as zeros), and the CRT's
        # truncate grows a file by writing zeros itself; SetEndOfFile grows it as a hole
        import ctypes
        import msvcrt
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        h = wintypes.HANDLE(msvcrt.get_osfhandle(f.fileno()))
        done = wintypes.DWORD()
        FSCTL_SET_SPARSE = 0x900C4
        # no dense fallback: the first write near a shard's end would then write every byte before it (tens of GB)
        if not k32.DeviceIoControl(h, FSCTL_SET_SPARSE, None, 0, None, 0, ctypes.byref(done), None):
            raise ctypes.WinError(ctypes.get_last_error(),
                                  f"{p}: cannot mark it sparse - put data_dir on NTFS or ReFS (not FAT32/exFAT)")
        f.seek(total)
        if not k32.SetEndOfFile(h):
            raise ctypes.WinError(ctypes.get_last_error(), f"{p}: cannot grow it to {total} bytes")


def model_files(cfg: dict) -> list[Path]:
    """The files a worker reads: the GGUF shards next to "native", the pack's files."""
    out: list[Path] = []
    if cfg.get("native"):
        out += sorted(Path(cfg["native"]).parent.glob("*.gguf"))
    if cfg.get("pack") and Path(cfg["pack"]).is_dir():
        out += [p for p in Path(cfg["pack"]).rglob("*") if p.is_file()]
    return out


def merge_ranges(rs: list[list[int]]) -> list[list[int]]:
    out: list[list[int]] = []
    for off, n in sorted(rs):
        if out and off <= out[-1][0] + out[-1][1]:
            out[-1][1] = max(out[-1][1], off + n - out[-1][0])
        else:
            out.append([off, n])
    return out


def cut_range(rs: list[list[int]], off: int, n: int) -> list[list[int]]:
    """rs without the bytes [off, off + n)."""
    out: list[list[int]] = []
    for o, k in rs:
        if o < off:
            out.append([o, min(k, off - o)])
        if o + k > off + n:
            s = max(o, off + n)
            out.append([s, o + k - s])
    return out


class Store:
    """data_dir: the shipped files and, next to each, the byte ranges written so far (P.ranges.json)."""

    def __init__(self, cfg: dict):
        self.root = Path(cfg["data_dir"]).resolve() if cfg.get("data_dir") else None
        self.drop = bool(cfg.get("drop_cache", True))
        self.allow_bin = bool(cfg.get("allow_put_bin", False))
        self.lock = threading.Lock()

    def path(self, rel: str) -> Path:
        if self.root is None:
            raise ValueError("this node has no data_dir")
        with self.lock:   # not while a /put creates the file: Windows' realpath can answer "\\?\C:\..." meanwhile
            p = (self.root / rel).resolve()
        if self.root not in p.parents:
            raise ValueError(f"{rel}: outside data_dir")
        return p

    @staticmethod
    def side(p: Path) -> Path:
        return p.with_name(p.name + ".ranges.json")

    def read_side(self, p: Path) -> dict:
        """{"fp": the source's fingerprint, "ranges": [[offset, length], ...]} (an old list: no fingerprint)."""
        s = self.side(p)
        if not s.exists():
            return {"fp": None, "ranges": []}
        d = json.loads(s.read_text())
        return d if isinstance(d, dict) else {"fp": None, "ranges": d}

    def ranges(self, rel: str) -> dict:
        """/ranges: the file's size (None: missing), the ranges written and the source's fp, and "recorded": whether
        a sidecar records them (a shipped part, holes elsewhere; even with no range yet), else the file is whole."""
        p = self.path(rel)
        with self.lock:   # not a sidecar a /put is rewriting
            d = self.read_side(p)
            recorded = self.side(p).exists()
        return {"ok": True, "path": rel, "size": p.stat().st_size if p.exists() else None, "ranges": d["ranges"],
                "fp": d["fp"], "recorded": recorded}

    def put(self, rel: str, offset: int, total: int, body, n: int, mode: str | None, fp: str | None,
            want: str | None = None) -> dict:
        """`want`: the body's sha256 as the shipper read it - the range is recorded only when the bytes that arrived
        hash to it (else they stay on disk unrecorded, and the next ship sends them again).  A piece whose n bytes
        would leave the drive less than FREE_MARGIN free is refused before anything is written or a file is made."""
        p = self.path(rel)
        bin_dir = self.root / "bin"
        if not self.allow_bin and (mode or p == bin_dir or bin_dir in p.parents):
            return {"ok": False, "error": "this node does not take executables (node.json allow_put_bin)"}
        with self.lock:
            p.parent.mkdir(parents=True, exist_ok=True)
            free = shutil.disk_usage(p.parent).free
            if free - n < FREE_MARGIN:
                return {"ok": False, "error": f"not enough space on this PC's drive for {p.name}: "
                                              f"{free / 1e9:.1f} GB free, and {FREE_MARGIN >> 30} GiB must stay free"}
            d = self.read_side(p) if p.exists() else {"fp": None, "ranges": []}
            # (a sidecar without a fingerprint, from before they existed: kept, and it takes this one)
            if not p.exists() or p.stat().st_size != total or (fp and d["fp"] is not None and d["fp"] != fp):
                # a new file, or a different source (size or fingerprint): what was written of it is void
                new_sparse(p, total)
                self.side(p).write_text(json.dumps({"fp": fp, "ranges": []}))
        # the body streamed to disk 4 MiB at a time, hashed on the way; a handle of this request's own, so /puts at
        # other offsets of the file (the shipper's pieces in flight) write at once without a lock (Windows has no
        # pwrite: an own handle has its own position); the sidecar's read-merge-write is under the lock
        h = hashlib.sha256()
        with open(p, "r+b") as f:
            f.seek(offset)
            left = n
            while left > 0:
                chunk = body.read(min(left, 4 << 20))
                if not chunk:
                    break
                f.write(chunk)
                h.update(chunk)
                left -= len(chunk)
            if self.drop:   # written through: not left in the page cache
                f.flush()
                os.fsync(f.fileno())
        if self.drop:
            drop_cache(p, offset, n)
        bad = (f"the body ended {left} bytes short" if left else
               "sha256 differs: the piece arrived damaged (not recorded)" if want is not None and h.hexdigest() != want
               else None)
        with self.lock:
            d = self.read_side(p)
            if bad:   # these bytes are on disk now: a range an earlier put recorded there is no longer sure
                self.side(p).write_text(json.dumps({"fp": d["fp"], "ranges": cut_range(d["ranges"], offset, n - left)}))
                return {"ok": False, "error": bad, "sha256": h.hexdigest()}
            if p.stat().st_size != total or (fp and d["fp"] is not None and d["fp"] != fp):
                # another ship (a different source) started the file anew meanwhile: these bytes are not its
                return {"ok": False, "error": "the file was started anew by another ship meanwhile (not recorded)"}
            if mode:
                os.chmod(p, int(mode, 8))
            self.side(p).write_text(json.dumps({"fp": d["fp"] or fp,
                                                "ranges": merge_ranges(d["ranges"] + [[offset, n]])}))
        return {"ok": True, "sha256": h.hexdigest(), "bytes": n}


class Body:
    """A request body of n bytes: what is left of it to read."""

    def __init__(self, f, n: int):
        self.f, self.left = f, n

    def read(self, k: int) -> bytes:
        b = self.f.read(min(k, self.left))
        self.left -= len(b)
        return b

    def drain(self) -> None:
        while self.left > 0 and self.read(1 << 20):
            pass


def make_handler(cfg: dict, workers: Workers, store: Store, services: Services | None = None,
                 fetcher: Fetcher | None = None):
    services = services if services is not None else Services(cfg)
    fetcher = fetcher if fetcher is not None else Fetcher(cfg)

    class Handler(BaseHTTPRequestHandler):
        # HTTP/1.1, but only a /put answered ok (its body read whole) keeps the connection (the shipper's next piece
        # follows on it), and a /ping, a /sink read whole and a /source of bytes (a link test's next ping or burst
        # does); every other answer closes it, as HTTP/1.0 did - no handler is left with an unread body before a next
        # request.  An idle kept connection is closed after `timeout` s (its thread freed).
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True
        timeout = 600
        peer = ""   # the handshaken peer's certificate (peer_name)
        peer_fp = ""

        def handle(self):
            # the TLS handshake first, on this request's thread (the server's accept never waits for one), within
            # HANDSHAKE_TIMEOUT_S: a peer whose certificate this PC does not accept, or one without TLS, gets no answer
            try:
                self.connection.settimeout(HANDSHAKE_TIMEOUT_S)
                self.connection.do_handshake()
                self.peer = peer_name(self.connection)
                self.peer_fp = hashlib.sha256(self.connection.getpeercert(binary_form=True) or b"").hexdigest()
                self.connection.settimeout(self.timeout)
            except (ssl.SSLError, OSError, AttributeError) as e:
                sys.stderr.write(f"stage_node: {self.client_address[0]} refused: TLS: {e}\n")
                self.close_connection = True
                return
            super().handle()

        def log_request(self, code="-", size="-"):
            """Logs every request except a /live answered with 200, which the server asks for every few seconds."""
            if not (getattr(self, "path", None) == "/live" and code == 200):
                super().log_request(code, size)

        def log_message(self, fmt, *args):   # one line per request on stderr
            text = (fmt % args).encode("unicode_escape").decode("ascii")
            sys.stderr.write("stage_node: %s %s %s\n" % (self.address_string(), self.peer, text))

        def reply(self, code: int, obj, keep: bool = False) -> None:
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            if not keep:
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def authorized(self, path: str) -> bool:
            """A peer the key folder accepts now (not only when it connected) that may drive this agent, or any
            accepted one for a link test.  A peer only in LINK_DIR/ runs the link tests alone, and /trust needs an
            overseers/ folder (without one the overseer cannot be told apart)."""
            ctx = reload_tls(cfg)
            accepted = bool(self.peer) and self.peer_fp in ctx.pinned
            link_only = self.peer_fp in ctx.link_only
            drives = not link_only and (self.peer_fp in ctx.drivers if ctx.drivers is not None else path != "/trust")
            if accepted and (drives or path in LINK_TEST_PATHS):
                return True
            self.reply(403, {"ok": False, "error": "no TLS peer certificate" if not self.peer else
                             f"{self.peer} is not accepted here any more" if not accepted else
                             f"{self.peer} is only in this PC's {LINK_DIR}/: link tests only" if link_only else
                             "this PC has no overseers/ folder: give it certificates by hand" if ctx.drivers is None
                             else f"{self.peer} is not in this PC's overseers/: link tests only"})
            return False

        def body_json(self) -> dict:
            """The request's JSON body; ValueError when its Content-Length is not a number from 0 to
            MAX_JSON_BYTES (a body over that is read and dropped first, up to MAX_LINK_MIB, so the 400 arrives)."""
            n = int(self.headers.get("Content-Length") or 0)
            if not 0 <= n <= MAX_JSON_BYTES:
                Body(self.rfile, min(max(n, 0), MAX_LINK_MIB << 20)).drain()
                raise ValueError(f"a body is 0 to {MAX_JSON_BYTES >> 10} KiB, not {n} bytes")
            return json.loads(self.rfile.read(n) or b"{}") if n else {}

        def do_GET(self):
            u = urlparse(self.path)
            if not self.authorized(u.path):
                return
            q = parse_qs(u.query)
            if u.path == "/ping":   # a round trip with no work behind it (/info runs nvidia-smi)
                self.reply(200, {"ok": True}, keep=True)
            elif u.path == "/info":
                workers.reap()
                info = {"ok": True, "host": platform.node(), "cpus": os.cpu_count(), **pc_info(cfg.get("data_dir")),
                        "workers": workers.running(), "ports": workers.ports(), "bind": cfg["bind"],
                        "gpu_clocks": cfg.get("gpu_clocks"), "restart": bool(cfg.get("restart", True)),
                        "trust": trust_ids(cfg["_tls"]), "extra_allow": allowed_flags(cfg), "limit": lent(cfg),
                        "start_split": True}
                if cfg.get("nemochonk"):
                    info["nemochonk"] = {"version": nemochonk_version(cfg)}
                info["idle"] = workers.note_idle(info["gpus"], info["ram"])
                info["gpus"] = with_links(info["gpus"], card_links(workers.links_path()))
                if info["drive"] and "_drive_read" in cfg:
                    info["drive"]["read"] = cfg["_drive_read"]
                self.reply(200, info)
            elif u.path == "/live":
                self.reply(200, {"ok": True, **live_info()})
            elif u.path == "/source":
                try:
                    size = burst_size(q["bytes"][0]) if "bytes" in q else mib_size(q.get("mib", ["64"])[0]) << 20
                except ValueError as e:
                    self.reply(400, {"ok": False, "error": str(e)})
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(size))
                if "bytes" not in q:
                    self.send_header("Connection", "close")
                self.end_headers()
                mib = bytes(1 << 20)
                for _ in range(size >> 20):
                    self.wfile.write(mib)
                self.wfile.write(bytes(size % (1 << 20)))
            elif u.path == "/sha256":
                try:
                    p = store.path(q["path"][0])
                    h = hashlib.sha256()
                    with open(p, "rb") as f:
                        for b in iter(lambda: f.read(8 << 20), b""):
                            h.update(b)
                    self.reply(200, {"ok": True, "sha256": h.hexdigest(), "size": p.stat().st_size})
                except (KeyError, ValueError, OSError) as e:
                    self.reply(200, {"ok": False, "error": str(e)})
            elif u.path == "/ranges":
                try:
                    self.reply(200, store.ranges(q["path"][0]))
                except (KeyError, ValueError, OSError) as e:
                    self.reply(400, {"ok": False, "error": str(e)})
            elif u.path == "/fetch":
                self.reply(200, fetcher.status())
            elif u.path == "/log":
                port = int(q.get("port", ["7841"])[0])
                lines = int(q.get("lines", ["200"])[0])
                p = workers.log_path(port, prev=q.get("prev", ["0"])[0] == "1")
                text = p.read_text(encoding="utf-8", errors="replace") if p.exists() else ""
                self.reply(200, {"ok": True, "port": port, "log": tail(text, lines)})
            else:
                self.reply(404, {"ok": False, "error": "unknown path"})

        def do_POST(self):
            u = urlparse(self.path)
            if not self.authorized(u.path):
                return
            path = u.path
            if path == "/put":   # a shipped file's bytes (tools/stage_ship.py)
                q = parse_qs(u.query)
                body = Body(self.rfile, 0)
                try:
                    body = Body(self.rfile, int(self.headers.get("Content-Length", "0")))
                    r = store.put(q["path"][0], int(q["offset"][0]), int(q["total"][0]), body, body.left,
                                  q.get("mode", [None])[0], q.get("fp", [None])[0], q.get("sha256", [None])[0])
                except (KeyError, ValueError, OSError) as e:
                    r = {"ok": False, "error": str(e)}
                # a refused /put's body read to its end first: closed with bytes unread, the socket would be reset
                # under the sender (on Windows) and the reason lost; kept alive only when the body was read whole
                try:
                    body.drain()
                except OSError:
                    pass
                self.reply(200 if r.get("ok") else 400, r, keep=bool(r.get("ok")) and body.left == 0 and
                           not self.headers.get("Transfer-Encoding"))
                return
            if path == "/sink":   # a link test: read the body as fast as it comes
                n = int(self.headers.get("Content-Length", "0"))
                if n > MAX_LINK_MIB << 20:
                    self.reply(400, {"ok": False, "error": f"a link test is 0 to {MAX_LINK_MIB} MiB, not {n} bytes"})
                    return
                t0 = time.perf_counter()
                left = n
                while left > 0:
                    chunk = self.rfile.read(min(left, 1 << 20))
                    if not chunk:
                        break
                    left -= len(chunk)
                self.reply(200, {"ok": True, "bytes": n - left, "seconds": time.perf_counter() - t0},
                           keep=left == 0 and not self.headers.get("Transfer-Encoding"))
                return
            try:
                req = self.body_json()
                if not isinstance(req, dict):
                    raise ValueError("a JSON object expected")
            except (ValueError, json.JSONDecodeError) as e:
                self.reply(400, {"ok": False, "error": f"bad JSON: {e}"})
                return
            if path == "/start":
                if "begin" not in req:
                    self.reply(400, {"ok": False, "error": "start needs begin"})
                    return
                self.reply(200, workers.start(req))
            elif path == "/stop":
                self.reply(200, {"ok": True, "stopped": workers.stop(req.get("port"))})
            elif path == "/send":
                try:
                    mib, pings = mib_size(req.get("mib", 64)), int(req.get("pings") or 0)
                    sizes = req.get("bursts") or []
                    if not 0 <= pings <= MAX_PINGS:
                        raise ValueError(f"pings: 0 to {MAX_PINGS}")
                    if not isinstance(sizes, list) or len(sizes) > MAX_BURSTS or any(type(n) is not int for n in sizes):
                        raise ValueError(f"bursts: a list of at most {MAX_BURSTS} whole numbers")
                    sizes = [burst_size(n) for n in sizes]
                except (TypeError, ValueError) as e:
                    self.reply(400, {"ok": False, "error": str(e)})
                    return
                try:
                    r = send_test(req["url"], mib, cfg["_client_ctx"])
                    if pings:
                        r["ping_ms"] = ping_ms(req["url"], cfg["_client_ctx"], pings)
                    if sizes:
                        r["bursts_ms"] = burst_ms(req["url"], cfg["_client_ctx"], sizes)
                except (OSError, http.client.HTTPException) as e:
                    r = {"ok": False, "error": str(e)}
                kind = link_kind(urlparse(agent_url(req["url"])).hostname or "") or {}
                self.reply(200, {**r, "kind": kind.get("kind"), "region": kind.get("region")})
            elif path == "/fetch":
                self.reply(*fetcher.request(req))
            elif path == "/drive":
                self.reply(*drive_request(cfg, req))
            elif path == "/service":   # one of node.json's named commands (opt-in "services")
                code, body = services.run(req.get("name"), req.get("action"))
                self.reply(code, body)
            elif path == "/trust":
                self.reply(*trust_request(cfg["_tls"], req))
            else:
                self.reply(404, {"ok": False, "error": "unknown path"})

    return Handler


def send_test(url: str, mib: int, ctx: ssl.SSLContext, within: float | None = None) -> dict:
    """POST `mib` MiB to another node's /sink: the link's throughput from here (the wall time of the request, its
    TLS handshake included), cut after `within` seconds when given.  A redirect is not followed."""
    data = b"\0" * (mib << 20)
    req = urllib.request.Request(agent_url(url) + "/sink", data=data, method="POST",
                                 headers={"Content-Type": "application/octet-stream"})
    req.deadline, req.timers = time.monotonic() + within if within else None, []
    opener = https_opener(ctx, follow=False)
    opener.add_handler(CutHandler(context=ctx))
    t0 = time.perf_counter()
    try:
        with opener.open(req, timeout=300) as r:
            got = json.loads(r.read(MAX_JSON_BYTES))
    finally:
        for t in req.timers:
            t.cancel()
    s = time.perf_counter() - t0
    return {"ok": bool(got.get("ok")), "bytes": len(data), "seconds": s, "mb_s": len(data) / s / 1e6}


def ping_ms(url: str, ctx: ssl.SSLContext, n: int, within: float | None = None) -> list[float]:
    """`n` round trips to another node's /ping on one kept connection, each timed from the request to the answer, so
    the TCP and TLS handshakes are left out.  A ping that fails is left out of the list and the next one connects
    again, as it does after every ping to an older agent that closes after each answer; a failed connect raises.
    Every connection is cut `within` seconds from now when given."""
    u = urlparse(agent_url(url))
    c = CutConnection(u.netloc, timeout=30, context=ctx, deadline=time.monotonic() + within if within else None)
    times = []
    try:
        for _ in range(n):
            if c.sock is None:
                c.connect()
            try:
                t0 = time.perf_counter()
                c.request("GET", u.path + "/ping")
                c.getresponse().read(MAX_JSON_BYTES)
                times.append((time.perf_counter() - t0) * 1000)
            except (OSError, http.client.HTTPException):
                c.close()
    finally:
        c.close()
        for t in c.timers:
            t.cancel()
    return times


def mib_size(n) -> int:
    """`n` as a link test's size in MiB, 0 to MAX_LINK_MIB; ValueError otherwise."""
    n = int(n)
    if not 0 <= n <= MAX_LINK_MIB:
        raise ValueError(f"a link test is 0 to {MAX_LINK_MIB} MiB, not {n}")
    return n


def burst_size(n) -> int:
    """`n` as a burst's size in bytes, 1 to MAX_BURST_BYTES; ValueError otherwise."""
    n = int(n)
    if not 0 < n <= MAX_BURST_BYTES:
        raise ValueError(f"a burst is 1 to {MAX_BURST_BYTES} bytes, not {n}")
    return n


def burst_ms(url: str, ctx: ssl.SSLContext, sizes: list[int], up: bool = True,
             within: float | None = None) -> list[float]:
    """For each of `sizes`, the median wall time in ms of BURST_RUNS requests of that many bytes to another node's
    /sink (`up`) or from its /source, on one connection that has answered a request before them.  Raises
    http.client.HTTPException when the node refuses, sends another number of bytes or closes the connection after an
    answer (an agent from before bursts: its /source is asked for 0 MiB beside the bytes, so it never sends more).
    Every connection is cut `within` seconds from now when given."""
    u = urlparse(agent_url(url))
    c = CutConnection(u.netloc, timeout=30, context=ctx, deadline=time.monotonic() + within if within else None)

    def one(n: int) -> float:
        t0 = time.perf_counter()
        if up:
            c.request("POST", u.path + "/sink", body=bytes(n), headers={"Content-Type": "application/octet-stream"})
        else:
            c.request("GET", f"{u.path}/source?mib=0&bytes={n}")
        r = c.getresponse()
        got = len(r.read(MAX_JSON_BYTES if up else n + 1))
        if r.status != 200 or r.will_close or not up and got != n:
            raise http.client.HTTPException(f"no bursts (HTTP {r.status})")
        return (time.perf_counter() - t0) * 1000

    try:
        one(sizes[0])
        return [round(statistics.median([one(n) for _ in range(BURST_RUNS)]), 3) for n in sizes]
    finally:
        c.close()
        for t in c.timers:
            t.cancel()


def p90(xs: list[float]) -> float:
    """The 90th percentile (nearest rank)."""
    return sorted(xs)[max(0, -(-len(xs) * 9 // 10) - 1)]


TAILSCALE_TIMEOUT_S = 3.0
TAILNET = (ipaddress.ip_network("100.64.0.0/10"), ipaddress.ip_network("fd7a:115c:a1e0::/48"))
TAILNET_KEEP_S = 15.0
TAILNET_SEEN = {"at": float("-inf"), "text": None}


def on_tailnet(host: str) -> bool:
    """True for an address in Tailscale's ranges, 100.64.0.0/10 and fd7a:115c:a1e0::/48."""
    try:
        return any(ipaddress.ip_address(host) in net for net in TAILNET)
    except ValueError:
        return False


def read_tailnet() -> str | None:
    """This PC's `tailscale status --json` (UTF-8, anything else replaced), or None when Tailscale is not installed or
    does not answer in time.  No console window on Windows, as serve/server.py's popen."""
    exe = shutil.which("tailscale")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "status", "--json"], capture_output=True, stdin=subprocess.DEVNULL,
                             timeout=TAILSCALE_TIMEOUT_S, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
        return out.decode("utf-8", "replace")
    except (OSError, subprocess.SubprocessError, AttributeError):
        return None


def tailnet_links(text: str | None) -> dict:
    """Each tailnet peer's address -> {"kind": "direct"} or {"kind": "relayed", "region": its DERP region or None},
    from `tailscale status --json`; {} when there is no answer or it cannot be read."""
    try:
        out = {}
        for peer in (json.loads(text or "{}").get("Peer") or {}).values():
            kind = {"kind": "direct"} if peer.get("CurAddr") else {"kind": "relayed", "region": peer.get("Relay") or None}
            for ip in peer.get("TailscaleIPs") or []:
                out[ip] = kind
        return out
    except (ValueError, AttributeError, TypeError, RecursionError):
        return {}


def link_kind(host: str) -> dict | None:
    """How this PC reaches `host`: {"kind": "lan"} for a private address off the tailnet, {"kind": "direct"} or
    {"kind": "relayed", "region": ...} for a tailnet peer (this PC's Tailscale asked at most every TAILNET_KEEP_S),
    {"kind": "direct"} for a public address, None when it cannot tell (a host name that does not resolve, a tailnet
    peer Tailscale does not list).  A host name goes by the nearest address it resolves to: a tailnet one, else a
    private one, else a public one."""
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        try:
            ip = min((ipaddress.ip_address(a[4][0].split("%")[0]) for a in socket.getaddrinfo(host, None)),
                     key=lambda i: (not on_tailnet(str(i)), not i.is_private, not i.is_global))
        except (OSError, ValueError, UnicodeError):
            return None
    if on_tailnet(str(ip)):
        if time.monotonic() - TAILNET_SEEN["at"] > TAILNET_KEEP_S:
            TAILNET_SEEN.update(at=time.monotonic(), text=read_tailnet())
        return tailnet_links(TAILNET_SEEN["text"]).get(str(ip))
    return {"kind": "lan"} if ip.is_private else {"kind": "direct"} if ip.is_global else None


def cut(sock: socket.socket) -> None:
    """Ends a connection's reads and writes from another thread, so a read waiting on it returns at once."""
    try:
        socket.socket.shutdown(sock, socket.SHUT_RDWR)
    except OSError:
        pass


class CutConnection(http.client.HTTPSConnection):
    """An HTTPS connection cut (cut) at the time.monotonic `deadline`, when there is one, so an agent that answers a
    byte at a time cannot hold it longer; each connect's timer goes in `timers`, for the caller to cancel.  A connect
    after the deadline is refused.  The socket timeout already bounds the handshake."""

    def __init__(self, *args, deadline: float | None = None, timers: list | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.deadline, self.timers = deadline, timers if timers is not None else []

    def connect(self):
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise TimeoutError("timed out: past the deadline")
        super().connect()
        if self.deadline is not None:
            timer = threading.Timer(max(0.0, self.deadline - time.monotonic()), cut, (self.sock,))
            timer.daemon = True
            timer.start()
            self.timers.append(timer)


class CutHandler(urllib.request.HTTPSHandler):
    """urllib's HTTPSHandler using CutConnection with the request's "deadline" and "timers", ordered ahead of a plain
    HTTPSHandler in the same opener."""
    handler_order = 499

    def https_open(self, req):
        conn = functools.partial(CutConnection, deadline=getattr(req, "deadline", None),
                                 timers=getattr(req, "timers", None))
        return self.do_open(conn, req, context=self._context)


class TlsServer(ThreadingHTTPServer):
    """The agent's HTTPS server: each connection is wrapped as it is accepted, its handshake left to its own thread
    (the handler's handle).  With `cfg`, its contexts are made again first when its key folder changed (reload_tls).
    A connection over its limits is closed as it comes, so one address cannot hold every file descriptor."""

    def __init__(self, addr, handler, ctx: ssl.SSLContext, cfg: dict | None = None):
        self.ctx, self.cfg = ctx, cfg
        self.lock, self.open = threading.Lock(), {}
        super().__init__(addr, handler)

    def limits(self) -> tuple[int | None, int]:
        """The most open connections in all (None: any number) and from one address."""
        return None, AGENT_PER_ADDRESS

    def get_request(self):
        sock, addr = self.socket.accept()
        if self.cfg is not None:
            self.ctx = reload_tls(self.cfg)
        sock = self.ctx.wrap_socket(sock, server_side=True, do_handshake_on_connect=False)
        most, per_address = self.limits()
        with self.lock:
            if most is not None and len(self.open) >= most or list(self.open.values()).count(addr[0]) >= per_address:
                sock.close()
                raise OSError("too many connections")
            self.open[sock] = addr[0]
        return sock, addr

    def shutdown_request(self, request):
        super().shutdown_request(request)
        with self.lock:
            self.open.pop(request, None)


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    cfg = load_config(sys.argv[1])
    workers, fetcher = Workers(cfg), Fetcher(cfg)
    addr = cfg.get("agent_bind") or cfg["bind"]
    srv = TlsServer((addr, int(cfg.get("agent_port", 7840))), make_handler(cfg, workers, Store(cfg), fetcher=fetcher),
                    cfg["_server_ctx"], cfg)
    workers.note_idle(gpu_info(), ram_info())
    meters()
    cert = ssl.PEM_cert_to_DER_cert((cfg["_tls"] / "cert.pem").read_text(encoding="ascii"))
    sys.stderr.write(f"stage_node: listening on https://{addr}:{cfg.get('agent_port', 7840)} (TLS 1.3: this PC is "
                     f"SHA256:{hashlib.sha256(cert).hexdigest()[:16]}; {trust_note(cfg['_server_ctx'])})\n")

    def interrupt(signum, frame):   # a service stop (SIGTERM) or Ctrl+Break: stop the workers, reset the clocks
        raise KeyboardInterrupt

    for name in ("SIGTERM", "SIGBREAK"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), interrupt)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for name in ("SIGINT", "SIGTERM", "SIGBREAK"):   # a second Ctrl+C must not cut the clean-up short
            if hasattr(signal, name):
                signal.signal(getattr(signal, name), signal.SIG_IGN)
        workers.close()
        fetcher.cancel()


if __name__ == "__main__":
    main()
