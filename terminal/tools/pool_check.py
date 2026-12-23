"""The pool check (design 5.12): every pair of PCs link-tested in rounds, and the results kept in check.json.

`stage_tune.py check cluster.json OUTDIR` runs it.  A PC's id is the first 16 hex characters of its certificate's
fingerprint, never an address.  The nodes are the tuner's (tools/stage_tune.py's Node: `id`, `name`, `agent`, `host`,
`ctx`, `call`, `fetch`); this PC is a node whose `agent` is None and is tested straight from here.

check.json:
    {"v": 1,
     "pcs": {ID: {"name": ..., "at": EPOCH_S, "info": {"system", "engine", "cpu", "gpus": [{"name", "vram_mib"}],
                                                      "ram_mib", "drive"}}},
     "links": [{"a": ID, "b": ID, "at": EPOCH_S, "kind": "lan" | "direct" | "relayed" | null, "region": ...,
                "rtt_ms": {"median", "p90", "loss", "n"}, "mbit": {"1": [A_TO_B, B_TO_A], "8": [...], "32": [...]},
                "bursts": [[BYTES, MS_A_TO_B, MS_B_TO_A], ...], "both_mbit": [A_TO_B, B_TO_A]}]}

A pair that could not be tested has "error" and none of the measured keys, and is saved only where nothing measured is
(merge); the same for a PC.  A size an older agent cannot send is
null, and "bursts" and "both_mbit" are left out when an agent is too old for them.
"""
from __future__ import annotations

import sys
if sys.platform == "win32":
    sys.modules["_wmi"] = None

import concurrent.futures
import functools
import http.client
import json
import os
import re
import ssl
import statistics
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

import stage_node

SIZES_MIB = (1, 8, 32)
BURST_BYTES = (25000, 50000, 100000, 200000, 400000)
BOTH_MIB = 8
MAX_AGE_S = 7 * 86400
TIMEOUT_S = 120
LINK_TIMEOUT_S = 60
SLOWEST_B_S = 125_000
HARDWARE = ("system", "engine", "cpu", "gpus", "ram_mib")
REASONS = (("refused", "refused"), ("timed out", "timed out"), ("certificate", "certificate not trusted"),
           ("closed", "connection closed"), ("reset", "connection reset"), ("too old", "agent too old"))
REPLACE_TRIES = 10
MAIN = "Main PC"
MAX_ANSWER = 1 << 20
MAX_LOG = 64 << 20
RELEASE = re.compile(r"[0-9A-Za-z.+-]{1,32}")
TEXT_MAX = 200
DRIVE = ("kind", "pcie_gen", "writable", "total_mib", "free_mib")
DRIVE_READ = ("decode_mb_s", "prompt_mb_s", "direct", "at")
CARD = ("cuda", "sms", "max_clock_mhz", "pcie_gen", "pcie_width", "pcie_width_max", "link_gbps", "link_at")


def pc_name(node: dict, place: int) -> str:
    """A cluster file node's name: its "name", else "PC n" by its place n in the file (from 1)."""
    return node.get("name") or f"PC {place}"


class Node:
    """A PC of the cluster file as its agent: `spec` is its entry there, `ctx` this PC's TLS context."""

    def __init__(self, spec: dict, ctx: ssl.SSLContext | None):
        self.name = spec.get("name", spec["host"])
        self.id = spec.get("fingerprint", "")[:16]
        self.agent = stage_node.agent_url(spec["agent"])
        self.host = spec["host"]
        self.port = int(spec.get("port", 7841))
        self.cache = spec.get("cache", "auto")
        self.extra = list(spec.get("extra", []))
        self.ship = bool(spec.get("ship", False))
        self.max_layers = int(spec["max_layers"]) if spec.get("max_layers") else None
        self.ctx = ctx
        self.opener = stage_node.https_opener(ctx) if ctx is not None else None
        if self.opener is not None:
            self.opener.add_handler(stage_node.CutHandler(context=ctx))
        self.info: dict = {}

    @property
    def stage_addr(self) -> str:
        return f"{self.host}:{self.port}"

    @property
    def stage_agent(self) -> str:
        """The agent at the stage link's address (the same port): reachable there when node.json's agent_bind is."""
        u = urlparse(self.agent)
        return f"{u.scheme}://{self.host}:{u.port or 7840}"

    def call(self, path: str, body: dict | None = None, timeout: float = 900, data: bytes | None = None,
             base: str | None = None, cap: int = MAX_ANSWER) -> dict:
        """The agent's JSON answer; {"ok": false, "error"} for an HTTP error, and with "unanswered": true as well when
        no answer came (the request may still have reached the agent).  `timeout` bounds each read and the whole call
        ends after twice that: the agent's own wait, then as long again for the connection and the bytes.  A call
        with raw `data` has no overall limit, since its upload takes as long as the link needs.  An answer over `cap`
        bytes or not a JSON object raises ValueError."""
        headers = {}
        raw = data is not None
        if data is None and body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        url = (base or self.agent) + path
        req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
        req.deadline, req.timers = None if raw else time.monotonic() + 2 * timeout, []
        try:
            with self.opener.open(req, timeout=timeout) as r:
                got = r.read(cap + 1)
        except urllib.error.HTTPError as e:
            with e:
                return {"ok": False, "error": f"HTTP {e.code}: {e.read(300).decode(errors='replace')}"}
        except (urllib.error.URLError, OSError) as e:
            return {"ok": False, "error": f"{base or self.agent}: {e}", "unanswered": True}
        finally:
            for t in req.timers:
                t.cancel()
        if req.deadline is not None and time.monotonic() >= req.deadline:
            return {"ok": False, "error": f"{base or self.agent}: timed out", "unanswered": True}
        answer = json.loads(got) if len(got) <= cap else None
        if not isinstance(answer, dict):
            raise ValueError(f"{base or self.agent}{path}: not a JSON object of at most {cap} bytes")
        return answer

    def log(self, lines: int = 4000) -> list[str]:
        """The last `lines` lines of the worker's log, up to MAX_LOG bytes of answer: 16 KiB a line over the default
        4000, far past the engine's own short lines."""
        return self.call(f"/log?port={self.port}&lines={lines}", cap=MAX_LOG).get("log", [])

    def fetch(self, path: str, base: str, most: int | None = None, within: float | None = None) -> bytes:
        """The bytes of a GET, at most `most` of them when given, cut after `within` seconds when given."""
        req = urllib.request.Request(base + path)
        req.deadline, req.timers = time.monotonic() + within if within else None, []
        try:
            with self.opener.open(req, timeout=LINK_TIMEOUT_S) as r:
                return r.read(most)
        finally:
            for t in req.timers:
                t.cancel()


def pc_reading(n, now: int) -> tuple[dict, dict]:
    """Node n's /info (this PC's own facts, pc_info, when n.agent is None) and its `pcs` entry with its name: the facts,
    or "error" with a short reason when the agent did not answer or its answer is not JSON."""
    try:
        info = {"ok": True, **stage_node.pc_info()} if n.agent is None else n.call("/info", timeout=30)
        e = pc_entry(info, now) if info.get("ok") else {"at": now, "error": reason(info.get("error") or "no answer")}
    except (http.client.HTTPException, ValueError, AttributeError, TypeError) as x:
        info, e = {"error": x}, {"at": now, "error": "bad answer"}
    return info, {"name": n.name, **e}


def unreachable(nodes: list, pcs: dict, now: int, wanted: set | None = None) -> tuple[set, list[dict]]:
    """The ids of the nodes whose /info got no answer or one that is not JSON (an HTTP error still counts as an
    answer), and a `links` entry with that error for every pair of `nodes` with one of them (of `wanted`, frozensets of
    two ids, when given)."""
    gone = {i for i, p in pcs.items() if "error" in p and not p["error"].startswith("HTTP")}
    return gone, [{"a": x.id, "b": y.id, "at": now, "error": pcs[x.id if x.id in gone else y.id]["error"]}
                  for k, x in enumerate(nodes) for y in nodes[k + 1:]
                  if {x.id, y.id} & gone and (wanted is None or frozenset((x.id, y.id)) in wanted)]


def rounds(ids: list[str]) -> list[list[tuple[str, str]]]:
    """Every pair of `ids` once, in rounds where no id is in two pairs (the circle method): n - 1 rounds for an even
    count, n for an odd one.  Each pair keeps the order of `ids`."""
    order = {x: i for i, x in enumerate(ids)}
    xs = list(ids) + [None] * (len(ids) % 2)
    out = []
    for _ in range(len(xs) - 1):
        half = len(xs) // 2
        pairs = [tuple(sorted((x, y), key=order.get)) for x, y in zip(xs[:half], reversed(xs[half:]))
                 if x is not None and y is not None]
        if pairs:
            out.append(pairs)
        xs = [xs[0], xs[-1]] + xs[1:-1]
    return out


def plan(ids: list[str], wanted: set | None = None) -> list[list[tuple[str, str]]]:
    """rounds(ids), with only the pairs in `wanted` (frozensets of two ids) when given and no round left empty."""
    kept = [[p for p in r if wanted is None or frozenset(p) in wanted] for r in rounds(ids)]
    return [r for r in kept if r]


def reason(failure) -> str:
    """A short reason for a failure, an exception or an agent's error text, with no URL, address, host name or port:
    "HTTP 404", "refused", "timed out", "certificate not trusted", "connection closed", "connection reset", "agent too
    old", "bad answer", else the exception's class name ("failed" for text)."""
    if isinstance(failure, urllib.error.HTTPError):
        return f"HTTP {failure.code}"
    text = str(failure)
    code = re.match(r"HTTP (?:Error )?(\d{3})", text)
    if code:
        return f"HTTP {code.group(1)}"
    short = next((s for key, s in REASONS if key in text.lower()), None)
    if short:
        return short
    if isinstance(failure, ValueError):
        return "bad answer"
    return type(failure).__name__ if isinstance(failure, BaseException) else "failed"


def link_s(nbytes: int) -> float:
    """How long a link test call from here may take with `nbytes` to move: LINK_TIMEOUT_S, and the bytes at
    SLOWEST_B_S."""
    return LINK_TIMEOUT_S + nbytes / SLOWEST_B_S


def sink_mb_s(n, mib: int) -> float | None:
    """`mib` MiB sent from here to node n's /sink, in MB/s."""
    return stage_node.send_test(n.agent, mib, n.ctx, link_s(mib << 20))["mb_s"]


def send_mb_s(frm, to, mib: int) -> float | None:
    """`mib` MiB sent from node `frm` to node `to` (frm's /send), in MB/s; None when frm gave none."""
    return frm.call("/send", {"url": to.agent, "mib": mib}, timeout=TIMEOUT_S).get("mb_s")


def fetch_mb_s(n, mib: int) -> float | None:
    """`mib` MiB from node n's /source, in MB/s; None when fewer came."""
    t0 = time.perf_counter()
    got = len(n.fetch(f"/source?mib={mib}", n.agent, (mib << 20) + 1, link_s(mib << 20)))
    return got / (time.perf_counter() - t0) / 1e6 if got == mib << 20 else None


def send_bursts(frm, to) -> list[float] | None:
    """The burst medians from node `frm` to node `to` (frm's /send, with "mib": 0 so an agent from before bursts sends
    nothing), in ms; None when either cannot run bursts."""
    return frm.call("/send", {"url": to.agent, "mib": 0, "bursts": BURST_BYTES}, timeout=TIMEOUT_S).get("bursts_ms")


def quiet(measure):
    """`measure()`, None when it failed."""
    try:
        return measure()
    except (OSError, http.client.HTTPException, KeyError, ValueError):
        return None


def mbit(send, mib: int) -> float | None:
    """`send(mib)`'s MB/s as Mbit/s, None when it failed or gave none."""
    mb_s = quiet(functools.partial(send, mib))
    return round(mb_s * 8, 1) if mb_s else None


def test_pair(a, b, pings: int = 20, sizes=SIZES_MIB) -> dict:
    """One `links` entry for PCs a and b: `pings` round trips from a to b, each size sent a to b and b to a, the
    bursts each way and BOTH_MIB both ways at once.  Straight from here when a is this PC (it comes first when it is
    one of the two), else through a's and b's /send.  A pair that cannot be reached, whose pings all got lost, or whose
    a answers /send without round trips (an agent too old) gets "error" (reason) instead of the numbers, and no
    transfer is tried.  The sizes stop at the first one that came back neither way, and then nothing more is tried.
    "bursts" and "both_mbit" are left out when a way could not be measured (an agent too old for them)."""
    entry = {"a": a.id, "b": b.id, "at": int(time.time())}
    if a.agent is None:
        try:
            rtt = stage_node.ping_ms(b.agent, b.ctx, pings, link_s(0))
        except (OSError, http.client.HTTPException) as e:
            return {**entry, "error": reason(e)}
        kind = stage_node.link_kind(urlparse(b.agent).hostname or "") or {}
        there, back = functools.partial(sink_mb_s, b), functools.partial(fetch_mb_s, b)
        burst_s = link_s(sum(BURST_BYTES) * (stage_node.BURST_RUNS + 1))
        bursts = [functools.partial(stage_node.burst_ms, b.agent, b.ctx, BURST_BYTES, up, burst_s)
                  for up in (True, False)]
    else:
        kind = a.call("/send", {"url": b.agent, "mib": 0, "pings": pings}, timeout=TIMEOUT_S)
        if not kind.get("ok"):
            return {**entry, "error": reason(kind.get("error") or "no answer")}
        if "ping_ms" not in kind:
            return {**entry, "error": "agent too old"}
        rtt = kind["ping_ms"] or []
        there, back = functools.partial(send_mb_s, a, b), functools.partial(send_mb_s, b, a)
        bursts = [functools.partial(send_bursts, a, b), functools.partial(send_bursts, b, a)]
    if not rtt:
        return {**entry, "error": "no ping answered"}
    rates, dead = {}, False
    for m in sizes:
        rates[str(m)] = [None, None] if dead else [mbit(there, m), mbit(back, m)]
        dead = rates[str(m)] == [None, None]
    entry = {**entry, "kind": kind.get("kind"), "region": kind.get("region"),
             "rtt_ms": {"median": round(statistics.median(rtt), 3), "p90": round(stage_node.p90(rtt), 3),
                        "loss": round(1 - len(rtt) / pings, 3), "n": len(rtt)},
             "mbit": rates}
    if dead:
        return entry
    ms = [quiet(f) for f in bursts]
    if all(isinstance(x, list) and len(x) == len(BURST_BYTES) for x in ms):
        entry["bursts"] = [list(r) for r in zip(BURST_BYTES, *ms)]
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        both = list(pool.map(mbit, (there, back), (BOTH_MIB, BOTH_MIB)))
    if all(both):
        entry["both_mbit"] = both
    return entry


def check_links(nodes: list, on_round=None, wanted: set | None = None) -> list[dict]:
    """Every pair of `nodes` tested (test_pair), or only those in `wanted` (frozensets of two ids), round after round
    (plan), the tests of one round at the same time; `on_round(done, total, links)` after each round, with the entries
    so far.  A node whose id came before is left out, and a pair whose test raises gets "error" (reason).  The entries
    in the order they were tested."""
    by_id = {}
    for n in nodes:
        by_id.setdefault(n.id, n)
    todo = plan(list(by_id), wanted)
    out = []

    def one(pair: tuple[str, str]) -> dict:
        try:
            return test_pair(by_id[pair[0]], by_id[pair[1]])
        except Exception as e:
            return {"a": pair[0], "b": pair[1], "at": int(time.time()), "error": reason(e)}

    for done, pairs in enumerate(todo, 1):
        with concurrent.futures.ThreadPoolExecutor(len(pairs)) as pool:
            out += pool.map(one, pairs)
        if on_round:
            on_round(done, len(todo), out)
    return out


def number(x) -> int | float | None:
    """`x` when it is a number (a bool is not) from 0 to below 1e12, else None."""
    return x if type(x) in (int, float) and 0 <= x < 1e12 else None


def text(x) -> str | None:
    """`x` when it is a text of at most TEXT_MAX characters, else None."""
    return x if type(x) is str and len(x) <= TEXT_MAX else None


def known(d, keys) -> dict | None:
    """The `keys` of dict `d` whose values are numbers, true or false, or short texts (text); None when `d` is not a
    dict."""
    if not isinstance(d, dict):
        return None
    return {k: d[k] for k in keys if type(d.get(k)) in (int, float, bool) or text(d.get(k))}


def pc_entry(info: dict, now: int) -> dict:
    """A `pcs` entry (its "name" aside) from an agent's /info: what a result rests on, never the PC's host name.  A
    member sent it, so only the shapes /info really has are kept (checked by number and text), anything else is None.
    "limit" is the most VRAM and RAM the PC's lender lends and the cards it lends (stage_node.lent), None from an
    agent too old to say.
    "idle" is the free VRAM per card and the available RAM its agent last read while none of its workers ran, with
    when (stage_node.idle_reading), None until it read them or from an agent too old to say.  Each card keeps its
    place in /info's list as "index" (nvidia-smi's number) and the CARD facts /info gives (its CUDA number, SMs, top
    clock, slot and the transfer speed from RAM last measured on it, with when).  A card that shares the system's
    memory (/info's "shared") keeps "shared": true; no other card gets the key.
    "start_split" is whether its agent can start a worker on two cards, false from an agent too old to say."""
    gpus, ram, cpu, drive = info.get("gpus"), info.get("ram"), info.get("cpu"), info.get("drive")
    lent, idle = info.get("limit"), info.get("idle")
    return {"at": now, "info": {"system": text(info.get("system")), "engine": text(info.get("engine")),
                                "cpu": {"model": text(cpu.get("model")), "cores": number(cpu.get("cores"))}
                                if isinstance(cpu, dict) else None,
                                "gpus": [{"index": i, "name": text(g.get("name")),
                                          "vram_mib": number(g.get("vram_mib")),
                                          **{k: v for k, v in known(g, CARD).items()
                                             if number(v) is not None or k.startswith("pcie") and text(v)},
                                          **({"shared": True} if g.get("shared") is True else {})}
                                         for i, g in enumerate(gpus) if isinstance(g, dict)]
                                if isinstance(gpus, list) else [],
                                "ram_mib": number(ram.get("total_mib")) if isinstance(ram, dict) else None,
                                "drive": {**known(drive, DRIVE), "read": known(drive.get("read"), DRIVE_READ)}
                                if isinstance(drive, dict) else None,
                                "start_split": info.get("start_split") is True,
                                "limit": {**{k: number(lent.get(k)) for k in ("vram_mib", "ram_mib")},
                                          "cards": [c for c in lent["cards"] if type(c) is int]
                                          if isinstance(lent.get("cards"), list) else None}
                                if isinstance(lent, dict) else None,
                                "idle": {"free_mib": [number(v) for v in idle["free_mib"]]
                                         if isinstance(idle.get("free_mib"), list) else [],
                                         "available_mib": number(idle.get("available_mib")),
                                         "at": number(idle.get("at"))} if isinstance(idle, dict) and idle else None}}


def entry_ok(e) -> bool:
    """Whether a check.json entry is an object whose "at", when there, is a whole number."""
    return isinstance(e, dict) and type(e.get("at", 0)) is int


def rates_ok(rates) -> bool:
    """Whether a link's "mbit" maps sizes in MiB (whole numbers) to pairs."""
    return isinstance(rates, dict) and all(k.isdecimal() and isinstance(v, list) and len(v) == 2
                                           for k, v in rates.items())


def read_results(path) -> dict:
    """check.json, or an empty one when it is missing, unreadable or of another version.  An entry that is not an
    object, or whose "at" is not a whole number, is left out, and so are a PC entry whose "info" is not an object
    and a link without text ids "a" and "b", with an "rtt_ms" that is not an object, or with an "mbit" that is not
    sizes in MiB to pairs."""
    try:
        r = json.loads(Path(path).read_text(encoding="utf-8"))
        if r.get("v") == 1 and isinstance(r.get("pcs"), dict) and isinstance(r.get("links"), list):
            r["pcs"] = {k: v for k, v in r["pcs"].items() if entry_ok(v) and isinstance(v.get("info", {}), dict)}
            r["links"] = [e for e in r["links"] if entry_ok(e) and all(type(e.get(k)) is str for k in "ab")
                          and isinstance(e.get("rtt_ms", {}), dict) and rates_ok(e.get("mbit", {}))]
            return r
    except (OSError, ValueError, AttributeError):
        pass
    return {"v": 1, "pcs": {}, "links": []}


def merge(results: dict, pcs: dict, links: list) -> dict:
    """`results` (as read_results gives them) with the new `pcs` entries (by id) and `links` entries put in.  A new
    entry replaces the saved one of its PC or pair only when it has no "error" or nothing measured is saved there, so a
    failed test never wipes a measured result."""
    def put(saved: dict, key, entry: dict) -> None:
        if "error" not in entry or "error" in saved.get(key, {"error": None}):
            saved[key] = entry

    by_pc, by_pair = dict(results["pcs"]), {frozenset((e["a"], e["b"])): e for e in results["links"]}
    for pid, entry in pcs.items():
        put(by_pc, pid, entry)
    for entry in links:
        put(by_pair, frozenset((entry["a"], entry["b"])), entry)
    return {**results, "pcs": by_pc, "links": list(by_pair.values())}


def write_results(path, results: dict) -> None:
    """`results` as check.json, through a temporary file of its own beside it that replaces it whole.  While another
    program holds check.json open (Windows refuses the replace), it tries again for about a second, then raises.  The
    file gets the mode a plain open would give it, and the temporary file never outlives a failure."""
    path = Path(path)
    tmp = path.with_name(f"{path.name}.{os.urandom(4).hex()}.tmp")
    f = open(tmp, "x", encoding="utf-8")
    try:
        with f:
            json.dump(results, f, indent=1)
        for left in range(REPLACE_TRIES - 1, -1, -1):
            try:
                os.replace(tmp, path)
                return
            except PermissionError as e:
                if not left:
                    raise PermissionError(f"{path} is held open by another program, the results were not saved: "
                                          f"{e}") from e
                time.sleep(0.1)
    finally:
        tmp.unlink(missing_ok=True)


def checked_facts(info: dict, key: str):
    """A PC's fact `key` as a check depends on it: its GPUs by name and VRAM alone, so a key a newer agent adds (such
    as "shared") changes nothing; any other fact as it is."""
    v = info.get(key)
    if key == "gpus" and isinstance(v, list):
        return [{k: g.get(k) for k in ("name", "vram_mib")} if isinstance(g, dict) else g for g in v]
    return v


def stale(entry: dict | None, now: int, current: dict | None = None) -> str | None:
    """Why a PC's or a link's entry needs a new test: "never" (no entry, or one with an error), "age" (older than
    MAX_AGE_S, or stamped in the future), "hardware" (a PC whose GPUs, RAM, CPU, system or engine differ from
    `current`, a pc_entry's "info" made now, not a raw /info, by checked_facts) or "kind" (a link whose kind differs
    from `current`'s,
    when that is known); None when it is current."""
    if entry is None or "error" in entry:
        return "never"
    if not 0 <= now - entry.get("at", 0) <= MAX_AGE_S:
        return "age"
    if current is not None and "info" in entry and \
            any(checked_facts(entry["info"], k) != checked_facts(current, k) for k in HARDWARE):
        return "hardware"
    if current is not None and current.get("kind") and entry.get("kind") != current["kind"]:
        return "kind"
    return None
