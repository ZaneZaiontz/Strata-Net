"""The Monitor tab's Pools card: a remote stage's workers (docs/REMOTE_STAGE.md), one entry per worker of the chain.

The main process's own log says what it knows of its link: the worker's address and layers once the hello is through
("strata serve: remote stage HOST:PORT: layers 26-47 there (...)"), the round trips with STRATA_REMOTE_TIMING=1, and
a lost link.  What only the worker PC knows - its GPU and VRAM, its engine's version, its expert cache, its own time
per window, a relay's next worker - comes from its node agent (tools/stage_node.py: GET /info and GET /log over
HTTPS, with this PC's stage key - the engine's STRATA_STAGE_TLS folder - and the agent's certificate pinned to that
folder's peers/, as the engine's link pins its worker's).  The agents are asked only when the run
config says so ("stage_agents": true, or a map of worker address to agent URL: those only), on a thread of their
own, at most every AGENT_EVERY_S and only while a Monitor tab asks for them (GET /metrics?workers=1), so neither a
slow agent nor the agent's nvidia-smi is ever on a request's path.  Their GET /live (GPU load, temperature and
power, CPU load and RAM) is asked along with /info, and up to every LIVE_EVERY_S while the Monitor tab, not the
Pools tab, is open (GET /metrics?workers=1&live=1).

The lines read are the engine's (a reconnect within a run: "waiting for the worker", "connected again", with
INFO remote_stage_wait= on stdout while a request waits; the hand-off rows' format, ", rows bf16"), and the older
remote stage's without them.  The run config is read when the server starts.
"""
from __future__ import annotations

import http.client
import importlib.util
import json
import os
import re
import ssl
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

from serve import nemochonk_kind
from serve.health import FRESH_S, LOG_NAME, Health

AGENT_PORT = 7840          # tools/stage_node.py's default "agent_port"
AGENT_EVERY_S = 15.0       # an agent's /info runs nvidia-smi on the worker PC: not more often than this
LIVE_EVERY_S = 2.0
LIVE_KEEP_S = 2.0
INFO_KEEP_S = AGENT_EVERY_S
AGENT_TIMEOUT_S = 4.0
LOG_TAIL = 300             # the worker log's lines read each time; the whole log once per worker start
LOG_OVERLAP = 5            # the last lines of a read that the next tail must hold to be read on from them
CHAIN_MAX = 8              # relays followed at most (a loop in a broken config ends here)
READ_MAX = 1 << 20         # at most the last MiB of the main log's new lines per read ...
HEAD_MAX = 256 << 10       # ... and the first 256 KiB of the engine's current run (its link's start-up lines)
SCAN_MAX = 256 << 20       # the lines before those: at most this much scanned per look (the rest at the next)
ROUND_S = AGENT_EVERY_S
WAIT_STALE_S = 25.0        # a request's wait for its worker says so every 10 s (INFO remote_stage_wait=)


def remote_args(args) -> tuple[str | None, int | None]:
    """The engine's --remote-stage HOST:PORT and the last cut of its --layer-split K (the worker's first layer; the cuts
    before it are between this PC's own cards), or None."""
    args = list(args or [])
    addr = k = None
    for i, a in enumerate(args[:-1]):
        if a == "--remote-stage":
            addr = str(args[i + 1])
        elif a == "--layer-split":
            try:
                k = int(str(args[i + 1]).split(",")[-1])
            except ValueError:
                pass
    return addr, k


def host_of(addr: str) -> str:
    """"10.0.0.2:7841" -> "10.0.0.2"; "[fe80::1]:7841" -> "fe80::1"."""
    h = addr.rsplit(":", 1)[0] if ":" in addr else addr
    return h[1:-1] if h.startswith("[") and h.endswith("]") else h


def port_of(addr: str) -> int | None:
    try:
        return int(addr.rsplit(":", 1)[1])
    except (IndexError, ValueError):
        return None


class MainLog:
    """The main process's link as its log tells it, read on from where it was last read (as ConvCacheLog does).
    Unlike the conversation cache, the link's history spans engine starts: each start that connects after the first
    is a reconnect.  The server's own "[strata] ... engine started:" line marks where a start begins.  When more than
    READ_MAX was written since the last read, the lines before the last READ_MAX are scanned, not read one by one:
    the starts, connects and relinks in them counted, and the last line of each kind that changes the state read, in
    the log's order (the state reading every line would leave), SCAN_MAX of them per look; "behind": what is left
    to scan (the counts are provisional until then).  The current run's first lines are read whole (its link), from
    where it began even when the line before never ended (an engine that died mid-line).  A log found shorter than
    what was read, or with other first bytes (rotated in place, then grown past it before a look), was rotated: the
    current run began in the old log, unless its start line is at its place in the new one (started after it).  The
    timing lines (STRATA_REMOTE_TIMING=1) are also summed for the Pools page's measured figures: see take."""
    STARTED = " engine started: "
    # (", rows FMT" since the row formats; "; " and the worker's certificate and TLS version after it since TLS)
    CONNECT = re.compile(r"strata serve: remote stage (\S+): layers (\d+)-(\d+) there \(prompt chunk (\d+), "
                         r"context (\d+)(?:, rows (\w+)(?:; .*)?)?\)")
    WAITING = re.compile(r"strata serve: remote stage: waiting for the worker at (\S+) \((.*?)\)(?:, up to |$)")
    RELINK = re.compile(r"strata serve: remote stage: the link to (\S+) was lost \((.*)\): connected again")
    WINDOWS = re.compile(r"strata remote: (\d+) windows: mean ([\d.]+) ms a round trip = worker ([\d.]+) \+ "
                         r"link ([\d.]+)")
    GAP = re.compile(r"strata remote: main process between windows ([\d.]+) ms each")
    LAST = re.compile(r"\(last: T=(\d+) at \d+, [\d.]+ = ([\d.]+) \+ [\d.]+\)")
    PROMPT_CHUNK = re.compile(r"strata prefill: layers \d+-\d+, chunk T=(\d+) at (\d+): own ([\d.]+) ms")
    CARD_CHUNK = re.compile(r"strata prefill: CUDA\d+ layers \d+-\d+, chunk T=(\d+) at (\d+): own ([\d.]+) ms")
    WORKER_CHUNK = re.compile(r"strata remote: chunk T=(\d+): [\d.]+ ms from its send to its rows = worker ([\d.]+)")
    SHORT_CHUNK = (50, 64)
    DEEP = 15000
    # A failed link as the start prints it: "strata serve: " + the link's error.  Each of engine/src/net/stage_link.cpp's
    # errors by its start, and the worker's own ("remote stage (worker): ..."); every other "strata serve: remote
    # stage: ..." line says how it goes (a checkpoint saved or restored, a session continued or dropped after
    # connecting again, a K/V check an earlier worker cannot take part in) and leaves the link as it is.  And the
    # key folder's errors (engine/src/net/stage_tls.cpp's TlsCredentials::load, or a build without OpenSSL) as the start
    # prints them before the model loads: "strata generate: remote stage: " + the error; that prefix's other lines say
    # how the start goes.
    ERROR = re.compile(r"strata (?:serve: |generate: (?=remote stage: (?:no credentials folder|cannot read |TLS: |"
                       r"this build has no TLS)))"
                       r"(remote stage \(worker\): .*|"
                       r"remote stage: (?:no credentials folder|cannot read |TLS: |this build has no TLS|"
                       r"cannot connect to |cannot resolve |expected HOST:PORT|"
                       r"the sockets did not start|not connected|receive failed|send failed|the link failed earlier|"
                       r"the peer closed the connection|the two sides differ|"
                       r"the wait was cancelled|the worker refused|the worker was started without --vision|"
                       r"refused the worker at|no TLS credentials|"
                       r"unexpected reply|bad message magic|a window's rows|an empty position table).*)")
    # a scanned part of the log: the lines counted, and the lines looked for (the last of each kind; a start: a line
    # that begins "[strata]", as event() takes it; an error: the last line ERROR takes)
    COUNTED = {"connects": b" there (prompt chunk ", "relinks": b"): connected again"}
    MARKS = {"connect": b" there (prompt chunk ", "relink": b"): connected again",
             "wait": b"strata serve: remote stage: waiting for the worker at ", "windows": b" windows: mean ",
             "gap": b"strata remote: main process between windows "}
    STARTS = re.compile(rb"\n\[strata\][^\n]*" + re.escape(STARTED.encode()))
    ERRORS = re.compile(ERROR.pattern.encode())
    FINGERPRINT = 64       # the log's first bytes: other ones at a later look, a log rotated (though not shorter)

    def __init__(self):
        self.key, self.pos = None, 0
        self.read_at = 0.0             # when the log was last read
        self.lock = threading.Lock()   # two pages (or a scraper) reading at once must not count a line twice
        self.head = b""                # the log's first FINGERPRINT bytes at the last read
        self.old_start = None          # a run's start in a log rotated since (no place in the new one)
        self.err_seen = None           # the engine's ERR as last seen (a new one: placed in this log)
        # Each event carries where its line is in the log ("pos"), which orders it against the engine's stdout ERR
        # (the server notes the log's size when it reads one), and "at", when it was read (a lazy read sees it late:
        # shown, never compared).  "link": the current run's last connect or relink; "run_pos": where that run began;
        # "stage_err": the engine's ERR with its place; "size": the log's size at this read; "rotated": the last
        # rotation seen (the log emptied, cut short or begun again) - "by": the places read moved that much, before
        # the new log's start, "at": the read before it
        self.state = {"connect": None, "connects": 0, "relinks": 0, "waiting": None, "error": None, "link": None,
                      "windows": None, "gap_ms": None, "runs": 0, "run_pos": None, "run_connected": False,
                      "stage_err": None, "behind": 0, "size": 0, "rotated": None}
        self.timing = self.no_timing()
        self.cold = {"main": True, "worker": True}
        self.max_t: int | None = None
        self.in_turn = False
        self.cards: dict[tuple, list] = {}

    @staticmethod
    def no_timing() -> dict:
        """The timing lines' sums before any line (see take)."""
        return {"samples": None, "main_chunks": None, "worker_chunks": None, "deepest": None, "short_chunks": 0,
                "skipped": False, "first": None, "deep": None}

    def take(self) -> dict:
        """The sums of the timing lines read since the last take, cleared: "samples" the worker's ms against T of the
        per-window samples (of T up to max_t when it is set), "main_chunks" and "worker_chunks" each PC's ms against
        T of the prompt chunks (the first of each after an engine start left out: it is cold), each as add_point keeps
        them; "deepest" the furthest position of a main chunk kept, "short_chunks" the main chunks of SHORT_CHUNK
        tokens (from the estimate's 50-token prompt to the engine's default --short-read of 64; cold ones too), and
        "skipped" whether lines were scanned past (more than READ_MAX at once), so the counts may be short, and on a
        main on several cards "first", the other cards' own ms against T on each prompt's first chunk (main_chunk), as
        add_point keeps them.  With `in_turn` set "deep" has the main's chunks DEEP tokens or more into their prompt
        once more.  An engine start clears them: they are of one engine run."""
        with self.lock:
            out, self.timing = self.timing, self.no_timing()
            return out

    @staticmethod
    def add_point(sums: dict | None, x: float, y: float) -> dict:
        """`sums` with the point (x, y) added: n, the sums of x, x², y and x·y, and the lowest and highest x."""
        s = sums or {"n": 0, "x": 0.0, "xx": 0.0, "y": 0.0, "xy": 0.0, "lo": x, "hi": x}
        return {"n": s["n"] + 1, "x": s["x"] + x, "xx": s["xx"] + x * x, "y": s["y"] + y, "xy": s["xy"] + x * y,
                "lo": min(s["lo"], x), "hi": max(s["hi"], x)}

    @staticmethod
    def fit(s: dict) -> tuple[float, float]:
        """The least-squares line y = a + b·x through the points add_point summed (two different x at least)."""
        b = (s["n"] * s["xy"] - s["x"] * s["y"]) / (s["n"] * s["xx"] - s["x"] ** 2)
        return (s["y"] - b * s["x"]) / s["n"], b

    def poll(self, path, first, start, err=None) -> dict:
        """The state after the log's new lines.  `first`: where the engine's first run in this server began (read
        from there once), `start`: where its current run began, `err`: the engine's last ERR (its text, when, the
        log's size then)."""
        if not path or start is None:
            return dict(self.state)
        with self.lock:
            st = self.state
            if self.key != path:
                self.key, self.pos, self.head, self.old_start = path, start if first is None else first, b"", None
            run_start = start
            if start == self.old_start:                 # this run began in a log rotated since: no place in this one
                start = -1
            else:                                       # (a later run: the rotated one's place is of no use now)
                self.old_start = None
            rot, size = None, None
            try:
                size = os.path.getsize(path)
                with open(path, "rb") as f:
                    head = f.read(min(self.FINGERPRINT, size))
                    n = min(len(head), len(self.head))
                    if size < self.pos or head[:n] != self.head[:n]:   # emptied, cut short or begun again: rotated
                        rot = self.rotated()
                        self.old_start, start = run_start, -1
                    if start == -1 and self.starts_at(f, run_start, size):   # unless the run's start line is here:
                        self.old_start, start = None, run_start              # it began after the rotation
                    self.head = head
                    budget = SCAN_MAX
                    while size - self.pos > READ_MAX and budget > 0:
                        if self.pos == start:           # the current run's first lines: read
                            f.seek(start)
                            head = f.read(min(HEAD_MAX, size - READ_MAX - start))
                            n = head.rfind(b"\n") + 1
                            if n:
                                self.feed(head[:n], start)
                                self.pos, budget = self.pos + n, budget - n
                                continue
                        stop = min(size - READ_MAX, self.pos + budget)
                        if self.pos < start < stop:
                            stop = start
                        n = self.scan(f, self.pos, stop)
                        if not n:
                            if stop == start:           # the run's first line, after a line that never ended
                                self.pos = start
                                continue
                            # no whole line in it: the budget is spent, or a line runs into the end (read below)
                            budget = 0 if stop < size - READ_MAX else budget
                            break
                        self.pos, budget = self.pos + n, budget - n
                    behind = size - self.pos > READ_MAX and budget <= 0
                    st["behind"] = size - READ_MAX - self.pos if behind else 0
                    f.seek(self.pos)
                    data = b"" if behind else f.read(size - self.pos)
            except OSError:
                data = b""
            if self.pos < start <= self.pos + len(data):   # the same, read line by line: the lines before it
                n = start - self.pos
                self.feed(data[:n], self.pos)
                data, self.pos = data[n:], start
            end = data.rfind(b"\n") + 1                 # whole lines only: the rest is read next time
            self.feed(data[:end], self.pos)
            self.pos += end
            if err != self.err_seen:                    # a new ERR (an older one moved at each rotation): of the old
                self.err_seen = err                     # log, if one was rotated since it came, past the new end
                pos = err[2] if err and len(err) > 2 and err[2] is not None else float("-inf")   # (unknown: first)
                if err and rot and size is not None and pos > size:
                    pos = min(pos - rot["by"], -1)
                st["stage_err"] = {"text": err[0], "at": err[1], "pos": pos} if err else None
            if size is not None:
                self.read_at, st["size"] = time.time(), size
            return dict(st)

    def rotated(self) -> dict:
        """The log was rotated: what was read keeps its order, before the new log's first line, and is read from
        its start.  An ERR of the old log moves with it once, here."""
        st, by = self.state, self.pos
        for k in ("link", "error", "waiting", "stage_err"):
            if st[k]:
                st[k] = {**st[k], "pos": min(st[k]["pos"] - by, -1)}
        if st["run_pos"] is not None:
            st["run_pos"] -= by
        st["rotated"], self.pos = {"by": by, "at": self.read_at}, 0
        return st["rotated"]

    def starts_at(self, f, at: int, size: int) -> bool:
        """The server's start line at byte `at` of the log (as event() takes it)."""
        if not 0 <= at < size:
            return False
        f.seek(at)
        line = f.read(128).split(b"\n")[0]   # ("[strata] YYYY-MM-DD HH:MM:SS engine started: " is 46 bytes)
        return line.startswith(b"[strata]") and self.STARTED.encode() in line

    @staticmethod
    def line_at(buf: bytes, i: int, base: int) -> tuple[int, str]:
        """The line of buf that holds byte i: where it begins in the log (buf begins at `base`), and its text."""
        a = buf.rfind(b"\n", 0, i) + 1
        b = buf.find(b"\n", i)
        return base + a, buf[a:b].decode("utf-8", "replace").rstrip("\r")

    def scan(self, f, a: int, b: int) -> int:
        """The whole lines from byte a to b, scanned (see the class): the bytes scanned, up to the last line end."""
        f.seek(a)
        pos, left, carry, last = a, b - a, b"", {}
        while left > 0:
            chunk = f.read(min(left, 8 << 20))
            if not chunk:
                break
            left -= len(chunk)
            buf = b"\n" + carry + chunk                 # (a line end before its first line: STARTS takes it too)
            end = buf.rfind(b"\n") + 1
            carry = buf[end:]
            if end == 1:
                continue
            base = pos - 1
            for k, pat in self.COUNTED.items():
                self.state[k] += buf.count(pat, 0, end)
            for kind, mark in self.MARKS.items():
                i = buf.rfind(mark, 0, end)
                if i >= 0:
                    last[kind] = self.line_at(buf, i, base)
            m = None
            for m in self.STARTS.finditer(buf, 0, end):
                self.state["runs"] += 1
            if m:
                last["start"] = self.line_at(buf, m.start() + 1, base)
            m = None
            for m in self.ERRORS.finditer(buf, 0, end):
                pass
            if m:
                last["error"] = self.line_at(buf, m.start(), base)
            pos += end - 1
        now = time.time()
        for at, line in sorted(last.values()):         # in the log's order
            self.event(line, at, now, count=False)
        self.timing["skipped"] = True
        return pos - a

    def feed(self, data: bytes, base: int) -> None:
        """Whole lines that begin at byte `base` of the log."""
        now = time.time()
        pos = base
        for raw in data.split(b"\n")[:-1]:
            at, pos = pos, pos + len(raw) + 1
            self.event(raw.decode("utf-8", "replace").rstrip("\r"), at, now)

    def chunk(self, pc: str, tokens: int, ms: float, pos: int | None = None) -> None:
        """A prompt chunk's line of the main (`pc` "main", at position `pos`) or of its worker, added to take's sums."""
        t = self.timing
        if pc == "main" and self.SHORT_CHUNK[0] <= tokens <= self.SHORT_CHUNK[1]:
            t["short_chunks"] += 1
        if self.cold[pc]:
            self.cold[pc] = False
            return
        t[pc + "_chunks"] = self.add_point(t[pc + "_chunks"], tokens, ms)
        if pos is not None:
            t["deepest"] = max(t["deepest"] or 0, pos)

    def main_chunk(self, tokens: int, pos: int, ms: float) -> None:
        """The main's sending line of a chunk: on several cards the chunk counts as its slowest card's own time (they
        work on different chunks at once), and a prompt's first chunk adds the cards before the last to "first" once,
        the time the last card waits before it can start.  With `in_turn` set the cards work one after the other on
        the same chunk, so it counts as the sum of their times and nothing is added to "first"; one DEEP tokens or more
        into its prompt is added to "deep" too."""
        others = self.cards.pop((tokens, pos), [])
        if self.in_turn:
            ms += sum(others)
            self.chunk("main", tokens, ms, pos)
            if pos >= self.DEEP:
                self.timing["deep"] = self.add_point(self.timing["deep"], tokens, ms)
            return
        if pos == 0 and others:
            self.timing["first"] = self.add_point(self.timing["first"], tokens, sum(others))
        self.chunk("main", tokens, max([ms, *others]), pos)

    def event(self, line: str, at: int, now: float, count: bool = True) -> None:
        """One line at byte `at` (`count`: a start, connect or relink is counted here, not by a scan)."""
        st = self.state
        if line.startswith("[strata]") and self.STARTED in line:
            st["runs"] += count
            st.update(run_pos=at, run_connected=False, waiting=None, link=None)
            st["windows"] = st["gap_ms"] = None             # the timing of this run's link only
            self.timing, self.cold, self.cards = self.no_timing(), {"main": True, "worker": True}, {}
            return
        m = self.CARD_CHUNK.match(line)
        if m:
            self.cards.setdefault((int(m[1]), int(m[2])), []).append(float(m[3]))
            return
        m = self.PROMPT_CHUNK.match(line)
        if m:
            self.main_chunk(int(m[1]), int(m[2]), float(m[3]))
            return
        if "remote" not in line:
            return
        m = self.WORKER_CHUNK.search(line)
        if m:
            self.chunk("worker", int(m[1]), float(m[2]))
            return
        m = self.CONNECT.search(line)
        if m:
            st["connects"] += count
            st["run_connected"], st["waiting"] = True, None
            st["link"] = {"pos": at, "at": now}
            st["connect"] = {"address": m[1], "layers": [int(m[2]), int(m[3])], "chunk": int(m[4]),
                             "context": int(m[5]), "rows": m[6], "at": now, "relinked": False}
            return
        m = self.RELINK.search(line)
        if m:
            st["relinks"] += count
            st["run_connected"], st["waiting"] = True, None
            st["link"] = {"pos": at, "at": now}
            st["error"] = {"text": m[2], "at": now, "pos": at}
            if st["connect"]:
                st["connect"] = {**st["connect"], "at": now, "relinked": True}
            return
        m = self.WAITING.search(line)
        if m:
            st["waiting"] = {"address": m[1], "why": m[2], "at": now, "pos": at}
            return
        m = self.WINDOWS.search(line)
        if m:
            st["windows"] = {"n": int(m[1]), "round_trip_ms": float(m[2]), "worker_ms": float(m[3]),
                             "link_ms": float(m[4]), "at": now}
            last = self.LAST.search(line)
            if last and (self.max_t is None or int(last[1]) <= self.max_t):
                self.timing["samples"] = self.add_point(self.timing["samples"], int(last[1]), float(last[2]))
            return
        m = self.GAP.search(line)
        if m:
            st["gap_ms"] = float(m[1])
            return
        m = self.ERROR.search(line)
        if m:
            st["error"] = {"text": m[1], "at": now, "pos": at}
            st["run_connected"], st["waiting"] = False, None   # (a start that waited and gave up ends)


class WorkerLog:
    """A worker's facts from its log (the node agent's GET /log): its engine, expert cache, layers, the next worker
    of a relay, its own time per window, and the main process's (or the previous relay's) connection to it."""
    VERSION = re.compile(r"session is up \(engine ([^)\s]+)\)")
    LAYERS = re.compile(r"strata serve: stage worker: layers (\d+)-(\d+), (?:relaying to ([^,\s]+)|no head)")
    LISTEN = re.compile(r"strata stage worker: listening on ")
    OWN = re.compile(r"strata stage worker: windows: own layers ([\d.]+) ms(?:, next worker ([\d.]+) ms)? each")
    MAIN = re.compile(r"strata stage worker: main process (\S+)(?: \(.*\))?: layers")   # (its certificate, since TLS)
    GONE = re.compile(r"strata stage worker: (\S+) disconnected(?:: (.*))?")
    RELAY = re.compile(r"strata serve: relay: layers (\d+)-(\d+) on (\S+)")
    RELAY_ERR = re.compile(r"strata serve: relay: (?!layers \d)(.*)")

    @classmethod
    def parse(cls, lines: list[str], facts: dict | None = None) -> dict:
        """`facts` updated by `lines` (a log's whole text, or its tail after it was read whole once)."""
        f = dict(facts or {})
        for line in lines:
            if cls.LISTEN.search(line):
                f["listening"] = True
            elif m := cls.VERSION.search(line):
                f["version"] = m[1]
            elif m := stage_node().EXPERT_CACHE.search(line):
                f["cache_slots"], f["cache_gib"] = int(m[1]), float(m[2])
            elif m := cls.LAYERS.search(line):
                f["layers"], f["next"] = [int(m[1]), int(m[2])], m[3]
            elif m := cls.OWN.search(line):
                f["own_ms"] = float(m[1])
                f["next_ms"] = float(m[2]) if m[2] else None
            elif m := cls.MAIN.search(line):
                f["peer"], f["peer_error"] = m[1], None
            elif m := cls.GONE.search(line):
                f["peer"], f["peer_error"] = None, m[2]
                # a relay whose next worker failed in a window: the error names it when it could not reach it
                if m[2] and f.get("next") and f["next"] in m[2]:
                    f["next_ok"], f["next_error"] = False, m[2]
            elif m := cls.RELAY.search(line):
                f["next_layers"], f["next_ok"], f["next_error"] = [int(m[1]), int(m[2])], True, None
            elif m := cls.RELAY_ERR.search(line):
                f["next_ok"], f["next_error"] = False, m[1]
        return f


class AgentSaid(Exception):
    """An agent's own error answer ({"ok": false, "error": ...})."""


def ram_view(ram) -> dict | None:
    """An agent's RAM as it sends it ({"total_mib", "available_mib"}), or None when it sent none."""
    return {k: ram.get(k) for k in ("total_mib", "available_mib")} if isinstance(ram, dict) else None


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **kw):   # the agent named, never on to another address
        return None


_stage_node = None
_contexts: dict[str, tuple] = {}
_contexts_lock = threading.Lock()
_gates: dict[str, dict] = {}
_gates_lock = threading.Lock()


def gate_of(url: str) -> dict:
    """The /live and /info gates of the agent at `url` (stage_node.agent_url's form), made at their first use."""
    with _gates_lock:
        return _gates.setdefault(url, {"lock": threading.Lock(), "at": 0.0, "answer": None, "engine": None,
                                       "no_live": False, "info_lock": threading.Lock(), "info_at": 0.0, "info": None})


def live_gate(url: str, ask) -> tuple[float, dict | None]:
    """GET /live of the agent at `url` through its one gate, whoever asks (the chain's read every LIVE_EVERY_S while
    the Monitor is open, the pool's for the Monitor, the server's own check): an answer younger than LIVE_KEEP_S is
    given again, and a caller that comes while a call runs waits for that call.  An agent that answered 404 (one from
    before /live) is not asked again until its /info names another release (info_gate) or the server restarts; its
    404 is given again with when the agent last answered (the 404, or an /info since), so a PC that went away does not
    look reachable.  `ask()` makes the call within its own overall deadline and returns the answer, {"error": "HTTP N"}
    or None when none came.  Returns when the answer was read, and the answer."""
    gate = gate_of(url)
    with gate["lock"]:
        if gate["no_live"]:
            return gate["at"], {"error": "HTTP 404"}
        if time.time() - gate["at"] < LIVE_KEEP_S:
            return gate["at"], gate["answer"]
        try:
            answer = ask()
        except Exception:
            answer = None
        gate["at"], gate["answer"] = time.time(), answer
        gate["no_live"] = isinstance(answer, dict) and answer.get("error") == "HTTP 404"
        return gate["at"], answer


def info_gate(url: str, ask, reuse: bool = False) -> tuple[float, dict]:
    """GET /info of the agent at `url`, asked now and kept with when it was read; with `reuse` (the server's own check,
    and only it) an answer kept less than INFO_KEEP_S ago is given instead, so the check adds no /info to a PC the
    pool's read or a page just asked.  A caller that comes while a call runs waits for that call.  `ask()` returns
    members.call's shape: the answer, or {"ok": false, "error"} with "unanswered": true when none came.  An answer that
    names another release ("engine") than a known one forgets a 404 the agent's /live gave; one that names the same
    release keeps that 404 true now.  Returns when the answer was read, and the answer."""
    gate = gate_of(url)
    with gate["info_lock"]:
        if reuse and time.time() - gate["info_at"] < INFO_KEEP_S:
            return gate["info_at"], gate["info"]
        try:
            info = ask()
        except Exception as e:
            info = {"ok": False, "error": f"the agent's request failed ({type(e).__name__})"}
        gate["info_at"], gate["info"] = time.time(), info
    if info.get("ok", True):
        with _gates_lock:
            known, gate["engine"] = gate["engine"], info.get("engine")
            if known is not None and known != info.get("engine"):
                gate["no_live"], gate["at"] = False, 0.0
            elif gate["no_live"]:
                gate["at"] = gate["info_at"]
    return gate["info_at"], info


def stage_node():
    """tools/stage_node.py, loaded from this tree once: the agent's own TLS (the same pinned certificates)."""
    global _stage_node
    if _stage_node is None:
        p = Path(__file__).resolve().parent.parent / "tools" / "stage_node.py"
        spec = importlib.util.spec_from_file_location("strata_stage_node", p)
        if spec is None or spec.loader is None:
            raise AgentSaid(f"no node agent's code at {p}")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        _stage_node = m
    return _stage_node


def _opener(keys: str):
    """Straight to the agent over HTTPS with this PC's stage key (`keys`: the engine's STRATA_STAGE_TLS): its
    certificate one this PC accepts, no plain http, no redirect, and no proxy (HTTP_PROXY, the system's).  The folder
    is read again when it changes (a PC that joined with tools/stage_join.py), as the agent reads its own."""
    if not keys:
        raise AgentSaid("no key folder: the agents speak HTTPS with this PC's stage key (STRATA_STAGE_TLS in the "
                        "engine's environment)")
    with _contexts_lock:
        sn = stage_node()
        d = Path(keys).resolve()
        stamp, ctx = _contexts.get(keys, (None, None))
        if ctx is None or stamp != sn.trust_stamp(d):
            try:
                stamp, ctx = _contexts[keys] = sn.trust_stamp(d), sn.tls_context(d, server=False)
            except (OSError, ssl.SSLError, ValueError) as e:
                raise AgentSaid(f"the key folder (STRATA_STAGE_TLS): {e}") from None
    o = urllib.request.OpenerDirector()
    for h in (urllib.request.ProxyHandler({}), urllib.request.UnknownHandler(), sn.CutHandler(context=ctx),
              urllib.request.HTTPSHandler(context=ctx),
              urllib.request.HTTPDefaultErrorHandler(), _NoRedirect(), urllib.request.HTTPErrorProcessor()):
        o.add_handler(h)
    return o


class Agent:
    """One node agent: its last /info and the facts of one worker's log, refreshed on a thread."""

    def __init__(self, url: str, port: int | None):
        self.url, self.port = stage_node().agent_url(url), port
        self.info = None          # the agent's /info, trimmed to what the card shows
        self.live = None
        self.live_at = None
        self.facts: dict = {}
        self.read_whole = False   # the worker's log was read since its start (whole, or its tail when that failed)
        self.last_lines: list[str] = []   # the end of the last read: the next tail is read on from them
        self.seen_running = False  # the agent ran this worker at some look (else its port's log may be an old one)
        self.ok = None            # None: not asked yet
        self.error = None
        self.at = None            # when its /info was last read (or failed)
        self.log_at = None
        self.log_lines = 0

    def get(self, path: str, keys: str):
        """The agent's JSON answer to GET `path`, the whole call cut after twice AGENT_TIMEOUT_S, as members.call cuts
        its own (an agent that sends a byte at a time cannot hold a check longer)."""
        req = urllib.request.Request(self.url + path)
        req.deadline, req.timers = time.monotonic() + 2 * AGENT_TIMEOUT_S, []
        try:
            with _opener(keys).open(req, timeout=AGENT_TIMEOUT_S) as r:
                body = r.read()
        finally:
            for timer in req.timers:
                timer.cancel()
        if time.monotonic() >= req.deadline:
            raise TimeoutError("timed out: past the deadline")
        out = json.loads(body.decode("utf-8", "replace"))
        if not isinstance(out, dict):
            raise AgentSaid("not an agent's answer")
        return out

    def log(self, keys: str, whole: bool) -> list[str]:
        """The worker's log: its last LOG_TAIL lines, or all of them (once per worker start: its start-up lines)."""
        log = self.get(f"/log?port={self.port}&lines={10 ** 7 if whole else LOG_TAIL}", keys)
        return [str(x) for x in log.get("log") or []]

    def whole_log(self, keys: str, tail: list[str] | None) -> tuple[list[str], bool]:
        """All of the worker's log, and True; when that read fails (a log too long to send in time), its tail and
        False - read on from there next time, with the facts known so far, instead of failing at every look."""
        try:
            return self.log(keys, whole=True), True
        except (AgentSaid, ValueError, OSError, http.client.HTTPException):
            return (tail if tail is not None else self.log(keys, whole=False)), False

    def new_lines(self, lines: list[str]) -> list[str] | None:
        """The lines of a tail after the last read's end, or None when it does not hold that end (a new worker's
        log, or more than a tail written since)."""
        k = len(self.last_lines)
        if not k:
            return None
        for i in range(len(lines) - k, -1, -1):
            if lines[i:i + k] == self.last_lines:
                return lines[i + k:]
        return None

    def scrub(self, text: str) -> str:
        """`text` without the URL's user:password - an error goes to the browser."""
        user = urlsplit(self.url).netloc.rpartition("@")[0]
        return text.replace(user, "...") if user else text

    def refresh(self, keys: str, log: bool = True) -> None:
        """Reads the agent's /info (info_gate: without `log`, the server's own check, an answer kept less than
        INFO_KEEP_S ago serves), and with `log` the worker's log (log_at: when).  A kept answer older than a failure
        seen since (a /live that did not answer) changes nothing."""
        at, info = info_gate(self.url, lambda: self.ask_info(keys), reuse=not log)
        if self.ok is False and self.at is not None and at < self.at:
            return
        self.at = at
        if not info.get("ok", True):
            self.ok, self.error = False, self.scrub(str(info.get("error") or "the agent said no"))
            return
        try:
            gpus = info.get("gpus") if isinstance(info.get("gpus"), list) else []
            running = [int(p) for p in info.get("workers") or [] if str(p).lstrip("-").isdigit()]
            run = self.port in running if self.port is not None else None
            self.seen_running = self.seen_running or bool(run)
            port = (info.get("ports") or {}).get(str(self.port)) if isinstance(info.get("ports"), dict) else None
            self.info = {"host": info.get("host"), "gpus": [{**{k: g.get(k) for k in ("name", "vram_mib", "used_mib")},
                                                              **({"shared": True} if g.get("shared") else {})}
                                                             for g in gpus if isinstance(g, dict)], "running": run,
                         "ram": ram_view(info.get("ram")),
                         "cards": port.get("gpu") if isinstance(port, dict) and isinstance(port.get("gpu"), list) else None}
            if self.port is not None and log:
                # the agent starts each worker's log anew (tools/stage_node.py): a tail that holds the last read's
                # end goes on from it, any other is a new worker's log (or more than a tail was written since)
                lines = self.log(keys, whole=False) if self.read_whole else None
                new = self.new_lines(lines) if lines is not None and len(lines) >= LOG_TAIL else None
                if new is not None:
                    self.facts = WorkerLog.parse(new, self.facts)
                elif lines is not None and len(lines) < LOG_TAIL:
                    self.facts = WorkerLog.parse(lines)             # a tail shorter than LOG_TAIL is all of it
                else:
                    lines, whole = self.whole_log(keys, lines)
                    self.facts = WorkerLog.parse(lines, None if whole else self.facts)
                self.read_whole = bool(lines)
                self.last_lines = lines[-LOG_OVERLAP:]
                self.log_lines = len(lines)
                self.log_at = time.time()
            self.ok, self.error = True, None
        except urllib.error.HTTPError as e:
            self.ok = False
            self.error = f"HTTP {e.code}"
            e.close()
        except (AgentSaid, urllib.error.URLError, OSError) as e:   # the network's, TLS's or the agent's own words
            self.ok = False
            reason = getattr(e, "reason", None) or e
            self.error = self.scrub(str(reason)) or type(e).__name__
        except Exception as e:   # noqa: BLE001 - any failure is this agent's state, never the thread's end
            # its type only: a message may quote the request
            self.ok = False
            self.error = f"the agent's request failed ({type(e).__name__})"

    def ask_info(self, keys: str) -> dict:
        """GET /info for info_gate, in members.call's shape."""
        try:
            return self.get("/info", keys)
        except urllib.error.HTTPError as e:
            e.close()
            return {"ok": False, "error": f"HTTP {e.code}"}
        except (AgentSaid, urllib.error.URLError, OSError) as e:
            return {"ok": False, "error": str(getattr(e, "reason", None) or e) or type(e).__name__,
                    "unanswered": not isinstance(e, AgentSaid)}

    def refresh_live(self, keys: str) -> None:
        """Reads the agent's /live through its gate (live_gate): each GPU's load, temperature, power and VRAM (the
        first as "gpu"), the CPU load and the RAM, with when it was read (live_at).  None when the agent sends no live
        figures (too old to have /live): the row's GPU load and CPU cells stay empty and the rest still comes from
        /info.  When no answer comes at all, the agent does not answer (ok false) until its next /info."""
        self.live_at, got = live_gate(self.url, lambda: self.ask_live(keys))
        if got is None:
            self.live, self.ok, self.at, self.error = None, False, self.live_at, "its /live did not answer"
        elif "error" in got or not isinstance(got.get("gpus"), list):
            self.live = None
        else:
            cards = [{**{k: g.get(k) for k in ("util", "temp", "power")},
                      **{k: g[k] for k in ("used_mib", "vram_mib") if g.get(k) is not None},
                      **({"shared": True} if g.get("shared") else {})} for g in got["gpus"] if isinstance(g, dict)]
            self.live = {"gpu": cards[0] if cards else {}, "gpus": cards, "cpu_load": got.get("cpu_load"),
                         "ram": ram_view(got.get("ram"))}

    def ask_live(self, keys: str) -> dict | None:
        """GET /live for live_gate: the answer, {"error": "HTTP N"} or {"error"} for an answer that is not an agent's,
        None when none came."""
        try:
            return self.get("/live", keys)
        except urllib.error.HTTPError as e:
            e.close()
            return {"error": f"HTTP {e.code}"}
        except (AgentSaid, ValueError):
            return {"error": "not an agent's answer"}
        except (urllib.error.URLError, OSError, http.client.HTTPException):
            return None

    def view(self) -> dict:
        u = urlsplit(self.url)
        shown = u._replace(netloc=u.netloc.rsplit("@", 1)[-1]).geturl()   # no user:password of the URL
        return {"url": shown, "ok": self.ok, "error": self.error, "at": self.at}


class StageMonitor:
    """The Pools card's data (GET /metrics "stages"): None when the engine runs no remote stage."""

    def __init__(self):
        self.main_log = MainLog()
        # the run config's "stage_agents" (opt-in): true asks each worker's agent at HOST:7840, a map
        # {"HOST:PORT": "https://agent:7840", ...} asks the agents it names and no other (http:// is taken as https://)
        self.agents_cfg = None
        self.agents: dict[str, Agent] = {}
        self.lock = threading.Lock()
        self.busy = False
        self.asked_at = self.live_at = 0.0
        self.tailnet: dict[str, dict] = {}
        self.health = Health()
        self.stop = threading.Event()
        self.thread: threading.Thread | None = None

    def watch(self, svc) -> None:
        """Opens the problem log beside the pool's files and starts the server's own check (watched) on a thread that
        ends with the server; a second call does nothing."""
        with self.lock:
            if self.thread is not None:
                return
            self.thread = threading.Thread(target=self.watched, args=(svc,), daemon=True, name="health-round")
        if svc.pool is not None:
            self.health.open_log(svc.pool.file.parent / LOG_NAME, self.health.started)
        self.thread.start()

    def watched(self, svc) -> None:
        """Every ROUND_S until the server drains or stop is set, page or no page: one check (look).  A check that
        fails is said once and the next one runs: a failure must never stop the server's own checks."""
        while not self.stop.wait(ROUND_S) and not svc.draining:
            try:
                self.look(svc)
            except Exception as e:
                self.health.say(f"the server's own check failed: {e!r}")

    def look(self, svc) -> None:
        """One check, the one judge (serve/health.py): every PC of the pool in use asked for /live at once through its
        gate (Pool.read_lives), then the agents of the chain at the same time (view with wait: /live, which the gate
        gives again when the pool's read just got it, and /info through its gate; no worker's log), this PC's tiles
        and the links from the engine's log, then the judge, which counts freshness from the check's start, and the
        problem log beside the pool's other files.  The model counts as loaded unless it was unloaded on purpose, so a
        start that never makes its link is judged too.  During a pool job (pool.doing: an apply, a benchmark, a link
        test, the members' actions; Pool.watched skips its read then) the check still asks every PC for /live and
        judges the cards and the RAM, but asks no /info and judges no link, agent or worker."""
        started, pool = time.time(), svc.pool
        busy = pool is not None and pool.doing is not None
        g = pool.gather() if pool is not None else None
        if g is not None:
            pool.read_lives(g)
            self.health.open_log(pool.file.parent / LOG_NAME, self.health.started)
        s = self.view(svc.engine, ask=not busy, wait=True, log=False)
        tel = svc.telemetry.snapshot() if getattr(svc, "telemetry", None) else {}
        m = {"live": {"state": "unloaded" if getattr(svc.engine, "unloaded", False) else "idle"},
             "hardware": tel.get("now") or {},
             "hardware_static": tel.get("static") or {}, **({"stages": s} if s is not None else {})}
        self.health.judge(m, pool, now=started, figures_only=busy)
        self.health.note(pool, now=started)

    def agents_on(self) -> bool:
        return self.agents_cfg is True or isinstance(self.agents_cfg, dict)

    def agent_for(self, addr: str) -> Agent | None:
        cfg = self.agents_cfg
        if not self.agents_on():
            return None
        # a map names every agent that is asked; true: each worker's own host (its agent's certificate must be one
        # this PC accepts, as the worker's is)
        url = cfg.get(addr) if isinstance(cfg, dict) else None
        if isinstance(cfg, dict) and not (isinstance(url, str) and url):
            return None
        if not url:
            h = host_of(addr)
            url = f"https://{'[' + h + ']' if ':' in h else h}:{AGENT_PORT}"
        if urlsplit(url).scheme not in ("http", "https"):
            return None
        with self.lock:
            a = self.agents.get(addr)
            if a is None or a.url != stage_node().agent_url(url):
                a = self.agents[addr] = Agent(url, port_of(addr))
            return a

    def ask_agents(self, chain: list[str], keys: str, live: bool = False, wait: bool = False, log: bool = True) -> None:
        """Asks every agent of the chain at the same time, on a thread, or with wait on this one.  Each agent's /live
        (through its gate: an answer the pool's read just got is used) and /info (through its own gate, shared with
        the pool's read: the check may take one kept less than INFO_KEEP_S ago), and Tailscale when the first worker is
        on the tailnet: at most every AGENT_EVERY_S with `log` (a page's read, which reads each worker's log too), at
        each call without it (the server's own check, which reads no log).  With `live` (the Monitor tab is open): /live
        again at most every LIVE_EVERY_S, from each agent whose last /live answered.  /live is not asked of an agent
        whose /info did not answer.  A call while one runs does nothing."""
        now = time.time()
        with self.lock:
            full = not log or now - self.asked_at >= AGENT_EVERY_S
            if self.busy or not full and (not live or now - self.live_at < LIVE_EVERY_S):
                return
            self.busy, self.live_at = True, now
            if full and log:
                self.asked_at = now

        def one(a: Agent) -> None:
            if a.ok is not False and (full or a.live is not None):
                a.refresh_live(keys)
            if full:
                a.refresh(keys, log)

        def run():
            try:
                threads = [threading.Thread(target=one, args=(a,), daemon=True)
                           for a in (self.agent_for(x) for x in chain) if a is not None]
                for th in threads:
                    th.start()
                for th in threads:
                    th.join()
                sn = stage_node()
                if full and sn.on_tailnet(host_of(chain[0])):
                    self.tailnet = sn.tailnet_links(sn.read_tailnet())
            finally:
                with self.lock:
                    self.busy = False
        if wait:
            run()
        else:
            threading.Thread(target=run, daemon=True, name="stage-agents").start()

    def poll(self, engine) -> dict:
        """The main log's state after its new lines, read from the engine's log as its starts place them.  Only the
        per-window samples of decode windows are summed: T up to the engine's --spec, its window in rows (1 when below
        1), so a short prompt's 6-row windows stay out of the worker's line.  Without --spec T is 1, or with
        NemoChonk's --lookup up to nemochonk_kind.widest_window: its engine never sends part of a prompt as a window of
        several rows.  That engine's cards read a chunk in turn (NcEngine::run_blocks), so main_chunk sums them."""
        spawn = getattr(engine, "spawn", None)
        self.main_log.in_turn = isinstance(spawn, tuple) and nemochonk_kind.is_nemochonk_exe(spawn[0])
        args = [str(a) for a in (spawn[1] if isinstance(spawn, tuple) and len(spawn) > 1 else None) or []]
        spec = [v for f, v in zip(args, args[1:]) if f == "--spec"]
        self.main_log.max_t = max(1, int(spec[-1])) if spec and spec[-1].isdigit() else \
            nemochonk_kind.widest_window(args)
        return self.main_log.poll(getattr(engine, "log_path", None), getattr(engine, "first_log_start", None),
                                  getattr(engine, "log_start", None), getattr(engine, "stage_err", None))

    def view(self, engine, ask: bool = False, live: bool = False, wait: bool = False, log: bool = True) -> dict | None:
        spawn = getattr(engine, "spawn", None)
        args = spawn[1] if isinstance(spawn, tuple) and len(spawn) > 1 else []
        first, k = remote_args(args)
        if not first:
            return None
        env = spawn[4] if len(spawn) > 4 and isinstance(spawn[4], dict) else None
        keys = (env or os.environ).get("STRATA_STAGE_TLS", "")   # the engine's key folder: this PC's
        log = self.poll(engine)
        # the chain: the main process's worker, then each relay's next worker as its log names it
        chain = [first]
        while len(chain) < CHAIN_MAX:
            a = self.agents.get(chain[-1])
            nxt = a.facts.get("next") if a is not None else None
            if not nxt or nxt in chain:
                break
            chain.append(nxt)
        on = self.agents_on()
        if ask and (on or stage_node().on_tailnet(host_of(first))):
            self.ask_agents(chain, keys, live, wait, log)
        workers = [self.worker_view(i, addr, chain, engine, log, on) for i, addr in enumerate(chain)]
        c = log["connect"]
        rows = c.get("rows") if c else None
        # the round trips are in the log only with STRATA_REMOTE_TIMING=1 in the engine's environment (as it reads it)
        timing = str((env or os.environ).get("STRATA_REMOTE_TIMING", "")).startswith("1")
        return {"local_layers": [0, k - 1] if k else None, "rows": rows, "chunk": c["chunk"] if c else None,
                "context": c["context"] if c else None, "gap_ms": log["gap_ms"], "agents": on, "timing": timing,
                "provisional": log["behind"] > 0, "workers": workers}

    def worker_view(self, i: int, addr: str, chain: list[str], engine, log: dict, on: bool) -> dict:
        """One worker of the chain, with "live" its agent's last /live as the judge reads it (and when it was read), and
        "gpus" the cards it runs on with their nvidia-smi "index" (those its port names in /info that it lists, else
        the first), "gpu" the first of them.  What its agent (and the one before it, for the link) said more than
        FRESH_S ago is not known any more: no figures, a link state of "unknown" past the first, and the agent's "ok"
        None.  The facts of a worker's log count only while the log was read within FRESH_S (a page's read does; the
        server's own check does not)."""
        now = time.time()
        a = self.agents.get(addr) if on else None
        fresh = a is not None and a.at is not None and now - a.at <= FRESH_S
        f = a.facts if fresh and a.ok and a.log_at and now - a.log_at <= FRESH_S else {}
        info = a.info if fresh and a.ok else None
        live = (a.live if fresh and a.ok and a.live_at and now - a.live_at <= FRESH_S else None) or {}
        have, seen = (info or {}).get("gpus") or [], live.get("gpus") or []
        n = max(len(have), len(seen))
        picks = [k for k in (info or {}).get("cards") or [] if type(k) is int and 0 <= k < n] or [0][:n]
        gpus = [{**(have[k:k + 1] or [{}])[0], **(seen[k:k + 1] or [{}])[0]} for k in picks]
        w = {"address": addr, "host": info.get("host") if info else None,
             "agent": {**a.view(), **({} if fresh else {"ok": None})} if a else None,
             "gpu": gpus[0] if gpus else None, "gpus": [{**g, "index": k} for k, g in zip(picks, gpus)],
             "cpu_load": live.get("cpu_load"), "ram": live.get("ram") or (info or {}).get("ram"),
             "live": {**live, "at": a.live_at} if live else None,
             "version": f.get("version"), "cache_slots": f.get("cache_slots"),
             "cache_gib": f.get("cache_gib"), "own_ms": f.get("own_ms"), "relay_to": f.get("next"),
             "layers": f.get("layers"), "link_kind": None, "round_trip_ms": None, "worker_ms": None, "link_ms": None,
             "reconnects": None, "since": None, "error": None}
        if i == 0:
            state, since, err = self.main_state(engine, log)
            c = log["connect"]
            if c and not w["layers"]:
                w["layers"] = c["layers"]
            win = log["windows"]
            if win:
                w.update(round_trip_ms=win["round_trip_ms"], worker_ms=win["worker_ms"], link_ms=win["link_ms"])
            w["reconnects"] = max(0, log["connects"] - 1) + log["relinks"]
            w["link_kind"] = self.tailnet.get(host_of(addr))
        else:
            prev = self.agents.get(chain[i - 1]) if on else None
            heard = prev is not None and prev.at is not None and now - prev.at <= FRESH_S
            pf = prev.facts if heard and prev.ok and prev.log_at and now - prev.log_at <= FRESH_S else {}
            since, err = None, None
            if not w["layers"] and pf.get("next_layers"):
                w["layers"] = pf["next_layers"]
            w["round_trip_ms"] = pf.get("next_ms")
            if pf.get("next_ok") is True:
                state = "connected"
            elif pf.get("next_ok") is False:
                state, err = "down", {"text": pf.get("next_error"), "at": prev.at}
            else:
                state = "unknown"
        # the worker's agent: a worker process it ran that ended is down, whatever the link last said
        if info is not None and info.get("running") is False and a.seen_running and a.log_lines:
            if state in ("connected", "unknown"):
                state = "down"
                why = f.get("peer_error")
                err = {"text": "the worker process ended" + (f" ({why})" if why else ""), "at": a.at}
        w.update(state=state, since=since, error=err)
        return w

    def main_state(self, engine, log: dict):
        """The main process's link: (state, since, error).  Its events are ordered by where they are in the engine's
        log (an ERR on stdout by the log's size when the server read it), never by when the log was read."""
        if getattr(engine, "unloaded", False):
            return "unloaded", None, None
        alive = engine.alive() if hasattr(engine, "alive") else True
        proc = getattr(engine, "proc", None)
        starting = not alive and proc is not None and proc.poll() is None
        if not getattr(engine, "log_path", None):              # the run config has no "log": nothing says how it goes
            return ("nolog" if alive else "connecting" if starting else "down"), None, None
        # this run's errors only: the log's (a failed start), the ERR of a request (from this run's start on)
        # (an ERR at run_pos came before the start; its place as MainLog.poll keeps it)
        run_pos = log["run_pos"]
        errs = [e for e in (log["error"], log["stage_err"]) if e and (run_pos is None or e["pos"] > run_pos)]
        err = max(errs, key=lambda e: e["pos"]) if errs else None
        link, wait = log["link"], log["waiting"]
        closed = False         # the link was closed after it was made, the engine kept: the next request connects again
        if wait:
            # a request's wait for the worker (main-next) is over at its ERR, or when no heartbeat came for
            # WAIT_STALE_S (an ERR the server did not see).  A start's wait lasts while the process starts.
            beat = getattr(engine, "stage_wait_at", None) or 0
            stale = not starting and time.time() - max(wait["at"], beat) > WAIT_STALE_S
            if (err and err["pos"] > wait["pos"]) or stale:   # (an ERR at wait["pos"] came before it)
                wait, closed = None, True
        again = log["connects"] > 0 or log["relinks"] > 0
        if wait:                                                # why it waits: the last try's error
            return ("reconnecting" if again else "connecting"), wait["at"], {"text": wait["why"], "at": wait["at"]}
        if starting:
            return ("reconnecting" if again else "connecting"), None, err if again else None
        if err and link and err["pos"] <= link["pos"]:          # history: the link was made again after it
            err = None
        if not alive:
            return "down", err["at"] if err else None, err
        if link is None:                                        # up, but its log has not said so (yet)
            return "unknown", None, err
        # the worker's own failure of a step leaves the link as it is; any other error after the link closed it
        if closed or (err and not err["text"].startswith("remote stage (worker)")):
            return "idle", err["at"] if err else None, err
        c = log["connect"]
        since = link["at"] if c and c["relinked"] else getattr(engine, "ready_at", None) or link["at"]
        return "connected", since, err
