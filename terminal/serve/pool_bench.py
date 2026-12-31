"""The real benchmark and the comparison (docs/REMOTE_STAGE.md, "Benchmarks").

A benchmark is a short, fixed set of requests (requests) that the server sends to its own engine on the path every
chat request takes after HTTP (Service.prepare, Service.run), so each is a served request like any other: it lands in
the server's history with the engine's times and feeds the measured lines of the layout it ran on (Pool.collect).  Its
five figures come from its own history rows, found by each request's id, with the page's arithmetic (pool.sums,
pool.seen).  Each prompt starts with a prefix that is new on every run, so nothing is read from a cache; thinking is
off, no conversation checkpoint is kept, and temperature 0 and neutral penalties are set on the request itself,
whatever the shared Chat settings say.  One request runs at most REQUEST_S, the whole benchmark at most RUN_S.

One row per benchmarked layout goes into ROWS_FILE beside the cluster file, the newest ROWS_KEPT kept.  A row never
feeds an estimate: it keeps what the estimate said, what was measured and the difference.  No prompt, answer, PC name
or address goes into a row: a PC is its id.

A comparison applies two to four layouts given in the request one after another, each through Apply (serve/
pool_apply.py) inside the benchmark's hold of the pool, and benchmarks each; the layout that serves is always one of
them and goes last, so its apply puts it back.  Every layout is put through Apply's refusals before anything runs.
BENCH_FILE beside the cluster file says, while a comparison runs, which layout served before it: a server that finds
it at its start says a comparison was cut off and touches nothing.

GET /pool/history lists the benchmark rows, a row for each layout the server's own served requests measured, and the
link tests.  GET /pool/share builds the result file of one benchmark row, for the user to save and post themselves:
every field from a fixed list, a PC by its place in the chain, and every string proved to hold nothing personal.
"""
from __future__ import annotations

import contextlib
import datetime
import json
import re
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

import pool_check
import stage_node
from serve import pool as pools
from serve import pool_apply
from serve.server_parts.engines import gpu_all_off, gpu_list

SHORT = {"story": "Write a short story about a lighthouse keeper.",
         "explain": "Explain how a refrigerator keeps food cold, step by step.",
         "code": "Write a Python class for an LRU cache with get and put, with type hints and a short test."}
QUESTIONS = ("Explain in a few sentences why the sky looks blue during the day and turns red at sunset.",
             "Give three practical tips for keeping houseplants healthy through a cold and dark winter.",
             "Describe how a bicycle gear system works and why riders change gears when climbing a hill.")
WARM_UP = "Reply with one word: ready."
LINE = "Log entry {0}: sensor {1} reported value {2} at checkpoint {3}."
NEEDLE = "NOTE: the vault passphrase is 'copper-lantern-4417'."
SAMPLING = {"temperature": 0, "repetition_penalty": 1, "frequency_penalty": 0, "presence_penalty": 0,
            "strata_checkpoint": False}
REQUEST_S, RUN_S = 300, 900
LONG_ROOM = 1024
ROWS_FILE, ROWS_KEPT = "bench.jsonl", 200
FIGURES = ("prose_tok_s", "code_tok_s", "first_token_s", "prompt_4k_s", "prompt_30k_s")
FAILED = "Request {n} of {total} failed: the server's log says why."
REQUEST_CAP = "Request {n} of {total} took longer than {request_s:g} s, so the benchmark stopped there."
RUN_CAP = "The benchmark took longer than {run_s:g} s, so it stopped at request {n} of {total}."
CANCELLED = "The benchmark was cancelled at request {n} of {total}."
THREE = "Measured on the whole chain only: no estimate can rest on it yet."
BENCH = 1
SAFE = re.compile(r"[A-Za-z0-9 ()._+-]{1,40}")
MODEL_NAME = re.compile(r"[A-Za-z0-9 ()._+-]{1,96}")
RELEASE = pool_check.RELEASE
IPV4 = re.compile(r"\d{1,3}(\.\d{1,3}){3}")
DRIVES = ("nvme", "sata", "hdd", "usb")
BAD_AT = "send ?at=AT, the time of a benchmark row"
NO_ROW = "no benchmark row has that time"
NO_BENCH = {"running": False, "kind": None, "pool": None, "step": None, "request": 0, "requests": 0, "layout": 0,
            "layouts": 0, "result": None, "line": None, "at": None}
SERVING_NOW = "Serving now"
MAX_LAYOUTS = 4
BENCH_FILE = "bench.json"
BAD_BENCH = ('send {} to benchmark the layout that serves, or {"layouts": [{"name", "pcs": [IDS], "cuts": [CUTS]}]} to '
             'compare 2 to 4 layouts of the serving model, each checked as a saved pool is, named once and none twice '
             '(the layout that serves is added when it is not among them)')
ONE_PC = "A layout of one PC alone is not benchmarked in this build."
NOT_LOADED = "The model is not loaded: send it a request, then run the benchmark."
SWITCHING = "The model is being switched."
IDLE = "No benchmark is running."
DONE_ONE = "The benchmark of {pool} ran."
BROKEN = "The benchmark stopped on an error: the server's log says why."
BROKEN_BACK = "The comparison stopped on an error: the server's log says why. {pool} serves again."
BROKEN_NOT_BACK = ("The comparison stopped on an error and {pool} could not be put back: the server's log says why. "
                   "{now} serves now.")
DONE_COMPARE = "The comparison ran: {pool} serves again."
CANCELLED_COMPARE = "The comparison was cancelled: {pool} serves again."
NOT_BACK = "{pool} could not be put back after the comparison: {line} {now} serves now."
NOT_RECORDED = "Nothing was run: bench.json could not be written beside the cluster file."
CUT_OFF = "A comparison was cut off when the server stopped, so the last layout it applied may still serve."
NOT_PUT_BACK = ("A comparison did not put back the layout that served before it, so the last layout it applied may "
                "still serve.")
CUT_FROM = (" The layout from before was {pool} on {pcs} (cut at {cuts}): to put it back, lay it out on the Map and "
            "apply it.")
REMOVED = "a removed PC"


def log(msg: str) -> None:
    """A line in the server's log."""
    print(f"[strata] pool bench: {msg}", flush=True)


def needle(tokens: int, stamp: int) -> str:
    """A haystack of about `tokens` tokens with a passphrase at half depth and the question, after the prefix
    `stamp`."""
    lines = [LINE.format(i, i % 17, (i * 31) % 997, i * 3) for i in range(int(tokens / 25))]
    lines.insert(len(lines) // 2, NEEDLE)
    return f"Batch {stamp}.\n" + "\n".join(lines) + "\n\nWhat is the vault passphrase? Reply with just the passphrase."


def requests(long: bool) -> list[tuple[str, int]]:
    """The benchmark's requests in order, as (prompt, max tokens): a warm-up, three prose, three code, three short
    questions, the 4K prompt and, when `long`, the 30K prompt.  Each prompt's prefix holds a number new on this run."""
    stamp = time.time_ns()
    texts = [(WARM_UP, 8), *((SHORT[k], 400) for k in ("story", "explain", "story")), *[(SHORT["code"], 500)] * 3,
             *((q, 200) for q in QUESTIONS)]
    asked = [(f"Request {stamp + i}. {text}", most) for i, (text, most) in enumerate(texts)]
    return asked + [(needle(4000, stamp + len(asked)), 32)] + ([(needle(30000, stamp + 99), 32)] if long else [])


def send(svc, text: str, most: int, cancel: threading.Event, code_ids: set | None = None) -> dict | None:
    """One request through the server's own path (Service.prepare, Service.run, as a chat route runs it after HTTP),
    waited for: its history row, found by the request's id, or None when it raised (the reason in the log), set no id
    or left no row.  Its id goes into `code_ids` (Pool.code_ids), when given, as soon as it runs, before its row."""
    try:
        ids, thinking, max_new = svc.prepare([{"role": "user", "content": text}], None, {"enable_thinking": False},
                                             most, cancel=cancel)
        for _ in svc.run(ids, thinking, None, max_new, dict(SAMPLING), cancel):
            if code_ids is not None:
                code_ids.add(getattr(cancel, "_strata_request_id", None))
    except Exception as e:
        log(f"a request failed: {e!r}")
        return None
    rid = getattr(cancel, "_strata_request_id", None)
    if rid is None:
        return None
    with svc.status_lock:
        return next((r for r in reversed(svc.history) if isinstance(r, dict) and r.get("id") == rid), None)


def measure(p, run, long: bool) -> dict:
    """The benchmark on the layout that serves now, waited for: the requests sent one at a time (send), each cut off
    after REQUEST_S and all of them after RUN_S, stopping at the first that does not finish ("failed", "capped" or
    "cancelled" when `run.cancel` is set).  GET /pool's "bench" follows each request.  Returns a row's part:
    "measured" (the five figures of the requests that finished, the warm-up left out; the 30K prompt None when it is
    not sent, and then named in "skipped"), "requests" ([answered, sent]), "wall_s", "result" ("ok" or one of the
    three) and "line".  The code requests are marked as such (Pool.code_ids) only for a model with
    Pool.mostly_one_row, which drafts too little to tell them from prose."""
    asked, t0, rows, sent = requests(long), time.monotonic(), [], 0
    result, line = "ok", None
    for n, (text, most) in enumerate(asked, 1):
        p.bench_state = {**p.bench_state, "step": "bench", "request": n, "requests": len(asked)}
        left = RUN_S - (time.monotonic() - t0)
        if run.cancel.is_set() or left <= 0:
            result, line = ("cancelled", CANCELLED) if run.cancel.is_set() else ("capped", RUN_CAP)
            break
        cancel = run.request = threading.Event()
        if run.cancel.is_set():
            cancel.set()
        timer = threading.Timer(min(REQUEST_S, left), cancel.set)
        timer.start()
        try:
            code = p.mostly_one_row() and text.endswith(SHORT["code"])
            got = send(p.svc, text, most, cancel, p.code_ids if code else None)
            sent += 1
        finally:
            timer.cancel()
            run.request = None
        if got and got.get("finish") in ("stop", "length") and not cancel.is_set():
            rows.append(got)
            continue
        result, line = ("cancelled", CANCELLED) if run.cancel.is_set() else \
            ("capped", REQUEST_CAP if REQUEST_S <= left else RUN_CAP) if cancel.is_set() else ("failed", FAILED)
        break
    seen = pools.seen(pools.sums(rows[1:], p.request_sizes(), p.code_ids)) if rows else dict.fromkeys(FIGURES)
    return {"measured": seen,
            "skipped": [] if long else ["prompt_30k_s"], "requests": [len(rows), sent],
            "wall_s": round(time.monotonic() - t0, 1), "result": result,
            "line": line and line.format(n=n, total=len(asked), request_s=REQUEST_S, run_s=RUN_S)}


def difference(est: dict | None, measured: dict) -> dict:
    """(measured - estimate) / estimate in %, per figure, to 0.1: 0 inside the estimate's range, else from its nearer
    end; None where either side is missing."""
    out = {}
    for f in FIGURES:
        rng, m = (est or {}).get(f), measured.get(f)
        if not isinstance(rng, list) or len(rng) != 2 or not all(pools.number(x) for x in rng) or m is None:
            out[f] = None
            continue
        end = rng[0] if m < rng[0] else rng[1] if m > rng[1] else None
        out[f] = 0.0 if end is None else round((m - end) / end * 100, 1) if end else None
    return out


def own_lines(p, g: dict, layout: dict) -> bool:
    """Whether every PC of `layout` has a figure from that very layout's own measured lines (Pool.figure_of), so an
    estimate of it rests on them."""
    now, current, exact = int(time.time()), p.current(g), {"pcs": layout["pcs"], "cuts": layout["cuts"]}
    found = [p.figure_of(pc, "worker" if i else "main", now, current, exact) for i, pc in enumerate(layout["pcs"])]
    return not p.blocked and all(fig and line.get("layout") == exact for fig, line, _ in found)


def links(p, g: dict, pcs: list) -> list[dict]:
    """The newest check.json entry of each neighbour pair of `pcs`, as {"a", "b", "kind", "ping_ms", "mbit"} (mbit a
    to b, then b to a)."""
    latest, now = {frozenset((e["a"], e["b"])): e for e in p.links(g)}, int(time.time())
    out = []
    for a, b in zip(pcs, pcs[1:]):
        e = latest.get(frozenset((a, b)))
        view = pools.link_view(e, None, now) if e else {"a": a, "b": b, "kind": None, "ping_ms": None,
                                                         "mbit": [None, None]}
        out.append({k: view[k] for k in ("a", "b", "kind", "ping_ms", "mbit")})
    return out


def long_ok(p, found: list[dict], here: str) -> bool:
    """Whether the 30K prompt is sent: every neighbour link was a LAN when tested and is one now where this PC `here`
    sees its kind (Pool.kind_now), and the engine's context holds it."""
    return all(e["kind"] == "lan" and p.kind_now(e, here) in ("lan", None) for e in found) \
        and p.svc.reported_ctx() >= p.request_sizes()["30k"] + LONG_ROOM


def unnamed(g: dict, line: str | None) -> str | None:
    """`line` with every PC's name (in `g`, Pool.gather's) replaced by its id where it stands whole (no letter or digit
    on either side), the longest name first."""
    ids = {name: pid for pid, name, _, _ in g["pcs"]}
    pattern = "|".join(re.escape(name) for name in sorted(ids, key=len, reverse=True))
    return re.sub(rf"(?<!\w)(?:{pattern})(?!\w)", lambda m: ids[m.group()], line) if line else line


def named(g: dict, line: str | None) -> str | None:
    """`line` with every PC's id replaced by its name in `g` now, REMOVED for an id it no longer holds."""
    names = {pid: name for pid, name, _, _ in g["pcs"]}
    return re.sub(r"(?<!\w)[0-9a-f]{16}(?!\w)", lambda m: names.get(m.group(), REMOVED), line) \
        if isinstance(line, str) else line


def made(p, g: dict, name: str, layout: dict, est: dict | None, own: bool, run_at: int, part: dict,
         found: list[dict]) -> dict:
    """One row of ROWS_FILE: the layout `name` benchmarked (or not: `part` then holds no figures), with the estimate
    `est` taken before the run, whether it rested on that layout's own lines, and `found` (links).  A PC that its line
    names is kept by its id (unnamed).  "settings" is the measured lines' key (Pool.key) with STRATA_REMOTE_ROWS in
    any form mixed in when the engine has it, since the key leaves an apply's rows out and rows measured on other row
    formats must not share it.  "main_gpus" are the cards this PC's engine runs on, numbered as nvidia-smi
    numbers them (the run config's "gpu" or "gpu_roles"), [] when every card is off, null when it names none; "cards"
    those each PC of the layout ran on (Pool.card_sets, what runs), by id, and "expert_card" the main PC's that only
    held experts, left out when none did.  "diff"
    is left out when the estimate took a PC's figure from another PC with its GPU (SAME_GPU)."""
    three = len(layout["pcs"]) > 2
    measured = part.get("measured") or dict.fromkeys(FIGURES)
    main = p.key(layout["pcs"][0], "main")
    key = main["engine"]
    rows = {k: v for k, v in p.spawn()[2].items() if k.startswith("STRATA_REMOTE_ROWS")}
    return {"v": 1, "at": int(time.time()), "run": run_at, "pool": name,
            "model": {"name": p.svc.model, "layers": p.facts.get("layers"), "bytes": p.bytes or None},
            "engine": stage_node.release(),
            "settings": pools.settings([], {"STRATA_KEY": key, **rows}) if rows else key,
            "main_gpus": [] if gpu_all_off(p.config) else gpu_list(p.config) or None,
            "layout": {"pcs": layout["pcs"], "cuts": layout["cuts"]}, "links": found, "estimate": est,
            "cards": {pid: p.card_sets.get(pid) for pid in layout["pcs"]},
            **({"expert_card": main["expert_card"]} if "expert_card" in main else {}),
            "own_lines": own, "measured": measured, "skipped": part.get("skipped", []),
            "diff": dict.fromkeys(FIGURES) if three or pools.SAME_GPU in (est or {}).get("assumed", [])
            else difference(est, measured),
            "requests": part.get("requests", [0, 0]), "wall_s": part.get("wall_s", 0.0), "result": part["result"],
            "line": unnamed(g, part.get("line")) or (THREE if three and part["result"] == "ok" else None)}


def save(p, row: dict) -> None:
    """`row` added to ROWS_FILE, written whole, the newest ROWS_KEPT kept; a write that fails is said in the log.  A
    row with figures is left out, which the log says once, while the engine runs weaker than its spawn
    (StrataEngine.cautious), which the row's "settings" are made from."""
    engine = p.svc.engine
    weaker = getattr(engine, "cautious", None)
    if weaker and weaker[0] is engine.spawn and any(v is not None for v in row["measured"].values()):
        p.say(f"the engine (start {getattr(engine, 'gen', None)}) runs with weaker settings after it ended by itself, "
              "so its benchmark is not kept until the next apply")
        return
    try:
        pools.write_lines(p.file.parent / ROWS_FILE, [row], keep=ROWS_KEPT)
    except OSError as e:
        log(f"{ROWS_FILE} cannot be written: {e}")


def rows(p) -> list[dict]:
    """ROWS_FILE's rows, oldest first: each line an object of version 1 with a whole-number "at"; any other is
    skipped."""
    try:
        text = (p.file.parent / ROWS_FILE).read_text(encoding="utf-8")
    except OSError:
        return []
    out = []
    for raw in text.splitlines():
        with contextlib.suppress(ValueError):
            row = json.loads(raw)
            if isinstance(row, dict) and row.get("v") == 1 and type(row.get("at")) is int:
                out.append(row)
    return out


@contextlib.contextmanager
def alone(p):
    """The pool's look at its PCs held off while the caller gathers or estimates (p.busy, waiting while one runs).
    The next GET /pool looks again, so its estimates use what the caller gathered."""
    while True:
        with p.lock:
            if not p.busy:
                p.busy = True
                break
        time.sleep(0.1)
    try:
        yield
    finally:
        with p.lock:
            p.busy, p.asked_at = False, 0.0


def estimates(p, g: dict, layouts: list[dict]) -> list[tuple[dict | None, bool]]:
    """What the server served so far gathered (Pool.collect), then each layout's estimate as GET /pool and POST
    /pool/estimate have it (Pool.what_if_rows, holding p.estimating as POST /pool/estimate does) and whether it rests
    on that layout's own lines: (estimate, own) in order, the estimate None without the model's facts or when it fails
    (said in the log)."""
    with alone(p):
        try:
            p.collect(g)
        except Exception as e:
            log(f"what the pool measured could not be gathered: {e!r}")
        try:
            with p.estimating:
                status, body = p.what_if_rows(g, {}, [], [{"pcs": x["pcs"], "cuts": x["cuts"], "path": "chain"}
                                                          for x in layouts]) if p.facts else (404, None)
        except Exception as e:
            log(f"the estimates failed: {e!r}")
            status, body = 500, None
        return [(body["estimates"][i] if status == 200 else None, own_lines(p, g, x)) for i, x in enumerate(layouts)]


def collected(p) -> None:
    """What the benchmark's requests measured gathered into the results file (Pool.collect), before the next apply
    starts a new engine run."""
    with alone(p):
        try:
            g = p.gather()
            if g:
                p.collect(g)
        except Exception as e:
            log(f"what the benchmark measured could not be gathered: {e!r}")


class Run:
    """A benchmark that runs: the pool's busy token it holds, its cancel, the request that runs now (its cancel
    event), when it started, and the cards it holds a pending default to (held)."""

    def __init__(self, token: dict):
        self.token, self.cancel, self.request, self.started = token, threading.Event(), None, time.time()
        self.local, self.held = False, {}


def held(g: dict) -> dict[str, list]:
    """The cards each PC of the serving layout runs (g["runs"]) while its default is not applied yet (its entry's or
    the "main" block's "cards" another set, "picked" false: Pool.defaults), by id: a comparison or a fastest test
    loads those PCs on them, so a pending default moves only on an Apply or as a test's card trial."""
    out = {}
    for pid, _, spec, _ in g["pcs"]:
        entry, ran = g["main"] if spec is None else spec, (g.get("runs") or {}).get(pid, (None,))[0]
        if ran is not None and entry.get("picked") is False and set(entry.get("cards") or ran) != set(ran):
            out[pid] = ran
    return out


def mine(run: Run, x: dict) -> dict | None:
    """The cards of run.held for the PCs of the layout `x`, as apply's `cards`; None without any."""
    return {pid: c for pid, c in run.held.items() if pid in x["pcs"]} or None


def refused(kind: str, line: str) -> tuple[int, dict]:
    """A 409 of the type `kind` with its fixed line."""
    return 409, {"error": {"type": kind, "message": line}}


def asked(p, req, g: dict) -> tuple[int, dict] | list[dict]:
    """The layouts a POST /pool/bench body asks for, in the order they run, each {"name", "pcs", "cuts"}, or the
    answer that refuses the body.  {} is the layout that serves, named as the saved pool equal to it, else SERVING_NOW.
    {"layouts": [...]} is a comparison of 2 to MAX_LAYOUTS layouts, each checked as POST /pool/layout checks a pool
    of the serving model (pool.layout_body), named once and none twice; the one that serves goes last, and is added
    (named as above) when it is not among them, so one other layout alone is a comparison too.  400 BAD_BENCH for
    another body, 409 "layout_stale" for a layout that no longer fits the server, 409 ONE_PC for a layout of one PC."""
    serving, bad = g["serving"], (400, {"error": {"message": BAD_BENCH}})
    now = {"name": next((x["name"] for x in g["pools"] if p.applied(x, g)), SERVING_NOW), "pcs": serving["pcs"],
           "cuts": serving["cuts"]}
    if req == {}:
        layouts = [now]
    else:
        given = req.get("layouts") if isinstance(req, dict) and list(req) == ["layouts"] else None
        if not isinstance(given, list) or not 1 <= len(given) <= MAX_LAYOUTS \
                or not all(isinstance(x, dict) and set(x) == {"name", "pcs", "cuts"} for x in given):
            return bad
        layouts = []
        for x in given:
            status, saved = pools.layout_body({"v": 1, "pools": [{**x, "model": p.svc.model, "path": "chain"}]}, g,
                                              p.svc.model, p.facts.get("layers"))
            if status == 409:
                return refused("layout_stale", pools.STALE)
            if saved is None:
                return bad
            layouts.append({k: saved["pools"][0][k] for k in ("name", "pcs", "cuts")})
        kept = next((x for x in layouts if p.applied({**x, "model": p.svc.model, "path": "chain"}, g)), None)
        layouts = [x for x in layouts if x is not kept] + [kept or now]
        if not 2 <= len(layouts) <= MAX_LAYOUTS or len({x["name"] for x in layouts}) < len(layouts) \
                or len({json.dumps([x["pcs"], x["cuts"]]) for x in layouts}) < len(layouts):
            return bad
    if any(len(x["pcs"]) < 2 for x in layouts):
        return refused("bench_refused", ONE_PC)
    return layouts


def checked(p, g: dict, layouts: list[dict], local: bool = False) -> tuple[int, dict] | None:
    """Apply's refusals (pool_apply.refusal) asked of every layout of a comparison before anything runs, the last (the
    one that serves, put back at the end) without "already serving": the first that refuses answers 409
    "apply_refused" with the layout's name and its line.  Started by a PC that may manage the pool (`local`), a layout
    before it may have handed out certificates already, so a later layout's line loses its "Nothing was changed."."""
    for i, x in enumerate(layouts):
        try:
            line, _ = pool_apply.refusal(p, g, {**x, "model": p.svc.model, "path": "chain"},
                                         serves_ok=i == len(layouts) - 1, local=local)
        except Exception as e:
            log(f"the checks stopped: {e!r}")
            line = pool_apply.CHECKS_BROKEN
        if line:
            line = line.removesuffix(" Nothing was changed.") if i and local else line
            return refused("apply_refused", f"{x['name']}: {line}")
    return None


def flagged(p, one: bool) -> tuple[int, dict] | None:
    """svc.applying set to the benchmark's words (pool.BENCH_WORDS) in the lock a request counts itself under, or the
    409 that refuses it: the server shutting down, a model switch, a request reserved, running or queued (refused, not
    waited for), or for one benchmark an engine that is not loaded (under the flag its requests could not start it)."""
    svc, loaded = p.svc, p.svc.loaded()
    with svc.status_lock:
        if svc.draining:
            return refused("bench_refused", pool_apply.DRAINING)
        if svc.switching:
            return refused("switching", SWITCHING)
        if svc.admission_reserved or svc.status.get("busy") or svc.status.get("queued"):
            return refused("request_running", pools.SERVING)
        if one and not loaded:
            return refused("bench_refused", NOT_LOADED)
        svc.applying = pools.BENCH_WORDS
    return None


def start(p, req, local: bool = False) -> tuple[int, dict]:
    """POST /pool/bench: (status, body).  202 {"ok": true} once the run holds the pool (Pool.occupy: "bench", or
    "compare" for a comparison) and the flag (flagged), a comparison's layouts passed Apply's refusals (checked) and
    its BENCH_FILE is written; it runs on a thread of its own (GET /pool's "bench" follows it).  Else 404 without pool
    data, asked's refusals, the pool's busy answer, "settings_saving" during a Settings save, checked's or flagged's
    refusals, or 500 NOT_RECORDED.  Before it the agents are only asked: nothing is started, applied or written but
    the chain neighbours' certificates a member lacks (see pool_apply.refusal); a BENCH_FILE a cut-off comparison left
    is removed then."""
    g = p.gather()
    if g is None:
        return 404, {"error": {"message": "no pool data"}}
    layouts = asked(p, req, g)
    if isinstance(layouts, tuple):
        return layouts
    many = len(layouts) > 1
    token = p.occupy("compare" if many else "bench")
    if token is None:
        return p.busy_answer()
    if not p.svc.config_lock.acquire(blocking=False):
        answer = refused("settings_saving", pool_apply.SAVING)
    else:
        try:
            answer = (checked(p, g, [{**x, "cards": held(g)} for x in layouts], local) if many else None) or \
                flagged(p, not many)
        finally:
            p.svc.config_lock.release()
    if answer:
        p.free(token)
        return answer
    run, path = Run(token), p.file.parent / BENCH_FILE
    run.local, run.held = local, held(g)
    try:
        path.unlink(missing_ok=True)
        if many:
            pool_check.write_results(path, {"v": 1, "from": layouts[-1], "layouts": [x["name"] for x in layouts],
                                            "at": int(run.started)})
    except OSError as e:
        log(f"{BENCH_FILE} cannot be written: {e}")
        released(p, run)
        return 500, {"error": {"message": NOT_RECORDED}}
    p.bench_run = run
    p.bench_state = {**NO_BENCH, "running": True, "kind": "compare" if many else "one", "pool": layouts[0]["name"],
                     "layout": 1, "layouts": len(layouts)}
    threading.Thread(target=compare if many else one, args=(p, run, layouts if many else layouts[0]), daemon=True,
                     name="pool-bench").start()
    return 202, {"ok": True}


def one(p, run: Run, x: dict) -> None:
    """One benchmark of the layout that serves, `x`: the estimate taken first (estimates), the requests (measure),
    what they measured gathered (collected), its row saved, then the flag cleared and the pool freed."""
    try:
        g = p.gather()
        (est, own), found = estimates(p, g, [x])[0], links(p, g, x["pcs"])
        part = measure(p, run, long_ok(p, found, g["here"]))
        collected(p)
        row = made(p, g, x["name"], x, est, own, int(run.started), part, found)
        save(p, row)
        ended(p, row["result"], part["line"] or row["line"] or DONE_ONE.format(pool=x["name"]))
    except Exception as e:
        log(f"the benchmark stopped: {e!r}")
        ended(p, "failed", BROKEN)
    finally:
        released(p, run)


def compare(p, run: Run, layouts: list[dict]) -> None:
    """A comparison of `layouts` (the one that served last), waited for: every estimate taken first (estimates); then
    for each layout its apply (pool_apply.apply inside the run's hold, the layout as given) and, when it serves, its
    benchmark (measure), what it measured gathered (collected) and its row.  A layout refused at its turn, or that ends
    "unchanged" or "back", gets a row that says so ("refused", "did not start") and the comparison goes on; "down"
    stops it at once with Apply's line; a server that shuts down cuts it off (BENCH_FILE kept).  A cancel stops it
    after the step that runs, then the layout that served is applied again (restored).  When that last apply does not
    end "applied", the result says what serves now.  An error nothing else catches while another layout serves puts
    the one that served back the same way and ends "failed" (BROKEN_BACK), or as restored says, or "not restored"
    (BROKEN_NOT_BACK) when that restore raises.  BENCH_FILE is removed at the end once the layout that served serves
    again (or no other layout was applied), and kept otherwise."""
    kept, serves, last = layouts[-1], layouts[-1]["name"], len(layouts) - 1
    try:
        found = estimates(p, p.gather(), layouts)
        for i, x in enumerate(layouts):
            if run.cancel.is_set():
                break
            p.bench_state = {**p.bench_state, "step": "apply", "pool": x["name"], "layout": i + 1, "request": 0,
                             "requests": 0}
            result, line = pool_apply.apply(p, x["name"], x["pcs"], x["cuts"], inside=run.token, own=True,
                                            local=run.local, cards=mine(run, x))
            if line == pool_apply.DRAINING:
                return ended(p, "cut off", CUT_OFF)
            g = p.gather()
            if result != "applied" and line != pool_apply.SERVES:
                part = {"result": "refused" if result == "unchanged" else "did not start", "line": line}
                save(p, made(p, g, x["name"], x, *found[i], int(run.started), part, links(p, g, x["pcs"])))
                if result == "down":
                    return ended(p, "down", line)
                if i == last:
                    return ended(p, "not restored", NOT_BACK.format(
                        pool=kept["name"], line=line.replace(pool_apply.OLD_SERVES, ""), now=serves))
                continue
            serves = x["name"]
            near = links(p, g, x["pcs"])
            part = measure(p, run, long_ok(p, near, g["here"]))
            collected(p)
            save(p, made(p, g, x["name"], x, *found[i], int(run.started), part, near))
        if serves != kept["name"]:
            if not restored(p, run, kept, serves):
                return
            serves = kept["name"]
        stopped = run.cancel.is_set()
        ended(p, "cancelled" if stopped else "ok",
              (CANCELLED_COMPARE if stopped else DONE_COMPARE).format(pool=kept["name"]))
    except Exception as e:
        log(f"the comparison stopped: {e!r}")
        if serves == kept["name"]:
            ended(p, "failed", BROKEN)
        else:
            try:
                if restored(p, run, kept, serves):
                    serves = kept["name"]
                    ended(p, "failed", BROKEN_BACK.format(pool=kept["name"]))
            except Exception as e:
                log(f"the restore stopped: {e!r}")
                ended(p, "not restored", BROKEN_NOT_BACK.format(pool=kept["name"], now=serves))
    finally:
        if p.bench_state["result"] != "cut off" and serves == kept["name"]:
            try:
                (p.file.parent / BENCH_FILE).unlink(missing_ok=True)
            except OSError as e:
                log(f"{BENCH_FILE} cannot be removed: {e}")
        released(p, run)


def restored(p, run: Run, kept: dict, serves: str) -> bool:
    """The layout that served before the comparison, `kept`, applied again while the layout `serves` serves: True once
    it serves, else False with the end said: "cut off" while the server shuts down, "down" with Apply's line, or "not
    restored" (NOT_BACK, naming `serves`)."""
    p.bench_state = {**p.bench_state, "step": "restore", "pool": kept["name"], "request": 0, "requests": 0}
    result, line = pool_apply.apply(p, kept["name"], kept["pcs"], kept["cuts"], inside=run.token, own=True,
                                    local=run.local, cards=mine(run, kept))
    if line == pool_apply.DRAINING:
        ended(p, "cut off", CUT_OFF)
    elif result == "down":
        ended(p, "down", line)
    elif result != "applied" and line != pool_apply.SERVES:
        ended(p, "not restored", NOT_BACK.format(pool=kept["name"], line=line.replace(pool_apply.OLD_SERVES, ""),
                                                 now=serves))
    else:
        return True
    return False


def cut_off(p) -> dict:
    """GET /pool's "bench" at the server's start: a BENCH_FILE beside the cluster file means a comparison was cut off
    when the server stopped or did not put back the layout that served before it, which its line says (NOT_PUT_BACK,
    and CUT_FROM with that layout, its PCs named as the cluster file names them, when both files can be read), as one
    line of the log does.  Nothing is applied and no other file is changed: what serves is what the run config holds.
    When that is the layout from before (its PCs and cuts), it was put back since: nothing is said and the file is
    removed."""
    path = p.file.parent / BENCH_FILE
    words = left_from(p, path)
    if words is None:
        return dict(NO_BENCH)
    line = NOT_PUT_BACK + words
    log(f"{path} was left by a comparison: {line} Nothing was changed.")
    return {**NO_BENCH, "kind": "compare", "result": "cut off", "line": line, "at": int(time.time())}


def left_from(p, path: Path, one: str = "") -> str | None:
    """What the record of a run at `path` (BENCH_FILE, or the fastest setup's) says at the server's start of the layout
    it names as "from": None without a record, or when that layout is the one the run config serves, on the main PC
    cards its "cards" name when it has them (the record is then removed); else the words that name it, CUT_FROM with
    its PCs as the cluster file names them now (`one` with its name for a layout of one PC), or "" when the record or
    the cluster file cannot be read."""
    if not path.exists():
        return None
    try:
        was = json.loads(path.read_text(encoding="utf-8"))["from"]
        now = pools.serving_layout([*was["pcs"][:1], *(m.lower() for m in p.config.get("pool_members") or [])],
                                   p.spawn()[1], p.cuts)
        mine = pools.engine_cards(gpu_list(p.config), p.config.get("args") or [], p.config)
        cards = (was.get("cards") or {}).get(was["pcs"][0])
        same = not mine or not cards or set(mine) == set(cards)
        if [now["pcs"], now["cuts"]] == [was["pcs"], was["cuts"]] and same:
            path.unlink()
            return None
        if len(was["pcs"]) < 2:
            return one.format(pool=str(was["name"]))
        nodes = enumerate(json.loads(p.file.read_text(encoding="utf-8")).get("nodes") or [], 1)
        names = {str(n.get("fingerprint") or "").lower()[:16]: pool_check.pc_name(n, i) for i, n in nodes
                 if isinstance(n, dict)}
        pcs = [pool_check.MAIN, *(names.get(x, REMOVED) for x in was["pcs"][1:])]
        return CUT_FROM.format(pool=str(was["name"]), pcs=", ".join(pcs),
                               cuts=", ".join(str(int(c)) for c in was["cuts"]))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return ""


def ended(p, result: str, line: str) -> None:
    """The run's end in GET /pool's "bench" and the server's log."""
    p.bench_state = {**p.bench_state, "running": False, "step": None, "result": result, "line": line,
                     "at": int(time.time())}
    log(line)


def released(p, run: Run) -> None:
    """The flag cleared and the pool freed."""
    with p.svc.status_lock:
        p.svc.applying = None
    p.bench_run = None
    p.free(run.token)


def cancel(p) -> tuple[int, dict]:
    """POST /pool/bench/cancel: the request that runs is cancelled at once, an apply that runs is never cut (the run
    stops after it).  200 {"ok": true}, or 409 "bench_idle" when no benchmark runs."""
    run = p.bench_run
    if run is None:
        return refused("bench_idle", IDLE)
    run.cancel.set()
    request = run.request
    if request is not None:
        request.set()
    return 200, {"ok": True}


def shown(p) -> dict:
    """GET /pool's "bench": the run's state, with the seconds since it started while it runs."""
    run, s = p.bench_run, p.bench_state
    return {**s, "seconds": int(time.time() - run.started) if run and s["running"] else None}


def history(p) -> tuple[int, dict]:
    """GET /pool/history: (status, body), {"v": 1, "rows": [...]} newest first.  Each row of ROWS_FILE as "type":
    "bench", "old" when it is older than 7 days or of another release; for each layout and key of the main's lines in
    the results file whose figures still count (pool.gathered), one "served" row {"at", "model", "layout", "measured"}
    (as pools[].measured reads them, nothing new kept); each link test of check.json as "link" (GET /pool's link,
    with its "at").  A bench row's line names its PCs as the cluster file names them now (named).  404 without pool
    data."""
    g = p.gather()
    if g is None:
        return 404, {"error": {"message": "no pool data"}}
    now, release, current, ids = int(time.time()), stage_node.release(), p.current(g), {x[0] for x in g["pcs"]}
    out = [{**r, "type": "bench", "old": bool(pool_check.stale(r, now)) or r.get("engine") != release,
            "line": named(g, r.get("line"))} for r in rows(p)]
    lines, done = pools.read_lines(p.file.parent / pools.RESULTS), set()
    for line in reversed(lines):
        key, layout = line["key"], line.get("layout")
        mark = json.dumps([key, layout], sort_keys=True)
        if key.get("role") != "main" or mark in done:
            continue
        done.add(mark)
        got, _ = pools.gathered(lines, key, now, current.get(key.get("pc")), layout)
        if got:
            out.append({"type": "served", "at": got["at"], "model": key.get("model"), "layout": layout,
                        "measured": pools.seen(got["sums"])})
    out += [{"type": "link", **pools.link_view(e, p.kind_now(e, g["here"]), now), "at": e.get("at")}
            for e in g["results"]["links"] if e.get("a") in ids and e.get("b") in ids]
    return 200, {"v": 1, "rows": sorted(out, key=lambda r: r["at"] if type(r.get("at")) is int else 0, reverse=True)}


def share(p, at) -> tuple[int, dict]:
    """GET /pool/share?at=AT: (status, body), the result file of the benchmark row whose "at" is AT (result_file),
    the newest that holds figures when two have it, else the newest.  Each PC's facts are taken as GET /pool takes
    them: read now when it answered, else as check.json saved them.  400 BAD_AT, 404 without pool data or such a
    row."""
    g = p.gather()
    if g is None:
        return 404, {"error": {"message": "no pool data"}}
    if not isinstance(at, str) or not at.isdigit():
        return 400, {"error": {"message": BAD_AT}}
    same = [r for r in reversed(rows(p)) if r["at"] == int(at)]
    row = next((r for r in same if any(pools.number(x) for x in (r.get("measured") or {}).values())),
               same[0] if same else None)
    if row is None:
        return 404, {"error": {"message": NO_ROW}}
    facts = {**g["results"]["pcs"], **{pid: {"info": info} for pid, info in dict(p.live).items() if info}}
    return 200, result_file(row, facts, secrets(g), p.svc.api_key)


def secrets(g: dict) -> list[str]:
    """What the result file must never hold beyond what the redactor knows: every PC's id, fingerprint, name, host and
    agent address (and its host), and every saved pool's name."""
    out = []
    for pid, name, spec, _ in g["pcs"]:
        spec = spec if isinstance(spec, dict) else g["main"] if isinstance(g.get("main"), dict) else {}
        agent = str(spec.get("agent") or "")
        out += [pid, name, str(spec.get("fingerprint") or ""), str(spec.get("host") or ""), agent,
                urlsplit(agent).hostname or "" if "://" in agent else ""]
    return [x for x in out + [str(x.get("name") or "") for x in g["pools"]] if x]


def rate(x) -> float | None:
    """A rate to two significant figures, so an exact figure does not link two posts of one PC; None for anything but
    a number above 0."""
    return float(f"{x:.2g}") if pools.number(x) and x > 0 else None


def gpu(name) -> str:
    """A GPU's name without the vendor's words (as pool.gpu_name drops them, the case kept), or "unknown" when what is
    left is not 1 to 40 letters, digits, spaces and ()._+-."""
    kept = " ".join(w for w in str(name or "").split() if w.lower() not in ("nvidia", "geforce"))
    return kept if SAFE.fullmatch(kept) else "unknown"


def result_file(row: dict, facts: dict, extra: list[str], key) -> dict:
    """The result file of one benchmark row, every field from a fixed list: the UTC date, the release, the model's
    name (its file name's last part without .gguf and a shard's "-00001-of-00004"), layers and bytes, each PC by its
    place in the chain with its layers, GPUs (the head's only those of the row's "main_gpus" when it names them), RAM
    (to the GiB) and drive from `facts` (check.json's "pcs" shape; no CPU, no name, no id), each neighbour link
    (kind, ping, rates to two figures), the estimate taken before the run, the five measured figures and the
    differences.  A figure the row's "skipped" names (the 30K prompt over a link that is not a LAN, or past the
    context) is named in "left_out" as "measured.FIGURE".  A name that is not plain text is left out (the model's) or
    reads "unknown" (a GPU's).  Then every string is proved: bench_redaction.redactor, given `extra` (secrets) and
    the API key `key`, must change nothing, and no string but the release may hold a dotted IPv4 form, none "/",
    "\\", "@" or ":".  A field the proof refuses, or a name left out, is null and named in "left_out"."""
    import bench_redaction
    left, model = [], row.get("model") if isinstance(row.get("model"), dict) else {}
    pcs, cuts = row["layout"]["pcs"], row["layout"]["cuts"]
    layers = model.get("layers") if type(model.get("layers")) is int else None
    name = re.split(r"[\\/]", str(model.get("name") or ""))[-1]
    name = re.sub(r"(-\d{5}-of-\d{5})?(\.gguf)?$", "", name, flags=re.IGNORECASE)
    ends = [*cuts, layers]

    def number(x, low: float = 0.0):
        return x if pools.number(x, low) else None

    def drive(info: dict) -> dict:
        d = pools.drive_view(info.get("drive")) or {}
        return {"kind": d.get("kind") if d.get("kind") in DRIVES else None,
                "pcie_gen": d.get("pcie_gen") if type(d.get("pcie_gen")) is int and 1 <= d["pcie_gen"] <= 6 else None,
                "read_mb_s": rate(d.get("read_mb_s"))}

    layout = []
    for i, pid in enumerate(pcs):
        info = (facts.get(pid) or {}).get("info") or {}
        cards = info.get("gpus") if isinstance(info.get("gpus"), list) else []
        used = row.get("main_gpus") if i == 0 and isinstance(row.get("main_gpus"), list) else None
        cards = cards if used is None else [c for n, c in enumerate(cards) if n in used]
        layout.append({"pc": i + 1, "role": "head" if i == 0 else "worker",
                       "layers": [([0, *cuts])[i], ends[i] - 1 if type(ends[i]) is int else None],
                       "gpus": [{"name": gpu(c.get("name")), "vram_mib": int(c["vram_mib"]) if number(
                           c.get("vram_mib")) else None} for c in cards if isinstance(c, dict)],
                       "ram_mib": round(info["ram_mib"] / 1024) * 1024 if number(info.get("ram_mib")) else None,
                       "drive": drive(info)})
    links = []
    for i, e in enumerate(row.get("links") or []):
        mbit = e.get("mbit") if isinstance(e.get("mbit"), list) and len(e["mbit"]) == 2 else [None, None]
        links.append({"between": [i + 1, i + 2], "kind": e.get("kind") if e.get("kind") in pools.KINDS else None,
                      "ping_ms": round(e["ping_ms"], 1) if number(e.get("ping_ms")) else None,
                      "mbit": [rate(x) for x in (mbit if e.get("a") == pcs[i] else mbit[::-1])]})
    est = row.get("estimate") if isinstance(row.get("estimate"), dict) else {}
    out = {"strata_net_result": 1, "bench": BENCH,
           "date": datetime.datetime.fromtimestamp(row["at"], datetime.timezone.utc).date().isoformat(),
           "engine": row.get("engine") if RELEASE.fullmatch(str(row.get("engine") or "")) else None,
           "model": {"name": name if MODEL_NAME.fullmatch(name) else None, "layers": layers,
                     "bytes": model.get("bytes") if type(model.get("bytes")) is int else None},
           "layout": layout, "links": links,
           "estimated": {f: [round(x, 2) for x in est[f]] if isinstance(est.get(f), list) and len(est[f]) == 2
                         and all(pools.number(x) for x in est[f]) else None for f in FIGURES},
           "measured": {f: number((row.get("measured") or {}).get(f)) for f in FIGURES},
           "difference_pct": {f: number((row.get("diff") or {}).get(f), -1e12) for f in FIGURES}}
    left += [f"measured.{f}" for f in row.get("skipped") or [] if f in FIGURES]
    left += [k for k, v in (("engine", out["engine"] if row.get("engine") else ""),
                            ("model.name", out["model"]["name"] if name else "")) if v is None]
    red = bench_redaction.redactor(extra, key)

    def proved(x, path: str):
        if isinstance(x, dict):
            return {k: proved(v, f"{path}.{k}" if path else k) for k, v in x.items()}
        if isinstance(x, list):
            return [proved(v, f"{path}.{i}") for i, v in enumerate(x)]
        if isinstance(x, str) and (red(x) != x or any(c in x for c in "/\\@:")
                                   or path != "engine" and IPV4.search(x)):
            left.append(path)
            return None
        return x

    return {**proved(out, ""), "left_out": left}
