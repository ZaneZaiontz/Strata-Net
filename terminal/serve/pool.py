"""The Pools page's data, GET /pool (docs/REMOTE_STAGE.md, "The Pools page").

The run config's "pool" names the cluster file (tools/stage_tune.py's).  Its PCs are this PC and every node with a
"fingerprint"; their links come from check.json beside it (tools/pool_check.py) and the pools from pools.json beside
it, or one pool that mirrors what is serving, with the PCs that serve nothing on standby, while there is none.  Each
PC's facts come from its node agent's /info (this PC's are read here), asked on threads of their own at most every
stages.AGENT_EVERY_S, while the page asks or a layout with other PCs serves (Pool.watched), so a slow or dead agent is
never on a request's path.  The first request after a start, and one while a look with news runs (Pool.news), waits up
to FIRST_WAIT_S for the answers.  The estimates (tools/pool_estimate.py) are made on that thread as well, and only
again when what they rest on changed.  Nothing in the answer names an address, a
host, a path or an error's text: a PC is its id and its name.

What the serving two-PC chain measured is gathered on that thread too: the requests the server noted and the main
engine's timing lines (serve/stages.py, MainLog.take) are summed into two lines of RESULTS beside check.json, one per
PC and role, and each PC's figure for the estimates is read back from those lines (Pool.collect, gathered, figure).
A request counts with REQUEST_WINDOWS decode windows or more; a row model and a kind's counts need MODEL_WINDOWS; a
reader adds a key's newest lines until they hold KEEP_WINDOWS.  first_token_s, prompt_4k_s and prompt_30k_s are read
from prompts within NEAR of their size (first_token_s without pictures), and a chunk at DEEP or later sets
"long_prompts".

POST /pool/check runs tools/pool_check.py's check of the pairs it asks for on a thread of its own, one check at a time,
and GET /pool's "check" shows its rounds.

POST /pool/estimate (Pool.what_if) answers what-if rows of the serving model: layouts of real PCs and made-up ones,
on links measured or typed in, each estimated by pool_estimate.estimate from inputs in the shapes the real pool has.
It runs on the request's own thread, one call at a time, and writes nothing.

POST /pool/layout (Pool.save_layout) saves the page's layout as pools.json, whole.  A saved pool that is not the
serving layout is a draft: it changes nothing that serves.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import re
import shlex
import ssl
import statistics
import subprocess
import sys
import threading
import time
import types
import urllib.parse
from pathlib import Path

import pool_check
import pool_estimate
import pool_members
import stage_node
import stage_ship
import stage_tune
from pool_estimate import per_layer
from serve import health, members, nemochonk_kind, oomd_pacer, stages
from serve.server_parts.engines import gpu_list
from strata_control import speed_switches, vram_fit

FIRST_WAIT_S = 2.0
LINK_HEAD = 1 << 20
LIVES_EVERY_S = 5.0
LOOK_KEPT_S = 3 * stages.AGENT_EVERY_S
NO_CHECK = {"running": False, "round": 0, "rounds": 0, "error": None, "failed": 0, "pairs": 0}
BAD_CHECK = 'send {}, {"pcs": [IDS]} or {"pair": [A, B]}, every id an approved PC of the pool'
RUNNING = "A check is already running."
SERVING = "A request is being served. Try again in a moment."
NO_KEYS = "this PC's key folder cannot be read"
STOPPED = "the check stopped"
RESULTS = "results.jsonl"
REQUEST_WINDOWS = 32
MODEL_WINDOWS = 200
KEEP_WINDOWS = 5000
LINES_MAX, LINES_KEPT = 1000, 500
CODE = sum(c["window_tokens"] for c in pool_estimate.REFERENCE_COUNTS.values()) / 2
NEAR = 0.10
DEEP = stages.MainLog.DEEP
SERVER_ADDED = ("--draft-costs", "--draft-costs-key", "--conversation-cache-min-tokens")
LAYOUT = ("--layer-split", "--split-device", "--remote-stage")
TWO_CARDS = ("--peer-device", "--gpus", "--gpu-ids")
NEW_ID = re.compile(r"[A-Za-z0-9._-]{1,32}")
KINDS = ("lan", "direct", "relayed")
RAM_KEEP_MIB = 6144
MAIN_KEEP_MIB = 8704
INDEX_BYTES, ROPE_BYTES = 128, 256
ROW_KEYS = ("row_bytes", "prompt_row_bytes", "drafter_row_bytes")
SHARD, EXPERTS = stage_node.SHARD, stage_node.EXPERTS
MAX_ROWS, MAX_NEW, MAX_PCS = 12, 7, 8
BAD_ESTIMATE = ('send {"rows": [{"pcs": [IDS], "cuts": [CUTS]}], "new": [{"id", "gpu", "vram_mib", "ram_mib"}], '
                '"links": [{"a", "b", "ping_ms", "mbit": [A_TO_B, B_TO_A], "kind"}]}: 1 to 12 rows of 1 to 8 approved '
                'or new PCs with one cut fewer than the PCs (left out: none for one PC, the serving cuts for as many '
                'PCs as serve) or "best" in at most one row, a "path" of "chain" or "ring" (a best row "chain"), at '
                'most 7 new PCs, each pair typed once')
ESTIMATING = "An estimate is already being worked out."
NO_FACTS = 'the run config has no "pool_facts" until stage_tune.py start writes it'
SAME_GPU, TYPED_LINK = "same GPU", "typed link"
CARD_SHORT = "{pc}'s {card} cannot hold layers {first} to {last}{head} ({need:.1f} GiB needed, {size:.1f} GiB of VRAM)"
OTHER_EXPERTS = ", and the other card only holds experts"
MAX_POOLS, NAME_MAX = 8, pool_members.NAME_MAX
BAD_LAYOUT = ('send {"v": 1, "pools": [{"name", "model", "pcs": [IDS], "cuts": [CUTS], "path"}], "standby": [IDS]}: '
              '1 to 8 pools, each named once in 1 to 32 characters, with 1 to 8 PCs, rising cuts inside the model '
              'one fewer than its approved PCs and "chain" or "ring", and no PC twice')
STALE = "The pool changed since this page read it. Reload the page and try again."
NOT_SAVED = "The layout could not be saved."
APPLY_RUNNING = "A layout is being applied. Try again when it ends."
MEMBERS_RUNNING = "The members are being changed. Try again in a moment."
BENCH_RUNNING = "A benchmark is running. Try again when it ends."
BENCH_WORDS = "The pool is running a benchmark. Try again in a few minutes."
FASTEST_RUNNING = "The fastest setup is being looked for. Try again when that ends."
BUSY = {"check": ("check_running", RUNNING), "apply": ("apply_running", APPLY_RUNNING),
        "members": ("members_running", MEMBERS_RUNNING), "bench": ("bench_running", BENCH_RUNNING),
        "compare": ("bench_running", BENCH_RUNNING), "fastest": ("fastest_running", FASTEST_RUNNING)}
NO_APPLY = {"running": False, "pool": None, "pcs": [], "cuts": [], "from": [], "step": None, "pc": None, "done": 0,
            "steps": 0, "result": None, "line": None, "at": None}
APPLY_FILE = "apply.json"
CUT_OFF = ("An apply was cut off when the server stopped: the old layout's files are whole, but its workers may be "
           "down. Start the agent of every worker that does not answer, then start the old workers with stage_tune.py "
           "apply (the server's log gives the whole command).")
FIRST_CUT_OFF = f"A first layout did not finish, so {pool_check.MAIN} serves alone, as its run config says."
FIRST_LEFT = " A worker of that layout may still run on {pcs}: the next apply stops it."
NO_WORKER = "No worker runs on {pcs}. Open the Pools page and press Start it again."
NO_REACH = "{pcs} does not answer. Switch it on, then open the Pools page and press Start it again."
LOST_S = 25.0
NO_ANSWER = ("No answer from {pcs}: the pool may not be serving. Check that the PC is on and someone is logged in "
             "there, or run stratanet resume on it.")


def flag_kind(words: str) -> tuple[str, str]:
    """The code of the 503 and the type of the 409 for the words the server's `applying` holds: a benchmark's
    (BENCH_WORDS, serve/pool_bench.py) or an apply's."""
    return ("pool_benchmarking", "bench_running") if words == BENCH_WORDS else ("pool_applying", "apply_running")


def restart_command(cluster_file: Path, run_config: Path) -> str:
    """The command that starts the old workers again from any folder: the Python this server runs under and
    stage_tune.py's full path, quoted for this system's shell, given the run config itself, so it also works for a pool
    started from the Pools page, whose folder has no main.json."""
    parts = [sys.executable, str(Path(pool_check.__file__).resolve().with_name("stage_tune.py")), "apply",
             str(cluster_file), str(run_config)]
    return subprocess.list2cmdline(parts) if os.name == "nt" else shlex.join(parts)


def cut_off(run_config: Path, cluster_file: Path) -> str | None:
    """What an apply.json beside `run_config` at the server's start says (serve/pool_apply.py writes it and deletes it
    last), checked against the files, and only files are written: when the run config and nodes.json already hold
    its new layout, only its delete failed, so it is removed and nothing was cut off (None); when the run config is
    still the old one but nodes.json is not, the old nodes.json is written back from it.  Otherwise an apply was cut
    off: one line in the log with the command that starts the old workers, and the line GET /pool shows (CUT_OFF and
    the PCs whose workers of the new layout may still run).  A first layout's record (no old workers, the run config
    not its new one, a Settings save since included) writes no nodes.json, removes one that holds its new workers, and says FIRST_CUT_OFF, with
    FIRST_LEFT for its PCs (first_left: the next apply stops their workers).  No worker is started or stopped."""
    record, nodes = run_config.parent / APPLY_FILE, run_config.parent / "nodes.json"
    if not record.exists():
        return None

    def read(path: Path):
        try:
            return json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            return None

    saved = read(record)
    saved = saved if isinstance(saved, dict) else {}
    old, new = (saved.get(k) if isinstance(saved.get(k), dict) else {} for k in ("from", "to"))
    main, held = read(run_config), read(nodes)
    if new and main == new.get("main") and held == new.get("nodes"):
        try:
            record.unlink()
            print(f"[strata] pool: {record} was left by an apply that ended, the files already hold its new layout: "
                  "removed, nothing was cut off", flush=True)
            return None
        except OSError as e:
            print(f"[strata] pool: {record} cannot be removed: {e}", flush=True)
    pcs = [n["name"] for n in new.get("nodes") or [] if isinstance(n, dict) and isinstance(n.get("name"), str)]
    if old.get("nodes") == [] and main != new.get("main"):
        if held is not None and held == new.get("nodes"):
            try:
                nodes.unlink()
            except OSError as e:
                print(f"[strata] pool: {nodes} cannot be removed: {e}", flush=True)
        print(f"[strata] pool: a first layout did not finish ({record}): this PC serves alone; workers of that layout "
              f"may still run on {', '.join(pcs) or 'no PC'} until the next apply stops them", flush=True)
        return FIRST_CUT_OFF + (FIRST_LEFT.format(pcs=", ".join(pcs)) if pcs else "")
    if old and main == old.get("main") and isinstance(old.get("nodes"), list) and held != old["nodes"]:
        try:
            pool_check.write_results(nodes, old["nodes"])
            print(f"[strata] pool: {nodes} held the cut-off apply's new layout: the old one is written back from "
                  f"{record}", flush=True)
        except OSError as e:
            print(f"[strata] pool: the old {nodes} cannot be written back: {e}", flush=True)
    still = f" Workers of the new layout may still run on {', '.join(pcs)}." if pcs else ""
    print(f"[strata] pool: an apply was cut off ({record}): the old layout's files are whole, but its workers may be "
          "down; start the agent of every worker that does not answer, then start them again with: "
          f"{restart_command(cluster_file, run_config)}.{still}", flush=True)
    return CUT_OFF + still


def first_left(folder: Path) -> list:
    """The workers a first layout's apply.json in `folder` started or may have (the "to" nodes of a record whose "from"
    names no worker), each with a name, an agent and a port: the ones that may still run because that apply did not
    finish; [] without such a record."""
    try:
        saved = json.loads((folder / APPLY_FILE).read_text(encoding="utf-8-sig"))
        if saved["from"]["nodes"] != []:
            return []
        return [n for n in saved["to"]["nodes"] if isinstance(n, dict) and isinstance(n.get("name"), str)
                and isinstance(n.get("agent"), str) and type(n.get("port")) is int]
    except (OSError, ValueError, TypeError, KeyError):
        return []


def workers_down(run_config: Path, cfg: dict, env: dict) -> list[str]:
    """The names of the workers of the run config `cfg` (its nodes.json, beside `run_config`) whose agent does not
    answer or runs no worker on its port, asked before the engine starts, each call for at most
    stages.AGENT_TIMEOUT_S; an agent too old to list its workers counts as running one.  [] when the cluster file or
    nodes.json cannot be read: the engine's start then says what is wrong."""
    try:
        cluster = json.loads((run_config.parent / cfg["pool"]).read_text(encoding="utf-8"))
        keys = env.get("STRATA_STAGE_TLS") or cluster.get("tls_dir") or ""
        nodes = json.loads((run_config.parent / "nodes.json").read_text(encoding="utf-8"))
        specs = {stage_node.agent_url(str(n.get("agent") or "")): n for n in cluster.get("nodes") or []
                 if isinstance(n, dict)}
        down = []
        for s in nodes:
            spec = specs.get(stage_node.agent_url(str(s["agent"])))
            info = members.call(keys, spec, "/info") if spec else {"ok": False}
            ports = members.report(info)["workers"] if info.get("ok", True) else []
            if ports is not None and str(s["port"]) not in map(str, ports):
                down.append(str(s["name"]))
        return down
    except (OSError, ValueError, TypeError, KeyError, AttributeError, ssl.SSLError):
        return []


def flags(args) -> dict:
    """The engine's flags as {flag: value}, True for one without a value; a flag given twice keeps its last value, as
    the engine does."""
    args = [str(a) for a in args or []]
    return {a: args[i + 1] if i + 1 < len(args) and not args[i + 1].startswith("--") else True
            for i, a in enumerate(args) if a.startswith("--")}


def split_values(args) -> list[int]:
    """The cuts of the engine's last --layer-split (the engine keeps a flag's last value), [] without one."""
    split = ([str(v) for f, v in zip(args, args[1:]) if f == "--layer-split"] or [""])[-1]
    return [int(k) for k in split.split(",") if k.strip().isdigit()]


def engine_cards(cards: list, args, config: dict) -> list:
    """The cards of `cards` (the run config `config`'s, in the order they run) its engine runs on with `args`: beside a
    remote stage one per --layer-split cut, the first ones, so a "gpu" that lists more cards than the split runs only on
    its first; else all of them.  An engine that takes_tier runs on a second card only with one of TWO_CARDS or a cut
    between its cards, with or without a remote stage."""
    remote, tier = "--remote-stage" in args, stage_tune.takes_tier(config)
    if any(f in args for f in TWO_CARDS) if tier else not remote:
        return cards
    return cards[:max(1, len(split_values(args)) + (not remote))]


def idle_card(config: dict, args) -> bool:
    """Whether the engine of the run config `config` takes_tier and leaves a card its "gpu" names idle with `args`
    (engine_cards), as after stage_tune.py start with no pick, which drops the tier flags and keeps "gpu"."""
    cards = gpu_list(config)
    return stage_tune.takes_tier(config) and len(engine_cards(cards, args, config)) < len(cards)


def layout_flags(config: dict) -> tuple:
    """The engine flags of the run config `config` that belong to its layout, which an apply sets: LAYOUT, and
    stage_tune.TIER for an engine that takes_tier."""
    return LAYOUT + (stage_tune.TIER if stage_tune.takes_tier(config) else ())


def checkpoints(args) -> bool:
    """Whether the engine's args ask for conversation checkpoints: --prompt-cache N with N above 0."""
    value = str(flags(args).get("--prompt-cache"))
    return value.isdigit() and int(value) > 0


def args_differ(args, saved, layout: tuple = LAYOUT) -> list:
    """The engine flags whose values differ between `args` and `saved` (the args the model's facts were read with,
    "pool_args"), sorted, the `layout` flags (layout_flags) left out."""
    mine, theirs = flags(args), flags(saved)
    return sorted(f for f in mine.keys() | theirs.keys() if f not in layout and mine.get(f) != theirs.get(f))


def settings(args, env: dict, layout: tuple = LAYOUT) -> str:
    """The engine settings a measured figure holds for, part of its key: a short hash over every engine flag with its
    value and every STRATA_* variable of `env` (Pool.key says which), a path by its last part, so any setting that may
    change the counts or the GPU time a row starts a new key.  Left out: the `layout` flags (layout_flags: the cut and
    the worker's address are the layout's, which a line keeps apart, and the key lists the cards in the order they run
    and names the one that only holds experts), the flags the server adds that change no size (SERVER_ADDED) and
    STRATA_REMOTE_TIMING (it only prints the timing lines)."""
    keep = {f: v for f, v in flags(args).items() if f not in layout + SERVER_ADDED}
    keep.update((k, v) for k, v in env.items() if k.startswith("STRATA_") and k != "STRATA_REMOTE_TIMING")
    text = json.dumps({k: re.split(r"[\\/]", v)[-1] if isinstance(v, str) else v for k, v in keep.items()},
                      sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def windows(r: dict) -> int:
    """A request's decode windows, 0 when it does not count: unfinished, draft counters unknown, or fewer than
    REQUEST_WINDOWS."""
    n, kept, offered = r.get("output_tokens"), r.get("drafts_accepted"), r.get("drafts_offered")
    if r.get("finish") not in ("stop", "length") or not all(type(x) is int for x in (n, kept, offered)) \
            or type(r.get("decode_ms")) not in (int, float):
        return 0
    return n - kept if n - kept >= REQUEST_WINDOWS else 0


def prompt_kind(r: dict, sizes: dict | None = None) -> str | None:
    """Which of pools[].measured's prompt figures a finished request's prompt time counts in, if any: a prompt that
    read within NEAR of a reference request's tokens (`sizes`, pool_estimate.REQUESTS when not given), the chat turn's
    without pictures only."""
    sizes = sizes or pool_estimate.REQUESTS
    read = r.get("prompt_read")
    if r.get("finish") not in ("stop", "length") or type(read) is not int \
            or type(r.get("prompt_ms")) not in (int, float):
        return None
    if abs(read - sizes["chat"]) <= NEAR * sizes["chat"] and r.get("pictures") == 0:
        return "first_token_s"
    return next((f for f, size in (("prompt_4k_s", sizes["4k"]), ("prompt_30k_s", sizes["30k"]))
                 if abs(read - size) <= NEAR * size), None)


def sums(rows: list[dict], sizes: dict | None = None, code: set = frozenset()) -> dict:
    """What a main's line sums from the server's history rows `rows`: "counts" per kind of the requests that count (see
    windows; a request is "code" at CODE tokens a window or more, or when its id is in `code`, the benchmark's own
    for a model with Pool.mostly_one_row: n, w, o the drafts offered, ms) and "prompts" (each prompt figure's times in
    ms, see prompt_kind, which takes `sizes`)."""
    own: dict = {"counts": {}, "prompts": {}}
    for r in rows:
        w = windows(r)
        if w:
            coded = r["output_tokens"] / w >= CODE or r.get("id") in code
            c = own["counts"].setdefault("code" if coded else "prose",
                                         {"n": 0, "w": 0, "o": 0, "ms": 0.0})
            c.update(n=c["n"] + r["output_tokens"], w=c["w"] + w, o=c["o"] + r["drafts_offered"],
                     ms=c["ms"] + r["decode_ms"])
        if prompt_kind(r, sizes):
            own["prompts"].setdefault(prompt_kind(r, sizes), []).append(r["prompt_ms"])
    return own


def merged(a, b, key: str = ""):
    """Two lines' sums as one, `a` the newer: numbers added, "lo" the lower, "hi" and "deepest" the higher, lists
    joined.  TypeError for sums of two shapes."""
    if isinstance(a, dict) and isinstance(b, dict):
        return {k: merged(a[k], b[k], k) if k in a and k in b else a.get(k, b.get(k)) for k in {**b, **a}}
    if key == "lo":
        return min(a, b)
    return max(a, b) if key in ("hi", "deepest") else a + b


def numbers(x) -> bool:
    """Whether every value of a line's sums is a finite number or a list of them."""
    if isinstance(x, dict):
        return all(numbers(v) for v in x.values())
    if isinstance(x, list):
        return all(type(v) in (int, float) and math.isfinite(v) for v in x)
    return type(x) in (int, float) and math.isfinite(x)


def understood(raw: str) -> dict | None:
    """One line of RESULTS when it is understood: version 1, a whole-number "at", a "key", a whole number of "layers"
    above 0, "info" an object when there, and "sums" of numbers only.  None for any other line."""
    try:
        line = json.loads(raw)
    except ValueError:
        return None
    if isinstance(line, dict) and line.get("v") == 1 and type(line.get("at")) is int \
            and isinstance(line.get("key"), dict) and type(line.get("layers")) is int and line["layers"] > 0 \
            and isinstance(line.get("info", {}), dict) and isinstance(line.get("sums"), dict) \
            and numbers(line["sums"]):
        return line
    return None


def read_lines(path: Path) -> list[dict]:
    """RESULTS's lines that are understood (see understood), oldest first; any other line is skipped."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return []
    return [x for x in map(understood, text.splitlines()) if x]


def trimmed(lines: list[str], now: int) -> list[str]:
    """RESULTS's lines cut per key: each key keeps its newest lines until they hold KEEP_WINDOWS windows, as a reader
    adds them, and at most LINES_KEPT of them, so one busy key never pushes another key's lines out.  A line that is
    not understood, or older than pool_check.MAX_AGE_S (so a key no setting has any more goes too), is dropped; one
    stamped in the future stays, as the reader uses it again once the clock catches up."""
    held, out = {}, []
    for raw in reversed(lines):
        line = understood(raw)
        if line is None or now - line["at"] > pool_check.MAX_AGE_S:
            continue
        key = json.dumps(line["key"], sort_keys=True)
        w, n = held.get(key, (0, 0))
        if w < KEEP_WINDOWS and n < LINES_KEPT:
            out.append(raw)
        held[key] = w + line["sums"].get("windows", 0), n + 1
    return out[::-1]


def write_lines(path: Path, new: list[dict], keep: int | None = None) -> None:
    """`new` added to RESULTS (or another file of lines), the file written whole through a temporary file beside it,
    so it is never left half written; past LINES_MAX lines it is trimmed (see trimmed), or to its newest `keep` lines
    when given."""
    try:
        old = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        old = []
    lines = old + [json.dumps(x, sort_keys=True) for x in new]
    lines = lines[-keep:] if keep else trimmed(lines, int(time.time())) if len(lines) > LINES_MAX else lines
    tmp = path.with_name(f"{path.name}.{os.urandom(4).hex()}.tmp")
    try:
        tmp.write_text("".join(x + "\n" for x in lines), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def gathered(lines: list[dict], key: dict, now: int, current: dict | None,
             layout: dict | None = None) -> tuple[dict | None, str]:
    """The newest of `lines` with `key` (and `layout` when given) that still count (pool_check.stale on the facts the
    PC had then: older than 7 days, or its hardware or engine changed), their sums added newest first until they hold
    KEEP_WINDOWS windows, all of the newest one's layers: (that line with the sums, "") or (None, why there is none)."""
    got, why = None, "nothing measured with this model and these engine settings"
    for line in reversed(lines):
        if line["key"] != key or (layout is not None and line.get("layout") != layout):
            continue
        old = pool_check.stale(line, now, current)
        if old or (got is not None and line["layers"] != got["layers"]):
            why = f"its figures no longer count ({old})" if old and got is None else why
            continue
        try:
            got = line if got is None else {**got, "sums": merged(got["sums"], line["sums"])}
        except TypeError:
            continue
        if got["sums"].get("windows", 0) >= KEEP_WINDOWS:
            break
    return got, "" if got else why


def window_line(s: dict | None, one_row: bool = False) -> tuple[float, float] | None:
    """A worker's ms a window as A + B ms a row through its per-window samples `s` (MainLog.add_point's): the fit
    through windows of two sizes at least, or their mean and 0 when all have one row and `one_row` is set
    (Pool.mostly_one_row).  None without samples, and for any other single size."""
    if s and s["lo"] < s["hi"]:
        return stages.MainLog.fit(s)
    return (s["y"] / s["n"], 0.0) if s and one_row and s["hi"] == 1 else None


def figure(line: dict, role: str, one_row: bool = False) -> tuple[dict | None, str]:
    """A PC's figure for pool_estimate.estimate from its gathered line in `role`, or (None, why): the main's c ms a
    row from its requests (Pool.collect), the worker's a + b ms a row through its per-window samples (window_line,
    which takes `one_row`), each from MODEL_WINDOWS windows or more, and the prompt chunk fit (two chunk sizes, the
    larger at least twice the smaller, B > 0 and A >= 0); a main on several cards also its wait for a prompt's first
    chunk of T tokens, "prompt_first_ms": [A, B] for A + B·T ms (stages.MainLog.main_chunk; [mean, 0] from one size,
    or when the fit falls with T or goes below 0), and whether it reads short prompts as windows ("short_reads"), when
    such prompts were counted.  With "deep" chunks (MainLog.main_chunk) the fit's B is the one that meets their mean, so
    the extra time a prompt's first chunks take for experts not in VRAM is not counted for every chunk."""
    s, layers = line["sums"], line["layers"]
    try:
        fig = {"role": role, "layers": layers}
        if role == "main":
            m = s.get("main") or {"w": 0}
            if m["w"] < MODEL_WINDOWS:
                return None, f"{m['w']} of {MODEL_WINDOWS} windows measured"
            fig.update(rows_ms=[0.0, round(m["ms"] / m["rows"], 4)], rows=[round(m["lo"], 3), round(m["hi"], 3)])
        else:
            w = s.get("samples")
            if s.get("windows", 0) < MODEL_WINDOWS or not window_line(w, one_row):
                return None, f"{s.get('windows', 0)} of {MODEL_WINDOWS} windows measured, or samples of one size"
            fig.update(rows_ms=[round(v, 4) for v in window_line(w, one_row)], rows=[w["lo"], w["hi"]])
        c = s.get("chunks")
        a, b = stages.MainLog.fit(c) if c and 0 < 2 * c["lo"] <= c["hi"] else (-1, 0)
        if b <= 0 or a < 0:
            return None, "no prompt chunks of two sizes that fit a line"
        d = s.get("deep")
        if d and d["y"] > a * d["n"]:
            b = (d["y"] - a * d["n"]) / d["x"]
        fig.update(pf_layer_ms=round(1000 * b / layers, 4), pf_layer_chunk_ms=round(a / layers, 4),
                   long_prompts=s.get("deepest", 0) >= DEEP)
        f = s.get("first") if role == "main" else None
        fa, fb = stages.MainLog.fit(f) if f and f["lo"] < f["hi"] else (-1, -1)
        if f:
            fig["prompt_first_ms"] = [round(fa, 4), round(fb, 4)] if fb >= 0 and fa + fb * f["lo"] >= 0 else \
                [round(f["y"] / f["n"], 1), 0.0]
        if role == "main" and s.get("short_prompts"):
            fig["short_reads"] = s.get("short_chunks", 0) < s["short_prompts"]
        return fig, ""
    except (KeyError, TypeError, ArithmeticError):
        return None, "its saved figures cannot be read"


def counts(s: dict) -> dict:
    """The pool's own tokens and rows per window of each kind with MODEL_WINDOWS windows or more."""
    try:
        return {k: {"window_tokens": v["n"] / v["w"], "window_rows": 1 + v["o"] / v["w"]}
                for k, v in (s.get("counts") or {}).items()
                if k in pool_estimate.REFERENCE_COUNTS and v["w"] >= MODEL_WINDOWS}
    except (KeyError, TypeError, ArithmeticError):
        return {}


def seen(s: dict) -> dict:
    """pools[].measured from a main's gathered sums, each figure a number or None: decode tok/s per kind pooled over
    its requests, and the median prompt time of each prompt figure, all in the engine's time."""
    k, p = s.get("counts") or {}, s.get("prompts") or {}

    def tok(kind: str) -> float | None:
        v = k.get(kind)
        return round(v["n"] * 1000 / v["ms"], 2) if isinstance(v, dict) and v.get("ms") and "n" in v else None

    return {"prose_tok_s": tok("prose"), "code_tok_s": tok("code"),
            **{f: round(statistics.median(p[f]) / 1000, 2) if p.get(f) else None
               for f in ("first_token_s", "prompt_4k_s", "prompt_30k_s")}}


def size(path: Path) -> int:
    """A file's size, 0 when it cannot be read (a link whose target is gone)."""
    try:
        return path.stat().st_size
    except OSError:
        return 0


def drive_view(drive) -> dict | None:
    """A PC's drive as the page shows it: its read rate is measured only when the probe's reads went past the cache.  A
    drive or a read that is not an object reads as missing."""
    if not drive or not isinstance(drive, dict):
        return None
    read = drive.get("read") if isinstance(drive.get("read"), dict) else {}
    direct = read.get("direct") is True and read.get("decode_mb_s") is not None
    return {"kind": drive.get("kind"), "pcie_gen": drive.get("pcie_gen"), "writable": drive.get("writable"),
            "read_mb_s": read["decode_mb_s"] if direct else None, "read": "m" if direct else "n"}


def cards_of(spec) -> list | None:
    """The cards a PC's entry names for the pool, as nvidia-smi numbers them (stage_node.served_gpus' `cards`): the
    main PC's are its server's own, which gather puts in its "main" block; None when it names none."""
    return spec.get("cards") if isinstance(spec, dict) else None


def pc_cards(g: dict) -> dict[str, list | None]:
    """The cards each PC of `g` (Pool.gather's) names for the pool (cards_of), by id, as pool_estimate.estimate takes
    them."""
    return {pid: cards_of(g.get("main") if spec is None else spec) for pid, _, spec, _ in g["pcs"]}


def cards_in_use(info: dict, spec) -> list[int]:
    """The cards the pool uses on a PC by its facts `info` (its "gpus", as /info lists them) and its entry `spec`, by
    nvidia-smi number (stage_node.served_gpus): those its owner has on and its lender lends."""
    gpus = info.get("gpus") if isinstance(info.get("gpus"), list) else []
    return stage_node.served_gpus(gpus, cards_of(spec), stage_node.lent_cards(info))


def used_gpus(info: dict, spec) -> list[dict]:
    """The cards of a PC's facts `info` the pool uses there (cards_in_use)."""
    return [info["gpus"][i] for i in cards_in_use(info, spec)]


def card_spans(span: list, cards: list[int], cuts: list[int]) -> dict[int, list]:
    """The layers [FIRST, END) of a PC's `span` each of its `cards` (in the order they run) holds, cut between them at
    `cuts`; every card the whole span when the cuts do not fit the cards (an engine that splits by itself)."""
    if len(cuts) != len(cards) - 1:
        return {c: span for c in cards}
    edges = [span[0], *cuts, span[1]]
    return {c: [a, b] for c, a, b in zip(cards, edges, edges[1:])}


def cards_view(info: dict, spec, span: list | None, main: bool, ran: list | None = None,
               cuts: list | None = None, tier: bool = False) -> list[dict]:
    """GET /pool's "cards" of a PC: every card of its facts `info`, in nvidia-smi order, with its facts, its free VRAM
    as its agent last read it idle (None when not read), whether the pool uses it (stage_node.served_gpus), the
    layers [FIRST, END) of `span` each card it runs on holds (`ran`, in the order they run, cut at `cuts`, Pool.runs;
    else the cards in use, each the whole span; with `tier` the first holds them all and the others none, only experts,
    which "experts" says on them), the output head on the main PC's last one with layers, where the engine keeps it,
    and the transfer speed from RAM its engine last measured on it, with when ("link_gbps", "link_at").
    "owner_on" is the owner's own choice (the entry's "cards", else the default card), kept apart from "use"
    (owner_on and not lender_off).  "lender_off" is a card the lending PC keeps out (its "limit"'s
    "cards", stage_node.lent)."""
    gpus = info.get("gpus") if isinstance(info.get("gpus"), list) else []
    use, owner = cards_in_use(info, spec), stage_node.served_gpus(gpus, cards_of(spec))
    free = (info.get("idle") or {}).get("free_mib") or []
    lent, run = stage_node.lent_cards(info), use if ran is None else ran
    run, experts = (run[:1], run[1:]) if tier else (run, [])
    layers = card_spans(span, run, cuts or []) if span else {}
    return [{"index": i, **{k: g.get(k) for k in ("name", "vram_mib", "pcie_gen", "pcie_width", "pcie_width_max",
                                                  "link_gbps", "link_at")},
             "free_mib": free[i] if i < len(free) else None, "owner_on": i in owner,
             "use": i in use, "lender_off": lent is not None and i not in lent,
             "layers": layers.get(i), "head": main and run[-1:] == [i], **({"experts": True} if i in experts else {})}
            for i, g in enumerate(gpus) if isinstance(g, dict)]


def pc_view(pid: str, name: str, entry: dict | None, live: dict | None, approved: bool, online: bool,
            now: int, spec=None) -> dict:
    """One PC of the answer from its check.json entry and its facts now (a pc_entry's "info", None while its agent
    has not answered): the facts now when there are any, else the saved ones, with only the cards the pool uses there
    by its entry `spec` (used_gpus)."""
    why = pool_check.stale(entry, now, live)
    facts = live or (entry or {}).get("info") or {}
    return {"id": pid, "name": name, "approved": approved, "online": online,
            "gpus": used_gpus(facts, spec),
            "ram_mib": facts.get("ram_mib"), "cpu": facts.get("cpu"), "drive": drive_view(facts.get("drive")),
            "state": "n" if why else "m", "why": why,
            "tested_at": entry.get("at") if entry and "error" not in entry else None, "solo": []}


def link_view(entry: dict, kind_now: str | None, now: int) -> dict:
    """One link of the answer from its check.json entry and the kind seen now (None when not known from here).  An
    entry of a failed test carries its short reason as "error"."""
    why = pool_check.stale(entry, now, {"kind": kind_now})
    rtt, sizes = entry.get("rtt_ms") or {}, entry.get("mbit") or {}
    return {"a": entry["a"], "b": entry["b"], "kind": entry.get("kind"), "region": entry.get("region"),
            "kind_now": kind_now, "ping_ms": rtt.get("median"), "p90_ms": rtt.get("p90"), "loss": rtt.get("loss"),
            "mbit": sizes[max(sizes, key=int)] if sizes else [None, None], "state": "n" if why else "m", "why": why,
            "tested_at": None if "error" in entry else entry.get("at"), "error": entry.get("error")}


def serving_layout(ids: list[str], args: list, cuts: list | None = None) -> dict:
    """The layout that serves: `ids` in chain order and its cuts, the run config's "pool_cuts" (every cut of the chain,
    as stage_tune.py start writes them) while their first is the engine's split, else the engine's last --layer-split
    (the engine keeps a flag's last value), so a split edited by hand after start wins.  Beside a --remote-stage only
    that split's last cut is the pool's: the ones before it are between this PC's own cards, and so is every cut of a
    PC alone."""
    at = split_values(args) if len(ids) > 1 else []
    at = at[-1:] if "--remote-stage" in args else at
    return {"pcs": ids, "cuts": cuts if isinstance(cuts, list) and cuts[:1] == at[:1] else at, "path": "chain"}


def kept(items, kind: type) -> list:
    """The items of the list `items` whose type is `kind` (a bool is not an int); TypeError when it is not a list."""
    if not isinstance(items, list):
        raise TypeError("not a list")
    return [x for x in items if type(x) is kind]


def read_pools(path: Path, serving: dict, model: str, idle: list[str]) -> tuple[list[dict], list[str]]:
    """pools.json's pools and standby, or one pool that mirrors `serving` and the PCs `idle` (the ones that do not
    serve) on standby when the file is missing, of another version or of another shape.  A pool keeps only its text
    ids and whole-number cuts, and an entry that is not an object is skipped."""
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved.get("v") == 1:
            return [{"name": p.get("name"), "model": p.get("model"), "pcs": kept(p.get("pcs") or [], str),
                     "cuts": kept(p.get("cuts") or [], int), "path": p.get("path") or "chain"}
                    for p in kept(saved.get("pools"), dict)], kept(saved.get("standby") or [], str)
    except (OSError, ValueError, AttributeError, TypeError):
        pass
    return [{"name": "Pool A", "model": model, **serving}], idle


def layout_of(pool: dict, approved: set[str]) -> dict:
    """A pool's layout for the estimate: its approved PCs in order (the cuts are over those)."""
    return {"pcs": [p for p in pool["pcs"] if p in approved], "cuts": pool["cuts"], "path": pool["path"]}


def number(x, low: float = 0.0) -> bool:
    """Whether `x` is a number (a bool is not) of at least `low` and below 1e12 (so NaN, inf and a huge int are not:
    comparing an int with a float never overflows)."""
    return type(x) in (int, float) and low <= x < 1e12


def made_up(pc, taken: set) -> tuple[str, dict] | None:
    """A made-up PC of a POST /pool/estimate body as its id and a check.json PC entry without "at" (so it reads as
    never tested): {"id": letters, digits, ".", "_" or "-", at most 32, none of `taken`; "gpu": 1 to 64 characters;
    "vram_mib" and "ram_mib" whole numbers above 0 (by number)}.  None for any other shape."""
    if not isinstance(pc, dict) or type(pc.get("id")) is not str or not NEW_ID.fullmatch(pc["id"]) \
            or pc["id"] in taken or type(pc.get("gpu")) is not str or not 1 <= len(pc["gpu"]) <= 64 \
            or not all(type(pc.get(k)) is int and number(pc[k], 1) for k in ("vram_mib", "ram_mib")):
        return None
    return pc["id"], {"info": {"gpus": [{"name": pc["gpu"], "vram_mib": pc["vram_mib"]}], "ram_mib": pc["ram_mib"]}}


def typed_link(link, known: set) -> dict | None:
    """A typed link of a POST /pool/estimate body as a check.json link entry without "at" (so it reads as never
    tested): {"a", "b": two ids of `known`; "ping_ms": the round trip, a number of 0 or more; "mbit": a to b, then b
    to a, two numbers above 0; "kind": "lan", "direct" or "relayed", "direct" when left out}.  None for any other
    shape."""
    if not isinstance(link, dict) or not all(type(link.get(k)) is str and link[k] in known for k in "ab") \
            or link["a"] == link["b"] or not number(link.get("ping_ms")) or not isinstance(link.get("mbit"), list) \
            or len(link["mbit"]) != 2 or not all(number(m) and m > 0 for m in link["mbit"]) \
            or link.get("kind") not in (None, *KINDS):
        return None
    return {"a": link["a"], "b": link["b"], "kind": link.get("kind") or "direct",
            "rtt_ms": {"median": link["ping_ms"]}, "mbit": {"32": list(link["mbit"])}}


def gpu_name(name) -> str:
    """A GPU's name as same_gpu compares it: lower case, without the words "nvidia" and "geforce"."""
    return " ".join(w for w in str(name or "").lower().split() if w not in ("nvidia", "geforce"))


def one_gpu(pid: str, g: dict, live: dict) -> dict:
    """The GPU PC `pid` runs on by its facts (`live`, else saved in `g`, Pool.gather's) when the pool uses exactly one
    there (used_gpus), else {}."""
    facts = live.get(pid) or (g["results"]["pcs"].get(pid) or {}).get("info") or {}
    spec = next((g.get("main") if s is None else s for p, _, s, _ in g["pcs"] if p == pid), None)
    used = used_gpus(facts, spec)
    return used[0] if len(used) == 1 and isinstance(used[0], dict) else {}


def same_gpu(gpu: str, vram_mib: int, g: dict, live: dict) -> list[str]:
    """The approved PCs of `g` (Pool.gather's), in the cluster file's order, whose one GPU (one_gpu) has the name `gpu`
    (by gpu_name) and VRAM within 10% of `vram_mib`."""
    name = gpu_name(gpu)
    return [pid for pid, _, _, ok in g["pcs"] if ok and name and gpu_name(one_gpu(pid, g, live).get("name")) == name
            and number(one_gpu(pid, g, live).get("vram_mib"))
            and abs(one_gpu(pid, g, live)["vram_mib"] - vram_mib) <= vram_mib / 10]


def off(spec) -> bool:
    """Whether the owner took a member out of use (its cluster entry's "off"): it keeps no layers and gets no test."""
    return isinstance(spec, dict) and spec.get("off") is True


def drive_read(spec, config: dict | None = None) -> bool:
    """Whether a pool of the main PC alone may be applied when its memory looks too small for the model (the engine
    then reads the rest from its drive by its own rule): the cluster file's "main" block (`spec`) says so unless its
    "drive_read" is false.  Never when the engine of the run config `config` keeps every expert in RAM (NemoChonk's)."""
    return not (isinstance(spec, dict) and spec.get("drive_read") is False or nemochonk_kind.is_nemochonk(config))


def limits(info: dict, spec) -> dict:
    """The most VRAM and RAM the pool may use on a PC, {"vram_mib", "ram_mib"}: the lower of its lender's (its facts'
    "limit", stage_node.lent) and the owner's (its cluster entry's max_vram_mib and max_ram_mib), None where neither
    sets one."""
    lender = info.get("limit") if isinstance(info.get("limit"), dict) else {}
    owner = spec if isinstance(spec, dict) else {}
    return {k: min([v for v in (lender.get(k), owner.get(f"max_{k}")) if number(v, 1)], default=None)
            for k in ("vram_mib", "ram_mib")}


def free_now(info: dict, spec=None) -> dict | None:
    """What is free on a PC by its agent's reading (its facts' "idle"): {"vram_mib": the free VRAM of the cards the
    pool uses there by its entry `spec` (stage_node.served_gpus), "ram_mib": the available RAM, "at": when it was
    read}, None where the reading gives none, and None for a PC whose agent gave no reading (an older agent, or this
    PC)."""
    idle = info.get("idle")
    if not isinstance(idle, dict):
        return None
    free = idle.get("free_mib") or []
    used = [free[i] if i < len(free) else None for i in cards_in_use(info, spec)]
    return {"vram_mib": sum(used) if used and all(number(v) for v in used) else None,
            "ram_mib": idle.get("available_mib"), "at": idle.get("at")}


def reserve(info: dict, spec, node_facts: dict, main: bool = False) -> dict:
    """A PC's room in a what-if row: its RAM (check.json's "info") less a keep, the cluster file entry's ram_keep_mib
    (`spec`) or else RAM_KEEP_MIB, MAIN_KEEP_MIB for the `main` PC, and at most its RAM limit (limits), as ram_room (at
    least one byte: 0 would read as no limit), its VRAM limit as vram_room when it has one (its card's size when that
    is less), and `node_facts` (the model's kv_host_layer, so its pinned K/V copies count against that room).  No
    ram_room without a RAM figure.  The main PC keeps more: besides the layers it runs the server, the drafter, the
    picture reader and the saved prompts, measured at 5.9 GiB with 30 layers where a worker used 3.7 GiB, so both keep
    the same 2.4 GiB to spare.  With its agent's reading (free_now) ram_room is also at most the available RAM less
    stage_node.FREE_KEEP_MIB, the worker's 3.7 GiB beside its layers and 0.8 GiB to spare: the PC's own system, which
    the keep of the total also covers, is not in the available RAM, so an idle PC keeps the room it had.  vram_room is
    also at most the reading's free VRAM of its cards, except on a card that shares the system's memory ("shared").  Its
    cards are those the pool uses there (used_gpus), their sizes and free VRAM summed, and 0 when it lists cards but
    uses none.  The planner sizes only the
    expert cache from it, and the estimates price no cache misses, so it moves no estimate."""
    keep = spec.get("ram_keep_mib") if isinstance(spec, dict) else None
    keep = keep if number(keep) else MAIN_KEEP_MIB if main else RAM_KEEP_MIB
    ram, most, free = info.get("ram_mib"), limits(info, spec), free_now(info, spec) or {}
    avail = free["ram_mib"] - stage_node.FREE_KEEP_MIB if number(free.get("ram_mib")) else math.inf
    gpus = [g for g in used_gpus(info, spec) if isinstance(g, dict)]
    sizes = [g.get("vram_mib") for g in gpus]
    card = sum(sizes) if most["vram_mib"] and sizes and all(number(v, 1) for v in sizes) else None
    shared = any(g.get("shared") for g in gpus)
    spare = free.get("vram_mib") if number(free.get("vram_mib")) and not shared else None
    vram = min([v for v in (most["vram_mib"], card, spare) if v is not None], default=None)
    vram = 0 if info.get("gpus") and not gpus else vram
    return {**node_facts, **({"vram_room": int(vram * 2**20)} if vram is not None else {}),
            **({"ram_room": max(1, int((min(ram - keep, most["ram_mib"] or math.inf, avail)) * 2**20))}
               if number(ram, 1) else {})}


def room(info: dict, spec, facts: dict, node_facts: dict, member: bool) -> int | None:
    """How many of the model's layers a PC's RAM holds, by the planner's RAM rule (stage_split.cpp evaluate_split):
    the most layers L such that any run of L layers fits, each layer its experts' arena (`facts`' layer_arena_bytes)
    plus, on a layer_kv layer, kv_copies of its pinned K/V copy (`node_facts`' kv_host_layer), within reserve's
    ram_room.  A Windows `member` may pin about half its RAM (stage_split.hpp pin_room), so that caps it too.  0 for a
    member with no card in use (its agent lists none its engine can use, or its lender keeps them out: cards_in_use),
    as no worker can start there, and for a
    member out of use (off).  The RAM limit counts through reserve.  None without a RAM figure or without the model's
    layers and layer_arena_bytes."""
    if member and (isinstance(info.get("gpus"), list) and not cards_in_use(info, spec) or off(spec)):
        return 0
    r, n = reserve(info, spec, node_facts, not member), facts.get("layers")
    sizes = layer_sizes(r, facts)
    if "ram_room" not in r or sizes is None:
        return None
    limit = r["ram_room"]
    if member and str(info.get("system") or "").startswith("Windows"):
        limit = min(limit, int(info["ram_mib"] * 2**19))
    sums = list(itertools.accumulate(sizes, initial=0))
    return sum(max(sums[i + k] - sums[i] for i in range(n - k + 1)) <= limit for k in range(1, n + 1))


def layer_sizes(r: dict, facts: dict) -> list[int] | None:
    """What each of the model's layers takes in RAM by room's rule: its experts' arena plus, on a layer_kv layer,
    kv_copies of its pinned K/V copy (reserve's `r` gives its size).  None without the experts' sizes."""
    n = facts.get("layers")
    arena = per_layer(facts.get("layer_arena_bytes"), n)
    if arena is None:
        return None
    kv = int(r.get("kv_host_layer") or 0) * max(int(facts.get("kv_copies") or 1), 1)
    flags = per_layer(facts.get("layer_kv"), n) or [0] * n
    return [a + kv * f for a, f in zip(arena, flags)]


def memory(info: dict, spec, facts: dict, node_facts: dict) -> list[int] | None:
    """What the main PC's RAM holds of the model by room's rule and what the model needs there, in bytes:
    [held, needed], held at most needed.  None without a RAM figure or without the experts' sizes."""
    r = reserve(info, spec, node_facts, True)
    sizes = layer_sizes(r, facts)
    return None if "ram_room" not in r or sizes is None else [min(r["ram_room"], sum(sizes)), sum(sizes)]


def tier_short(config: dict, info: dict, spec, facts: dict, cut: int | None = None) -> str | None:
    """Why the main PC (its facts `info`, its entry `spec`) cannot run layers [0, `cut`), or every layer alone for None,
    on the cards an apply would run there, as its owner chose (stage_tune.expert_choice), when the engine of the run
    config `config` takes_tier: the card that runs them all, or with the choice "none" one of the two for its part of
    them (alone the larger card, which then runs every layer), is too small by the model's `facts`
    (stage_tune.card_short), or the layers are too few to share (pool_apply.FEW_LAYERS).  The planner misses this, as it
    adds up a PC's cards and sizes only the expert cache from them.  Beside a second PC only a choice for two cards is
    checked: with none the pool shares the layers that do not fit the larger card (stage_tune.tier_cards).  Alone the
    card that runs every layer always is, with no pick on the cards `config` names, else CUDA 0's, as pool_apply.one_pc
    keeps them.  None when they fit and for any other engine."""
    from serve import pool_apply
    cards, end = cards_in_use(info, spec), cut or facts.get("layers")
    if not cut and not (spec or {}).get("picked"):
        cards = stage_node.served_gpus(info.get("gpus") or [], gpu_list(config) or None)
    if not cards or not end or not stage_tune.takes_tier(config):
        return None
    if cut and (len(cards) != 2 or stage_tune.expert_choice(spec, cards) is None):
        return None
    gpus, tier = info["gpus"], stage_tune.tier_cards(config, spec, info["gpus"], cards)
    parts = [(tier[0] if tier else cards[-1], 0, end)]
    if cut and not tier:
        try:
            at = stage_node.card_cuts(0, cut, [gpus[c] for c in cards])[0]
        except ValueError:
            return pool_apply.FEW_LAYERS.format(pc=pool_check.MAIN)
        parts = [(cards[0], 0, at), (cards[1], at, cut)]
    for card, first, last in parts:
        over = stage_tune.card_short(facts, gpus[card], first, last)
        if over:
            return CARD_SHORT.format(pc=pool_check.MAIN, card=gpus[card].get("name") or "graphics card", first=first,
                                     last=last - 1, head=" and the head" if last == end else "", need=over[0],
                                     size=over[1]) + (OTHER_EXPERTS if tier else "")
    return None


def reading(info: dict, spec=None, port=None) -> dict:
    """What an agent's /info reads in use now, in MiB: the used VRAM of the cards the pool uses there by its entry
    `spec` (used_gpus; for this PC its pc_info), the available RAM and the expert cache of the worker on `port`
    ("expert_cache_mib" of its "ports" entry), None where it gives none."""
    gpus = used_gpus(info, spec)
    used = [pool_check.number(g.get("used_mib")) if isinstance(g, dict) else None for g in gpus]
    ram = info.get("ram") if isinstance(info.get("ram"), dict) else {}
    ports = info.get("ports") if isinstance(info.get("ports"), dict) else {}
    worker = ports.get(str(port)) if isinstance(ports.get(str(port)), dict) else {}
    return {"used_mib": sum(used) if used and None not in used else None,
            "available_mib": pool_check.number(ram.get("available_mib")),
            "expert_cache_mib": pool_check.number(worker.get("expert_cache_mib"))}


def memory_use(info: dict, now: dict, facts: dict, node_facts: dict, args: list, ctx: int | None, span: tuple,
               main: bool) -> dict | None:
    """GET /pool's "use" of a PC that runs the layers [FIRST, END) of `span` with a cache set aside for `ctx` tokens,
    in MiB.

    Its card ("vram") holds the planner's charge: session_base_bytes plus the range's session_layer_bytes (`facts`',
    measured with the main engine's args).  "cache" is the position table (ROPE_BYTES a token) and, for each attention
    state, the K/V in the main engine's --kv format (vram_fit.KV_BYTES a token) and the indexer's pooled keys
    (INDEX_BYTES a token).  A range has one state per layer_kv layer and at least one, as session_bytes counts them.
    "layers" is the rest: the dense weights, the fixed buffers and the other session state.  The charge counts the
    base's state and one for each attention layer of the range except the model's first, which the base already
    holds (`measured`), while the engine sets aside at least one state per range.  When the main streams its K/V
    (`node_facts`' kv_host_layer above 0), a window of its --kv-resident cells, at least vram_fit.KV_RESIDENT_MIN,
    stays on its card.  On the `main` PC layers + cache is the charge exactly.  A worker is not given --kv-resident,
    so it keeps its whole K/V on its card, and its "layers" is the charge less the K/V it holds under the main's
    args, its base's state included.

    In RAM ("ram"), "layers" is the experts' arenas of the range and "cache" is the main's pinned copies when it
    streams: kv_copies whole copies of each state.

    A model whose facts give the engine's own "cache_token_bytes" (pool_estimate.CACHE_KEY) needs none of that: its
    "cache" is those bytes of the range for every token, all on the card, and "layers" the charge less them.

    "used_mib", "available_mib" and "expert_cache_mib" are `now`'s and the totals are `info`'s cards (Pool.uses gives
    those the pool uses) and RAM, each None when not known.  The result is None without the session sizes, the
    experts' sizes, kv_host_layer, the context, or layer_kv and a known --kv format (or the engine's own), and when a
    figure would be below zero (facts read with other args than the engine has now).  Not counted: the drafter's
    own K/V on the main PC (a separate allocation) and the extra sessions of a batch server.  The per-token sizes are
    this model family's and the least window is the CUDA engine's."""
    n = facts.get("layers")
    session, arena, flags = (per_layer(facts.get(k), n) for k in ("session_layer_bytes", "layer_arena_bytes",
                                                                   "layer_kv"))
    base, host = str(facts.get("session_base_bytes")), str(node_facts.get("kv_host_layer"))
    kv = pool_estimate.arg_value(args, "--kv") or "fp16"
    cell = vram_fit.KV_BYTES.get("q4_0" if kv == "q4" else kv)
    own = per_layer(facts.get(pool_estimate.CACHE_KEY), n)
    if None in (session, arena, ctx) or not (base.isdigit() and host.isdigit()) \
            or own is None and (None in (flags, cell) or not any(flags)):
        return None
    lo, hi = span
    charge = int(base) + sum(session[lo:hi])
    if own is not None:
        cache, copies = ctx * sum(own[lo:hi]), 0
        layers = charge - cache
    else:
        resident = pool_estimate.arg_value(args, "--kv-resident") or ""
        window = min(ctx, max(int(resident) if resident.isdigit() else 0, vram_fit.KV_RESIDENT_MIN)) if int(host) \
            else ctx
        attn = sum(map(bool, flags[lo:hi]))
        first = next(i for i, f in enumerate(flags) if f)
        states, measured = max(attn, 1), 1 + attn - (lo <= first < hi)
        keys, rope = ctx * INDEX_BYTES, ctx * ROPE_BYTES
        cache = states * ((window if main else ctx) * cell + keys) + rope
        layers = charge - measured * (window * cell + keys) - rope
        copies = states * max(int(facts.get("kv_copies") or 1), 1) * int(host) if main else 0
    if layers < 0:
        return None
    sizes = [g.get("vram_mib") for g in info.get("gpus") or [] if isinstance(g, dict)]
    return {"context": ctx,
            "vram": {"layers_mib": round(layers / 2**20), "cache_mib": round(cache / 2**20),
                     "expert_cache_mib": now.get("expert_cache_mib"), "used_mib": now.get("used_mib"),
                     "total_mib": sum(sizes) if sizes and None not in sizes else None},
            "ram": {"layers_mib": round(sum(arena[lo:hi]) / 2**20), "cache_mib": round(copies / 2**20),
                    "available_mib": now.get("available_mib"), "total_mib": info.get("ram_mib")}}


def free_view(info: dict, spec, facts: dict, node_facts: dict, member: bool) -> dict | None:
    """GET /pool's "free" of a PC: free_now, with "sets_room" true when that reading lowers its room (room's
    arguments), so free memory, not its total or its limit, is what sets it."""
    free = free_now(info, spec)
    return free and {**free, "sets_room": room(info, spec, facts, node_facts, member)
                     != room({**info, "idle": None}, spec, facts, node_facts, member)}


def in_use(g: dict) -> dict[str, dict]:
    """The PCs of `g` (Pool.gather's) the pool asks for /live and judges, by id with their cluster entry: approved,
    with an agent, not taken out of use (off).  Those that do not serve are on standby (Pool.standby_seen)."""
    return {pid: spec for pid, _, spec, ok in g["pcs"] if ok and spec is not None and not off(spec)}


def now_view(p, pid: str, now: float, info: dict | None = None, spec=None) -> dict | None:
    """GET /pool's "now" of a PC in use: the load, temperature, power and used VRAM of the first card the pool uses
    there by its facts `info` and entry `spec` (stage_node.served_gpus; /live lists the cards in nvidia-smi's order),
    the same of each card it uses as "gpus" with its "index", its CPU load and RAM from its last /live
    (Pool.read_lives), each None where not known; {"error": "HTTP N"} when its agent answers without live figures;
    None when it did not answer or was not asked within health.FRESH_S."""
    at, live = p.lives.get(pid, (0.0, None))
    if live is None or now - at > health.FRESH_S:
        return None
    if "error" in live:
        return {"error": str(live["error"])}
    gpus, ram = live.get("gpus"), live.get("ram") if isinstance(live.get("ram"), dict) else {}
    gpus = gpus if isinstance(gpus, list) else []
    use = cards_in_use(info or {}, spec) if (info or {}).get("gpus") else [0]

    def card(i: int) -> dict:
        gpu = gpus[i] if i < len(gpus) and isinstance(gpus[i], dict) else {}
        return {k: health.num(gpu.get(k)) for k in ("util", "temp", "power", "used_mib")}
    return {**card(use[0] if use else len(gpus)), "gpus": [{"index": i, **card(i)} for i in use],
            "cpu_load": health.num(live.get("cpu_load")),
            "ram": {k: health.num(ram.get(k)) for k in ("total_mib", "available_mib")}}

def network(spec) -> str | None:
    """The name of a PC's network, its cluster file entry's (`spec`) "network" text, else None."""
    name = spec.get("network") if isinstance(spec, dict) else None
    return name if isinstance(name, str) else None


def held_model(first: Path) -> dict | None:
    """A model file's name (without the shard part), size, architecture, layers (the trunk's blocks) and each layer's
    experts' arena as room counts it (up, down and, where the model has one, gate of every expert, as tools/iq_pack.py
    packs them; 0 for a block that routes no experts), from its shards' headers alone (gguf_reader.GGUFFile).  "arena"
    is None when no block routes experts, or when one that does lacks an expert tensor the others have or has one not
    in whole blocks.  None for a file that is not a model's first shard, a model with a shard missing, or one with no
    block count."""
    from gguf_reader import GGUFFile
    split = SHARD.fullmatch(first.name)
    shards = oomd_pacer._gguf_split_siblings(first)
    if split and (split[2] != "00001" or len(shards) != int(split[3])):
        return None
    heads = [GGUFFile(s) for s in shards]
    meta = heads[0].metadata
    arch = meta.get("general.architecture")
    blocks = meta.get(f"{arch}.block_count")
    if type(blocks) is not int or blocks < 1:
        return None
    trunk = blocks - int(meta.get(f"{arch}.nextn_predict_layers") or 0)
    parts: dict[int, dict] = {}
    for t in (t for h in heads for t in h.tensors):
        hit = EXPERTS.fullmatch(t.name)
        if hit and int(hit[1]) < trunk:
            parts.setdefault(int(hit[1]), {})[hit[2]] = t.expected_bytes()
    kinds = set().union(*parts.values())
    whole = {"up", "down"} <= kinds and all(set(v) == kinds and None not in v.values() for v in parts.values())
    return {"name": split[1] if split else first.stem, "bytes": sum(size(s) for s in shards), "arch": arch,
            "layers": trunk,
            "arena": ",".join(str(sum(parts.get(b, {}).values())) for b in range(trunk)) if whole else None}


def kv_bound(first: Path, args: list, n: int) -> dict | None:
    """room's K/V facts for the `n` layers of model file `first` before stage_tune reads them, from its header and the
    engine's `args`: with --kv-resident, "layer_kv" (pool_estimate.kv_layers) and as "kv_host_layer" the most a
    layer's pinned K/V copy can take: the engine's qsa_kv_host_layer_bytes in bf16, its widest format, for every cell
    of --max-context (131072 without one, as stage_tune writes it).  The engine may keep a smaller copy or none, but
    only `strata --plan-sizes` tells, and that needs the card, so the larger one is taken.  {} without --kv-resident;
    None when the header does not give the K/V heads' count and size."""
    if "--kv-resident" not in args:
        return {}
    from gguf_reader import GGUFFile
    meta = GGUFFile(first).metadata
    arch = meta.get("general.architecture")
    heads, size = meta.get(f"{arch}.attention.head_count_kv"), meta.get(f"{arch}.attention.key_length")
    heads = max(heads, default=None) if isinstance(heads, list) else heads
    if type(heads) is not int or type(size) is not int:
        return None
    cells = -(-int(pool_estimate.arg_value(args, "--max-context") or 131072) // 4) * 4
    return {"layer_kv": pool_estimate.kv_layers(str(first), n), "kv_host_layer": cells * heads * size * 4 + 1024}


def shard_blocks(path: Path) -> tuple[str, dict[int, list]]:
    """A model shard's fingerprint, as stage_ship.gguf_items makes it, and for each block it holds the byte ranges a
    member needs of it to run that block: the shard's header and the block's tensors."""
    from gguf_reader import GGUFFile
    g = GGUFFile(path)
    with open(path, "rb") as f:
        fp = hashlib.sha256(f.read(g.data_start)).hexdigest()[:32] + f"-{path.stat().st_size}"
    out: dict[int, list] = {}
    for t in g.tensors:
        hit = re.match(r"blk\.(\d+)\.", t.name)
        if hit and t.expected_bytes() is not None:
            out.setdefault(int(hit[1]), [[0, g.data_start]]).append([g.data_start + t.offset, t.expected_bytes()])
    return fp, out


def drive_layers(ask, shards: list, folder: str, n: int) -> list[list[int]]:
    """The layers of `n` a member holds on its drive, as [[first, last], ...] runs: each shard of `shards` (path,
    fingerprint, blocks, as shard_blocks gives them) asked under data_dir/`folder` (`ask(rel)`: its /ranges answer); a
    shard of this PC's size held whole, or shipped from the same copy with every byte of a block, holds that block.
    ValueError for an answer that cannot be used.  The pack and the expert profile are not looked at."""
    held = set(range(n))
    for path, fp, blocks in shards:
        have = ask(f"{folder}/{path.name}")
        if not have.get("ok") or "recorded" not in have:
            raise ValueError(f"no usable answer for {path.name}")
        same = have.get("size") == path.stat().st_size
        got = stage_ship.merge(have.get("ranges") or []) if have.get("fp") in (None, fp) else []
        for block, ranges in blocks.items():
            if not same or have["recorded"] and stage_ship.subtract(stage_ship.merge(ranges), got):
                held.discard(block)
    runs: list[list[int]] = []
    for layer in sorted(held):
        if runs and runs[-1][1] == layer - 1:
            runs[-1][1] = layer
        else:
            runs.append([layer, layer])
    return runs


def probed(exe: str, model: dict, layout: dict, results: dict, est: dict, rooms: dict, now: int,
           current: dict, cards: dict | None = None) -> dict:
    """`est`, the estimate of `layout`, with the planner's own reason why the layout does not fit when it read "needs
    test": the layout asked again with a stand-in GPU time for every PC, each keeping its `rooms` entry (reserve's).
    The cuts are given, so whether it fits rests on RAM and the cuts alone.  A missing link or RAM figure still stops
    it before the planner, and a planner that fails makes it FAILED."""
    if est["why"] != "needs test":
        return est
    stand = {"pcs": {p: {"role": "worker" if i else "main", "layers": 1, "rows_ms": [1.0, 0.0], "pf_layer_ms": 1.0,
                         **rooms.get(p, {})} for i, p in enumerate(layout["pcs"])}}
    got = pool_estimate.estimate(exe, model, layout, results, stand, now, current, cards)
    no = got["why"] == pool_estimate.FAILED or pool_estimate.unfit({"estimate": got})
    return {**est, "why": got["why"]} if no else est


def with_names(why, names: dict[str, str]):
    """A planner's reason (it names a PC by the id it was given) with each id of `names` in it replaced by that PC's
    name; anything that is not text comes back as it is."""
    if not isinstance(why, str) or not names:
        return why
    return re.sub("|".join(map(re.escape, sorted(names, key=len, reverse=True))), lambda m: names[m.group()], why)


def assumed_gpus(est: dict, got: dict, kept: list[str]) -> dict:
    """The PCs of `kept` that took another PC's figure in `got` (Pool.measured's "like"), each with that PC; their GPU
    entries in est's "working" are marked "assumed" with "like" naming it."""
    donors = {p: f["like"] for p, f in (got.get("pcs") or {}).items() if "like" in f and p in kept}
    for w in est["working"]:
        if w["part"] == "gpu" and w["pc"] in donors:
            w.update(source="assumed", like=donors[w["pc"]])
    return donors


def gaps(pcs: list[str], links: list[dict]) -> list[str]:
    """The keys of the pairs of two different PCs of `pcs` that are not neighbours and whose newest link entry is
    missing or has no number (estimate itself lists the neighbours')."""
    out = []
    for i, a in enumerate(pcs):
        for b in (b for b in pcs[i + 2:] if b != a):
            e = next((e for e in reversed(links) if {e["a"], e["b"]} == {a, b}), None)
            if e is None or "error" in e or pool_estimate.link_hop(e, a, b)[0] is None:
                out.append(f"{e['a']}-{e['b']}" if e else f"{a}-{b}")
    return out


def what_if_body(req, g: dict) -> tuple[dict, list, list] | None:
    """A POST /pool/estimate body as (made-up PC entries by id, typed link entries, layouts), or None when it is not
    {"new": [made_up's], "links": [typed_link's], "rows": [{"pcs": [IDS], "cuts": [CUTS]}]} ("new" and "links" may be
    left out): at most MAX_NEW made-up PCs, each pair typed once, 1 to MAX_ROWS rows of 1 to MAX_PCS approved or
    made-up PCs (`g`, Pool.gather's) in chain order with one whole-number cut fewer than the PCs.  Cuts left out (or
    null) are none for one PC and the serving layout's for as many PCs as it has.  "cuts": "best", in one row at most,
    gives a layout whose cuts are None: the planner picks them.  A row's "path" is "chain" (when left out) or "ring",
    a best row's "chain" only."""
    if not isinstance(req, dict):
        return None
    new, links, rows = req.get("new", []), req.get("links", []), req.get("rows")
    if not all(isinstance(x, list) for x in (new, links, rows)) or len(new) > MAX_NEW \
            or not 1 <= len(rows) <= MAX_ROWS:
        return None
    made = {}
    for pc in new:
        got = made_up(pc, {p[0] for p in g["pcs"]} | set(made))
        if got is None:
            return None
        made[got[0]] = got[1]
    known, serving = g["approved"] | set(made), layout_of(g["serving"], g["approved"])
    typed = [typed_link(x, known) for x in links]
    if None in typed or len({frozenset((t["a"], t["b"])) for t in typed}) != len(typed):
        return None
    layouts = []
    for row in rows:
        pcs, cuts = (row.get("pcs"), row.get("cuts")) if isinstance(row, dict) else (None, None)
        if not isinstance(pcs, list) or not 1 <= len(pcs) <= MAX_PCS \
                or not all(type(pc) is str and pc in known for pc in pcs):
            return None
        if cuts is None:
            cuts = [] if len(pcs) == 1 else list(serving["cuts"]) if len(pcs) == len(serving["pcs"]) else None
        path = row.get("path", "chain")
        if cuts != "best" and (not isinstance(cuts, list) or len(cuts) != len(pcs) - 1
                               or not all(type(c) is int for c in cuts)) \
                or path not in ("chain", "ring") or cuts == "best" and path != "chain":
            return None
        layouts.append({"pcs": pcs, "cuts": None if cuts == "best" else cuts, "path": path})
    if sum(x["cuts"] is None for x in layouts) > 1:
        return None
    return made, typed, layouts


def layout_body(req, g: dict, model: str, layers) -> tuple[int, dict | None]:
    """A POST /pool/layout body as (200, pools.json's content), or (400, None) when it is not {"v": 1, "pools": [1 to
    MAX_POOLS {"name": plain once trimmed (pool_members.plain: 1 to NAME_MAX characters, no control character or
    direction mark, since a name reaches the server's log); used once; "model"; "pcs": 1 to MAX_PCS ids; "cuts": one
    fewer than the pool's approved PCs (none without one), rising, from 1 to `layers` - 1 when `layers` is known;
    "path": "chain" or "ring"}], "standby": [ids]} with no id twice, or (409, None) when a pool's model is not `model`
    or an id is not a PC of `g` (Pool.gather's): the page read an older pool.  A PC that is not approved may be in a
    pool or on standby."""
    if not isinstance(req, dict) or req.get("v") != 1:
        return 400, None
    pools, standby = req.get("pools"), req.get("standby", [])
    if not isinstance(pools, list) or not 1 <= len(pools) <= MAX_POOLS or not isinstance(standby, list) \
            or not all(type(x) is str for x in standby):
        return 400, None
    out, names, top = [], set(), layers - 1 if type(layers) is int else math.inf
    for p in pools:
        if not isinstance(p, dict):
            return 400, None
        name, pcs, cuts = p.get("name"), p.get("pcs"), p.get("cuts")
        name = name.strip() if type(name) is str else ""
        if not pool_members.plain(name) or name in names or type(p.get("model")) is not str \
                or not isinstance(pcs, list) or not 1 <= len(pcs) <= MAX_PCS or not all(type(x) is str for x in pcs) \
                or not isinstance(cuts, list) or not all(type(c) is int for c in cuts) \
                or p.get("path") not in ("chain", "ring"):
            return 400, None
        if len(cuts) != max(0, len([x for x in pcs if x in g["approved"]]) - 1) \
                or any(not 1 <= c <= top for c in cuts) or cuts != sorted(set(cuts)):
            return 400, None
        names.add(name)
        out.append({"name": name, "model": p["model"], "pcs": pcs, "cuts": cuts, "path": p["path"]})
    ids = [x for p in out for x in p["pcs"]] + standby
    if len(ids) != len(set(ids)):
        return 400, None
    if any(p["model"] != model for p in out) or not set(ids) <= {p[0] for p in g["pcs"]}:
        return 409, None
    return 200, {"v": 1, "pools": out, "standby": standby}


def spawn_of(svc) -> tuple[str, list, dict, str]:
    """The program (a path with a folder in it is read from the engine's working folder, as the engine is started; a
    pool_estimate.Program, so the planner runs in the engine's environment), arguments, environment and working
    folder ("" for the server's own) of the engine `svc` runs; "" as the program when it runs none."""
    s = getattr(svc.engine, "spawn", None)
    s = s if isinstance(s, tuple) and len(s) > 4 else ("", [], None, None, None)
    cwd = s[2] or ""
    exe = os.path.join(cwd, s[0]) if os.path.dirname(s[0]) else s[0]
    env = s[4] if isinstance(s[4], dict) else dict(os.environ)
    return pool_estimate.Program(exe, env), list(s[1] or []), env, cwd


class Pool:
    """GET /pool for the server `svc`, whose run config names `cluster_file`.  `facts` are the model's planner facts
    that stage_tune.py start saved in the run config ("pool_facts"); without them no pool gets an estimate.  `cuts`
    are the cuts of the chain that serves ("pool_cuts"), see serving_layout.  `config` is the run config as the server
    starts the engine with it, `written` as its file holds it (`config` when not given): when the file's "args" differ
    from its "pool_args" (the engine arguments the facts were read with) by more than the layout_flags, no
    measured figure is handed over.  Its "pool_node_facts" give the model's kv_host_layer for what-if rows.
    `run_config` is that file's path (serve/pool_apply.py writes beside it): an apply.json found there at the start is
    read by cut_off, and an apply that was cut off is said in the log and in GET /pool's "apply"; no worker is
    touched."""

    def __init__(self, svc, cluster_file, facts: dict | None = None, cuts: list | None = None,
                 config: dict | None = None, written: dict | None = None, run_config: Path | None = None):
        self.svc, self.file, self.facts, self.cuts = svc, Path(cluster_file), dict(facts or {}), cuts
        self.config = config or {}
        self.written = self.config if written is None else written
        self.run_config = run_config
        self.lines: list[dict] = []
        self.counted: set = set()
        self.last_row = None
        self.code_ids: set = set()
        self.blocked: str | None = None
        self.seen: dict[str, dict | None] = {}
        self.lock = threading.Lock()
        self.live: dict[str, dict | None] = {}
        self.readings: dict[str, dict] = {}
        self.kinds: dict[str, dict | None] = {}
        self.estimates: dict[str, tuple[str, dict]] = {}
        self.busy, self.asked_at, self.waited, self.bytes, self.read_at = False, 0.0, False, 0, 0.0
        self.file_layers: int | None = None
        self.others: list[dict] = []
        self.headers: dict[Path, tuple[list, dict | None]] = {}
        self.shards: list = []
        self.holds: dict[str, list | None] = {}
        self.file_facts: dict = {}
        self.check = dict(NO_CHECK)
        self.doing: dict | None = None
        self.invite: dict | None = None
        self.untested: set[str] = set()
        self.fetches: dict[str, dict] = {}
        self.jobs: dict[str, dict | None] = {}
        self.copies: dict[str, dict] = {}
        self.copy_stop = threading.Event()
        self.reports: dict[str, dict | None] = {}
        self.gone_seen: tuple[str | None, float, list] = (None, 0.0, [])
        self.workers_seen: tuple[float, list, dict] = (0.0, [], {})
        self.lives: dict[str, tuple[float, dict | None]] = {}
        self.lives_busy, self.lives_at = False, 0.0
        self.serving_seen: list[str] = []
        self.standby_seen: set[str] = set()
        self.names: dict[str, str] = {}
        self.addresses: dict[str, str] = {}
        self.by_members = False
        self.clean: set[str] = set()
        self.removed_seen: tuple | None = None
        self.links_run: tuple | None = None
        self.card_sets: dict[str, list[int]] = {}
        self.recovered = False
        self.apply_state, self.step_at = dict(NO_APPLY), 0.0
        from serve import pool_bench, pool_fastest
        self.bench_state, self.bench_run = pool_bench.cut_off(self), None
        self.fastest_state, self.fastest_run = pool_fastest.cut_off(self), None
        line = cut_off(run_config, self.file) if run_config else None
        if line:
            self.apply_state = {**NO_APPLY, "result": "down", "line": line, "at": int(time.time())}
        self.first = threading.Event()
        self.said: set[str] = set()
        self.estimating = threading.Lock()
        node = self.config.get("pool_node_facts")
        kv = str(node.get("kv_host_layer")) if isinstance(node, dict) else ""
        self.node_facts = {"kv_host_layer": kv} if kv.isdigit() else {}

    def say(self, msg: str) -> None:
        """A line in the server's log, once."""
        if msg not in self.said:
            self.said.add(msg)
            print(f"[strata] pool: {msg}", flush=True)

    def spawn(self) -> tuple[str, list, dict, str]:
        """spawn_of this pool's server."""
        return spawn_of(self.svc)

    def model_file(self) -> Path | None:
        """The engine's --native model file (read from the engine's working folder), None without one."""
        _, args, _, cwd = self.spawn()
        native = pool_estimate.arg_value(args, "--native")
        return Path(cwd, native) if native else None

    def gather(self) -> dict | None:
        """What an answer and the estimates are made of, read now: the PCs as (id, name, cluster entry, approved),
        this PC first with no entry, the serving layout, the pools, the standby list and check.json.  The serving
        layout is this PC and the run config's "pool_members" (the ids stage_tune.py start started, in chain order,
        kept even when one left the cluster file; read in lower case, each once, leaving out this PC's own id, an
        empty one and one that is not text), or without that list every PC while the engine has a --remote-stage
        and this PC alone while it has none (nothing serves on another PC then); the other PCs are on standby.  A PC's
        saved facts take its lender's limit from its facts read now (self.live), so a changed one counts at once.  None
        when the cluster file or this PC's key folder cannot be read.  A node that is not an object reads as one
        without a fingerprint.  The engine's arguments, the run config's members and the cuts are read together
        under self.lock, which an apply holds while it switches them (pool_apply.switch), so a look never mixes two
        layouts.  "main" is the cluster file's "main" block, its "cards" the owner's choice there ("picked" true), else
        the cards its engine runs on (main_runs).  "runs" is what each PC of the serving layout runs on (runs), and
        self.card_sets, which key reads, holds those cards, or a PC's cards in use (cards_in_use) when it serves in no
        layout."""
        with self.lock:
            (_, args, env, _), members, cuts = self.spawn(), self.config.get("pool_members"), self.cuts
        try:
            cluster = json.loads(pool_members.read_text(self.file))
            keys = Path(env.get("STRATA_STAGE_TLS") or cluster.get("tls_dir") or "")
            here = stage_node.own_id(keys)
            nodes = list(enumerate(cluster.get("nodes") or [], 1))
        except (OSError, ValueError, AttributeError, TypeError) as e:
            self.say(f"no pool data: the cluster file or this PC's key folder cannot be read ({e})")
            return None
        try:
            peers = stage_node.fingerprints(stage_node.accepted_certs(keys, ("peers",)))
        except (OSError, ValueError):
            peers = set()
        pcs = [(here, pool_check.MAIN, None, True)]
        for i, n in nodes:
            n = n if isinstance(n, dict) else {}
            fp, name = str(n.get("fingerprint") or "").lower(), pool_check.pc_name(n, i)
            if not fp:
                self.say(f"{name} is left out: the cluster file gives no fingerprint for it")
            elif fp[:16] not in [p[0] for p in pcs]:
                pcs.append((fp[:16], name, stage_node.member_cards(n), fp in peers))
        ids = [here, *dict.fromkeys(m.lower() for m in kept(members, str) if m and m.lower() != here)] \
            if isinstance(members, list) else [p[0] for p in pcs] if "--remote-stage" in args else [here]
        serving = serving_layout(ids, args, cuts)
        pools, standby = read_pools(self.file.parent / "pools.json", serving, self.svc.model,
                                    [p[0] for p in pcs if p[0] not in ids])
        results = pool_check.read_results(self.file.parent / "check.json")
        self.serving_seen, self.names = list(serving["pcs"]), {p[0]: p[1] for p in pcs}
        self.standby_seen = {pid for pid in in_use({"pcs": pcs}) if pid not in serving["pcs"]}
        self.addresses = {f"{spec['host']}:{spec.get('port', 7841)}": pid for pid, _, spec, _ in pcs
                          if isinstance(spec, dict) and spec.get("host")}
        self.by_members = isinstance(members, list)
        for pid, entry in results["pcs"].items():
            if not self.live.get(pid) or not isinstance(entry.get("info"), dict):
                continue
            now, saved = self.live[pid].get("limit"), entry["info"].get("limit")
            if now != saved and any([*(now or {}).values(), *(saved or {}).values()]):
                entry["info"] = {**entry["info"], "limit": now}
        infos = {pid: self.live.get(pid) or (results["pcs"].get(pid) or {}).get("info") or {} for pid, *_ in pcs}
        runs = self.runs(here, args, infos, [p for p in pcs if p[0] in serving["pcs"]])
        main = cluster.get("main") if isinstance(cluster.get("main"), dict) else {}
        main = stage_node.member_cards({**main, "cards": main["cards"] if isinstance(main.get("cards"), list)
                                        else self.main_runs(args), "picked": isinstance(main.get("cards"), list)})
        g = {"keys": str(keys), "here": here, "main": main, "pcs": pcs,
             "serving": serving, "pools": pools, "standby": standby, "approved": {p[0] for p in pcs if p[3]},
             "results": results, "runs": runs}
        self.defaults(g, infos, args, env)
        self.card_sets = {pid: runs[pid][0] if pid in runs else cards_in_use(infos[pid], main if spec is None else spec)
                          for pid, _, spec, _ in g["pcs"]}
        return g

    def defaults(self, g: dict, infos: dict, args, env: dict) -> None:
        """The cards each PC of `g` (gather's) with no pick runs on by default (pool_apply.default_cards, by its facts
        in `infos` and the engine's `args` and `env`), put into `g`: a member's as its entry's "cards" with "picked"
        false when they are not the one card it runs without a default; the main PC's as the "main" block's "cards"
        on an NVIDIA engine, also while it serves alone, as an apply would run it.  A PC of the serving layout is
        weighed in its place there (a relay, its layers, the last up to the model file's layer count, as
        stage_tune.prepare reads it; this PC alone with every layer, as pool_apply.one_pc counts them); one on standby
        as if it came last, its layers not known.
        g["cards_why"] holds, by id, the line that says why a PC stays on one card although two could serve, or, for
        a main PC whose owner picked two, what its engine turns off there (MAIN_OFF), or while it serves alone why an
        apply runs it on the larger alone (also pool_apply.several's line).  A main PC alone that an apply would take
        from two cards to one is given the larger."""
        from serve import pool_apply
        serving, layers, why, tier = g["serving"], self.file_layers, {}, stage_tune.takes_tier(self.config)
        edges = dict(zip(serving["pcs"], zip([0, *serving["cuts"]], [*serving["cuts"], layers]))) \
            if serving["pcs"][1:] else {g["here"]: (0, self.facts.get("layers") or layers)}
        alone = not serving["pcs"][1:] and not tier and self.config.get("backend") not in ("hip", "sycl")
        keeps = pool_apply.main_keeps(self, args, env, alone)
        for n, (pid, name, spec, ok) in enumerate(g["pcs"]):
            if spec is None and not g["main"]["picked"] and self.config.get("backend") not in ("hip", "sycl"):
                one = g["main"]["cards"]
                if alone and edges[pid][1] and len(one or []) > 1:
                    one = cards_in_use(infos[pid], g["main"])[-1:] or one
                g["main"]["cards"], line = pool_apply.default_cards(infos[pid], one, name, False, args,
                                                                    keeps, span=None if tier else edges.get(pid))
            elif spec is None and alone:
                pick = cards_in_use(infos[pid], g["main"])
                cards, line = pool_apply.default_cards(infos[pid], pick[-1:], name, False, args, span=edges[pid],
                                                       pick=pick)
                line = line or (pool_apply.several(infos[pid], pick) or
                                (pool_apply.MAIN_OFF if keeps and len(cards) > 1 else "")).format(pc=name, what=keeps)
            elif spec is None and keeps and len(cards_in_use(infos[pid], g["main"])) > 1:
                line = pool_apply.MAIN_OFF.format(pc=name, what=keeps)
            elif spec is not None and not isinstance(spec.get("cards"), list):
                one = cards_in_use(infos[pid], spec)
                cards, line = pool_apply.default_cards(infos[pid], one, name, True, args,
                                                       relay=pid in edges and pid != serving["pcs"][-1],
                                                       span=edges.get(pid))
                g["pcs"][n] = (pid, name, {**spec, "cards": cards, "picked": False}, ok) if cards != one else \
                    g["pcs"][n]
            else:
                line = None
            why.update({pid: line} if line else {})
        g["cards_why"] = why

    def runs(self, here: str, args, infos: dict, serving: list) -> dict[str, tuple[list, list]]:
        """The cards each PC runs its layers on, in the order they run, and the cuts between them, by id: this PC's from
        its engine's `args` (main_ran cut to the cards its split runs, engine_cards, and the --layer-split values, less
        the pool's cut beside a remote stage; without one the cuts the engine said it runs at its last start, its
        terminal_stages, when its log gives them, on the cards in the order the server started them, svc.gpus), each
        member of `serving` (Pool.gather's PCs that serve) from its entry in the nodes.json beside the run config
        ("gpu", else the card its agent picks by its facts in `infos`, and "split").  A member that file does not name
        is left out."""
        mine = infos.get(here, {}).get("gpus")
        said = [s["layer_start"] for s in getattr(self.svc.engine, "terminal_stages", None) or []][1:]
        cards = engine_cards(self.main_ran(mine if isinstance(mine, list) else []), args, self.config)
        if "--remote-stage" in args:
            out = {here: (cards, split_values(args)[:-1])}
        else:
            order = list(getattr(self.svc, "gpus", None) or [])
            out = {here: (order if said and sorted(order) == sorted(cards) else cards, said or split_values(args))}
        try:
            nodes = json.loads((self.run_config.parent / "nodes.json").read_text(encoding="utf-8"))
        except (OSError, ValueError, AttributeError):
            nodes = []
        agents = {stage_node.agent_url(str(spec.get("agent") or "")): pid for pid, _, spec, _ in serving if spec}
        for s in [s for s in nodes if isinstance(s, dict)] if isinstance(nodes, list) else []:
            pid = agents.get(stage_node.agent_url(str(s.get("agent") or "")))
            if pid:
                gpus = infos[pid].get("gpus") if isinstance(infos[pid].get("gpus"), list) else []
                ran = s["gpu"] if isinstance(s.get("gpu"), list) else \
                    stage_node.served_gpus(gpus, None, stage_node.lent_cards(infos[pid]))
                out[pid] = (ran, s["split"] if isinstance(s.get("split"), list) else [])
        return out

    def main_links(self, gpus: list) -> dict[str, list]:
        """stage_node.card_links of this PC (its cards `gpus`), kept beside the cluster file, with the transfer speeds
        its engine printed at the start of its current run (the first LINK_HEAD bytes of its log from where the run
        began) added: CUDA n is the nth card it runs on (main_ran).  A run is read until they are
        found, its first LINK_HEAD bytes are written or the engine is up (it prints them before)."""
        e = self.svc.engine
        run = (getattr(e, "log_path", None), getattr(e, "log_start", None))
        found, head = {}, b""
        if run != self.links_run and run[0] and isinstance(run[1], int):
            try:
                with open(run[0], "rb") as f:
                    f.seek(run[1])
                    head = f.read(LINK_HEAD)
                found = stage_node.probe_links(head.decode("utf-8", "replace"), self.main_ran(gpus))
            except OSError:
                pass
            self.links_run = run if found or len(head) == LINK_HEAD or self.svc.loaded() else None
        return stage_node.card_links(self.file.parent / stage_node.LINKS_FILE, found, gpus)

    def main_ran(self, gpus: list) -> list[int]:
        """The cards of `gpus` (this PC's) its engine runs on, CUDA's order: its run config's "gpu" as written
        (main_cards), the numbers this PC has; else CUDA 0's card (stage_node.served_gpus)."""
        return [i for i in self.main_cards() or [] if 0 <= i < len(gpus)] or stage_node.served_gpus(gpus)

    def running(self, g: dict, pid: str, spec):
        """A PC's entry `spec` with the cards it runs now as its "cards": this PC's by its engine's arguments
        (main_runs), a member of the serving layout's by nodes.json (g["runs"]); any other PC's entry as it is."""
        if pid == g["here"]:
            return {**(spec or {}), "cards": self.main_runs(self.spawn()[1])}
        return {**spec, "cards": g["runs"][pid][0]} if pid in (g.get("runs") or {}) else spec

    def main_runs(self, args) -> list[int] | None:
        """The cards this PC's engine runs on with `args`: its run config's (main_cards) cut to those its split runs
        (engine_cards); None when it names none."""
        return engine_cards(self.main_cards() or [], args, self.config) or None

    def main_cards(self) -> list[int] | None:
        """The cards this PC's engine runs on, as nvidia-smi numbers them: its run config's "gpu" (engines.gpu_list);
        None when it names none (the engine then runs on CUDA 0's card, stage_node.served_gpus' choice)."""
        return gpu_list(self.config) or None

    def facts_for(self, layout: dict, g: dict, off: dict) -> dict:
        """self.facts with the row sizes `layout` would run with once applied, from the model's own fp32 sizes when its
        facts give them ("rows", pool_estimate.no_pack_facts).  The run config's env decides, less a bf16 that start
        wrote itself (noted as "pool_rows"), plus bf16 rows where apply would add them for the layout's PCs
        (stage_tune.off_lan_rows).  So a format the person set stays theirs, and the row sizes the facts were read
        with do not carry over to another layout.  `off` keeps each host's answer, since off_lan_rows may look a name
        up, so one estimate call or refresh asks about each host once.  Not for the serving layout, which is priced
        with self.facts, the facts its engine was started with."""
        env = self.written.get("env") if isinstance(self.written.get("env"), dict) else {}
        if env.get("STRATA_REMOTE_ROWS") == self.written.get("pool_rows"):
            env = {k: v for k, v in env.items() if k != "STRATA_REMOTE_ROWS"}
        hosts = [spec["host"] for pid, _, spec, _ in g["pcs"]
                 if pid in layout["pcs"] and isinstance(spec, dict) and spec.get("host")]
        for host in hosts:
            if host not in off:
                off[host] = stage_tune.off_lan_rows(env, [host])
        if any(off[host] for host in hosts):
            env = {**env, "STRATA_REMOTE_ROWS": "bf16"}
        rows = self.facts.get("rows") or {}
        return {**{k: v for k, v in self.facts.items() if k not in ROW_KEYS}, **rows,
                **pool_estimate.row_facts({**os.environ, **env}, rows)}

    def request_sizes(self) -> dict:
        """The reference requests' token counts for the model: from its facts ("requests"), before those are read from
        its file's family (pool_estimate.FAMILY_REQUESTS), else pool_estimate.REQUESTS."""
        return self.facts.get("requests") or self.file_facts.get("requests") or pool_estimate.REQUESTS

    def mostly_one_row(self) -> bool:
        """Whether most decode windows of the model have one row: its facts say nothing is drafted, or it has no pack
        (its facts have "rows", pool_estimate.no_pack_facts), and then its engine only drafts repeated text in a
        pool."""
        return self.facts.get("window_rows") == 1 or "rows" in self.facts

    def applied(self, pool: dict, g: dict) -> bool:
        """Whether `pool` is the layout that serves."""
        return pool["model"] == self.svc.model and layout_of(pool, g["approved"]) == layout_of(g["serving"],
                                                                                           g["approved"])

    def kind_now(self, entry: dict, here: str) -> str | None:
        """The kind of one of this PC's links as seen from here now, else None."""
        other = entry["b"] if entry["a"] == here else entry["a"] if entry["b"] == here else None
        return (self.kinds.get(other) or {}).get("kind") if other else None

    def links(self, g: dict) -> list[dict]:
        """The latest check.json entry of each pair of the PCs."""
        ids, latest = {p[0] for p in g["pcs"]}, {}
        for e in g["results"]["links"]:
            if e.get("a") in ids and e.get("b") in ids:
                latest[frozenset((e["a"], e["b"]))] = e
        return list(latest.values())

    def found(self, pool: dict, g: dict) -> dict:
        """A pool's "estimate" and "measured" as make_estimates kept them for its layout, both None for a pool of
        another model."""
        key, ours = json.dumps(layout_of(pool, g["approved"])), pool["model"] == self.svc.model
        return {"estimate": self.estimates.get(key, (None, None))[1] if ours else None,
                "measured": self.seen.get(key) if ours else None}

    def workers(self, g: dict) -> dict:
        """GET /pool's serving "workers" and "line".  "workers": for each PC of the serving layout but this one, what
        its agent's /info said at the last look about the worker on its cluster entry's port: "runs", "gone" (it
        answered and runs none there), "silent" (it did not answer) or "unknown" (an agent too old to list its
        workers, a PC not in the cluster file, no look since the last apply ended, an apply running, which stops
        workers on purpose, a look older than LOOK_KEPT_S, three looks' time, or, with a run config from before
        "pool_members", a PC past the members its cuts are for, which holds no layers).  "line": NO_WORKER for the PCs
        whose worker is gone, then for the silent ones NO_REACH when the main engine says its chain is broken
        (chain_broken), else NO_ANSWER; None without either.  "not_serving": whether requests are refused for it, as
        worker_gone refuses them (a worker gone, or a silent PC and a broken chain).  A gone worker also puts the
        command that starts the workers in the server's log.  Nothing is refused or cut here (worker_gone weighs it)."""
        specs, names = {p[0]: p[2] for p in g["pcs"]}, {p[0]: p[1] for p in g["pcs"]}
        at, fresh = self.read_at, self.fresh()
        out, held = {}, g["serving"]["pcs"][1:]
        if "pool_members" not in self.config:
            held = held[:len(g["serving"]["cuts"])]
        for pid in g["serving"]["pcs"][1:]:
            spec, report = specs.get(pid), self.reports.get(pid, {})
            ports = (report or {}).get("workers")
            if not fresh or spec is None or pid not in held:
                out[pid] = "unknown"
            elif report is None:
                out[pid] = "silent"
            elif ports is None:
                out[pid] = "unknown"
            else:
                out[pid] = "runs" if str(spec.get("port", 7841)) in map(str, ports) else "gone"
        gone, silent = ([names[pid] for pid, state in out.items() if state == kind] for kind in ("gone", "silent"))
        if gone and self.run_config:
            self.say(f"no worker runs on {', '.join(gone)}: start the agent of every worker that does not answer, then "
                     f"run: {restart_command(self.file, self.run_config)}")
        broken = bool(silent) and self.chain_broken()
        lines = [NO_WORKER.format(pcs=", ".join(gone)) if gone else "",
                 (NO_REACH if broken else NO_ANSWER).format(pcs=", ".join(silent)) if silent else ""]
        self.gone_seen = (lines[0] or None, at, silent)
        self.workers_seen = (at, list(g["serving"]["pcs"]), out)
        return {"workers": out, "line": " ".join(x for x in lines if x) or None, "not_serving": bool(gone) or broken}

    def stale_limits(self, g: dict) -> set[str]:
        """The PCs of the serving layout whose worker runs with another --vram-reserve-mib or on other cards than an
        apply would start it with now (stage_node.vram_reserve of the owner's VRAM limit and the cards in use, as
        stage_tune.prepare adds them, against the nodes.json beside the run config; an entry without "gpu" ran on the
        default card, and facts that list no card at the moment do not count): a limit or the cards changed since the
        load.  This PC too when the cards it runs on (Pool.runs) are not its pick or default (the "main" block's), in
        any order, or while it serves alone those of its pick an apply would run (pool_apply.main_default; on an AMD or
        Intel engine the largest).  For an engine that
        takes_tier the cards are those an apply would run, in their order (stage_tune.tier_cards, also alone), and one
        that only holds experts now but would not then, or the other way round, is stale too; alone with no pick it
        serves as its run config says, stale for its cards only with an idle_card.  Only this PC without that file."""
        from serve import pool_apply
        here, ran = g["here"], (g.get("runs") or {}).get(g["here"])
        info = self.live.get(here) or (g["results"]["pcs"].get(here) or {}).get("info") or {}
        want = cards_in_use(info, g.get("main"))
        alone, tier = g["serving"]["pcs"] == [here], stage_tune.takes_tier(self.config)
        picked = (g.get("main") or {}).get("picked") or idle_card(self.config, self.spawn()[1])
        pair = stage_tune.tier_cards(self.config, g.get("main"), info.get("gpus") or [], want, self.facts,
                                     None if alone else (g["serving"]["cuts"] or [None])[0])
        if alone and picked and not tier and self.config.get("backend") not in ("hip", "sycl"):
            want = pool_apply.main_default(self, info, want, (0, self.facts.get("layers") or self.file_layers), want,
                                           True)
        elif alone and picked:
            want = want[-1:]
        want = pair or want
        moved = ran and (ran[0] != want or bool(pair) != ("--peer-device" in self.spawn()[1]) if tier else
                         set(ran[0]) != set(want))
        main = {here} if moved and info.get("gpus") and (picked or not alone or not tier) else set()
        try:
            nodes = json.loads((self.run_config.parent / "nodes.json").read_text(encoding="utf-8"))
            agents = {stage_node.agent_url(str(spec.get("agent") or "")): (pid, spec) for pid, _, spec, _ in g["pcs"]
                      if spec is not None and pid in g["serving"]["pcs"]}
            out = set(main)
            for s in nodes:
                pid, spec = agents.get(stage_node.agent_url(str(s.get("agent") or "")), (None, None))
                if spec is None:
                    continue
                info = self.live.get(pid) or (g["results"]["pcs"].get(pid) or {}).get("info") or {}
                extra, cards = list(spec.get("extra") or []), cards_in_use(info, spec)
                want = extra + stage_node.vram_reserve(extra, spec.get("max_vram_mib"), info.get("gpus") or [],
                                                       cards=cards)
                ran = s.get("gpu") or stage_node.served_gpus(info.get("gpus") or [])
                if flags(s.get("extra")).get("--vram-reserve-mib") != flags(want).get("--vram-reserve-mib") \
                        or info.get("gpus") and ran != cards:
                    out.add(pid)
            return out
        except (OSError, ValueError, TypeError, AttributeError):
            return main

    def fresh(self) -> bool:
        """Whether the agents' last look may judge the workers: no apply runs, the look began after the last apply
        ended and it is younger than LOOK_KEPT_S."""
        s = self.apply_state
        return not s["running"] and self.read_at >= (s["at"] or 0) and time.time() - self.read_at < LOOK_KEPT_S

    def worker_gone(self) -> str | None:
        """While the look workers last judged from is still the latest and fresh: its NO_WORKER line when a worker of
        the serving layout is gone, or NO_REACH for the PCs whose agent did not answer when the main engine says its
        chain is broken too (chain_broken), so a request cannot be answered.  Else None: a worker whose agent alone
        went away may still answer."""
        line, at, silent = self.gone_seen
        if at != self.read_at or not self.fresh():
            return None
        return line or (NO_REACH.format(pcs=", ".join(silent)) if silent and self.chain_broken() else None)

    def chain_broken(self) -> bool:
        """Whether the main engine itself says it cannot reach its worker: it said within LOST_S that a request waits
        for it (INFO remote_stage_wait=), its last link error came after its last READY, or it never said READY in
        this server's life and is not running (a server started while a worker was down)."""
        e, now = self.svc.engine, time.time()
        wait, err, ready = (getattr(e, k, None) for k in ("stage_wait_at", "stage_err", "ready_at"))
        lost = bool(wait and now - wait < LOST_S) or bool(err and err[1] > (ready or 0))
        return lost or (ready is None and not self.svc.loaded())

    def view(self, live: bool = False) -> dict | None:
        """The answer of GET /pool, None when there is no pool data.  It waits up to FIRST_WAIT_S for a look under way
        that has news, so its estimate is the one POST /pool/estimate gives and a worker reads "runs" after an apply,
        and then gathers again, so the whole answer uses the facts just read.
        "cards_per_pc" is how many graphics cards a PC may use in a pool (stage_node.CARDS_PER_PC), "checkpoints"
        whether the engine keeps conversation checkpoints
        (checkpoints), which a member on several cards cannot serve.  "serving" is the layout that serves now, in a
        pool's shape without a name, also when no saved pool equals it, with what the members' agents say of its
        workers (workers).  Each PC's "room" is room's, from its facts now (its agent's last answer, else its
        check.json facts, as pc_view shows them), so a check's verdict does not outlive the facts it was made from,
        its "limit" the most VRAM and RAM the pool may use there (limits: the lower of its lender's and the owner's),
        its "free" what its agent last read free there (free_view), its "cap" the owner's alone, "off" whether the owner
        took it out of use (off), its "network" the name of its network (network), "has_model" whether it holds the
        model (this PC, or a member whose cluster entry names it; an apply copies any other the layers it gives it), its
        "fetch" its model download (members.fetch_view) and its "copy" the layers an apply copies to it
        (serve/pool_copy.py's copy):
        {"state": "copying", "layers": [FIRST, LAST], "from": the sending PC's name, "done_bytes", "total_bytes"},
        {"state": "failed", "layers", "from", "line"}, or null.  The serving model's "layers" are its facts', else
        counted from its file (refresh), so a pool of one PC can be laid out by hand.  Before the facts give the
        experts' sizes, "room" is counted from the model file's headers (room_facts).  "holds" is what holds_of read at
        the last look, absent when not known.  "use" is the memory a PC's layers of the serving layout take (uses),
        absent on a PC that holds none or when it is not known.  "other_models" are the other models this PC holds
        (held), with each PC's room for one by the same rule from its experts' sizes alone (no pinned K/V copies), or
        "rooms" null when its file does not give those.  A PC's "stale_limit" is true when its worker of the serving
        layout runs with an older limit (stale_limits).  "cards_by" says who picked its cards: "owner", "fastest" or
        None (the default card).  With a model whose engine takes_tier this PC has "expert_card", the owner's choice for
        the experts (stage_tune.expert_choice: a card, "none" or None, the pool picks).  This PC also has "drive_read"
        (drive_read) and "memory" (memory), and "drive_never" true when the engine never reads from the drive, whatever
        its switch says. "fastest_run" follows the job of "Test and find the fastest setup" (serve/pool_fastest.py's
        shown) and "fastest" is the setup it last found, or None (its saved)."""
        from serve import pool_apply, pool_bench, pool_fastest
        g = self.gather()
        if g is None:
            return None
        self.ask(g)
        if live:
            self.ask_lives(g)
        if not self.waited or self.busy and self.news():
            self.waited = True
            self.first.wait(FIRST_WAIT_S)
            g = self.gather() or g
        now, live, here, invite = int(time.time()), dict(self.live), g["here"], self.invite
        serving = {"model": self.svc.model, **g["serving"]}
        facts = {pid: (live.get(pid) or (g["results"]["pcs"].get(pid) or {}).get("info") or {},
                       g.get("main") if spec is None else spec) for pid, _, spec, _ in g["pcs"]}
        held = {pid: (f[0], self.running(g, pid, f[1])) for pid, f in facts.items()}
        stale, uses, spans = self.stale_limits(g), self.uses(g, held), \
            self.spans(g, self.facts.get("layers") or self.file_layers)
        takes = stage_tune.takes_tier(self.config)
        tier = takes and "--peer-device" in self.spawn()[1]
        others = [{"name": m["name"], "layers": m["layers"], "bytes": m["bytes"],
                   "rooms": {pid: room(*f, {"layers": m["layers"], "layer_arena_bytes": m["arena"]}, {}, pid != here)
                             for pid, f in facts.items()} if m["arena"] else None} for m in self.others]
        return {"v": 1, "self": here, "cards_per_pc": stage_node.CARDS_PER_PC,
                "checkpoints": checkpoints(self.spawn()[1]), "check": dict(self.check),
                "pcs": [{**pc_view(pid, name, g["results"]["pcs"].get(pid), live.get(pid), ok,
                                   pid == here or live.get(pid) is not None, now, facts[pid][1]),
                         "cards": cards_view(*facts[pid], spans.get(pid), pid == here,
                                             *(g.get("runs") or {}).get(pid, (None, None)), pid == here and tier),
                         "room": room(*facts[pid], *self.room_facts(), pid != here),
                         **({"holds": self.holds[pid]} if self.holds.get(pid) is not None else {}),
                         **({"use": uses[pid]} if uses.get(pid) is not None else {}),
                         "limit": limits(*facts[pid]),
                         "free": free_view(*facts[pid], *self.room_facts(), pid != here),
                         "cap": limits({}, spec), "off": off(spec),
                         "network": network(facts[pid][1]), "has_model": spec is None or bool(spec.get("model")),
                         "fetch": members.fetch_view(self, pid), "copy": self.copies.get(pid),
                         "stale_limit": pid in stale, "now": now_view(self, pid, now, *held[pid]),
                         "cards_by": (facts[pid][1] or {}).get("cards_by"),
                         **({"cards_why": g["cards_why"][pid]} if pid in g.get("cards_why", {}) else {}),
                         **({"expert_card": stage_tune.expert_choice(facts[pid][1], cards_in_use(*facts[pid]))}
                            if pid == here and takes else {}),
                         **({"drive_never": True} if pid == here and nemochonk_kind.is_nemochonk(self.config) else {}),
                         **({"drive_read": drive_read(g.get("main"), self.config),
                             "memory": memory(*facts[pid], *self.room_facts())} if pid == here else {})}
                        for pid, name, spec, ok in g["pcs"]],
                "links": [link_view(e, self.kind_now(e, here), now) for e in self.links(g)],
                "models": [{"name": self.svc.model, "layers": self.facts.get("layers") or self.file_layers,
                            "bytes": self.bytes or None}],
                "other_models": others,
                "pools": [{**p, "applied": self.applied(p, g), **self.found(p, g)} for p in g["pools"]],
                "serving": {**serving, **self.found(serving, g), **self.workers(g)},
                "standby": g["standby"], "on_standby": [p[0] for p in g["pcs"] if p[0] in self.standby_seen],
                "apply": pool_apply.shown(self),
                "bench": pool_bench.shown(self),
                "fastest_run": pool_fastest.shown(self),
                "fastest": pool_fastest.saved(self),
                "waiting": members.waiting(self, g),
                "invite": {"until": invite["until"], "many": invite["inv"].many,
                           "joined": invite["inv"].joins} if invite else None,
                "protection": ["tls", *members.proven(self, g), "relay", *(["api_key"] if self.svc.api_key else [])]}

    def uses(self, g: dict, facts: dict) -> dict[str, dict | None]:
        """memory_use of each PC of the serving layout that holds layers and is in the cluster file, by id, from its
        facts (`facts`, view's, each entry's "cards" the ones it runs, Pool.running) and its reading now, for the
        running engine's context, else the run config's --max-context, over the layers spans gives it and the cards
        the pool uses there (used_gpus, as pc_view shows them).  This PC's expert cache is the running engine's (its
        INFO line), a worker's its agent's (reading)."""
        e, args = self.svc.engine, self.spawn()[1]
        ctx = str(getattr(e, "max_context", 0) or pool_estimate.arg_value(args, "--max-context"))
        ctx = int(ctx) if ctx.isdigit() else None
        cache = (getattr(e, "info", None) or {}).get("expert_cache_mib") if self.svc.loaded() else None
        out = {}
        for pid, (a, b) in self.spans(g, self.facts.get("layers")).items():
            if pid not in facts:
                continue
            (info, spec), main = facts[pid], pid == g["here"]
            card = used_gpus(info, spec)
            now = {**self.readings.get(pid, {}), **({"expert_cache_mib": cache} if main else {})}
            out[pid] = memory_use({**info, "gpus": card}, now, self.facts, self.node_facts, args, ctx, (a, b), main)
        return out

    def spans(self, g: dict, layers: int | None) -> dict[str, list]:
        """The layers [FIRST, END) each PC of the serving layout holds, by id, the last up to the model's `layers`.
        Without "pool_members" the PCs past the cuts hold no layers (as workers counts them); cuts that do not give
        each PC its own range give no PC any."""
        pcs, cuts = g["serving"]["pcs"], g["serving"]["cuts"]
        if "pool_members" not in self.config:
            pcs = pcs[:len(cuts) + 1]
        if len(cuts) != len(pcs) - 1:
            return {}
        edges = [0, *cuts, layers]
        return {pid: [a, b] for pid, a, b in zip(pcs, edges, edges[1:])}

    def room_facts(self) -> tuple[dict, dict]:
        """The model and node facts room counts with: the saved ones once they give the experts' sizes, else those of
        the model file's headers with the most its K/V copies can take (read_shards, at a look), ({}, {}) without
        either."""
        if self.facts.get("layer_arena_bytes"):
            return self.facts, self.node_facts
        return self.file_facts, {k: v for k, v in self.file_facts.items() if k == "kv_host_layer"}

    def holds_of(self, pid: str, spec: dict | None, g: dict) -> list | None:
        """The layers PC `pid` holds on its drive: every layer for this PC (`spec` None), else drive_layers over its
        agent's /ranges for the shards of self.shards under the folder its cluster entry's "model" names (the main
        PC's own model when it names none or another one, as an apply copies it: pool_copy.model_for).  None when that
        cannot be told."""
        from serve import pool_copy
        n = self.facts.get("layers") or self.file_layers
        if not n:
            return None
        if spec is None:
            return [[0, n - 1]]
        try:
            if not self.shards:
                return None
            model = pool_copy.model_for(self.written, spec.get("model"))
            node = members.node(g["keys"], spec)
            return drive_layers(lambda rel: node.call(f"/ranges?path={urllib.parse.quote(rel)}",
                                                      timeout=stages.AGENT_TIMEOUT_S),
                                self.shards, f"models/{model['dir']}", n)
        except (SystemExit, OSError, ValueError, TypeError, KeyError, AttributeError):
            return None

    def occupy(self, what: str) -> dict | None:
        """What the pool is busy with, kept here alone (a link test "check", an apply "apply", a members action
        "members", a benchmark "bench", a comparison "compare", the fastest setup's job "fastest"): set to `what` when
        it is busy with nothing, and its token returned, held until free(token); None while it is busy."""
        with self.lock:
            if self.doing is not None:
                return None
            self.doing = {"what": what}
            return self.doing

    def free(self, token: dict) -> None:
        """The pool busy with nothing again, when `token` is what it was busy with."""
        with self.lock:
            if self.doing is token:
                self.doing = None

    def busy_answer(self) -> tuple[int, dict]:
        """The 409 for what the pool is busy with."""
        kind, line = BUSY.get((self.doing or {}).get("what"), BUSY["apply"])
        return 409, {"error": {"type": kind, "message": line}}

    def start_apply(self, req, local: bool = False) -> tuple[int, dict]:
        """POST /pool/apply (serve/pool_apply.py's start); `local`: sent by a PC that may manage the pool
        (members.refusal)."""
        from serve import pool_apply
        return pool_apply.start(self, req, local)

    def start_bench(self, req, local: bool = False) -> tuple[int, dict]:
        """POST /pool/bench (serve/pool_bench.py's start); `local` as start_apply's."""
        from serve import pool_bench
        return pool_bench.start(self, req, local)

    def cancel_bench(self, req) -> tuple[int, dict]:
        """POST /pool/bench/cancel (serve/pool_bench.py's cancel); the body is not read."""
        from serve import pool_bench
        return pool_bench.cancel(self)

    def start_fastest(self, req, local: bool = False) -> tuple[int, dict]:
        """POST /pool/fastest (serve/pool_fastest.py's start); `local` as start_apply's."""
        from serve import pool_fastest
        return pool_fastest.start(self, req, local)

    def cancel_fastest(self, req) -> tuple[int, dict]:
        """POST /pool/fastest/cancel (serve/pool_fastest.py's cancel); the body is not read."""
        from serve import pool_fastest
        return pool_fastest.cancel(self)

    def cancel_copy(self, req) -> tuple[int, dict]:
        """POST /pool/copy/cancel (serve/pool_copy.py's cancel); the body is not read."""
        from serve import pool_copy
        return pool_copy.cancel(self)

    def bench_history(self) -> tuple[int, dict]:
        """GET /pool/history (serve/pool_bench.py's history)."""
        from serve import pool_bench
        return pool_bench.history(self)

    def bench_share(self, at) -> tuple[int, dict]:
        """GET /pool/share?at=AT (serve/pool_bench.py's share)."""
        from serve import pool_bench
        return pool_bench.share(self, at)

    def manage_members(self, req) -> tuple[int, dict]:
        """POST /pool/members (serve/members.py's act)."""
        return members.act(self, req)

    def ask(self, g: dict) -> None:
        """Every PC's facts and the estimates, on a thread, at most every stages.AGENT_EVERY_S; a call while one runs
        does nothing."""
        now = time.time()
        with self.lock:
            if self.busy or now - self.asked_at < stages.AGENT_EVERY_S:
                return
            self.busy, self.asked_at = True, now
            self.first.clear()
        threading.Thread(target=self.refresh, args=(g,), daemon=True, name="pool-agents").start()

    def newest(self):
        """The id of the server's last finished request, None without one."""
        rows = getattr(self.svc, "history", None)
        return rows[-1].get("id") if rows and isinstance(rows[-1], dict) else None

    def news(self) -> bool:
        """Whether the look under way has more to show than the last one: an apply ended since that one began, or a
        request has finished."""
        s = self.apply_state
        return not s["running"] and self.read_at < (s["at"] or 0) or self.newest() != self.last_row

    def read_lives(self, g: dict) -> None:
        """GET /live of every PC of `g` in use (in_use: serving and on standby), all at once, each through its agent's
        gate (stages.live_gate: an answer another caller got within stages.LIVE_KEEP_S is given again), kept in
        self.lives with when it was read: the answer, {"error": "HTTP N"} from an agent that answers without live
        figures, None when it did not answer.  /live starts no process on the PC and writes no log line there.  A PC
        out of use is neither asked nor kept."""
        targets = in_use(g)
        with self.lock:
            self.lives = {pid: v for pid, v in self.lives.items() if pid in targets}

        def ask(spec: dict) -> dict | None:
            got = members.call(g["keys"], spec, "/live")
            error = re.match(r"HTTP \d+", str(got.get("error")))
            if got.get("unanswered"):
                return None
            return got if got.get("ok", True) else {"error": error[0] if error else "error"}

        def read(pid: str, spec: dict) -> None:
            got = stages.live_gate(stage_node.agent_url(str(spec.get("agent") or "")), lambda: ask(spec))
            with self.lock:
                self.lives[pid] = got
        threads = [threading.Thread(target=read, args=(pid, spec), daemon=True) for pid, spec in targets.items()]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    def ask_lives(self, g: dict) -> None:
        """read_lives on a thread when the last one began LIVES_EVERY_S ago or more and none runs: GET /pool asks it
        only for the Monitor (live=1), so its PCs on standby show figures a few seconds old."""
        with self.lock:
            if self.lives_busy or time.time() - self.lives_at < LIVES_EVERY_S:
                return
            self.lives_busy, self.lives_at = True, time.time()

        def run():
            try:
                self.read_lives(g)
            finally:
                self.lives_busy = False
        threading.Thread(target=run, daemon=True, name="pool-lives").start()

    def health_log(self, n) -> tuple[int, dict]:
        """GET /pool/log?n=N (serve/health.py's log_view)."""
        return 200, self.svc.stages.health.log_view(n)

    def watch(self) -> None:
        """The server's own look at the agents (watched) started on a thread that ends with the server."""
        threading.Thread(target=self.watched, daemon=True, name="pool-watch").start()

    def watched(self) -> None:
        """FIRST_WAIT_S after the start, then every stages.AGENT_EVERY_S, while this is the server's pool and it is not
        shutting down: the agents asked (ask, one look at a time) while a layout with other PCs serves and the pool is
        busy with nothing, so a gone worker is known (worker_gone) without the page open."""
        wait = FIRST_WAIT_S
        while True:
            time.sleep(wait)
            wait = stages.AGENT_EVERY_S
            if self.svc.pool is not self or self.svc.draining:
                return
            try:
                g = self.gather()
                if g and g["serving"]["pcs"][1:] and self.doing is None:
                    self.ask(g)
            except Exception as e:
                self.say(f"the look at the workers failed: {e!r}")

    def refresh(self, g: dict) -> None:
        """Sums the model's files (the --native file and the other parts of its split) and counts its layers from them
        once (stage_tune.model_layers, as a first layout counts them), asks every PC at once and judges the serving
        layout's workers from those answers (workers, so worker_gone follows each look), hands the members'
        certificates out (members.after_reads), gathers what the serving chain measured, then makes the
        estimates."""
        try:
            model = self.model_file()
            self.bytes = sum(size(p) for p in oomd_pacer._gguf_split_siblings(model)) if model else 0
            if model and self.file_layers is None and model.exists():
                try:
                    self.file_layers = stage_tune.model_layers(str(model))[0]
                except Exception as e:
                    self.say(f"the model's layers cannot be counted from its file: {e!r}")
            try:
                self.others = self.held(model) if model else []
            except OSError as e:
                self.say(f"the other models this PC holds cannot be listed: {e}")
            try:
                self.read_shards(model)
            except Exception as e:
                self.say(f"the model's file cannot be read for the layers each PC holds: {e!r}")
            members.recover_once(self, g)
            before, started, row = members.removed_fps(self), time.time(), self.newest()
            self.read_all(g)
            self.read_at = started
            self.workers(g)
            try:
                members.after_reads(self, g, before)
            except Exception as e:
                self.say(f"the members' certificates could not be handed out: {e!r}")
            try:
                self.collect(g)
            except Exception as e:
                self.say(f"what the pool measured could not be gathered: {e!r}")
            self.make_estimates(g)
            self.last_row = row
            self.test_new(g)
        finally:
            with self.lock:
                self.busy = False
            self.first.set()

    def read_shards(self, model: Path | None) -> None:
        """self.shards (shard_blocks of each of `model`'s shards) and self.file_facts (its layers and experts' sizes,
        held_model's, and its family's "requests", request_sizes) read once, and again when a shard changes size or
        time."""
        shards = oomd_pacer._gguf_split_siblings(model) if model and model.exists() else []
        stamp = [(s, s.stat().st_size, s.stat().st_mtime_ns) for s in shards]
        if stamp != getattr(self, "shard_stamp", None):
            self.shards = [(s, *shard_blocks(s)) for s in shards]
            got = held_model(model) if shards else None
            kv = kv_bound(model, self.spawn()[1], got["layers"]) if got and got["arena"] else None
            own = pool_estimate.FAMILY_REQUESTS.get(got["arch"]) if got else None
            self.file_facts = {"layers": got["layers"], "layer_arena_bytes": got["arena"], **kv,
                               **({"requests": own} if own else {})} if kv is not None else {}
            self.shard_stamp = stamp

    def held(self, model: Path) -> list[dict]:
        """The other models this PC holds, held_model's for each GGUF file in the folder of the serving `model` and,
        when that folder sits in a "models" folder, in the folders beside it; the serving model's own shards left out,
        and a file that does not read too.  Each file's headers are read once and kept (self.headers) until one of its
        shards changes size or time."""
        root = model.parent.parent if model.parent.parent.name.lower() == "models" else model.parent
        own = {s.resolve() for s in oomd_pacer._gguf_split_siblings(model)}
        out = []
        for f in sorted({*root.glob("*.gguf"), *root.glob("*/*.gguf")}):
            if f.resolve() in own:
                continue
            try:
                stamp = [(s.stat().st_size, s.stat().st_mtime_ns) for s in oomd_pacer._gguf_split_siblings(f)]
            except OSError:
                continue
            if f not in self.headers or self.headers[f][0] != stamp:
                try:
                    got = held_model(f)
                except Exception:
                    got = None
                self.headers[f] = (stamp, got)
            if self.headers[f][1]:
                out.append(self.headers[f][1])
        return out

    def test_new(self, g: dict) -> None:
        """The link test of the PCs approved here (self.untested), started by itself: every pair with one of them that
        pairs_to_test({}) gives, as start_check starts it, so never while the pool is busy or a request is served.  A
        PC leaves self.untested once its test started or it needs none, so a pair that keeps failing is not started
        again by itself."""
        new = self.untested & g["approved"]
        if new:
            wanted = {pair for pair in self.pairs_to_test({}, g) if pair & new}
            if not wanted or self.begin_check(g, wanted)[0] == 200:
                self.untested -= new

    def read_all(self, g: dict) -> None:
        """Every PC of `g` in use read at once (read_pc); one taken out of use (off) is not asked."""
        threads = [threading.Thread(target=self.read_pc, args=(pid, spec, g), daemon=True)
                   for pid, _, spec, _ in g["pcs"] if spec is None or not off(spec)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    def read_pc(self, pid: str, spec: dict | None, g: dict) -> None:
        """One PC's facts now (None when its agent did not answer) and what it reads in use now (self.readings:
        reading's, {} when it did not answer), and for a node the kind of its link from here, its own report of what it
        trusts and runs (self.reports: its /info's "trust" and "workers", None when it did not answer) and its model
        download (members.read_fetch, when it answered), the calls pinned to its own certificate (members.call); its
        /info asked now and kept with its read time (stages.info_gate), for the server's own check to use."""
        now = int(time.time())
        try:
            if spec is None:
                model = self.model_file()
                info = {"ok": True, **stage_node.pc_info(str(model.parent) if model else None)}
                info["gpus"] = stage_node.with_links(info["gpus"], self.main_links(info["gpus"]))
            else:
                if spec.get("host"):
                    self.kinds[pid] = stage_node.link_kind(str(spec["host"]))
                info = stages.info_gate(stage_node.agent_url(str(spec.get("agent") or "")),
                                        lambda: members.call(g["keys"], spec, "/info"))[1]
                self.reports[pid] = members.report(info) if info.get("ok", True) else None
            self.live[pid] = pool_check.pc_entry(info, now)["info"] if info.get("ok", True) else None
            self.readings[pid] = reading(info, self.running(g, pid, g.get("main") if spec is None else spec),
                                         None if spec is None else spec.get("port", 7841)) \
                if info.get("ok", True) else {}
        except Exception as e:
            if spec is None:
                self.say(f"this PC's facts cannot be read: {e!r}")
            self.live[pid] = None
            self.readings[pid] = {}
            if spec is not None:
                self.reports[pid] = None
        if spec is not None:
            if self.live.get(pid) is None:
                self.jobs[pid] = None
            else:
                members.read_fetch(self, g, pid, spec)
        self.holds[pid] = self.holds_of(pid, spec, g) if self.live.get(pid) else None

    def current(self, g: dict) -> dict:
        """What pool_check.stale compares with now: each PC's facts read now, and the kind of this PC's links."""
        current = {pid: {k: info.get(k) for k in pool_check.HARDWARE} for pid, info in self.live.items() if info}
        for e in self.links(g):
            kind = self.kind_now(e, g["here"])
            if kind:
                current[f"{e['a']}-{e['b']}"] = {"kind": kind}
        return current

    def key(self, pc: str, role: str) -> dict:
        """The key of a PC's lines in RESULTS: the PC, its role, the model, the size of its files, the engine's
        settings (see settings) and, for a PC that uses more than one card, its cards (self.card_sets), so a figure
        measured on one card never counts for two; a one-card key is as before, so its lines keep counting.  The main
        PC's also names the card that only holds experts ("expert_card") while one does, as the same two cards in the
        same order may also share the layers.  Of the
        engine's environment only the variables the run config's "env" sets (a saved tuning's included) or the server
        gives a default for (speed_switches.ENGINE_START_DEFAULTS) go in, with the values the engine got: what it only
        inherits from the server's own environment (a launcher's tokens and ports) would change the key at every
        launch."""
        _, args, env, _ = self.spawn()
        given = self.config.get("env") if isinstance(self.config.get("env"), dict) else {}
        names = {*given, *speed_switches.ENGINE_START_DEFAULTS}
        cards = self.card_sets.get(pc) or []
        tier = role == "main" and stage_tune.takes_tier(self.config) and "--peer-device" in args
        return {"pc": pc, "role": role, "model": self.svc.model, "model_bytes": self.bytes,
                "engine": settings(args, {k: env[k] for k in names if k in env}, layout_flags(self.config)),
                **({"cards": cards} if len(cards) > 1 else {}),
                **({"expert_card": cards[-1]} if tier and len(cards) > 1 else {})}

    def network(self, exe: str, main: str, worker: str, cut: int, results: dict) -> tuple[float, float] | None:
        """The planner's network time of a decode window from `main` to `worker` and back, alpha + beta ms a row, on
        their latest measured link with no fixed cost per crossing, as estimate() prices it (two calls: one row and
        two); None without a measured link or an answer."""
        entry = next((e for e in reversed(results["links"]) if {e["a"], e["b"]} == {main, worker} and "error" not in e),
                     None)
        hop = pool_estimate.link_hop(entry, main, worker)[0] if entry else None
        if hop is None:
            return None
        model = {**{k: v for k, v in self.facts.items() if k not in ("profile", "calib")}, "miss_ms": 0,
                 "hop_overhead_ms": 0, "at": cut, "prompt_tokens": pool_estimate.REQUESTS["chat"],
                 "answer_tokens": pool_estimate.ANSWER_TOKENS}
        nodes = [{"name": p, "vram_room": 0, "ram_room": 0, "layer_ms": 1} for p in (main, worker)]
        net = []
        for rows in (1, 2):
            text = pool_estimate.facts_text(model, nodes, pool_estimate.link_facts([hop]),
                                            {"window_tokens": 1, "window_rows": rows})
            try:
                a = pool_estimate.run_planner(exe, text)
            except ValueError:
                return None
            if not a.get("ok"):
                return None
            net.append(a["window_ms"] - sum(x["ms"] for x in a["nodes"]))
        return 2 * net[0] - net[1], net[1] - net[0]

    def collect(self, g: dict) -> None:
        """What the serving chain measured since the last look, added to RESULTS as one line for the main and one for
        its worker, and RESULTS read again (self.lines).  Only a chain of two PCs is gathered (a longer one is said
        once per engine run), and only with the engine's timing lines on (STRATA_REMOTE_TIMING=1: said once per
        engine run when off) and the arguments the model's facts were read with (said once, with the flags that
        differ, when not): otherwise self.blocked says why and no figure is handed over.  Nothing is added while the
        engine runs weaker than its spawn (StrataEngine.cautious), which the lines' key is made from.  The requests are the
        server's history of this engine run not counted yet that started once it was ready (so none from before the
        layout), the lines MainLog.take's.

        A line's sums: "windows", the decode windows of the requests that count (see windows); for the main "main"
        (ms: the sum over those requests of their window time less the planner's network and the worker's line at
        their rows, times their windows; rows: the sum of rows times windows; w; the lowest and highest rows),
        "counts" and "prompts" (see sums), "short_prompts" (the prompts without pictures
        that read MainLog.SHORT_CHUNK tokens) and "short_chunks" (the main's chunk lines of that size: figure says
        such prompts were read as windows when there were fewer of them than prompts; neither is counted from a look
        that scanned lines past, nor for a model without a pack, whose engine cuts a prompt at the last turn's end, so
        that such a prompt can leave no chunk line of its size); for the worker "samples"; for both "chunks" and
        "deepest".  The main's part needs the worker's line (its newest lines of the layers it holds now, and these
        samples) and the planner's network: without them the requests count for everything else.  No address, path,
        name, prompt or answer goes into a line."""
        exe, _, env, _ = self.spawn()
        engine = self.svc.engine
        path, now = self.file.parent / RESULTS, int(time.time())
        self.lines = read_lines(path)
        differ = args_differ(self.written.get("args"), self.written.get("pool_args"), layout_flags(self.written)) \
            if "pool_args" in self.written else []
        self.blocked = None
        if not str(env.get("STRATA_REMOTE_TIMING", "")).startswith("1"):
            self.blocked = (f"the engine (start {getattr(engine, 'gen', None)}) runs without STRATA_REMOTE_TIMING=1, so "
                            "nothing it serves is measured for the estimates: stage_tune.py start sets it; in a run "
                            "config written by hand put it in \"env\"")
        elif differ:
            self.blocked = (f"the run config's \"args\" give other {', '.join(differ)} than its \"pool_args\", the "
                            "ones the model's facts were read with, so no measured figure is handed to the estimates")
        if self.blocked:
            self.say(self.blocked)
            return
        weaker = getattr(engine, "cautious", None)
        if weaker and weaker[0] is engine.spawn:
            self.say(f"the engine (start {getattr(engine, 'gen', None)}) runs with weaker settings after it ended by "
                     "itself, so nothing it serves is measured for the estimates until the next apply")
            return
        serving = g["serving"]
        if len(serving["pcs"]) > 2:
            self.say(f"the engine (start {getattr(engine, 'gen', None)}) serves a chain of {len(serving['pcs'])} PCs, "
                     "and this build measures a chain of two PCs only, so nothing it serves is measured for the "
                     "estimates")
        if len(serving["pcs"]) != 2 or len(serving["cuts"]) != 1 or not self.facts.get("layers"):
            return
        with self.svc.status_lock:
            history = [r for r in self.svc.history if isinstance(r, dict)]
        self.svc.stages.poll(engine)
        t = self.svc.stages.main_log.take()
        ready = getattr(engine, "ready_at", None) or 0
        new = [r for r in history if r.get("gen") == getattr(engine, "gen", None) and r.get("id") not in self.counted
               and (r.get("time") or 0) >= ready]
        self.counted = {r.get("id") for r in history if r.get("id") in self.counted} | {r.get("id") for r in new}
        if not new and not any(t[k] for k in ("samples", "main_chunks", "worker_chunks", "short_chunks")):
            return
        (main, worker), cut, current = serving["pcs"], serving["cuts"][0], self.current(g)
        use = [(r, windows(r)) for r in new if windows(r)]
        part = {"windows": sum(w for _, w in use)}
        own = sums(new, self.request_sizes(), self.code_ids)
        lo, hi = stages.MainLog.SHORT_CHUNK
        if not t["skipped"] and "rows" not in self.facts:
            own["short_prompts"] = sum(r.get("pictures") == 0 and type(r.get("prompt_read")) is int
                                       and lo <= r["prompt_read"] <= hi for r in new)
            own["short_chunks"] = t["short_chunks"]
        held = self.facts["layers"] - cut
        line, _ = gathered([x for x in self.lines if x["layers"] == held], self.key(worker, "worker"), now,
                           current.get(worker))
        older = (line or {"sums": {}})["sums"].get("samples")
        samples = merged(t["samples"], older) if t["samples"] and older else t["samples"] or older
        fit = window_line(samples, self.mostly_one_row())
        net = self.network(exe, main, worker, cut, g["results"]) if use and fit else None
        if net:
            (alpha, beta), (a, b) = net, fit
            rows = [(w + r["drafts_offered"]) / w for r, w in use]
            own["main"] = {"ms": sum(r["decode_ms"] - (alpha + a) * w - (beta + b) * (w + r["drafts_offered"])
                                     for r, w in use),
                           "rows": sum(w + r["drafts_offered"] for r, w in use), "w": part["windows"],
                           "lo": min(rows), "hi": max(rows)}
        elif use:
            self.say("the main's time a row cannot be worked out yet: it needs the worker's per-window samples at two "
                     "sizes and a measured link between the two PCs")
        layout = {"pcs": [main, worker], "cuts": [cut]}

        def entry(pc: str, role: str, layers: int, sums: dict) -> dict:
            info = self.live.get(pc) or (g["results"]["pcs"].get(pc) or {}).get("info")
            facts = {"info": {k: info.get(k) for k in pool_check.HARDWARE}} if info else {}
            sums = {k: v for k, v in {**part, **sums}.items() if v not in (None, {}, [])}
            return {"v": 1, "at": now, "key": self.key(pc, role), "layers": layers, "layout": layout, **facts,
                    "sums": sums}

        write_lines(path, [entry(main, "main", cut, {**own, "chunks": t["main_chunks"], "deepest": t["deepest"],
                                                     "first": t["first"], "deep": t["deep"]}),
                           entry(worker, "worker", held,
                                 {"samples": t["samples"], "chunks": t["worker_chunks"], "deepest": t["deepest"]})])
        self.lines = read_lines(path)

    def figure_of(self, pc: str, role: str, now: int, current: dict,
                  exact: dict) -> tuple[dict | None, dict | None, str]:
        """A PC's figure in `role` from the lines of RESULTS that still count, with its line, or (None, a line or
        None, why): the lines of the `exact` layout first, then those of each other layout of its key, newest first,
        the first that gives a figure."""
        key = self.key(pc, role)
        shapes = [exact]
        for x in reversed(self.lines):
            if x["key"] == key and x.get("layout") not in shapes:
                shapes.append(x.get("layout"))
        tried = []
        for shape in shapes:
            line, why = gathered(self.lines, key, now, current.get(pc), shape)
            fig, why = figure(line, role, self.mostly_one_row()) if line else (None, why)
            if fig:
                return fig, line, ""
            tried.append((line, why))
        return None, *next((t for t in tried if t[0]), tried[0])

    def measured(self, layout: dict, now: int, current: dict, names: dict, like: dict | None = None,
                 exact: dict | None = None) -> dict:
        """What pool_estimate.estimate takes for `layout`: each PC's figure in the role it holds there (the first is
        the main, see figure_of, from the lines of `exact`, the layout itself when not given), and the main's counts
        of each kind with MODEL_WINDOWS windows or more.  A PC of `like` ({ID: [IDS]}, a PC and the PCs to take its
        figure from, itself first when it is real) takes the figure of the first of those measured in that role, with
        "like" naming it when it is another PC.  For a model without a pack also "prompts", the prompt times (seen) of
        the main's line when it is of the same PCs, with that layout's cuts and "once", whether one of those times is of
        a single prompt.  Nothing while self.blocked says why.  A real PC without a figure is said once, with its own
        why (a made-up one is not, so made-up ids do not pile up)."""
        if self.blocked:
            return {}
        out: dict = {"pcs": {}}
        exact = exact or {"pcs": layout["pcs"], "cuts": layout.get("cuts")}
        for i, pc in enumerate(layout["pcs"]):
            role, fig, line, whys = "worker" if i else "main", None, None, []
            for src in (like or {}).get(pc, [pc]):
                fig, line, why = self.figure_of(src, role, now, current, exact)
                if fig:
                    break
                whys.append(why)
            if fig:
                out["pcs"][pc] = fig if src == pc else {**fig, "like": src}
            elif pc in (like or {}).get(pc, [pc]):
                self.say(f"{names.get(pc, pc)} has no measured figure as the {role} yet: {whys[0]}")
            if line and not i and counts(line["sums"]):
                out["counts"] = counts(line["sums"])
            ran = (line or {}).get("layout") or {}
            if fig and not i and "rows" in self.facts and ran.get("pcs") == layout["pcs"]:
                took = seen(line["sums"])
                out["prompts"] = {"cuts": ran["cuts"],
                                  "once": any(len(x) == 1 for x in (line["sums"].get("prompts") or {}).values()),
                                  "seconds": {k: took[k] for k in pool_estimate.PROMPT_FIGURES if took[k] is not None}}
        return out

    def twins(self, g: dict) -> dict:
        """Pool.measured's `like` for the approved PCs of `g` with one GPU: each PC, then the others with its GPU sorted
        by id, so the cluster file's order never picks the PC a figure is taken from."""
        out = {}
        for pid in g["approved"]:
            card = one_gpu(pid, g, self.live)
            if number(card.get("vram_mib")):
                out[pid] = [pid, *sorted(p for p in same_gpu(card.get("name"), card["vram_mib"], g, self.live)
                                         if p != pid)]
        return out

    def make_estimates(self, g: dict) -> None:
        """The estimate of every pool of the serving model and of the serving layout whose inputs changed, and what
        each measured (the main's lines of that very layout, see seen), kept by layout_of's layout, so a renamed
        pool keeps its estimate and the pool that equals the serving layout shares its entry.  For the pool that
        serves, the planner's reason why it does not fit is logged here and reads "needs test" on the page, since it
        does run.  A draft (a pool that is not applied) is estimated as POST /pool/estimate's row of its layout
        (what_if_rows), so the page's live estimate and this one are the same numbers.  Every pool's inputs hold the
        figures its PCs take from a PC with the same GPU (twins), so a new one is used at once, and the pool that
        serves marks them as a draft does.  While a request is served a draft keeps the estimate it had (or none) and
        is tried again at the next refresh, so a served request never waits on a draft.  A pool without an approved
        PC gets none.  An estimate that fails is logged and left out, and the other pools still get theirs."""
        if not self.facts:
            return
        exe, _, _, _ = self.spawn()
        now, current, names, off = int(time.time()), self.current(g), {p[0]: p[1] for p in g["pcs"]}, {}
        for pool in [*g["pools"], {"name": "The serving layout", "model": self.svc.model, **g["serving"]}]:
            if pool["model"] != self.svc.model:
                continue
            layout = layout_of(pool, g["approved"])
            got = self.measured(layout, now, current, names, self.twins(g))
            key = json.dumps(layout)
            main = layout["pcs"][0] if layout["pcs"] else ""
            line, _ = gathered(self.lines, self.key(main, "main"), now, current.get(main),
                               {"pcs": layout["pcs"], "cuts": layout["cuts"]})
            self.seen[key] = seen(line["sums"]) if line else None
            facts = self.facts if self.applied(pool, g) else self.facts_for(layout, g, off)
            inputs = json.dumps([layout, facts, g["results"], got, current, now // 3600, self.applied(pool, g),
                                 [p for p in layout["pcs"] if members.getting(self, p)],
                                 [s for pid, _, s, _ in g["pcs"] if pid in layout["pcs"]], g.get("main")],
                                sort_keys=True)
            if self.estimates.get(key, (None,))[0] == inputs or not layout["pcs"]:
                continue
            try:
                if self.applied(pool, g):
                    est = pool_estimate.estimate(exe, facts, layout, g["results"], got, now, current, pc_cards(g))
                    if assumed_gpus(est, got, layout["pcs"]) and est["ok"]:
                        est = {**est, "assumed": est.get("assumed", []) + [SAME_GPU]}
                else:
                    status, answer = self.what_if_rows(g, {}, [], [layout], off)
                    if status != 200:
                        continue
                    est = answer["estimates"][0]
            except Exception as e:
                self.say(f"{pool['name']}'s estimate failed: {e!r}")
                self.estimates[key] = (inputs, None)
                continue
            if self.applied(pool, g) and pool_estimate.unfit({"estimate": est}):
                print(f"[strata] pool: {pool['name']} serves, yet the planner says it does not fit: {est['why']}",
                      flush=True)
                est = {**est, "why": "needs test"}
            self.estimates[key] = (inputs, est)

    def pairs_to_test(self, req, g: dict) -> set | None:
        """The pairs (frozensets of two ids) a POST /pool/check body asks for: {"pair": [A, B]} that pair, {"pcs": [IDS]}
        every pair of approved PCs with one of them, and {} (or both null) every pair of approved PCs whose link, or
        either PC's own entry, was never tested or needs a new test.  None when the body is none of these, or names a PC
        that is not approved.  A PC out of use (off) counts as not approved here."""
        if not isinstance(req, dict) or (req.get("pcs") is not None and req.get("pair") is not None):
            return None
        ok = [p[0] for p in g["pcs"] if p[3] and not off(p[2])]
        every = {frozenset((a, b)) for k, a in enumerate(ok) for b in ok[k + 1:]}
        named = req.get("pair") if req.get("pair") is not None else req.get("pcs")
        if named is not None:
            if not isinstance(named, list) or not all(type(x) is str and x in ok for x in named):
                return None
            if req.get("pair") is not None:
                return {frozenset(named)} if len(named) == 2 == len(set(named)) else None
            return {p for p in every if p & set(named)}
        now, latest = int(time.time()), {frozenset((e["a"], e["b"])): e for e in self.links(g)}
        old = {pid for pid in ok if pool_check.stale(g["results"]["pcs"].get(pid), now, self.live.get(pid))}
        return {p for p in every if p & old or p not in latest
                or pool_check.stale(latest[p], now, {"kind": self.kind_now(latest[p], g["here"])})}

    def start_check(self, req) -> tuple[int, dict]:
        """POST /pool/check: (status, body).  The check of the pairs pairs_to_test gives starts on a thread of its own
        and the answer comes at once; 400 for a body it refuses, 409 while a check runs or a request is being served
        (running or queued, as POST /model-control sees it)."""
        g = self.gather()
        if g is None:
            return 404, {"error": {"message": "no pool data"}}
        wanted = self.pairs_to_test(req, g)
        if wanted is None:
            return 400, {"error": {"message": BAD_CHECK}}
        if not wanted:
            return 200, {"ok": True, "pairs": 0}
        return self.begin_check(g, wanted)

    def begin_check(self, g: dict, wanted: set) -> tuple[int, dict]:
        """The check of the pairs `wanted` started on a thread of its own: 200 at once, else the pool's busy answer or
        a 409 while a request is being served."""
        with self.lock:
            if self.doing is not None:
                return self.busy_answer()
            if self.serving():
                return 409, {"error": {"type": "request_running", "message": SERVING}}
            token = self.doing = {"what": "check"}
            self.check = {**NO_CHECK, "running": True, "pairs": len(wanted)}

        def checked() -> None:
            try:
                self.run_check(g, wanted)
            finally:
                self.free(token)

        threading.Thread(target=checked, daemon=True, name="pool-check").start()
        return 200, {"ok": True, "pairs": len(wanted)}

    def serving(self) -> bool:
        """Whether a request is being served or queued, as POST /model-control sees it."""
        with self.svc.status_lock:
            return bool(self.svc.status.get("busy") or self.svc.status.get("queued"))

    def what_if(self, req) -> tuple[int, dict]:
        """POST /pool/estimate: (status, body), {"v": 1, "estimates": [an estimate per row of the body, in order]}
        (what_if_body).  Each row is pool_estimate.estimate's object for its layout, always with "assumed", from
        check.json with an entry per made-up PC and per typed link added (the newest entry of a pair wins, so a
        typed link replaces a measured one).  A made-up PC takes the figure of a real PC with its GPU (same_gpu,
        Pool.measured), and so does a real PC with no figure of its own in its role, such as one that never served
        (the serving layout's row too): its GPU entry in "working" then reads "assumed" with "like" naming
        that PC, and "assumed" gets SAME_GPU; a typed link between neighbours adds TYPED_LINK.  Every PC of a row
        holds a keep and the K/V copies in its RAM (reserve), and a row with no GPU time for a PC is asked again for
        whether it fits (probed) and whether this PC's cards can hold its layers as its owner chose (tier_short),
        except the serving layout with nothing made up: that row is GET /pool's estimate,
        the planner's no-fit included.  Every pair of any other row must have a link with numbers (gaps), else it reads "needs
        test", and so does any row with a PC that is getting the model (members.getting), with that PC in
        "untested".  A best row (cuts None) is searched by pool_estimate.estimate, which checks every pair itself and
        keeps "layout", the PCs it kept and their cuts; its figures come from the serving layout's lines first, it is never
        the serving layout and never probed, and SAME_GPU and TYPED_LINK count only the PCs it kept.  After the
        planner fails, the later rows read FAILED without asking it.  404 without a pool or the model's facts
        (NO_FACTS), 400 for a body what_if_body refuses, 409 while a request is served or queued (asked before each
        row) or another estimate runs.  Nothing is written and no agent is asked."""
        g = self.gather()
        if g is None or not self.facts:
            return 404, {"error": {"message": "no pool data" if g is None else NO_FACTS}}
        asked = what_if_body(req, g)
        if asked is None:
            return 400, {"error": {"message": BAD_ESTIMATE}}
        if not self.estimating.acquire(blocking=False):
            return 409, {"error": {"type": "estimate_running", "message": ESTIMATING}}
        try:
            return self.what_if_rows(g, *asked)
        finally:
            self.estimating.release()

    def save_layout(self, req) -> tuple[int, dict]:
        """POST /pool/layout: (status, body).  The layout layout_body makes of `req` is written as pools.json, whole,
        and the next GET /pool starts a refresh, so the drafts get their estimates.  404 without a pool, 400 or 409 as
        layout_body says, the pool's busy answer while an apply or a comparison runs, 500 when the file cannot be
        written (its reason only in the server's log).  No engine, agent or cluster file is touched, and the last save
        wins."""
        g = self.gather()
        if g is None:
            return 404, {"error": {"message": "no pool data"}}
        if (self.doing or {}).get("what") in ("apply", "compare"):
            return self.busy_answer()
        status, saved = layout_body(req, g, self.svc.model, self.facts.get("layers"))
        if status == 409:
            return 409, {"error": {"type": "layout_stale", "message": STALE}}
        if saved is None:
            return 400, {"error": {"message": BAD_LAYOUT}}
        try:
            pool_check.write_results(self.file.parent / "pools.json", saved)
        except OSError as e:
            print(f"[strata] pool: the layout could not be saved: {e}", flush=True)
            return 500, {"error": {"message": NOT_SAVED}}
        self.asked_at = 0.0
        return 200, {"ok": True}

    def what_if_rows(self, g: dict, made: dict, typed: list, layouts: list,
                     off: dict | None = None, now: int | None = None) -> tuple[int, dict]:
        """The rows of what_if, (status, body); `off` as facts_for takes it, a new one when not given; `now` the time
        every row is estimated at, the clock's when not given."""
        off = {} if off is None else off
        if not self.node_facts:
            self.say('what-if rows leave out the K/V copies: the run config has no "pool_node_facts" until '
                     "stage_tune.py start writes it again")
        exe, _, _, _ = self.spawn()
        now, current, failed = int(time.time()) if now is None else now, self.current(g), False
        names = {**{p: p for p in made}, **{p[0]: p[1] for p in g["pcs"]}}
        results = {**g["results"], "pcs": {**g["results"]["pcs"], **made}, "links": g["results"]["links"] + typed}
        like = {p: same_gpu(e["info"]["gpus"][0]["name"], e["info"]["gpus"][0]["vram_mib"], g, self.live)
                for p, e in made.items()}
        like.update(self.twins(g))
        specs = {pid: g.get("main") if spec is None else spec for pid, _, spec, _ in g["pcs"]}
        pairs, serving, out = {frozenset((t["a"], t["b"])) for t in typed}, layout_of(g["serving"], g["approved"]), []
        for layout in layouts:
            if self.serving():
                return 409, {"error": {"type": "request_running", "message": SERVING}}
            pcs, run, best = layout["pcs"], "" if failed else exe, layout["cuts"] is None
            plain = layout == serving and not pairs & {frozenset(x) for x in itertools.combinations(pcs, 2)}
            rooms = {} if plain else {p: reserve((results["pcs"].get(p) or {}).get("info") or {}, specs.get(p),
                                                 self.node_facts, p == g["here"]) for p in pcs}
            got = self.measured(layout, now, current, names, like,
                                {k: serving[k] for k in ("pcs", "cuts")} if best else None)
            for p, room in rooms.items():
                got.setdefault("pcs", {}).setdefault(p, {}).update(room)
            holes = [p for p in pcs if members.getting(self, p)]
            holes += [] if plain or best else gaps(pcs, results["links"])
            facts = self.facts if plain else self.facts_for(layout, g, off)
            est = pool_estimate.estimate("" if holes else run, facts, layout, results, got, now, current, pc_cards(g))
            if holes:
                est = {**est, "why": "needs test" if est["why"] == pool_estimate.FAILED else est["why"],
                       "untested": est["untested"] + holes}
            elif plain:
                est = {**est, "why": "needs test"} if pool_estimate.unfit({"estimate": est}) else est
            elif not best:
                est = probed(run, facts, layout, results, est, rooms, now, current, pc_cards(g))
            failed = failed or est["why"] == pool_estimate.FAILED
            kept, cuts = (est.get("layout", layout)[k] for k in ("pcs", "cuts"))
            if not plain and cuts is not None and kept[0] == g["here"] and not pool_estimate.unfit({"estimate": est}):
                info = self.live.get(kept[0]) or (results["pcs"].get(kept[0]) or {}).get("info") or {}
                short = tier_short(self.config, info, g.get("main"), facts, (cuts or [None])[0])
                est = {**est, **pool_estimate.needs_test(est["untested"], est["band"], short)} if short else est
            donors = assumed_gpus(est, got, kept)
            neighbours = pairs & set(map(frozenset, zip(kept, kept[1:])))
            words = [w for w, why in ((SAME_GPU, donors), (TYPED_LINK, neighbours)) if why and est["ok"]]
            out.append({**est, "why": with_names(est["why"], {p[0]: p[1] for p in g["pcs"]}),
                        "assumed": est.get("assumed", []) + words})
        return 200, {"v": 1, "estimates": out}

    def run_check(self, g: dict, wanted: set) -> None:
        """The check of the pairs `wanted`, as stage_tune.py check runs it: the PCs of those pairs read again
        (pool_check.pc_reading), then the pairs tested in rounds (pool_check.check_links), this PC's straight from
        here and the others through a PC's /send.  check.json is written after every round with the entries of those
        PCs and of the pairs tested so far put in (pool_check.merge: a failed test keeps a measured result), so a check
        that stops loses no other result.  Each node is reached pinned to its own certificate (members.node).
        "failed" counts the pairs that ended with an error.  A failure of the whole check leaves a fixed reason in
        "error" and its own text in the server's log."""
        path = self.file.parent / "check.json"
        try:
            stage_node.tls_context(Path(g["keys"]), False)
        except (OSError, ssl.SSLError, ValueError) as e:
            print(f"[strata] pool: the check cannot start: {e}", flush=True)
            self.check = {**self.check, "running": False, "error": NO_KEYS}
            return
        try:
            ids = {x for p in wanted for x in p}
            nodes = [types.SimpleNamespace(id=pid, name=name, agent=None) if spec is None else
                     members.node(g["keys"], {**spec, "name": name}) for pid, name, spec, _ in g["pcs"] if pid in ids]
            now = int(time.time())
            pcs = {n.id: pool_check.pc_reading(n, now)[1] for n in nodes}
            gone, failed = pool_check.unreachable(nodes, pcs, now, wanted)
            live = [n for n in nodes if n.id not in gone]
            self.check = {**self.check, "rounds": len(pool_check.plan([n.id for n in live], wanted))}

            def save(done: int, total: int, links: list) -> None:
                new = failed + links
                pool_check.write_results(path, pool_check.merge(pool_check.read_results(path), pcs, new))
                self.check = {**self.check, "round": done, "failed": sum("error" in e for e in new)}

            save(0, 0, [])
            pool_check.check_links(live, on_round=save, wanted=wanted)
            self.check = {**self.check, "running": False}
        except Exception as e:
            print(f"[strata] pool: the check stopped: {e!r}", flush=True)
            self.check = {**self.check, "running": False, "error": STOPPED}
