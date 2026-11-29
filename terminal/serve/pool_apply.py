"""Applying a saved pool: POST /pool/apply (docs/REMOTE_STAGE.md, "Applying a layout").

While the pool changes, the server's `applying` holds WORDS: a new inference request gets 503 with them and
Retry-After: 30 (Service.reserve_inference), nothing starts the engine but the apply, and nothing unloads it.  A
request that was reserved, running or queued before that is answered on the old layout: drain waits for it.

Everything that refuses an apply is asked before anything stops (refusal): the agents are only asked, nothing is
written.  A PC goes by its name in the cluster file in every line; an agent's or the engine's own text goes only to
the server's log.
"""
from __future__ import annotations

import json
import ssl
import time
from pathlib import Path

import pool_check
import stage_node
import stage_tune

WORDS = "The pool is changing its layout. Try again in a minute or two."
WAIT_S = 300.0
ASK_S = 10
RING = "A ring cannot be applied: the engine runs only a chain."
HEAD = f"Its first PC must be {pool_check.MAIN}, which holds the first layers and the head."
SERVES = "This layout is already serving."
NOT_APPROVED = "{pc} is not approved yet: approve it or move it to standby."
SILENT = "{pc} does not answer: start its agent, then try again."
RELEASE = "{pc} runs release {theirs}, this PC runs {mine}: update it first."
NOT_MADE = "The new run config could not be made: the server's log says why."
OWN_MODEL = ("{pc}'s model is set in its node.json, so this server cannot see its files: name the model in the "
             "cluster file.")
NOT_HELD = "{pc} does not hold layers {layers} on its drive: download the model there (stage_fetch.py), then apply."


def log(msg: str) -> None:
    """A line in the server's log."""
    print(f"[strata] pool apply: {msg}", flush=True)


def drain(svc, wait_s: float = WAIT_S) -> bool:
    """With svc.applying set: every inference request that is reserved, running or queued waited for, at most `wait_s`
    seconds, then svc.fifo taken and nothing checked to run again.  True holding the fifo; False when the time ran out
    (the fifo not held).  It returns at once when nothing is reserved, running or queued."""
    deadline = time.monotonic() + wait_s

    def busy() -> bool:
        return bool(svc.admission_reserved or svc.status.get("busy") or svc.status.get("queued"))

    while True:
        with svc.admission_changed:
            while busy() and time.monotonic() < deadline:
                svc.admission_changed.wait(min(0.5, deadline - time.monotonic()))
        left = deadline - time.monotonic()
        if left <= 0 or not svc.fifo.acquire(timeout=left):
            return False
        with svc.status_lock:
            if not busy():
                return True
        svc.fifo.release()


def refusal(p, g: dict, pool: dict) -> tuple[str | None, dict | None]:
    """Why the saved pool `pool` cannot be applied by the server of `p` (a Pool; `g` its gather()), checked in this
    order, the first that holds: a ring; a first PC that is not this PC; already serving; a member that is not
    approved, does not answer /info or runs another release; the new run config and nodes.json entries
    (stage_tune.prepare from the run config as its file holds it) cannot be made; a member whose model is set in its
    own node.json, or that does not hold every byte of its new layers (stage_tune.check_held).  Returns (that line,
    None), or (None, what the apply needs).  The agents are only asked, each call for at most ASK_S seconds; nothing
    is written, started or stopped."""
    names = {pid: name for pid, name, _, _ in g["pcs"]}
    specs = {pid: spec for pid, _, spec, _ in g["pcs"]}
    members = pool["pcs"][1:]
    if pool["path"] != "chain":
        return RING, None
    if pool["pcs"][:1] != [g["here"]]:
        return HEAD, None
    if p.applied(pool, g):
        return SERVES, None
    for pid in members:
        if pid not in g["approved"]:
            return NOT_APPROVED.format(pc=names.get(pid, pid)), None
    try:
        ctx = stage_node.tls_context(Path(g["keys"]), False)
    except (OSError, ssl.SSLError, ValueError) as e:
        log(f"this PC's key folder cannot be read: {e}")
        return NOT_MADE, None

    def node(spec: dict, name: str) -> pool_check.Node:
        return pool_check.Node({"host": "-", "agent": "", **spec, "name": name}, ctx)

    mine = stage_node.release()
    for pid in members:
        info = node(specs[pid], names[pid]).call("/info", timeout=ASK_S)
        if not info.get("ok"):
            log(f"{names[pid]} does not answer: {info.get('error')}")
            return SILENT.format(pc=names[pid]), None
        if info.get("engine") != mine:
            return RELEASE.format(pc=names[pid], theirs=info.get("engine") or "unknown", mine=mine or "unknown"), None
    if p.run_config is None:
        log("this server was started without a run config")
        return NOT_MADE, None
    outdir = p.run_config.parent
    try:
        cluster = json.loads(p.file.read_text(encoding="utf-8"))
        cfg, reqs = stage_tune.prepare(cluster, outdir, ",".join(map(str, pool["cuts"])), str(p.run_config), p.file,
                                       ",".join(names[pid] for pid in members), ASK_S)
    except (SystemExit, OSError, ValueError, KeyError, TypeError) as e:
        log(f"the new run config could not be made: {e}")
        return NOT_MADE, None
    for pid, spec in zip(members, reqs):
        if not spec.get("model"):
            return OWN_MODEL.format(pc=names[pid]), None
        try:
            stage_tune.check_held(ctx, cfg, [spec], ASK_S)
        except SystemExit as e:
            log(str(e))
            top = spec.get("end") or p.facts.get("layers")
            return NOT_HELD.format(pc=names[pid], layers=f"{spec['begin']} to {top - 1}" if top else
                                   f"from {spec['begin']}"), None
    return None, {"pool": pool, "cfg": cfg, "reqs": reqs, "ctx": ctx, "outdir": outdir}
