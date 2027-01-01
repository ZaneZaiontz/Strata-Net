"""Applying a saved pool: POST /pool/apply (docs/REMOTE_STAGE.md, "Applying a layout").

While the pool changes, the server's `applying` holds WORDS: a new inference request gets 503 with them and
Retry-After: 30 (Service.reserve_inference), nothing starts the engine but the apply, and nothing unloads it.  A
request that was reserved, running or queued before that is answered on the old layout: drain waits for it.

Everything that refuses an apply is asked before anything stops (refusal): the agents are only asked, nothing is
written but the chain neighbours' certificates a member lacks in its peers/, and those only when every other check
passed and the apply was started by a PC that may manage the pool (members.refusal).  A PC goes by its name in the
cluster file in every line; an agent's or the engine's own text goes only to the server's log.

The apply (run): the layers a member lacks copied to it from this PC (serve/pool_copy.py) while the old layout still
serves, apply.json written beside the run config, this PC's engine unloaded, every old worker stopped, the
new workers started (the last of the chain first), this PC's engine started with only the layout flags changed; then
nodes.json, the run config and apply.json deleted, in that order.  When a step fails, the way back (back) stops every
new worker, starts the old ones from the old nodes.json and starts the engine on its old arguments: the files were
never changed.  When that fails too, nothing serves and apply.json stays.  A pool whose main PC serves alone gets
its first layout the same way, with no old workers, once probe read the model's facts, and undone takes a layout the
fastest setup's job gave it back to this PC alone, through the same way back.  One agent call takes at most
CALL_S, the engine's READY at most MAIN_READY_S.  How each step goes is the Pool's apply_state (GET /pool's "apply").
"""
from __future__ import annotations

import contextlib
import json
import os
import shutil
import ssl
import threading
import time
from pathlib import Path

import pool_check
import pool_estimate
import pool_members
import stage_node
import stage_ship
import stage_tune
from serve.members import held_certs, node as pinned_node, report
from serve import nemochonk_kind, pool as pools, pool_copy, qwen4_kind
from serve.server_parts.engines import gpu_list, layer_split_of, layer_split_value, monitored_gpu
from strata_control import drafting, gpu_fit

WORDS = "The pool is changing its layout. Try again in a minute or two."
WAIT_S = 300.0
MAIN_READY_S = 300.0
END_S = 60.0
CALL_S = 660
ASK_S = 10
VERSION_WAIT_S = 2.0
HELD_WAIT_S = 5.0
BAD_APPLY = 'send {"name": NAME, "pcs": [IDS], "cuts": [CUTS]} of a saved pool'
NO_POOL = "no saved pool of that name"
SAVING = "The settings are being saved. Try again in a moment."
APPLIED = "{pool} serves now."
GONE = " {pcs} did not answer, so nothing was stopped there."
UNUSED = " Saved settings not used for this model: {left}. They stay saved."
OLD_GONE = ("{pool} could not start: {why}. The old layout cannot come back either, as {pcs} did not answer. Nothing "
            "serves now: apply another layout.")
DRAINED = "Nothing was changed: a request still ran after 5 minutes. Try again when the server is idle."
NOT_RECORDED = "Nothing was changed: apply.json could not be written beside the run config."
OLD_SERVES = " The old layout serves again."
BACK = "{pool} could not start: {why}." + OLD_SERVES
RESTART = ("start the agent of every worker that does not answer, then start the old workers with stage_tune.py apply "
           "(the server's log gives the whole command), then send a request")
DOWN = "{pool} could not start, and the old layout did not come back either: {why}. Nothing serves now: " + RESTART + "."
NO_RESTART = "the engine cannot start again until this server is restarted"
STUCK = ("{pool} could not start, and the old layout did not come back either: {why}. Nothing serves now, and "
         + NO_RESTART + ": start the agent of every worker that does not answer, then start the old workers with "
         "stage_tune.py apply (the server's log gives the whole command), then restart the server. Its files still "
         "hold the old layout, so it comes up on it.")
ALONE_SERVES = f" {pool_check.MAIN} serves alone again."
ALONE_BACK = "{pool} could not start: {why}." + ALONE_SERVES
NOT_ALONE = (f"{{pool}} could not start, and {pool_check.MAIN} did not come back serving alone either: {{why}}. "
             "Nothing serves now")
SEND = ": send a request, which starts this PC's engine again."
RESTART_ALONE = ", and " + NO_RESTART + ": restart it. Its run config still serves this PC alone."
ALONE_DOWN = NOT_ALONE + SEND
ALONE_STUCK = NOT_ALONE + RESTART_ALONE
ALONE_POOL = f"{pool_check.MAIN} alone"
UNDONE = f"{pool_check.MAIN} did not come back serving alone: {{why}}. Nothing serves now"
NOT_WRITTEN = "Nothing was changed: the run config could not be written."
NODES_UNREAD = "Nothing was changed: nodes.json could not be read."
FACT_KEYS = ("pool_facts", "pool_node_facts", "pool_args")
POOL_KEYS = ("pool_cuts", "pool_members")
FACTS_LOST = "The model's facts could not be read or saved: the server's log says why." + ALONE_SERVES
WHY_UNLOAD = f"{pool_check.MAIN}'s engine did not stop"
WHY_STOP = "{pc}'s worker did not stop"
WHY_START = "{pc}'s worker did not start"
WHY_REFUSED = "{pc}'s worker refused {prev}'s link"
REFUSED = "remote stage: the worker refused:"
WHY_MEMORY = "{pc}'s card cannot hold the layers this layout gives it (its worker ran out of memory)"
WHY_MAIN = f"{pool_check.MAIN}'s engine did not start"
WHY_CANCELLED = "it was cancelled"
WHY_CHUNK = ("{pc} holds too few layers for this layout: its card then reads prompts in smaller pieces than "
             f"{pool_check.MAIN} sends")
CHUNK = "this worker's chunk is"
WHY_FILES = "its files could not be written"
LEFT = " A worker of the new layout may still run on {pcs}."
WHY_BROKEN = "an agent's answer could not be read"
CHECKS_BROKEN = "The checks could not be finished: the server's log says why."
RING = "A ring cannot be applied: the engine runs only a chain."
HEAD = f"Its first PC must be {pool_check.MAIN}, which holds the first layers and the head."
SERVES = "This layout is already serving."
NOT_APPROVED = "{pc} is not approved yet: approve it or move it to standby."
OFF = "{pc} is out of use: switch it on in its panel, or move it to standby."
SILENT = "{pc} does not answer: start its agent, then try again."
RELEASE = "{pc} runs release {theirs}, this PC runs {mine}: update it first."
NO_PROGRAM = "{pc} has no NemoChonk engine in its node.json: add it there first. This PC runs {mine}."
PROGRAM = "{pc} runs NemoChonk engine {theirs}, this PC runs {mine}: update it first."
NO_VERSION = ("{pc}'s NemoChonk engine did not give its version: try again. If that does not help, check that the "
              "engine starts there.")
NEIGHBOURS = ("{a} and {b} are neighbours in this layout, but their workers cannot link without each other's cert.pem: "
              "copy {a}'s from its key folder into {b}'s peers/ folder and {b}'s into {a}'s, where it is missing, then "
              "try again. Nothing was changed.")
FROM_HERE = ("{a} and {b} are neighbours in this layout but do not hold each other's cert.pem yet, and the main PC "
             "hands them out only when this is started on it or from its LAN: start it from there once, or copy them "
             "by hand. Nothing was changed.")
SENT = ("{a} and {b} were sent each other's cert.pem but still cannot link: update their agents, or copy {a}'s from "
        "its key folder into {b}'s peers/ folder and {b}'s into {a}'s by hand, then try again. Nothing was stopped.")
HANDED = ("{pc} did not take the certificates of its neighbours in this layout: make sure its agent runs and this PC "
          "is in its overseers/ folder, or copy them into its peers/ folder by hand, then try again. Nothing was "
          "stopped, and the members before it in the chain keep any certificates they were given.")
NOT_MADE = "The new run config could not be made: the server's log says why."
OLD_AGENT = "{pc} runs an older pool agent: update it first."
NO_CARD = "{pc} has no graphics card the pool may use: turn one on in its panel."
NOT_NVIDIA = ("{pc}'s graphics cards cannot share its layers: one is not an NVIDIA card, or its driver does not give its "
              "speed. Turn one off.")
NOT_READ = f"{pool_check.MAIN}'s graphics cards have not been read yet. Try again in a moment."
RELAY_CARDS = ("{pc} passes layers on to another PC, which it cannot do on two graphics cards yet: turn its other "
               "card off, or put it last in the chain.")
AGENT_CARDS = "{pc} runs an older pool agent that cannot use two graphics cards: update it, or turn its other card off."
MAIN_BACKEND = (f"{pool_check.MAIN}'s graphics cards can be changed here only on an NVIDIA engine: pick them in "
                "Settings, or tick its old card again.")
CHECKPOINT_CARDS = ("{pc} cannot use two graphics cards while the main PC keeps conversation checkpoints: turn its "
                    "other card off, or remove --prompt-cache in Settings.")
MAIN_KEEPS = ("{pc} uses one graphics card, because two turn off {what}. To use two, turn that off first, or pick "
              "both.")
MAIN_OFF = "{pc} runs on the two graphics cards you picked, which turn off {what}."
FEW_LAYERS = "{pc} holds too few layers in this layout to share them between two graphics cards."
DEFAULT_OFF = " {cards} came on by default and may be the cause: switch {it} off on the Map and apply again."
DEFAULT_WHY = {RELAY_CARDS: ("{pc} stays on one graphics card: it passes layers on to another PC, which it cannot do "
                             "on two yet. To use two, put it last in the chain."),
               AGENT_CARDS: "{pc} stays on one graphics card: its pool agent is older. To use two, update it.",
               CHECKPOINT_CARDS: ("{pc} stays on one graphics card while the main PC keeps conversation "
                                  "checkpoints. To use two, remove --prompt-cache in Settings.")}
KEEPS = ("--conversation-cache-mib", "--pipeline-windows", "--loop-adapter")
KEEP_NAMES = {"--conversation-cache-mib": "parking (--conversation-cache-mib)",
              "--pipeline-windows": "pipelined windows (--pipeline-windows)",
              "--loop-adapter": "the loop adapter (--loop-adapter)"}
KEEPS_ENV = ("STRATA_SPLIT_OVERLAP", "STRATA_ADAPT_OVERLAP", "STRATA_PCIE_BALANCE", "STRATA_HC_REQ8")
SESSIONS = "session files (slot_save_path)"
FLAGS = ("{pc}'s agent would refuse {flags}: add each to extra_allow in its node.json, or take it out of the "
         "cluster file.")
NOT_HELD = "{pc} does not hold layers {layers} on its drive, and they cannot be copied there: the server's log says why."
FOREIGN = "{pc} already runs a worker on its port that this pool did not start."
OUTSIDE = ("The pool was changed from outside since it was started: start it again by hand (stage_tune.py start), "
           "then apply.")
NO_RAM = "{pc}'s RAM is not known yet, so the fit cannot be checked: run a link test first."
NO_FIT = "This layout does not fit: {why}."
NO_DRIVE = (f"{pool_check.MAIN}'s RAM holds about {{held}} of the {{needed}} GiB the model needs there. Turn on "
            "\"Read from the drive when memory is short\" in its panel to apply this layout.")
NO_TIER = (f"{pool_check.MAIN}'s RAM holds about {{held}} of the {{needed}} GiB the model needs there, and this "
           "model's engine cannot read the rest from the drive: add a PC to this layout.")
FREE_NOW = " Other programs on {pc} leave {gb:.1f} GiB of its RAM free."
FIT_UNKNOWN = "The fit could not be checked: the server's log says why."
DRAINING = "The server is shutting down."
NO_FACTS = "The model's facts were never saved: start the pool once more with stage_tune.py start, then apply."
NO_LAYOUT = ("This pool has no layout yet: run stage_tune.py start, then restart the server on the run config it "
             "writes (pool/main.json).")
UNTESTED = "The link between {a} and {b} was never tested: run a link test first."
HOOKS = ("This server runs a before_load command or model_control, so another program could take the GPU while the "
         "engines restart: apply by hand (stage_tune.py start).")
FETCHING = "{pc} is downloading a model: try again when it ends."
OLD_CONFIG = "This pool was started by an older stage_tune.py: start it once more from the command line."
CHANGED = "The run config changed since this server started. Restart the server, then apply."


def log(msg: str) -> None:
    """A line in the server's log."""
    print(f"[strata] pool apply: {msg}", flush=True)


def unlinked(path: Path) -> None:
    """`path` removed, tried again for up to a second while Windows refuses it because another thread has it open
    (GET /pool reads nodes.json); the last refusal is raised."""
    for _ in range(20):
        try:
            return path.unlink()
        except PermissionError:
            time.sleep(0.05)
    path.unlink()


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


def entry_of(g: dict, spec: dict) -> tuple[str, dict] | None:
    """The cluster entry (of `g`, Pool.gather's) of a nodes.json entry as (its name, the entry): the one entry with
    the same agent address, None when no entry or more than one has it.  The name is not compared: nodes.json keeps
    the name a worker was started under, and an entry without one is "PC n" here."""
    agent = stage_node.agent_url(str(spec.get("agent") or ""))
    same = [(name, s) for _, name, s, _ in g["pcs"]
            if s is not None and stage_node.agent_url(str(s.get("agent") or "")) == agent]
    return same[0] if len(same) == 1 else None


def member_node(g: dict, spec: dict) -> pool_check.Node:
    """A nodes.json entry's agent as serve/members.py's node: pinned to the certificate of its cluster entry
    (entry_of) and named as that entry is; without one, its calls fail before any connection."""
    entry = entry_of(g, spec)
    pin = {"name": entry[0], "fingerprint": entry[1]["fingerprint"]} if entry else {"fingerprint": ""}
    return pinned_node(g["keys"], {**spec, **pin})


def refusal(p, g: dict, pool: dict, serves_ok: bool = False,
            local: bool = False) -> tuple[str | None, dict | None]:
    """Why the saved pool `pool` cannot be applied by the server of `p` (a Pool; `g` its gather()), its "cards" ({ID:
    [CARD, ...]}, the fastest test's own layouts) taking the place of those PCs' picks, checked in this order, the
    first that holds: a ring; a first PC that is not this PC; two or more cards here that this server has not read yet
    since it started, while their saved facts lack the SMs or top clock, or for this PC alone lack a card that its pick
    or run config names, or when its last reading gave no card at all while it has nvidia-smi (NOT_READ, not on an AMD
    or Intel engine; the cards are then asked for); already serving (not while the last apply's "down" stands, see
    shown: its files still name the old layout, which does not serve; nor while a worker of it is gone, Pool.workers, so applying it again starts that worker, nor while one runs with an
    older limit, Pool.stale_limits, so applying it again starts it with the new one; never with `serves_ok`, for a
    caller that checks the layout it will put back later); this PC's picked cards when it cannot run on them (several),
    when its owner has them share too few layers to cut (pool.tier_short, asked without facts, so before any size)
    or when they changed on an AMD or Intel engine, which Apply does not move (MAIN_BACKEND); a model file this PC
    holds only a part of, without all of its own layers (stage_tune.check_main);
    a member that is not approved, is out of use (pool.off), does not answer /info, runs another release (for a
    NemoChonk model also of that engine: other_program, a version not answered yet asked once more), has no card or
    cannot run on the several it has (several); the new run config and nodes.json entries
    (stage_tune.prepare from the run config as its file holds it) cannot be made; a member whose agent does not take
    --lookup-max-t (an older agent: its worker would run its own verify window, which may be smaller than the one the
    others are told, stage_tune.agreed_flags, and the link is then refused) or would refuse a flag of its new worker
    (its /info's "extra_allow"; an agent too old to list them is not checked), or that does not hold every
    byte of its new layers (stage_tune.check_held, a member that names no model, or another one, given this PC's:
    pool_copy.model_for) and they cannot be copied there, as this PC lacks them too (stage_ship.NotHeld) or for
    another reason (NOT_HELD, pool_copy.planned), its drive is too full for them (pool_copy.short)
    or its RAM limit too small (pool_copy.over); a member's
    new port running, supervised or waiting to restart a worker that the old nodes.json does not name; an old worker
    that runs other layers than the old nodes.json's (one its agent does not know at all is gone, which an apply
    starts again), or a first worker that is not the one the engine links to
    (the pool was changed from outside); an old worker whose agent does not answer while the new layout uses that agent
    (one it does not use is the plan's "gone": it cannot be stopped, so the apply goes on without it); no saved facts
    (NO_LAYOUT for a run config without "pool_members", which never laid the pool out over members); a PC of the
    layout without a RAM figure in check.json; a layout that does not fit, or whose fit the planner could not tell
    (pool.probed, keep and limits: one without a speed yet passes), counted with each PC's newest reading of what is
    free (Pool.live's, as GET /pool counts room), its line naming every PC whose free RAM lowered its room and how
    much is free (FREE_NOW), or one whose layers this PC's cards cannot hold as its owner chose (pool.tier_short); a
    neighbour link never tested; a before_load command or model_control on this server; a
    member with a download running, or whose agent does not answer for it; no old nodes.json or a run config that is
    not a pool's; a run config whose file changed since the server started; last, two neighbouring members that do not
    hold each other in their peers/ (neighbours, which hands them the certificates when `local`).  The new run config
    keeps the run config's model name (stage_tune.prepare would add "-stages" to the one a first layout kept).  While
    this PC serves alone (a first layout) there are no old workers, no nodes.json is read, the new run config keeps the
    model name clients use and its own "log" (none when it had none), and the engine also gets its key folder and
    timing lines (STRATA_STAGE_TLS, STRATA_REMOTE_TIMING);
    without saved facts, or with facts saved for other engine args than the new run config's (pool.args_differ with
    its "pool_args"), the fit is left to the checks run asks again once probe read them (the plan's "probe"); the
    workers an unfinished first layout may have left (pool.first_left) count as this pool's, and those still running
    on a port no new worker takes are the plan's "strays", which forward stops.  Returns (that line, None), or (None,
    what the apply needs, the engine's new arguments and the copies the apply makes first ("copies") included, and
    the members' saved settings a NemoChonk worker is started without ("unused", stage_tune.nemochonk_settings), which
    the apply's result names).  The agents are only asked, each call for at most ASK_S seconds; nothing is started or
    stopped, and nothing is written but what neighbours hands out once every other check passed.  After "already
    serving", a pool of this PC alone is one_pc's to check."""
    over = pool.get("cards") or {}
    names = {pid: name for pid, name, _, _ in g["pcs"]}
    specs = {pid: {**spec, "cards": over[pid], "picked": True} if pid in over and spec else spec
             for pid, _, spec, _ in g["pcs"]}
    g = {**g, "main": {**g["main"], "cards": over[g["here"]], "picked": True}} if g["here"] in over else g
    members, alone = pool["pcs"][1:], not g["serving"]["pcs"][1:]
    if pool["path"] != "chain":
        return RING, None
    if pool["pcs"][:1] != [g["here"]]:
        return HEAD, None
    now = p.live.get(g["here"])
    here = now or (g["results"]["pcs"].get(g["here"]) or {}).get("info") or {}
    gpus = here.get("gpus") or []
    unread = not members and any(i >= len(gpus) for i in pools.cards_of(g.get("main")) or [])
    failed = unread and not gpus and shutil.which("nvidia-smi")
    if p.config.get("backend") not in ("hip", "sycl") and (failed or not now and (unread or len(gpus) > 1 and not all(
            c.get("sms") and c.get("max_clock_mhz") for c in gpus))):
        p.ask(g)
        return NOT_READ, None
    ran = {pid: set(cards) for pid, (cards, _) in (g.get("runs") or {}).items()}
    if not serves_ok and p.applied(pool, g) and all(set(c) == ran.get(pid) for pid, c in over.items()) \
            and shown(p)["result"] != "down" and "gone" not in p.workers(g)["workers"].values() \
            and not p.stale_limits(g):
        return SERVES, None
    if p.config.get("backend") in ("hip", "sycl") and g["here"] in p.stale_limits(g):
        return MAIN_BACKEND, None
    try:
        stage_tune.check_main(p.config, (pool["cuts"] or [None])[0])
    except stage_ship.NotHeld as e:
        return str(e), None
    except SystemExit as e:
        log(str(e))
        return NOT_MADE, None
    if not members:
        return one_pc(p, g, pool, alone)
    line = several(here, pools.cards_in_use(here, g["main"]) if (g.get("main") or {}).get("picked") else [])
    line = line or pools.tier_short(p.config, here, g.get("main"), {}, (pool["cuts"] or [None])[0])
    if line:
        return line.format(pc=pool_check.MAIN), None
    (_, args, env, _), defaults, added = p.spawn(), {}, []
    edges = [0, *pool["cuts"], p.file_layers]
    spans = dict(zip(pool["pcs"], zip(edges, edges[1:]))) if len(pool["cuts"]) == len(members) else {}

    def by_default(pid: str, name: str, info: dict, cards: list, one: list) -> None:
        """Passes a PC's default `cards` on to stage_tune.prepare when there are two, which need a cut between them, or
        when they differ from `one`, the cards it runs without a default. Cards not in `one` are noted as turned on by
        default."""
        if cards != one or len(cards) > 1:
            defaults[pid] = cards
            added.extend(turned_on(name, info, cards, one))

    one = (g.get("runs") or {}).get(g["here"], ([], []))[0]
    if not (g.get("main") or {}).get("picked") and p.config.get("backend") not in ("hip", "sycl"):
        by_default(g["here"], pool_check.MAIN, here, main_default(p, here, one, spans.get(g["here"])), one)
    for pid in members:
        if pid not in g["approved"]:
            return NOT_APPROVED.format(pc=names.get(pid, pid)), None
        if pools.off(specs[pid]):
            return OFF.format(pc=names[pid]), None
    try:
        ctx = stage_node.tls_context(Path(g["keys"]), False)
    except (OSError, ssl.SSLError, ValueError) as e:
        log(f"this PC's key folder cannot be read: {e}")
        return NOT_MADE, None

    def node(spec: dict, name: str) -> pool_check.Node:
        return pinned_node(g["keys"], {"host": "-", **spec, "name": name})

    infos, mine, plain = {}, stage_node.release(), nemochonk_kind.is_nemochonk(p.config)
    program = stage_node.program_version(p.spawn()[0], env=env) if plain else None
    for pid in members:
        info = node(specs[pid], names[pid]).call("/info", timeout=ASK_S)
        if not info.get("ok"):
            log(f"{names[pid]} does not answer: {info.get('error')!r}")
            return SILENT.format(pc=names[pid]), None
        if info.get("engine") != mine:
            theirs = info["engine"] if pool_check.RELEASE.fullmatch(str(info.get("engine") or "")) else "unknown"
            return RELEASE.format(pc=names[pid], theirs=theirs, mine=mine or "unknown"), None
        if plain and info.get("nemochonk") and not info["nemochonk"].get("version"):
            time.sleep(VERSION_WAIT_S)
            info = node(specs[pid], names[pid]).call("/info", timeout=ASK_S)
            if not info.get("ok"):
                log(f"{names[pid]} does not answer: {info.get('error')!r}")
                return SILENT.format(pc=names[pid]), None
        line = other_program(names[pid], info, program) if plain else None
        if line:
            return line, None
        if not isinstance(specs[pid].get("cards"), list) or specs[pid].get("picked") is False:
            one = stage_node.served_gpus(info.get("gpus") or [], None, stage_node.lent_cards(info))
            cards = default_cards(info, one, names[pid], True, args, relay=pid != members[-1], span=spans.get(pid))[0]
            specs[pid] = {**specs[pid], "cards": cards}
            by_default(pid, names[pid], info, cards, one)
        if info.get("gpus") and not pools.cards_in_use(info, specs[pid]):
            return NO_CARD.format(pc=names[pid]), None
        line = several(info, pools.cards_in_use(info, specs[pid]), True, pid != members[-1],
                       pools.checkpoints(p.spawn()[1]))
        if line:
            return line.format(pc=names[pid]), None
        infos[pid] = info

    if p.run_config is None:
        log("this server was started without a run config")
        return NOT_MADE, None
    outdir = p.run_config.parent
    try:
        cluster = json.loads(p.file.read_text(encoding="utf-8"))
        given = {**defaults, **over}
        for n in cluster.get("nodes") or []:
            fp = str(n.get("fingerprint") or "").lower()[:16] if isinstance(n, dict) else None
            if fp in given:
                n["cards"] = given[fp]
        if g["here"] in given:
            cluster["main"] = {**(cluster.get("main") or {}), "cards": given[g["here"]]}
        cfg, reqs = stage_tune.prepare(cluster, outdir, ",".join(map(str, pool["cuts"])), str(p.run_config), p.file,
                                       ",".join(names[pid] for pid in members), ASK_S,
                                       lambda s: pinned_node(g["keys"], s))
    except (SystemExit, OSError, ValueError, KeyError, TypeError) as e:
        log(f"the new run config could not be made: {e}")
        return NOT_MADE, None
    cfg["model_name"] = p.svc.model if alone else p.written.get("model_name", cfg["model_name"])
    if alone:
        cfg.pop("log")
        if "log" in p.written:
            cfg["log"] = p.written["log"]
    layout_flags = pools.layout_flags(cfg)
    fresh = "pool_args" in p.written and not pools.args_differ(cfg["args"], p.written["pool_args"], layout_flags)
    facts = p.facts if fresh or not alone else {}
    copies, unused = [], []
    for pid, spec in zip(members, reqs):
        skipped = stage_tune.nemochonk_settings(specs[pid])[1] if plain else []
        unused += [f"{', '.join(skipped)} ({names[pid]})"] if skipped else []
        allowed = infos[pid].get("extra_allow")
        if isinstance(allowed, list) and "--lookup-max-t" not in allowed:
            return OLD_AGENT.format(pc=names[pid]), None
        refused = stage_node.refused_flags(spec.get("extra", []), allowed) if isinstance(allowed, list) else []
        if refused:
            return FLAGS.format(pc=names[pid], flags=" ".join(refused)), None
        try:
            spec["model"] = pool_copy.model_for(cfg, spec.get("model"))
            stage_tune.check_held(ctx, cfg, [spec], ASK_S, lambda s: member_node(g, s))
        except SystemExit as e:
            log(str(e))
            try:
                job = pool_copy.planned(p, g, cfg, pid, spec, member_node(g, spec))
            except stage_ship.NotHeld as e:
                return str(e), None
            except (SystemExit, OSError, ValueError, TypeError, AttributeError) as e:
                log(f"{names[pid]}'s layers cannot be copied: {e}")
                top = spec.get("end") or facts.get("layers")
                return NOT_HELD.format(pc=names[pid], layers=f"{spec['begin']} to {top - 1}" if top else
                                       f"from {spec['begin']}"), None
            line = job and (pool_copy.short(job, infos[pid])
                            or pool_copy.over(job, cfg, pools.limits(infos[pid], specs[pid])["ram_mib"]))
            if line:
                return line, None
            copies += [job] if job else []

    left = pools.first_left(outdir) if alone else []
    try:
        old = [] if alone else json.loads((outdir / "nodes.json").read_text(encoding="utf-8"))
        ours = {(s["agent"], s["port"]) for s in old + left}
    except (OSError, ValueError, TypeError, KeyError) as e:
        log(f"the old nodes.json cannot be read: {e}")
        old, ours = None, set()
    for pid, spec in zip(members, reqs):
        if (spec["agent"], spec["port"]) not in ours and runs(infos[pid], spec["port"]):
            return FOREIGN.format(pc=names[pid]), None
    new = {(s["agent"], s["port"]) for s in reqs}
    strays = [s for s in left if (s["agent"], s["port"]) not in new and
              runs(member_node(g, s).call("/info", timeout=ASK_S), s["port"])]
    asked = {(spec["name"], spec["agent"]): infos[pid] for pid, spec in zip(members, reqs)}
    used, gone = {s["agent"] for s in reqs}, []
    for s in old or []:
        n = member_node(g, s)
        info = asked.get((n.name, s["agent"])) or n.call("/info", timeout=ASK_S)
        if not info.get("ok"):
            log(f"{n.name} does not answer: {info.get('error')!r}")
            if s["agent"] in used:
                return SILENT.format(pc=n.name), None
            gone.append(s)
            continue
        port = (info.get("ports") or {}).get(str(s["port"]))
        if port and (port.get("begin"), port.get("end")) != (s.get("begin"), s.get("end")):
            log(f"{n.name}'s worker on port {s['port']} runs layers {port.get('begin')} to {port.get('end')}, not "
                f"those of nodes.json")
            return OUTSIDE, None
    if old:
        first = (entry_of(g, old[0]) or ("", {}))[1]
        if f"{first.get('host')}:{old[0]['port']}" != pools.flags(p.spawn()[1]).get("--remote-stage"):
            log(f"the engine does not link to {old[0]['name']}, the first worker of nodes.json")
            return OUTSIDE, None
    if not facts and not alone:
        return (NO_FACTS if "pool_members" in p.config else NO_LAYOUT), None

    def room_of(pid: str, info: dict) -> dict:
        return pools.reserve(info, g.get("main") if specs[pid] is None else specs[pid], p.node_facts, pid == g["here"])

    current = {pid: {**((g["results"]["pcs"].get(pid) or {}).get("info") or {}),
                     **({"idle": p.live[pid]["idle"]} if (p.live.get(pid) or {}).get("idle") else {})}
               for pid in pool["pcs"]}
    rooms = {pid: room_of(pid, current[pid]) for pid in pool["pcs"]}
    no_ram = next((pid for pid in pool["pcs"] if "ram_room" not in rooms[pid]), None)
    if no_ram:
        return NO_RAM.format(pc=names[no_ram]), None
    layout = {"pcs": pool["pcs"], "cuts": pool["cuts"], "path": "chain"}
    why = pools.probed(p.spawn()[0], facts, layout, g["results"], {"why": "needs test"}, rooms, int(time.time()),
                       p.current(g))["why"] if facts else "needs test"
    if why == pool_estimate.FAILED:
        log("the planner could not tell whether the layout fits")
        return FIT_UNKNOWN, None
    if why != "needs test":
        tight = [pid for pid in pool["pcs"]
                 if rooms[pid].get("ram_room") != room_of(pid, {**current[pid], "idle": None}).get("ram_room")]
        return NO_FIT.format(why=pools.with_names(why, names)) + "".join(
            FREE_NOW.format(pc=names[pid], gb=current[pid]["idle"]["available_mib"] / 1024) for pid in tight), None
    short = pools.tier_short(p.config, here, g.get("main"), facts, pool["cuts"][0])
    if short:
        return NO_FIT.format(why=short), None
    latest = {frozenset((e["a"], e["b"])): e for e in p.links(g)}
    for a, b in zip(pool["pcs"], pool["pcs"][1:]):
        e = latest.get(frozenset((a, b)))
        if e is None or "error" in e:
            return UNTESTED.format(a=names[a], b=names[b]), None
    if getattr(p.svc, "before_load", None) or getattr(p.svc, "model_control", None):
        return HOOKS, None
    for pid in members:
        answer = node(specs[pid], names[pid]).call("/fetch", timeout=ASK_S)
        if not answer.get("ok"):
            log(f"{names[pid]} does not answer: {answer.get('error')!r}")
            return SILENT.format(pc=names[pid]), None
        job = answer.get("fetch")
        if isinstance(job, dict) and job.get("state") == "running":
            return FETCHING.format(pc=names[pid]), None
    if not alone and (old is None or "pool_members" not in p.written):
        return OLD_CONFIG, None
    if changed(p):
        return CHANGED, None
    line = neighbours(p, g, members, infos, local, lambda pid: node(specs[pid], names[pid]))
    if line:
        return line, None
    spawn = respawned(p.svc.engine.spawn, cfg, layout_flags + (("--prefill", "--max-context") if alone else ()))
    if alone:
        spawn[4].update({k: cfg["env"][k] for k in ("STRATA_STAGE_TLS", "STRATA_REMOTE_TIMING")})
    return None, {"pool": pool, "cfg": cfg, "reqs": reqs, "old": old, "strays": strays, "ctx": ctx, "outdir": outdir,
                  "node": lambda s: member_node(g, s), "spawn": spawn, "probe": not facts, "copies": copies,
                  "gone": gone, "defaults": added, "unused": unused}


def other_program(pc: str, info: dict, mine: str | None) -> str | None:
    """Why the member `pc` (its /info `info`) cannot run a worker beside this PC's NemoChonk engine of the version
    `mine`: the line that says its node.json names no such engine or one of another version, or that one of the two gave
    no version, which may only have taken too long (NO_VERSION; the next apply asks again); None when both are the
    same."""
    own = info.get("nemochonk")
    if not mine:
        return NO_VERSION.format(pc=pool_check.MAIN)
    if not own:
        return NO_PROGRAM.format(pc=pc, mine=mine)
    if not own.get("version"):
        return NO_VERSION.format(pc=pc)
    theirs = str(own["version"])
    return None if theirs == mine else PROGRAM.format(
        pc=pc, theirs=theirs if pool_check.RELEASE.fullmatch(theirs) else "unknown", mine=mine)


def usable(info: dict, pick: list | None = None) -> list[int]:
    """The cards of a PC's facts `info` a default may run it on, in the order they run (stage_node.served_gpus): of
    those its lender lends (and of `pick`, when given), the largest CARDS_PER_PC that can share its layers
    (SMs and a top clock, NVIDIA's) and have at least gpu_fit.MIN_CARD_GB of VRAM."""
    gpus = info.get("gpus") if isinstance(info.get("gpus"), list) else []
    fit = [i for i, c in enumerate(gpus) if isinstance(c, dict) and c.get("sms") and c.get("max_clock_mhz")
           and (c.get("vram_mib") or 0) >= gpu_fit.MIN_CARD_GB * 1024 and (pick is None or i in pick)]
    return stage_node.served_gpus(gpus, fit, stage_node.lent_cards(info))[-stage_node.CARDS_PER_PC:]


def main_keeps(p, args, env: dict | None, alone: bool = False) -> str | None:
    """What the main PC of `p` (a Pool) uses that its engine turns off on two cards, by its engine's `args` and `env`:
    parking, --pipeline-windows or --loop-adapter (KEEPS, given a value other than 0, named by KEEP_NAMES), an env
    switch of KEEPS_ENV other than 0, or session files (SESSIONS: the server's or the run config's slot_save_path,
    which session_on_unload needs too); None when it uses none of them, and for an engine that takes_tier, which has
    none of these features on one card either.  `alone`, without a remote stage, the KEEPS and STRATA_SPLIT_OVERLAP work
    on two cards, and so do the session files of the Qwen4 engine."""
    if stage_tune.takes_tier(p.config):
        return None
    on, env = pools.flags(args), env or {}
    sessions = getattr(p.svc, "slot_save_path", None) or p.config.get("slot_save_path")
    keeps = [KEEP_NAMES[f] for f in KEEPS if on.get(f, "0") != "0" and not alone] + \
        [k for k in KEEPS_ENV if str(env.get(k) or "0") != "0" and not (alone and k == "STRATA_SPLIT_OVERLAP")] + \
        [SESSIONS] * bool(sessions and not (alone and qwen4_kind.is_qwen4(p.config)))
    return keeps[0] if keeps else None


def default_cards(info: dict, one: list, name: str, member: bool, args, keeps: str | None = None,
                  relay: bool = False, span: tuple | None = None,
                  pick: list | None = None) -> tuple[list[int], str | None]:
    """The cards a PC with no pick (its facts `info`, its `name`) runs on: its usable two when it has them and this
    layout can run it on them, else `one`, what it runs without a default (served_gpus' card for a `member`; for the
    main PC the cards its run config runs, or only the largest of them from refusal); with the line that says why it
    stays on `one` although two could serve, None else.  Why: DEFAULT_WHY of several()'s line for a member (a `relay`,
    an older agent, or the main's engine `args` asking for checkpoints); MAIN_KEEPS when the main PC `keeps` something
    two cards turn off in this layout (main_keeps); FEW_LAYERS when its layers `span` (FIRST, END) cannot be cut between
    them (stage_node.card_cuts). An END that is not known (None) keeps `one`, unsaid; no `span` for a main PC whose
    engine takes_tier, as one of its cards can hold experts for the other instead.  With the owner's `pick` only its
    cards count (the main PC alone)."""
    two = usable(info, pick)
    if len(two) < 2:
        return one, None
    line = DEFAULT_WHY.get(several(info, two, True, relay, pools.checkpoints(args))) if member else \
        MAIN_KEEPS if keeps else None
    if not line and span is not None:
        if span[1] is None:
            return one, None
        try:
            stage_node.card_cuts(span[0], span[1], [info["gpus"][i] for i in two])
        except ValueError:
            line = FEW_LAYERS
    return (one, line.format(pc=name, what=keeps)) if line else (two, None)


def main_default(p, info: dict, one: list, span: tuple | None, pick: list | None = None,
                 alone: bool = False) -> list[int]:
    """The cards an apply runs the main PC of `p` (its facts `info`) on with no pick, or `alone` with its owner's
    `pick`: default_cards over its layers `span`, else the largest of `one`.  A pick of two wins over what main_keeps
    names, as in a pool."""
    _, args, env, _ = p.spawn()
    return default_cards(info, pools.cards_in_use(info, {"cards": one})[-1:], pool_check.MAIN, False, args,
                         None if pick else main_keeps(p, args, env, alone),
                         span=None if stage_tune.takes_tier(p.config) else span, pick=pick)[0]


def turned_on(name: str, info: dict, cards: list, one: list) -> list[str]:
    """The `cards` of the PC `name` (its facts `info`) that are not in `one`, as an apply's lines name them."""
    return [f"{name}'s {info['gpus'][i].get('name') or 'card'}" for i in cards if i not in one]


def several(info: dict, cards: list, member: bool = False, relay: bool = False, asked: bool = False) -> str | None:
    """Why a PC (its facts `info`) cannot run on its `cards` (cards_in_use) when they are two or more, as a line with
    {pc} in it: a card that gives no SMs or top clock (stage_node.card_cuts, NVIDIA only); for a `member` also a
    `relay` (it passes layers on), an agent that does not take /start's "split" (its /info has no "start_split") and
    a main that `asked` for conversation checkpoints (pool.checkpoints), which a worker on several cards refuses at its
    hello.  None for one card or none of these."""
    if len(cards) < 2:
        return None
    if not all(info["gpus"][i].get("sms") and info["gpus"][i].get("max_clock_mhz") for i in cards):
        return NOT_NVIDIA
    if not member:
        return None
    if relay:
        return RELAY_CARDS
    if info.get("start_split") is not True:
        return AGENT_CARDS
    return CHECKPOINT_CARDS if asked else None


def one_pc(p, g: dict, pool: dict, alone: bool) -> tuple[str | None, dict | None]:
    """refusal for a pool of this PC alone: OLD_CONFIG while a pool of more PCs serves without its run config's
    "pool_members" or its nodes.json; with the cluster file's "main" block turning reading from the drive off
    (pool.drive_read) or an engine that never reads from it, NO_RAM when this PC's memory for the model is not known
    (pool.memory) and NO_DRIVE, or NO_TIER for such an engine, when it is short; NO_FIT when the card
    that would run the layers cannot hold every one (pool.tier_short); HOOKS and CHANGED as
    for any pool.
    Else run's plan: the old workers (none while this PC serves alone, as after an apply that ended "down"), those
    whose agent does not answer as "gone", the workers an unfinished first layout may have left that still run as
    "strays", no new worker, the run config less POOL_KEYS and the layout flags
    (pool.LAYOUT), and the engine's spawn without them.  It runs on main_default's cards: two of its
    pick (the "main" block's "cards"), or with none its usable two, else the largest card of the pick, or of those its
    run config names.  On two its "gpu" names both, and the engine gets the --layer-split a server start adds for them
    (layer_split_of, layer_split_value: "auto", the engine's own cut, unless the run config has a "layer_split"), which
    the run config's args do not keep; with no pick "defaults" names a card the run config did not.  An
    AMD or Intel engine runs on the largest card of a pick alone and else keeps its run config's.  One that takes_tier
    runs on both cards of a pick, one of them for experts, as in a pool (stage_tune.tier_cards; with the owner's "none"
    on the largest alone), and else keeps its run config's unless one would stay idle (pool.idle_card): then it runs on
    the default cards."""
    outdir = p.run_config.parent if p.run_config else None
    if outdir is None or not alone and ("pool_members" not in p.written or not (outdir / "nodes.json").exists()):
        return OLD_CONFIG, None
    info = p.live.get(g["here"]) or (g["results"]["pcs"].get(g["here"]) or {}).get("info") or {}
    held = pools.memory(info, g.get("main"), *p.room_facts())
    if not pools.drive_read(g.get("main"), p.config) and (held is None or held[0] < held[1]):
        short = NO_TIER if nemochonk_kind.is_nemochonk(p.config) else NO_DRIVE
        return (NO_RAM.format(pc=pool_check.MAIN) if held is None else
                short.format(held=held[0] // 2**30, needed=round(held[1] / 2**30))), None
    cfg = {k: v for k, v in p.written.items() if k not in POOL_KEYS}
    facts, picked = p.room_facts()[0], (g.get("main") or {}).get("picked") or \
        pools.idle_card(cfg, without(cfg["args"], pools.LAYOUT))
    short = pools.tier_short(p.config, info, g.get("main"), facts)
    if short:
        return NO_FIT.format(why=short), None
    if getattr(p.svc, "before_load", None) or getattr(p.svc, "model_control", None):
        return HOOKS, None
    if changed(p):
        return CHANGED, None
    try:
        ctx = stage_node.tls_context(Path(g["keys"]), False)
        old = [] if alone else json.loads((outdir / "nodes.json").read_text(encoding="utf-8"))
    except (OSError, ssl.SSLError, ValueError) as e:
        log(f"the old layout cannot be read: {e}")
        return NOT_MADE, None
    gone = [s for s in old if not member_node(g, s).call("/info", timeout=ASK_S).get("ok")]
    strays = [s for s in pools.first_left(outdir) if runs(member_node(g, s).call("/info", timeout=ASK_S), s["port"])]
    cards, one = pools.cards_in_use(info, g.get("main")) if picked else [], []
    shares = not stage_tune.takes_tier(cfg) and cfg.get("backend") not in ("hip", "sycl")
    if shares:
        end, one = p.facts.get("layers") or p.file_layers, cards or p.main_ran(info.get("gpus") or [])
        cards = main_default(p, info, one, (0, end), cards or None, True)
    layout, tier = pools.layout_flags(cfg), stage_tune.tier_cards(cfg, g.get("main"), info.get("gpus"), cards)
    cfg["args"] = without(cfg["args"], layout if cards else pools.LAYOUT) + (stage_tune.TIER_ARGS if tier else [])
    cards = tier or (cards if shares else cards[-1:])
    if cards and cards != (gpu_list(cfg) or ([] if picked else one)):
        cfg["gpu"] = cards
    split = []
    if shares and layer_split_of(cfg):
        try:
            split = ["--layer-split", layer_split_value(cfg)]
        except ValueError as e:
            log(f"the new run config could not be made: {e}")
            return NOT_MADE, None
    spawn = respawned(p.svc.engine.spawn, {**cfg, "args": cfg["args"] + split}, layout)
    if split and cfg.get("split_skip_if_fits") and "--split-skip-if-fits" not in spawn[1]:
        spawn[1].append("--split-skip-if-fits")
    return None, {"pool": pool, "cfg": cfg, "reqs": [], "old": old, "strays": strays, "ctx": ctx, "outdir": outdir,
                  "node": lambda s: member_node(g, s), "spawn": spawn,
                  "probe": False, "copies": [], "gone": gone,
                  "defaults": [] if picked else turned_on(pool_check.MAIN, info, cards, one)}


def runs(info: dict, port: int) -> bool:
    """Whether an agent's /info answer has a worker on `port`: running, supervised or waiting to restart."""
    state = (info.get("ports") or {}).get(str(port)) or {}
    return any(state.get(k) for k in ("running", "supervised", "next_restart_at"))


def changed(p) -> bool:
    """Whether the run config's file no longer holds what this server last wrote or read there."""
    try:
        return json.loads(p.run_config.read_text(encoding="utf-8-sig")) != p.written
    except (OSError, ValueError):
        return True


def neighbours(p, g: dict, members: list, infos: dict, local: bool, node) -> str | None:
    """The last of refusal's checks: each two neighbouring members of the chain hold each other in the peers/ their
    workers read (their /info's "trust" in `infos`; an agent too old to report it is not checked).  A pair that does
    not is refused with NEIGHBOURS, before anything is written, when this PC holds no certificate of one of them
    (held_certs), and with FROM_HERE when the apply or comparison was not started by a PC that may manage the pool
    (`local`, as members.refusal tells).  Otherwise each member that lacks a neighbour is given that neighbour's
    certificate in its peers/ through its /trust (`node(pid)`, pinned to the member), only an approved member's that
    this PC holds under the fingerprint of its cluster entry, and its /info is read again: HANDED when a member does not
    take them, SENT when a pair still does not report each other after that.  None when every pair holds each other."""
    specs = {pid: spec for pid, _, spec, _ in g["pcs"]}
    names = {pid: name for pid, name, _, _ in g["pcs"]}

    def lacks(pid: str, other: str) -> bool:
        trust = report(infos[pid])["trust"]
        return trust is not None and other not in trust["peers"]

    pairs = [(a, b) for a, b in zip(members, members[1:]) if lacks(a, b) or lacks(b, a)]
    if not pairs:
        return None
    try:
        held = held_certs(p, g)
    except (OSError, ValueError) as e:
        log(f"the members' certificates cannot be read: {e}")
        held = {}
    for a, b in pairs:
        if pool_members.node_fp(specs[a]) not in held or pool_members.node_fp(specs[b]) not in held:
            return NEIGHBOURS.format(a=names[a], b=names[b])
    if not local:
        return FROM_HERE.format(a=names[pairs[0][0]], b=names[pairs[0][1]])
    for i, pid in enumerate(members):
        add = [held[pool_members.node_fp(specs[q])] for q in members[max(i - 1, 0):i + 2] if q != pid and lacks(pid, q)]
        if not add:
            continue
        answer = node(pid).call("/trust", {"add": add, "peers": True}, timeout=ASK_S)
        info = node(pid).call("/info", timeout=ASK_S) if answer.get("ok") else answer
        if not info.get("ok"):
            log(f"{names[pid]} did not take its neighbours' certificates: {info.get('error')!r}")
            return HANDED.format(pc=names[pid])
        infos[pid] = info
    for a, b in pairs:
        if lacks(a, b) or lacks(b, a):
            return SENT.format(a=names[a], b=names[b])
    return None


def claim(p, req, inside: dict | None = None, own: bool = False,
          local: bool = False) -> tuple[tuple[int, dict] | None, dict | None]:
    """The apply that `req` asks for, {"name": NAME, "pcs": [IDS], "cuts": [CUTS]} of a saved pool, taken: (None, its
    plan) with p.svc.applying set, or (the answer that refuses it, None): 404 without pool data or without a saved pool
    of that name, 400 BAD_APPLY for another shape, 409 "layout_stale" when it is not that pool as pools.json has it or a
    pool of another model, the pool's busy answer while it runs something else, "settings_saving" during a Settings
    save, and "apply_refused" with refusal's line or DRAINING while the server shuts down.  The apply takes the pool
    (p.occupy) and sets svc.applying unless `inside` is the token of what the pool is busy with: a caller that holds it
    runs the apply inside that, keeps its own words in svc.applying and clears them itself.  With `inside`, `own` takes
    the layout of `req` as it is, the serving model's chain, without looking it up among the saved pools (a comparison's
    layouts are its own, with their "cards" when given), and a Settings save is waited for up to HELD_WAIT_S.  The
    plan's "from" is the PCs that serve now, in chain order, for GET /pool's "apply"."""
    g = p.gather()
    if g is None:
        return (404, {"error": {"message": "no pool data"}}), None
    if not isinstance(req, dict) or type(req.get("name")) is not str \
            or not isinstance(req.get("pcs"), list) or not all(type(x) is str for x in req["pcs"]) \
            or not isinstance(req.get("cuts"), list) or not all(type(x) is int for x in req["cuts"]):
        return (400, {"error": {"message": BAD_APPLY}}), None
    pool = {"name": req["name"], "model": p.svc.model, "pcs": req["pcs"], "cuts": req["cuts"], "path": "chain",
            **({"cards": req["cards"]} if req.get("cards") else {})} \
        if own and inside is not None else next((x for x in g["pools"] if x["name"] == req["name"]), None)
    if pool is None:
        return (404, {"error": {"message": NO_POOL}}), None
    if (pool["pcs"], pool["cuts"], pool["model"]) != (req["pcs"], req["cuts"], p.svc.model):
        return (409, {"error": {"type": "layout_stale", "message": pools.STALE}}), None
    token = p.occupy("apply") if inside is None else inside if p.doing is inside else None
    if token is None:
        return p.busy_answer(), None
    if not p.svc.config_lock.acquire(timeout=0 if inside is None else HELD_WAIT_S):
        line, kind = SAVING, "settings_saving"
    else:
        try:
            try:
                line, plan = refusal(p, g, pool, local=local)
            except Exception as e:
                log(f"the checks stopped: {e!r}")
                line = CHECKS_BROKEN
            kind = "apply_refused"
            if line is None:
                line = serving_stops(p, plan)
        finally:
            p.svc.config_lock.release()
    if line is not None:
        if inside is None:
            p.free(token)
        return (409, {"error": {"type": kind, "message": line}}), None
    return None, {**plan, "token": None if inside else token, "own": own and inside is not None, "local": local,
                  "from": g["serving"]["pcs"]}


def serving_stops(p, plan: dict) -> str | None:
    """svc.applying set to WORDS (kept when a caller set its own), unless the plan copies layers first: run sets it
    once they arrived, so the old layout serves meanwhile.  DRAINING while the server shuts down, else None."""
    with p.svc.status_lock:
        if p.svc.draining:
            return DRAINING
        if not plan["copies"]:
            p.svc.applying = p.svc.applying or WORDS
    return None


def start(p, req, local: bool = False) -> tuple[int, dict]:
    """POST /pool/apply: (status, body).  202 {"ok": true} once claim took the apply, which then runs on a thread of
    its own (GET /pool's "apply" follows it); else claim's answer."""
    answer, plan = claim(p, req, local=local)
    if answer:
        return answer
    threading.Thread(target=run, args=(p, plan), daemon=True, name="pool-apply").start()
    return 202, {"ok": True}


def apply(p, name: str, pcs: list, cuts: list, inside: dict | None = None, own: bool = False,
          local: bool = False, cards: dict | None = None) -> tuple[str, str]:
    """The saved pool `name` (with those PCs and cuts) applied by the server of `p`, waited for: how it ended,
    ("applied", "back", "down" or "unchanged", its fixed line).  A refusal is "unchanged" with its line.  `inside`,
    `own` and `cards` (an own layout's cards by PC): see claim."""
    answer, plan = claim(p, {"name": name, "pcs": pcs, "cuts": cuts, **({"cards": cards} if cards else {})}, inside,
                         own, local)
    return ("unchanged", answer[1]["error"]["message"]) if answer else run(p, plan)


def step(p, name: str, pc: str | None = None, steps: int | None = None) -> None:
    """The apply's next step in p.apply_state: "waiting" for requests, "stopping", "worker" (with the PC's name),
    "main" or "back"; the one before it counts as done."""
    s = p.apply_state
    p.apply_state = {**s, "step": name, "pc": pc, "done": s["done"] + (s["step"] is not None),
                     "steps": steps or s["steps"]}
    p.step_at = time.time()


def shown(p) -> dict:
    """GET /pool's "apply": p.apply_state with the seconds spent in its step while it runs.  A "down" result (the
    cut-off apply found at start-up included) is dropped for good once the server's engine is loaded again
    (svc.loaded(), what /load and /unload read; a start is not loaded until READY): the old layout serves then.  Only
    p.served_again is set, never p.apply_state, so a new apply's state is never overwritten."""
    s = p.apply_state
    if s["result"] == "down" and p.svc.loaded():
        p.served_again = s
    if s is getattr(p, "served_again", None):
        s = pools.NO_APPLY
    return {**s, "step_s": int(time.time() - p.step_at) if s["running"] else None}


def ended(p, result: str, line: str) -> tuple[str, str]:
    """The apply's end in p.apply_state and the server's log: (result, line)."""
    s = p.apply_state
    p.apply_state = {**s, "running": False, "step": None, "pc": None, "result": result, "line": line,
                     "done": s["steps"] if result == "applied" else s["done"], "at": int(time.time())}
    log(line)
    return result, line


def respawned(spawn: tuple, cfg: dict, swap: tuple = pools.LAYOUT) -> tuple:
    """The engine's `spawn` with only the layout flags changed: every copy of pool.LAYOUT (or of the flags `swap`
    names) dropped from its args and the run config `cfg`'s added after them, and STRATA_REMOTE_ROWS as `cfg`'s env
    has it.  A first layout also swaps --prefill and --max-context, which stage_tune.prepare may set, so the engine
    runs on what its workers, its facts and its next start get.  When the new layout has a remote stage and `spawn`
    runs DFlash2 (the main PC's Auto picked it while it served alone), its drafter options and --spec are swapped for
    the run config's MTP ones, as a server start on that run config decides (drafting.blocked_by: DFlash2 does not run
    beside a remote stage, and the engine ends at once without an MTP to fall back on).  A `cfg` that names its cards
    ("gpu", a CUDA engine) sets CUDA_VISIBLE_DEVICES to them in that order, as a server start does beside
    --layer-split or --peer-device."""
    args, given, mtp = list(spawn[1]), pools.flags(cfg["args"]), []
    if "--remote-stage" in given and pools.flags(args).get("--draft") == "dflash2":
        args, swap = drafting.strip_mtp_flags(drafting.strip_draft_flags(args)), swap + ("--spec",)
        mtp = [x for f in drafting.MTP_ONLY_FLAGS if f in given
               for x in ((f,) if given[f] is True else (f, str(given[f])))]
    out = without(args, swap) + [x for f in swap if f in given for x in (f, str(given[f]))] + mtp
    env = dict(os.environ if spawn[4] is None else spawn[4])
    env.pop("STRATA_REMOTE_ROWS", None)
    rows = (cfg.get("env") or {}).get("STRATA_REMOTE_ROWS")
    env.update({} if rows is None else {"STRATA_REMOTE_ROWS": rows})
    if gpu_list(cfg) and cfg.get("backend") not in ("hip", "sycl"):
        env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=",".join(map(str, gpu_list(cfg))))
    return (spawn[0], out, spawn[2], spawn[3], env, *spawn[5:])


def without(args: list, names: tuple) -> list:
    """`args` with every flag of `names` dropped, each with the value after it."""
    out, i = [], 0
    while i < len(args):
        if args[i] in names:
            i += 2
        else:
            out.append(args[i])
            i += 1
    return out


def main_started(svc, spawn: tuple, stop=None, first: str | None = None) -> str | None:
    """The server's engine started on `spawn` with one try, then what follows every load (svc.after_load, holding
    svc.fifo as its callers do: the saved conversation, the VRAM reserve): None when it said READY within
    MAIN_READY_S, whatever its own engine_ready_s says; else it is ended and WHY_MAIN (WHY_CANCELLED when `stop()`
    said so meanwhile, which ends the wait at once), or WHY_UNLOAD when that start is still going END_S after it was
    told to end (the engine must then not be started again).  An engine that ended because its first worker, named
    `first`, reads prompts in smaller chunks than it sends (CHUNK in its error) gives WHY_CHUNK.  The caller must not
    hold svc.fifo."""
    engine, done, errors = svc.engine, [], []
    engine.spawn = spawn

    def start() -> None:
        try:
            engine.restart(tries=1)
            with svc.fifo:
                svc.after_load()
            done.append(True)
        except Exception as e:
            log(f"the engine did not start: {e}")
            errors.append(str(e))

    t = threading.Thread(target=start, daemon=True, name="pool-apply-main")
    t.start()
    deadline = time.monotonic() + MAIN_READY_S
    while t.is_alive() and time.monotonic() < deadline and not (stop and stop()):
        t.join(min(0.5, max(deadline - time.monotonic(), 0)))
    if not t.is_alive():
        chunk = first and any(CHUNK in e for e in errors)
        return None if done else WHY_CHUNK.format(pc=first) if chunk else WHY_MAIN
    cancelled = bool(stop and stop())
    log("the load was cancelled, so the engine is ended" if cancelled else
        f"the engine did not say READY in {MAIN_READY_S:.0f} s, so it is ended")
    try:
        engine.unload()
    except Exception as e:
        log(f"the engine could not be ended: {e}")
    t.join(END_S)
    return WHY_UNLOAD if t.is_alive() else WHY_CANCELLED if cancelled else WHY_MAIN


def checked_again(p, plan: dict) -> tuple[str | None, dict | None]:
    """refusal asked once more for the claimed pool, after the wait for requests and before anything stops, with the
    pool as pools.json holds it now (STALE when it changed; a caller's own layout as it was given), all but "already
    serving", which claim asked while the pool was held as it is now: (the line that refuses it now, None) or (None,
    the new plan)."""
    was = plan["pool"]
    try:
        g = p.gather()
        pool = None if g is None else was if plan["own"] else next((x for x in g["pools"] if x["name"] == was["name"]),
                                                                   None)
        if pool is None or (pool["pcs"], pool["cuts"], pool["model"]) != (was["pcs"], was["cuts"], was["model"]):
            return pools.STALE, None
        return refusal(p, g, pool, True, plan["local"])
    except Exception as e:
        log(f"the checks stopped: {e!r}")
        return CHECKS_BROKEN, None


def unrecord(outdir: Path) -> None:
    """apply.json deleted; when it cannot be, the server's log says so (the next start then finds it)."""
    try:
        (outdir / pools.APPLY_FILE).unlink(missing_ok=True)
    except OSError as e:
        log(f"apply.json cannot be deleted: {e}")


def run(p, plan: dict) -> tuple[str, str]:
    """A claimed apply (claim's plan), waited for: the requests that run cancelled first while a worker of the serving
    layout is gone (Pool.worker_gone: they cannot finish), the layers members lack copied to them while the old layout
    serves (copied), without saved facts (a first layout) those read then (probe), then requests drained (drain; past
    WAIT_S nothing is changed), the checks asked again (checked_again: a refusal now, or layers still to copy, changes
    nothing either), apply.json written, the engine unloaded, the old workers stopped (one that does not stop counts as
    a failed start), the new ones started through stage_tune.start_workers, the last first, the engine started on the
    new layout flags (main_started, whose load a cancel of the copy or of the job ends, unless that cancel came before:
    an apply that puts a layout back) once the pool's cuts and members are switched with the flags (switch), so
    GET /pool's serving is the layout that engine starts on, then nodes.json, the run config (under the Settings' lock)
    and apply.json deleted, and the pool's run config follows, and so do the agents the Pools card asks
    (svc.stages.agents_cfg).  Any failure switches the old cuts, members and flags back and takes the way back (back);
    an exception nothing else catches ends it as "down", with the old ones switched back unless the new run config was
    written.  svc.applying is cleared and the pool freed at the end, unless it ran inside a caller's hold (see claim).
    A pool of this PC alone starts no worker, removes nodes.json and takes "pool_cuts" and "pool_members" out of the
    pool's run config.  Returns (result, line), as ended."""
    svc, engine, name, cfg, reqs = p.svc, p.svc.engine, plan["pool"]["name"], plan["cfg"], plan["reqs"]
    outdir, old_spawn, old_pool = plan["outdir"], engine.spawn, (p.cuts, p.config)
    if p.worker_gone():
        svc.cancel_owned_requests()
    p.apply_state, p.step_at = {**pools.NO_APPLY, "running": True, "pool": name, "pcs": plan["pool"]["pcs"],
                                "cuts": plan["pool"]["cuts"], "from": plan["from"], "step": "waiting",
                                "steps": 3 + len(reqs) + plan["probe"] + len(plan["copies"])}, time.time()
    started, why = [], None
    try:
        got = copied(p, plan)
        if got:
            return got
        stop = None if pool_copy.stopped(p) else lambda: pool_copy.stopped(p)
        got = probe(p, plan) if plan["probe"] else None
        if got:
            return got
        if not drain(svc, WAIT_S):
            return ended(p, "unchanged", DRAINED)
        try:
            line, fresh = checked_again(p, plan)
            if not line and fresh["copies"]:
                job = fresh["copies"][0]
                line = NOT_HELD.format(pc=job["name"], layers=pool_copy.layers(job))
            if line:
                return ended(p, "unchanged", line)
            plan = {**plan, **fresh}
            cfg, reqs = plan["cfg"], plan["reqs"]
            try:
                pool_check.write_results(outdir / pools.APPLY_FILE, {"v": 1, "pool": name,
                                                                     "from": {"main": p.written, "nodes": plan["old"]},
                                                                     "to": {"main": cfg, "nodes": reqs}})
            except Exception as e:
                log(f"apply.json cannot be written: {e}")
                return ended(p, "unchanged", NOT_RECORDED)
            try:
                step(p, "stopping")
                engine.unload()
            except Exception as e:
                log(f"the engine did not stop: {e}")
                why = WHY_UNLOAD
        finally:
            svc.fifo.release()
        if why:
            return back(p, plan, [], old_spawn, why, workers=False)
        try:
            why = forward(p, plan, started)
        except Exception as e:
            log(f"the apply stopped: {e!r}")
            why = WHY_BROKEN
        if why is None:
            step(p, "main")
            keys = POOL_KEYS + ("gpu",)
            switch(p, cfg.get("pool_cuts"), {**{k: v for k, v in p.config.items() if k not in keys},
                                             **{k: cfg[k] for k in keys if k in cfg}}, plan["spawn"])
            why = main_started(svc, plan["spawn"], stop, reqs[0]["name"] if reqs else None)
        if why is None:
            try:
                if reqs:
                    pool_check.write_results(outdir / "nodes.json", reqs)
                else:
                    (outdir / "nodes.json").unlink(missing_ok=True)
                with svc.config_lock:
                    pool_check.write_results(p.run_config, cfg)
            except Exception as e:
                log(f"the new layout's files cannot be written: {e}")
                with contextlib.suppress(Exception):
                    if plan["old"]:
                        pool_check.write_results(outdir / "nodes.json", plan["old"])
                    else:
                        unlinked(outdir / "nodes.json")
                why = WHY_FILES
        if why is not None:
            switch(p, *old_pool, old_spawn)
            return back(p, plan, started, old_spawn, why, restart=why != WHY_UNLOAD)
        p.written, p.asked_at = cfg, 0.0
        svc.stages.agents_cfg = cfg.get("stage_agents")
        unrecord(outdir)
        gone = ", ".join(dict.fromkeys(s["name"] for s in plan["gone"]))
        unused = plan.get("unused")
        return ended(p, "applied", APPLIED.format(pool=name) + (GONE.format(pcs=gone) if gone else "")
                     + (UNUSED.format(left="; ".join(unused)) if unused else ""))
    except Exception as e:
        log(f"the apply stopped: {e!r}")
        if p.written is not cfg:
            switch(p, *old_pool, old_spawn)
        return ended(p, "down", (DOWN if plan["old"] else ALONE_DOWN).format(pool=name, why=WHY_BROKEN))
    finally:
        if plan["token"]:
            with svc.status_lock:
                svc.applying = None
            p.free(plan["token"])


def switch(p, cuts: list | None, config: dict, spawn: tuple) -> None:
    """The pool's cuts and run config and the engine's arguments set at once, under p.lock, which Pool.gather reads
    them under: a look sees the layout before or the one after, never the members of one and the flags of the other.
    When the config's cards ("gpu") change, the server's own record of them follows (as its start sets them), and its
    hardware sampler, the Monitor's tiles, is built again on them once the lock is let go; when that fails the old one
    stays."""
    with p.lock:
        moved = gpu_list(config) != gpu_list(p.config)
        if moved:
            p.svc.gpus = p.svc.gpu_indices = gpu_list(config)
            p.svc.gpu_index = monitored_gpu(gpu_list(config), spawn[4], config.get("backend"))
        p.cuts, p.config, p.svc.engine.spawn = cuts, config, spawn
    old = getattr(p.svc, "telemetry", None)
    if moved and old is not None:
        try:
            p.svc.telemetry = None
            p.svc.start_telemetry()
        except Exception as e:
            log(f"the Monitor's sampler could not be built on the new cards, the old one stays: {e!r}")
            p.svc.telemetry = old
            return
        old.close()


def copied(p, plan: dict) -> tuple[str, str] | None:
    """The plan's copies made one after the other (pool_copy.copy, step "copying" with the member's name) while the
    old layout serves, then svc.applying set (serving_stops): None; else how the apply ended, "unchanged" with the
    copy's line or DRAINING.  A cancel asked before the apply started (pool_copy.cancel) does not carry over."""
    p.copy_stop.clear()
    for job in plan["copies"]:
        step(p, "copying", job["name"])
        line = pool_copy.copy(p, job)
        if line:
            return ended(p, "unchanged", line)
    line = serving_stops(p, {"copies": []}) if plan["copies"] else None
    return ended(p, "unchanged", line) if line else None


def probe(p, plan: dict) -> tuple[str, str] | None:
    """A first layout's facts, read as stage_tune.py start reads them (stage_tune.pool_facts on the new run config,
    plan["cfg"], run by the engine's own exe in the environment its new start gets: library folders, card selection
    and the rest of server.child_env's): requests waited for (drain), this PC's engine unloaded, since that probe
    takes a CUDA context and VRAM, then started again on its own arguments (main_started), and the facts saved in the
    run config with the engine args they were read with.  None once they are saved and the engine serves again; else
    how the apply ended: this PC serving alone ("unchanged") or nothing serving ("down")."""
    svc, spawn, name = p.svc, p.svc.engine.spawn, plan["pool"]["name"]
    if not drain(svc, WAIT_S):
        return ended(p, "unchanged", DRAINED)
    step(p, "facts")
    facts = None
    try:
        svc.engine.unload()
        facts, node = stage_tune.pool_facts({**plan["cfg"], "exe": p.spawn()[0], "env": plan["spawn"][4]})
    except Exception as e:
        log(f"the model's facts were not read: {e!r}")
    finally:
        svc.fifo.release()
    why = main_started(svc, spawn)
    if why:
        return ended(p, "down", (ALONE_STUCK if why == WHY_UNLOAD else ALONE_DOWN).format(pool=name, why=why))
    if not facts:
        return ended(p, "unchanged", FACTS_LOST)
    new = {**p.written, "pool_facts": facts, "pool_node_facts": node, "pool_args": list(plan["cfg"]["args"])}
    try:
        with svc.config_lock:
            pool_check.write_results(p.run_config, new)
    except Exception as e:
        log(f"the model's facts cannot be saved in the run config: {e}")
        return ended(p, "unchanged", FACTS_LOST)
    kv = str(node.get("kv_host_layer"))
    p.written, p.facts, p.node_facts = new, facts, {"kv_host_layer": kv} if kv.isdigit() else {}
    return None


def forward(p, plan: dict, started: list) -> str | None:
    """The old workers stopped and the new ones started, the last first, each started one added to `started` (and one
    whose start raised, as its port may have changed): the reason the first that failed gives, None when all went;
    a relay whose next worker refused its link (REFUSED in its log) names that next worker.
    The workers an unfinished first layout left (refusal's "strays") are stopped too, but one that does not stop is
    only named in the log.  An old worker whose agent did not answer (refusal's "gone") is not asked."""
    olds = [(plan["node"](s), s["port"]) for s in plan["old"] if s not in plan["gone"]]
    lines = stage_tune.stop_workers(olds, CALL_S)
    for line in lines + stage_tune.stop_workers([(plan["node"](s), s["port"]) for s in plan["strays"]], CALL_S):
        log(line)
    stuck = next((n.name for (n, _), line in zip(olds, lines) if not line.endswith(" stopped")), None)
    if stuck:
        return WHY_STOP.format(pc=stuck)
    for spec in reversed(plan["reqs"]):
        step(p, "worker", spec["name"])
        worker = (plan["node"](spec), spec["port"])
        try:
            failed = stage_tune.start_workers(plan["ctx"], [spec], CALL_S, plan["node"])
        except Exception:
            started.append(worker)
            raise
        if failed:
            log(f"{failed[0]}: {failed[1]}")
            later = plan["reqs"][plan["reqs"].index(spec) + 1:]
            if later and REFUSED in failed[1]:
                return WHY_REFUSED.format(pc=later[0]["name"], prev=spec["name"])
            return (WHY_MEMORY if failed[2] else WHY_START).format(pc=spec["name"])
        started.append(worker)
    return None


def back(p, plan: dict, started: list, old_spawn: tuple, why: str, workers: bool = True,
         restart: bool = True) -> tuple[str, str]:
    """The way back after `why`: the engine given its old arguments `old_spawn` again, every new worker that started
    stopped by agent and port (a failing one was stopped by start_workers), the old workers started from the old
    nodes.json (`workers`: they were stopped), the engine started on `old_spawn` with one try (unless `restart` is
    false: a start that could not be ended is still going), or ended when the old workers did not start (it may still
    run on the new layout).  A new worker that does not stop is named in the log and in the line.  apply.json is deleted
    when the old layout serves again ("back"; after a first layout or undone only when every new worker stopped, so
    pool.first_left still names one that may run and the next apply stops it), kept when it does not ("down", and the
    server's log names the command that starts the old workers; the line is STUCK when a start of the engine could not
    be ended, which only a restart of the server frees).  After a first layout (no old workers) the old layout is this
    PC alone, and the lines say so (ALONE_BACK, ALONE_DOWN, ALONE_STUCK); after undone (plan["undo"]) they say only
    whether it serves alone again (ALONE_SERVES, UNDONE).  When an old worker's agent did not answer (refusal's "gone"),
    the old layout cannot come back: no old worker and no engine is started, and the line is OLD_GONE ("down")."""
    name, alone, undo, got = plan["pool"]["name"], not plan["old"], plan.get("undo"), None
    gone = ", ".join(dict.fromkeys(s["name"] for s in plan.get("gone", [])))
    step(p, "back", steps=p.apply_state["done"] + 2)
    p.svc.engine.spawn = old_spawn
    left = []
    try:
        lines = stage_tune.stop_workers(started, CALL_S)
        for (n, _), line in zip(started, lines):
            log(line)
            left += [] if line.endswith(" stopped") else [n.name]
        failed = (gone, "does not answer") if gone else \
            stage_tune.start_workers(plan["ctx"], plan["old"], CALL_S, plan["node"]) if workers else None
    except Exception as e:
        failed = ("an agent", repr(e))
    if failed:
        log(f"the old layout: {failed[0]}: {failed[1]}")
        try:
            p.svc.engine.unload()
        except Exception as e:
            log(f"the engine could not be ended: {e}")
    tried = plan.get("defaults") or []
    still = (LEFT.format(pcs=", ".join(left)) if left else "") + (DEFAULT_OFF.format(
        cards=" and ".join(tried), it="it" if len(tried) == 1 else "them") if tried else "")
    stuck = not restart
    if not failed and restart:
        got = main_started(p.svc, old_spawn)
        if got is None:
            if not (alone and left):
                unrecord(plan["outdir"])
            line = ALONE_SERVES.lstrip() if undo else (ALONE_BACK if alone else BACK).format(pool=name, why=why)
            return ended(p, "back", line + still)
        stuck = got == WHY_UNLOAD
    if gone and not stuck:
        return ended(p, "down", OLD_GONE.format(pool=name, why=why, pcs=gone) + still)
    if alone:
        head = UNDONE.format(why=got or WHY_BROKEN) if undo else NOT_ALONE.format(pool=name, why=why)
        return ended(p, "down", head + (RESTART_ALONE if stuck else SEND) + still)
    log("to start the old workers, start the agent of every worker that does not answer, then run: "
        f"{pools.restart_command(p.file, p.run_config)}")
    return ended(p, "down", (STUCK if stuck else DOWN).format(pool=name, why=why) + still)


def undone(p, cfg: dict, spawn: tuple) -> tuple[str, str]:
    """The layout that serves taken back to this PC alone by a caller that holds the pool and svc.applying (the
    fastest setup's job, which gave the pool its first layout from there): requests drained (drain; past WAIT_S nothing
    is changed), apply.json written as a first layout of what serves now writes it, so a server stop from here on is
    cleared up as one (pool.cut_off, pool.first_left), the one-PC run config `cfg` written back with the facts saved
    since (FACT_KEYS) and nodes.json removed, the pool switched to it and to `spawn` (switch), the engine unloaded;
    then the way back of a first layout (back) stops every worker of nodes.json and starts the engine on `spawn`, its
    arguments from before.  Returns (result, line) as back does, or "unchanged" with NODES_UNREAD, DRAINED,
    NOT_RECORDED or NOT_WRITTEN when nothing was changed."""
    svc, outdir, g = p.svc, p.run_config.parent, p.gather()
    new = {**cfg, **{k: p.written[k] for k in FACT_KEYS if k in p.written}}
    p.apply_state, p.step_at = {**pools.NO_APPLY, "running": True, "pool": ALONE_POOL, "pcs": [g["here"]] if g else [],
                                "from": g["serving"]["pcs"] if g else [], "step": "waiting", "steps": 3}, time.time()
    try:
        nodes = json.loads((outdir / "nodes.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        log(f"nodes.json cannot be read: {e}")
        return ended(p, "unchanged", NODES_UNREAD)
    if not drain(svc, WAIT_S):
        return ended(p, "unchanged", DRAINED)
    try:
        try:
            pool_check.write_results(outdir / pools.APPLY_FILE, {"v": 1, "pool": ALONE_POOL,
                                                                 "from": {"main": new, "nodes": []},
                                                                 "to": {"main": p.written, "nodes": nodes}})
        except Exception as e:
            log(f"apply.json cannot be written: {e}")
            return ended(p, "unchanged", NOT_RECORDED)
        try:
            with svc.config_lock:
                pool_check.write_results(p.run_config, new)
        except Exception as e:
            log(f"the run config cannot be written: {e}")
            unrecord(outdir)
            return ended(p, "unchanged", NOT_WRITTEN)
        try:
            unlinked(outdir / "nodes.json")
        except OSError as e:
            log(f"nodes.json cannot be removed: {e}")
        p.written, p.asked_at = new, 0.0
        switch(p, new.get("pool_cuts"), {**{k: v for k, v in p.config.items() if k not in POOL_KEYS + ("gpu",)},
                                         **{k: new[k] for k in ("gpu",) if k in new}}, spawn)
        svc.stages.agents_cfg = new.get("stage_agents")
        step(p, "stopping")
        try:
            svc.engine.unload()
        except Exception as e:
            log(f"the engine did not stop: {e}")
    finally:
        svc.fifo.release()
    plan = {"pool": {"name": ALONE_POOL}, "old": [], "ctx": None, "node": lambda s: member_node(g, s),
            "outdir": outdir, "undo": True}
    return back(p, plan, [(plan["node"](s), s["port"]) for s in nodes], spawn, None)
