"""Copying a member the layers a layout gives it that its drive does not hold, before an apply loads that layout.

Apply's checks (pool_apply.refusal) ask planned for each member that lacks bytes of its new layers: what to send
(stage_ship.wanted cut by to_send to what its /ranges lacks), from which PC (source), checked against the member's
free disk (short).  The apply then copies them (copy, stage_ship.ship) while the old layout still serves, and only
then stops serving for the load.  Pool.copies holds each copy's state for GET /pool's "copy".  A copy that is
cancelled (cancel, or the job it runs in) or cut off leaves the member's files as they were plus what arrived, which
its agent records, so the next copy goes on from there.  Nothing comes from the internet, and no download is asked
for.

Only the main PC sends today: a member's agent takes /put from its overseers alone (the main PC), and no agent has
a route that reads its files out for another PC.
"""
from __future__ import annotations

import urllib.parse

import stage_node
import stage_ship
import stage_tune
from serve import members, pool as pools

ASK_S = 10
NO_DISK = "{pc} has too little free disk for layers {layers}: they need {need} GB, it has {free} GB."
OVER = "{pc} may use at most {most} GB of RAM, and layers {layers} need {need} GB."
FAILED = "Layers {layers} could not be copied to {pc}: {why}."
CANCELLED = "Cancelled while layers {layers} were copied to {pc}. What arrived is kept for next time."
WHY_FULL = "its drive is too full"
WHY_GONE = "its agent stopped answering"
WHY_LOG = "the server's log says why"
IDLE = "No layers are being copied."
FULL = ("No space", "Errno 28", "not enough space")
GONE = ("Connection", "timed out", "Errno 111", "10061", "10054")


def log(msg: str) -> None:
    """A line in the server's log."""
    print(f"[strata] pool copy: {msg}", flush=True)


def model_of(cfg: dict) -> dict:
    """The member "model" that names the main's own files of the run config `cfg` (stage_tune.model_files), as an
    approve names a member's model once it holds them (members.model_of)."""
    native, pack, profile = stage_tune.model_files(cfg)
    return members.model_of({"native": native, "pack": pack, "profile": profile})


def model_for(cfg: dict, named) -> dict:
    """The "model" a member's worker gets for the run config `cfg`: `named` (its cluster entry's) when that is the same
    model file, with a pack only when the main's has one, else the main's own names (model_of), as for an entry that
    names none: one entry holds one model, so after the server was started on another the entry still names the last."""
    own = model_of(cfg)
    same = isinstance(named, dict) and named.get("native") == own["native"] and ("pack" in named) == ("pack" in own)
    return named if same else own


def speeds(p, g: dict) -> dict:
    """Each tested pair of `g`'s PCs (a frozenset of their ids): the slower way of its link in Mbit/s, None without
    both."""
    out = {}
    for e in p.links(g):
        mbit = pools.link_view(e, None, 0)["mbit"]
        out[frozenset((e["a"], e["b"]))] = min(mbit) if all(map(pools.number, mbit)) else None
    return out


def source(target: str, holders: list[str], links: dict, here: str) -> str:
    """The PC a copy to `target` comes from, of the PCs that hold its layers and can send them (`holders`): the one
    with the fastest measured link to the target (`links`, as speeds gives them), the main PC `here` when the figures
    are equal or one is missing."""
    figures = {pc: links.get(frozenset((pc, target))) for pc in holders}
    if not all(figures.values()):
        return here
    return max(holders, key=lambda pc: (figures[pc], pc == here))


def planned(p, g: dict, cfg: dict, pid: str, spec: dict, node) -> dict | None:
    """What member `pid` (its nodes.json entry `spec`, its agent `node`) lacks to run its layers of the run config
    `cfg`'s model under the names spec["model"] gives: {"pid", "name", "node", "items" (to send), "bytes", "layers"
    ([first, last]), "from" (source's name)}, None when it lacks nothing.  ValueError (or OSError) when that cannot
    be told: this PC's files cannot be read, the member names another model, or its agent's answers cannot be used."""
    native, pack, profile = stage_tune.model_files(cfg)
    if spec["model"].get("native") != native.name:
        raise ValueError(f"its model {spec['model']} is not this PC's {native.name}")
    lo, hi = spec["begin"], spec.get("end") or stage_tune.model_layers(str(native))[0]
    ask = lambda rel: node.call(f"/ranges?path={urllib.parse.quote(rel)}", timeout=ASK_S)  # noqa: E731
    items = stage_ship.to_send(ask, stage_ship.wanted(native, pack, profile, spec["model"], lo, hi))
    if not items:
        return None
    names = {q: name for q, name, _, _ in g["pcs"]}
    return {"pid": pid, "name": names[pid], "node": node, "items": items, "bytes": sum(it.nbytes for it in items),
            "layers": [lo, hi - 1], "from": names[source(pid, [g["here"]], speeds(p, g), g["here"])]}


def short(job: dict, info: dict) -> str | None:
    """NO_DISK when the member's /info `info` says its data folder's drive has less free space than the copy `job`
    sends, else None (also when the drive's room is not known: a full drive then fails the copy)."""
    free = (info.get("drive") or {}).get("free_mib")
    if type(free) is not int or free << 20 >= job["bytes"]:
        return None
    return NO_DISK.format(pc=job["name"], layers=layers(job), need=f"{job['bytes'] / 1e9:.1f}",
                          free=f"{(free << 20) / 1e9:.1f}")


def over(job: dict, cfg: dict, most: int | None) -> str | None:
    """OVER when the experts of the layers the copy `job` is for need more RAM than `most`, the PC's RAM limit in MiB
    (pool.limits': the lower of its lender's and the owner's), read from the headers of the run config `cfg`'s model
    as the agent reads them at /start (stage_node.experts_mib); None without a limit, within it, or when the headers
    cannot be read (the agent then decides)."""
    if most is None:
        return None
    try:
        need = stage_node.experts_mib(str(stage_tune.model_files(cfg)[0]), job["layers"][0], job["layers"][1] + 1)
    except (SystemExit, OSError, ValueError) as e:
        log(f"the size of layers {layers(job)} cannot be read: {e}")
        return None
    return OVER.format(pc=job["name"], most=f"{most / 1024:g}", layers=layers(job), need=f"{need / 1024:.1f}") \
        if need > most else None


def layers(job: dict) -> str:
    """A copy's layers in words: "43 to 45"."""
    return "{} to {}".format(*job["layers"])


def stopped(p) -> bool:
    """Whether the copy that runs is to stop: cancelled here (cancel), or the job it runs in was."""
    return p.copy_stop.is_set() or any(r is not None and r.cancel.is_set() for r in (p.fastest_run, p.bench_run))


def send(job: dict, stop_when) -> None:
    """The items of `job` shipped to its member's agent, pinned to its certificate (stage_ship.ship with
    `stop_when`)."""
    stage_ship.ship(stage_ship.Agent(job["node"].agent, job["node"].ctx), job["items"], say=log, stop_when=stop_when)


def copy(p, job: dict) -> str | None:
    """The copy `job` (planned's), waited for, its state in p.copies[pid] meanwhile ({"state": "copying", "layers",
    "from", "done_bytes", "total_bytes"}): None once every byte arrived (the state dropped), CANCELLED when it was
    stopped (stopped; the state dropped too), else FAILED with why in a few words (WHY_FULL, WHY_GONE or WHY_LOG; the
    whole reason in the log), kept as {"state": "failed", "layers", "from", "line"} until the next copy to that PC."""
    pid = job["pid"]
    p.copies[pid] = {"state": "copying", "layers": job["layers"], "from": job["from"], "done_bytes": 0,
                     "total_bytes": job["bytes"]}

    def stop_when(sent: int) -> bool:
        p.copies[pid] = {**p.copies[pid], "done_bytes": sent}
        return stopped(p)

    try:
        send(job, stop_when)
        p.copies.pop(pid, None)
        return None
    except SystemExit as e:
        why = str(e)
    except Exception as e:
        why = repr(e)
    if why == stage_ship.STOPPED:
        p.copies.pop(pid, None)
        return CANCELLED.format(layers=layers(job), pc=job["name"])
    log(f"layers {layers(job)} to {job['name']}: {why}")
    short_why = WHY_FULL if any(k in why for k in FULL) else WHY_GONE if any(k in why for k in GONE) else WHY_LOG
    line = FAILED.format(layers=layers(job), pc=job["name"], why=short_why)
    p.copies[pid] = {"state": "failed", "layers": job["layers"], "from": job["from"], "line": line}
    return line


def cancel(p) -> tuple[int, dict]:
    """POST /pool/copy/cancel: the copy that runs stops once the pieces in flight are answered, and the apply it
    belongs to changes nothing.  200 {"ok": true}, or 409 "copy_idle" when none runs."""
    if not any(c.get("state") == "copying" for c in p.copies.values()):
        return 409, {"error": {"type": "copy_idle", "message": IDLE}}
    p.copy_stop.set()
    return 200, {"ok": True}
