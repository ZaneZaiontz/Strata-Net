"""The Monitor's health check: which PCs of the pool need a look, judged on the server with limits built in.

One judge: the server's own check (stages.StageMonitor.look) every stages.ROUND_S, page or no page.  It judges what it
has just asked for: this PC's tiles, the links of a remote stage ("stages": from the engine's log and the workers'
agents, asked in that same check), and every card's figures from GET /live alone, through one gate per agent
(stages.live_gate): each PC of the pool in use by its id (Pool.read_lives, PCs on standby included), a worker in no
pool by its address ("stages"' own /live).  "Silent" and "gone" come from the pool's last read of the serving workers,
stamped with when that read began.  A fact older than two checks is not known.  GET /metrics?workers=1 returns the last
check's problems as "problems", one entry per PC and kind, in chain order, and when that check ran as "checked_at":
{"pc": the PC's place in the chain (0 for this PC, N for the Nth worker of "stages"), or None for a PC on standby or
 one the chain does not show yet, "id": the PC's id in the pool, or None for a PC in no pool, "name": its name in the
 pool, "kind": "link" | "agent" | "worker" | "hot" | "vram" | "ram",
 "value": the link's state, "silent" or "gone", the hottest card's °C, the least VRAM free on a card in MiB, or the
 RAM available in MiB, "since": when the server first saw it}.
Anything a member sends that is not a number is not known, and what is not known is not judged.
"""
from __future__ import annotations

import math
import threading
import time

LIMITS = {"hot": (85.0, 82.0), "vram": (256.0, 512.0), "ram": (512.0, 1024.0)}
"""Each kind's limit and where it ends again, a little past the limit so a figure sitting on it does not start and
end over and over: hot from 85 °C until under 82 °C; VRAM nearly full while a card has less than 256 MiB free, until
it has 512 MiB; RAM nearly full while less than 512 MiB is available, until 1 GiB is.  The planner leaves a worker
about 0.8 GiB available beside its own 3.7 GiB (pool.reserve, stage_node.FREE_KEEP_MIB), and a card that shares the
system's memory keeps the engine's desktop reserve (4 GiB or more), so neither starts it."""
GRACE_S = {"link": 10.0, "agent": 20.0, "worker": 20.0}
"""How long a state lasts before it is a problem: a link not connected, an agent that does not answer (checked every
15 s), no worker running.  A first link still being made ("connecting") has the time an apply gives the main
engine to start (pool_apply.MAIN_READY_S, start_grace)."""
MISSING_S = 30.0
"""How long a problem outlives its figure's last read (a /live that failed once ends nothing)."""
FRESH_S = 30.0
"""How old a fact may be and still be judged: two of the server's own checks."""
DOWN = ("down", "connecting", "reconnecting", "idle")
GONE = False
"""A figure of a PC known to be offline: its problem ends at once, where a figure that is only missing keeps it for
MISSING_S."""


def num(x) -> float | None:
    """`x` when it is a real number, else None: a member can send anything."""
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) else None


def free_mib(used, total, scale=1.0) -> float | None:
    """The room left in MiB (`scale`: the figures' unit in MiB), None when not known or not sensible."""
    used, total = num(used), num(total)
    return (total - used) * scale if used is not None and total and 0 <= used <= total else None


def room(x) -> float | None:
    """Room in MiB a member sent: `x` when it is a number of at least 0, else not known."""
    x = num(x)
    return x if x is not None and x >= 0 else None


def card_figures(cards) -> dict:
    """The hottest of `cards` (a /live's "gpus") and the least VRAM free on one that does not share the system's
    memory (an agent whose /live has no VRAM: not known)."""
    cards = [c for c in cards if isinstance(c, dict)] if isinstance(cards, list) else []
    temps = [t for t in (num(c.get("temp")) for c in cards) if t is not None]
    frees = [f for f in (free_mib(c.get("used_mib"), c.get("vram_mib")) for c in cards if not c.get("shared"))
             if f is not None]
    return {"hot": max(temps, default=None), "vram": min(frees, default=None)}


def pc_figures(m: dict, pool=None, now: float = 0.0) -> list[dict]:
    """Each PC in chain order as {"key" that stays with the PC (its pool id, else its address, else "here" or "#N"),
    "pc", "id", "name", "at": when its figures were read, "figures" by kind}: this PC from its tiles (every card with
    several; VRAM not judged when the card shares the system's memory, as a Mac's working set says), then each worker
    of "stages": its link (not while the model is unloaded on purpose) and its agent, and when it is in no pool its own
    /live (every card).  A worker is matched to its pool PC by its address in the cluster file (`pool.addresses`), else,
    when the serving chain is the run config's "pool_members" (`pool.by_members`), by its place in it when no other
    worker has that PC's address, so it keeps its key while the chain is still being found.  Then what `pool`
    (serve/pool.py) read of each PC: pool_figures, and of each serving worker an agent that does not answer or no
    worker running, from a read FRESH_S old at most.  An idle link (closed after a
    request) is a problem only while its PC's agent does not answer or its worker does not run: else the next request
    connects it again.  A worker in no pool is named as its row is: its card, else its host, else its address."""
    hw = m.get("hardware") if isinstance(m.get("hardware"), dict) else {}
    static = m.get("hardware_static") if isinstance(m.get("hardware_static"), dict) else {}
    cards = [c for c in hw.get("gpus") or [] if isinstance(c, dict)] or [
        {"mem_used": hw.get("gpu_mem_used"), "mem_total": hw.get("gpu_mem_total"), "temp": hw.get("gpu_temp")}]
    temps = [t for t in (num(c.get("temp")) for c in cards) if t is not None]
    frees = [f for f in (free_mib(c.get("mem_used"), c.get("mem_total"), 1 / 1048576) for c in cards) if f is not None]
    here = {"hot": max(temps, default=None),
            "vram": None if static.get("gpu_vram_total_mib") else min(frees, default=None),
            "ram": free_mib(hw.get("ram_used"), hw.get("ram_total"), 1 / 1048576)}
    stages = m.get("stages") if isinstance(m.get("stages"), dict) else {}
    workers = [w for w in stages.get("workers") or [] if isinstance(w, dict)]
    seen_at, _, states = getattr(pool, "workers_seen", None) or (0.0, [], {})
    ids = list(getattr(pool, "serving_seen", None) or [])
    names = dict(getattr(pool, "names", None) or {})
    addresses = getattr(pool, "addresses", None) or {}
    claimed = {addresses.get(str(w.get("address"))) for w in workers}
    if now - seen_at > FRESH_S:
        states = {}
    loaded = (m.get("live") or {}).get("state") != "unloaded"
    out = [{"key": ids[0] if ids else "here", "pc": 0, "id": ids[0] if ids else None, "at": now, "figures": here}]
    for i, w in enumerate(workers, 1):
        agent = w.get("agent") if isinstance(w.get("agent"), dict) else {}
        placed = getattr(pool, "by_members", False) and i < len(ids) and ids[i] not in claimed
        pid = addresses.get(str(w.get("address"))) or (ids[i] if placed else None)
        figures = {"link": w.get("state") if loaded and w.get("state") in DOWN else None,
                   "agent": "silent" if agent.get("ok") is False else None}
        live = w.get("live") if isinstance(w.get("live"), dict) and pid is None else {}
        ram = live.get("ram") if isinstance(live.get("ram"), dict) else {}
        if live:
            figures.update(card_figures(live.get("gpus") or [live.get("gpu")]), ram=room(ram.get("available_mib")))
        gpu = w.get("gpu") if isinstance(w.get("gpu"), dict) else {}
        key = pid or str(w.get("address") or f"#{i}")
        names.setdefault(key, gpu.get("name") or w.get("host") or w.get("address"))
        out.append({"key": key, "pc": i, "id": pid, "at": num(live.get("at")) or now, "figures": figures})
    for k, pid in enumerate(ids[1:], 1):
        pc = next((x for x in out if x["id"] == pid), None)
        if pc is None:
            pc = {"key": pid, "pc": k if not stages else None, "id": pid, "at": now, "figures": {}}
            out.append(pc)
        state = states.get(pid)
        pc["figures"]["agent"] = pc["figures"].get("agent") or ("silent" if state == "silent" else None)
        pc["figures"]["worker"] = "gone" if state == "gone" else None
    for pid, (at, figures) in pool_figures(pool, now).items():
        pc = next((x for x in out if x["id"] == pid), None)
        if pc is None:
            pc = {"key": pid, "pc": None, "id": pid, "figures": {}}
            out.append(pc)
        pc["at"] = at
        for kind, value in figures.items():
            if pc["figures"].get(kind) is None:
                pc["figures"][kind] = value
    for pc in out:
        f = pc["figures"]
        if f.get("link") == "idle" and not f.get("agent") and not f.get("worker"):
            f["link"] = None
        pc["name"] = names.get(pc["key"]) or names.get(pc["id"])
    return out


def pool_figures(pool, now: float) -> dict[str, tuple[float, dict]]:
    """What `pool` (serve/pool.py) read of each PC it asks (Pool.read_lives: serving and on standby, in use), by id,
    as (when it was read, figures), from its /live within FRESH_S: every card's (card_figures) and its RAM available,
    and for a serving PC whose agent did not answer, "agent".  A PC on standby whose /live did not answer keeps its
    problems for MISSING_S, as a missing figure does, unless the pool's own read of its agent (/info, within FRESH_S)
    found it offline: then its figures are GONE, which ends their problems at once.  One that sends no live figures is
    not known: nothing is judged."""
    out = {}
    standby = getattr(pool, "standby_seen", set())
    looked = getattr(pool, "live", {}) if now - getattr(pool, "read_at", 0.0) <= FRESH_S else {}
    for pid, (at, live) in dict(getattr(pool, "lives", {})).items():
        if now - at > FRESH_S:
            continue
        if live is None:
            offline = pid in looked and looked[pid] is None
            out[pid] = (at, dict.fromkeys(LIMITS, GONE if offline else None) if pid in standby else {"agent": "silent"})
            continue
        ram = live.get("ram") if isinstance(live.get("ram"), dict) else {}
        out[pid] = (at, {**card_figures(live.get("gpus")), "ram": room(ram.get("available_mib"))})
    return out


def start_grace() -> float:
    """How long a first link may take to be made: the time an apply gives the main engine to say READY."""
    from serve.pool_apply import MAIN_READY_S
    return MAIN_READY_S


def over(kind: str, value: float, ongoing: bool) -> bool:
    """Whether `value` is past the limit of `kind`, or for a problem already `ongoing` not yet back past where it
    ends."""
    limit = LIMITS[kind][1 if ongoing else 0]
    return value >= limit if kind == "hot" else value < limit



class Health:
    """The problems of the last check and when it ran (last_at), each with when the server first saw it (kept in memory
    while it lasts) and the states that have not lasted their grace yet."""

    def __init__(self):
        self.seen: dict[tuple, dict] = {}
        self.lock = threading.Lock()
        self.current: dict[tuple, dict] = {}
        self.last: list[dict] = []
        self.last_at: float | None = None
        self.said: set[str] = set()

    def problems(self) -> list[dict]:
        """GET /metrics' "problems": the last check's."""
        return list(self.last)

    def judge(self, m: dict, pool=None, now: float | None = None, figures_only: bool = False) -> list[dict]:
        """The problems of `m`, the server's own check, with what `pool` read; kept as the last check's.  With
        `figures_only` (the pool runs a job of its own) only the cards and the RAM are judged: the link and worker
        problems stay as they were, and an agent problem until that PC's /live answers."""
        now = time.time() if now is None else now
        out, current = [], {}
        with self.lock:
            kept = {}
            for pc in pc_figures(m, pool, now):
                for kind, value in pc["figures"].items():
                    key = (pc["key"], kind)
                    old = self.seen.get(key)
                    if value is GONE or figures_only and kind not in LIMITS:
                        continue
                    if value is None:
                        if kind not in LIMITS or old is None or now - old["at"] > MISSING_S:
                            continue
                        new = old
                    elif kind in LIMITS and not over(kind, value, old is not None):
                        continue
                    else:
                        new = {"since": old["since"] if old else now, "at": pc.get("at", now), "value": value}
                    kept[key] = new
                    grace = start_grace() if new["value"] == "connecting" else GRACE_S.get(kind, 0.0)
                    if now - new["since"] >= grace:
                        v = new["value"]
                        out.append({"pc": pc["pc"], "id": pc["id"], "name": pc["name"], "kind": kind,
                                    "value": round(v, 1) if isinstance(v, float) else v, "since": int(new["since"])})
                        current[key] = out[-1]
            if figures_only:
                answered = {pid for pid, (at, live) in dict(getattr(pool, "lives", {})).items()
                            if live is not None and now - at <= FRESH_S}
                held = {k for k in self.seen if k[1] not in LIMITS and not (k[1] == "agent" and k[0] in answered)}
                kept.update({k: self.seen[k] for k in held})
                current.update({k: p for k, p in self.current.items() if k in held})
                out += [p for k, p in self.current.items() if k in held]
            self.seen, self.current, self.last, self.last_at = kept, current, out, now
        return out

    def say(self, msg: str) -> None:
        """A line in the server's log, once."""
        if msg not in self.said:
            self.said.add(msg)
            print(f"[strata] health: {msg}", flush=True)

