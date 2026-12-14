"""The Monitor's health check: which PCs of the pool need a look, judged on the server from the figures GET /metrics
already holds (this PC's tiles, each worker's link and node agent in "stages") and from what GET /pool last read of the
serving pool's workers, with limits built in.

GET /metrics?workers=1 returns the list as "problems", one entry per PC and kind, in chain order:
{"pc": the PC's place in the chain (0 for this PC, N for the Nth worker of "stages"), or None when "stages" does not
 match the serving pool's PCs, "id": the PC's id in the serving pool, or None without one,
 "kind": "link" | "agent" | "worker" | "hot" | "vram" | "ram",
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
15 s), no worker running."""
MISSING_S = 30.0
"""How long a problem outlives its figure going missing (a /live that failed once ends nothing)."""
POOL_KEPT_S = 30.0
"""How old GET /pool's last read of the workers may be and still count."""
DOWN = ("down", "connecting", "reconnecting", "idle")


def num(x) -> float | None:
    """`x` when it is a real number, else None: a member can send anything."""
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) else None


def free_mib(used, total, scale=1.0) -> float | None:
    """The room left in MiB (`scale`: the figures' unit in MiB), None when not known or not sensible."""
    used, total = num(used), num(total)
    return (total - used) * scale if used is not None and total and 0 <= used <= total else None


def pc_figures(m: dict, pool=None, now: float = 0.0) -> list[dict]:
    """Each PC of GET /metrics `m` in chain order as {"key" that stays with the PC, "pc", "id", "figures" by kind}:
    this PC from its tiles (every card with several; VRAM not judged when the card shares the system's memory, as a
    Mac's working set says), then each worker of "stages" from its link (not while the model is unloaded or loading)
    and its agent (its first card; not VRAM on a card that shares the system's memory: RAM covers it), and what `pool`
    (serve/pool.py) last read of each worker of the serving pool: an agent that does not answer, no worker running."""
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
    seen_at, ids, states = getattr(pool, "workers_seen", None) or (0.0, [], {})
    if now - seen_at > POOL_KEPT_S:
        ids, states = [], {}
    matched = not stages or len(ids) == len(workers) + 1
    loaded = (m.get("live") or {}).get("state") != "unloaded"
    out = [{"key": "here", "pc": 0, "id": ids[0] if ids else None, "figures": here}]
    for i, w in enumerate(workers, 1):
        gpu = w.get("gpu") if isinstance(w.get("gpu"), dict) else {}
        ram = w.get("ram") if isinstance(w.get("ram"), dict) else {}
        agent = w.get("agent") if isinstance(w.get("agent"), dict) else {}
        out.append({"key": w.get("address") or i, "pc": i, "id": ids[i] if matched and i < len(ids) else None,
                    "figures": {"link": w.get("state") if loaded and w.get("state") in DOWN else None,
                                "agent": "silent" if agent.get("ok") is False else None, "hot": num(gpu.get("temp")),
                                "vram": None if gpu.get("shared") else free_mib(gpu.get("used_mib"), gpu.get("vram_mib")),
                                "ram": num(ram.get("available_mib"))}})
    for k, pid in enumerate(ids[1:], 1):
        pc = next((x for x in out if x["id"] == pid), None)
        if pc is None:
            pc = {"key": pid, "pc": k if not stages else None, "id": pid, "figures": {}}
            out.append(pc)
        state = states.get(pid)
        pc["figures"]["agent"] = pc["figures"].get("agent") or ("silent" if state == "silent" else None)
        pc["figures"]["worker"] = "gone" if state == "gone" else None
    return out


def over(kind: str, value: float, ongoing: bool) -> bool:
    """Whether `value` is past the limit of `kind`, or for a problem already `ongoing` not yet back past where it ends."""
    limit = LIMITS[kind][1 if ongoing else 0]
    return value >= limit if kind == "hot" else value < limit


class Health:
    """The problems of the last look, each with when the server first saw it (kept in memory while it lasts), and
    the states that have not lasted their grace yet."""

    def __init__(self):
        self.seen: dict[tuple, dict] = {}
        self.lock = threading.Lock()

    def judge(self, m: dict, pool=None, now: float | None = None) -> list[dict]:
        """GET /metrics' "problems" for `m`, its answer so far, with `pool`'s last read of the workers."""
        now = time.time() if now is None else now
        out = []
        with self.lock:
            kept = {}
            for pc in pc_figures(m, pool, now):
                for kind, value in pc["figures"].items():
                    old = self.seen.get((pc["key"], kind))
                    if value is None:
                        if kind not in LIMITS or old is None or now - old["at"] > MISSING_S:
                            continue
                        new = old
                    elif kind in LIMITS and not over(kind, value, old is not None):
                        continue
                    else:
                        new = {"since": old["since"] if old else now, "at": now, "value": value}
                    kept[(pc["key"], kind)] = new
                    if now - new["since"] >= GRACE_S.get(kind, 0.0):
                        v = new["value"]
                        out.append({"pc": pc["pc"], "id": pc["id"], "kind": kind,
                                    "value": round(v, 1) if isinstance(v, float) else v, "since": int(new["since"])})
            self.seen = kept
        return out
