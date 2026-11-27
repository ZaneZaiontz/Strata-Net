"""The Pools page's data, GET /pool (docs/REMOTE_STAGE.md, "The Pools page").

The run config's "pool" names the cluster file (tools/stage_tune.py's).  Its PCs are this PC and every node with a
"fingerprint"; their links come from check.json beside it (tools/pool_check.py) and the pools from pools.json beside
it, or one pool that mirrors what is serving while there is none.  Each PC's facts come from its node agent's /info
(this PC's are read here), asked on threads of their own at most every stages.AGENT_EVERY_S and only while the page
asks, so a slow or dead agent is never on a request's path.  The first request after a start waits up to
FIRST_WAIT_S for the first answers.  The estimates (tools/pool_estimate.py) are made on that thread as well, and only
again when what they rest on changed.  Nothing in the answer names an address, a host, a path or an error's text: a
PC is its id and its name.
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import pool_check
import pool_estimate
import stage_node
from serve import oomd_pacer, stages

FIRST_WAIT_S = 2.0
PROTECTION = ["tls", "relay"]
NO_CHECK = {"running": False, "round": 0, "rounds": 0, "error": None}


def measured(svc) -> dict:
    """The GPU times and counts this server's own requests measured, as pool_estimate.estimate takes them.  Nothing
    is kept per PC and model yet, so every estimate rests on a test still to run."""
    return {}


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


def pc_view(pid: str, name: str, entry: dict | None, live: dict | None, approved: bool, online: bool,
            now: int) -> dict:
    """One PC of the answer from its check.json entry and its facts now (a pc_entry's "info", None while its agent
    has not answered): the facts now when there are any, else the saved ones."""
    why = pool_check.stale(entry, now, live)
    facts = live or (entry or {}).get("info") or {}
    return {"id": pid, "name": name, "approved": approved, "online": online, "gpus": facts.get("gpus") or [],
            "ram_mib": facts.get("ram_mib"), "cpu": facts.get("cpu"), "drive": drive_view(facts.get("drive")),
            "state": "n" if why else "m", "why": why,
            "tested_at": entry.get("at") if entry and "error" not in entry else None, "solo": []}


def link_view(entry: dict, kind_now: str | None, now: int) -> dict:
    """One link of the answer from its check.json entry and the kind seen now (None when not known from here)."""
    why = pool_check.stale(entry, now, {"kind": kind_now})
    rtt, sizes = entry.get("rtt_ms") or {}, entry.get("mbit") or {}
    return {"a": entry["a"], "b": entry["b"], "kind": entry.get("kind"), "region": entry.get("region"),
            "kind_now": kind_now, "ping_ms": rtt.get("median"), "p90_ms": rtt.get("p90"), "loss": rtt.get("loss"),
            "mbit": sizes[max(sizes, key=int)] if sizes else [None, None], "state": "n" if why else "m", "why": why,
            "tested_at": None if "error" in entry else entry.get("at")}


def serving_layout(ids: list[str], args: list, cuts: list | None = None) -> dict:
    """The layout that serves: `ids` in chain order and its cuts, the run config's "pool_cuts" (every cut of the chain,
    as stage_tune.py start writes them) while their first is the engine's split, else the engine's last --layer-split
    (the engine keeps a flag's last value), so a split edited by hand after start wins."""
    split = ([str(v) for f, v in zip(args, args[1:]) if f == "--layer-split"] or [""])[-1]
    at = [int(k) for k in split.split(",") if k.strip().isdigit()]
    return {"pcs": ids, "cuts": cuts if isinstance(cuts, list) and cuts[:1] == at[:1] else at, "path": "chain"}


def kept(items, kind: type) -> list:
    """The items of the list `items` whose type is `kind` (a bool is not an int); TypeError when it is not a list."""
    if not isinstance(items, list):
        raise TypeError("not a list")
    return [x for x in items if type(x) is kind]


def read_pools(path: Path, serving: dict, model: str) -> tuple[list[dict], list[str]]:
    """pools.json's pools and standby, or one pool that mirrors `serving` when the file is missing, of another
    version or of another shape.  A pool keeps only its text ids and whole-number cuts, and an entry that is not
    an object is skipped."""
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved.get("v") == 1:
            return [{"name": p.get("name"), "model": p.get("model"), "pcs": kept(p.get("pcs") or [], str),
                     "cuts": kept(p.get("cuts") or [], int), "path": p.get("path") or "chain"}
                    for p in kept(saved.get("pools"), dict)], kept(saved.get("standby") or [], str)
    except (OSError, ValueError, AttributeError, TypeError):
        pass
    return [{"name": "Pool A", "model": model, **serving}], []


def layout_of(pool: dict, approved: set[str]) -> dict:
    """A pool's layout for the estimate: its approved PCs in order (the cuts are over those)."""
    return {"pcs": [p for p in pool["pcs"] if p in approved], "cuts": pool["cuts"], "path": pool["path"]}


class Pool:
    """GET /pool for the server `svc`, whose run config names `cluster_file`.  `facts` are the model's planner facts
    that stage_tune.py start saved in the run config ("pool_facts"); without them no pool gets an estimate.  `cuts`
    are the cuts of the chain that serves ("pool_cuts"), see serving_layout."""

    def __init__(self, svc, cluster_file, facts: dict | None = None, cuts: list | None = None):
        self.svc, self.file, self.facts, self.cuts = svc, Path(cluster_file), dict(facts or {}), cuts
        self.lock = threading.Lock()
        self.live: dict[str, dict | None] = {}
        self.kinds: dict[str, dict | None] = {}
        self.estimates: dict[str, tuple[str, dict]] = {}
        self.busy, self.asked_at, self.waited, self.bytes = False, 0.0, False, 0
        self.first = threading.Event()
        self.said: set[str] = set()

    def say(self, msg: str) -> None:
        """A line in the server's log, once."""
        if msg not in self.said:
            self.said.add(msg)
            print(f"[strata] pool: {msg}", flush=True)

    def spawn(self) -> tuple[str, list, dict, str]:
        """The engine's program (a path with a folder in it is read from the engine's working folder, as the engine
        is started), arguments, environment and working folder ("" for the server's own)."""
        s = getattr(self.svc.engine, "spawn", None)
        s = s if isinstance(s, tuple) and len(s) > 4 else ("", [], None, None, None)
        cwd = s[2] or ""
        exe = os.path.join(cwd, s[0]) if os.path.dirname(s[0]) else s[0]
        return exe, list(s[1] or []), s[4] if isinstance(s[4], dict) else dict(os.environ), cwd

    def model_file(self) -> Path | None:
        """The engine's --native model file (read from the engine's working folder), None without one."""
        _, args, _, cwd = self.spawn()
        native = pool_estimate.arg_value(args, "--native")
        return Path(cwd, native) if native else None

    def gather(self) -> dict | None:
        """What an answer and the estimates are made of, read now: the PCs as (id, name, cluster entry, approved),
        this PC first with no entry, the serving layout, the pools, the standby list and check.json.  None when the
        cluster file or this PC's key folder cannot be read.  A node that is not an object reads as one without a
        fingerprint."""
        _, args, env, _ = self.spawn()
        try:
            cluster = json.loads(self.file.read_text(encoding="utf-8"))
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
                pcs.append((fp[:16], name, n, fp in peers))
        serving = serving_layout([p[0] for p in pcs], args, self.cuts)
        pools, standby = read_pools(self.file.parent / "pools.json", serving, self.svc.model)
        return {"keys": str(keys), "here": here, "pcs": pcs, "serving": serving, "pools": pools,
                "standby": standby, "approved": {p[0] for p in pcs if p[3]},
                "results": pool_check.read_results(self.file.parent / "check.json")}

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

    def view(self) -> dict | None:
        """The answer of GET /pool, None when there is no pool data."""
        g = self.gather()
        if g is None:
            return None
        self.ask(g)
        if not self.waited:
            self.waited = True
            self.first.wait(FIRST_WAIT_S)
        now, live, here = int(time.time()), dict(self.live), g["here"]
        return {"v": 1, "self": here, "check": dict(NO_CHECK),
                "pcs": [pc_view(pid, name, g["results"]["pcs"].get(pid), live.get(pid), ok,
                                pid == here or live.get(pid) is not None, now) for pid, name, _, ok in g["pcs"]],
                "links": [link_view(e, self.kind_now(e, here), now) for e in self.links(g)],
                "models": [{"name": self.svc.model, "layers": self.facts.get("layers"),
                            "bytes": self.bytes or None}],
                "pools": [{**p, "applied": self.applied(p, g),
                           "estimate": self.estimates.get(json.dumps(p), (None, None))[1], "measured": None}
                          for p in g["pools"]],
                "standby": g["standby"],
                "protection": PROTECTION + (["api_key"] if self.svc.api_key else [])}

    def ask(self, g: dict) -> None:
        """Every PC's facts and the estimates, on a thread, at most every stages.AGENT_EVERY_S; a call while one runs
        does nothing."""
        now = time.time()
        with self.lock:
            if self.busy or now - self.asked_at < stages.AGENT_EVERY_S:
                return
            self.busy, self.asked_at = True, now
        threading.Thread(target=self.refresh, args=(g,), daemon=True, name="pool-agents").start()

    def refresh(self, g: dict) -> None:
        """Sums the model's files (the --native file and the other parts of its split), asks every PC at once, then
        makes the estimates."""
        try:
            model = self.model_file()
            self.bytes = sum(size(p) for p in oomd_pacer._gguf_split_siblings(model)) if model else 0
            threads = [threading.Thread(target=self.read_pc, args=(pid, spec, g), daemon=True)
                       for pid, _, spec, _ in g["pcs"]]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.make_estimates(g)
        finally:
            with self.lock:
                self.busy = False
            self.first.set()

    def read_pc(self, pid: str, spec: dict | None, g: dict) -> None:
        """One PC's facts now (None when its agent did not answer), and for a node the kind of its link from here."""
        now = int(time.time())
        try:
            if spec is None:
                model = self.model_file()
                info = {"ok": True, **stage_node.pc_info(str(model.parent) if model else None)}
            else:
                if spec.get("host"):
                    self.kinds[pid] = stage_node.link_kind(str(spec["host"]))
                info = stages.Agent(str(spec.get("agent") or ""), None).get("/info", g["keys"])
            self.live[pid] = pool_check.pc_entry(info, now)["info"] if info.get("ok", True) else None
        except Exception:
            self.live[pid] = None

    def make_estimates(self, g: dict) -> None:
        """The estimate of every pool of the serving model whose inputs changed.  For the pool that serves, the
        planner's reason why it does not fit is logged here and reads "needs test" on the page, since it does run."""
        if not self.facts:
            return
        exe, _, _, _ = self.spawn()
        now = int(time.time())
        current = {pid: {k: info.get(k) for k in pool_check.HARDWARE} for pid, info in self.live.items() if info}
        for e in self.links(g):
            kind = self.kind_now(e, g["here"])
            if kind:
                current[f"{e['a']}-{e['b']}"] = {"kind": kind}
        got = measured(self.svc)
        for pool in g["pools"]:
            if pool["model"] != self.svc.model:
                continue
            layout = layout_of(pool, g["approved"])
            inputs = json.dumps([layout, self.facts, g["results"], got, current, now // 3600], sort_keys=True)
            key = json.dumps(pool)
            if self.estimates.get(key, (None,))[0] == inputs:
                continue
            est = pool_estimate.estimate(exe, self.facts, layout, g["results"], got, now, current)
            if self.applied(pool, g) and pool_estimate.unfit({"estimate": est}):
                print(f"[strata] pool: {pool['name']} serves, yet the planner says it does not fit: {est['why']}",
                      flush=True)
                est = {**est, "why": "needs test"}
            self.estimates[key] = (inputs, est)
