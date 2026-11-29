"""A pool's members from the server (docs/REMOTE_STAGE.md, "Members"): the certificates handed between members and
the protection lines of GET /pool that rest on the members' reports.

Every call the pool code makes to a member (the Pools page, the handout, the link test and the apply) is pinned to that
member's own certificate (node), so a cluster entry that gives another member's agent address reaches nobody.
"""
from __future__ import annotations

import json
import ssl
import urllib.request
from pathlib import Path

import pool_check
import pool_members
import stage_join
import stage_node
from serve import stages

def node(keys: str, spec: dict) -> pool_check.Node:
    """A member's agent as pool_check.Node, the one way the server's pool code reaches a member: pinned to the
    certificate of its entry's "fingerprint" alone, whatever address the entry gives (without one its calls fail before
    any connection), and following no redirect."""
    fp = str(spec.get("fingerprint") or "").lower()
    ctx = stage_node.tls_context(Path(keys), False)
    ctx.pinned = {fp} if fp else set()
    n = pool_check.Node({"host": "", "agent": "", **spec, "fingerprint": fp}, ctx)
    handlers = [urllib.request.ProxyHandler({}), urllib.request.UnknownHandler()]
    if fp:
        handlers += [urllib.request.HTTPSHandler(context=ctx), urllib.request.HTTPDefaultErrorHandler(),
                     stages._NoRedirect(), urllib.request.HTTPErrorProcessor()]
    n.opener = urllib.request.OpenerDirector()
    for h in handlers:
        n.opener.add_handler(h)
    return n


def call(keys: str, spec: dict, path: str, body: dict | None = None) -> dict:
    """A member's agent's answer to `path` (node's, at most stages.AGENT_TIMEOUT_S)."""
    return node(keys, spec).call(path, body, timeout=stages.AGENT_TIMEOUT_S)


def texts(x) -> bool:
    return isinstance(x, list) and all(type(v) is str for v in x)


def report(info: dict) -> dict:
    """What is kept of a member's /info (p.reports): its "trust" only when "peers" and "link_test" are lists of text
    and "drivers" one too or None, its "workers" only when a list; each else None, so no answer a member makes can
    break GET /pool or an action's answer."""
    t, w = info.get("trust"), info.get("workers")
    ok = isinstance(t, dict) and texts(t.get("peers")) and texts(t.get("link_test")) \
        and (t.get("drivers") is None or texts(t.get("drivers")))
    return {"trust": {k: t[k] for k in ("peers", "link_test", "drivers")} if ok else None,
            "workers": w if isinstance(w, list) else None}


def approved(g: dict) -> list[tuple[str, str, dict]]:
    """The approved members of `g` (Pool.gather's) as (id, name, cluster entry): this PC left out."""
    return [(pid, name, spec) for pid, name, spec, ok in g["pcs"] if spec is not None and ok]


def removed_fps(p) -> tuple[str, ...] | None:
    """The removed PCs' fingerprints in members.json, sorted; None when the file cannot be read."""
    try:
        return tuple(sorted(pool_members.load(p.file)["removed"]))
    except (OSError, ValueError):
        return None


def after_reads(p, g: dict, before: tuple | None) -> None:
    """What a look at every PC (Pool.refresh) ends with: the handout, then p.clean, the members seen with no worker
    running and no removed PC in their peers/ (a readable "trust" report) since the removed PCs were last `before` (as
    members.json held them before the look): a worker that runs on one of those started without a removed PC in its
    peers/.  A member that holds a removed PC in its peers/ leaves p.clean, since a worker it starts now would accept
    that PC."""
    hand_out(p, g)
    if before is None or removed_fps(p) != before:
        return
    if before != p.removed_seen:
        p.removed_seen, p.clean = before, set()
    ids = {f[:16] for f in before}
    for pid, _, _ in approved(g):
        r = p.reports.get(pid) or {}
        if ids & set((r.get("trust") or {}).get("peers") or []):
            p.clean.discard(pid)
        elif isinstance(r.get("trust"), dict) and r.get("workers") == []:
            p.clean.add(pid)


def recover_once(p, g: dict) -> None:
    """pool_members.recover() once, at the server's first look at the PCs (and at each later one until it ran): a
    half-done approve or removal on disk is finished under the members lock (no worker is touched), so a PC whose
    removal was cut off is never handed out."""
    if p.recovered:
        return
    keys = keys_of(p, g)
    if keys is None:
        return
    try:
        for line in pool_members.recover(p.file, keys):
            print(f"[strata] pool: {line}", flush=True)
        p.recovered = True
    except (OSError, ValueError) as e:
        p.say(f"a cut-off change to the members could not be finished: {e}")


def hand_out(p, g: dict) -> None:
    """Each approved member's link-test/ made what it should hold, through its /trust (call): every other approved
    member's certificate (from this PC's peers/) and none of a removed PC's.  It goes by the member's own report of
    this look (p.reports, its /info's "trust"): a member that did not answer, whose agent is too old to say, or whose
    agent this PC does not drive (no overseers/ folder, or this PC not in it) is left alone, and a report is brought up
    to date here when /trust took the call.  The log names a member with a fixed line, never with what it answered."""
    try:
        gone = pool_members.load(p.file)["removed"]
        certs = {stage_join.fingerprint(c): c for cs in pool_members.peer_files(Path(g["keys"])).values() for c in cs}
    except (OSError, ValueError) as e:
        p.say(f"the members' certificates cannot be handed out: {e}")
        return
    members = approved(g)
    for pid, name, spec in members:
        trust = (p.reports.get(pid) or {}).get("trust")
        if not isinstance(trust, dict) or not isinstance(trust.get("link_test"), list):
            continue
        if g["here"] not in (trust.get("drivers") or []):
            p.say(f"{name} cannot be given certificates from here: this PC is not in its overseers/ (or it has none).")
            continue
        have = set(trust["link_test"])
        add = {f: certs[f] for f in (pool_members.node_fp(s) for q, _, s in members if q != pid)
               if f in certs and f not in gone and f[:16] not in have}
        drop = [f for f in gone if f[:16] in have]
        if not add and not drop:
            continue
        try:
            got = call(g["keys"], spec, "/trust", {"add": list(add.values()), "drop": drop})
        except (OSError, ssl.SSLError, ValueError):
            got = None
        if isinstance(got, dict) and got.get("ok"):
            trust["link_test"] = sorted(have - {f[:16] for f in drop} | {f[:16] for f in add})
        else:
            p.say(f"{name} did not take the other members' certificates: its agent refused or did not answer.")


def proven(p, g: dict) -> list[str]:
    """The protection lines whose proof holds now, from each approved member's own report (pinned, see call):
    "control" when this PC's agent takes orders from itself alone, and every member's from itself and this PC alone
    and its peers/ (whose PCs drive its worker as a main process) holds this PC alone;
    "invite" when this PC can tell every member (it is one of its drivers), no PC (this one included) holds a removed
    PC's certificate in peers/, link-test/ or overseers/, and, after a removal, every member was seen with no worker
    running since it (after_reads)."""
    gone = removed_fps(p)
    mine = stage_node.trust_ids(Path(g["keys"]))
    members = [(pid, (p.reports.get(pid) or {}).get("trust")) for pid, _, _ in approved(g)]
    if gone is None or mine is None or not all(isinstance(t, dict) and all(
            isinstance(t.get(k), list) for k in ("peers", "link_test", "drivers")) for _, t in members):
        return []
    out = []
    if mine["drivers"] == [g["here"]] and all(t["drivers"] == sorted({pid, g["here"]}) and t["peers"] == [g["here"]]
                                              for pid, t in members):
        out.append("control")
    ids = {f[:16] for f in gone}
    held = [mine, *(t for _, t in members)]
    if all(g["here"] in t["drivers"] for _, t in members) \
            and not any(ids & set(t["peers"] + t["link_test"] + (t["drivers"] or [])) for t in held) \
            and (not gone or p.removed_seen == gone and all(pid in p.clean for pid, _ in members)):
        out.append("invite")
    return out


def keys_of(p, g: dict) -> Path | None:
    """The server's key folder when it is the cluster file's "tls_dir" (the folder the join checks is the one approve
    writes, as stage_join.py invite wants), else None, with both folders in the log."""
    try:
        named = json.loads(p.file.read_text(encoding="utf-8")).get("tls_dir")
    except (OSError, ValueError, AttributeError):
        named = None
    keys = Path(g["keys"]).resolve()
    if named and Path(named).resolve() == keys:
        return keys
    p.say(f"members cannot be changed from here: this PC's key folder {keys} is not the cluster file's \"tls_dir\" "
          f"({named or 'none'})")
    return None


