"""A pool's members from the server (docs/REMOTE_STAGE.md, "Members"): POST /pool/members, the certificates handed
between members, and GET /pool's waiting PCs, invite and the protection lines that rest on the members' reports.

Only the main PC itself manages members (on_this_pc).  Each action is tools/pool_members.py's, under its lock and after
its recover(), with the server's key folder, which must be the cluster file's "tls_dir" (keys_of).  The invite is
tools/stage_join.py's listener, run here, one at a time.  Every call the pool code makes to a member (the Pools page,
the link test, the apply and these actions) is pinned to that member's own certificate (node), so a cluster entry that
gives another member's agent address reaches nobody.  A waiting PC is read from members.json alone and gets no
call.
"""
from __future__ import annotations

import ipaddress
import json
import re
import ssl
import threading
import time
import urllib.request
from pathlib import Path

import pool_check
import pool_members
import stage_join
import stage_node
from serve import stages

ONLY_HERE = "Members are managed on the main PC itself: open this page there (localhost) or through an ssh tunnel."
LOCAL_HOST = re.compile(r"(localhost|127\.0\.0\.1|\[::1\])(:\d{1,5})?")
FORWARDED = ("Forwarded", "X-Forwarded-For", "X-Real-IP", "CF-Connecting-IP")
MAX_MINUTES = 120
BAD_BODY = ('send one of {"invite": {"address": "HOST[:PORT]", "minutes": 1 to 120}}, {"more": 1 to 120}, '
            '{"show": true}, {"cancel": true}, {"approve": ID}, {"refuse": ID}, {"remove": ID}, '
            '{"rename": ID, "name": NAME}')
OPEN = "An invite is already open. Cancel it first."
NO_INVITE = "No invite is open."
ONE_PC = "This invite is for one PC: it cannot be made longer or shown again."
CANCELLED = "The invite is cancelled."
BAD_ADDRESS = "Not an address the new PC can reach: give an IPv4 address or a name, with :PORT if not 7839."
IN_USE = "Port {} is in use on this PC (another invite?)."
KEYS = ("This PC's key folder is not the cluster file's \"tls_dir\" (STRATA_STAGE_TLS wins over it, also from the run "
        "config's \"env\"): make both the same folder, so an approval trusts a PC in the folder its join was checked "
        "in.")
NOT_SAVED = "The members could not be changed: the server's log says why."
REMOVED = "{} removed. Engines started before now still accept it until they restart."


def on_this_pc(peer: str, headers) -> bool:
    """Whether a request comes from this PC itself, and not from a web page of another name: a loopback peer (an
    IPv4-mapped one too), none of the headers a proxy adds (FORWARDED), one Host of localhost, 127.0.0.1 or [::1] with
    any port, and an Origin that is absent or that Host itself.  The API key and allowed_hosts change nothing here."""
    try:
        ip = ipaddress.ip_address(peer)
    except ValueError:
        return False
    ip = getattr(ip, "ipv4_mapped", None) or ip
    hosts, origins = headers.get_all("Host") or [], headers.get_all("Origin") or []
    if not ip.is_loopback or any(h in headers for h in FORWARDED) or len(hosts) != 1 \
            or not LOCAL_HOST.fullmatch(hosts[0]) or len(origins) > 1:
        return False
    return not origins or origins[0].rstrip("/") in (f"http://{hosts[0]}", f"https://{hosts[0]}")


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
        handlers += [stage_node.CutHandler(context=ctx), urllib.request.HTTPDefaultErrorHandler(),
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


def waiting(p, g: dict) -> list[dict]:
    """GET /pool's "waiting": each PC that joined and waits for approval, from members.json alone (its id, name and
    join time) and this PC's certificate: its "code", the short code its last join showed (stage_join.short_code),
    null for a PC too old to show one."""
    try:
        ws = pool_members.load(p.file)["waiting"]
        main = stage_join.fingerprint((Path(g["keys"]) / "cert.pem").read_text(encoding="ascii")) if ws else ""
        return [{"id": w["fingerprint"][:16], "name": w["name"], "at": int(w["at"]),
                 "code": stage_join.short_code(w["value"], w["fingerprint"], main) if "value" in w else None}
                for w in ws]
    except (OSError, ValueError) as e:
        p.say(f"the waiting PCs cannot be read: {e}")
        return []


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


def held_certs(p, g: dict) -> dict[str, str]:
    """The certificates in this PC's peers/ by fingerprint, a removed PC's left out: the only ones handed to members.
    OSError or ValueError when peers/ or members.json cannot be read."""
    gone = set(pool_members.load(p.file)["removed"])
    certs = {stage_join.fingerprint(c): c for cs in pool_members.peer_files(Path(g["keys"])).values() for c in cs}
    return {f: c for f, c in certs.items() if f not in gone}


def trust_call(keys: str, spec: dict, body: dict) -> dict | None:
    """A member's /trust (call) answer when it took `body`, else None."""
    try:
        got = call(keys, spec, "/trust", body)
    except (OSError, ssl.SSLError, ValueError):
        return None
    return got if isinstance(got, dict) and got.get("ok") else None


def hand_out(p, g: dict) -> None:
    """Each approved member's link-test/ made what it should hold, through its /trust (call): every other approved
    member's certificate (held_certs) and none of a removed PC's; and a removed PC's certificate that an apply put in
    its peers/ for a chain neighbour (pool_apply.refusal) taken back, its report then read again (a copy placed there by
    hand stays, see still).  It goes by the member's own report of this look (p.reports, its /info's "trust"): a member
    that did not answer, whose agent is too old to say, or whose agent this PC does not drive (no overseers/ folder, or
    this PC not in it) is left alone, and a report is brought up to date here when /trust took the call.  The log names
    a member with a fixed line, never with what it answered."""
    try:
        gone = pool_members.load(p.file)["removed"]
        certs = held_certs(p, g)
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
               if f in certs and f[:16] not in have}
        drop = [f for f in gone if f[:16] in have]
        if add or drop:
            if trust_call(g["keys"], spec, {"add": list(add.values()), "drop": drop}):
                trust["link_test"] = sorted(have - {f[:16] for f in drop} | {f[:16] for f in add})
            else:
                p.say(f"{name} did not take the other members' certificates: its agent refused or did not answer.")
        taken = [f for f in gone if f[:16] in (trust.get("peers") or [])]
        got = trust_call(g["keys"], spec, {"drop": taken, "peers": True}) if taken else {}
        if got is None:
            p.say(f"{name} did not give back a removed PC's certificate: its agent refused or did not answer.")
        elif got.get("dropped"):
            try:
                info = call(g["keys"], spec, "/info")
            except (OSError, ssl.SSLError, ValueError):
                info = None
            p.reports[pid] = report(info) if isinstance(info, dict) and info.get("ok") else None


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


def still(p, g: dict, fp: str) -> list[str]:
    """What still trusts the removed PC `fp` after the handout, from each approved member's own report, one line each:
    a member that did not answer or was not told yet, one too old to say, and a copy this PC cannot delete (one left in
    a member's peers/ after the handout, or in the link-test/ of a member whose agent this PC does not drive), named
    by the member."""
    out = []
    for pid, name, _ in approved(g):
        r = p.reports.get(pid)
        t = (r or {}).get("trust")
        if not isinstance(t, dict):
            out.append(f"{name} did not answer and may still trust it: it is told when it answers." if r is None else
                       f"{name}'s agent is too old to say what it trusts: look in its peers/ and link-test/ by hand.")
            continue
        for folder in ("peers", "link_test"):
            if fp[:16] in (t.get(folder) or []):
                out.append(f"{name} keeps a copy in its {folder.replace('_', '-')}/ that this PC cannot delete: delete "
                           "it there by hand." if folder == "peers" or g["here"] not in (t.get("drivers") or []) else
                           f"{name} still trusts it: it is told again when it answers.")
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


def members_body(req) -> tuple[str, object] | None:
    """A POST /pool/members body as (action, its argument), None for any other shape."""
    if not isinstance(req, dict):
        return None
    if set(req) == {"rename", "name"}:
        return ("rename", (req["rename"], req["name"])) if all(type(v) is str for v in req.values()) else None
    if len(req) != 1:
        return None
    (kind, arg), = req.items()
    if kind in ("cancel", "show"):
        return (kind, None) if arg is True else None
    if kind == "more":
        return (kind, arg) if whole_minutes(arg) else None
    if kind == "invite":
        ok = isinstance(arg, dict) and set(arg) <= {"address", "minutes"} and type(arg.get("address", "")) is str \
            and ("minutes" not in arg or whole_minutes(arg["minutes"]))
        return (kind, (arg.get("address"), arg.get("minutes"))) if ok else None
    return (kind, arg) if kind in ("approve", "refuse", "remove") and type(arg) is str else None


def whole_minutes(x) -> bool:
    """A whole number of minutes from 1 to MAX_MINUTES."""
    return type(x) is int and 1 <= x <= MAX_MINUTES


def refused(line: str) -> dict:
    return {"error": {"type": "members_refused", "message": line}}


def act(p, req) -> tuple[int, dict]:
    """POST /pool/members: (status, body).  Every action but cancel, more and show (window) is refused while the pool is
    busy (a link test, an apply or another action, Pool.occupy), and takes it before it reads the pool (so the serving
    layout is the one an apply left) and runs recover().  Approve and remove then look at every PC and hand the
    certificates out before they answer, and remove says what still trusts the removed PC; an approved PC's links are
    tested by the next look (Pool.test_new).  Approve's answer carries "fetch", the command stage_join.py approve
    prints to download the model onto the new PC (fetch_of).  400 for another shape, 404 without a pool, 409 for a
    refusal (one plain line), 500 when a file cannot be written (why, in the log only)."""
    asked = members_body(req)
    if asked is None:
        return 400, {"error": {"message": BAD_BODY}}
    kind, arg = asked
    if kind == "cancel":
        return cancel(p)
    if kind in ("more", "show"):
        return window(p, arg)
    token = p.occupy("members")
    if token is None:
        return p.busy_answer()
    try:
        g = p.gather()
        if g is None:
            return 404, {"error": {"message": "no pool data"}}
        keys = keys_of(p, g)
        if keys is None:
            return 409, refused(KEYS)
        for line in pool_members.recover(p.file, keys):
            print(f"[strata] pool: {line}", flush=True)
        if kind == "invite":
            return invite(p, keys, *arg)
        if kind == "approve":
            w = pool_members.waiting_entry(pool_members.load(p.file), arg)
            ok, said = pool_members.approve(p.file, keys, arg)
            if ok:
                p.untested.add(w["fingerprint"][:16])
        elif kind == "refuse":
            ok, said = pool_members.refuse(p.file, arg)
        elif kind == "remove":
            ok, said = pool_members.remove(p.file, keys, arg, set(g["serving"]["pcs"]))
        else:
            ok, said = pool_members.rename(p.file, *arg)
    except (OSError, ValueError) as e:
        print(f"[strata] pool: the members could not be changed: {e}", flush=True)
        return 500, {"error": {"message": NOT_SAVED}}
    finally:
        p.free(token)
    if not ok:
        return 409, refused(said)
    print(f"[strata] pool: {said}", flush=True)
    if kind not in ("approve", "remove"):
        return 200, {"ok": True, "message": said}
    answer = {"ok": True, "message": said, **({"fetch": fetch_of(p, keys, w)} if kind == "approve" else {})}
    now = p.gather()
    if now is None:
        return 200, answer
    p.read_all(now)
    try:
        hand_out(p, now)
    except Exception as e:
        p.say(f"the members' certificates could not be handed out: {e!r}")
    if kind == "approve":
        return 200, answer
    pc = next((x for x in g["pcs"] if x[0] == arg.lower()), (arg, arg, {}))
    left = still(p, now, pool_members.node_fp(pc[2]))
    print(f"[strata] pool: after removing {pc[1]}: "
          + (" ".join(left) or "no other member keeps a copy of its certificate."), flush=True)
    return 200, {"ok": True, "message": REMOVED.format(pc[1]), "still": left}


def fetch_of(p, keys: Path, w: dict) -> str:
    """The download command for the approved waiting entry `w` (stage_join.fetch_command) with the run config the
    cluster file's "main" block names, or with placeholders when that cannot be read or used, so an approve that
    succeeded always answers as one."""
    try:
        run = stage_join.default_run(json.loads(p.file.read_text(encoding="utf-8")))
        return stage_join.fetch_command(w["agent"], keys, p.file, run)
    except Exception:
        return stage_join.fetch_command(w["agent"], keys, p.file, {})


def invite(p, keys: Path, address: str | None, minutes: int | None = None) -> tuple[int, dict]:
    """An invite to HOST:PORT (this PC's address on the default route when not given): this PC's overseers/ made when
    it has none, as stage_join.py invite does, then stage_join's listener on PORT for one join within the hour, or,
    with `minutes`, for any number of joins within that many minutes.  The answer holds the invite.  A one-PC invite is
    never kept, so the answer is the only place it ever is; an invite for many PCs is kept in memory while it is open,
    for show (window), and never put in GET /pool or the log."""
    if p.invite is not None:
        return 409, refused(OPEN)
    try:
        host, port = stage_join.split_address(address or stage_join.default_address())
        if ":" in host:
            raise ValueError("IPv6")
    except ValueError:
        return 400, {"error": {"message": BAD_ADDRESS}}
    stage_join.make_overseers(keys, "this PC")
    inv = stage_join.Invite() if minutes is None else stage_join.Invite(minutes / 60, many=True)
    fp = stage_join.fingerprint((keys / "cert.pem").read_text("ascii"))
    try:
        ctx = stage_join.server_context(keys)
        srv = stage_join.JoinServer(("", port), stage_join.make_join_handler(keys, inv, p.file, joined), ctx)
    except (OSError, ssl.SSLError) as e:
        print(f"[strata] pool: the invite's listener cannot start on port {port}: {e}", flush=True)
        return 409, refused(IN_USE.format(port))
    text = stage_join.make_invite(f"{host}:{port}", fp, inv.token)
    inv.token = None
    stop = threading.Event()
    threading.Thread(target=srv.serve_forever, daemon=True, name="pool-join").start()
    watch = threading.Thread(target=listen, args=(p, srv, inv, stop), daemon=True, name="pool-invite")
    p.invite = {"until": int(inv.deadline), "stop": stop, "thread": watch, "inv": inv,
                "text": text if inv.many else None}
    watch.start()
    print(f"[strata] pool: an invite is open until {time.strftime('%H:%M', time.localtime(inv.deadline))}", flush=True)
    return 200, {"ok": True, "invite": text, "until": int(inv.deadline)}


def joined(pc_id: str) -> None:
    print(f"[strata] pool: a PC joined and waits for approval: {pc_id}", flush=True)


def listen(p, srv, inv, stop: threading.Event) -> None:
    """The invite's listener kept until a PC joins a one-PC invite, the invite expires (window may move its deadline)
    or it is cancelled (`stop`), then closed.  From then on the invite admits nobody, also a join already under way
    (the join handler asks it under its lock)."""
    while not stop.wait(0.2) and not inv.done.is_set() and time.time() < inv.deadline:
        pass
    with inv.lock:
        inv.deadline = 0
    srv.shutdown()
    srv.server_close()
    print("[strata] pool: the invite " + ("was cancelled" if stop.is_set() else "was used" if inv.done.is_set() else
                                          "expired"), flush=True)
    with p.lock:
        if p.invite is not None and p.invite["stop"] is stop:
            p.invite = None


def cancel(p) -> tuple[int, dict]:
    """The open invite cancelled: its listener closed before the answer."""
    held = p.invite
    if held is None:
        return 409, refused(NO_INVITE)
    held["stop"].set()
    held["thread"].join(10)
    return 200, {"ok": True, "message": CANCELLED}


def window(p, more: int | None) -> tuple[int, dict]:
    """The open invite for many PCs: its deadline `more` minutes later, never past MAX_MINUTES from now, or with
    `more` None the invite shown again.  Refused for a one-PC invite and once the invite closed."""
    held = p.invite
    if held is None:
        return 409, refused(NO_INVITE)
    inv = held["inv"]
    if not inv.many:
        return 409, refused(ONE_PC)
    with inv.lock:
        if time.time() >= inv.deadline:
            return 409, refused(NO_INVITE)
        if more is not None:
            inv.deadline = min(inv.deadline + more * 60, time.time() + MAX_MINUTES * 60)
            held["until"] = int(inv.deadline)
    if more is None:
        return 200, {"ok": True, "invite": held["text"], "until": held["until"]}
    print(f"[strata] pool: the invite is open until {time.strftime('%H:%M', time.localtime(inv.deadline))}", flush=True)
    return 200, {"ok": True, "until": held["until"]}
