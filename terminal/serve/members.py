"""A pool's members from the server (docs/REMOTE_STAGE.md, "Members"): POST /pool/members, the certificates handed
between members, and GET /pool's waiting PCs, invite and the protection lines that rest on the members' reports.

The main PC and, unless the run config's "pool_lan" is false, its LAN manage members (refusal).  Each action is
tools/pool_members.py's, under its lock and after its recover(), with the server's key folder, which must be the
cluster file's "tls_dir" (keys_of).  The invite is tools/stage_join.py's listener, run here, one at a time.  Every
call the pool code makes to a member (the Pools page, the link test, the apply and these actions) is pinned to that
member's own certificate (node), so a cluster entry that gives another member's agent address reaches nobody.  A
waiting PC is read from members.json alone and gets no call.
"""
from __future__ import annotations

import ipaddress
import json
import re
import ssl
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pool_check
import pool_members
import stage_fetch
import stage_join
import stage_node
import stage_ship
import stage_tune
from serve import stages
from serve.server_parts.http_api import key_matches

ONLY_HERE = ("Members are managed on the main PC or from its LAN: open this page on the main PC, from its LAN by its "
             "IP address, or through an ssh tunnel.")
ONLY_MAIN = "Members are managed on the main PC itself: open this page there (localhost) or through an ssh tunnel."
BY_ADDRESS = ("Open this page by the main PC's IP address (numbers such as 10.0.0.10), not by a name, to manage "
              "members.")
LAN = tuple(ipaddress.ip_network(n) for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "169.254.0.0/16",
                                                "fc00::/7", "fe80::/10"))
ADDRESS_HOST = re.compile(r"(?:\[([0-9A-Fa-f.]*:[0-9A-Fa-f:.]*)\]|(\d{1,3}(?:\.\d{1,3}){3}))(?::\d{1,5})?")
LOCAL_HOST = re.compile(r"(localhost|127\.0\.0\.1|\[::1\])(:\d{1,5})?")
FORWARDED = ("Forwarded", "X-Forwarded-For", "X-Real-IP", "CF-Connecting-IP")
MAX_MINUTES = 120
MAX_CARDS = 64
MAX_OPEN_MINUTES = 240
BAD_BODY = ('send one of {"invite": {"address": "HOST[:PORT]", "minutes": 1 to 120}}, {"more": 1 to 120}, '
            '{"show": true}, {"cancel": true}, {"approve": ID}, {"refuse": ID}, {"refuse_all": true}, {"remove": ID}, '
            '{"rename": ID, "name": NAME}, {"network": [IDS], "name": NAME}, '
            '{"limit": ID, "vram_mib": N or null, "ram_mib": N or null, "off": true or false, '
            '"cards"?: [CARD, ...] or null, "expert_card"?: CARD, "none" or null (only beside a list of cards)}, '
            '{"drive": true or false}')
OPEN = "An invite is already open. Cancel it first."
NO_INVITE = "No invite is open."
ONE_PC = "This invite is for one PC: it cannot be made longer or shown again."
LONGEST = f"An invite stays open {MAX_OPEN_MINUTES // 60} hours at most: close it and add PCs again for a new line."
CANCELLED = "The invite is cancelled."
BAD_ADDRESS = "Not an address the new PC can reach: give an IPv4 address or a name, with :PORT if not 7839."
IN_USE = "Port {} is in use on this PC (another invite?)."
KEYS = ("This PC's key folder is not the cluster file's \"tls_dir\" (STRATA_STAGE_TLS wins over it, also from the run "
        "config's \"env\"): make both the same folder, so an approval trusts a PC in the folder its join was checked "
        "in.")
NOT_SAVED = "The members could not be changed: the server's log says why."
ONE_CARD = f"A pool uses at most {stage_node.CARDS_PER_PC} graphics cards per PC: pick fewer."
MAIN_CARDS = "The main PC takes no limits here, only its graphics cards, at least one."
MAIN_SAME = pool_members.MAIN_SAME
EXPERT_CARD = ("A card for the experts needs two cards in use and must be one of them: tick both, or let the pool "
               "pick.")
EXPERT_MAIN = "Only the main PC can keep a card for experts."
REMOVED = ("{} removed. Engines started before now still accept it until they restart. It can rejoin only with a new "
           "key.")
AGAIN = "then run the download command its approval gave."
STARTING = {"state": "getting", "done_bytes": 0, "total_bytes": None}
NO_AGENT = "The model download did not start: its agent did not answer. Start its agent, " + AGAIN
NOT_STARTED = "The model download did not start: the server's log says why. Fix that, " + AGAIN
NO_DISK = "The model did not download: that PC has too little free disk space. Free some, " + AGAIN
NOT_DONE = "The model did not download: fetch.log in that PC's log folder says why. Fix that, " + AGAIN


def on_this_pc(peer: str, headers) -> bool:
    """Whether a request comes from this PC itself, and not from a web page of another name: a loopback peer (an
    IPv4-mapped one too), none of the headers a proxy adds (FORWARDED), one Host of localhost, 127.0.0.1 or [::1] with
    any port, and an Origin that is absent or that Host itself.  The API key and allowed_hosts change nothing here."""
    ip, hosts = address(peer), headers.get_all("Host") or []
    if ip is None or not ip.is_loopback or any(h in headers for h in FORWARDED) or len(hosts) != 1 \
            or not LOCAL_HOST.fullmatch(hosts[0]):
        return False
    return own_origin(headers, hosts[0])


def address(text: str):
    """text as an address, an IPv4-mapped IPv6 one as its IPv4, or None when it is not one."""
    try:
        ip = ipaddress.ip_address(text)
    except ValueError:
        return None
    return getattr(ip, "ipv4_mapped", None) or ip


def on_lan(ip) -> bool:
    """Whether ip (an address or None) is in LAN, the private ranges of a local network."""
    return ip is not None and any(ip in n for n in LAN)


def own_origin(headers, host: str) -> bool:
    """Whether a request has no Origin header, or one that is the page of `host` itself."""
    origins = headers.get_all("Origin") or []
    return not origins or len(origins) == 1 and origins[0].rstrip("/") in (f"http://{host}", f"https://{host}")


def refusal(peer: str, headers, api_key="", from_lan: bool = True) -> str | None:
    """None when a request may manage the pool, else the line that refuses it.  This PC itself always may
    (on_this_pc).  With `from_lan`, so may a request from the LAN: a peer in LAN (RFC 1918 or link-local
    IPv4, unique-local or link-local IPv6, never a tailnet's 100.64.0.0/10), none of the headers a proxy adds
    (FORWARDED), one Host that is a LAN or loopback address with any port (a name may be another web page's, pointed
    at this address), an Origin that is absent or that Host itself, and `api_key` when the server has one."""
    if on_this_pc(peer, headers):
        return None
    if not from_lan:
        return ONLY_MAIN
    hosts = headers.get_all("Host") or []
    if not on_lan(address(peer)) or any(h in headers for h in FORWARDED) or len(hosts) != 1:
        return ONLY_HERE
    m = ADDRESS_HOST.fullmatch(hosts[0])
    if not m:
        return BY_ADDRESS
    host = address(m[1] or m[2])
    auth = headers.get("Authorization", "")
    given = auth[7:].strip() if auth.lower().startswith("bearer ") else headers.get("x-api-key", "")
    if not (on_lan(host) or host is not None and host.is_loopback) or not own_origin(headers, hosts[0]) \
            or api_key and not key_matches(given, api_key):
        return ONLY_HERE
    return None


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
                 "code": pool_members.code_of(w, main)} for w in ws]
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
    """A POST /pool/members body as (action, its argument), None for any other shape.  {"network": [IDS], "name": NAME}
    names the network of those PCs (pool_members.name_network); {"limit": ID, "vram_mib": N or null, "ram_mib": N or
    null, "off": true or false, "cards"?: [CARD, ...]} sets the owner's limits on a member and, with "cards", the cards
    the pool may use there (nvidia-smi numbers, each once, below MAX_CARDS; [] none; null hands the owner's pick to the
    fastest test, pool_members.HAND_BACK; act refuses more than stage_node.CARDS_PER_PC) (pool_members.set_limit); for
    the main PC's id it takes only "cards", one at least or null (pool_members.set_main_cards), and changes nothing
    without it; there "expert_card" beside a list of cards is the owner's choice for the experts, a card, "none" (no
    card is kept for them) or null (the pool picks), and comes as one more part of the argument when it is sent;
    {"drive": true or false} lets the main PC alone read from its drive or not (pool_members.set_drive)."""
    if not isinstance(req, dict):
        return None
    if set(req) == {"rename", "name"}:
        return ("rename", (req["rename"], req["name"])) if all(type(v) is str for v in req.values()) else None
    if set(req) == {"network", "name"}:
        ok = texts(req["network"]) and req["network"] and type(req["name"]) is str
        return ("network", (req["network"], req["name"])) if ok else None
    if set(req) - {"cards", "expert_card"} == {"limit", "vram_mib", "ram_mib", "off"}:
        cards = req.get("cards")
        ok = type(req["limit"]) is str and type(req["off"]) is bool \
            and all(req[k] is None or type(req[k]) is int and 1 <= req[k] < 1 << 30 for k in ("vram_mib", "ram_mib")) \
            and (cards is None or isinstance(cards, list)
                 and all(type(c) is int and 0 <= c < MAX_CARDS for c in cards) and len(set(cards)) == len(cards))
        expert = (req["expert_card"],) if "expert_card" in req else ()
        ok = ok and (not expert or isinstance(cards, list) and (
            expert[0] in (None, "none") or type(expert[0]) is int and 0 <= expert[0] < MAX_CARDS))
        cards = pool_members.HAND_BACK if "cards" in req and cards is None else cards
        return ("limit", (req["limit"], req["vram_mib"], req["ram_mib"], req["off"], cards, *expert)) if ok else None
    if set(req) == {"approve", "code"}:
        ok = type(req["approve"]) is str and (req["code"] is None or type(req["code"]) is str)
        return ("approve", (req["approve"], req["code"] or "")) if ok else None
    if len(req) != 1:
        return None
    (kind, arg), = req.items()
    if kind in ("cancel", "show", "refuse_all"):
        return (kind, None) if arg is True else None
    if kind == "more":
        return (kind, arg) if whole_minutes(arg) else None
    if kind == "invite":
        ok = isinstance(arg, dict) and set(arg) <= {"address", "minutes"} and type(arg.get("address", "")) is str \
            and ("minutes" not in arg or whole_minutes(arg["minutes"]))
        return (kind, (arg.get("address"), arg.get("minutes"))) if ok else None
    if kind == "approve":
        return (kind, (arg, None)) if type(arg) is str else None
    if kind == "drive":
        return (kind, arg) if type(arg) is bool else None
    return (kind, arg) if kind in ("refuse", "remove") and type(arg) is str else None


def expert_fits(info: dict | None, cards: list, expert: int | str | None = None) -> bool:
    """Whether the main PC can keep the card `expert` for experts: it is one of two of the `cards` picked that this PC
    has by its facts `info` (any of them while it gave none).  True for a choice that names no card."""
    gpus = (info or {}).get("gpus")
    cards = stage_node.served_gpus(gpus, cards) if gpus and isinstance(cards, list) else cards
    return type(expert) is not int or len(cards) > 1 and expert in cards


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
    tested by the next look (Pool.test_new), and its model download starts on a thread of its own (get_model), which
    never changes the answer.  Approve's answer carries "fetch", the command stage_join.py approve prints to download
    the model onto the new PC (fetch_of), the way to start it again by hand.  400 for another shape, 404 without a
    pool, 409 for a refusal (one plain line), 500 when a file cannot be written (why, in the log only)."""
    asked = members_body(req)
    if asked is None:
        return 400, {"error": {"message": BAD_BODY}}
    kind, arg = asked
    if kind == "limit" and isinstance(arg[4], list) and len(arg[4]) > stage_node.CARDS_PER_PC:
        return 400, {"error": {"message": ONE_CARD}}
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
            w = pool_members.waiting_entry(pool_members.load(p.file), arg[0])
            ok, said = pool_members.approve(p.file, keys, *arg)
            if ok:
                p.untested.add(w["fingerprint"][:16])
        elif kind == "refuse":
            ok, said = pool_members.refuse(p.file, arg)
        elif kind == "refuse_all":
            ok, said = pool_members.refuse_all(p.file)
        elif kind == "remove":
            ok, said = pool_members.remove(p.file, keys, arg, set(g["serving"]["pcs"]))
        elif kind == "network":
            ok, said = pool_members.name_network(p.file, keys, *arg)
        elif kind == "limit" and arg[0].lower() == g["here"]:
            ok, said = (False, MAIN_CARDS) if arg[1:4] != (None, None, False) or arg[4] == [] else \
                (True, MAIN_SAME) if arg[4] is None else \
                (False, EXPERT_CARD) if not expert_fits(p.live.get(g["here"]), *arg[4:]) else \
                pool_members.set_main_cards(p.file, *arg[4:])
        elif kind == "limit" and arg[5:]:
            ok, said = False, EXPERT_MAIN
        elif kind == "limit":
            ok, said = pool_members.set_limit(p.file, *arg)
        elif kind == "drive":
            ok, said = pool_members.set_drive(p.file, arg)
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
    if kind == "approve":
        pid = w["fingerprint"][:16]
        p.fetches[pid] = dict(STARTING)
        threading.Thread(target=get_model, args=(p, keys, pid, w["name"]), daemon=True, name="pool-fetch").start()
    if kind == "limit":
        p.asked_at = 0.0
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
    """The download command for the approved waiting entry `w` (stage_join.fetch_command) with served_run's run
    config, or with placeholders when that cannot be read or used, so an approve that succeeded always answers as
    one."""
    try:
        return stage_join.fetch_command(w["agent"], keys, p.file, served_run(p))
    except Exception:
        return stage_join.fetch_command(w["agent"], keys, p.file, {})


def served_run(p) -> dict:
    """The run config the cluster file's "main" block names, else this server's own (a pool started from the Pools
    page has no "main" block)."""
    return stage_join.default_run(json.loads(p.file.read_text(encoding="utf-8"))) or p.written


def served_source(p) -> dict | None:
    """stage_join.fetch_source of served_run: what fetch_of downloads."""
    return stage_join.fetch_source(served_run(p))


def get_model(p, keys: Path, pid: str, name: str) -> None:
    """The model's download onto the just approved PC `pid`, through its agent's /fetch with the body
    tools/stage_fetch.py start sends for fetch_of's command (served_source, stage_fetch.start_body).  A PC that already
    holds every file of this PC's model, whole or as parts shipped from the same copy (stage_ship.covers over its
    /ranges for the layers from 1 up, where a part may lack some layers' bytes: an apply checks the layers it gives),
    gets no download and no call to Hugging Face, only its model named (name_model).  Meanwhile p.fetches holds
    STARTING; after it, nothing when the agent took the download (p.jobs then holds its job) or when no download can
    start (the run config names no Hugging Face model, or the agent answers 403: downloads are off there), so the PC
    holds no model on purpose; else a failed state with one line (NO_AGENT or NOT_STARTED).  Why is in the log.  Never
    raises."""
    try:
        spec = next(n for n in pool_members.read_nodes(p.file) if pool_members.node_fp(n)[:16] == pid)
        src = served_source(p)
        if src is None:
            raise ValueError("the main PC's run config does not name the model's files")
        n, model = node(str(keys), spec), model_of(src)
        if holds(n, src, model):
            p.fetches.pop(pid, None)
            name_model(p, keys, spec, model)
            return
        if src["source"] is None:
            got = {"ok": False, "none": "the main PC's run config names no Hugging Face model to download"}
        else:
            body = stage_fetch.start_body(src["source"], [src["shards"]], model.get("pack"), src["pack_args"],
                                          model.get("profile"))
            got = n.call("/fetch", body, timeout=stages.AGENT_TIMEOUT_S)
    except Exception as e:
        got = {"ok": False, "error": repr(e)}
    if got.get("ok"):
        p.jobs[pid] = got.get("fetch")
        p.fetches.pop(pid, None)
        return
    why = str(got.get("none") or got.get("error"))
    if got.get("none") or why.startswith("HTTP 403"):
        print(f"[strata] pool: {name} holds no model and gets none: {stage_fetch.printable(why)}", flush=True)
        p.fetches.pop(pid, None)
        return
    print(f"[strata] pool: {name}'s model download did not start: {stage_fetch.printable(why)}", flush=True)
    p.fetches[pid] = {"state": "failed", "line": NO_AGENT if got.get("unanswered") else NOT_STARTED}


def model_of(src: dict) -> dict:
    """A member's "model" for the files of served_source `src`; no "pack" or "profile" for a model without them."""
    return {"dir": src["native"].parent.name, "native": src["native"].name,
            **{k: src[k].name for k in ("pack", "profile") if src[k]}}


def ranges(n, rel: str) -> dict:
    """Agent `n`'s GET /ranges answer for data_dir/`rel`."""
    return n.call(f"/ranges?path={urllib.parse.quote(rel)}", timeout=stages.AGENT_TIMEOUT_S)


def holds(n, src: dict, model: dict) -> bool:
    """Whether agent `n` holds every file of `model`, whole or as parts shipped from the same copy (stage_ship.covers
    for the layers from 1 up, where a part may lack some layers' bytes: an apply checks the layers it gives)."""
    layers = stage_tune.model_layers(str(src["native"]))[0]
    lacking = stage_ship.covers(lambda rel: ranges(n, rel), src["native"], src["pack"], src["profile"], model, 1,
                                layers)
    return all(line.endswith(stage_ship.LACKS) for line in lacking)


def look_again(p, keys: Path, spec: dict) -> None:
    """A member whose entry names no model gets it named (name_model) once its agent holds the files (holds), as when
    layers are shipped to it after its approve.  Its first shard is asked first, so a PC that holds none costs one
    call."""
    src = served_source(p)
    if src is None:
        return
    n, model = node(str(keys), spec), model_of(src)
    if ranges(n, f"models/{model['dir']}/{model['native']}").get("size") is not None and holds(n, src, model):
        name_model(p, keys, spec, model)


def name_model(p, keys: Path, spec: dict, model: dict) -> None:
    """`model` as the member's "model" in the cluster file (pool_members.set_model) when its entry names another."""
    if spec.get("model") != model:
        print(f"[strata] pool: {pool_members.set_model(p.file, keys, spec['agent'], model)[1]}", flush=True)


def read_fetch(p, g: dict, pid: str, spec: dict) -> None:
    """A member's download as its agent's GET /fetch tells it, kept in p.jobs (None without an answer).  A running one
    replaces what get_model left in p.fetches; one that is done names its model (name_model) when it is the download
    fetch_of's command makes: the repository, its pinned commit, exactly the files of its shards (shard_names), the
    pack, its options and the profile of served_source.  With no download there, a member whose entry names no model
    is looked at again (look_again).  Never raises."""
    try:
        got = call(g["keys"], spec, "/fetch")
        job = got.get("fetch") if got.get("ok") else None
        p.jobs[pid] = job = job if isinstance(job, dict) else None
        if job and job.get("state") == "running":
            p.fetches.pop(pid, None)
        if not job and not spec.get("model") and pid not in p.fetches:
            look_again(p, Path(g["keys"]), spec)
        if not job or job.get("state") != "done":
            return
        src = served_source(p)
        model = model_of(src) if src else {}
        repo, _, pin = str((src or {}).get("source") or "").partition("@")
        files = job.get("files")
        if repo and job.get("repo") == repo and (not pin or job.get("revision") == pin) \
                and isinstance(files, dict) and sorted(files) == shard_names(src["native"]) \
                and [job.get(k) for k in ("pack", "pack_args", "profile")] == \
                [model.get("pack"), src["pack_args"], model.get("profile")]:
            name_model(p, Path(g["keys"]), spec, stage_fetch.member_model({**job, "files": list(files)}))
    except Exception as e:
        p.say(f"a member's download could not be read: {e!r}")


def shard_names(native: Path) -> list[str]:
    """The file names of every shard of the model whose first shard is `native` (NAME-00001-of-NNNNN.gguf), in order;
    [its name] for a model in one file."""
    m = re.fullmatch(r"(.*)-00001-of-(\d{5})\.gguf", native.name)
    return [f"{m[1]}-{i:05d}-of-{m[2]}.gguf" for i in range(1, int(m[2]) + 1)] if m else [native.name]


def whole(x) -> bool:
    return type(x) is int and x >= 0


def fetch_view(p, pid: str) -> dict | None:
    """GET /pool's "fetch" of a PC: {"state": "getting", "done_bytes", "total_bytes"} while its agent downloads the
    model or this server starts that (the total null until every file's size is known); {"state": "failed", "line"}
    when the start failed, with what to do; else from the agent's job at the last look, {"state": "done"} or failed
    (NO_DISK or NOT_DONE, a cancel too); null without one (the agent knows no job since it started, or did not
    answer)."""
    job, mine = p.jobs.get(pid) or {}, p.fetches.get(pid)
    if job.get("state") == "running":
        files = [f for f in job["files"].values() if isinstance(f, dict)] if isinstance(job.get("files"), dict) else []
        sizes = [f.get("size") for f in files]
        return {"state": "getting", "done_bytes": sum(f["done_bytes"] for f in files if whole(f.get("done_bytes"))),
                "total_bytes": sum(sizes) if files and all(map(whole, sizes)) else None}
    if mine:
        return dict(mine)
    if job.get("state") == "done":
        return {"state": "done"}
    if job.get("state") in ("failed", "cancelled"):
        return {"state": "failed", "line": NO_DISK if "not enough disk space" in str(job.get("error")) else NOT_DONE}
    return None


def getting(p, pid: str) -> bool:
    """Whether the PC `pid` is getting the model (fetch_view): a layout must not count on it yet."""
    return (fetch_view(p, pid) or {}).get("state") == "getting"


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
                "text": text if inv.many else None, "latest": time.time() + MAX_OPEN_MINUTES * 60}
    watch.start()
    print(f"[strata] pool: an invite is open until {time.strftime('%H:%M', time.localtime(inv.deadline))}", flush=True)
    return 200, {"ok": True, "invite": text, "until": int(inv.deadline)}


def joined(pc_id: str) -> None:
    print(f"[strata] pool: a PC joined and waits for approval: {pc_id}", flush=True)


def listen(p, srv, inv, stop: threading.Event) -> None:
    """The invite's listener kept until a PC joins a one-PC invite, the invite expires (window may move its deadline)
    or it is cancelled (`stop`), then closed.  From then on the invite admits nobody, also a join already under way
    (the join handler asks it under its lock).  The PCs that joined an invite for many PCs and were not approved are
    then refused (pool_members.refuse_all), so they never hold a waiting place past it."""
    while not stop.wait(0.2) and not inv.done.is_set() and time.time() < inv.deadline:
        pass
    with inv.lock:
        inv.deadline = 0
    srv.shutdown()
    srv.server_close()
    print("[strata] pool: the invite " + ("was cancelled" if stop.is_set() else "was used" if inv.done.is_set() else
                                          "expired"), flush=True)
    if inv.many:
        try:
            ok, said = pool_members.refuse_all(p.file, inv.id)
            if ok:
                print(f"[strata] pool: {said}", flush=True)
        except (OSError, ValueError) as e:
            p.say(f"the PCs that joined the closed invite cannot be refused: {e}")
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
    """The open invite for many PCs: its deadline `more` minutes later, never past MAX_MINUTES from now nor
    MAX_OPEN_MINUTES after it opened (LONGEST once it is there), or with `more` None the invite shown again.  Refused
    for a one-PC invite and once the invite closed."""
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
            if inv.deadline >= held["latest"]:
                return 409, refused(LONGEST)
            inv.deadline = min(inv.deadline + more * 60, time.time() + MAX_MINUTES * 60, held["latest"])
            held["until"] = int(inv.deadline)
    if more is None:
        return 200, {"ok": True, "invite": held["text"], "until": held["until"]}
    print(f"[strata] pool: the invite is open until {time.strftime('%H:%M', time.localtime(inv.deadline))}", flush=True)
    return 200, {"ok": True, "until": held["until"]}
