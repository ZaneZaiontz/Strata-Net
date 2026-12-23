"""A pool's members: members.json, beside the cluster file (tools/stage_tune.py's), holds the PCs that joined with an
invite (tools/stage_join.py) and wait for an admin's approval, and the fingerprints of the PCs removed from the pool:

    {"v": 1, "waiting": [{"fingerprint": FP, "name": "PC 3", "agent": "HOST:PORT", "at": EPOCH_S, "pem": PEM,
                          "value": HEX, "invite": ID}],
     "removed": [FP, ...]}

A network's name (name_network) is kept in the cluster file itself, as the "network" of each PC on that network, and
so are the owner's limits on a member (set_limit).

"value" is the random value of the PC's last join (stage_join.short_code), absent for a PC too old to show a code.
"invite" is the id of the invite for many PCs it joined on (stage_join.Invite), absent for a one-PC invite: its
entries go when that invite closes (refuse_all).

A waiting PC is in no folder of the key folder and not in the cluster file, so nothing here trusts it or calls it.
Every change reads and writes the file whole while it holds members.lock beside it, the join listener and the command
line alike.  A change to more than one file goes in an order a crash cannot turn into trust nobody sees: approve
writes the cluster entry, then the certificate in peers/, then drops the waiting entry; remove adds the fingerprint to
"removed", then deletes the certificate from every file of peers/, then the cluster entry.  recover() finishes a
half-done one.

Each action returns (True, what it did) or (False, why not, in one plain line); a file that cannot be read or written
raises OSError or ValueError.  None of them ends the process.  A PC's id is the first 16 hex characters of its
certificate's fingerprint.
"""
from __future__ import annotations

import sys
if sys.platform == "win32":
    sys.modules["_wmi"] = None

import contextlib
import json
import os
import re
import ssl
import time
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pool_check  # noqa: E402
import stage_join  # noqa: E402
import stage_node  # noqa: E402
from strata_control import atomic  # noqa: E402

if os.name == "nt":
    import msvcrt
else:
    import fcntl

MEMBERS = "members.json"
LOCK = "members.lock"
NAME = re.compile(r"[A-Za-z0-9._-]([A-Za-z0-9 ._-]{0,30}[A-Za-z0-9._-])?")
HEX16 = re.compile(r"[0-9A-Fa-f]{16}")
NOT_WAITING = "No PC with this id is waiting."
BAD_ID = "An id is 16 hex characters (stage_join.py list shows them)."
HAND_BACK = "hand back"
MAIN_SAME = "Nothing changed on the main PC."
EXPERT_DROPPED = " The expert card you picked is no longer one of two cards in use, so the pool picks it now."
NAME_RULE = "A name is 1 to 32 letters, digits, spaces, dots, dashes or underscores."
NAME_MAX = 32
DIRECTION_MARKS = {"‎", "‏", *map(chr, range(0x202A, 0x202F)), *map(chr, range(0x2066, 0x206A))}
NETWORK_RULE = f"A network's name is 1 to {NAME_MAX} characters, with no line break."
MAX_WAITING = 32
FULL = f"{MAX_WAITING} PCs wait for approval already"
CHANGED = "This PC joined again since its code was shown: compare the new code, then approve."


@contextlib.contextmanager
def locked(cluster: Path):
    """Holds members.lock beside the cluster file while the block runs: one process or thread at a time.  The lock is
    the system's lock on the open file, so it ends with a process that dies holding it (on Windows a wait gives up
    with one plain line after about 10 s)."""
    cluster.parent.mkdir(parents=True, exist_ok=True)
    with open(cluster.with_name(LOCK), "a+b") as f:
        f.seek(0)
        if os.name == "nt":
            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)
            except OSError:
                raise TimeoutError(f"{f.name} is held by another stage_join or the server: try again when it is "
                                   "done") from None
        else:
            fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            f.seek(0)
            if os.name == "nt":
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(f, fcntl.LOCK_UN)


def well_formed(w) -> bool:
    """A waiting entry with a fingerprint, a name, an agent address, a join time and, when it has them, a value and an
    invite id."""
    try:
        stage_join.split_address(w["agent"])
        return bool(stage_join.FINGERPRINT.fullmatch(w["fingerprint"])) and isinstance(w["name"], str) \
            and type(w["at"]) in (int, float) and ("value" not in w or bool(stage_join.VALUE.fullmatch(w["value"]))) \
            and ("invite" not in w or isinstance(w["invite"], str))
    except (KeyError, TypeError, ValueError):
        return False


def load(cluster: Path) -> dict:
    """members.json beside the cluster file (empty lists without the file), a waiting entry that is not well_formed
    left out; ValueError when the file is not shaped so."""
    p = cluster.with_name(MEMBERS)
    if not p.exists():
        return {"v": 1, "waiting": [], "removed": []}
    m = json.loads(p.read_text(encoding="utf-8"))
    if not (isinstance(m, dict) and m.get("v") == 1 and isinstance(m.get("waiting"), list)
            and isinstance(m.get("removed"), list) and all(isinstance(f, str) for f in m["removed"])):
        raise ValueError(f"{p}: not a members file ({{\"v\": 1, \"waiting\": [...], \"removed\": [...]}})")
    m["waiting"] = [w for w in m["waiting"] if well_formed(w)]
    return m


def save(cluster: Path, m: dict) -> None:
    stage_join.write_json(cluster.with_name(MEMBERS), m)


def read_text(path: Path) -> str:
    """The text of `path`. Windows refuses a read while stage_join.write_json replaces the file, so there it is tried
    again for up to a second."""
    for _ in range(20 if os.name == "nt" else 0):
        try:
            return path.read_text(encoding="utf-8")
        except PermissionError:
            time.sleep(0.05)
    return path.read_text(encoding="utf-8")


def read_nodes(cluster: Path) -> list:
    """The cluster file's "nodes" ([] without the file)."""
    return stage_join.cluster_nodes(json.loads(cluster.read_text(encoding="utf-8"))) if cluster.exists() else []


def node_fp(node: dict) -> str:
    return str(node.get("fingerprint", "")).lower()


def peer_files(d: Path) -> dict[Path, list[str]]:
    """Each certificate file of d/peers/ (the files the engine and the agent read) and the certificates in it."""
    if not (d / "peers").is_dir():
        return {}
    return {p: stage_node.PEM_CERT.findall(p.read_text(encoding="ascii", errors="replace"))
            for p in sorted((d / "peers").iterdir()) if p.suffix in (".pem", ".crt") and p.is_file()}


def trusted(d: Path) -> set[str]:
    """The fingerprints of every certificate in d/peers/."""
    return {stage_join.fingerprint(c) for certs in peer_files(d).values() for c in certs}


def waiting_entry(m: dict, pc_id: str) -> dict | None:
    return next((w for w in m["waiting"] if w["fingerprint"][:16] == pc_id.lower()), None)


def stored_pem(w: dict) -> str | None:
    """A waiting entry's certificate when it is the canonical text the join stored (stage_join.canonical_pem), loads
    and has the entry's fingerprint."""
    try:
        pem = stage_join.canonical_pem(str(w.get("pem")))
        if pem == w.get("pem") and stage_join.fingerprint(pem) == w["fingerprint"]:
            ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT).load_verify_locations(cadata=pem)
            return pem
    except (ValueError, OSError):
        pass
    return None


def next_name(nodes: list, waiting: list) -> str:
    """"PC n" for a PC that joins: n the number of PCs with it (this PC, the members and the waiting PCs), raised
    until no PC has that name."""
    taken = {pool_check.pc_name(n, i) for i, n in enumerate(nodes, 1)} | {w["name"] for w in waiting}
    n = len(nodes) + len(waiting) + 2
    while f"PC {n}" in taken:
        n += 1
    return f"PC {n}"


def add_waiting(cluster: Path, d: Path, pem: str, agent: str, value: str | None = None,
                invite: str | None = None) -> tuple[bool, str]:
    """A joined PC's waiting entry, named by next_name, with its join's random `value` (32 hex) and the id of the
    `invite` for many PCs it came in on when it has them, and nothing else: (True, its name).  A PC that waits already and joins again with a value gets a new entry in place of
    its old one, wholly from this join, so what an approve trusts always comes from the join whose code the owner sees.
    Refused when its certificate is this PC's own, in peers/, waiting (and no value given), removed or in the cluster
    file already, or when MAX_WAITING PCs wait already."""
    fp = stage_join.fingerprint(pem)
    with locked(cluster):
        m, nodes = load(cluster), read_nodes(cluster)
        w = next((w for w in m["waiting"] if w["fingerprint"] == fp), None)
        why = ("it is this PC's own certificate"
               if fp in stage_node.fingerprints((d / "cert.pem").read_text(encoding="ascii")) else
               "its certificate is in peers/ already" if fp in trusted(d) else
               "it waits for approval already" if w is not None and value is None else
               "it was removed from the pool" if fp in m["removed"] else
               f"its certificate is in {cluster.name} already" if any(node_fp(n) == fp for n in nodes) else
               FULL if w is None and len(m["waiting"]) >= MAX_WAITING
               else None)
        if why:
            return False, why
        if w is not None:
            m["waiting"].remove(w)
        w = {"fingerprint": fp, "name": next_name(nodes, m["waiting"]), "agent": agent, "at": int(time.time()),
             "pem": pem, **({"value": value} if value is not None else {}),
             **({"invite": invite} if invite is not None else {})}
        m["waiting"].append(w)
        save(cluster, m)
    return True, w["name"]


def code_of(w: dict, main_fp: str) -> str | None:
    """A waiting entry's short code (stage_join.short_code) with this PC's fingerprint, None without a value."""
    return stage_join.short_code(w["value"], w["fingerprint"], main_fp) if "value" in w else None


def approve(cluster: Path, d: Path, pc_id: str, code: str | None = None) -> tuple[bool, str]:
    """A waiting PC made a member: its cluster entry (stage_join.record_node), its certificate in d/peers/, then its
    waiting entry dropped.  With `code`, the code the owner compared ("" for a PC that showed none), it is refused
    (CHANGED) when the entry's code is another, so a join again after the owner looked is never approved unseen.  The
    stored certificate is checked again first; a PC whose agent address is already a member's is refused.  When peers/
    cannot be written the cluster file is put back."""
    with locked(cluster):
        m = load(cluster)
        w = waiting_entry(m, pc_id)
        if w is None:
            return False, NOT_WAITING
        main = stage_join.fingerprint((d / "cert.pem").read_text(encoding="ascii"))
        if code is not None and code != (code_of(w, main) or ""):
            return False, CHANGED
        if w["fingerprint"] in m["removed"]:
            return False, f"{w['name']} was removed from the pool: refuse it."
        pem = stored_pem(w)
        if pem is None:
            return False, f"{w['name']}'s stored certificate does not load: refuse it."
        if any(stage_node.agent_url(str(n.get("agent", ""))) == f"https://{w['agent']}" for n in read_nodes(cluster)):
            return False, f"A member's agent is at {w['agent']} already: {w['name']} cannot be approved."
        name, old = stage_join.record_node(cluster, d, w["name"], pem, w["agent"])
        try:
            stage_join.write_cert(d / "peers", pem, name)
        except OSError:
            if old is None:
                cluster.unlink()
            else:
                cluster.write_bytes(old)
            raise
        m["waiting"].remove(w)
        save(cluster, m)
    return True, f"{name} approved."


def set_model(cluster: Path, d: Path, agent: str, model: dict) -> tuple[bool, str]:
    """`model` (a /start's model names) as the "model" of the one cluster entry whose agent is `agent`, its other keys
    kept.  Refused when no entry or more than one has that agent, or when its certificate is not in d/peers/ (only an
    approved member gets one)."""
    with locked(cluster):
        nodes = read_nodes(cluster)
        hit = [(i, n) for i, n in enumerate(nodes, 1)
               if stage_node.agent_url(str(n.get("agent", ""))) == stage_node.agent_url(agent)]
        if len(hit) != 1 or node_fp(hit[0][1]) not in trusted(d):
            return False, f"no approved member of {cluster.name} has its agent at {agent}"
        hit[0][1]["model"] = model
        cl = json.loads(cluster.read_text(encoding="utf-8"))
        cl["nodes"] = nodes
        stage_join.write_json(cluster, cl)
    return True, f"{pool_check.pc_name(hit[0][1], hit[0][0])}'s model is in {cluster.name} now: {json.dumps(model)}"


def refuse(cluster: Path, pc_id: str) -> tuple[bool, str]:
    """A waiting PC's entry dropped; nothing else was written for it."""
    with locked(cluster):
        m = load(cluster)
        w = waiting_entry(m, pc_id)
        if w is None:
            return False, NOT_WAITING
        m["waiting"].remove(w)
        save(cluster, m)
    return True, f"{w['name']} refused: nothing of it is kept here."


def refuse_all(cluster: Path, invite: str | None = None) -> tuple[bool, str]:
    """Every waiting PC's entry dropped, or with `invite` only those that joined on that invite."""
    with locked(cluster):
        m = load(cluster)
        keep = [w for w in m["waiting"] if invite is not None and w.get("invite") != invite]
        n = len(m["waiting"]) - len(keep)
        if not n:
            return False, "No PC is waiting."
        m["waiting"] = keep
        save(cluster, m)
    return True, f"{n} waiting PC{'s' if n > 1 else ''} refused: nothing of {'them' if n > 1 else 'it'} is kept here."


def forget(cluster: Path, d: Path, fp: str) -> tuple[bool, bool]:
    """The certificate `fp` deleted from every file of d/peers/ (a file left with none is deleted), then every cluster
    entry with that fingerprint, then its facts and links in the check.json beside the cluster file; whether the
    first two were there.  Windows refuses to replace, move or delete a certificate file while the server reads it, so
    this waits for the reader (atomic.replace); a file is moved to a name no reader opens, then deleted."""
    changed = False
    for p, certs in peer_files(d).items():
        keep = [c for c in certs if stage_join.fingerprint(c) != fp]
        if len(keep) == len(certs):
            continue
        changed = True
        tmp = p.with_suffix(".tmp")
        if keep:
            tmp.write_bytes("".join(c + "\n" for c in keep).encode("ascii"))
            atomic.replace(tmp, p)
        else:
            atomic.replace(p, tmp)
            tmp.unlink()
    nodes = read_nodes(cluster)
    entry = any(node_fp(n) == fp for n in nodes)
    if entry:
        cl = json.loads(cluster.read_text(encoding="utf-8"))
        cl["nodes"] = [n for n in nodes if node_fp(n) != fp]
        stage_join.write_json(cluster, cl)
    check = cluster.parent / "check.json"
    results = pool_check.read_results(check)
    links = [e for e in results["links"] if fp[:16] not in (e["a"], e["b"])]
    if results["pcs"].pop(fp[:16], None) is not None or len(links) < len(results["links"]):
        pool_check.write_results(check, {**results, "links": links})
    return changed, entry


def remove(cluster: Path, d: Path, pc_id: str, serving) -> tuple[bool, str]:
    """A member removed on this PC's side: its fingerprint added to "removed", then forget().  Refused for this PC and
    for a member whose id is in `serving` (the ids that serve now)."""
    if not HEX16.fullmatch(pc_id):
        return False, BAD_ID
    pc_id = pc_id.lower()
    if pc_id == stage_node.own_id(d):
        return False, "The main PC cannot be removed."
    with locked(cluster):
        m = load(cluster)
        node = next(((i, n) for i, n in enumerate(read_nodes(cluster), 1) if node_fp(n)[:16] == pc_id), None)
        if node is None:
            return False, "No member has this id."
        name, fp = pool_check.pc_name(node[1], node[0]), node_fp(node[1])
        if pc_id in serving:
            return False, f"{name} serves now. Apply a layout without it first, then remove it."
        if fp not in m["removed"]:
            m["removed"].append(fp)
            save(cluster, m)
        forget(cluster, d, fp)
    return True, (f"{name} removed: its certificate is out of peers/ and its entry out of {cluster.name}. Engines "
                  "running now still accept it until they restart. It can rejoin only with a new key.")


def rename(cluster: Path, pc_id: str, name: str) -> tuple[bool, str]:
    """A member's or a waiting PC's new name: NAME_RULE, not 16 hex characters (an id), not this PC's, and no name
    another PC has."""
    if not NAME.fullmatch(name):
        return False, NAME_RULE
    if HEX16.fullmatch(name):
        return False, "A name of 16 hex characters reads as an id: pick another."
    if not HEX16.fullmatch(pc_id):
        return False, BAD_ID
    with locked(cluster):
        m, nodes = load(cluster), read_nodes(cluster)
        named = [(pool_check.pc_name(n, i), node_fp(n), n, False) for i, n in enumerate(nodes, 1)] + \
                [(w["name"], w["fingerprint"], w, True) for w in m["waiting"]]
        target = next((x for x in named if x[1][:16] == pc_id.lower()), None)
        if target is None:
            return False, "No PC has this id."
        if name == pool_check.MAIN or any(x[0] == name for x in named if x is not target):
            return False, "That name is taken."
        target[2]["name"] = name
        if target[3]:
            save(cluster, m)
        else:
            cl = json.loads(cluster.read_text(encoding="utf-8"))
            cl["nodes"] = nodes
            stage_join.write_json(cluster, cl)
    return True, f"{target[0]} is now {name}. A --members list with the old name stops working."


def plain(name: str) -> bool:
    """1 to NAME_MAX characters, none a control character (line breaks included) or one of DIRECTION_MARKS, since a
    name reaches the server's log: the rule for a layout's name and a network's."""
    return 1 <= len(name) <= NAME_MAX and not any(unicodedata.category(c) == "Cc" or c in DIRECTION_MARKS for c in name)


def name_network(cluster: Path, d: Path, ids: list[str], name: str) -> tuple[bool, str]:
    """A network's name, trimmed, as the "network" of each PC of `ids`: this PC's in the cluster file's "main", a
    member's on its entry; "" takes it away.  Refused for a name that is not plain and when an id is neither this PC's
    nor a member's."""
    name, ids = name.strip(), {i.lower() for i in ids}
    if name and not plain(name):
        return False, NETWORK_RULE
    with locked(cluster):
        cl = json.loads(cluster.read_text(encoding="utf-8"))
        nodes, here = stage_join.cluster_nodes(cl), stage_node.own_id(d)
        if not ids <= {node_fp(n)[:16] for n in nodes} | {here}:
            return False, "No PC has one of these ids."
        if here in ids and not isinstance(cl.get("main"), dict):
            cl["main"] = {}
        for entry in [n for n in nodes if node_fp(n)[:16] in ids] + ([cl["main"]] if here in ids else []):
            if name:
                entry["network"] = name
            else:
                entry.pop("network", None)
        stage_join.write_json(cluster, cl)
    return True, f"The network is {name} now." if name else "The network has no name now."


def set_limit(cluster: Path, pc_id: str, vram_mib: int | None, ram_mib: int | None, off: bool,
              cards: list | None = None) -> tuple[bool, str]:
    """The owner's limits on a member, on its cluster entry: "max_vram_mib" and "max_ram_mib", the most VRAM and RAM
    the pool may use there (None takes one away), "off", true while the PC is out of use (no layers, no test), and
    "cards", the cards the pool may use there (nvidia-smi numbers; [] none; None keeps the entry's), with "cards_by":
    "owner", or HAND_BACK for the owner's pick handed to the fastest test (set_cards).  Refused for an id that is no
    member's."""
    with locked(cluster):
        cl = json.loads(cluster.read_text(encoding="utf-8"))
        nodes = stage_join.cluster_nodes(cl)
        entry = next((n for n in nodes if node_fp(n)[:16] == pc_id.lower()), None)
        if entry is None:
            return False, "No member has this id."
        for key, value in (("max_vram_mib", vram_mib), ("max_ram_mib", ram_mib), ("off", off or None)):
            if value is None:
                entry.pop(key, None)
            else:
                entry[key] = value
        handed = cards == HAND_BACK and "cards" in entry
        if handed:
            entry["cards_by"] = "fastest"
        elif isinstance(cards, list):
            entry.update(cards=cards, cards_by="owner")
        stage_join.write_json(cluster, cl)
    name = entry.get("name") or pc_id
    if off:
        return True, f"{name} is out of use now."
    if cards == HAND_BACK:
        return True, f"The fastest test may change {name}'s graphics cards now." if handed else \
            f"Nothing changed on {name}."
    return True, f"{name}'s limits are saved."


def set_main_cards(cluster: Path, cards: list, *expert) -> tuple[bool, str]:
    """The cards the pool may use on the main PC (nvidia-smi numbers), as "cards" in the cluster file's "main" block,
    with "cards_by": "owner", or HAND_BACK (set_cards).  `expert`, when given, is the owner's choice for the experts of
    an engine that can keep a card for them (stage_tune.expert_choice).  Without it the stored choice stays, but a
    stored card that is not one of two in `cards` any more is taken away, and the answer says so."""
    main = json.loads(cluster.read_text(encoding="utf-8")).get("main")
    was = main.get("expert_card") if isinstance(main, dict) else None
    keep = was if was == "none" or len(cards) > 1 and was in list(cards) else None
    if not set_cards(cluster, None, cards, "owner", *(expert or (keep,))):
        return True, MAIN_SAME
    if cards == HAND_BACK:
        return True, "The fastest test may change the main PC's graphics cards now."
    return True, "The main PC's graphics cards are saved." + ("" if expert or keep == was else EXPERT_DROPPED)


def set_cards(cluster: Path, pc_id: str | None, cards: list, by: str, expert: int | str | None = None) -> bool:
    """A PC's "cards" and who picked them ("cards_by": `by`) on its cluster entry, or in the "main" block for `pc_id`
    None; an id that is no member's changes nothing.  `cards` HAND_BACK keeps the PC's cards and makes them the fastest
    test's to change ("cards_by": "fastest"), and writes nothing for a PC with none saved.  `expert` is saved beside
    cards the owner picks as "expert_card", which any other call takes away.  Whether it wrote."""
    with locked(cluster):
        cl = json.loads(cluster.read_text(encoding="utf-8"))
        main = cl.get("main") if isinstance(cl.get("main"), dict) else {}
        entry = main if pc_id is None else \
            next((n for n in stage_join.cluster_nodes(cl) if node_fp(n)[:16] == pc_id.lower()), {})
        if cards == HAND_BACK and "cards" not in entry:
            return False
        if cards == HAND_BACK:
            entry["cards_by"] = "fastest"
        else:
            entry.update(cards=cards, cards_by=by)
        if expert is None or cards == HAND_BACK:
            entry.pop("expert_card", None)
        else:
            entry["expert_card"] = expert
        if pc_id is None:
            cl["main"] = main
        stage_join.write_json(cluster, cl)
    return True


def set_drive(cluster: Path, on: bool) -> tuple[bool, str]:
    """Whether the main PC serving alone may read from its drive what its memory cannot hold, as "drive_read" in the
    cluster file's "main" block: false is kept there, true (the default) takes it away."""
    with locked(cluster):
        cl = json.loads(cluster.read_text(encoding="utf-8"))
        if not isinstance(cl.get("main"), dict):
            cl["main"] = {}
        if on:
            cl["main"].pop("drive_read", None)
        else:
            cl["main"]["drive_read"] = False
        stage_join.write_json(cluster, cl)
    return True, "Reading from the drive is on." if on else "Reading from the drive is off."


def recover(cluster: Path, d: Path) -> list[str]:
    """Finishes what a crash cut off, under the lock (at start, never while a page is read): a waiting PC that has a
    cluster entry gets its certificate in peers/ and loses its waiting entry; a removed PC's certificate and cluster
    entry are deleted.  A line for each PC finished."""
    lines = []
    with locked(cluster):
        m, fps = load(cluster), {node_fp(n) for n in read_nodes(cluster)}
        for w in [w for w in m["waiting"] if w["fingerprint"] in fps]:
            pem = stored_pem(w)
            if pem is None:
                lines.append(f"{w['name']}: its approval was cut off and its stored certificate does not load")
                continue
            stage_join.write_cert(d / "peers", pem, w["name"])
            m["waiting"].remove(w)
            save(cluster, m)
            lines.append(f"{w['name']}: its approval was cut off and is finished now")
        for fp in m["removed"]:
            peers, entry = forget(cluster, d, fp)
            if entry:
                lines.append(f"{fp[:16]}: its removal was cut off and is finished now")
            elif peers:
                lines.append(f"{fp[:16]}: a removed PC's certificate was found in peers/ and deleted")
    return lines
