"""POST /pool/start: a pool started from the Pools tab of a server that has none, as `stage_join.py invite` starts
one (docs/REMOTE_STAGE.md, "Join with an invite").

This PC's key folder is node.json's (NODE_JSON), made with the engine when it has no key, and the cluster file is
CLUSTER, the place the docs' commands use from terminal/.  Neither is ever written over: an existing cluster file is
taken as it is when its "tls_dir" is this PC's key folder, and refused when it names another.  overseers/ is left to
the first invite (serve/members.py), so a PC in peers/ keeps driving this PC's agent until then.  The pool lives in this
server until it restarts; it serves on other PCs only once `stage_tune.py start` wrote a run config that names it.
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import pool_members
import stage_join

CLUSTER = Path(__file__).resolve().parents[1] / "pool" / "cluster.json"
NODE_JSON = Path.home() / "strata-node" / "node.json"
LOCK = threading.Lock()
HAVE = "This server has a pool already."
OTHER_KEYS = ("{cluster} names a different key folder from this PC's ({keys}). Use one folder for both, or start the "
              "pool on the command line.")
NO_KEY = "This PC has no key and the engine could not make one: the server's log says why."
NOT_MADE = "The pool could not be started: the server's log says why."


def start(svc) -> tuple[int, dict]:
    """(status, body): 200 once svc.pool is a pool of this PC alone, 409 when the server has a
    pool or the cluster file names another key folder, 500 when the key or the file cannot be made (why, in the log)."""
    from serve.members import refused
    from serve.pool import Pool
    with LOCK:
        if svc.pool is not None:
            return 409, refused(HAVE)
        try:
            cfg, keys, exe = stage_join.node_paths(NODE_JSON)
            with pool_members.locked(CLUSTER):
                if CLUSTER.exists():
                    named = os.environ.get("STRATA_STAGE_TLS") or json.loads(CLUSTER.read_text("utf-8")).get("tls_dir")
                    if not isinstance(named, str) or not named or Path(named).resolve() != keys:
                        return 409, refused(OTHER_KEYS.format(cluster=CLUSTER, keys=keys))
                try:
                    stage_join.ensure_key(keys, exe, cfg)
                except SystemExit as e:
                    print(f"[strata] pool: {e}", flush=True)
                    return 500, {"error": {"message": NO_KEY}}
                if not CLUSTER.exists():
                    stage_join.write_json(CLUSTER, {"tls_dir": str(keys), "nodes": []})
        except (OSError, ValueError, AttributeError, TypeError) as e:
            print(f"[strata] pool: the pool could not be started: {e}", flush=True)
            return 500, {"error": {"message": NOT_MADE}}
        svc.pool = Pool(svc, CLUSTER, None, None, {"pool_members": []})
    print(f"[strata] pool: started from the page, cluster file {CLUSTER}", flush=True)
    return 200, {"ok": True}
