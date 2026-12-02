"""POST /pool/start: a pool started from the Pools tab of a server that has none, as `stage_join.py invite` starts
one (docs/REMOTE_STAGE.md, "Join with an invite").

This PC's key folder is node.json's (NODE_JSON).  When it has no key, the engine this server runs makes one, in the
environment the server starts it in (node.json's "exe" and "lib_dirs" only for a server that runs none), so nothing
from the request decides what runs.  The cluster file is CLUSTER, the place the docs' commands use from terminal/.
Neither is ever written over: an existing cluster file is taken as it is when its "tls_dir" is this PC's key folder,
and refused when it names another.  overseers/ is left to the first invite (serve/members.py), so a PC in peers/
keeps driving this PC's agent until then.  The server's run config gets "pool" (CLUSTER) and nothing else, written as
the Settings page writes it, so a restart finds the pool again; a run config that names a pool already is refused, and
a server started without one keeps the pool in memory until it stops.  It serves on other PCs only once
`stage_tune.py start` wrote a run config that names them.
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import pool_members
import stage_join
from serve import runconfig

CLUSTER = Path(__file__).resolve().parents[1] / "pool" / "cluster.json"
NODE_JSON = Path.home() / "strata-node" / "node.json"
LOCK = threading.Lock()
HAVE = "This server has a pool already."
OTHER_KEYS = ("{cluster} names a different key folder from this PC's ({keys}). Use one folder for both, or start the "
              "pool on the command line.")
NAMED = "This server's run config, {config}, names a pool already: restart the server to use it."
NO_KEY = "This PC has no key and the engine could not make one: the server's log says why."
NOT_MADE = "The pool could not be started: the server's log says why."
SAVED = "The pool is saved in this server's run config, {config}, so it is still here after a restart."
IN_MEMORY = ("This server was started without a run config, so the pool lives only in its memory and is gone after a "
             "restart. Start the server with --config and press Start a pool again to keep it.")


def start(svc) -> tuple[int, dict]:
    """(status, body): 200 once svc.pool is a pool of this PC alone, built from the saved run config as a restart
    builds it (pool_of), with "saved" (the run config keeps it) and a "line" that says so, 409 when the server or its
    run config has a pool or the cluster file names another key folder, 500 when the key, the file or the run config
    cannot be made or read (why, in the log)."""
    from serve.members import refused
    from serve.pool import Pool, spawn_of
    from serve.server import pool_of
    own, _, env, _ = spawn_of(svc)
    with LOCK, svc.config_lock:
        if svc.pool is not None:
            return 409, refused(HAVE)
        try:
            run = runconfig.load(svc.config_path) if svc.config_path else None
            if run is not None and run.get("pool") and isinstance(run["pool"], str):
                return 409, refused(NAMED.format(config=svc.config_path))
            cfg, keys, exe = stage_join.node_paths(NODE_JSON)
            with pool_members.locked(CLUSTER):
                if CLUSTER.exists():
                    named = os.environ.get("STRATA_STAGE_TLS") or json.loads(CLUSTER.read_text("utf-8")).get("tls_dir")
                    if not isinstance(named, str) or not named or Path(named).resolve() != keys:
                        return 409, refused(OTHER_KEYS.format(cluster=CLUSTER, keys=keys))
                try:
                    if own:
                        stage_join.ensure_key(keys, Path(own), cfg, env)
                    else:
                        stage_join.ensure_key(keys, exe, cfg)
                except SystemExit as e:
                    print(f"[strata] pool: {e}", flush=True)
                    return 500, {"error": {"message": NO_KEY}}
                if not CLUSTER.exists():
                    stage_join.write_json(CLUSTER, {"tls_dir": str(keys), "nodes": []})
            if run is not None:
                run = {**run, "pool": str(CLUSTER)}
                runconfig.save(svc.config_path, run)
        except (OSError, ValueError, AttributeError, TypeError) as e:
            print(f"[strata] pool: the pool could not be started: {e}", flush=True)
            return 500, {"error": {"message": NOT_MADE}}
        svc.pool = Pool(svc, CLUSTER, None, None, {"pool_members": []}) if run is None else \
            pool_of(svc, run, run, svc.config_path)
    line = SAVED.format(config=svc.config_path) if run is not None else IN_MEMORY
    print(f"[strata] pool: started from the page, cluster file {CLUSTER}. {line}", flush=True)
    return 200, {"ok": True, "saved": run is not None, "line": line}
