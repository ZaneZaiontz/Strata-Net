"""The job of "Test and find the fastest setup": POST /pool/fastest and POST /pool/fastest/cancel.

It runs six fixed steps, the same in the same order every time: 1 test every link that needs it (Pool.run_check over
pairs_to_test({})), 2 measure each PC that has no figure yet (a run of the main PC and that PC, see each), 3 work out
the fastest setup (one "best" row of POST /pool/estimate over the ready PCs, Pool.what_if_rows), 4 load it
(pool_apply.apply inside the job's hold), 5 measure it (pool_bench.measure, its row saved as a benchmark's is), 6 try
the two nearest setups and keep the fastest.  Step 6 is not built yet: it is begun and skipped.  The same PCs and the
same test results give the same setup: step 2 measures the PCs in id order, the planner gets the main PC and then the
other ready PCs sorted by id, and step 3 reads the pool once and gives its estimate that one `now`.

The job holds the pool (Pool.occupy "fastest": an apply, a benchmark, a link test and a members action are refused
meanwhile) and the flag a benchmark sets (pool_bench.flagged: a client gets "try again").  A cancel, or a step that
fails, puts back the layout that served before the job, and the end says so; when that layout does not serve at the
end, the end is "not restored" and says what serves.  GET /pool's "fastest_run" follows the job (shown).
"""
from __future__ import annotations

import threading
import time

import pool_check
from serve import members, pool as pools, pool_apply, pool_bench

NAME = "Fastest setup"
BEFORE = "The layout from before"
NO_RUN = {"running": False, "step": None, "doing": None, "skipped": [], "measuring": None, "result": None,
          "line": None, "setup": None, "measured": None, "at": None}
PAIR = "{main} and {pc}"
DOING = {1: "Testing the links", 2: "Measuring each PC", 3: "Working out the fastest setup", 4: "Loading it",
         5: "Measuring it", 6: "Trying the two nearest setups"}
PUTTING_BACK = "Putting back the layout from before"
BAD_FASTEST = "send {}"
FEW = "Two ready PCs are needed: approve a PC and start its agent, then try again."
ALONE = "The main PC serves alone, and a layout of one PC cannot be put back: apply a layout of two PCs first."
IDLE = "The fastest setup is not being looked for."
CANCELLED = "Cancelled at step {step}."
FAILED = "Step {step} failed: {why}"
CHECK_STOPPED = "The link test stopped: {error}."
NO_SETUP = "No setup could be worked out: {why}."
BROKEN = "An error stopped it: the server's log says why."
BROKEN_BACK = "An error stopped it, and {pool} may not have been put back: the server's log says why."
AS_BEFORE = " {pool} serves, as before."
NOT_BACK = " {pool} could not be put back: {line} {now} serves now."
DONE = "The fastest setup serves now."


class Stop(Exception):
    """The job stops here: its one argument is the reason a step failed, None when the job was cancelled."""


class Down(Exception):
    """An apply of the job ended with nothing serving: its one argument is apply's line."""


def log(msg: str) -> None:
    """A line in the server's log."""
    print(f"[strata] pool fastest: {msg}", flush=True)


def ready(p, g: dict) -> list[str]:
    """The PCs of `g` (Pool.gather's) the job may use: the main PC, then every approved PC whose agent answered at the
    last look, sorted by id."""
    return [g["here"], *sorted(pid for pid, _, spec, ok in g["pcs"] if spec is not None and ok and p.live.get(pid))]


def fetching(p, g: dict) -> tuple[int, dict] | None:
    """The 409 for a ready PC that is downloading a model (its agent's /fetch, as an apply asks it), else None."""
    pcs = ready(p, g)[1:]
    for pid, name, spec, _ in g["pcs"]:
        if pid in pcs:
            job = members.call(g["keys"], {"host": "-", **spec, "name": name}, "/fetch").get("fetch")
            if isinstance(job, dict) and job.get("state") == "running":
                return pool_bench.refused("apply_refused", pool_apply.FETCHING.format(pc=name))
    return None


def start(p, req, local: bool = False) -> tuple[int, dict]:
    """POST /pool/fastest: (status, body).  202 {"ok": true} once the job holds the pool (Pool.occupy "fastest") and
    the flag (pool_bench.flagged), the layout that serves passed Apply's refusals as the one to put back
    (pool_bench.checked) and no ready PC is downloading a model; the job then runs on a thread of its own.  Else 404
    without pool data, 400 BAD_FASTEST for a body that is not {}, 409 "fastest_refused" with FEW for fewer than two
    ready PCs or ALONE while the main PC serves alone, the pool's busy answer, "settings_saving" during a Settings
    save, or the refusals of checked, fetching and flagged.  Nothing is started or written before the 202 but the
    chain neighbours' certificates Apply's refusals hand out."""
    g = p.gather()
    if g is None:
        return 404, {"error": {"message": "no pool data"}}
    if req != {}:
        return 400, {"error": {"message": BAD_FASTEST}}
    if len(ready(p, g)) < 2:
        return pool_bench.refused("fastest_refused", FEW)
    if len(g["serving"]["pcs"]) < 2:
        return pool_bench.refused("fastest_refused", ALONE)
    token = p.occupy("fastest")
    if token is None:
        return p.busy_answer()
    kept = {"name": next((x["name"] for x in g["pools"] if p.applied(x, g)), BEFORE), "pcs": g["serving"]["pcs"],
            "cuts": g["serving"]["cuts"]}
    if not p.svc.config_lock.acquire(blocking=False):
        answer = pool_bench.refused("settings_saving", pool_apply.SAVING)
    else:
        try:
            answer = pool_bench.checked(p, g, [kept], local) or fetching(p, g) or pool_bench.flagged(p, True)
        finally:
            p.svc.config_lock.release()
    if answer:
        p.free(token)
        return answer
    run = pool_bench.Run(token)
    run.local = local
    p.fastest_run, p.fastest_state = run, {**NO_RUN, "running": True, "step": 1, "doing": DOING[1]}
    threading.Thread(target=job, args=(p, run, kept), daemon=True, name="pool-fastest").start()
    return 202, {"ok": True}


def job(p, run: pool_bench.Run, kept: dict) -> None:
    """The six steps in order, waited for, then the flag cleared and the pool freed (pool_bench.released).  A cancel
    is seen between steps, before each PC of step 2 and inside the requests of steps 2 and 5; an apply or a link test
    is never cut.  run.serves follows the layout that serves."""
    run.serves = kept
    try:
        try:
            at(p, run, 1)
            tested(p)
            at(p, run, 2)
            each(p, run, kept)
            at(p, run, 3)
            pick, est, own = worked_out(p)
            at(p, run, 4)
            loaded(p, run, NAME, pick)
            at(p, run, 5)
            part = benchmarked(p, run, NAME, pick, est, own)
            if part["result"] != "ok":
                raise Stop(None if part["result"] == "cancelled" else part["line"])
            at(p, run, 6)
            skip(p)
            return ended(p, "ok", DONE, pick, part["measured"])
        except Down as e:
            return ended(p, "not restored", FAILED.format(step=p.fastest_state["step"], why=e.args[0]))
        except Stop as e:
            why = e.args[0]
        except Exception as e:
            log(f"the job stopped: {e!r}")
            why = BROKEN
        try:
            stopped(p, run, kept, why)
        except Exception as e:
            log(f"the layout from before could not be put back: {e!r}")
            ended(p, "not restored", BROKEN_BACK.format(pool=kept["name"]))
    finally:
        pool_bench.released(p, run)
        p.fastest_run = None


def at(p, run: pool_bench.Run, step: int) -> None:
    """Step `step` begun in GET /pool's "fastest_run", or Stop when the job was cancelled."""
    if run.cancel.is_set():
        raise Stop(None)
    p.fastest_state = {**p.fastest_state, "step": step, "doing": DOING[step]}


def skip(p) -> None:
    """The step begun is not built yet: it is named in "skipped"."""
    s = p.fastest_state
    p.fastest_state = {**s, "skipped": [*s["skipped"], s["step"]]}


def tested(p) -> None:
    """Step 1: every pair of approved PCs whose link was never tested or needs a new test tested (Pool.run_check over
    pairs_to_test({})), GET /pool's "check" following it; Stop when the check itself stopped."""
    g = p.gather()
    wanted = p.pairs_to_test({}, g)
    if wanted:
        p.check = {**pools.NO_CHECK, "running": True, "pairs": len(wanted)}
        p.run_check(g, wanted)
        if p.check["error"]:
            raise Stop(CHECK_STOPPED.format(error=p.check["error"]))


def each(p, run: pool_bench.Run, kept: dict) -> None:
    """Step 2: what the server served so far gathered (pool_bench.collected), then each ready PC (ready, in id order)
    without a figure as a worker, its own or one of a PC with its GPU (Pool.measured with Pool.twins), run with the
    main PC alone: loaded at `cut`, benchmarked and what it measured gathered (benchmarked, its row named as the step,
    since a row keeps no PC's name).  "measuring" in GET /pool's "fastest_run" names the PC being measured ("pc"), its
    place ("n" of "of") and how many PCs had a figure ("skipped").  Stop when the job was cancelled, or with the reason
    no figure can be gathered (Pool.blocked)."""
    pool_bench.collected(p)
    g, now = p.gather(), int(time.time())
    pcs, names = ready(p, g), {pid: name for pid, name, _, _ in g["pcs"]}
    with pool_bench.alone(p):
        if p.blocked:
            raise Stop(p.blocked + ".")
        figs = p.measured({"pcs": pcs, "cuts": None}, now, p.current(g), names, p.twins(g)).get("pcs", {})
    todo = [pid for pid in pcs[1:] if pid not in figs]
    state = {"pc": None, "n": 0, "of": len(todo), "skipped": len(pcs) - 1 - len(todo)}
    for n, pid in enumerate(todo, 1):
        if run.cancel.is_set():
            raise Stop(None)
        p.fastest_state = {**p.fastest_state, "measuring": {**state, "pc": names[pid], "n": n}}
        name, pair = PAIR.format(main=pool_check.MAIN, pc=names[pid]), {"pcs": [g["here"], pid],
                                                                         "cuts": [cut(p, g, pid, kept)]}
        loaded(p, run, name, pair)
        part = benchmarked(p, run, DOING[2], pair, None, False)
        if part["result"] != "ok":
            raise Stop(None if part["result"] == "cancelled" else part["line"])
    p.fastest_state = {**p.fastest_state, "measuring": {**state, "n": len(todo)}}


def cut(p, g: dict, pid: str, kept: dict) -> int:
    """The cut of step 2's run of the main PC and `pid`: the main PC keeps the layers it held before the job, so its
    own figure stays the one measured there, or more when `pid`'s RAM cannot hold the rest (pool.room, the rule of
    apply's fit check); one layer at least is left to `pid`.  Apply's checks still decide."""
    n, spec = p.facts["layers"], next(s for q, _, s, _ in g["pcs"] if q == pid)
    held = pools.room((g["results"]["pcs"].get(pid) or {}).get("info") or {}, spec, p.facts, p.node_facts, True)
    return min(kept["cuts"][0] if held is None else max(kept["cuts"][0], n - held), n - 1)


def loaded(p, run: pool_bench.Run, name: str, layout: dict) -> None:
    """`layout` applied as `name` inside the job's hold (pool_apply.apply), run.serves following what serves; Down
    when nothing serves after it, Stop with apply's line when it was refused or the layout before serves again."""
    result, line = pool_apply.apply(p, name, layout["pcs"], layout["cuts"], inside=run.token, own=True,
                                    local=run.local)
    if result == "down":
        raise Down(line)
    if result != "applied" and line != pool_apply.SERVES:
        raise Stop(line.replace(pool_apply.OLD_SERVES, ""))
    if result == "applied":
        run.serves = {"name": name, **layout}


def worked_out(p) -> tuple[dict, dict, bool]:
    """Step 3: what the server served so far gathered (pool_bench.collected), the pool read once, then one "best" row
    over the ready PCs (ready) estimated with one `now`, holding the pool's look and p.estimating as a comparison's
    estimates do.  Returns the planner's pick {"pcs", "cuts"}, its estimate and whether that rests on the pick's own
    lines (pool_bench.own_lines); Stop with FEW when fewer than two PCs are ready now, or with the planner's reason
    when it gives no setup."""
    pool_bench.collected(p)
    g, now = p.gather(), int(time.time())
    pcs = ready(p, g)
    if len(pcs) < 2:
        raise Stop(FEW)
    with pool_bench.alone(p), p.estimating:
        status, body = p.what_if_rows(g, {}, [], [{"pcs": pcs, "cuts": None, "path": "chain"}], now=now)
    est = body["estimates"][0] if status == 200 else None
    if not est or not est["ok"]:
        raise Stop(NO_SETUP.format(why=est["why"] if est else body["error"]["message"]))
    return est["layout"], est, pool_bench.own_lines(p, g, est["layout"])


def benchmarked(p, run: pool_bench.Run, name: str, pick: dict, est: dict | None, own: bool) -> dict:
    """The layout `pick`, which serves now, benchmarked (pool_bench.measure, GET /pool's "bench" given back as it was
    after), what it measured gathered (pool_bench.collected) and its row saved as `name` (pool_bench.made, save).
    Returns measure's part."""
    g, before = p.gather(), p.bench_state
    near = pool_bench.links(p, g, pick["pcs"])
    p.bench_state = {**before, "request": 0, "requests": 0}
    try:
        part = pool_bench.measure(p, run, pool_bench.long_ok(p, near, g["here"]))
    finally:
        p.bench_state = before
    pool_bench.collected(p)
    pool_bench.save(p, pool_bench.made(p, g, name, pick, est, own, int(run.started), part, near))
    return part


def stopped(p, run: pool_bench.Run, kept: dict, why: str | None = None) -> None:
    """The end of a job that was cancelled (`why` None) or whose step failed for `why`: the layout from before, `kept`,
    applied again when run.serves is another, and the end says what serves.  It is "not restored" when that apply
    does not end with `kept` serving."""
    step, serves = p.fastest_state["step"], run.serves
    result, said = ("cancelled", CANCELLED.format(step=step)) if why is None else \
        ("failed", FAILED.format(step=step, why=why))
    if serves is not kept:
        p.fastest_state = {**p.fastest_state, "doing": PUTTING_BACK}
        got, line = pool_apply.apply(p, kept["name"], kept["pcs"], kept["cuts"], inside=run.token, own=True,
                                     local=run.local)
        if got == "down":
            return ended(p, "not restored", f"{said} {line}")
        if got != "applied" and line != pool_apply.SERVES:
            return ended(p, "not restored", said + NOT_BACK.format(
                pool=kept["name"], line=line.replace(pool_apply.OLD_SERVES, ""), now=serves["name"]))
    ended(p, result, said + AS_BEFORE.format(pool=kept["name"]))


def ended(p, result: str, line: str, setup: dict | None = None, measured: dict | None = None) -> None:
    """The job's end in GET /pool's "fastest_run" and the server's log; the step it ended in stays."""
    p.fastest_state = {**p.fastest_state, "running": False, "doing": None, "result": result, "line": line,
                       "setup": setup, "measured": measured, "at": int(time.time())}
    log(line)


def cancel(p) -> tuple[int, dict]:
    """POST /pool/fastest/cancel: the request step 5 runs is cancelled at once, an apply or a link test is never cut
    (the job stops after it).  200 {"ok": true}, or 409 "fastest_idle" when no job runs."""
    run = p.fastest_run
    if run is None:
        return pool_bench.refused("fastest_idle", IDLE)
    run.cancel.set()
    if run.request is not None:
        run.request.set()
    return 200, {"ok": True}


def shown(p) -> dict:
    """GET /pool's "fastest_run": the job's state, and while it runs the seconds since it started and its words with
    what the step does now: the round of the link test, the PC being measured, the PC that is loading, the request
    being measured."""
    run, s = p.fastest_run, p.fastest_state
    if run is None or not s["running"]:
        return {**s, "seconds": None}
    words, a, b, m = s["doing"], p.apply_state, p.bench_state, s["measuring"]
    if s["step"] == 1 and p.check["running"] and p.check["rounds"]:
        words += f": round {p.check['round']} of {p.check['rounds']}"
    elif s["step"] == 2 and m and m["pc"]:
        words += f": {m['pc']}, PC {m['n']} of {m['of']}"
    elif a["running"] and a["step"] in ("worker", "main"):
        words += f": {a['pc'] or pool_check.MAIN}"
    elif s["step"] == 5 and b.get("requests"):
        words += f": request {b['request']} of {b['requests']}"
    return {**s, "doing": words, "seconds": int(time.time() - run.started)}
