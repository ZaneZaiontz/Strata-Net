"""The job of "Test and find the fastest setup": POST /pool/fastest and POST /pool/fastest/cancel.

It runs six fixed steps, the same in the same order every time: 1 test every link that needs it (Pool.run_check over
pairs_to_test({})), then measure the layout that serves (NOW), 2 measure each PC that has no figure yet (a run of the
main PC and that PC, see each), 3 work out the fastest setup (one "best" row of POST /pool/estimate over the ready
PCs, Pool.what_if_rows), 4 load it (pool_apply.apply inside the job's hold), 5 measure it (pool_bench.measure, its row
saved as a benchmark's is), 6 try the two nearest setups (nearest, ranked in step 3) and keep the fastest (won); that
serves only when it is more than 2% faster than the layout step 1 measured, else that layout is put back (tried).
The result is kept in FILE beside the cluster file with one reason per PC (reasons); GET /pool's "fastest" reads it
(saved).  The button never leaves the pool slower than it found it, as far as the benchmark tells.  The same PCs,
the same test results and the same starting layout give the same setup: step 1 looks at every PC afresh and fixes
which are ready for the whole job, step 2 measures them in id order, the planner gets the main PC and then the other
ready PCs sorted by id, and step 3 reads the pool once and gives every estimate it asks that one `now`.

The job holds the pool (Pool.occupy "fastest": an apply, a benchmark, a link test and a members action are refused
meanwhile) and the flag a benchmark sets (pool_bench.flagged: a client gets "try again").  A cancel, or a step that
fails, puts back the layout that served before the job, and the end says so; when that layout does not serve at the
end, the end is "not restored" and says what serves.  GET /pool's "fastest_run" follows the job (shown).

Started while the main PC serves alone, step 2 first gives the pool its first layout (first: an apply from one PC,
which reads the model's facts), and the way back is pool_apply.undone, to the run config and engine from before.
"""
from __future__ import annotations

import contextlib
import json
import threading
import time

import pool_check
import pool_estimate
import pool_members
import stage_node
import stage_tune
from serve import members, pool as pools, pool_apply, pool_bench, pool_copy
from serve.server_parts.engines import gpu_list

NAME = "Fastest setup"
BEFORE = "The layout from before"
NO_RUN = {"running": False, "step": None, "doing": None, "skipped": [], "measuring": None, "trying": None,
          "result": None, "line": None, "setup": None, "measured": None, "at": None}
FILE = "fastest.json"
RECORD = "fastest-run.json"
LAST = "fastest-end.json"
KEEP = 1.02
PROMPT_FIGURES = ("first_token_s", "prompt_4k_s", "prompt_30k_s")
CARD_CODES = {pool_apply.NOT_NVIDIA: "not_nvidia", pool_apply.RELAY_CARDS: "relay_cards",
              pool_apply.AGENT_CARDS: "agent_cards", pool_apply.CHECKPOINT_CARDS: "checkpoint_cards",
              pool_apply.MAIN_KEEPS: "main_keeps"}
SHORTCUT = 4
TRY = "Setup {n} of {of}"
PAIR = "{main} and {pc}"
DOING = {1: "Testing the links", 2: "Measuring each PC", 3: "Working out the fastest setup", 4: "Loading it",
         5: "Measuring it", 6: "Trying the two nearest setups"}
NOW = "Measuring the layout that serves now"
PUTTING_BACK = "Putting back the layout from before"
BAD_FASTEST = "send {}"
FEW = "Two ready PCs are needed: approve a PC and start its agent, then try again."
NO_ROOM = "No ready PC has the RAM for one layer of this model."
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
MORE = {0: " There was no other setup to try.", 1: " There was only one other setup to try.", 2: ""}
NOT_TRIED = " No other setup could be tried. {why}"
CARDS_WON = "The fastest setup serves now, with {pc} on {cards}: {new} against {was} tok/s before."
CARDS_ON = {1: "one graphics card", 2: "two graphics cards"}
NOT_RECORDED = f"Nothing was run: {RECORD} could not be written beside the cluster file."
CUT_OFF = ("A search for the fastest setup was cut off or could not put back what served before it. What serves now "
           "is a layout it tried, not the one from before.")
CARDS_BACK = " Apply {pool} to put the main PC back on the graphics cards it ran on before."
ONE_FROM = f" The layout from before was {{pool}}: its run config is kept as \"main\" in {RECORD} beside the cluster " \
           "file."
STILL = "{pool} is still the fastest: {was} tok/s against {new} for the best one tried."
CLOSE = "{pool} stays: the best one tried was not more than 2% faster ({new} against {was} tok/s)."


class Stop(Exception):
    """The job stops here: its one argument is the reason a step failed, None when the job was cancelled."""


class Down(Exception):
    """An apply of the job ended with nothing serving: its one argument is apply's line."""


def log(msg: str) -> None:
    """A line in the server's log."""
    print(f"[strata] pool fastest: {msg}", flush=True)


def ready(p, g: dict) -> list[str]:
    """The PCs of `g` (Pool.gather's) the job may use: the main PC, then every PC it chooses from (choice) whose agent
    answered at the last look and that is not getting the model (members.getting), sorted by id.  A PC that holds no
    model is one: each apply copies it the layers it gives it (serve/pool_copy.py)."""
    return [g["here"], *sorted(pid for pid in choice(g)[1:] if p.live.get(pid) and not members.getting(p, pid))]


def choice(g: dict) -> list[str]:
    """The PCs the job chooses from: the main PC, then every approved PC that is not out of use (pool.off), by id."""
    return [g["here"], *sorted(pid for pid, _, spec, ok in g["pcs"] if spec is not None and ok and not pools.off(spec))]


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
    (pool_bench.checked; while the main PC serves alone its run config and engine are kept on the run as run.alone
    instead, and the first apply checks the rest) and no ready PC is downloading a model; the job then runs on a
    thread of its own.  Else 404 without pool data, 400 BAD_FASTEST for a body that is not {}, 409 "fastest_refused"
    with FEW for fewer than two ready PCs, the pool's busy answer, "settings_saving" during a Settings save, or the
    refusals of checked, fetching and flagged, or 500 NOT_RECORDED.  Nothing is started or written before the 202 but
    the chain neighbours' certificates Apply's refusals hand out, and last RECORD beside the cluster file: the layout
    from before as "from" (and the one-PC run config as "main"), for cut_off after a server stop; the job removes it
    at its end unless that is "not restored"."""
    g = p.gather()
    if g is None:
        return 404, {"error": {"message": "no pool data"}}
    if req != {}:
        return 400, {"error": {"message": BAD_FASTEST}}
    if len(ready(p, g)) < 2:
        return pool_bench.refused("fastest_refused", FEW)
    token = p.occupy("fastest")
    if token is None:
        return p.busy_answer()
    alone = len(g["serving"]["pcs"]) < 2
    name = pool_apply.ALONE_POOL if alone else next((x["name"] for x in g["pools"] if p.applied(x, g)), BEFORE)
    kept = {"name": name, "pcs": g["serving"]["pcs"], "cuts": [] if alone else g["serving"]["cuts"]}
    before, held = {pid: cards for pid, (cards, _) in (g.get("runs") or {}).items() if pid in kept["pcs"]}, \
        pool_bench.held(g)
    if not p.svc.config_lock.acquire(blocking=False):
        answer = pool_bench.refused("settings_saving", pool_apply.SAVING)
    else:
        try:
            answer = (None if alone else pool_bench.checked(p, g, [{**kept, "cards": held}], local)) or \
                fetching(p, g) or pool_bench.flagged(p, True)
        finally:
            p.svc.config_lock.release()
    if answer:
        p.free(token)
        return answer
    run = pool_bench.Run(token)
    run.before, run.held, run.flipped = before, held, False
    try:
        pool_check.write_results(p.file.parent / RECORD, {"v": 1, "from": {**kept, "cards": run.before},
                                                          "at": int(run.started),
                                                          **({"main": p.written} if alone else {})})
    except OSError as e:
        log(f"{RECORD} cannot be written: {e}")
        pool_bench.released(p, run)
        return 500, {"error": {"message": NOT_RECORDED}}
    run.local = local
    run.alone = (p.written, p.svc.engine.spawn) if alone else None
    p.fastest_run, p.fastest_state = run, {**NO_RUN, "running": True, "step": 1, "doing": DOING[1]}
    threading.Thread(target=job, args=(p, run, kept), daemon=True, name="pool-fastest").start()
    return 202, {"ok": True}


def job(p, run: pool_bench.Run, kept: dict) -> None:
    """The six steps in order, waited for, then the flag cleared and the pool freed (pool_bench.released).  A cancel
    is seen between steps, before each PC of step 2, inside the requests of steps 2, 5 and 6 and in an apply's copy or
    main engine load, which then puts the layout before back; a link test is never cut.  run.serves follows the layout
    that serves.  An apply that ends with nothing serving ends the job "not
    restored", but from one PC, after a layout of the job served, the main PC is still taken back alone (stopped),
    since that needs no other PC, unless an engine start could not be ended (pool_apply.NO_RESTART)."""
    run.serves, run.left = kept, {}
    try:
        try:
            at(p, run, 1)
            tested(p, run)
            p.fastest_state = {**p.fastest_state, "doing": NOW}
            start = benchmarked(p, run, kept["name"], kept, None, False)["measured"]
            at(p, run, 2)
            each(p, run)
            at(p, run, 3)
            found = worked_out(p, run)
            at(p, run, 4)
            loaded(p, run, NAME, found["pick"])
            at(p, run, 5)
            part = benchmarked(p, run, NAME, found["pick"], found["est"], found["own"])
            at(p, run, 6)
            return tried(p, run, found, part["measured"], kept, start)
        except Down as e:
            if not run.alone or run.serves is kept or pool_apply.NO_RESTART in e.args[0]:
                return ended(p, "not restored", FAILED.format(step=p.fastest_state["step"], why=e.args[0])
                             + cards_back(p, kept, run.before if run.flipped else None))
            why = unserved(e.args[0])
        except Stop as e:
            why = e.args[0]
        except Exception as e:
            log(f"the job stopped: {e!r}")
            why = BROKEN
        try:
            stopped(p, run, kept, why)
        except Exception as e:
            log(f"the layout from before could not be put back: {e!r}")
            ended(p, "not restored", BROKEN_BACK.format(pool=kept["name"])
                  + cards_back(p, kept, run.before if run.flipped else None))
    finally:
        if p.fastest_state["result"] != "not restored":
            try:
                (p.file.parent / RECORD).unlink(missing_ok=True)
            except OSError as e:
                log(f"{RECORD} cannot be removed: {e}")
        pool_bench.released(p, run)
        p.fastest_run = None


def unserved(line: str) -> str:
    """Apply's "down" line without what it says to do now that nothing serves, the PCs a worker may still run on
    kept."""
    head, _, tail = line.partition(" Nothing serves now")
    left = pool_apply.LEFT.split("{")[0]
    return head + tail[tail.find(left):] if left in tail else head


def at(p, run: pool_bench.Run, step: int) -> None:
    """Step `step` begun in GET /pool's "fastest_run", or Stop when the job was cancelled."""
    if run.cancel.is_set():
        raise Stop(None)
    p.fastest_state = {**p.fastest_state, "step": step, "doing": DOING[step]}


def tested(p, run: pool_bench.Run) -> None:
    """Step 1: a fresh look at every approved PC (Pool.read_all, the page's look held off), from which the PCs the job
    uses are read once (ready, kept as run.ready; Stop with FEW when fewer than two answer), then every pair of
    approved PCs whose link was never tested or needs a new test tested (Pool.run_check over pairs_to_test({})), GET
    /pool's "check" following it; Stop when the check itself stopped."""
    with pool_bench.alone(p):
        g = p.gather()
        p.read_all({**g, "pcs": [x for x in g["pcs"] if x[2] is not None and x[3]]})
        run.ready = ready(p, g)
    if len(run.ready) < 2:
        raise Stop(FEW)
    wanted = p.pairs_to_test({}, g)
    if wanted:
        p.check = {**pools.NO_CHECK, "running": True, "pairs": len(wanted)}
        p.run_check(g, wanted)
        if p.check["error"]:
            raise Stop(CHECK_STOPPED.format(error=p.check["error"]))


def each(p, run: pool_bench.Run) -> None:
    """Step 2: what the server served so far gathered (pool_bench.collected), then each ready PC (run.ready, in id
    order) without a figure as a worker, its own or one of a PC with its GPU (Pool.measured with Pool.twins), whose RAM
    holds a layer, run with the main PC alone: loaded with the layers `given` gives it, benchmarked and what it
    measured gathered (benchmarked, its row named as the step, since a row keeps no PC's name).  A PC the main PC
    cannot hold the rest for (paired) gets no run and is left out of the job as "too_small" (run.left), and one whose
    run fails is left out as "no_figure", its line in the log; the job goes on with the others.  "measuring" in GET
    /pool's "fastest_run" names the PC being measured ("pc"), its place ("n" of "of") and how many PCs get no run
    ("skipped": they have a figure, hold no layer, which the planner then says, or are too small).  Stop when the job
    was cancelled, or with the reason no figure can be gathered (Pool.blocked).  While the main PC serves alone, the
    pool gets its first layout before anything is gathered (first)."""
    if run.alone:
        first(p, run)
    pool_bench.collected(p)
    g, now = p.gather(), int(time.time())
    pcs, names = run.ready, {pid: name for pid, name, _, _ in g["pcs"]}
    with pool_bench.alone(p):
        if p.blocked:
            raise Stop(p.blocked + ".")
        figs = p.measured({"pcs": pcs, "cuts": None}, now, p.current(g), names, p.twins(g)).get("pcs", {})
    layers = p.facts["layers"]
    todo = [pid for pid in pcs[1:] if pid not in figs and given(p, g, pid, layers)]
    run.left = {pid: "too_small" for pid in todo if not paired(p, g, pid, layers)}
    todo = [pid for pid in todo if pid not in run.left]
    state = {"pc": None, "n": 0, "of": len(todo), "skipped": len(pcs) - 1 - len(todo)}
    for n, pid in enumerate(todo, 1):
        if run.cancel.is_set():
            raise Stop(None)
        p.fastest_state = {**p.fastest_state, "measuring": {**state, "pc": names[pid], "n": n}}
        name, pair = PAIR.format(main=pool_check.MAIN, pc=names[pid]), {"pcs": [g["here"], pid],
                                                                         "cuts": [layers - given(p, g, pid, layers)]}
        try:
            loaded(p, run, name, pair)
            benchmarked(p, run, DOING[2], pair, None, False)
        except Stop as e:
            if e.args[0] is None:
                raise
            log(f"{names[pid]} is left out, its run failed: {e.args[0]}")
            run.left[pid] = "no_figure"
    p.fastest_state = {**p.fastest_state, "measuring": {**state, "n": len(todo)}}


def first(p, run: pool_bench.Run) -> None:
    """The pool's first layout while the main PC serves alone: the main PC and the first ready PC by id whose RAM
    holds a layer (Stop with NO_ROOM when none does), which gets the layers step 2 gives it (given; the layers counted
    from the model's own file, as stage_tune.prepare checks a cut), loaded as step 2's run of that PC is named.  Apply
    reads the model's facts first (pool_apply.probe), so the steps after it find them, and the engine then runs with
    its timing lines.  When the apply was refused and the facts read meanwhile give that PC fewer layers (half did not
    fit its RAM), it is loaded once more with those."""
    g = p.gather()
    n, names = stage_tune.model_layers(str(p.model_file() or ""))[0], {pid: name for pid, name, _, _ in g["pcs"]}
    pc = next((pid for pid in run.ready[1:] if given(p, g, pid, n)), None)
    if pc is None:
        raise Stop(NO_ROOM)
    name, layers, pcs = PAIR.format(main=pool_check.MAIN, pc=names[pc]), given(p, g, pc, n), [g["here"], pc]
    try:
        loaded(p, run, name, {"pcs": pcs, "cuts": [n - layers]})
    except Stop:
        again = given(p, g, pc, n)
        if again in (layers, 0):
            raise
        loaded(p, run, name, {"pcs": pcs, "cuts": [n - again]})


def given(p, g: dict, pid: str, n: int) -> int:
    """How many of the model's `n` layers step 2's run of the main PC and `pid`, and the first layout, give `pid`: as
    many as its RAM holds (pool.room, the rule of apply's fit check), but at most half, or what the main PC's room
    (main_room) leaves when that is more; the main PC keeps the rest.  Half while that room is not known (no RAM
    figure, or no experts' sizes in the facts or the model file's headers).  Apply's checks still decide."""
    spec = next(s for q, _, s, _ in g["pcs"] if q == pid)
    held = pools.room((g["results"]["pcs"].get(pid) or {}).get("info") or {}, spec, *p.room_facts(), True)
    main = main_room(p, g)
    return n // 2 if held is None else min(held, max(n // 2, 0 if main is None else n - main))


def main_room(p, g: dict) -> int | None:
    """The main PC's room (pool.room by its facts now, else its saved ones), None while it is not known."""
    info = p.live.get(g["here"]) or (g["results"]["pcs"].get(g["here"]) or {}).get("info") or {}
    return pools.room(info, g.get("main"), *p.room_facts(), False)


def paired(p, g: dict, pid: str, n: int) -> bool:
    """Whether a run of the main PC and `pid` alone fits: the main PC's room holds what `given` leaves it."""
    main = main_room(p, g)
    return main is None or n - given(p, g, pid, n) <= main


def loaded(p, run: pool_bench.Run, name: str, layout: dict) -> None:
    """`layout` applied as `name` inside the job's hold (pool_apply.apply), run.serves following what serves; Down
    when nothing serves after it, Stop with apply's line when it was refused or the layout before serves again (the
    main PC alone, after a first layout), or Stop(None) when the job was cancelled while it copied layers or loaded
    (the layout before serves again then)."""
    cards = {**(pool_bench.mine(run, layout) or {}),
             **{pid: c for pid, c in run.before.items() if pid in layout["pcs"] and run.flipped},
             **(layout.get("cards") or {})}
    result, line = pool_apply.apply(p, name, layout["pcs"], layout["cuts"], inside=run.token, own=True,
                                    local=run.local, cards=cards or None)
    if result == "down":
        raise Down(line)
    if result in ("unchanged", "back") and run.cancel.is_set():
        raise Stop(None)
    if result != "applied" and line != pool_apply.SERVES:
        raise Stop(line.replace(pool_apply.OLD_SERVES, "").replace(pool_apply.ALONE_SERVES, ""))
    if result == "applied":
        run.serves = {"name": name, **layout}
        run.flipped = run.flipped or bool(layout.get("cards"))


def worked_out(p, run: pool_bench.Run) -> dict:
    """Step 3: what the server served so far gathered (pool_bench.collected), the pool read once, then one "best" row
    over the PCs step 1 found ready (run.ready) and one call for the rows of nearest around its pick, both estimated
    with one `now`, holding the pool's look and p.estimating as a comparison's estimates do.  Returns {"pick": the
    planner's pick {"pcs", "cuts"}, "est": its estimate, "own": whether that rests on the pick's own lines
    (pool_bench.own_lines), "near": the two rows of nearest whose estimates give the most prose tok/s (the planner's
    figure; a row that is not ok is left out, a tie keeps nearest's order) as (layout, estimate, own), and what reasons
    reads: "choice" (choice), "ready" (the ready PCs step 2 did not leave out), "left" (run.left), "rows" (each ready
    PC outside the pick: the estimate of its row of nearest), "rooms" (theirs and the left out ones', pool.room's),
    "speeds" (each tested pair: its slower way in Mbit/s, None without both), "layers" (the model's), "flips" and
    "cards_now" (flips') and "here" (this PC's id)}.  Stop with the planner's reason when it gives no setup."""
    pool_bench.collected(p)
    g, now, pcs = p.gather(), int(time.time()), [pid for pid in run.ready if pid not in run.left]
    with pool_bench.alone(p), p.estimating:
        status, body = p.what_if_rows(g, {}, [], [{"pcs": pcs, "cuts": None, "path": "chain"}], now=now)
        est = body["estimates"][0] if status == 200 else None
        if not est or not est["ok"]:
            raise Stop(NO_SETUP.format(why=est["why"] if est else body["error"]["message"]))
        pick, listed = est["layout"], nearest(est["layout"], pcs)
        status, body = p.what_if_rows(g, {}, [], [{**x, "path": "chain"} for x in listed], now=now) if listed \
            else (200, {"estimates": []})
    if status != 200:
        raise Stop(NO_SETUP.format(why=body["error"]["message"]))
    rows = body["estimates"]
    order = sorted((i for i, r in enumerate(rows) if r["ok"]), key=lambda i: -rows[i]["prose_tok_s"][0])
    outside = {x["pcs"][-1]: r for x, r in zip(listed, rows) if x["pcs"][-1] not in pick["pcs"]}
    flipped, now, skipped = flips(p, g, pick, run.held)
    return {"pick": pick, "est": est, "own": pool_bench.own_lines(p, g, pick),
            "near": [(listed[i], rows[i], pool_bench.own_lines(p, g, listed[i])) for i in order[:2]],
            "flips": flipped, "cards_now": now, "skipped": skipped, "here": g["here"],
            "names": {pid: name for pid, name, _, _ in g["pcs"]},
            "choice": choice(g), "left": run.left,
            "ready": pcs, "rows": outside, "speeds": pool_copy.speeds(p, g), "layers": p.facts.get("layers"),
            "rooms": {pid: pools.room((g["results"]["pcs"].get(pid) or {}).get("info") or {},
                                      g.get("main") if spec is None else spec, p.facts, p.node_facts, True)
                      for pid, _, spec, _ in g["pcs"]
                      if pid in outside or pid in run.left}}


def flips(p, g: dict, pick: dict, held: dict | None = None) -> tuple[list[dict], dict, dict]:
    """The pick with one PC's cards flipped, one setup for each PC of it that may use two cards: two usable cards
    (pool_apply.usable) that can share its layers (pool_apply.several, so not a relay, an agent that takes "split",
    and for a member no conversation checkpoints on the main; for the main PC nothing its engine turns off on two
    cards, pool_apply.main_keeps), its cards picked by no one or by this test ("cards_by" absent or "fastest"); on two
    cards now it is tried on the larger alone, on one card on its two largest.  A PC whose default is not applied yet
    runs the pick on what it ran before (`held`, run.held), so its default is its trial.  Nothing for a pick of one
    PC, which runs on one card whatever is picked.  Returns those setups, the cards each of those PCs runs in the pick,
    and for a PC kept from two cards {"code": its CARD_CODES name, "line": its line}, by id."""
    (_, args, env, _), out, now, skipped = p.spawn(), [], {}, {}
    if len(pick["pcs"]) < 2:
        return out, now, skipped
    names, asked, keeps = {pid: name for pid, name, _, _ in g["pcs"]}, pools.checkpoints(args), \
        pool_apply.main_keeps(p, args, env)
    for i, pid in enumerate(pick["pcs"]):
        spec = next((g.get("main") if s is None else s for q, _, s, _ in g["pcs"] if q == pid), None) or {}
        info = p.live.get(pid) or (g["results"]["pcs"].get(pid) or {}).get("info") or {}
        two = pool_apply.usable(info)
        if len(two) < 2 or spec.get("cards_by") not in (None, "fastest"):
            continue
        line = pool_apply.several(info, two, pid != g["here"], i + 1 < len(pick["pcs"]), asked) or \
            (pool_apply.MAIN_KEEPS if pid == g["here"] and keeps else None)
        if line:
            skipped[pid] = {"code": CARD_CODES[line], "line": line.format(pc=names.get(pid, pid), what=keeps)}
            continue
        now[pid] = (held or {}).get(pid) or pools.cards_in_use(info, spec)
        larger = stage_node.served_gpus(info["gpus"], now[pid])[-1:]
        out.append({**pick, "cards": {pid: larger if len(now[pid]) > 1 else two}})
    return out, now, skipped


def nearest(pick: dict, pcs: list[str]) -> list[dict]:
    """The fixed list of setups near the planner's `pick` among the ready PCs `pcs`: the pick without its last PC
    (that cut dropped; only when two PCs stay), then the pick with each ready PC outside it in place of its last PC,
    at the same cuts, sorted by id.  The same for `pcs` in any order."""
    head, cuts = pick["pcs"][:-1], pick["cuts"]
    shorter = [{"pcs": head, "cuts": cuts[:-1]}] if len(head) > 1 else []
    return shorter + [{"pcs": [*head, pid], "cuts": cuts} for pid in sorted(pcs) if pid not in pick["pcs"]]


def tried(p, run: pool_bench.Run, found: dict, measured: dict, kept: dict, start: dict) -> None:
    """Step 6 and the job's end: each setup of found["near"] (worked_out's), then of found["flips"] (the pick with a
    PC's cards flipped, flips), loaded and benchmarked as steps 4 and 5 do, "trying" in GET /pool's "fastest_run"
    naming it ("n" of "of", the pick being 1); then the best of them (won) against the layout from before, `kept`, as
    step 1 measured it (`start`): the best wins only when it is more than KEEP (2%) faster, and is then loaded as NAME
    unless it serves already (a cancel meanwhile is still seen); a winner with "cards" then has them written on those
    PCs with "cards_by": "fastest" (pool_members.set_cards), and the end line is done's.  A card trial that Apply
    refuses is skipped, its line in the reasons.  After a trial ran, every layout loaded, the layout from before too,
    carries the cards each PC ran before the job (run.before), so a trial's "gpu" never stays in the run config; a PC
    whose default is not applied yet carries them in every load (run.held), so the test never ends on cards it did not
    start.  Else `kept` is put back (back_to) and the end says so with both prose figures, STILL or
    CLOSE.  The result is kept in FILE (keep) with "before" (`kept` and its prose) and "end": "new", "before_faster" or
    "before_within_2pct".  `measured` is what step 5 measured of the pick."""
    pick, trials = found["pick"], found["near"] + [(x, None, False) for x in found.get("flips", [])]
    of = len(trials) + 1
    setups, figures = [{"pcs": pick["pcs"], "cuts": pick["cuts"], "prose_tok_s": measured["prose_tok_s"]}], [measured]
    found["refused"] = {}
    for n, (layout, est, own) in enumerate(trials, 2):
        p.fastest_state = {**p.fastest_state, "trying": {"n": n, "of": of}}
        try:
            loaded(p, run, TRY.format(n=n, of=of), layout)
        except Stop as e:
            if e.args[0] is None or not layout.get("cards"):
                raise
            found["refused"].update(dict.fromkeys(layout["cards"], e.args[0]))
            continue
        got = benchmarked(p, run, TRY.format(n=n, of=of), layout, est, own)["measured"]
        setups.append({**layout, "prose_tok_s": got["prose_tok_s"]})
        figures.append(got)
    best = won(setups)
    before = {"pcs": kept["pcs"], "cuts": kept["cuts"], "prose_tok_s": start["prose_tok_s"]}
    result = {"v": 1, "at": int(time.time()), "pcs": found["choice"],
              "search": "shortcut" if len(found["ready"]) >= SHORTCUT else "every", "tried": setups, "before": before}
    new, was = setups[best]["prose_tok_s"] or 0, start["prose_tok_s"] or 0
    if new > was * KEEP:
        keys = ("pcs", "cuts", "cards")
        setup = {k: setups[best][k] for k in keys if k in setups[best]}
        if {k: run.serves.get(k) for k in keys} != {k: setup.get(k) for k in keys}:
            loaded(p, run, NAME, setup)
        if run.cancel.is_set():
            raise Stop(None)
        for pid, cards in (setup.get("cards") or {}).items():
            pool_members.set_cards(p.file, None if pid == found["here"] else pid, cards, "fastest")
        keep(p, {**result, "end": "new", "setup": {**setup, "path": "chain"}, "measured": figures[best],
                 "reasons": reasons(found, setups, best, figures=figures)})
        return ended(p, "ok", done(found, setups, best, f"{new:.1f}", f"{was:.1f}"), setup, figures[best])
    line = (STILL if was >= new else CLOSE).format(pool=kept["name"], was=f"{was:.1f}", new=f"{new:.1f}")
    ok, said = back_to(p, run, kept)
    if not ok:
        return ended(p, "not restored", line + said + cards_back(p, kept, run.before if run.flipped else None))
    setup = {"pcs": kept["pcs"], "cuts": kept["cuts"]}
    keep(p, {**result, "end": "before_faster" if was >= new else "before_within_2pct",
             "setup": {**setup, "path": "chain"}, "measured": start,
             "reasons": reasons(found, setups, 0, before, figures)})
    ended(p, "ok", line, setup, start)


def done(found: dict, setups: list[dict], best: int, new: str, was: str) -> str:
    """The end line when the setup at `best` of those step 6 measured (`setups`, the pick first) wins against the
    layout from before: a card trial says which PC runs on how many cards with both prose figures (CARDS_WON), else
    DONE says how many other setups ran (MORE), or, when none ran, why Apply refused each card trial (NOT_TRIED,
    found's "refused"; NOT_NVIDIA, the one card line of several() a trial can still meet, cut before its advice)."""
    cards = setups[best].get("cards")
    if cards:
        pid, on = next(iter(cards.items()))
        return CARDS_WON.format(pc=found["names"].get(pid, pid), cards=CARDS_ON[len(on)], new=new, was=was)
    advice = ": " + pool_apply.NOT_NVIDIA.partition(": ")[2]
    why = [x[:-len(advice)] + "." if x.endswith(advice) else x for x in found["refused"].values()]
    if len(setups) == 1 and why:
        return DONE + NOT_TRIED.format(why=" ".join(why))
    return DONE + MORE[min(len(setups) - 1, 2)]


def won(setups: list[dict]) -> int:
    """The place in `setups` (the planner's pick first, each with its measured "prose_tok_s") of the winner: the
    highest measured prose wins, the first of a tie, unless it is within KEEP (2%) of the pick, which then stays."""
    prose = [s["prose_tok_s"] or 0 for s in setups]
    best = prose.index(max(prose))
    return best if prose[best] > prose[0] * KEEP else 0


def reasons(found: dict, setups: list[dict], best: int, before: dict | None = None,
            figures: list[dict] | None = None) -> dict:
    """One reason per PC of found["choice"] (worked_out's), {"code", "figure", "pc"}, from what step 3 read and what
    step 6 measured (`setups`, the winner at `best`).  When the layout from before stays, `before` (its "pcs", "cuts"
    and measured "prose_tok_s") is the winner, and the setups are weighed against it as against the pick.  "pc" names
    another PC for "won" only, else None.  In the setup: "head" (the main PC, first; figure: the layers it holds),
    "before" (it serves in the layout from before, which stayed; figure: that layout's measured prose tok/s), "won"
    (its setup won step 6 against the pick, whose last PC "pc" it replaced; figure: its setup's measured prose tok/s),
    "fastest_link" (its link with the PC before it is the fastest of that PC's links to the ready PCs not placed yet,
    two at least; figure: that link's slower way in Mbit/s), else "picked" (where the planner put it; figure: the
    setup's measured prose tok/s).  Left out: "within_2pct" (a setup with it measured faster than the pick, or than
    the layout from before when that stayed, but within 2%, so that one stays; figure: its measured prose tok/s),
    "measured_slower" (a setup with it measured slower in step 6; figure: the same), "estimated_slower" (the setup
    with it was estimated below the ones tried; figure: its estimated prose tok/s), "does_not_fit" (the planner said
    the setup with it does not fit; figure: its room, pool.room's), "too_small" (step 2 could not measure it alone with
    the main PC, whose room cannot hold the rest; figure: its room), "no_figure" (the setup with it has no estimate: a
    figure or a link test is missing, or its run in step 2 failed; no figure), "not_answering" (approved, but its agent
    did not answer at step 1's look; no figure).  A PC that a setup of step 6 tried on other cards (flips) also gets
    "cards": {"tried": [its cards in the pick, the other cards], "prose": [the pick's measured prose tok/s, that
    setup's], "kept": the cards it serves on now}, with "first_token_s", "prompt_4k_s" and "prompt_30k_s" in the same
    order from `figures` (each setup's measured figures); one whose trial Apply refused gets {"tried", "code":
    "apply_refused", "refused": its line}, and one several() kept from two cards {"code", "skipped": its line}
    (found's "refused" and "skipped"; the codes are for the page, the lines for the log)."""
    tried, first = list(zip(setups, figures or [{}] * len(setups))), setups[0]["prose_tok_s"]
    if before:
        setups, best = [before, *setups], 0
    setup, prose = setups[best], [s["prose_tok_s"] or 0 for s in setups]
    pick, out = setups[0]["pcs"], {}
    for pid in found["choice"]:
        code, figure, other = "not_answering", None, None
        if pid in setup["pcs"]:
            i = setup["pcs"].index(pid)
            links = {q: found["speeds"].get(frozenset((setup["pcs"][i - 1], q)))
                     for q in found["ready"] if i and q not in setup["pcs"][:i]}
            if not i:
                code, figure = "head", (setup["cuts"] or [found["layers"]])[0]
            elif before:
                code, figure = "before", setup["prose_tok_s"]
            elif pid not in pick:
                code, figure, other = "won", setup["prose_tok_s"], pick[-1]
            elif len(links) > 1 and pools.number(links[pid]) and \
                    all(not pools.number(v) or v <= links[pid] for v in links.values()):
                code, figure = "fastest_link", links[pid]
            else:
                code, figure = "picked", setup["prose_tok_s"]
        elif pid in found.get("left", {}):
            code = found["left"][pid]
            figure = found["rooms"].get(pid) if code == "too_small" else None
        elif pid in found["ready"]:
            t, est = next((k for k, s in enumerate(setups) if pid in s["pcs"]), None), found["rows"].get(pid)
            if t is not None:
                code = "within_2pct" if best == 0 and prose[t] > prose[0] else "measured_slower"
                figure = setups[t]["prose_tok_s"]
            elif est and est["ok"]:
                code, figure = "estimated_slower", est["prose_tok_s"][0]
            elif est and pool_estimate.unfit({"estimate": est}):
                code, figure = "does_not_fit", found["rooms"].get(pid)
            else:
                code = "no_figure"
        out[pid] = {"code": code, "figure": figure, "pc": other}
    for s, fig in tried:
        for pid, cards in (s.get("cards") or {}).items():
            was = found["cards_now"][pid]
            out[pid]["cards"] = {"tried": [was, cards], "prose": [first, s["prose_tok_s"]],
                                 "kept": (setup.get("cards") or {}).get(pid, was),
                                 **{k: [tried[0][1].get(k), fig.get(k)] for k in PROMPT_FIGURES if fig}}
    for pid, line in (found.get("refused") or {}).items():
        out[pid]["cards"] = {"tried": [found["cards_now"][pid], next(
            x["cards"][pid] for x in found["flips"] if pid in x["cards"])], "code": "apply_refused", "refused": line}
    for pid, why in (found.get("skipped") or {}).items():
        out[pid]["cards"] = {"code": why["code"], "skipped": why["line"]}
    return out


def keep(p, result: dict) -> None:
    """`result` written as FILE beside the cluster file, whole; a write that fails is said in the log and removes the
    file of the run before, so GET /pool never shows that as this run's."""
    path = p.file.parent / FILE
    try:
        pool_check.write_results(path, result)
    except OSError as e:
        log(f"{FILE} cannot be written: {e}")
        with contextlib.suppress(OSError):
            pool_apply.unlinked(path)


def saved(p) -> dict | None:
    """GET /pool's "fastest": FILE as keep wrote it, or None when it is missing or of another version or shape (its
    PCs and setup text ids, its cuts one fewer whole numbers, its "cards" when it has them whole numbers by a PC of
    it, "at" a whole number, "measured" and "reasons" objects, "tried" a list)."""
    try:
        x = json.loads((p.file.parent / FILE).read_text(encoding="utf-8"))
        s = x["setup"]
        if x["v"] == 1 and type(x["at"]) is int and pools.kept(x["pcs"], str) == x["pcs"] \
                and pools.kept(s["pcs"], str) == s["pcs"] and pools.kept(s["cuts"], int) == s["cuts"] \
                and len(s["cuts"]) == len(s["pcs"]) - 1 and s["path"] == "chain" \
                and all(k in s["pcs"] and pools.kept(v, int) == v for k, v in (s.get("cards") or {}).items()) \
                and all(isinstance(x[k], t) for k, t in (("measured", dict), ("reasons", dict), ("tried", list))):
            return x
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    return None


def benchmarked(p, run: pool_bench.Run, name: str, pick: dict, est: dict | None, own: bool) -> dict:
    """The layout `pick`, which serves now, benchmarked (pool_bench.measure, GET /pool's "bench" given back as it was
    after), what it measured gathered (pool_bench.collected) and its row saved as `name` (pool_bench.made, save).
    Returns measure's part; Stop when the job was cancelled or the benchmark did not end "ok", with its line."""
    g, before = p.gather(), p.bench_state
    near = pool_bench.links(p, g, pick["pcs"])
    p.bench_state = {**before, "request": 0, "requests": 0}
    try:
        part = pool_bench.measure(p, run, pool_bench.long_ok(p, near, g["here"]))
    finally:
        p.bench_state = before
    pool_bench.collected(p)
    pool_bench.save(p, pool_bench.made(p, g, name, pick, est, own, int(run.started), part, near))
    if part["result"] != "ok":
        raise Stop(None if part["result"] == "cancelled" else part["line"])
    return part


def stopped(p, run: pool_bench.Run, kept: dict, why: str | None = None) -> None:
    """The end of a job that was cancelled (`why` None) or whose step failed for `why`: the layout from before, `kept`,
    applied again when run.serves is another (the main PC alone through pool_apply.undone, which says so itself when
    it serves again), and the end says what serves.  It is "not restored" when that does not end with `kept`
    serving."""
    step = p.fastest_state["step"]
    result, said = ("cancelled", CANCELLED.format(step=step)) if why is None else \
        ("failed", FAILED.format(step=step, why=why))
    ok, now = back_to(p, run, kept)
    ended(p, result if ok else "not restored",
          said + now + ("" if ok else cards_back(p, kept, run.before if run.flipped else None)))


def back_to(p, run: pool_bench.Run, kept: dict) -> tuple[bool, str]:
    """The layout from before, `kept`, applied again when run.serves is another (the main PC alone through
    pool_apply.undone, which says so itself when it serves again), a PC whose default is pending on what it ran
    (run.held) and, after a card trial, each PC on what it ran (run.before): whether `kept` serves then, and the words,
    after a sentence, that say what serves (AS_BEFORE, undone's line, apply's line when nothing serves, or
    NOT_BACK)."""
    serves = run.serves
    if serves is not kept:
        p.fastest_state = {**p.fastest_state, "doing": PUTTING_BACK}
        got, line = pool_apply.undone(p, *run.alone) if run.alone else pool_apply.apply(
            p, kept["name"], kept["pcs"], kept["cuts"], inside=run.token, own=True, local=run.local,
            cards={**(pool_bench.mine(run, kept) or {}), **(run.before if run.flipped else {})} or None)
        if got == "down" or got == "back" and run.alone:
            return got == "back", f" {line}"
        if got != "applied" and line != pool_apply.SERVES:
            return False, NOT_BACK.format(pool=kept["name"], line=line.replace(pool_apply.OLD_SERVES, ""),
                                          now=serves["name"])
    return True, AS_BEFORE.format(pool=kept["name"])


def ended(p, result: str, line: str, setup: dict | None = None, measured: dict | None = None) -> None:
    """The job's end in GET /pool's "fastest_run" and the server's log; the step it ended in stays.  Its result, line
    and time are kept in LAST beside the cluster file too, so the next start shows them (cut_off)."""
    p.fastest_state = {**p.fastest_state, "running": False, "doing": None, "result": result, "line": line,
                       "setup": setup, "measured": measured, "at": int(time.time())}
    log(line)
    try:
        pool_check.write_results(p.file.parent / LAST, {k: p.fastest_state[k] for k in ("result", "line", "at")})
    except OSError as e:
        log(f"{LAST} cannot be written: {e}")


def cut_off(p) -> dict:
    """GET /pool's "fastest_run" at the server's start: a RECORD beside the cluster file means a run was cut off when
    the server stopped, or ended "not restored", so a layout it tried may serve; its line says so (CUT_OFF) and names
    the layout from before (pool_bench.left_from; ONE_FROM for the main PC alone, whose run config the record keeps),
    as one line of the log does, and "from" gives that layout's "pcs" and "cuts" (None when the record cannot be
    read), so the page can offer it as a draft.  Nothing is applied; when the record names the main PC's cards from
    before and its run config runs others (pool.engine_cards; one that names none runs the card it ran before), those
    cards become its pick (cards_back), so the page marks it and an Apply of that layout puts them back.  When the
    layout from before serves, nothing is said and the record is removed; the last run's result, line and time (LAST)
    are shown then, when there are any."""
    path = p.file.parent / RECORD
    words = pool_bench.left_from(p, path, ONE_FROM)
    if words is None:
        try:
            last = json.loads((p.file.parent / LAST).read_text(encoding="utf-8"))
            if isinstance(last["result"], str) and isinstance(last["line"], str) and type(last["at"]) is int:
                return {**NO_RUN, "result": last["result"], "line": last["line"], "at": last["at"]}
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return dict(NO_RUN)
    try:
        was = json.loads(path.read_text(encoding="utf-8"))["from"]
        layout = {"pcs": was["pcs"], "cuts": was["cuts"]}
        mine = (was.get("cards") or {}).get(was["pcs"][0])
        now = pools.engine_cards(gpu_list(p.config), p.config.get("args") or [], p.config)
        words += cards_back(p, was, was.get("cards") if mine and now and set(mine) != set(now) else None)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        layout = None
    log(f"{RECORD} was left by a run: {CUT_OFF + words}")
    return {**NO_RUN, "result": "cut off", "line": CUT_OFF + words, "at": int(time.time()), "from": layout}


def cards_back(p, kept: dict, before: dict | None) -> str:
    """For a job that may leave the main PC on a card trial's cards: the main PC's cards from `before` (each PC's
    cards before the job) written as its pick ("cards_by": "fastest", pool_members.set_cards), unless the owner
    picked its cards, so GET /pool marks it and an Apply of `kept`, the layout from before, puts them back; with the
    words that say so (CARDS_BACK).  "" without `before` or the main PC's cards in it."""
    main = (before or {}).get(kept["pcs"][0])
    block = json.loads(p.file.read_text(encoding="utf-8")).get("main") if main else None
    if not main or isinstance(block, dict) and block.get("cards_by") == "owner":
        return ""
    pool_members.set_cards(p.file, None, main, "fastest")
    return CARDS_BACK.format(pool=kept["name"])


def cancel(p) -> tuple[int, dict]:
    """POST /pool/fastest/cancel: the request step 5 runs is cancelled at once, and so is a copy or a load of the main
    engine, which puts the layout before back; a link test and the rest of an apply are never cut (the job stops after
    them).  200 {"ok": true}, or 409 "fastest_idle" when no job runs."""
    run = p.fastest_run
    if run is None:
        return pool_bench.refused("fastest_idle", IDLE)
    run.cancel.set()
    if run.request is not None:
        run.request.set()
    return 200, {"ok": True}


def shown(p) -> dict:
    """GET /pool's "fastest_run": the job's state, and while it runs the seconds since it started and its words with
    what the step does now: the round of the link test, the PC being measured, the setup being tried, the model's
    facts being read (a first layout's), the PC that is loading, the request being measured; layers being copied to a
    PC before any of those."""
    run, s = p.fastest_run, p.fastest_state
    if run is None or not s["running"]:
        return {**s, "seconds": None}
    words, a, b, m, t = s["doing"], p.apply_state, p.bench_state, s["measuring"], s["trying"]
    c = next((c for c in p.copies.values() if c.get("state") == "copying"), None)
    if a["running"] and a["step"] == "copying" and c:
        words += ": copying layers {} to {} to {}".format(*c["layers"], a["pc"])
    elif s["step"] == 1 and p.check["running"] and p.check["rounds"]:
        words += f": round {p.check['round']} of {p.check['rounds']}"
    elif s["step"] == 2 and m and m["pc"]:
        words += f": {m['pc']}, PC {m['n']} of {m['of']}"
    elif s["step"] == 6 and t:
        words += f": setup {t['n']} of {t['of']}"
    elif a["running"] and a["step"] == "facts":
        words += ": reading the model's facts"
    elif a["running"] and a["step"] in ("worker", "main"):
        words += f": {a['pc'] or pool_check.MAIN}"
    elif b.get("requests"):
        words += f": request {b['request']} of {b['requests']}"
    return {**s, "doing": words, "seconds": int(time.time() - run.started)}
