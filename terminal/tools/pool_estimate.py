"""The facts for the split planner (`strata --plan-split`, engine/src/net/stage_split.cpp) and the call that asks it.

`stage_tune.py plan` gathers the facts from a cluster.json and its agents and asks the planner with these, and
estimate() and verdicts() turn the pool check's results (check.json, tools/pool_check.py) into an estimate and a
verdict per PC (design 5.5 and 5.11).  The planner is the one copy of the math: nothing here prices a window or a
prompt itself.

REFERENCE_COUNTS are the tokens and rows per decode window counted on the relay night of 2026-11-24 (setting c, bf16
rows and chunks of 736, on the LAN), used before a pool has served a request.  NOT_DRAFTED are the counts of a
window without drafts, used instead for a model without a pack until its own are measured.  REQUESTS are the prompts of
the three reference requests: a chat turn with its conversation cached, and the bench's "4K" and "30K" prompts at their
real sizes.  FAMILY_REQUESTS has them for a model family (its file's general.architecture) whose tokenizer counts the
same texts differently; the chat turn there is the bench's short questions.  RELAYED_DECODE and RELAYED_PROMPT are how
far the measured relay rows ran from the planner (design 5.11).
SHORT_WINDOW is the rows of the windows a main reads a short prompt in instead of a chunk.  PROMPT_FIXED_S is what a
request costs besides its prompt's chunks, which the planner does not price: the intercept of the short prompts of one
two-PC pool, taken as the same for every pool.  It goes on the 4K and 30K prompt figures, not on the first token.
PROMPT_CHUNK is the chunk a pool reads prompts in when the main's --prefill is not a number (stage_tune.prepare).
TRUST is how many layers fewer than it was measured with a search may give the main (the planner's own kTrust).
"""
from __future__ import annotations

import sys
if sys.platform == "win32":
    sys.modules["_wmi"] = None

import collections
import itertools
import json
import math
import os
import re
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import pool_check
import stage_node

REFERENCE_COUNTS = {"prose": {"window_tokens": 1.846, "window_rows": 2.319},
                    "code": {"window_tokens": 3.750, "window_rows": 4.779}}
NOT_DRAFTED = {"window_tokens": 1, "window_rows": 1}
REQUESTS = {"chat": 50, "4k": 3804, "30k": 30137}
FAMILY_REQUESTS = {"nemochonk": {"chat": 33, "4k": 2766, "30k": 21512}}
ANSWER_TOKENS = 300
RUNS = (("prose", REQUESTS["chat"]), ("prose", REQUESTS["4k"]), ("prose", REQUESTS["30k"]), ("code", REQUESTS["4k"]))
RELAYED_DECODE = 1.50
RELAYED_PROMPT = (0.95, 1.35)
SHORT_WINDOW = 6
PROMPT_FIXED_S = 0.115
PROMPT_CHUNK = 2048
PROMPT_FIGURES = ("first_token_s", "prompt_4k_s", "prompt_30k_s")
FIGURES = ("prose_tok_s", "code_tok_s", *PROMPT_FIGURES)
PURPOSES = {"balanced": [(p, t) for t in ("prose_tok_s", "code_tok_s")
                         for p in ("first_token_s", "prompt_4k_s", "prompt_30k_s")],
            "chat": [("first_token_s", "prose_tok_s")],
            "code": [(p, "code_tok_s") for p in ("first_token_s", "prompt_4k_s", "prompt_30k_s")],
            "long prompts": [(p, t) for t in ("prose_tok_s", "code_tok_s") for p in ("prompt_4k_s", "prompt_30k_s")]}
MARGIN = 1.10
PLANNER_TIMEOUT_S = 60
FAILED = "the planner failed"
BAD_CUTS = "cuts do not match the PCs"
TWICE = "a PC is in the layout twice"
NOT_FIT = ("needs test", FAILED, BAD_CUTS, TWICE)
UNTESTED_LAYOUT = "three or more PCs"
TRUST = 3
NEAR_CUT = "near cut"
NODE_KEYS = ("vram_room", "ram_room", "kv_host_layer", "pf_layer_ms", "pf_layer_chunk_ms")
SIZE_KEYS = {"session_base_bytes", "session_layer_bytes", "kv_host_layer", "vram_keep_main_mib", "vram_keep_node_mib"}
NO_PACK_KEYS = {"layers", "experts", "slot_bytes", "layer_arena_bytes", "row_bytes", "prompt_row_bytes", "drafter_rows"}
CACHE_KEY = "cache_token_bytes"
KEEP_KEY = "vram_keep_main_mib"


def per_layer(value, n) -> list[int] | None:
    """A per-layer model fact as the planner reads it: one whole number for every one of the `n` layers, or `n` of
    them comma-separated.  None in any other shape."""
    parts = str(value).split(",")
    if type(n) is not int or n < 1 or len(parts) not in (1, n) or not all(p.strip().isdigit() for p in parts):
        return None
    return [int(p) for p in parts] * (n // len(parts))


def say(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def arg_value(args: list, flag: str) -> str | None:
    return str(args[args.index(flag) + 1]) if flag in args and args.index(flag) + 1 < len(args) else None


def layer_ms(gpu: dict) -> float:
    """GPU time per layer per decode window by the engine's layer-split formula (generate.cpp: 0.33 ms on 84 SMs at
    2.617 GHz, the less the more SMs x clock), with the highest clock nvidia-smi allows the card.  The engine takes
    CUDA's clock rate, the lower boost clock, which put the estimate further from the measured speed."""
    return round(0.33 * 84.0 * 2.617 / max(1.0, gpu["sms"] * gpu["max_clock_mhz"] / 1e3), 4)


def qsa_interval(native: str) -> int:
    """Every how many layers one is full attention, from the GGUF's full_attention_interval (the engine's 4 when it
    has none)."""
    from gguf_reader import GGUFFile
    meta = GGUFFile(Path(native)).metadata
    return next((v for k, v in meta.items() if k.endswith(".full_attention_interval") and isinstance(v, int)), 4)


def model_facts(args: list, cfg: dict | None = None) -> dict:
    """The model facts the main config's files give: the layers, each layer's cache slot (its expert blob, rounded
    up to 256 bytes as the engine does) and its experts' arena from the pack's native_experts.txt, the expert
    profile, the prompt chunk (a numeric --prefill), and with --kv-resident the layers whose K/V a node keeps a pinned
    copy of (the full-attention ones).  Without a --pack they come from the engine of the run config `cfg`
    (no_pack_facts); SystemExit when `cfg` is not given either."""
    pack = arg_value(args, "--pack")
    if not pack and cfg:
        return no_pack_facts(args, cfg)
    if not pack:
        sys.exit("stage_tune: the main config names no --pack (the planner reads the experts' sizes from it)")
    lines = (Path(pack) / "native_experts.txt").read_text(encoding="utf-8").splitlines()
    n_expert = int(re.search(r"n_expert (\d+)", lines[0]).group(1))
    blobs = [int(x.split()[4]) for x in lines[1:] if x.strip() and not x.startswith("#")]
    f = {"layers": len(blobs), "experts": n_expert}
    if arg_value(args, "--expert-profile"):
        f["profile"] = arg_value(args, "--expert-profile")
    if (arg_value(args, "--prefill") or "").isdigit():
        f["prompt_chunk"] = int(arg_value(args, "--prefill"))
    f["slot_bytes"] = ",".join(str((b + 255) // 256 * 256) for b in blobs)
    f["layer_arena_bytes"] = ",".join(str(b * n_expert) for b in blobs)
    if "--kv-resident" in args:
        f["layer_kv"] = kv_layers(arg_value(args, "--native"), len(blobs))
    return f


def no_pack_facts(args: list, cfg: dict) -> dict:
    """model_facts of a model without a pack, from its engine's --plan-sizes (`cfg`'s "exe"): the layers, the experts,
    each layer's slot and arena (0 for a layer without experts), the bytes of a decode row and of a prompt row in fp32,
    and the prompt rows that come back for a drafter.  "rows" keeps the two fp32 sizes apart, since row_facts halves
    row_bytes and prompt_row_bytes for a layout whose rows cross as bf16.  While neither --lookup nor --mtp is on
    and no MTP file is named (the engine drafts with one that --mtp-dir or --mtp-gguf names), every decode window is one
    row that gives one token, so window_tokens and window_rows are 1.  With one of them on both are left out, and
    facts_text and estimate use NOT_DRAFTED when they get no measured counts.  "requests" are the reference prompts'
    sizes of its family (FAMILY_REQUESTS), when it has its own.  The expert profile is left out: it
    has a format the planner does not read.  "cache_token_bytes" (CACHE_KEY) is there only from an engine that prints
    it: the bytes a token of context takes in each layer's K/V and index, 0 for a layer without attention, for the
    page's memory bars (pool.memory_use)."""
    from gguf_reader import GGUFFile
    f = {k: int(v) if v.isdigit() else v for k, v in plan_sizes(cfg["exe"], cfg, NO_PACK_KEYS, {CACHE_KEY}).items()}
    f["rows"] = {k: f[k] for k in ("row_bytes", "prompt_row_bytes")}
    if all((arg_value(args, flag) or "0") == "0" for flag in ("--lookup", "--mtp", "--mtp-dir", "--mtp-gguf")):
        f.update(NOT_DRAFTED)
    if (arg_value(args, "--prefill") or "").isdigit():
        f["prompt_chunk"] = int(arg_value(args, "--prefill"))
    arch = GGUFFile(Path(cfg.get("cwd") or ".", arg_value(args, "--native") or "")).metadata.get("general.architecture")
    if arch in FAMILY_REQUESTS:
        f["requests"] = FAMILY_REQUESTS[arch]
    return f


def kv_layers(native: str, n: int) -> str:
    """The layer_kv fact of a model of `n` layers: 1 for a layer whose K/V a node keeps a pinned copy of (every
    qsa_interval-th one, the full-attention ones), else 0."""
    i = qsa_interval(native)
    return ",".join("1" if layer % i == i - 1 else "0" for layer in range(n))


def row_facts(env: dict, given: dict | None = None) -> dict:
    """The row sizes of the streams the main's env sends as bf16, read as the engine reads STRATA_REMOTE_ROWS and its
    per-stream overrides (unset: only the prompt rows coming back): half the fp32 size, the one `given` (cluster.json's
    "facts", or those of a model that gives its own) has for row_bytes or prompt_row_bytes, else the planner's."""
    given = given or {}
    f = {}
    for key, stream, base, fp32, default in (("row_bytes", "WINDOW", "row_bytes", 51216, "fp32"),
                                             ("prompt_row_bytes", "PROMPT", "prompt_row_bytes", 40960, "fp32"),
                                             ("drafter_row_bytes", "DRAFT", "prompt_row_bytes", 40960, "bf16")):
        if (env.get("STRATA_REMOTE_ROWS_" + stream) or env.get("STRATA_REMOTE_ROWS") or default) == "bf16":
            f[key] = int(given.get(base, fp32)) // 2
    return f


def pc_facts(name: str, info: dict, spec: dict, keep: str | None = None) -> dict:
    """A PC's own facts from its /info (this PC's read here) and its cluster.json entry: the free VRAM of the cards it
    uses (stage_node.served_gpus of the entry's "cards"), each less the entry's vram_keep_mib (or `keep`, the engine's
    default, said when used), summed, and the available RAM less its ram_keep_mib, both read while no worker ran, and
    the cards' layer_ms weighted by that free VRAM (unless the entry's "facts" give one)."""
    if keep and "vram_keep_mib" not in spec:
        say(f"{name}: no vram_keep_mib given, so the engine's default of {keep} MiB is used; it is high, so the "
            "estimate is pessimistic")
        spec = {**spec, "vram_keep_mib": int(keep)}
    missing = [k for k in ("vram_keep_mib", "ram_keep_mib") if k not in spec]
    if missing:
        sys.exit(f"stage_tune: {name}: cluster.json gives no {' or '.join(missing)}")
    gpus, idle = info.get("gpus") or [], info.get("idle")
    use = stage_node.served_gpus(gpus, spec.get("cards"), stage_node.lent_cards(info))
    if gpus and not use:
        sys.exit(f"stage_tune: {name} has no graphics card the pool may use (its entry's or node.json's \"cards\")")
    if not idle or not use or not all(gpus[i].get("sms") and gpus[i].get("max_clock_mhz") for i in use):
        sys.exit(f"stage_tune: {name}'s agent reports no " + ("idle memory" if not idle else "CUDA GPU speed")
                 + " (an agent older than this tool, or no NVIDIA driver): update it")
    free = {i: idle["free_mib"][i] - spec["vram_keep_mib"] for i in use}
    f = {"vram_room": int(sum(free.values()) * 2**20),
         "ram_room": int((idle["available_mib"] - spec["ram_keep_mib"]) * 2**20)}
    if "layer_ms" not in spec.get("facts", {}):
        f["layer_ms"] = round(sum(layer_ms(gpus[i]) * max(free[i], 1) for i in use)
                              / sum(max(v, 1) for v in free.values()), 4)
    return f


def facts_name(name: str) -> str:
    """A PC's name as the planner's facts write it: a name there is letters, digits, ".", "_" and "-" only, so every
    other character becomes "_"."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", name)


def mbit(rate: float) -> int | str:
    """A rate in Mbit/s as FACTS write it: the whole number, or the rate itself when that rounds to 0, which the
    planner would read as no rate given."""
    return round(rate) or f"{rate:g}"


def link_facts(hops: list[dict]) -> dict[str, dict]:
    """Each PC's link facts from the measured hops: its upload and download in Mbit/s, the best it reached toward a
    neighbour (the planner prices a crossing without a link line at the slower of the sender's upload and the
    receiver's download), and the one-way delay to its next PC, half the median of their round trips."""
    f: dict[str, dict] = collections.defaultdict(dict)
    for h in hops:
        missing = [k for k in ("up_mb_s", "down_mb_s", "rtt_ms") if not h.get(k)]
        if missing:
            sys.exit(f"stage_tune: {h['from']} -> {h['to']}: no {', '.join(missing)} measured (no answer, or "
                     "an agent older than this tool: update it)")
        for pc, key, mb_s in ((h["from"], "up_mbit", h["up_mb_s"]), (h["to"], "down_mbit", h["up_mb_s"]),
                              (h["to"], "up_mbit", h["down_mb_s"]), (h["from"], "down_mbit", h["down_mb_s"])):
            f[pc][key] = max(f[pc].get(key, 0), mbit(mb_s * 8), key=float)
        f[h["from"]]["delay"] = f"{facts_name(h['to'])}:{statistics.median(h['rtt_ms']) / 2:.2f}"
    return f


class Program(str):
    """An engine program's path with the environment its start gets ("env"), so a question to it (plan_split) runs in
    the same one: its libraries may be found only through that."""

    def __new__(cls, exe: str, env: dict) -> Program:
        """`exe` with `env`."""
        program = super().__new__(cls, exe)
        program.env = env
        return program


def engine_env(cfg: dict) -> dict:
    """The environment of a question to the engine of the run config `cfg` where no server runs it: this process's with
    the config's "env" and its "lib_dirs" on the library path, which the engine's own start gets too."""
    return stage_node.with_libs({**os.environ, **cfg.get("env", {})}, cfg.get("lib_dirs") or [])


def engine_facts(exe: str, cfg: dict, known: set) -> dict:
    """What the engine sizes at load besides the experts, from `strata --serve ARGS --plan-sizes` with the main
    config's args, environment and cwd: session_base_bytes, session_layer_bytes and kv_host_layer, and a default
    vram_keep_mib for the main and for a node (vram_keep_main_mib, vram_keep_node_mib).  Not asked when cluster.json
    gives them all (`known`)."""
    return {} if SIZE_KEYS <= known else plan_sizes(exe, cfg, SIZE_KEYS)


def plan_sizes(exe: str, cfg: dict, keys: set, more: set = frozenset()) -> dict:
    """The lines `keys` of `exe --serve ARGS --plan-sizes`, as text, and those of `more` it prints, run with the args,
    environment (engine_env) and cwd of the run config `cfg`; SystemExit when it does not run, fails or leaves one of
    `keys` out."""
    try:
        r = subprocess.run([exe, "--serve", *cfg["args"], "--plan-sizes"], capture_output=True, text=True,
                           env=engine_env(cfg), cwd=cfg.get("cwd"), timeout=300)
    except (OSError, subprocess.TimeoutExpired) as e:
        sys.exit(f"stage_tune: {exe} --plan-sizes: {e}")
    f = dict(x.split("=", 1) for x in r.stdout.splitlines() if x.split("=", 1)[0] in keys | more)
    if r.returncode or not keys <= f.keys():
        sys.exit(f"stage_tune: {exe} --plan-sizes failed (an engine older than this tool?)\n{r.stderr[-2000:]}")
    return f


def facts_text(model: dict, pcs: list[dict], links: dict[str, dict], counts: dict, path: str = "chain",
               split_uplink: int = 0, pairs: list[dict] = ()) -> str:
    """The FACTS text: `model`'s facts as key=value lines in their order (its "calib" as the calib line after them, its
    "rows", "requests", "cache_token_bytes" and "vram_keep_main_mib" left out: the planner does not take them), then
    the counts of a workload (window_tokens and window_rows; rows that are not whole go in as one row of row_bytes
    times the rows, as the planner's tests give them; without `counts` a model with "rows" gets NOT_DRAFTED for the
    ones its facts leave out, as the planner's defaults are Flash Next's), ring=1 for a "ring" `path`, split_uplink=1
    when asked, one node line per PC of `pcs` in chain order, each PC's facts followed by its `links` facts, and one
    link line per hop of `pairs` (link_hop's, with "lan" true for a LAN link), with that pair's own rates and delay.
    Names go in through facts_name; raises ValueError when a PC would get none or two PCs the same one."""
    f = {k: v for k, v in model.items() if k not in ("calib", "rows", "requests", CACHE_KEY, KEEP_KEY)}
    if "rows" in model:
        for k, v in NOT_DRAFTED.items():
            f.setdefault(k, v)
    if counts:
        rows = counts["window_rows"]
        f["window_tokens"] = counts["window_tokens"]
        f["window_rows"] = int(rows) if float(rows).is_integer() else 1
        if not float(rows).is_integer():
            f["row_bytes"] = round(rows * int(f.get("row_bytes", 51216)))
    if path == "ring":
        f["ring"] = 1
    if split_uplink:
        f["split_uplink"] = 1
    names = [facts_name(pc["name"]) for pc in pcs]
    twice = sorted({n for n in names if names.count(n) > 1})
    if "" in names:
        raise ValueError("a PC has no name for the planner's facts: give it one")
    if twice:
        raise ValueError(f"two PCs would both be named {', '.join(twice)} in the planner's facts: rename one")
    lines = [f"{k}={v}" for k, v in f.items()]
    if "calib" in model:
        lines.append("calib " + model["calib"])
    for pc in pcs:
        node = {k: v for k, v in {**pc, **links.get(pc["name"], {})}.items() if k != "name"}
        lines.append(f"node={facts_name(pc['name'])} " + " ".join(f"{k}={v}" for k, v in node.items()))
    for h in pairs:
        lines.append(f"link={facts_name(h['from'])}:{facts_name(h['to'])} up_mbit={mbit(h['up_mb_s'] * 8)} "
                     f"down_mbit={mbit(h['down_mb_s'] * 8)} delay={statistics.median(h['rtt_ms']) / 2:.2f} "
                     f"lan={int(h['lan'])}")
    return "\n".join(lines) + "\n"


def plan_split(exe: str, path, timeout: float | None = None) -> subprocess.CompletedProcess:
    """`exe --plan-split PATH`: the planner's answer line on stdout, why the facts are bad on stderr; run in the
    environment `exe` carries when it is a Program, else in this process's."""
    return subprocess.run([exe, "--plan-split", str(path)], capture_output=True, text=True, timeout=timeout,
                          env=getattr(exe, "env", None) or None)


def run_planner(exe: str, facts: str) -> dict:
    """The planner's answer for the FACTS text `facts` (ok false with its why when nothing fits).  Raises ValueError,
    with a short text that names no path of `exe`, when the planner does not start, takes more than PLANNER_TIMEOUT_S,
    or gives no answer (bad facts, exit 2: then with the last line the planner wrote to stderr)."""
    with tempfile.TemporaryDirectory() as d:
        path = Path(d, "facts.txt")
        path.write_text(facts, encoding="utf-8")
        try:
            r = plan_split(exe, path, PLANNER_TIMEOUT_S)
        except (OSError, subprocess.TimeoutExpired):
            raise ValueError("the planner did not start or did not finish") from None
    try:
        answer = json.loads(r.stdout)
    except ValueError:
        answer = None
    if not isinstance(answer, dict):
        why = ((r.stderr or "").strip().splitlines() or [""])[-1]
        if exe:
            why = why.replace(exe, Path(exe).name)
        raise ValueError(f"the planner gave no answer (exit {r.returncode})" + (f": {why}" if why else ""))
    return answer


def counts(timings: dict) -> dict | None:
    """A request's tokens and rows per decode window from the server's `timings` (predicted_n, draft_n,
    draft_n_accepted), as design 5.5 counts them; None when they are not there."""
    n, drafts, kept = (timings.get(k) for k in ("predicted_n", "draft_n", "draft_n_accepted"))
    if not n or drafts is None or kept is None or n <= kept:
        return None
    return {"window_tokens": n / (n - kept), "window_rows": 1 + drafts / (n - kept)}


def link_hop(entry: dict, frm: str, to: str) -> tuple[dict | None, bool]:
    """A check.json link as a hop for link_facts from `frm` to `to`: the largest size with a number, a direction
    that has none taken from the other, the median round trip.  None when the link has no usable number; True when
    a direction was taken from the other."""
    sizes = sorted((entry.get("mbit") or {}).items(), key=lambda kv: int(kv[0]), reverse=True)
    pair = next((p for _, p in sizes if p and any(p)), None)
    median = (entry.get("rtt_ms") or {}).get("median")
    if pair is None or median is None:
        return None, False
    there, back = pair if entry["a"] == frm else pair[::-1]
    there, back = there or back, back or there
    if there <= 0 or back <= 0:
        return None, False
    return {"from": frm, "to": to, "up_mb_s": there / 8, "down_mb_s": back / 8, "rtt_ms": [median]}, None in pair


def needs_test(untested: list[str], band: str, why: str = "needs test") -> dict:
    """An estimate that cannot be made, saying why."""
    return {"ok": False, "why": why, **{k: None for k in FIGURES}, "band": band, "working": [],
            "untested": untested}


def estimate(exe: str, model: dict, layout: dict, results: dict, measured: dict, now: int,
             current: dict | None = None, cards: dict | None = None) -> dict:
    """The estimate for exactly `layout` ({"pcs": chain order, "cuts": one fewer than the PCs, rising, "path"}), from
    check.json `results`, the model's facts and what runs measured.  Unless "cuts" is None (below), the planner never
    picks the members, their order or the cuts here: every run of a pool gives it the cuts.

    With "cuts" None the planner picks them: one call on the prose 4K job without `at` and with first_min the main's
    measured layers less TRUST (at least 2), which may reorder or drop the PCs after the main.  Every pair of the PCs
    then needs a link, and the answer is the estimate of the pick with "layout": {"pcs", "cuts"}, the planner's.  Its
    `assumed` gets NEAR_CUT after the pick's own words when the pick's first cut is first_min, so that limit is what
    stopped the search (a POST /pool/estimate answer adds its own words after that).

    `measured` is {"counts": {"prose": {...}, "code": {...}}, "prompts": {"cuts", "seconds", "once"} (below), "pcs":
    {ID: {"role": "main" or "worker", "layers": N, "rows_ms": [A, B], "rows": [LOW, HIGH], "pf_layer_ms",
    "pf_layer_chunk_ms", "long_prompts": bool, and optionally "vram_room", "ram_room", "kv_host_layer"}}} in the
    planner's units: a PC's GPU time of a decode window over the N layers it held is A + B ms a row, measured over
    windows of LOW to HIGH rows; a kind's layer_ms is that at the kind's rows over N.  A PC measured in the
    other role, or with no row model, has no GPU time.  A kind without counts uses
    REFERENCE_COUNTS, or the model's own window_tokens and window_rows when its facts give them (nothing is drafted: not
    an assumption), or NOT_DRAFTED for a model with "rows" but not those two (its engine drafts, and nobody has measured
    how much).  The requests have the sizes of the model's "requests", else REQUESTS'.  `assumed` lists, in this
    order, what a figure rests on that was not measured for this layout: "prose counts" and "code counts" (that kind's
    reference counts), "rows" (a kind's rows outside a PC's measured range), "cut" (a PC holds another number of layers
    than it was measured with, so its fixed part per window, the main's head and drafter included, is scaled with its
    layers), "first token" (priced as a prompt chunk), "cold experts" (a model with "rows" whose 4K and 30K prompts
    were not both measured: the main's extra time for experts not in VRAM is left out), "one prompt" (a prompt time
    corrected by "prompts" was measured once), "long prompts" (a PC's prompt figures were measured with no chunk deep in
    a prompt, where a chunk costs more) and, for a pick, NEAR_CUT.  A main measured reading short prompts as
    windows ("short_reads": true) gets its first token as the next whole number of the chat turn's tokens / SHORT_WINDOW
    windows of SHORT_WINDOW rows, each priced by the planner as a decode window: the planner prices a chunk, which a
    prompt that short is not.  Being decode windows, it takes decode's range on a relayed link.  Those windows are not
    held against a PC's measured "rows": the rule is checked against the measured first tokens of 44- to 56-token
    prompts as a whole, and a shorter prompt carries about PROMPT_FIXED_S that it does not price.  The first token is
    the engine's time to read the prompt; a client sees a little more.  Without rooms a PC gets its total RAM and the
    total VRAM of the cards it uses from check.json (those `cards` names for it, {ID: [nvidia-smi numbers]}, by
    stage_node.served_gpus), so a model that does not fit can look as if it does and `needed` can then be missed; a
    ram_room of 0 means no limit to the planner.  `ok` is false, with `why`: "needs test" for a PC with no measured GPU
    time or no RAM figure, or a link with no measured number; BAD_CUTS; TWICE for a PC listed twice in the layout;
    FAILED when the planner gives no answer (its own message goes to the log, never into the estimate); or the planner's
    own reason why the layout does not fit.  The band is "lan" when every link is, "relayed" when any link is, else
    "direct" (a link of unknown kind included, and listed in `untested`), and "solo" for one PC.  `now` and `current`
    ({ID or "A-B": what pool_check.stale compares with}) decide what is listed in `untested`; nothing here reads a
    clock.  A layout of three or more PCs adds UNTESTED_LAYOUT to it: no run of that many PCs was measured.  An empty
    `exe` reads FAILED where the planner would be asked.

    Every pair of the layout's PCs with a measured link gets a link line with its own rates and delay (lan=1 only for
    a link of kind "lan"), neighbours or not, so a slow hop between two LAN pairs is priced at its own speed; the
    node lines keep each PC's best rate, which the planner uses for a pair without a link line.

    A model with "rows" runs on an engine whose main sends a prompt chunk only when the reply to the one before is in
    (NcStageMain::settle), so a worker takes a chunk in and then reads it, never both at once.  Its link's time a chunk
    therefore goes into the worker's pf_layer_ms, and prompt_row_bytes is 1; a search leaves both as they are, since its
    cuts are not known.  "prompts" is what the same PCs measured at "cuts": {figure: seconds} of PROMPT_FIGURES, a 4K
    prompt mostly with experts that decoding had pushed out of VRAM, which no planner fact holds.  Each figure adds what
    the planner left out there (the measured seconds less its price at "cuts"), times the main's layers here over those
    there, as those experts are the main's; at the same cuts it is the measured time itself.

    The model's expert profile, calib and at are left out: a measured GPU time already holds its misses (miss_ms is
    0 unless the model's facts give one), and the cuts are the layout's.  A crossing has no fixed cost
    (hop_overhead_ms=0): on the LAN the engine's own link time per window has none, so the GPU times are measured
    without one.  The figures are the requests of REQUESTS, prose and code apart, each a [low, high] range:
    decode up to RELAYED_DECODE and prompts within RELAYED_PROMPT times the planner's figure on a relayed link, and
    for three or more PCs with a link that is not "lan", prompts from the lower to the higher of the planner with
    split_uplink 0 and 1.  The 4K and 30K figures add PROMPT_FIXED_S after the range, and every prompt figure the
    main's "prompt_first_ms" [A, B] at its first chunk's T (a main on several cards: its last card waits that long
    before it can start)."""
    current = current or {}
    search = layout.get("cuts") is None
    pcs, gpu_time, cuts = layout["pcs"], measured.get("pcs") or {}, list(layout.get("cuts") or [])
    infos = {p: (results["pcs"].get(p) or {}).get("info") or {} for p in pcs}
    missing = [p for i, p in enumerate(pcs) if not {"rows_ms", "layers"} <= set(gpu_time.get(p, {}))
               or gpu_time[p].get("role") != ("worker" if i else "main") or "pf_layer_ms" not in gpu_time[p]
               or ("ram_room" not in gpu_time.get(p, {}) and not infos[p].get("ram_mib"))]
    untested = list(dict.fromkeys(p for p in pcs if p in missing
                                  or pool_check.stale(results["pcs"].get(p), now, current.get(p))))
    hops, kinds, links_untested = [], [], []
    pairs = list(zip(pcs, pcs[1:])) + ([(pcs[-1], pcs[0])] if layout.get("path") == "ring" and len(pcs) > 2 else [])
    if search:
        pairs = list(itertools.combinations(pcs, 2))

    def entry_hop(frm: str, to: str) -> tuple[dict | None, dict | None, bool]:
        entry = next((e for e in reversed(results["links"]) if {e["a"], e["b"]} == {frm, to}), None)
        return entry, *(link_hop(entry, frm, to) if entry and "error" not in entry else (None, False))

    for frm, to in pairs:
        entry, hop, one_way = entry_hop(frm, to)
        key = f"{entry['a']}-{entry['b']}" if entry else f"{frm}-{to}"
        if frm != to and (hop is None or one_way or entry.get("kind") is None
                          or pool_check.stale(entry, now, current.get(key))):
            links_untested.append(key)
        hops.append(hop)
        kinds.append((entry or {}).get("kind"))
    untested += links_untested + ([UNTESTED_LAYOUT] if len(pcs) > 2 else [])
    band = "solo" if not pairs else "lan" if all(k == "lan" for k in kinds) else \
        "relayed" if "relayed" in kinds else "direct"
    if not search and (len(cuts) != len(pcs) - 1 or not all(type(c) is int for c in cuts) or cuts != sorted(set(cuts))
            or not all(0 < c < model.get("layers", 0) for c in cuts) or (cuts and cuts[0] < model.get("first_min", 2))):
        return needs_test(untested, band, BAD_CUTS)
    if len(set(pcs)) != len(pcs):
        return needs_test(untested, band, TWICE)
    if missing or None in hops:
        return needs_test(untested, band)
    if not exe:
        return needs_test(untested, band, FAILED)
    links = link_facts(hops)
    measured_pairs = [{**hop, "lan": entry.get("kind") == "lan"} for entry, hop, _ in
                      (entry_hop(a, b) for a, b in itertools.combinations(pcs, 2)) if hop]
    base = {k: v for k, v in model.items() if k not in ("profile", "calib", "at")}
    base.setdefault("miss_ms", 0)
    base["hop_overhead_ms"] = 0
    in_turn = "rows" in model and not search
    row = int(model.get("prompt_row_bytes") or model["rows"]["prompt_row_bytes"]) if in_turn else 0
    if in_turn:
        base["prompt_row_bytes"] = 1
    if cuts:
        base["at"] = ",".join(map(str, cuts))
    if search:
        base["first_min"] = max(base.get("first_min", 2), gpu_time[pcs[0]]["layers"] - TRUST)
    wanted = measured.get("counts") or {}
    own = {k: model[k] for k in ("window_tokens", "window_rows") if k in model}
    reference = dict.fromkeys(REFERENCE_COUNTS, NOT_DRAFTED) if "rows" in model else REFERENCE_COUNTS
    use = {work: wanted.get(work) or own or reference[work] for work in REFERENCE_COUNTS}
    sizes = {REQUESTS[k]: n for k, n in (model.get("requests") or {}).items()}
    edges = [0, *cuts, model.get("layers", 0)]
    held = {p: b - a for p, a, b in zip(pcs, edges, edges[1:])}
    arrives = {hop["to"]: row / hop["up_mb_s"] for hop in hops} if in_turn else {}

    def nodes(rows: float) -> list[dict]:
        out = []
        for p in pcs:
            gpus = infos[p].get("gpus") or []
            use = stage_node.served_gpus(gpus, (cards or {}).get(p), stage_node.lent_cards(infos[p]))
            vram = sum(gpus[i].get("vram_mib") or 0 for i in use)
            room = {"vram_room": int(vram * 2**20),
                    "ram_room": int((infos[p].get("ram_mib") or 0) * 2**20)}
            given = {k: gpu_time[p][k] for k in NODE_KEYS if k in gpu_time[p]}
            a, b = gpu_time[p]["rows_ms"]
            if p in arrives:
                given["pf_layer_ms"] += arrives[p] / held[p]
            out.append({"name": p, **room, **given, "layer_ms": round((a + b * rows) / gpu_time[p]["layers"], 6)})
        return out

    short = gpu_time[pcs[0]].get("short_reads") is True
    six = {"window_tokens": SHORT_WINDOW, "window_rows": SHORT_WINDOW}
    jobs = [(work, tokens, use[work]) for work, tokens in RUNS] + ([("short", REQUESTS["chat"], six)] if short else [])
    if search:
        jobs = [("prose", REQUESTS["4k"], use["prose"])]
    splits = (0, 1) if len(pcs) >= 3 and band != "lan" and not search else (0,)
    answers = {}
    for split in splits:
        for work, tokens, counts in jobs:
            facts = {**base, "prompt_tokens": sizes.get(tokens, tokens), "answer_tokens": ANSWER_TOKENS}
            text = facts_text(facts, nodes(counts["window_rows"]), links, counts, layout.get("path", "chain"), split,
                              measured_pairs)
            try:
                a = run_planner(exe, text)
            except ValueError as e:
                say(f"{FAILED}: {e}")
                return needs_test(untested, band, FAILED)
            if not a.get("ok"):
                return needs_test(untested, band, a.get("why") or FAILED)
            answers[work, tokens, split] = a
    if search:
        names = {facts_name(p): p for p in pcs}
        a = answers["prose", REQUESTS["4k"], 0]
        pick = {"pcs": [names[n["name"]] for n in a["nodes"]], "cuts": a["at"], "path": "chain"}
        got = estimate(exe, model, pick, results, measured, now, current)
        if got["ok"] and pick["cuts"][:1] == [base["first_min"]]:
            got["assumed"].append(NEAR_CUT)
        return {**got, "layout": {"pcs": pick["pcs"], "cuts": pick["cuts"]}}
    faster = RELAYED_DECODE if band == "relayed" else 1.0
    low, high = RELAYED_PROMPT if band == "relayed" else (1.0, 1.0)

    wait = gpu_time[pcs[0]].get("prompt_first_ms") or [0.0, 0.0]

    def prompt_s(tokens: int, fixed: float = 0.0) -> list[float]:
        s = [answers["prose", tokens, split]["prompt_ms"] / 1000 for split in splits]
        fixed += (wait[0] + wait[1] * min(sizes.get(tokens, tokens), model.get("prompt_chunk") or PROMPT_CHUNK)) / 1000
        return [round(min(s) * low + fixed, 2), round(max(s) * high + fixed, 2)]

    def tok_s(work: str) -> list[float]:
        t = answers[work, REQUESTS["4k"], 0]["decode_tok_s"]
        return [round(t, 2), round(t * faster, 2)]

    def windows_s() -> list[float]:
        tokens = sizes.get(REQUESTS["chat"], REQUESTS["chat"])
        s = [math.ceil(tokens / SHORT_WINDOW) * answers["short", REQUESTS["chat"], split]["window_ms"] / 1000
             for split in splits]
        return [round(min(s) / faster, 2), round(max(s), 2)]

    prompts = {"first_token_s": windows_s() if short else prompt_s(REQUESTS["chat"]),
               "prompt_4k_s": prompt_s(REQUESTS["4k"], PROMPT_FIXED_S),
               "prompt_30k_s": prompt_s(REQUESTS["30k"], PROMPT_FIXED_S)}
    took = measured.get("prompts") or {"cuts": cuts, "seconds": {}}
    there = prompts if took["cuts"] == cuts else estimate(
        exe, model, {**layout, "cuts": took["cuts"]}, results, {**measured, "prompts": None}, now, current, cards)
    seconds = took["seconds"] if there.get("ok", True) else {}
    if seconds:
        share = cuts[0] / took["cuts"][0]
        prompts.update({k: [round(p + (s - q) * share, 2) for p, q in zip(prompts[k], there[k])]
                        for k, s in seconds.items()})

    chat = answers["prose", REQUESTS["chat"], 0]
    n = chat["inputs"]["window_tokens"]
    gpu = [{"part": "gpu", "pc": x["name"], "ms": round(x["ms"] / n, 2), "source": "measured"} for x in chat["nodes"]]
    network = (chat["window_ms"] - sum(x["ms"] for x in chat["nodes"])) / n
    tested = bool(pairs) and not links_untested
    outside = any(not lo <= use[w]["window_rows"] <= hi for w in use for lo, hi in
                  (gpu_time[p].get("rows") or (0, 0) for p in pcs))
    assumed = [word for word, why in (("prose counts", not (wanted.get("prose") or own)),
                                      ("code counts", not (wanted.get("code") or own)), ("rows", outside),
                                      ("cut", any(held[p] != gpu_time[p]["layers"] for p in pcs)),
                                      ("first token", not short and "first_token_s" not in seconds),
                                      ("cold experts", "rows" in model and not {"prompt_4k_s", "prompt_30k_s"}
                                       <= seconds.keys()),
                                      ("one prompt", seconds and took.get("once")),
                                      ("long prompts", not all(gpu_time[p].get("long_prompts") for p in pcs))) if why]
    return {"ok": True, "why": None, "prose_tok_s": tok_s("prose"), "code_tok_s": tok_s("code"),
            **prompts, "band": band,
            "working": gpu + [{"part": "network", "pc": None, "ms": round(network, 2),
                               "source": "measured" if tested else "assumed"},
                              {"part": "drive", "pc": None, "ms": 0.0, "source": "assumed"}],
            "untested": untested, "assumed": assumed}


def scores(est: dict, purpose: str) -> tuple[float, float, float]:
    """An estimate's score for `purpose`: the geometric mean of its request times (prompt + ANSWER_TOKENS at its
    tok/s) over the purpose's requests, on the planner's figure (the slower where it gave two), then at the fast and
    at the slow end of its ranges.  A first token priced as windows (no "first token" in `assumed`) has decode's
    range, whose slow end is the planner's figure; an estimate without `assumed` counts as priced as a chunk."""
    slower = RELAYED_PROMPT[1] if est["band"] == "relayed" else 1.0
    windows = "first token" not in est.get("assumed", ["first token"])

    def score(prompt, tok) -> float:
        return statistics.geometric_mean([prompt(p, est[p]) + ANSWER_TOKENS / tok(est[t])
                                          for p, t in PURPOSES[purpose]])

    return (score(lambda p, r: r[1] if p == "first_token_s" and windows else r[1] / slower, lambda r: r[0]),
            score(lambda p, r: r[0], lambda r: r[1]), score(lambda p, r: r[1], lambda r: r[0]))


def ranked(candidates: list[dict], purpose: str) -> list[dict]:
    """The best of `candidates` (all estimated) for `purpose` and those tied with it, whose score ranges overlap
    its or whose scores are within MARGIN of its: the measured ones first, then those with fewer PCs, then by
    score."""
    s = [scores(c["estimate"], purpose) for c in candidates]
    top = min(range(len(candidates)), key=lambda i: s[i][0])
    tied = [i for i in range(len(candidates))
            if (s[i][1] <= s[top][2] and s[top][1] <= s[i][2]) or s[i][0] <= s[top][0] * MARGIN]
    tied.sort(key=lambda i: (not candidates[i].get("measured"), len(candidates[i]["pcs"]), s[i][0]))
    return [candidates[i] for i in tied]


def unfit(candidate: dict) -> bool:
    """True when the planner said the candidate's layout does not fit, not that something is missing or failed."""
    return not candidate["estimate"]["ok"] and candidate["estimate"]["why"] not in NOT_FIT


def verdicts(estimates: list[dict], purpose: str = "balanced") -> dict:
    """The member check (design 5.11) over `estimates`, every candidate as {"pcs": [ID, ...], "measured": bool,
    "estimate": estimate()}: each PC alone and every layout.

    Per member, on `purpose` (a key of PURPOSES): "needed" when no candidate without it fits (the planner said so,
    not a missing test), "helps" when the best candidate with it scores more than 10% faster than the best without
    it, "slows it" when more than 10% slower, "no gain" between and when no candidate with it fits, and "needs test"
    when a side has no estimate for any other reason.
    For the pool, the winner of each of chat, code and long prompts: "pool" when a pool wins all three, "solo" when
    it wins none, else "mixed", with "pool_for" naming those it wins.  "best" is the best candidate's PCs for
    `purpose` and "tied" every candidate tied with it, best first (empty when none is)."""
    ok = [c for c in estimates if c["estimate"]["ok"]]
    members = {}
    for m in dict.fromkeys(p for c in estimates for p in c["pcs"]):
        holding = [c for c in estimates if m in c["pcs"]]
        without = [c for c in estimates if m not in c["pcs"]]
        best_with = min((scores(c["estimate"], purpose)[0] for c in ok if m in c["pcs"]), default=None)
        best_without = min((scores(c["estimate"], purpose)[0] for c in ok if m not in c["pcs"]), default=None)
        if best_with is None:
            members[m] = "no gain" if all(map(unfit, holding)) else "needs test"
        elif best_without is None:
            members[m] = "needed" if without and all(map(unfit, without)) else "needs test"
        else:
            members[m] = "helps" if best_without > best_with * MARGIN else \
                "slows it" if best_with > best_without * MARGIN else "no gain"
    if not ok:
        return {"members": members, "pool": None, "pool_for": [], "best": None, "tied": []}
    pool_for = [p for p in ("chat", "code", "long prompts") if len(ranked(ok, p)[0]["pcs"]) > 1]
    order = ranked(ok, purpose)
    return {"members": members, "pool": "pool" if len(pool_for) == 3 else "mixed" if pool_for else "solo",
            "pool_for": pool_for, "best": order[0]["pcs"], "tied": [c["pcs"] for c in order] if len(order) > 1 else []}
