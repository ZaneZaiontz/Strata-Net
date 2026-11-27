"""The facts for the split planner (`strata --plan-split`, engine/src/net/stage_split.cpp) and the call that asks it.

`stage_tune.py plan` gathers the facts from a cluster.json and its agents and asks the planner with these.  The
planner is the one copy of the math: nothing here prices a window or a prompt itself.
"""
from __future__ import annotations

import collections
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path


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


def model_facts(args: list) -> dict:
    """The model facts the main config's files give: the layers, each layer's cache slot (its expert blob, rounded
    up to 256 bytes as the engine does) and its experts' arena from the pack's native_experts.txt, the expert
    profile, the prompt chunk (a numeric --prefill), and with --kv-resident the layers whose K/V a node keeps a pinned
    copy of (the full-attention ones)."""
    pack = arg_value(args, "--pack")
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
        i = qsa_interval(arg_value(args, "--native"))
        f["layer_kv"] = ",".join("1" if layer % i == i - 1 else "0" for layer in range(len(blobs)))
    return f


def row_facts(env: dict, given: dict | None = None) -> dict:
    """The row sizes of the streams the main's env sends as bf16, read as the engine reads STRATA_REMOTE_ROWS and its
    per-stream overrides (unset: only the prompt rows coming back): half the fp32 size, the one `given` (cluster.json's
    "facts") has for row_bytes or prompt_row_bytes, else the planner's."""
    given = given or {}
    f = {}
    for key, stream, base, fp32, default in (("row_bytes", "WINDOW", "row_bytes", 51216, "fp32"),
                                             ("prompt_row_bytes", "PROMPT", "prompt_row_bytes", 40960, "fp32"),
                                             ("drafter_row_bytes", "DRAFT", "prompt_row_bytes", 40960, "bf16")):
        if (env.get("STRATA_REMOTE_ROWS_" + stream) or env.get("STRATA_REMOTE_ROWS") or default) == "bf16":
            f[key] = int(given.get(base, fp32)) // 2
    return f


def pc_facts(name: str, info: dict, spec: dict, keep: str | None = None) -> dict:
    """A PC's own facts from its /info (this PC's read here) and its cluster.json entry: the free VRAM of CUDA's first
    GPU and the available RAM while no worker ran, less the entry's vram_keep_mib (or `keep`, the engine's default,
    said when used) and ram_keep_mib, and the GPU's layer_ms (unless the entry's "facts" give one)."""
    if keep and "vram_keep_mib" not in spec:
        say(f"{name}: no vram_keep_mib given, so the engine's default of {keep} MiB is used; it is high, so the "
            "estimate is pessimistic")
        spec = {**spec, "vram_keep_mib": int(keep)}
    missing = [k for k in ("vram_keep_mib", "ram_keep_mib") if k not in spec]
    if missing:
        sys.exit(f"stage_tune: {name}: cluster.json gives no {' or '.join(missing)}")
    gpus, idle = info.get("gpus") or [], info.get("idle")
    gpu = next((g for g in gpus if g.get("cuda") == 0 and g.get("max_clock_mhz")), None)
    if not idle or gpu is None:
        sys.exit(f"stage_tune: {name}'s agent reports no " + ("idle memory" if not idle else "CUDA GPU speed")
                 + " (an agent older than this tool, or no NVIDIA driver): update it")
    f = {"vram_room": int((idle["free_mib"][gpus.index(gpu)] - spec["vram_keep_mib"]) * 2**20),
         "ram_room": int((idle["available_mib"] - spec["ram_keep_mib"]) * 2**20)}
    if "layer_ms" not in spec.get("facts", {}):
        f["layer_ms"] = layer_ms(gpu)
    return f


def facts_name(name: str) -> str:
    """A PC's name as the planner's facts write it: a name there is letters, digits, ".", "_" and "-" only, so every
    other character becomes "_"."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", name)


def link_facts(hops: list[dict]) -> dict[str, dict]:
    """Each PC's link facts from the measured hops: its upload and download in Mbit/s, the best it reached toward a
    neighbour (the planner prices a crossing at the slower of the sender's upload and the receiver's download), and
    the one-way delay to its next PC, half the median of their round trips."""
    f: dict[str, dict] = collections.defaultdict(dict)
    for h in hops:
        missing = [k for k in ("up_mb_s", "down_mb_s", "rtt_ms") if not h.get(k)]
        if missing:
            sys.exit(f"stage_tune: {h['from']} -> {h['to']}: no {', '.join(missing)} measured (no answer, or "
                     "an agent older than this tool: update it)")
        for pc, key, mb_s in ((h["from"], "up_mbit", h["up_mb_s"]), (h["to"], "down_mbit", h["up_mb_s"]),
                              (h["to"], "up_mbit", h["down_mb_s"]), (h["from"], "down_mbit", h["down_mb_s"])):
            f[pc][key] = max(f[pc].get(key, 0), round(mb_s * 8))
        f[h["from"]]["delay"] = f"{facts_name(h['to'])}:{statistics.median(h['rtt_ms']) / 2:.2f}"
    return f


def engine_facts(exe: str, cfg: dict, known: set) -> dict:
    """What the engine sizes at load besides the experts, from `strata --serve ARGS --plan-sizes` with the main
    config's args, env and cwd: session_base_bytes, session_layer_bytes and kv_host_layer, and a default
    vram_keep_mib for the main and for a node (vram_keep_main_mib, vram_keep_node_mib).  Not asked when cluster.json
    gives them all (`known`)."""
    keys = {"session_base_bytes", "session_layer_bytes", "kv_host_layer", "vram_keep_main_mib", "vram_keep_node_mib"}
    if keys <= known:
        return {}
    try:
        r = subprocess.run([exe, "--serve", *cfg["args"], "--plan-sizes"], capture_output=True, text=True,
                           env={**os.environ, **cfg.get("env", {})}, cwd=cfg.get("cwd"), timeout=300)
    except (OSError, subprocess.TimeoutExpired) as e:
        sys.exit(f"stage_tune: {exe} --plan-sizes: {e}")
    f = dict(x.split("=", 1) for x in r.stdout.splitlines() if x.split("=", 1)[0] in keys)
    if r.returncode or f.keys() != keys:
        sys.exit(f"stage_tune: {exe} --plan-sizes failed (an engine older than this tool?)\n{r.stderr[-2000:]}")
    return f


def facts_text(model: dict, pcs: list[dict], links: dict[str, dict], counts: dict, path: str = "chain",
               split_uplink: int = 0) -> str:
    """The FACTS text: `model`'s facts as key=value lines in their order (its "calib" as the calib line after them),
    then the counts of a workload (window_tokens and window_rows; rows that are not whole go in as one row of
    row_bytes times the rows, as the planner's tests give them), ring=1 for a "ring" `path`, split_uplink=1 when
    asked, and one node line per PC of `pcs` in chain order, each PC's facts followed by its `links` facts.  Names go
    in through facts_name; raises ValueError when a PC would get none or two PCs the same one."""
    f = {k: v for k, v in model.items() if k != "calib"}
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
    return "\n".join(lines) + "\n"


def plan_split(exe: str, path) -> subprocess.CompletedProcess:
    """`exe --plan-split PATH`: the planner's answer line on stdout, why the facts are bad on stderr."""
    return subprocess.run([exe, "--plan-split", str(path)], capture_output=True, text=True)
