"""The remote-stage layer-split tuner: measures this PC (the main process: the first layers, the head and the drafter)
and every node (a PC running tools/stage_node.py with a stage worker) once, then recommends the split points and the
prompt chunk, and writes the configs that run them.

    python3 tools/stage_tune.py tune  cluster.json OUTDIR     measure, search, write OUTDIR/{main.json,nodes.json,report.md}
    python3 tools/stage_tune.py apply cluster.json OUTDIR     start the nodes' workers as OUTDIR/nodes.json says
                                                              (then serve OUTDIR/main.json as any config); give
                                                              the run config in place of OUTDIR when it is not
                                                              OUTDIR/main.json (a pool started from the Pools page)
    python3 tools/stage_tune.py start cluster.json OUTDIR --layer-split K[,K2...] [--config RUN_CONFIG]
                                  [--members NAME[,NAME...]]
                                                              no tuning: start the nodes' workers for that split and
                                                              write OUTDIR/main.json for it (the main config is
                                                              RUN_CONFIG, else cluster.json's "main"; a node's
                                                              "model" names one in its data folder; --members: only
                                                              the nodes of those names serve, in that order, the
                                                              others stay on standby); prints the command that
                                                              serves it
    python3 tools/stage_tune.py stop  cluster.json OUTDIR     stop the workers `start` started (OUTDIR/nodes.json)
    python3 tools/stage_tune.py check cluster.json OUTDIR     test this PC and every node, and the link of every
                                                              pair of them, in rounds: OUTDIR/check.json
                                                              (tools/pool_check.py)
    python3 tools/stage_tune.py plan  cluster.json FACTS [--facts-only]
                                                              gather the facts for strata --plan-split from the
                                                              agents and run it (needs each PC's "ram_keep_mib" and
                                                              the "plan" block: docs/REMOTE_STAGE.md, "Gathering the
                                                              facts")

cluster.json:
    {
      "main": {"config": "/opt/strata/strata-iq3_s.json",   the model's server config (args, key, sampling)
               "exe": "/opt/strata/build/strata", "cwd": "/opt/strata",
               "python": "/opt/strata/.venv/bin/python", "port": 8080,
               "api_key_file": "/opt/strata/api-key", "extra": []},
      "nodes": [{"name": "node-b", "agent": "https://192.0.2.11:7840", "host": "192.0.2.11", "port": 7841,
                 "ship": false,                      true: send the node its layers first (tools/stage_ship.py); its
                                                     /start then names the shipped model, so node.json need not
                 "cache": "auto",                    or N: an expert cache of N times the model's largest expert
                                                     blob (a desktop's card, a VRAM budget: ~2.2 MiB a slot for
                                                     IQ3_S, ~3 MiB for UD-Q4_K_XL, plus ~1 GiB for the rest)
                 "max_layers": null}],               the most layers it may hold (its RAM: ~1.1 GiB pinned a layer
                                                     for IQ3_S, ~1.5 GiB for UD-Q4_K_XL)
      "ship": {"model_dir": "/data/models/<model>", "pack_dir": "/data/packs/<pack>",
               "profile": "/opt/strata/data/expert-profile.bin", "bin_dir": null},
      "tls_dir": "/opt/strata/stage-tls",   this PC's key folder (strata --stage-keygen; STRATA_STAGE_TLS, when set,
                                            instead): the agents and the first worker check this PC's certificate
      "corpus": "/opt/strata/corpus.txt",
      "goal": {
        "measure_tokens": 32000,      the prompt every searched configuration reads ("prompt_tokens" works too)
        "answer_tokens": 500,
        "profile": [[8000, 0.3], [32000, 0.5], [100000, 0.2]],   the workload: prompt lengths and their weights
        "max_context": 131072,        every process's --max-context (262144: the model's limit); the pick is checked
        "verify_max_context": true,   with one prompt near it
        "top_n": 3                    how many of the searched configurations the profile measures
      },
      "chunks": [4096, 5888, 8192],   the prompt chunks to try (the first one is the safe start)
      "max_runs": 10, "init_splits": null    e.g. [26] or [20, 34]; default: by VRAM
    }

The stages run in the order the nodes are listed: main -> node 1 -> node 2 -> ...; every node but the last is a
relay worker (its rows go on to the next node, the next node's reply comes back through it).

The model: its layer count and every layer's bytes come from the GGUF shards next to the main config's --native
(Qwen3.8-Flash-Next: 48 layers; the UD packs have a few heavier layers), so a split is balanced by bytes.

What it measures, per configuration (every process restarted): a prompt of goal.measure_tokens with a 320-token
answer, then three short prompts with 256-token answers; and from the logs (STRATA_REMOTE_TIMING=1) each stage's own
time per prompt chunk and per decode window.  A request's time is prompt / prefill + answer_tokens / decode.

The search: a first split by VRAM; the split that balances the stages' measured prompt cost per byte; the larger
prompt chunks at the better of the two (a larger chunk costs VRAM the decode cache would use - when the engine says
"add --vram-reserve-mib N" the chunk is tried once more with it); then, at the best chunk, each split point two and
then one layer either way while that wins (the best split moves with the chunk).  Then the goal.top_n best read
every prompt length of goal.profile (the score: the weighted mean request time), and the winner reads one prompt
near goal.max_context (a configuration that does not finish it is passed over for the next).  Measured on a busy PC
the numbers move a few percent between runs: the report lists every run.
"""
from __future__ import annotations

import sys
if sys.platform == "win32":
    sys.modules["_wmi"] = None

import collections
import contextlib
import ipaddress
import itertools
import json
import os
import re
import socket
import statistics
import subprocess
import time
import types
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pool_check  # noqa: E402
from pool_check import LINK_TIMEOUT_S, Node  # noqa: E402
from pool_estimate import (KEEP_KEY, Program, arg_value, engine_env, engine_facts, facts_text, link_facts,  # noqa: E402
                           model_facts, pc_facts, per_layer, plan_split, row_facts, say)
import pool_members  # noqa: E402
import stage_join  # noqa: E402
import stage_node  # noqa: E402  (the agents' TLS)

N_LAYERS_DEFAULT = 48      # Qwen3.8-Flash-Next (every variant Strata runs), when the GGUF cannot be read
MIN_LAYERS = 2             # the fewest layers a stage may hold
WINDOW_ROOM = "16"
CHARS_PER_TOKEN = 3.0      # this tokenizer on English prose (bench_ctx.py; real prompts come out ~10% shorter)
LONG_ANSWER = 320
SHORT_PROMPTS = ("Write a Python function that merges two sorted lists into one sorted list, with a docstring and "
                 "two tests.",
                 "Explain in two paragraphs how a refrigerator moves heat from inside to outside.",
                 "List twelve European capitals with one sentence about each.")
SHORT_ANSWER = 256
MODEL_HINT = ("; either name a model in its data folder as its cluster.json entry's \"model\" (`stage_fetch.py start "
              "... --pack PACK --profile PROFILE --cluster FILE` writes it), or enter the three in its node.json by "
              "hand")
TIER_ARGS = ["--peer-device", "1", "--peer-direct", "1"]
TIER = tuple(TIER_ARGS[::2])
PROBE_MIB = 1
LINK_TEST_S = 5.0


def with_arg(args: list, flag: str, value: str) -> list:
    out = list(args)
    if flag in out:
        out[out.index(flag) + 1] = value
    else:
        out += [flag, value]
    return out


def model_layers(native: str | None) -> tuple[int, list[int]]:
    """The layer count, from --native's own metadata (shard 1 carries it; another GGUF beside it, an mmproj say, has a
    block count of its own), and each layer's tensor bytes, from the GGUF shards next to it (uniform without)."""
    if not native or not Path(native).exists():
        return N_LAYERS_DEFAULT, [1] * N_LAYERS_DEFAULT
    from gguf_reader import GGUFFile
    by: collections.Counter = collections.Counter()
    blocks = nextn = None
    for k, v in GGUFFile(Path(native)).metadata.items():
        if k.endswith(".block_count") and isinstance(v, int):
            blocks = v
        elif k.endswith(".nextn_predict_layers") and isinstance(v, int):
            nextn = v
    for p in sorted(Path(native).parent.glob("*.gguf")):
        g = GGUFFile(p)
        for t in g.tensors:
            m = re.match(r"blk\.(\d+)\.", t.name)
            if m:
                by[int(m.group(1))] += t.expected_bytes() or 0
    n = (blocks - (nextn or 0)) if blocks else (max(by) + 1 if by else N_LAYERS_DEFAULT)
    return n, [by.get(i, 0) or 1 for i in range(n)]


# ---------------------------------------------------------------- nodes (tools/stage_node.py)
def timed_mb_s(mib: int, fn) -> float | None:
    """`mib` MiB over the seconds `fn` took (MB/s), None when it failed or answered false."""
    t0 = time.perf_counter()
    try:
        ok = fn()
    except (urllib.error.URLError, OSError):
        return None
    return (mib << 20) / (time.perf_counter() - t0) / 1e6 if ok else None


def link_mib(mb_s: float) -> int:
    """The MiB a link test sends to take about LINK_TEST_S at `mb_s`, from 1 to 64."""
    return max(1, min(64, int(mb_s * LINK_TEST_S * 1e6) >> 20))


def sized(test, mib: int | None) -> float | None:
    """test(MiB) -> MB/s, run with `mib`, else with PROBE_MIB and then with the size that takes about LINK_TEST_S at
    the probe's speed, once more sized from that when it took under half of LINK_TEST_S (a probe reads low on a link
    with a long round trip).  A run that fails (a timeout after a burst) leaves the last good measurement."""
    if mib:
        return test(mib)
    last = test(PROBE_MIB)
    m = link_mib(last or 0)
    for _ in range(2):
        got = test(m)
        if not got:
            return last
        last, took, m_next = got, (m << 20) / got / 1e6, link_mib(got)
        if took >= LINK_TEST_S / 2 or m_next == m:
            return last
        m = m_next
    return last


def measure_links(nodes: list[Node], mib: int | None = None, pings: int = 20) -> list[dict]:
    """main -> node 1 -> node 2 ...: each hop's throughput both ways (through the agents' /sink, /source and /send:
    `mib` MiB, else sized to the link) and `pings` round trips, on the stage link's address when the agent answers
    there (node.json agent_bind), else on the agent's own.  Per hop "up_mb_s" from the earlier PC, "down_mb_s" back
    to it and "rtt_ms"; None for what an agent older than this tool cannot measure."""
    say("links:")
    hops, prev, prev_base = [], None, None

    def send(frm: Node, url: str, m: int) -> float | None:
        return frm.call("/send", {"url": url, "mib": m}, timeout=LINK_TIMEOUT_S).get("mb_s")

    for n in nodes:
        on_stage = n.stage_agent == n.agent or n.call("/ping", timeout=5, base=n.stage_agent).get("ok")
        base = n.stage_agent if on_stage else n.agent
        if prev is None:
            up = sized(lambda m: timed_mb_s(m, lambda: n.call("/sink", data=bytes(m << 20), timeout=LINK_TIMEOUT_S,
                                                              base=base).get("ok")), mib)
            down = sized(lambda m: timed_mb_s(m, lambda: len(n.fetch(f"/source?mib={m}", base)) == m << 20), mib)
            rtt = stage_node.ping_ms(base, n.ctx, pings)
            frm = "main"
        else:
            up = sized(lambda m: send(prev, base, m), mib)
            rtt = prev.call("/send", {"url": base, "mib": PROBE_MIB, "pings": pings},
                            timeout=LINK_TIMEOUT_S).get("ping_ms")
            down = sized(lambda m: send(n, prev_base, m), mib)
            frm = prev.name
        where = "the stage link" if on_stage else (
            f"the agent's address - the stage link to {n.host} is not measured (node.json agent_bind)")
        trip = f"round trip {min(rtt):.1f} ms, 90% under {stage_node.p90(rtt):.1f}" if rtt else \
            "no round trip (an older agent)"
        say(f"  {frm} -> {n.name}: {up or 0:.0f} MB/s, back {down or 0:.0f} MB/s, {trip} ({where})")
        hops.append({"from": frm, "to": n.name, "up_mb_s": up, "down_mb_s": down, "rtt_ms": rtt})
        prev, prev_base = n, base
    return hops


# ---------------------------------------------------------------- the main process (serve/server.py)
class Main:
    def __init__(self, spec: dict, tls: Path, outdir: Path):
        self.spec = spec
        self.tls = tls   # this PC's key folder: the main process links to the first worker with it
        self.outdir = outdir
        self.base = json.loads(Path(spec["config"]).read_text(encoding="utf-8"))
        self.port = int(spec.get("port", 8080))
        kf = spec.get("api_key_file")
        self.key = Path(kf).read_text().strip() if kf and Path(kf).exists() else os.environ.get("STRATA_API_KEY", "")
        self.proc: subprocess.Popen | None = None
        self.log_path = outdir / "main-engine.log"

    def config(self, splits: list[int], chunk: int, first: Node, timing: bool, max_context: int, extra=(),
               park: bool = False, cards: list[int] | None = None, cuts: list[int] = (), tier: bool = False) -> dict:
        """The base config run on this split: every copy of its layout flags dropped before the new ones are added (a
        base that already is a pool's) and "-stages" added to its model name once.  Parking
        (--conversation-cache-mib, docs/remote-stage/PARKING.md) is not what is tuned, so it is off unless `park`.
        `cards` (nvidia-smi numbers, in the order they run) become its "gpu" when given, and `cuts` the cuts between
        them before the pool's, each later card one more --split-device.  With `tier` the first card runs every layer
        and the second only holds experts for it (TIER_ARGS); old TIER flags of a base that takes_tier are dropped."""
        args = list(self.base["args"])
        drop = ["--layer-split", "--split-device", "--remote-stage"] + ([] if park else ["--conversation-cache-mib"]) \
            + (list(TIER) if takes_tier(self.base) else [])
        for flag in drop:
            while flag in args:
                i = args.index(flag)
                del args[i:i + 2]
        args = with_arg(args, "--prefill", str(chunk))
        args = with_arg(args, "--max-context", str(max_context))
        devices = ",".join(map(str, range(1, len(cuts) + 1))) or "0"
        args += ["--layer-split", ",".join(map(str, [*cuts, splits[0]])), "--split-device", devices,
                 *(TIER_ARGS if tier else []), "--remote-stage", first.stage_addr]
        args += [str(a) for a in self.spec.get("extra", [])] + [str(a) for a in extra]
        cfg = {**self.base, **({"gpu": cards} if cards is not None else {})}
        env = dict(cfg.get("env") or {})
        env.pop("STRATA_STAGE_TOKEN", None)
        env["STRATA_STAGE_TLS"] = str(self.tls)
        if timing:
            env["STRATA_REMOTE_TIMING"] = "1"
        name = self.base.get("model_name", "strata")
        cfg.update(exe=self.spec.get("exe", cfg.get("exe")), cwd=self.spec.get("cwd", cfg.get("cwd")), args=args,
                   env=env,
                   log=str(self.log_path), model_name=name if name.endswith("-stages") else name + "-stages")
        return cfg

    def start(self, cfg: dict) -> tuple[bool, str]:
        self.stop()
        path = self.outdir / "main-run.json"
        path.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
        if self.log_path.exists():
            self.log_path.unlink()
        out = open(self.outdir / "main-server.out", "wb")
        self.proc = subprocess.Popen([self.spec["python"], "serve/server.py", "--engine", "strata", "--config",
                                      str(path), "--port", str(self.port)], cwd=self.spec["cwd"],
                                     stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                     start_new_session=True)
        out.close()
        t0 = time.time()
        while time.time() - t0 < 900:
            time.sleep(3)
            if self.proc.poll() is not None:
                return False, tail(self.outdir / "main-server.out", 30)
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=3) as r:
                    h = json.load(r)
                if h.get("loaded"):
                    return True, ""
            except (urllib.error.URLError, OSError, ValueError):
                pass
            if self.log_path.exists():   # an engine that exited reports it in the server's output
                srv = (self.outdir / "main-server.out").read_text(encoding="utf-8", errors="replace")
                if "stopped unexpectedly" in srv or "engine exited" in srv:
                    return False, tail(self.outdir / "main-server.out", 30)
        return False, "not loaded after 900 s"

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(120)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(30)
        self.proc = None
        exe = self.spec["exe"]
        for _ in range(120):   # the engine (the server's child) frees the GPU before the next start
            if subprocess.run(["pgrep", "-f", exe], capture_output=True).returncode != 0:
                break
            time.sleep(1)

    def chat(self, content: str, max_tokens: int) -> dict:
        body = {"model": "strata", "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
                "reasoning_effort": "none", "temperature": 0.0}
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = "Bearer " + self.key
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/chat/completions", json.dumps(body).encode(),
                                     headers)
        try:
            with urllib.request.urlopen(req, timeout=7200) as r:
                resp = json.load(r)
        except urllib.error.HTTPError as e:
            return {"error": e.read().decode(errors="replace")[:300]}
        except (urllib.error.URLError, OSError) as e:
            return {"error": str(e)}
        tm = resp.get("timings") or {}
        return {"prompt_n": tm.get("prompt_n"), "prefill_tps": tm.get("prompt_per_second"),
                "gen_n": tm.get("predicted_n"), "decode_tps": tm.get("predicted_per_second"),
                "text": (resp["choices"][0]["message"].get("content") or "")[:120]}


def tail(path: Path, n: int) -> str:
    try:
        return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-n:])
    except OSError:
        return ""


# ---------------------------------------------------------------- logs -> per-stage times
RE_PF_OWN = re.compile(r"strata prefill: layers (\d+)-(\d+), chunk T=(\d+) at (\d+): own (\d+) ms")
RE_WK_CHUNK = re.compile(r"strata stage worker: chunk T=(\d+) at (\d+): read in (\d+) ms")
RE_WK_WIN = re.compile(r"strata stage worker: windows: own layers ([\d.]+) ms")
RE_MAIN_WIN = re.compile(r"strata remote: main process between windows ([\d.]+) ms")
RE_VRAM = re.compile(r"(\d+) MiB of VRAM free with everything loaded")
RE_RESERVE = re.compile(r"add --vram-reserve-mib (\d+)")


def median_or_none(xs: list[float]) -> float | None:
    return statistics.median(xs) if xs else None


def stage_times(lines: list[str], chunk: int, last: bool) -> dict:
    """A stage's own prompt-chunk time (full chunks only) and decode-window time from its log."""
    pf = [float(m.group(5)) for m in map(RE_PF_OWN.search, lines) if m and int(m.group(3)) == chunk]
    if last or not pf:   # the last worker reports the chunk it read (a relay its sending stage's line)
        pf = pf or [float(m.group(3)) for m in map(RE_WK_CHUNK.search, lines) if m and int(m.group(1)) == chunk]
    win = [float(m.group(1)) for m in map(RE_WK_WIN.search, lines) if m]
    win = win or [float(m.group(1)) for m in map(RE_MAIN_WIN.search, lines) if m]
    vram = [int(m.group(1)) for m in map(RE_VRAM.search, lines) if m]
    return {"pf_chunk_ms": median_or_none(pf), "window_ms": median_or_none(win[1:] or win),
            "vram_free_mib": vram[-1] if vram else None}


# ---------------------------------------------------------------- the tuner
class Tuner:
    def __init__(self, cluster: dict, outdir: Path):
        self.cl = cluster
        self.outdir = outdir
        outdir.mkdir(parents=True, exist_ok=True)
        if cluster.get("token_file"):
            sys.stderr.write("stage_tune: cluster.json's token_file is not used any more (tls_dir instead)\n")
        tls = stage_node.tls_dir(cluster.get("tls_dir"), "stage_tune")
        self.ctx = stage_node.client_context(tls, "stage_tune")
        self.nodes = [Node(n, self.ctx) for n in cluster["nodes"]]
        self.main = Main(cluster["main"], tls, outdir)
        self.n_layers, self.layer_bytes = model_layers(arg_value(self.main.base["args"], "--native"))
        self.pre = [0] + list(itertools.accumulate(self.layer_bytes))
        goal = cluster.get("goal", {})
        self.measure_tokens = int(goal.get("measure_tokens", goal.get("prompt_tokens", 32000)))
        self.answer_tokens = int(goal.get("answer_tokens", 500))
        self.profile = [(int(n), float(w)) for n, w in goal.get("profile", [])]
        base_ctx = arg_value(self.main.base["args"], "--max-context")
        self.max_context = int(goal.get("max_context") or base_ctx or 131072)
        self.verify_max = bool(goal.get("verify_max_context", True))
        self.top_n = int(goal.get("top_n", 3))
        self.ship_cfg = cluster.get("ship") or {}
        ml = cluster["main"].get("max_layers")
        self.max_layers = [int(ml) if ml else None] + [n.max_layers for n in self.nodes]   # per stage
        self.corpus = Path(cluster["corpus"]).read_text(encoding="utf-8", errors="replace")
        self.cpt = CHARS_PER_TOKEN   # chars per token of this corpus, learned from the prompts read
        self.runs: list[dict] = []
        self.runs_path = outdir / "runs.jsonl"
        self.clock_notes: dict[str, str] = {}   # node -> its agent's "NOT locked" answer (gpu_clocks failed)

    def stages(self, splits: list[int]) -> list[tuple[int, int]]:
        b = [0] + list(splits) + [self.n_layers]
        return [(b[i], b[i + 1]) for i in range(len(b) - 1)]

    def node_extra(self, n: Node) -> list:
        return [str(a) for a in n.extra] + ["--max-context", str(self.max_context)]

    def ship_layers(self, n: Node, lo: int, hi: int) -> tuple[bool, str]:
        """Send the node what layers lo..hi-1 need and it lacks (tools/stage_ship.py)."""
        import stage_ship
        c = self.ship_cfg
        if not c.get("model_dir"):
            return False, "a node with \"ship\": true needs cluster.json's \"ship\" paths"
        items = stage_ship.plan(Path(c["model_dir"]), Path(c["pack_dir"]), Path(c["profile"]),
                                Path(c["bin_dir"]) if c.get("bin_dir") else None, lo, hi)
        try:
            stage_ship.ship(stage_ship.Agent(n.agent, self.ctx), items, say=lambda m: say("  " + m))
        except (SystemExit, OSError, urllib.error.URLError) as e:
            return False, f"shipping layers {lo}-{hi - 1}: {e}"
        return True, ""

    def start_req(self, i: int, lo: int, hi: int, chunk: int) -> dict:
        """Node i's /start for layers lo..hi-1."""
        n = self.nodes[i]
        req = {"begin": lo, "port": n.port, "prefill": chunk, "cache": n.cache, "extra": self.node_extra(n)}
        if n.ship:   # the model shipped to the node's data_dir: its node.json need not name one
            c = self.ship_cfg
            req["model"] = {"dir": Path(c["model_dir"]).name, "pack": Path(c["pack_dir"]).name,
                            "native": Path(arg_value(self.main.base["args"], "--native")).name,
                            "profile": Path(c["profile"]).name}
        if i + 1 < len(self.nodes):
            req.update(end=hi, next=self.nodes[i + 1].stage_addr)
        return req

    def node_notes(self) -> list[str]:
        """What the nodes' /info and their /start answers say the user should change."""
        notes = [f"{name}: its gpu_clocks were not applied ({why}); the measurements ran with the driver's clocks"
                 for name, why in self.clock_notes.items()]
        for n in self.nodes:
            system = str(n.info.get("system", ""))
            if (system.startswith("Windows") or "microsoft" in system.lower()) and not n.info.get("gpu_clocks"):
                notes.append(f"{n.name} runs under Windows (WDDM, WSL included): its driver lowers the GPU's clocks "
                             "between decode windows. Lock them while the worker runs - node.json \"gpu_clocks\" "
                             "with the agent run as administrator (an RTX 3070: 12-22 ms a window unlocked, 3.7-4.1 "
                             "ms locked; docs/REMOTE_STAGE.md). Under WSL lock them from Windows (nvidia-smi -lgc/-lmc).")
        return notes

    def start_nodes(self, splits: list[int], chunk: int) -> tuple[bool, str]:
        for n in self.nodes:
            n.call("/stop", {})
        ranges = self.stages(splits)[1:]
        for i in reversed(range(len(self.nodes))):   # the last first: a relay connects to the next when it starts
            n, (lo, hi) = self.nodes[i], ranges[i]
            if n.ship:
                ok, why = self.ship_layers(n, lo, hi)
                if not ok:
                    return False, f"{n.name}: {why}"
            r = n.call("/start", self.start_req(i, lo, hi, chunk))
            if not r.get("ok"):
                return False, f"{n.name}: " + repr(r.get("error") or "") + "\n" + log_tail(r)
            say(f"  {n.name}: layers {lo}-{hi - 1} up in {r.get('seconds')} s"
                + (f"; clocks: {r['clocks']}" if r.get("clocks") else ""))
            if "NOT locked" in str(r.get("clocks", "")):
                self.clock_notes[n.name] = r["clocks"]
            elif r.get("clocks"):
                self.clock_notes.pop(n.name, None)   # locked this time (the agent restarted as administrator)
        return True, ""

    def prompt(self, tokens: int, salt: int) -> str:
        n = int(tokens * self.cpt)
        text = self.corpus * (1 + (n + salt) // max(1, len(self.corpus)))
        start = salt % max(1, len(self.corpus))   # a different slice per length
        return ("Here is a long document. After reading it, write a detailed technical summary of its main ideas in "
                "about 250 words.\n\n<document>\n" + text[start:start + n] + "\n</document>")

    def score(self, by_ctx: dict, weights: list[tuple[int, float]]) -> float | None:
        tot = wsum = 0.0
        for n, w in weights:
            r = by_ctx.get(str(n))
            if not r or not r.get("prefill_tps") or not r.get("decode_tps"):
                return None
            tot += w * ((r["prompt_n"] or n) / r["prefill_tps"] + self.answer_tokens / r["decode_tps"])
            wsum += w
        return tot / wsum if wsum else None

    def measure(self, splits: list[int], chunk: int, extra=(), contexts=None, kind: str = "search") -> dict:
        contexts = list(contexts or [self.measure_tokens])
        key = [list(splits), chunk, list(extra), kind, contexts]
        for r in self.runs:   # measured already
            if r["key"] == key:
                return r
        say(f"measure ({kind}): splits {splits} (stages {self.stages(splits)}), chunk {chunk} {' '.join(extra)}"
            + (f", prompts {contexts}" if kind != "search" else ""))
        run = {"key": key, "kind": kind, "splits": list(splits), "chunk": chunk, "extra": list(extra),
               "contexts": contexts, "stages": self.stages(splits), "ok": False, "by_ctx": {}}
        ok, why = self.start_nodes(splits, chunk)
        if ok:
            ok, why = self.main.start(self.main.config(splits, chunk, self.nodes[0], True, self.max_context, extra))
        if not ok:
            run["error"] = why.strip()[-1500:]
            if self.main.log_path.exists():   # an engine that ran out of VRAM says how much headroom it wants
                res = [int(m.group(1)) for m in map(RE_RESERVE.search, self.main.log_path.read_text(
                    encoding="utf-8", errors="replace").splitlines()) if m]
                if res:
                    run["suggested_reserve_mib"] = res[-1]
            self.main.stop()
            say(f"  does not run: {why.strip().splitlines()[-1] if why.strip() else '?'}")
            self.record(run)
            return run
        failed = None
        for i, n in enumerate(contexts):
            text = self.prompt(n, 7919 * (i + 1))
            r = self.main.chat(text, LONG_ANSWER)
            run["by_ctx"][str(n)] = r
            if r.get("error") or not r.get("prefill_tps") or not r.get("decode_tps"):
                failed = r.get("error", "no prefill or decode timing")
                break
            if r.get("prompt_n"):   # the corpus's real chars per token (code or CJK read denser than prose)
                self.cpt = len(text) / r["prompt_n"]
        if failed is None and kind != "max":
            shorts = [self.main.chat(p, SHORT_ANSWER) for p in SHORT_PROMPTS]
            run["short_decode"] = median_or_none([s["decode_tps"] for s in shorts if s.get("decode_tps")])
        main_lines = self.main.log_path.read_text(encoding="utf-8", errors="replace").splitlines() \
            if self.main.log_path.exists() else []
        st = [stage_times(main_lines, chunk, last=False)]
        for i, nd in enumerate(self.nodes):
            st.append(stage_times(nd.log(), chunk, last=i + 1 == len(self.nodes)))
        for s, (lo, hi) in zip(st, run["stages"]):
            s["layers"] = hi - lo
            s["bytes"] = self.pre[hi] - self.pre[lo]
        run["per_stage"] = st
        res = [int(m.group(1)) for m in map(RE_RESERVE.search, main_lines) if m]
        if res:
            run["suggested_reserve_mib"] = res[-1]
        if failed is not None:
            run["error"] = failed
            say(f"  failed: {failed[:200]}")
        else:
            run["ok"] = True
            first = run["by_ctx"][str(contexts[0])]
            run["prefill_tps"], run["decode_tps"] = first["prefill_tps"], first["decode_tps"]
            weights = self.profile if kind == "profile" else [(n, 1.0) for n in contexts]
            run["request_s"] = self.score(run["by_ctx"], weights)
            say(f"  " + "; ".join(f"{n // 1000}K: prefill {run['by_ctx'][str(n)]['prefill_tps']:.0f}, decode "
                                  f"{run['by_ctx'][str(n)]['decode_tps']:.1f}" for n in contexts)
                + (f" (short {run['short_decode']:.1f})" if run.get("short_decode") else "")
                + f", request {run['request_s']:.1f} s; stages: "
                + ", ".join(f"{s['layers']}L pf {s['pf_chunk_ms'] or 0:.0f} ms win {s['window_ms'] or 0:.1f} ms"
                            for s in st))
        self.main.stop()
        self.record(run)
        return run

    def record(self, run: dict) -> None:
        self.runs.append(run)
        with open(self.runs_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(run) + "\n")

    # ------------------------------------------------------------ the search
    def split_by_cost(self, rate: list[float]) -> list[int]:
        """The split points that make the slowest stage fastest, stage s costing rate[s] per byte of its layers
        (every split of the layers into len(rate) runs of at least MIN_LAYERS is tried)."""
        n, S = self.n_layers, len(rate)
        best = None
        for sp in itertools.combinations(range(MIN_LAYERS, n - MIN_LAYERS + 1), S - 1):
            b = (0,) + sp + (n,)
            if not self.valid(list(sp)):
                continue
            cost = max((self.pre[b[i + 1]] - self.pre[b[i]]) * rate[i] for i in range(S))
            if best is None or cost < best[0]:
                best = (cost, list(sp))
        if best is None:
            sys.exit("stage_tune: no split fits every stage's max_layers")
        return best[1]

    def initial_splits(self) -> list[int]:
        if self.cl.get("init_splits"):
            return [int(x) for x in self.cl["init_splits"]]
        # by VRAM: each stage's share of the bytes follows its card's free memory (the main process keeps ~1.5 GB
        # for the head, the drafter and the windows)
        vram = [free_mib(stage_node.gpu_info(), main_cards(self.main.base), 10000) - 1500]
        for n in self.nodes:
            vram.append(max(1000, free_mib(n.info.get("gpus") or [], None, 8000) - 500))
        return self.split_by_cost([1.0 / v for v in vram])

    def balanced(self, run: dict) -> list[int] | None:
        """The split that gives every stage the same prompt time, from the run's cost per byte of each stage."""
        rate = []
        for s in run.get("per_stage", []):
            if not s.get("pf_chunk_ms") or not s.get("bytes"):
                return None
            rate.append(s["pf_chunk_ms"] / s["bytes"])
        return self.split_by_cost(rate)

    def valid(self, splits: list[int]) -> bool:
        b = [0] + splits + [self.n_layers]
        caps = getattr(self, "max_layers", None) or [None] * (len(b) - 1)
        return all(b[i + 1] - b[i] >= MIN_LAYERS and (caps[i] is None or b[i + 1] - b[i] <= caps[i])
                   for i in range(len(b) - 1))

    def best(self, chunk: int | None = None, kind: str = "search") -> dict | None:
        ok = [r for r in self.runs if r["ok"] and r["kind"] == kind and (chunk is None or r["chunk"] == chunk)]
        return min(ok, key=lambda r: r["request_s"]) if ok else None

    def search(self) -> dict | None:
        max_runs = int(self.cl.get("max_runs", 10))
        chunks = [int(c) for c in self.cl.get("chunks", [4096, 5888, 8192])]
        c0 = chunks[0]
        r = self.measure(self.initial_splits(), c0)
        if not r["ok"]:
            say("the first split does not run; trying an even one")
            r = self.measure(self.split_by_cost([1.0] * (len(self.nodes) + 1)), c0)
            if not r["ok"]:
                return None
        # 1. balance the stages' prompt time
        bal = self.balanced(r)
        if bal and bal != r["splits"] and self.valid(bal):
            self.measure(bal, c0)
        # 2. the prompt chunk, at the best split so far
        splits = self.best(c0)["splits"]
        for c in chunks[1:]:
            r = self.measure(splits, c)
            if not r["ok"] and r.get("suggested_reserve_mib"):
                extra = ["--vram-reserve-mib", str(r["suggested_reserve_mib"] + 100)]
                say(f"  the engine asks for more VRAM headroom: once more with {' '.join(extra)}")
                r = self.measure(splits, c, extra)
            if not r["ok"]:
                say(f"  chunk {c} does not run at this split; larger ones are not tried")
                break
        best = self.best()
        chunk, extra = best["chunk"], best["extra"]
        # 3. the split points at that chunk: two, then one layer either way, while that wins
        for step in (2, 1):
            improved = True
            while improved and len(self.runs) < max_runs:
                improved = False
                cur = min((x for x in self.runs if x["ok"] and x["kind"] == "search" and x["chunk"] == chunk
                           and x["extra"] == extra), key=lambda x: x["request_s"])
                for i in range(len(cur["splits"])):
                    for d in (-step, step):
                        cand = list(cur["splits"])
                        cand[i] += d
                        if not self.valid(cand) or len(self.runs) >= max_runs:
                            continue
                        r = self.measure(cand, chunk, extra)
                        if r["ok"] and r["request_s"] < cur["request_s"]:
                            improved = True
                            break
                    if improved:
                        break
        return self.best()

    def tune(self) -> dict | None:
        say(f"model: {self.n_layers} layers, {self.pre[-1] / 2**30:.1f} GiB of layer tensors "
            f"({min(self.layer_bytes) / 2**30:.2f}-{max(self.layer_bytes) / 2**30:.2f} GiB a layer); goal: "
            f"{self.measure_tokens}-token prompts searched, profile {self.profile or 'none'}, max context "
            f"{self.max_context}")
        say("nodes:")
        for n in self.nodes:
            n.info = n.call("/info", timeout=30)
            if not n.info.get("ok"):
                sys.exit(f"stage_tune: {n.name} ({n.agent}) does not answer: {n.info.get('error')}")
            gpus = n.info.get("gpus") or [{}]
            g = gpus[stage_node.served_gpus(gpus)[0]]
            say(f"  {n.name}: {g.get('name')} {g.get('vram_mib')} MiB ({g.get('free_mib')} free), PCIe gen "
                f"{g.get('pcie_gen')} x{g.get('pcie_width')}, RAM {n.info.get('ram', {}).get('total_mib')} MiB, "
                f"{n.info.get('cpus')} CPUs")
        for x in self.node_notes():
            say("  note: " + x)
        measure_links(self.nodes)
        if self.search() is None:
            return None
        # the best few over the whole workload profile
        seen, cands = set(), []
        for r in sorted((x for x in self.runs if x["ok"] and x["kind"] == "search"), key=lambda x: x["request_s"]):
            k = (tuple(r["splits"]), r["chunk"], tuple(r["extra"]))
            if k not in seen:
                seen.add(k)
                cands.append(r)
        cands = cands[:self.top_n]
        if self.profile and [n for n, _ in self.profile] != [self.measure_tokens]:
            ranked = []
            for c in cands:
                p = self.measure(c["splits"], c["chunk"], c["extra"], [n for n, _ in self.profile], "profile")
                if p["ok"]:
                    ranked.append(p)
            ranked.sort(key=lambda x: x["request_s"])
        else:
            ranked = cands
        if not ranked:
            return None
        if not self.verify_max:
            return ranked[0]
        # the pick must read a prompt near the largest context it is configured for
        near = int(self.max_context * 0.95) - LONG_ANSWER
        for r in ranked:
            v = self.measure(r["splits"], r["chunk"], r["extra"], [near], "max")
            if v["ok"]:
                r["max_check"] = v["by_ctx"][str(near)]
                return r
            say(f"  does not read a {near}-token prompt: the next one")
        return None

    def write(self, best: dict) -> None:
        main_cfg = self.main.config(best["splits"], best["chunk"], self.nodes[0], False, self.max_context,
                                    best["extra"])
        (self.outdir / "main.json").write_text(json.dumps(main_cfg, indent=1), encoding="utf-8")
        ranges = self.stages(best["splits"])[1:]
        nodes = []
        for i, (n, (lo, hi)) in enumerate(zip(self.nodes, ranges)):
            nodes.append({"name": n.name, "agent": n.agent, **self.start_req(i, lo, hi, best["chunk"])})
        (self.outdir / "nodes.json").write_text(json.dumps(nodes, indent=1), encoding="utf-8")
        st = lambda r: " ".join(f"{a}-{b - 1}" for a, b in r["stages"])   # noqa: E731
        lines = ["# Layer-split tuning", "",
                 f"Model: {self.n_layers} layers, {self.pre[-1] / 2**30:.1f} GiB of layer tensors. Max context "
                 f"{self.max_context}. Searched with {self.measure_tokens}-token prompts and "
                 f"{self.answer_tokens}-token answers (score: a request's seconds).", "",
                 "## Search", "",
                 "| stages (layers) | chunk | prefill tok/s | decode tok/s | short decode | request s | per stage: "
                 "prompt chunk ms / window ms |", "|---|---|---|---|---|---|---|"]
        for r in (x for x in self.runs if x["kind"] == "search"):
            if not r["ok"]:
                lines.append(f"| {st(r)} | {r['chunk']} {' '.join(r['extra'])} | - | - | - | does not run | |")
                continue
            per = "; ".join(f"{s['pf_chunk_ms'] or 0:.0f} / {s['window_ms'] or 0:.1f}" for s in r["per_stage"])
            lines.append(f"| {st(r)} | {r['chunk']} {' '.join(r['extra'])} | {r['prefill_tps']:.0f} | "
                         f"{r['decode_tps']:.1f} | {r.get('short_decode') or 0:.1f} | {r['request_s']:.1f} | {per} |")
        prof = [x for x in self.runs if x["kind"] == "profile"]
        if prof:
            ctxs = [n for n, _ in self.profile]
            lines += ["", f"## Workload profile {self.profile}", "",
                      "| stages | chunk | " + " | ".join(f"{n // 1000}K prefill / decode" for n in ctxs)
                      + " | weighted request s |", "|---" * (len(ctxs) + 3) + "|"]
            for r in prof:
                cells = [f"{r['by_ctx'][str(n)]['prefill_tps']:.0f} / {r['by_ctx'][str(n)]['decode_tps']:.1f}"
                         if str(n) in r["by_ctx"] and r["by_ctx"][str(n)].get("prefill_tps") else "-" for n in ctxs]
                lines.append(f"| {st(r)} | {r['chunk']} | " + " | ".join(cells) + " | "
                             + (f"{r['request_s']:.1f} |" if r["ok"] else "does not run |"))
        mx = [x for x in self.runs if x["kind"] == "max"]
        if mx:
            lines += ["", f"## Near the max context ({self.max_context})", ""]
            for r in mx:
                c = next(iter(r["by_ctx"].values()), {})
                lines.append(f"- {st(r)}, chunk {r['chunk']}: " + (
                    f"{c.get('prompt_n')} tokens read at {c.get('prefill_tps'):.0f} tok/s, decode "
                    f"{c.get('decode_tps'):.1f}" if r["ok"] else f"does not run ({(r.get('error') or '')[:120]})"))
        notes = self.node_notes()
        if notes:
            lines += ["", "## Notes", ""] + [f"- {x}" for x in notes]
        lines += ["", f"**Pick**: stages {st(best)}, chunk {best['chunk']} {' '.join(best['extra'])}", "",
                  "Run it: `python3 tools/stage_tune.py apply cluster.json OUTDIR` starts the workers, then serve "
                  "`OUTDIR/main.json` (serve/server.py --config).", ""]
        (self.outdir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main_cards(cfg: dict) -> list[int] | None:
    """The cards a main config runs its engine on, as nvidia-smi numbers them (the server's gpu_list: its "gpu", else
    its "gpu_roles"); None when it names none (stage_node.served_gpus then picks CUDA 0's card)."""
    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.append(root)
    from serve.server_parts.engines import gpu_list
    return gpu_list(cfg) or None


def takes_tier(cfg: dict) -> bool:
    """Whether the engine of the run config `cfg` can run the main PC's layers on its larger card while the second one
    only holds experts for it, also beside a remote stage: the NemoChonk engine's CUDA build on a GGUF."""
    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.append(root)
    from serve.nemochonk_kind import is_nemochonk
    return is_nemochonk(cfg) and cfg.get("backend") not in ("hip", "sycl") and "--native" in (cfg.get("args") or [])


def expert_choice(block, cards: list[int]) -> int | str | None:
    """The owner's choice for the experts on the main PC, from the cluster file's "main" `block` and the `cards` in use
    there: its "expert_card" when that is "none" (both cards share the layers) or one of two cards in use; None when
    the pool picks, also for a stored card that is not one of two in use."""
    expert = (block or {}).get("expert_card")
    return expert if expert == "none" or type(expert) is int and len(cards) == 2 and expert in cards else None


def card_short(facts, gpu: dict, first: int, end: int | None) -> tuple[float, float] | None:
    """What layers [`first`, `end`) (to the last layer for None) need on the main PC's card `gpu`, and the card's size,
    both in GiB, when they do not fit: the model's `facts` give the layers (session_base_bytes, session_layer_bytes) and
    what the engine keeps beside them (KEEP_KEY, 0 in facts saved without it).  None when they fit, and without those
    facts or the card's size."""
    facts, size = facts or {}, gpu.get("vram_mib")
    sizes = per_layer(facts.get("session_layer_bytes"), facts.get("layers"))
    if sizes is None or type(size) not in (int, float) or size < 1:
        return None
    need = (int(facts.get("session_base_bytes") or 0) + sum(sizes[first:end])) / 2**30 + \
        int(facts.get(KEEP_KEY) or 0) / 1024
    return (need, size / 1024) if need > size / 1024 else None


def tier_cards(cfg: dict, block, gpus: list, cards: list[int], facts=None, cut: int | None = None) -> list[int] | None:
    """[the card that runs the main PC's layers, the card that only holds experts for it] of its two `cards` in use
    (stage_node.served_gpus of its `gpus`, the larger last), or None when no card is kept for experts: one card, an
    engine that does not take one (takes_tier of the run config `cfg`), or the owner's "none".  A card the owner named
    (expert_choice of the "main" `block`) holds the experts.  With no choice it is the smaller card, unless the larger
    cannot hold layers 0 to `cut` by the model's `facts` (card_short) while the two can share them; without a `cut` (the
    main PC alone, whose cards never share layers in a pool) that is not asked."""
    expert = expert_choice(block, cards)
    if len(cards) != 2 or not takes_tier(cfg) or expert == "none":
        return None
    if expert is not None:
        return [c for c in cards if c != expert] + [expert]
    if cut and card_short(facts, gpus[cards[-1]], 0, cut):
        with contextlib.suppress(ValueError):
            stage_node.card_cuts(0, cut, [gpus[c] for c in cards])
            return None
    return cards[::-1]


def main_split(block, base: dict, cut: int) -> dict:
    """Main.config's "cards", "cuts" and "tier" for layers 0 to `cut`: the cluster file's "main" `block`'s "cards" (the
    owner's pick, at most CARDS_PER_PC), in the order they run on this PC's cards read now (stage_node.served_gpus) and
    cut between them by stage_node.card_cuts; "cards" only when they differ from the run config `base`'s (main_cards).
    When one of the two only holds experts (tier_cards, with `base`'s "pool_facts") they are not cut: the other comes
    first and runs every layer ("tier").  {} without a pick, so the config stays as it is, whatever cards it names.
    SystemExit when the cards cannot share the layers."""
    picked = stage_node.member_cards(block).get("cards") if isinstance(block, dict) else None
    if not picked:
        return {}
    gpus = stage_node.gpu_info()
    cards = stage_node.served_gpus(gpus, picked)
    tier = tier_cards(base, block, gpus, cards, base.get("pool_facts"), cut)
    try:
        cuts = [] if tier else stage_node.card_cuts(0, cut, [gpus[i] for i in cards])
    except ValueError as e:
        sys.exit(f"stage_tune: the main PC: {e}")
    cards = tier or cards
    return {"cuts": cuts, **({"tier": True} if tier else {}),
            **({"cards": cards} if cards and cards != main_cards(base) else {})}


def free_mib(gpus: list, cards: list | None, default: int) -> int:
    """The free VRAM of the cards a PC uses (stage_node.served_gpus of `cards`), their size where a card gives no free
    figure, or `default` without a card."""
    used = [gpus[i] for i in stage_node.served_gpus(gpus, cards)]
    return sum(g.get("free_mib") or g.get("vram_mib") or default for g in used) if used else default


# ---------------------------------------------------------------- split facts for `strata --plan-split`
def plan(cluster: dict, out: Path, facts_only: bool) -> None:
    """Writes the planner's facts - the model's from the main config's files, this PC's (the main) read here now,
    each node's from its agent, the links measured, and what cluster.json's "plan" gives - then, unless
    `facts_only`, runs `strata --plan-split` on them and prints its plan and estimate."""
    ctx = stage_node.client_context(stage_node.tls_dir(cluster.get("tls_dir"), "stage_tune"), "stage_tune")
    nodes = [Node(n, ctx) for n in cluster["nodes"]]
    main, given = cluster["main"], cluster.get("plan", {})
    gpus, ram = stage_node.gpu_info(), stage_node.ram_info()
    cfg = json.loads(Path(main["config"]).read_text(encoding="utf-8"))
    pcs = [("main", {"gpus": gpus, "idle": stage_node.idle_reading(gpus, ram)}, {**main, "cards": main_cards(cfg)})]
    for n, spec in zip(nodes, cluster["nodes"]):
        info = n.call("/info", timeout=30)
        if not info.get("ok"):
            sys.exit(f"stage_tune: {n.name} ({n.agent}) does not answer: {info.get('error')}")
        pcs.append((n.name, info, stage_node.member_cards(spec)))
    links = link_facts(measure_links(nodes))
    known = {*given.get("facts", {}), *given.get("node_facts", {})}
    known |= {"vram_keep_main_mib"} if "vram_keep_mib" in main else set()
    known |= {"vram_keep_node_mib"} if all("vram_keep_mib" in n for n in cluster["nodes"]) else set()
    sizes = engine_facts(main["exe"], cfg, known)
    keep = {role: sizes.pop(f"vram_keep_{role}_mib", None) for role in ("main", "node")}
    kv = {k: sizes.pop(k) for k in ["kv_host_layer"] if k in sizes}
    own = model_facts(cfg["args"], {**cfg, "exe": main["exe"]})
    rows = row_facts({**os.environ, **cfg.get("env", {})}, {**own, **given.get("facts", {})})
    gathered = {**own, **rows, **sizes}
    model = {**gathered, **given.get("facts", {}), **({"calib": given["calib"]} if given.get("calib") else {})}
    nodes_facts = [{"name": name, **pc_facts(name, info, spec, keep["node" if i else "main"]), **kv,
                    **given.get("node_facts", {}), **links.get(name, {}), **spec.get("facts", {})}
                   for i, (name, info, spec) in enumerate(pcs)]
    try:
        out.write_text(facts_text(model, nodes_facts, {}, {}), encoding="utf-8")
    except ValueError as e:
        sys.exit(f"stage_tune: {e}")
    say(f"facts: {out}")
    if facts_only:
        return
    r = plan_split(Program(main["exe"], engine_env(cfg)), out)
    sys.stderr.write(r.stderr)
    if r.stdout.strip():
        res = json.loads(r.stdout)
        if res["ok"]:
            say("plan: " + ", ".join(f"{x['name']} layers {x['first']}-{x['last']}" for x in res["nodes"])
                + f" (--layer-split {','.join(map(str, res['at']))})")
            say(f"estimate: {res['window_ms']:.1f} ms a window, {res['decode_tok_s']:.1f} tok/s, a request "
                f"{res['request_ms'] / 1000:.1f} s")
        else:
            say("no plan: " + res["why"])
        print(r.stdout.strip())
    sys.exit(r.returncode)


def apply(cluster: dict, outdir: Path, checked: bool = False) -> None:
    """The workers OUTDIR/nodes.json names started (start_workers) once check_held passed on them and the run config,
    OUTDIR/main.json, or OUTDIR itself when it is a file (then its folder is OUTDIR) (with `checked`, start ran it
    before writing them); the first that does not start ends the run with its member's name and line.  When all run, a
    leftover OUTDIR/apply.json (the server's record of an apply that was cut off) is removed: a start by hand is the
    way back from one."""
    config, outdir = (outdir, outdir.parent) if outdir.is_file() else (outdir / "main.json", outdir)
    ctx = stage_node.client_context(stage_node.tls_dir(cluster.get("tls_dir"), "stage_tune"), "stage_tune")
    nodes = json.loads((outdir / "nodes.json").read_text(encoding="utf-8"))
    if not checked:
        named = any(s.get("model") for s in nodes)
        check_held(ctx, json.loads(config.read_text(encoding="utf-8")) if named else {}, nodes)
    failed = start_workers(ctx, nodes)
    if failed:
        sys.exit(f"{failed[0]}: {failed[1]}")
    (outdir / "apply.json").unlink(missing_ok=True)
    say(f"the workers run; serve {config} (serve/server.py --engine strata --config ...)")


def model_files(cfg: dict) -> tuple[Path, Path | None, Path | None]:
    """The main's model files in the run config `cfg` (stage_join.model_files); SystemExit when it does not name them."""
    files = stage_join.model_files(cfg)
    if files is None:
        sys.exit("stage_tune: the main's run config names no --native, --pack or --expert-profile, so the "
                 "members' files cannot be checked")
    return files


def model_for(cfg: dict, named) -> dict | None:
    """The "model" a member's worker gets for the main's run config `cfg`: `named` (its cluster entry's) when that is
    the same model file, with a pack only when the main's has one, else the main's own names: an entry holds one model,
    so after the main was started on another it still names the last.  An entry that names none gets the main's names
    only for a model without a pack, as an agent's node.json cannot name one (None: it runs node.json's)."""
    files = stage_join.model_files(cfg)
    if files is None:
        return named or None
    native, pack, profile = files
    if not named and pack:
        return None
    if isinstance(named, dict) and named.get("native") == native.name and ("pack" in named) == (pack is not None):
        return named
    return {"dir": native.parent.name, "native": native.name,
            **({"pack": pack.name, "profile": profile.name} if pack else {})}


def check_held(ctx, cfg: dict, nodes: list[dict], timeout: float = 60, node_of=None) -> None:
    """Before any /start: every nodes.json entry that names a "model" holds all the bytes its layers need of the
    files the main's run config `cfg` runs (stage_ship.covers, the member's /ranges, each asked for at most `timeout`
    seconds), else one line (SystemExit) names the member, its layers and what it lacks.  An entry without one runs
    the model its own node.json names, which this PC cannot see: a line says so and the start goes on.  `node_of`
    makes the Node of an entry (default: one with `ctx`)."""
    import stage_ship
    if any(s.get("model") for s in nodes):
        native, pack, profile = model_files(cfg)
        n_layers = model_layers(str(native))[0]
    for spec in nodes:
        if not spec.get("model"):
            say(f"{spec['name']}: its model is set in its own node.json, so this PC cannot check that its drive "
                "holds its layers")
            continue
        n = (node_of or (lambda s: Node(s, ctx)))({"name": spec["name"], "agent": spec["agent"], "host": "-"})
        lo, hi = spec["begin"], spec.get("end") or n_layers
        lacking = stage_ship.covers(lambda rel: n.call(f"/ranges?path={urllib.parse.quote(rel)}", timeout=timeout),
                                    native, pack, profile, spec["model"], lo, hi)
        if lacking:
            sys.exit(f"stage_tune: {n.name} not started on layers {lo}-{hi - 1}: " + "; ".join(lacking[:3])
                     + (f"; and {len(lacking) - 3} more" if len(lacking) > 3 else ""))


def check_main(cfg: dict, end: int | None) -> None:
    """Before anything starts: SystemExit when a file of the main's run config `cfg` that this PC was shipped once as a
    member lacks bytes the main needs (stage_ship.check_here): layers 0 to `end` (not included; None: every layer), the
    blocks after the last layer (a draft block) and what is outside the blocks.  Without such a record nothing is
    read."""
    import stage_ship
    files = stage_join.model_files(cfg)
    if files is None:
        return
    native, pack, profile = files
    records = "*.ranges.json"
    if not any(native.parent.glob(records)) and \
            not (pack and (any(pack.rglob(records)) or stage_node.Store.side(profile).exists())):
        return
    try:
        layers = model_layers(str(native))[0]
        for lo, hi in ((0, end or layers), (layers, sys.maxsize)):
            for it in stage_ship.wanted(native, pack, profile, {"dir": "", "pack": ""}, lo, hi):
                stage_ship.check_here(it)
    except (OSError, ValueError) as e:
        sys.exit(f"stage_tune: this PC cannot read its own model files: {e}")


def start_workers(ctx, nodes: list[dict], timeout: float = 900, node_of=None) -> tuple[str, str] | None:
    """Each nodes.json entry's worker started through its agent, the last first (a relay connects to the next when it
    starts), with a line for each that listens, each call to an agent given at most `timeout` seconds.  At the first
    that does not, the workers started before it are stopped by agent and port, and so is its own port when the /start
    may have changed it: the agent's answer names the port (it took the port, then the worker failed) or no answer came
    (Node.call's "unanswered": it may still come up).  A refusal without the port left the port's old worker as it was,
    so that one keeps running.  Returns that member's name, the line that says why (with a line for each worker
    stopped) and whether its own answer says it ran out of memory (out_of_memory); None when all run.  `node_of` makes the Node of an
    entry (default: one with `ctx`)."""
    started = []
    for spec in reversed(nodes):
        n = (node_of or (lambda s: Node(s, ctx)))({"name": spec["name"], "agent": spec["agent"], "host": "-",
                                                   "port": spec["port"]})
        req = {k: spec[k] for k in ("begin", "end", "next", "port", "prefill", "cache", "extra", "model", "gpu", "split")
               if k in spec}
        r = n.call("/start", req, timeout=timeout)
        if not r.get("ok"):
            hint = MODEL_HINT if "node.json names no" in str(r.get("error")) else ""
            touched = [(n, spec["port"])] if "port" in r or r.get("unanswered") else []
            error = r.get("error") or f"the worker exited with code {r.get('exit')}"
            return n.name, (repr(error) + hint + "\n" + log_tail(r)
                            + "".join("\n" + line for line in stop_workers(started + touched, timeout))), \
                out_of_memory(r)
        started.append((n, spec["port"]))
        say(f"{n.name}: layers {spec['begin']}-{spec.get('end', 'last')} up in {r.get('seconds')} s"
            + (f"; clocks: {r['clocks']}" if r.get("clocks") else ""))
    return None


def out_of_memory(r: dict) -> bool:
    """Whether the error or the last 15 log lines of an agent's answer `r` say the worker ran out of memory; a line
    about pinned memory does not count, as the engine only warns and goes on then."""
    lines = [str(x).lower() for x in [r.get("error"), *r.get("log", [])[-15:]]]
    return any("out of memory" in x and "pinned memory" not in x for x in lines)


def log_tail(r: dict) -> str:
    """The last 15 lines of the worker log in an agent's answer `r`, one per line, every other control character (and
    any non-ASCII one) escaped, so the agent cannot write lines of its own into a log or terminal."""
    return "\n".join(str(x).encode("unicode_escape").decode("ascii") for x in r.get("log", [])[-15:])


def stop_workers(workers: list, timeout: float = 900) -> list[str]:
    """Stops each (node, port) worker through its agent, each call given at most `timeout` seconds; a line for each
    saying it stopped or still runs."""
    out = []
    for n, port in workers:
        r = n.call("/stop", {"port": port}, timeout=timeout)
        out.append(f"{n.name}: the worker on port {port} " + ("stopped" if r.get("ok") else
                                                             f"still runs ({r.get('error')!r})"))
    return out


def check_splits(text: str, members: int, n_layers: int | None, picked: bool = True) -> list[int]:
    """--layer-split K[,K2...] as numbers; one plain line (SystemExit) when they are not whole numbers, not strictly
    ascending, not inside the model's layers (1 to n_layers - 1, when the model's layers are known) or not one for
    each member.  Too few of them, when the members were not `picked` with --members, also names that option."""
    try:
        splits = [int(k) for k in text.split(",")]
    except ValueError:
        sys.exit(f"stage_tune: --layer-split {text}: whole numbers expected, as 26 or 20,34")
    if any(a >= b for a, b in zip(splits, splits[1:])):
        sys.exit(f"stage_tune: --layer-split {text}: each split must be above the one before")
    if splits[0] < 1 or (n_layers is not None and splits[-1] >= n_layers):
        sys.exit(f"stage_tune: --layer-split {text}: a split is from 1" + (f" to {n_layers - 1}" if n_layers else "")
                 + ", so each side holds a layer")
    if len(splits) != members:
        hint = "" if picked or len(splits) > members else \
            "; to leave members out, name the ones that serve with --members NAME[,NAME...]"
        sys.exit(f"stage_tune: --layer-split {text}: {len(splits)} split(s) for {members} member(s), one each{hint}")
    return splits


def serving_members(nodes: list, names: str | None) -> list:
    """The cluster file's nodes that serve: the ones --members NAME[,NAME...] names, in that order, else every node.
    One plain line (SystemExit) for a name no node has or a name given twice."""
    if names is None:
        return nodes
    picked, by_name = names.split(","), {n.get("name"): n for n in nodes}
    unknown = [x for x in picked if x not in by_name]
    if unknown:
        sys.exit(f"stage_tune: --members {names}: the cluster file has no member called {unknown[0]}")
    if len(set(picked)) != len(picked):
        sys.exit(f"stage_tune: --members {names}: each member is named once")
    return [by_name[x] for x in picked]


def check_trusted(tls: Path, specs: list) -> None:
    """One plain line (SystemExit) for a node that serves whose "fingerprint" is in no certificate of tls/peers/: a PC
    that joined and waits for approval (tools/stage_join.py approve), or one removed.  A node without a fingerprint is
    left to the TLS handshake."""
    mine = pool_members.trusted(tls)
    for n in specs:
        if n.get("fingerprint") and pool_members.node_fp(n) not in mine:
            sys.exit(f"stage_tune: {n.get('name') or pool_members.node_fp(n)[:16]} is not trusted by this PC: its "
                     f"certificate is not in {tls / 'peers'} (a PC that joined waits for stage_join.py approve)")


def agreed_flags(args: list, allowed: list | None = None) -> list:
    """The main's flags its workers must agree on, sent in each /start's "extra" after node.json's "args", so the
    main's value wins (the engine keeps a flag's last value).  From docs/REMOTE_STAGE.md, "What must agree", and the
    hello checks in engine/src/net/stage_link.cpp: --kv must match (hello_matches refuses another K/V type), --spec
    must be at least the main's, and a main with --vision refuses a worker without it.  The verify window must be at
    least the main's too (the worker's hello in generate.cpp), and its default differs by build (12 in the 8-row CUDA
    build, 6 in the 16-row HIP one: lookup_default.hpp), so a worker whose agent allows it (`allowed`, /info's
    "extra_allow") gets the main's --lookup-max-t, or else WINDOW_ROOM, the widest window of every build (kVerifyLongT
    in verify_kernels.hpp): the main's default cannot be read from here.  The prompt chunk and --max-context, also in that list, go as the /start's "prefill" and its
    --max-context; the model pack and K are the files and the split themselves."""
    out = [x for f in ("--kv", "--spec") if arg_value(args, f) is not None for x in (f, arg_value(args, f))]
    window = ["--lookup-max-t", arg_value(args, "--lookup-max-t") or WINDOW_ROOM]
    return out + (["--vision"] if "--vision" in args else []) + (window if "--lookup-max-t" in (allowed or []) else [])


def nemochonk_settings(spec: dict) -> tuple[list, list[str]]:
    """The "extra" flags of the cluster entry `spec` that its NemoChonk worker gets, and the names of the settings
    left out: each flag outside stage_node.NEMOCHONK_ALLOWED, with its values; --kv, as every PC needs the main's
    (agreed_flags adds it) and Flash Next has other values for it; and a "cache" other than auto, which counts Flash
    Next's expert slots."""
    kept, left, keep = [], [], True
    for a in map(str, spec.get("extra", [])):
        if a.startswith("-") and not a[1:2].isdigit():
            keep = a in stage_node.NEMOCHONK_ALLOWED and a != "--kv"
            left += [] if keep else [a]
        kept += [a] if keep else []
    return kept, list(dict.fromkeys(left)) + ['"cache"'] * (str(spec.get("cache", "auto")) != "auto")


def off_lan_rows(env: dict, hosts: list[str]) -> bool:
    """Whether the main's rows should cross as bf16: a host, or the address a host name resolves to, is not loopback,
    private or link-local (a name that does not resolve changes nothing), and the run config's `env` has no
    STRATA_REMOTE_ROWS or per-stream variant, not even an empty one (the person's own choice wins; only the files
    decide, not the environment this runs in).  Python's ipaddress does not call 100.64.0.0/10 private, and that is
    wanted: a tailnet address counts as off the LAN."""
    if any(k.startswith("STRATA_REMOTE_ROWS") for k in env):
        return False

    def on_lan(host: str) -> bool:
        try:
            a = ipaddress.ip_address(host)
        except ValueError:
            try:
                a = ipaddress.ip_address(socket.getaddrinfo(host, None)[0][4][0].split("%", 1)[0])
            except (OSError, ValueError, IndexError):
                return True
        return a.is_loopback or a.is_private or a.is_link_local

    return not all(on_lan(h) for h in hosts)


def pool_facts(cfg: dict) -> tuple[dict, dict]:
    """The model's planner facts for the server's Pools page (serve/pool.py), from the run config `cfg` the main
    engine is started with (its final args: the prompt chunk, --max-context and the split included), and the node
    facts every PC of that model shares (kv_host_layer, a fact of a node line, never of the model); ({}, {}) with a
    line saying why when they cannot be read.  They are read here, before the server starts: `strata --plan-sizes`
    runs the engine's PCIe probe first, which takes a CUDA context and 256 MiB of VRAM, and that must not happen
    beside a serving engine.  With a pack the model's own files are read first, so a config they refuse never pays for
    that run; without one model_facts makes such a run itself, and the facts also hold what the engine keeps free on the
    main PC's card beside its layers (KEEP_KEY: work buffers, head and reserve), for pool.tier_short."""
    try:
        model = model_facts(cfg["args"], cfg)
        sizes = engine_facts(cfg["exe"], cfg, set())
        return ({**model, **row_facts({**os.environ, **cfg.get("env", {})}, model),
                 **{k: sizes[k] for k in ("session_base_bytes", "session_layer_bytes")},
                 **({KEEP_KEY: sizes[KEEP_KEY]} if "rows" in model else {})},
                {"kv_host_layer": sizes["kv_host_layer"]})
    except (SystemExit, OSError, ValueError, AttributeError, IndexError) as e:
        say(f"no model facts for the Pools page's estimates: {e}")
        return {}, {}


def prepare(cluster: dict, outdir: Path, split: str, config: str | None, cluster_file: Path | None = None,
            members: str | None = None, timeout: float = 30, node_of=None,
            facts: dict | None = None) -> tuple[dict, list[dict]]:
    """`start` without its writes: the nodes that serve (serving_members: `members`, else every node) checked to be
    trusted (check_trusted), the split checked for them (check_splits) and each of their agents asked for /info (at most
    `timeout` seconds); returns main.json's config (with "stage_agents" naming each node's own agent address, the
    engine's timing lines on for the Pools page's figures, and bf16 rows when off_lan_rows says so, noted as
    "pool_rows" too, so a later call drops the bf16 it wrote itself before asking off_lan_rows again) and nodes.json's
    entries, as `tune` writes them (for a model without a pack only the entry's nemochonk_settings, with a line that
    names the others), with the main's agreed_flags, the pool owner's VRAM limit on a node (its entry's
    "max_vram_mib") as stage_node.vram_reserve's reserve flags, the cards it runs on as "gpu" (stage_node.served_gpus
    of its entry's "cards" and its lender's) when either names any, the cuts between two cards or more as "split"
    (stage_node.card_cuts; for the last node only, whose agent must take "split": its /info's "start_split") and a
    node entry's "model" (a model in its data folder, named as /start names one) or the main's own names (model_for);
    the main's own cards and cuts are main_split's, with `facts` in place of the run config's "pool_facts" when given.
    The main config is cluster.json's "main" block, or `config` (a run config of its own, a pool's main.json too: its
    saved facts and Settings edits, parking included, are kept).
    With `cluster_file` (the file `cluster` was read from), main.json also names it as "pool" and holds every cut of the
    chain ("pool_cuts") and the ids of the nodes that serve in chain order ("pool_members", a node without a
    fingerprint left out), for the server's GET /pool.  The prompt chunk is the main's --prefill, 2048 without one or
    for one that is not a number (setup's "auto"), and --max-context the main's, 131072 without one; both are written
    into main.json's args.  `node_of` makes the Node of a cluster entry (default: one with this PC's client context)."""
    tls = stage_node.tls_dir(cluster.get("tls_dir"), "stage_tune")
    main = Main({"config": config} if config else cluster["main"], tls, outdir)
    if not (main.spec.get("exe") or main.base.get("exe")):
        sys.exit("stage_tune: no engine: the run config (or cluster.json's \"main\" block) gives no \"exe\"")
    native = arg_value(main.base["args"], "--native")
    specs = [stage_node.member_cards(s) for s in serving_members(cluster["nodes"], members)]
    check_trusted(tls, specs)
    layers = model_layers(native)[0] if native and Path(native).exists() else None
    splits = check_splits(split, len(specs), layers, members is not None)
    ctx = stage_node.client_context(tls, "stage_tune")
    nodes = [node_of(n) if node_of else Node(n, ctx) for n in specs]
    infos = [n.call("/info", timeout=timeout) for n in nodes]
    for n, info in zip(nodes, infos):
        if not info.get("ok"):
            sys.exit(f"stage_tune: {n.name} ({n.agent}) does not answer: {info.get('error')}")
        gpus = ", ".join(str(g.get("name")) for g in info.get("gpus", []))
        say(f"{n.name}: {info.get('host')}, {gpus or 'no GPU'}")
    given = arg_value(main.base["args"], "--prefill") or ""
    chunk = int(given) if given.isdigit() else 2048
    if given and not given.isdigit():
        say(f"--prefill {given} lets the engine size the prompt chunk itself, but every PC of a pool must use the same "
            f"number, so this pool reads prompts in chunks of {chunk} tokens: to use another size, set --prefill to a "
            "number in Settings (or in the run config)")
    max_context = int(arg_value(main.base["args"], "--max-context") or 131072)
    cfg = {**main.config(splits, chunk, nodes[0], True, max_context, park=True,
                         **main_split(cluster.get("main"), {**main.base, **({"pool_facts": facts} if facts else {})},
                                      splits[0])),
           "stage_agents": {n.stage_addr: n.agent for n in nodes}}
    files = stage_join.model_files(cfg)
    plain = files is not None and files[1] is None
    if cfg["env"].get("STRATA_REMOTE_ROWS") == cfg.pop("pool_rows", None):
        cfg["env"].pop("STRATA_REMOTE_ROWS", None)
    if off_lan_rows(cfg["env"], [n.host for n in nodes]):
        cfg["env"]["STRATA_REMOTE_ROWS"] = cfg["pool_rows"] = "bf16"
        say("a member is off the LAN: the rows cross as bf16 (half the bytes); \"STRATA_REMOTE_ROWS\": \"fp32\" in the "
            "run config's env turns that off")
    if cluster_file is not None:
        cfg["pool"] = str(cluster_file.resolve())
        cfg["pool_cuts"] = splits
        cfg["pool_members"] = [n.id.lower() for n in nodes if n.id]
    reqs = []
    for i, (n, spec, lo) in enumerate(zip(nodes, specs, splits)):
        own, unused = nemochonk_settings(spec) if plain else (n.extra, [])
        if unused:
            say(f"{n.name}: saved settings not used for this model: {', '.join(unused)}. They stay saved.")
        extra = own + ["--max-context", str(max_context)] \
            + agreed_flags(main.base["args"], None if plain else infos[i].get("extra_allow"))
        gpus, lent = infos[i].get("gpus") or [], stage_node.lent_cards(infos[i])
        cards = stage_node.served_gpus(gpus, spec.get("cards"), lent)
        if gpus and not cards:
            sys.exit(f"stage_tune: {n.name} has no card the pool may use: the owner switched them off or its lender "
                     "keeps them out")
        top = splits[i + 1] if i + 1 < len(nodes) else layers
        if len(cards) > 1 and (i + 1 < len(nodes) or infos[i].get("start_split") is not True):
            sys.exit(f"stage_tune: {n.name} cannot run on several cards: " + (
                "it passes layers on to another PC" if i + 1 < len(nodes) else "its agent is older (no \"split\")"))
        if len(cards) > 1 and top is None:
            sys.exit(f"stage_tune: {n.name} runs on several cards, and the model's layers cannot be read here")
        try:
            inner = stage_node.card_cuts(lo, top, [gpus[c] for c in cards]) if len(cards) > 1 else []
        except ValueError as e:
            sys.exit(f"stage_tune: {n.name}: {e}")
        req = {"name": n.name, "agent": n.agent, "begin": lo, "port": n.port, "prefill": chunk,
               "cache": "auto" if plain else n.cache,
               "extra": extra + stage_node.vram_reserve(extra, spec.get("max_vram_mib"), gpus, cards=cards),
               **({"gpu": cards} if "cards" in spec or lent is not None else {}), **({"split": inner} if inner else {})}
        model = model_for(cfg, spec.get("model"))
        if model:
            req["model"] = model
        reqs.append({**req, "end": splits[i + 1], "next": nodes[i + 1].stage_addr} if i + 1 < len(nodes) else req)
    return cfg, reqs


def start(cluster: dict, outdir: Path, split: str, config: str | None, cluster_file: Path | None = None,
          members: str | None = None) -> None:
    """A split given by hand, without tuning: prepare's config and entries checked (check_held; a refusal leaves
    OUTDIR as it was), then with `cluster_file` main.json's "pool_facts" and "pool_node_facts" read anew (pool_facts)
    with the engine args they were read with ("pool_args"), OUTDIR/main.json and OUTDIR/nodes.json written and the
    workers started by `apply`.  When the facts changed and the engine takes_tier, prepare runs again with the new ones,
    as they may change what the main PC's cards do (tier_cards).  A main that lacks layers of its own is refused the
    same way (check_main)."""
    cfg, reqs = prepare(cluster, outdir, split, config, cluster_file, members)
    check_main(cfg, reqs[0]["begin"])
    check_held(stage_node.client_context(stage_node.tls_dir(cluster.get("tls_dir"), "stage_tune"), "stage_tune"),
               cfg, reqs)
    if cluster_file is not None:
        facts, node_facts = pool_facts(cfg)
        if takes_tier(cfg) and facts != cfg.get("pool_facts"):
            cfg, reqs = prepare(cluster, outdir, split, config, cluster_file, members, facts=facts)
        cfg["pool_facts"], cfg["pool_node_facts"] = facts, node_facts
        cfg["pool_args"] = list(cfg["args"])
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "main.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    (outdir / "nodes.json").write_text(json.dumps(reqs, indent=1), encoding="utf-8")
    apply(cluster, outdir, checked=True)
    server = Path(__file__).resolve().parents[1] / "serve" / "server.py"
    say("start the server: " + stage_join.command_line([sys.executable, server, "--engine", "strata", "--config",
                                                         (outdir / "main.json").resolve()])
        + " (once it is up it prints the Pools page's address)")


def stop(cluster: dict, outdir: Path) -> None:
    """The workers OUTDIR/nodes.json names stopped through their agents, each on its own port, so a worker that
    another main process or `tune` started on the same PC keeps running."""
    ctx = stage_node.client_context(stage_node.tls_dir(cluster.get("tls_dir"), "stage_tune"), "stage_tune")
    nodes = json.loads((outdir / "nodes.json").read_text(encoding="utf-8"))
    for line in stop_workers([(Node({"name": s["name"], "agent": s["agent"], "host": "-"}, ctx), s["port"])
                              for s in nodes]):
        say(line)


def check(cluster: dict, outdir: Path) -> None:
    """This PC and every node of the cluster checked (its /info) and every pair of them link-tested in rounds
    (tools/pool_check.py): OUTDIR/check.json written after every round, one line printed per PC and per pair.  The
    file's other entries are kept, and so is a measured entry whose new test failed (pool_check.merge).  A
    node with the fingerprint of one before it (or of this PC) is left out, with a line saying so; a node without a
    name is "PC n", n its place in the cluster file.  A PC whose /info got no answer, or one that is not JSON, has its
    pairs saved with that error and is left out of the rounds (one whose /info got an HTTP error is still tested).
    Exits 1 after writing the file when no pair was measured."""
    tls = stage_node.tls_dir(cluster.get("tls_dir"), "stage_tune")
    ctx = stage_node.client_context(tls, "stage_tune")
    missing = [n.get("name") for n in cluster["nodes"] if not n.get("fingerprint")]
    if missing:
        sys.exit(f"stage_tune: no \"fingerprint\" for {', '.join(map(str, missing))} in the cluster file "
                 "(stage_join.py approve writes it)")
    here = types.SimpleNamespace(id=stage_node.own_id(tls), name=pool_check.MAIN, agent=None)
    nodes, names = [], {}
    listed = [Node({**s, "name": pool_check.pc_name(s, i)}, ctx) for i, s in enumerate(cluster["nodes"], 1)]
    for n in [here] + listed:
        if n.id in names:
            say(f"{n.name}: left out, it has the fingerprint of {names[n.id]}")
            continue
        names[n.id] = n.name
        nodes.append(n)
    now = int(time.time())
    pcs = {}
    for n in nodes:
        info, e = pool_check.pc_reading(n, now)
        pcs[n.id] = e
        say(f"{n.name}: " + (str(info.get("error")) if "error" in e else
                             f"{', '.join(str(g['name']) for g in e['info']['gpus']) or 'no GPU'}, "
                             f"{e['info']['ram_mib']} MiB RAM"))
    outdir.mkdir(parents=True, exist_ok=True)
    gone, untested = pool_check.unreachable(nodes, pcs, now)
    path = outdir / "check.json"

    def write(links: list) -> None:
        pool_check.write_results(path, pool_check.merge(pool_check.read_results(path), pcs, untested + links))

    def saved(done: int, total: int, links: list) -> None:
        write(links)
        say(f"round {done} of {total} done")

    write([])
    links = untested + pool_check.check_links([n for n in nodes if n.id not in gone], on_round=saved)
    for e in links:
        pair = f"{pcs[e['a']]['name']} - {pcs[e['b']]['name']}"
        if "error" in e:
            say(f"{pair}: {e['error']}")
            continue
        r = e["rtt_ms"]
        rates = ", ".join(f"{m} MiB " + "/".join(f"{x:.0f}" if x else "-" for x in ab) for m, ab in e["mbit"].items())
        say(f"{pair}: {e['kind'] or 'unknown'}, round trip {r['median']:.2f} ms (90% under {r['p90']:.2f}, "
            f"{r['loss']:.0%} lost), Mbit/s each way: {rates}")
    say(f"wrote {outdir / 'check.json'}")
    if all("error" in e for e in links):
        sys.exit("stage_tune: no pair was measured")


def main() -> None:
    if sys.argv[1:2] == ["check"] and len(sys.argv) == 4:
        check(json.loads(Path(sys.argv[2]).read_text(encoding="utf-8")), Path(sys.argv[3]))
        return
    if sys.argv[1:2] == ["plan"] and len(sys.argv) in (4, 5) and sys.argv[4:] in ([], ["--facts-only"]):
        plan(json.loads(Path(sys.argv[2]).read_text(encoding="utf-8")), Path(sys.argv[3]), len(sys.argv) == 5)
        return
    if sys.argv[1:2] == ["stop"] and len(sys.argv) == 4:
        stop(json.loads(Path(sys.argv[2]).read_text(encoding="utf-8")), Path(sys.argv[3]))
        return
    opts = dict(zip(sys.argv[6::2], sys.argv[7::2]))
    if sys.argv[1:2] == ["start"] and len(sys.argv) >= 6 and sys.argv[4] == "--layer-split" \
            and len(sys.argv) == 6 + 2 * len(opts) and set(opts) <= {"--config", "--members"}:
        start(json.loads(Path(sys.argv[2]).read_text(encoding="utf-8")), Path(sys.argv[3]), sys.argv[5],
              opts.get("--config"), Path(sys.argv[2]), opts.get("--members"))
        return
    if len(sys.argv) != 4 or sys.argv[1] not in ("tune", "apply"):
        sys.exit(__doc__)
    cluster = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    outdir = Path(sys.argv[3])
    if sys.argv[1] == "apply":
        apply(cluster, outdir)
        return
    if os.name == "nt":   # it starts and stops serve/server.py and the engine with pgrep / kill
        sys.exit("stage_tune: tune runs on a Linux main PC (the nodes may run Windows); apply runs anywhere")
    t = Tuner(cluster, outdir)
    try:
        best = t.tune()
    finally:
        t.main.stop()
    if best is None:
        sys.exit("stage_tune: no configuration ran; see " + str(t.runs_path))
    t.write(best)
    say(f"pick: stages {t.stages(best['splits'])}, chunk {best['chunk']} {' '.join(best['extra'])}, "
        f"request {best['request_s']:.1f} s -> {outdir}/main.json, nodes.json, report.md")


if __name__ == "__main__":
    main()
